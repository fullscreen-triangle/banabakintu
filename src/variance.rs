//! Variance minimization system for S-Entropy Bayesian Neural Networks.
//!
//! This module implements the core variance minimization mechanism that drives
//! network optimization and belief convergence in S-space coordinates.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::{Deserialize, Serialize};
use rayon::prelude::*;

use crate::config::{SEntropyConfig, VarianceMinimizationStrategy};
use crate::coordinates::{SEntropyCoordinate, Modality, ModalityMapping};
use crate::error::{Result, SEntropyError};
use crate::processing::{TriDimensionalNode, ProcessingResult, DimensionalOutputs};

/// Variance minimization engine for the network
#[derive(Debug, Clone)]
pub struct VarianceMinimizer {
    /// Configuration for variance minimization
    config: VarianceConfig,
    
    /// Current minimization state
    state: MinimizationState,
    
    /// Performance metrics for minimization process
    metrics: MinimizationMetrics,
    
    /// Target variance threshold for convergence
    convergence_threshold: f64,
    
    /// Maximum iterations before forced termination
    max_iterations: usize,
    
    /// Learning rate for gradient descent
    learning_rate: f64,
    
    /// Momentum factor for optimization
    momentum: f64,
}

/// Configuration for variance minimization process
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VarianceConfig {
    /// Strategy for variance minimization
    pub strategy: VarianceMinimizationStrategy,
    
    /// Enable adaptive learning rate
    pub adaptive_learning_rate: bool,
    
    /// Initial learning rate
    pub initial_learning_rate: f64,
    
    /// Learning rate decay factor
    pub learning_rate_decay: f64,
    
    /// Enable momentum in optimization
    pub enable_momentum: bool,
    
    /// Momentum coefficient
    pub momentum_coefficient: f64,
    
    /// Regularization strength
    pub regularization_strength: f64,
    
    /// Enable early stopping
    pub early_stopping: bool,
    
    /// Patience for early stopping (iterations without improvement)
    pub early_stopping_patience: usize,
}

/// Current state of the minimization process
#[derive(Debug, Clone)]
pub struct MinimizationState {
    /// Current iteration number
    pub iteration: usize,
    
    /// Current variance value
    pub current_variance: f64,
    
    /// Previous variance value (for convergence check)
    pub previous_variance: f64,
    
    /// Gradient from previous iteration
    pub previous_gradient: Array1<f64>,
    
    /// Current velocity (for momentum)
    pub velocity: Array1<f64>,
    
    /// Whether convergence has been achieved
    pub converged: bool,
    
    /// Number of iterations without improvement
    pub no_improvement_count: usize,
    
    /// Best variance seen so far
    pub best_variance: f64,
    
    /// Current learning rate (if adaptive)
    pub current_learning_rate: f64,
}

/// Performance metrics for variance minimization
#[derive(Debug, Clone, Default)]
pub struct MinimizationMetrics {
    /// Total optimization time in milliseconds
    pub total_optimization_time_ms: f64,
    
    /// Number of successful minimizations
    pub successful_minimizations: u64,
    
    /// Number of failed minimizations
    pub failed_minimizations: u64,
    
    /// Average iterations to convergence
    pub avg_iterations_to_convergence: f64,
    
    /// Average variance reduction achieved
    pub avg_variance_reduction: f64,
    
    /// Convergence rate (successful / total attempts)
    pub convergence_rate: f64,
    
    /// History of variance values during optimization
    pub variance_history: Vec<f64>,
    
    /// History of gradient norms
    pub gradient_norm_history: Vec<f64>,
}

/// Result of variance minimization process
#[derive(Debug, Clone)]
pub struct MinimizationResult {
    /// Whether minimization converged
    pub converged: bool,
    
    /// Final variance value
    pub final_variance: f64,
    
    /// Initial variance value
    pub initial_variance: f64,
    
    /// Variance reduction achieved
    pub variance_reduction: f64,
    
    /// Number of iterations performed
    pub iterations_performed: usize,
    
    /// Optimization time in milliseconds
    pub optimization_time_ms: f64,
    
    /// Final coordinates after minimization
    pub final_coordinates: SEntropyCoordinate,
    
    /// Optimization path (trajectory of coordinates)
    pub optimization_path: Vec<SEntropyCoordinate>,
    
    /// Convergence diagnostics
    pub diagnostics: ConvergenceDiagnostics,
}

/// Diagnostics information for convergence analysis
#[derive(Debug, Clone)]
pub struct ConvergenceDiagnostics {
    /// Reason for termination
    pub termination_reason: TerminationReason,
    
    /// Final gradient norm
    pub final_gradient_norm: f64,
    
    /// Maximum gradient norm encountered
    pub max_gradient_norm: f64,
    
    /// Rate of variance change in final iterations
    pub final_variance_change_rate: f64,
    
    /// Whether optimization got stuck in local minimum
    pub likely_local_minimum: bool,
    
    /// Condition number of the optimization problem
    pub condition_number: f64,
}

/// Reasons for optimization termination
#[derive(Debug, Clone, PartialEq)]
pub enum TerminationReason {
    /// Converged to target threshold
    Converged,
    
    /// Maximum iterations reached
    MaxIterations,
    
    /// Early stopping triggered
    EarlyStopping,
    
    /// Gradient became too small
    SmallGradient,
    
    /// Numerical instability detected
    NumericalInstability,
    
    /// User requested termination
    UserRequested,
}

/// Variance minimization target specification
#[derive(Debug, Clone)]
pub struct MinimizationTarget {
    /// Target coordinates in S-space
    pub target_coordinates: SEntropyCoordinate,
    
    /// Weight for each dimension in optimization
    pub dimensional_weights: Array1<f64>,
    
    /// Target modality for cross-modal convergence
    pub target_modality: Option<Modality>,
    
    /// Additional constraints for optimization
    pub constraints: Vec<OptimizationConstraint>,
}

/// Optimization constraints
#[derive(Debug, Clone)]
pub enum OptimizationConstraint {
    /// Bound coordinates to a specific range
    BoundedRange {
        dimension: usize,
        min_value: f64,
        max_value: f64,
    },
    
    /// Maintain minimum distance from a point
    MinimumDistance {
        reference_point: SEntropyCoordinate,
        minimum_distance: f64,
    },
    
    /// Preserve specific modality properties
    ModalityPreservation {
        modality: Modality,
        preservation_strength: f64,
    },
    
    /// Custom constraint function
    Custom {
        name: String,
        constraint_fn: fn(&SEntropyCoordinate) -> f64,
    },
}

impl VarianceMinimizer {
    /// Create a new variance minimizer
    pub fn new(config: &SEntropyConfig) -> Self {
        let variance_config = VarianceConfig {
            strategy: config.bayesian.variance_minimization_strategy.clone(),
            adaptive_learning_rate: config.optimization.adaptive_learning_rate,
            initial_learning_rate: config.optimization.learning_rate,
            learning_rate_decay: config.optimization.learning_rate_decay,
            enable_momentum: config.optimization.enable_momentum,
            momentum_coefficient: config.optimization.momentum_coefficient,
            regularization_strength: config.optimization.regularization_strength,
            early_stopping: config.optimization.early_stopping.enabled,
            early_stopping_patience: config.optimization.early_stopping.patience,
        };
        
        let state = MinimizationState {
            iteration: 0,
            current_variance: f64::INFINITY,
            previous_variance: f64::INFINITY,
            previous_gradient: Array1::zeros(5), // Default S-space dimensions
            velocity: Array1::zeros(5),
            converged: false,
            no_improvement_count: 0,
            best_variance: f64::INFINITY,
            current_learning_rate: variance_config.initial_learning_rate,
        };
        
        Self {
            config: variance_config,
            state,
            metrics: MinimizationMetrics::default(),
            convergence_threshold: config.bayesian.convergence_threshold,
            max_iterations: config.optimization.max_iterations,
            learning_rate: config.optimization.learning_rate,
            momentum: config.optimization.momentum_coefficient,
        }
    }
    
    /// Minimize variance for a single node towards a target
    pub fn minimize_node_variance(
        &mut self,
        node: &mut TriDimensionalNode,
        target: &MinimizationTarget,
    ) -> Result<MinimizationResult> {
        let start_time = std::time::Instant::now();
        
        // Initialize minimization state
        self.reset_state();
        let initial_variance = self.calculate_variance(&node.coordinate, &target.target_coordinates)?;
        let mut optimization_path = vec![node.coordinate.clone()];
        
        // Main optimization loop
        while !self.should_terminate() {
            // Calculate gradient
            let gradient = self.calculate_gradient(&node.coordinate, target)?;
            
            // Apply constraints
            let constrained_gradient = self.apply_constraints(&gradient, &node.coordinate, &target.constraints)?;
            
            // Update coordinates using selected strategy
            let new_coordinate = match self.config.strategy {
                VarianceMinimizationStrategy::GradientDescent => {
                    self.gradient_descent_step(&node.coordinate, &constrained_gradient)?
                },
                VarianceMinimizationStrategy::Adam => {
                    self.adam_step(&node.coordinate, &constrained_gradient)?
                },
                VarianceMinimizationStrategy::CoordinateNavigation => {
                    self.coordinate_navigation_step(&node.coordinate, &target.target_coordinates)?
                },
                VarianceMinimizationStrategy::Hybrid => {
                    self.hybrid_step(&node.coordinate, &constrained_gradient, &target.target_coordinates)?
                },
            };
            
            // Calculate new variance
            let new_variance = self.calculate_variance(&new_coordinate, &target.target_coordinates)?;
            
            // Update state
            self.update_state(new_variance, &constrained_gradient);
            
            // Update node coordinate
            node.coordinate = new_coordinate.clone();
            optimization_path.push(new_coordinate);
            
            // Check convergence
            if self.check_convergence(new_variance) {
                self.state.converged = true;
                break;
            }
            
            self.state.iteration += 1;
        }
        
        // Create result
        let optimization_time = start_time.elapsed().as_millis() as f64;
        let final_variance = self.state.current_variance;
        let variance_reduction = initial_variance - final_variance;
        
        // Update metrics
        self.update_metrics(optimization_time, self.state.converged, variance_reduction);
        
        // Create diagnostics
        let diagnostics = self.create_diagnostics();
        
        Ok(MinimizationResult {
            converged: self.state.converged,
            final_variance,
            initial_variance,
            variance_reduction,
            iterations_performed: self.state.iteration,
            optimization_time_ms: optimization_time,
            final_coordinates: node.coordinate.clone(),
            optimization_path,
            diagnostics,
        })
    }
    
    /// Minimize variance for multiple nodes in parallel
    pub fn minimize_network_variance(
        &mut self,
        nodes: &mut Vec<TriDimensionalNode>,
        targets: &[MinimizationTarget],
    ) -> Result<Vec<MinimizationResult>> {
        if nodes.len() != targets.len() {
            return Err(SEntropyError::variance_minimization(
                "Number of nodes must match number of targets"
            ));
        }
        
        // Process nodes in parallel
        let results: Vec<Result<MinimizationResult>> = nodes.par_iter_mut()
            .zip(targets.par_iter())
            .map(|(node, target)| {
                let mut local_minimizer = self.clone();
                local_minimizer.minimize_node_variance(node, target)
            })
            .collect();
        
        // Collect results and handle errors
        let mut final_results = Vec::with_capacity(nodes.len());
        for result in results {
            final_results.push(result?);
        }
        
        Ok(final_results)
    }
    
    /// Calculate variance between current and target coordinates
    fn calculate_variance(&self, current: &SEntropyCoordinate, target: &SEntropyCoordinate) -> Result<f64> {
        // S-distance based variance calculation
        let knowledge_diff = (current.knowledge - target.knowledge).powi(2);
        let time_diff = (current.time - target.time).powi(2);
        let entropy_diff = (current.entropy - target.entropy).powi(2);
        
        // Weighted variance with dimensional importance
        let variance = 0.4 * knowledge_diff + 0.3 * time_diff + 0.3 * entropy_diff;
        
        // Add modality mismatch penalty if applicable
        let modality_penalty = if current.modality != target.modality {
            0.1 // Small penalty for modality mismatch
        } else {
            0.0
        };
        
        Ok(variance + modality_penalty)
    }
    
    /// Calculate gradient for variance minimization
    fn calculate_gradient(&self, current: &SEntropyCoordinate, target: &MinimizationTarget) -> Result<Array1<f64>> {
        let mut gradient = Array1::zeros(5); // [knowledge, time, entropy, modality_param1, modality_param2]
        
        // Analytical gradients for main dimensions
        gradient[0] = 2.0 * 0.4 * (current.knowledge - target.target_coordinates.knowledge);
        gradient[1] = 2.0 * 0.3 * (current.time - target.target_coordinates.time);
        gradient[2] = 2.0 * 0.3 * (current.entropy - target.target_coordinates.entropy);
        
        // Modality-specific gradients (placeholder for complex modality mappings)
        gradient[3] = 0.1 * (current.knowledge - target.target_coordinates.knowledge);
        gradient[4] = 0.05 * (current.time - target.target_coordinates.time);
        
        // Apply dimensional weights if specified
        if target.dimensional_weights.len() >= 3 {
            gradient[0] *= target.dimensional_weights[0];
            gradient[1] *= target.dimensional_weights[1];
            gradient[2] *= target.dimensional_weights[2];
        }
        
        Ok(gradient)
    }
    
    /// Apply optimization constraints to gradient
    fn apply_constraints(
        &self,
        gradient: &Array1<f64>,
        current: &SEntropyCoordinate,
        constraints: &[OptimizationConstraint],
    ) -> Result<Array1<f64>> {
        let mut constrained_gradient = gradient.clone();
        
        for constraint in constraints {
            match constraint {
                OptimizationConstraint::BoundedRange { dimension, min_value, max_value } => {
                    // Modify gradient to respect bounds
                    if *dimension < gradient.len() {
                        let current_value = match *dimension {
                            0 => current.knowledge,
                            1 => current.time,
                            2 => current.entropy,
                            _ => 0.0, // Extended dimensions
                        };
                        
                        // Reduce gradient magnitude if approaching bounds
                        if (current_value <= *min_value && constrained_gradient[*dimension] < 0.0) ||
                           (current_value >= *max_value && constrained_gradient[*dimension] > 0.0) {
                            constrained_gradient[*dimension] *= 0.1; // Strongly reduce gradient
                        }
                    }
                },
                OptimizationConstraint::MinimumDistance { reference_point, minimum_distance } => {
                    // Check if we're too close to reference point
                    let current_distance = self.calculate_s_distance(current, reference_point)?;
                    if current_distance < *minimum_distance {
                        // Add repulsive force
                        let direction = self.calculate_direction_away(current, reference_point)?;
                        for i in 0..constrained_gradient.len().min(3) {
                            constrained_gradient[i] += direction[i] * 0.5;
                        }
                    }
                },
                OptimizationConstraint::ModalityPreservation { modality: _, preservation_strength } => {
                    // Reduce gradient changes that would affect modality
                    constrained_gradient[3] *= 1.0 - preservation_strength;
                    constrained_gradient[4] *= 1.0 - preservation_strength;
                },
                OptimizationConstraint::Custom { constraint_fn, .. } => {
                    // Apply custom constraint
                    let constraint_value = constraint_fn(current);
                    if constraint_value > 0.0 {
                        // Scale gradient based on constraint violation
                        constrained_gradient *= 1.0 - (constraint_value * 0.1).min(0.9);
                    }
                },
            }
        }
        
        Ok(constrained_gradient)
    }
    
    /// Perform gradient descent step
    fn gradient_descent_step(
        &mut self,
        current: &SEntropyCoordinate,
        gradient: &Array1<f64>,
    ) -> Result<SEntropyCoordinate> {
        let step_size = self.state.current_learning_rate;
        
        // Update with momentum if enabled
        if self.config.enable_momentum {
            self.state.velocity = self.state.velocity.clone() * self.config.momentum_coefficient - gradient * step_size;
            
            let new_knowledge = current.knowledge + self.state.velocity[0];
            let new_time = current.time + self.state.velocity[1];
            let new_entropy = current.entropy + self.state.velocity[2];
            
            Ok(SEntropyCoordinate::new(new_knowledge, new_time, new_entropy, current.modality))
        } else {
            let new_knowledge = current.knowledge - step_size * gradient[0];
            let new_time = current.time - step_size * gradient[1];
            let new_entropy = current.entropy - step_size * gradient[2];
            
            Ok(SEntropyCoordinate::new(new_knowledge, new_time, new_entropy, current.modality))
        }
    }
    
    /// Perform Adam optimization step
    fn adam_step(
        &mut self,
        current: &SEntropyCoordinate,
        gradient: &Array1<f64>,
    ) -> Result<SEntropyCoordinate> {
        // Adam parameters
        let beta1 = 0.9;
        let beta2 = 0.999;
        let epsilon = 1e-8;
        
        // Initialize Adam state if needed
        if self.state.velocity.len() != gradient.len() {
            self.state.velocity = Array1::zeros(gradient.len());
            self.state.previous_gradient = Array1::zeros(gradient.len());
        }
        
        // Update biased first moment estimate
        self.state.velocity = &self.state.velocity * beta1 + gradient * (1.0 - beta1);
        
        // Update biased second raw moment estimate (reusing previous_gradient as second moment)
        self.state.previous_gradient = &self.state.previous_gradient * beta2 + 
                                      &(gradient.mapv(|x| x * x)) * (1.0 - beta2);
        
        // Compute bias-corrected first moment estimate
        let m_hat = &self.state.velocity / (1.0 - beta1.powi(self.state.iteration as i32 + 1));
        
        // Compute bias-corrected second raw moment estimate
        let v_hat = &self.state.previous_gradient / (1.0 - beta2.powi(self.state.iteration as i32 + 1));
        
        // Update coordinates
        let step = &m_hat / (&v_hat.mapv(|x| x.sqrt()) + epsilon);
        let step_size = self.state.current_learning_rate;
        
        let new_knowledge = current.knowledge - step_size * step[0];
        let new_time = current.time - step_size * step[1];
        let new_entropy = current.entropy - step_size * step[2];
        
        Ok(SEntropyCoordinate::new(new_knowledge, new_time, new_entropy, current.modality))
    }
    
    /// Perform coordinate navigation step (S-entropy specific)
    fn coordinate_navigation_step(
        &self,
        current: &SEntropyCoordinate,
        target: &SEntropyCoordinate,
    ) -> Result<SEntropyCoordinate> {
        // Navigate directly in S-space using S-distance minimization
        let direction = SEntropyCoordinate::new(
            target.knowledge - current.knowledge,
            target.time - current.time,
            target.entropy - current.entropy,
            current.modality
        );
        
        // Normalize direction
        let magnitude = (direction.knowledge.powi(2) + direction.time.powi(2) + direction.entropy.powi(2)).sqrt();
        
        if magnitude > 0.0 {
            let step_size = self.state.current_learning_rate;
            let normalized_step = step_size / magnitude;
            
            let new_knowledge = current.knowledge + direction.knowledge * normalized_step;
            let new_time = current.time + direction.time * normalized_step;
            let new_entropy = current.entropy + direction.entropy * normalized_step;
            
            Ok(SEntropyCoordinate::new(new_knowledge, new_time, new_entropy, current.modality))
        } else {
            Ok(current.clone())
        }
    }
    
    /// Perform hybrid optimization step
    fn hybrid_step(
        &mut self,
        current: &SEntropyCoordinate,
        gradient: &Array1<f64>,
        target: &SEntropyCoordinate,
    ) -> Result<SEntropyCoordinate> {
        // Combine gradient descent with coordinate navigation
        let gradient_step = self.gradient_descent_step(current, gradient)?;
        let navigation_step = self.coordinate_navigation_step(current, target)?;
        
        // Weighted combination
        let alpha = 0.7; // Favor gradient descent
        let beta = 1.0 - alpha;
        
        let new_knowledge = alpha * gradient_step.knowledge + beta * navigation_step.knowledge;
        let new_time = alpha * gradient_step.time + beta * navigation_step.time;
        let new_entropy = alpha * gradient_step.entropy + beta * navigation_step.entropy;
        
        Ok(SEntropyCoordinate::new(new_knowledge, new_time, new_entropy, current.modality))
    }
    
    /// Calculate S-distance between two coordinates
    fn calculate_s_distance(&self, coord1: &SEntropyCoordinate, coord2: &SEntropyCoordinate) -> Result<f64> {
        let knowledge_diff = (coord1.knowledge - coord2.knowledge).powi(2);
        let time_diff = (coord1.time - coord2.time).powi(2);
        let entropy_diff = (coord1.entropy - coord2.entropy).powi(2);
        
        Ok((knowledge_diff + time_diff + entropy_diff).sqrt())
    }
    
    /// Calculate direction away from reference point
    fn calculate_direction_away(
        &self,
        current: &SEntropyCoordinate,
        reference: &SEntropyCoordinate,
    ) -> Result<Array1<f64>> {
        let mut direction = Array1::zeros(3);
        
        direction[0] = current.knowledge - reference.knowledge;
        direction[1] = current.time - reference.time;
        direction[2] = current.entropy - reference.entropy;
        
        // Normalize
        let magnitude = direction.dot(&direction).sqrt();
        if magnitude > 0.0 {
            direction /= magnitude;
        }
        
        Ok(direction)
    }
    
    /// Update minimization state
    fn update_state(&mut self, new_variance: f64, gradient: &Array1<f64>) {
        self.state.previous_variance = self.state.current_variance;
        self.state.current_variance = new_variance;
        
        // Update best variance
        if new_variance < self.state.best_variance {
            self.state.best_variance = new_variance;
            self.state.no_improvement_count = 0;
        } else {
            self.state.no_improvement_count += 1;
        }
        
        // Update learning rate if adaptive
        if self.config.adaptive_learning_rate {
            if new_variance >= self.state.previous_variance {
                // Reduce learning rate if no improvement
                self.state.current_learning_rate *= self.config.learning_rate_decay;
            }
        }
        
        // Store metrics
        self.metrics.variance_history.push(new_variance);
        self.metrics.gradient_norm_history.push(gradient.dot(gradient).sqrt());
    }
    
    /// Check if optimization should terminate
    fn should_terminate(&self) -> bool {
        // Maximum iterations
        if self.state.iteration >= self.max_iterations {
            return true;
        }
        
        // Early stopping
        if self.config.early_stopping && self.state.no_improvement_count >= self.config.early_stopping_patience {
            return true;
        }
        
        // Numerical instability
        if self.state.current_variance.is_nan() || self.state.current_variance.is_infinite() {
            return true;
        }
        
        false
    }
    
    /// Check convergence based on variance threshold
    fn check_convergence(&self, variance: f64) -> bool {
        variance < self.convergence_threshold
    }
    
    /// Reset minimization state
    fn reset_state(&mut self) {
        self.state.iteration = 0;
        self.state.current_variance = f64::INFINITY;
        self.state.previous_variance = f64::INFINITY;
        self.state.converged = false;
        self.state.no_improvement_count = 0;
        self.state.best_variance = f64::INFINITY;
        self.state.current_learning_rate = self.config.initial_learning_rate;
        
        // Clear history
        self.metrics.variance_history.clear();
        self.metrics.gradient_norm_history.clear();
    }
    
    /// Update performance metrics
    fn update_metrics(&mut self, optimization_time: f64, converged: bool, variance_reduction: f64) {
        self.metrics.total_optimization_time_ms += optimization_time;
        
        if converged {
            self.metrics.successful_minimizations += 1;
        } else {
            self.metrics.failed_minimizations += 1;
        }
        
        // Update averages
        let total_attempts = self.metrics.successful_minimizations + self.metrics.failed_minimizations;
        if total_attempts > 0 {
            self.metrics.convergence_rate = self.metrics.successful_minimizations as f64 / total_attempts as f64;
        }
        
        if converged {
            let current_avg_iterations = self.metrics.avg_iterations_to_convergence;
            let n_successes = self.metrics.successful_minimizations as f64;
            self.metrics.avg_iterations_to_convergence = 
                (current_avg_iterations * (n_successes - 1.0) + self.state.iteration as f64) / n_successes;
        }
        
        // Update variance reduction
        if variance_reduction > 0.0 {
            let current_avg_reduction = self.metrics.avg_variance_reduction;
            let n_successes = self.metrics.successful_minimizations as f64;
            self.metrics.avg_variance_reduction = 
                (current_avg_reduction * (n_successes - 1.0) + variance_reduction) / n_successes;
        }
    }
    
    /// Create diagnostics for the optimization result
    fn create_diagnostics(&self) -> ConvergenceDiagnostics {
        let termination_reason = if self.state.converged {
            TerminationReason::Converged
        } else if self.state.iteration >= self.max_iterations {
            TerminationReason::MaxIterations
        } else if self.state.no_improvement_count >= self.config.early_stopping_patience {
            TerminationReason::EarlyStopping
        } else if self.state.current_variance.is_nan() || self.state.current_variance.is_infinite() {
            TerminationReason::NumericalInstability
        } else {
            TerminationReason::SmallGradient
        };
        
        let final_gradient_norm = self.metrics.gradient_norm_history.last().copied().unwrap_or(0.0);
        let max_gradient_norm = self.metrics.gradient_norm_history.iter().fold(0.0, |acc, &x| acc.max(x));
        
        // Calculate variance change rate in final iterations
        let final_variance_change_rate = if self.metrics.variance_history.len() > 5 {
            let recent_variances = &self.metrics.variance_history[self.metrics.variance_history.len()-5..];
            let first = recent_variances[0];
            let last = recent_variances[recent_variances.len()-1];
            (first - last) / recent_variances.len() as f64
        } else {
            0.0
        };
        
        // Estimate if stuck in local minimum
        let likely_local_minimum = self.state.no_improvement_count > 10 && final_gradient_norm < 1e-6;
        
        // Rough condition number estimate
        let condition_number = if max_gradient_norm > 0.0 {
            max_gradient_norm / final_gradient_norm.max(1e-12)
        } else {
            1.0
        };
        
        ConvergenceDiagnostics {
            termination_reason,
            final_gradient_norm,
            max_gradient_norm,
            final_variance_change_rate,
            likely_local_minimum,
            condition_number,
        }
    }
    
    /// Get minimization statistics
    pub fn get_stats(&self) -> MinimizationStats {
        MinimizationStats {
            total_optimizations: self.metrics.successful_minimizations + self.metrics.failed_minimizations,
            successful_optimizations: self.metrics.successful_minimizations,
            convergence_rate: self.metrics.convergence_rate,
            avg_iterations_to_convergence: self.metrics.avg_iterations_to_convergence,
            avg_variance_reduction: self.metrics.avg_variance_reduction,
            total_optimization_time_ms: self.metrics.total_optimization_time_ms,
        }
    }
}

/// Variance minimization statistics
#[derive(Debug, Clone)]
pub struct MinimizationStats {
    /// Total number of optimization attempts
    pub total_optimizations: u64,
    
    /// Number of successful optimizations
    pub successful_optimizations: u64,
    
    /// Convergence rate (0.0 to 1.0)
    pub convergence_rate: f64,
    
    /// Average iterations required for convergence
    pub avg_iterations_to_convergence: f64,
    
    /// Average variance reduction achieved
    pub avg_variance_reduction: f64,
    
    /// Total time spent in optimization
    pub total_optimization_time_ms: f64,
}

impl Default for VarianceConfig {
    fn default() -> Self {
        Self {
            strategy: VarianceMinimizationStrategy::GradientDescent,
            adaptive_learning_rate: true,
            initial_learning_rate: 0.01,
            learning_rate_decay: 0.95,
            enable_momentum: true,
            momentum_coefficient: 0.9,
            regularization_strength: 1e-4,
            early_stopping: true,
            early_stopping_patience: 50,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SEntropyConfig;
    use crate::coordinates::{SEntropyCoordinate, Modality};

    #[test]
    fn test_variance_minimizer_creation() {
        let config = SEntropyConfig::default();
        let minimizer = VarianceMinimizer::new(&config);
        
        assert_eq!(minimizer.state.iteration, 0);
        assert!(!minimizer.state.converged);
        assert_eq!(minimizer.metrics.successful_minimizations, 0);
    }

    #[test]
    fn test_variance_calculation() {
        let config = SEntropyConfig::default();
        let minimizer = VarianceMinimizer::new(&config);
        
        let current = SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic);
        let target = SEntropyCoordinate::new(1.5, 2.5, 3.5, Modality::Generic);
        
        let variance = minimizer.calculate_variance(&current, &target).unwrap();
        assert!(variance > 0.0);
        
        // Same coordinates should have zero variance
        let zero_variance = minimizer.calculate_variance(&current, &current).unwrap();
        assert_eq!(zero_variance, 0.0);
    }

    #[test]
    fn test_gradient_calculation() {
        let config = SEntropyConfig::default();
        let minimizer = VarianceMinimizer::new(&config);
        
        let current = SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic);
        let target_coord = SEntropyCoordinate::new(2.0, 3.0, 4.0, Modality::Generic);
        
        let target = MinimizationTarget {
            target_coordinates: target_coord,
            dimensional_weights: Array1::from_vec(vec![1.0, 1.0, 1.0]),
            target_modality: None,
            constraints: vec![],
        };
        
        let gradient = minimizer.calculate_gradient(&current, &target).unwrap();
        assert_eq!(gradient.len(), 5);
        
        // Gradient should point in the right direction
        assert!(gradient[0] < 0.0); // Knowledge should decrease to approach target
        assert!(gradient[1] < 0.0); // Time should decrease to approach target
        assert!(gradient[2] < 0.0); // Entropy should decrease to approach target
    }

    #[test]
    fn test_constraint_application() {
        let config = SEntropyConfig::default();
        let minimizer = VarianceMinimizer::new(&config);
        
        let current = SEntropyCoordinate::new(0.9, 2.0, 3.0, Modality::Generic);
        let gradient = Array1::from_vec(vec![-0.5, 0.3, -0.2, 0.1, -0.1]);
        
        // Add bounded constraint for knowledge dimension
        let constraints = vec![
            OptimizationConstraint::BoundedRange {
                dimension: 0,
                min_value: 0.0,
                max_value: 1.0,
            }
        ];
        
        let constrained_gradient = minimizer.apply_constraints(&gradient, &current, &constraints).unwrap();
        
        // Gradient should be modified to prevent going below minimum
        assert!(constrained_gradient[0] > gradient[0] || constrained_gradient[0] == gradient[0] * 0.1);
    }

    #[test]
    fn test_termination_conditions() {
        let config = SEntropyConfig::default();
        let mut minimizer = VarianceMinimizer::new(&config);
        
        // Test max iterations
        minimizer.state.iteration = minimizer.max_iterations;
        assert!(minimizer.should_terminate());
        
        // Test early stopping
        minimizer.state.iteration = 10;
        minimizer.state.no_improvement_count = minimizer.config.early_stopping_patience;
        assert!(minimizer.should_terminate());
        
        // Test numerical instability
        minimizer.state.no_improvement_count = 0;
        minimizer.state.current_variance = f64::NAN;
        assert!(minimizer.should_terminate());
    }

    #[test]
    fn test_convergence_check() {
        let config = SEntropyConfig::default();
        let minimizer = VarianceMinimizer::new(&config);
        
        // Should converge if variance is below threshold
        assert!(minimizer.check_convergence(minimizer.convergence_threshold * 0.5));
        
        // Should not converge if variance is above threshold
        assert!(!minimizer.check_convergence(minimizer.convergence_threshold * 2.0));
    }
}
