//! Core components of the S-Entropy Bayesian Neural Network framework.
//!
//! This module contains the main network structure, state management, and high-level
//! orchestration of the tri-dimensional processing architecture.

use std::collections::HashMap;
use ndarray::{Array1, Array2, ArrayD};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

use crate::config::SEntropyConfig;
use crate::coordinates::{SEntropyCoordinate, CoordinateSpace, Modality};
use crate::processing::{TriDimensionalNode, NodeNetwork};
use crate::optimization::{VarianceMinimizer, OptimizationResult};
use crate::inference::{BayesianInference, InferenceMethod, InferenceResult};
use crate::cross_modal::{CrossModalIntegrator, IntegrationResult};
use crate::meta_information::{MetaInfoExtractor, CompressionResult};
use crate::error::{Result, SEntropyError};

/// Main S-Entropy Bayesian Neural Network structure
///
/// This is the primary interface for the framework, orchestrating all components
/// including coordinate transformation, tri-dimensional processing, variance 
/// minimization, and cross-modal integration.
#[derive(Debug, Clone)]
pub struct SEntropyNetwork {
    /// Framework configuration
    config: SEntropyConfig,
    
    /// Current network state
    state: NetworkState,
    
    /// Coordinate space manager
    coordinate_space: CoordinateSpace,
    
    /// Tri-dimensional processing network
    node_network: NodeNetwork,
    
    /// Variance minimization optimizer
    variance_minimizer: VarianceMinimizer,
    
    /// Bayesian inference engine
    bayesian_inference: BayesianInference,
    
    /// Cross-modal integration system
    cross_modal_integrator: CrossModalIntegrator,
    
    /// Meta-information extraction system
    meta_info_extractor: MetaInfoExtractor,
    
    /// Training history and metrics
    training_history: TrainingHistory,
}

/// Network state information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkState {
    /// Current training iteration
    pub iteration: usize,
    
    /// Current system variance
    pub current_variance: f64,
    
    /// Convergence status
    pub converged: bool,
    
    /// Number of active processing nodes
    pub active_nodes: usize,
    
    /// Cross-modal integration status
    pub cross_modal_integrated: bool,
    
    /// Meta-information extraction status
    pub meta_info_extracted: bool,
    
    /// Model training status
    pub is_trained: bool,
    
    /// Performance metrics
    pub performance_metrics: PerformanceMetrics,
    
    /// Last update timestamp
    pub last_update: chrono::DateTime<chrono::Utc>,
}

/// Performance metrics tracking
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerformanceMetrics {
    /// Training time in seconds
    pub training_time_seconds: f64,
    
    /// Inference time in milliseconds
    pub inference_time_ms: f64,
    
    /// Memory usage in MB
    pub memory_usage_mb: f64,
    
    /// Coordinate transformation time in milliseconds
    pub coordinate_transform_time_ms: f64,
    
    /// Cross-modal integration time in milliseconds
    pub cross_modal_time_ms: f64,
    
    /// Meta-information extraction time in milliseconds
    pub meta_info_time_ms: f64,
    
    /// Complexity reduction factor achieved
    pub complexity_reduction_factor: f64,
    
    /// Convergence rate (variance reduction per iteration)
    pub convergence_rate: f64,
    
    /// Number of processing operations
    pub total_operations: u64,
}

/// Training history and progress tracking
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainingHistory {
    /// Variance values over training iterations
    pub variance_history: Vec<f64>,
    
    /// Convergence metrics over time
    pub convergence_history: Vec<f64>,
    
    /// Cross-modal integration quality over time
    pub integration_quality_history: Vec<f64>,
    
    /// Meta-information compression ratios achieved
    pub compression_ratios: Vec<f64>,
    
    /// Node expansion events
    pub node_expansions: Vec<NodeExpansionEvent>,
    
    /// Training milestones reached
    pub milestones: Vec<TrainingMilestone>,
}

/// Node expansion event record
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeExpansionEvent {
    /// Iteration when expansion occurred
    pub iteration: usize,
    
    /// Number of nodes added
    pub nodes_added: usize,
    
    /// Reason for expansion
    pub reason: String,
    
    /// Processing complexity before expansion
    pub complexity_before: f64,
    
    /// Processing complexity after expansion
    pub complexity_after: f64,
    
    /// Timestamp of expansion
    pub timestamp: chrono::DateTime<chrono::Utc>,
}

/// Training milestone record
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingMilestone {
    /// Milestone name/description
    pub name: String,
    
    /// Iteration when milestone was reached
    pub iteration: usize,
    
    /// Associated metric value
    pub metric_value: f64,
    
    /// Timestamp when milestone was reached
    pub timestamp: chrono::DateTime<chrono::Utc>,
}

/// Network creation parameters
#[derive(Debug, Clone)]
pub struct NetworkParams {
    /// Initial number of processing nodes
    pub initial_nodes: usize,
    
    /// Coordinate space dimensionality
    pub coordinate_dimensions: usize,
    
    /// Enable cross-modal processing
    pub enable_cross_modal: bool,
    
    /// Enable meta-information extraction
    pub enable_meta_info: bool,
    
    /// Random seed for reproducibility
    pub random_seed: Option<u64>,
}

impl SEntropyNetwork {
    /// Create a new S-Entropy neural network
    ///
    /// # Arguments
    ///
    /// * `config` - Framework configuration
    ///
    /// # Returns
    ///
    /// A new network instance configured according to the provided parameters
    ///
    /// # Errors
    ///
    /// Returns an error if network initialization fails or configuration is invalid
    pub fn new(config: SEntropyConfig) -> Result<Self> {
        // Validate configuration
        config.validate()?;
        
        // Initialize coordinate space
        let coordinate_space = CoordinateSpace::new(&config)?;
        
        // Initialize tri-dimensional processing network
        let node_network = NodeNetwork::new(&config)?;
        
        // Initialize variance minimizer
        let variance_minimizer = VarianceMinimizer::new(&config)?;
        
        // Initialize Bayesian inference engine
        let bayesian_inference = BayesianInference::new(&config)?;
        
        // Initialize cross-modal integrator
        let cross_modal_integrator = CrossModalIntegrator::new(&config)?;
        
        // Initialize meta-information extractor
        let meta_info_extractor = MetaInfoExtractor::new(&config)?;
        
        // Initialize network state
        let state = NetworkState {
            iteration: 0,
            current_variance: f64::INFINITY,
            converged: false,
            active_nodes: config.processing.nodes.initial_node_count,
            cross_modal_integrated: false,
            meta_info_extracted: false,
            is_trained: false,
            performance_metrics: PerformanceMetrics::default(),
            last_update: chrono::Utc::now(),
        };
        
        Ok(Self {
            config,
            state,
            coordinate_space,
            node_network,
            variance_minimizer,
            bayesian_inference,
            cross_modal_integrator,
            meta_info_extractor,
            training_history: TrainingHistory::default(),
        })
    }
    
    /// Create network from configuration file
    pub fn from_config_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let config = SEntropyConfig::from_file(path)?;
        Self::new(config)
    }
    
    /// Create network with custom parameters
    pub fn with_params(config: SEntropyConfig, params: NetworkParams) -> Result<Self> {
        // Override configuration with custom parameters
        let mut modified_config = config;
        modified_config.processing.nodes.initial_node_count = params.initial_nodes;
        modified_config.sentropy.coordinate_dimensions = params.coordinate_dimensions;
        modified_config.cross_modal.enable_integration = params.enable_cross_modal;
        modified_config.meta_information.enable_extraction = params.enable_meta_info;
        
        if let Some(seed) = params.random_seed {
            modified_config.sentropy.default_seed = seed;
        }
        
        Self::new(modified_config)
    }
    
    /// Transform raw data to S-entropy coordinates
    ///
    /// # Arguments
    ///
    /// * `data` - Input data array
    /// * `modality` - Data modality type
    ///
    /// # Returns
    ///
    /// Array of S-entropy coordinates
    pub fn transform_coordinates(&mut self, data: &Array2<f64>, modality: Modality) -> Result<Array2<f64>> {
        let start_time = std::time::Instant::now();
        
        let coordinates = self.coordinate_space.transform(data, modality)?;
        
        // Update performance metrics
        let transform_time = start_time.elapsed().as_millis() as f64;
        self.state.performance_metrics.coordinate_transform_time_ms = transform_time;
        self.state.performance_metrics.total_operations += 1;
        self.state.last_update = chrono::Utc::now();
        
        Ok(coordinates)
    }
    
    /// Integrate multiple modalities through cross-modal coordinate convergence
    ///
    /// # Arguments
    ///
    /// * `modality_coordinates` - Coordinates from different modalities
    ///
    /// # Returns
    ///
    /// Integrated coordinate representation
    pub fn integrate_modalities(&mut self, modality_coordinates: &[Array2<f64>]) -> Result<IntegrationResult> {
        if !self.config.cross_modal.enable_integration {
            return Err(SEntropyError::config("Cross-modal integration is disabled"));
        }
        
        let start_time = std::time::Instant::now();
        
        let integration_result = self.cross_modal_integrator.integrate(modality_coordinates)?;
        
        // Update state and metrics
        let integration_time = start_time.elapsed().as_millis() as f64;
        self.state.cross_modal_integrated = integration_result.converged;
        self.state.performance_metrics.cross_modal_time_ms = integration_time;
        self.state.performance_metrics.total_operations += 1;
        self.state.last_update = chrono::Utc::now();
        
        // Record integration quality in history
        self.training_history.integration_quality_history.push(integration_result.integration_quality);
        
        Ok(integration_result)
    }
    
    /// Extract meta-information from coordinate data
    ///
    /// # Arguments
    ///
    /// * `coordinates` - S-entropy coordinates
    ///
    /// # Returns
    ///
    /// Meta-information extraction results
    pub fn extract_meta_information(&mut self, coordinates: &Array2<f64>) -> Result<CompressionResult> {
        if !self.config.meta_information.enable_extraction {
            return Err(SEntropyError::config("Meta-information extraction is disabled"));
        }
        
        let start_time = std::time::Instant::now();
        
        let compression_result = self.meta_info_extractor.extract(coordinates)?;
        
        // Update state and metrics
        let extraction_time = start_time.elapsed().as_millis() as f64;
        self.state.meta_info_extracted = true;
        self.state.performance_metrics.meta_info_time_ms = extraction_time;
        self.state.performance_metrics.complexity_reduction_factor = compression_result.compression_ratio;
        self.state.performance_metrics.total_operations += 1;
        self.state.last_update = chrono::Utc::now();
        
        // Record compression ratio in history
        self.training_history.compression_ratios.push(compression_result.compression_ratio);
        
        Ok(compression_result)
    }
    
    /// Train the network using variance minimization
    ///
    /// # Arguments
    ///
    /// * `training_data` - Training data coordinates
    /// * `labels` - Training labels (optional for unsupervised learning)
    ///
    /// # Returns
    ///
    /// Training results and final optimization state
    pub fn train(&mut self, training_data: &Array2<f64>, labels: Option<&Array1<f64>>) -> Result<OptimizationResult> {
        let start_time = std::time::Instant::now();
        
        // Initialize training state
        self.state.iteration = 0;
        self.state.converged = false;
        self.state.is_trained = false;
        
        // Main training loop
        let mut optimization_result = None;
        let max_iterations = self.config.optimization.max_equilibrium_iterations;
        
        for iteration in 0..max_iterations {
            self.state.iteration = iteration;
            
            // Process data through tri-dimensional nodes
            let node_outputs = self.node_network.process(training_data)?;
            
            // Run variance minimization step
            let step_result = self.variance_minimizer.minimize_step(
                &node_outputs, 
                labels
            )?;
            
            // Update network state
            self.state.current_variance = step_result.current_variance;
            self.state.convergence_rate = step_result.convergence_rate;
            
            // Record training progress
            self.training_history.variance_history.push(step_result.current_variance);
            self.training_history.convergence_history.push(step_result.convergence_rate);
            
            // Check for convergence
            if step_result.converged {
                self.state.converged = true;
                optimization_result = Some(step_result);
                
                // Record milestone
                self.training_history.milestones.push(TrainingMilestone {
                    name: "Convergence Achieved".to_string(),
                    iteration,
                    metric_value: step_result.current_variance,
                    timestamp: chrono::Utc::now(),
                });
                
                break;
            }
            
            // Check for node expansion
            if self.should_expand_nodes(&step_result)? {
                self.expand_nodes(iteration)?;
            }
            
            // Periodic milestone checking
            if iteration % 100 == 0 {
                self.check_milestones(iteration, &step_result);
            }
        }
        
        let final_result = optimization_result.unwrap_or_else(|| {
            OptimizationResult {
                converged: false,
                current_variance: self.state.current_variance,
                convergence_rate: self.state.convergence_rate,
                iterations: max_iterations,
                final_coordinates: training_data.clone(),
            }
        });
        
        // Update final training state
        self.state.is_trained = final_result.converged;
        let training_time = start_time.elapsed().as_secs_f64();
        self.state.performance_metrics.training_time_seconds = training_time;
        self.state.performance_metrics.convergence_rate = final_result.convergence_rate;
        self.state.last_update = chrono::Utc::now();
        
        Ok(final_result)
    }
    
    /// Run Bayesian inference on input coordinates
    ///
    /// # Arguments
    ///
    /// * `input_coordinates` - Input data in S-entropy coordinate space
    /// * `inference_method` - Method for Bayesian inference
    ///
    /// # Returns
    ///
    /// Inference results including posterior samples and uncertainty estimates
    pub fn infer(&mut self, input_coordinates: &Array2<f64>, inference_method: InferenceMethod) -> Result<InferenceResult> {
        if !self.state.is_trained {
            return Err(SEntropyError::processing("Network must be trained before inference"));
        }
        
        let start_time = std::time::Instant::now();
        
        // Process coordinates through trained network
        let processed_coordinates = self.node_network.process(input_coordinates)?;
        
        // Run Bayesian inference
        let inference_result = self.bayesian_inference.infer(
            &processed_coordinates,
            inference_method
        )?;
        
        // Update performance metrics
        let inference_time = start_time.elapsed().as_millis() as f64;
        self.state.performance_metrics.inference_time_ms = inference_time;
        self.state.performance_metrics.total_operations += 1;
        self.state.last_update = chrono::Utc::now();
        
        Ok(inference_result)
    }
    
    /// Get current network state
    pub fn state(&self) -> &NetworkState {
        &self.state
    }
    
    /// Get training history
    pub fn training_history(&self) -> &TrainingHistory {
        &self.training_history
    }
    
    /// Get configuration
    pub fn config(&self) -> &SEntropyConfig {
        &self.config
    }
    
    /// Save network state and parameters
    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> Result<()> {
        let serialized = serde_json::to_string_pretty(self.state())?;
        std::fs::write(path.as_ref(), serialized)?;
        Ok(())
    }
    
    /// Load network state
    pub fn load<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<()> {
        let content = std::fs::read_to_string(path.as_ref())?;
        self.state = serde_json::from_str(&content)?;
        Ok(())
    }
    
    /// Check if nodes should be expanded based on processing complexity
    fn should_expand_nodes(&self, optimization_result: &OptimizationResult) -> Result<bool> {
        let current_complexity = self.calculate_processing_complexity()?;
        let capacity = self.calculate_network_capacity()?;
        
        let expansion_needed = current_complexity > capacity * self.config.processing.nodes.expansion_threshold;
        let can_expand = self.state.active_nodes < self.config.processing.nodes.max_node_count;
        
        Ok(expansion_needed && can_expand)
    }
    
    /// Expand network by adding new processing nodes
    fn expand_nodes(&mut self, iteration: usize) -> Result<()> {
        let complexity_before = self.calculate_processing_complexity()?;
        let nodes_to_add = ((self.state.active_nodes as f64 * self.config.processing.nodes.expansion_factor) as usize)
            .saturating_sub(self.state.active_nodes)
            .min(self.config.processing.nodes.max_node_count - self.state.active_nodes);
        
        if nodes_to_add > 0 {
            self.node_network.expand_nodes(nodes_to_add)?;
            self.state.active_nodes += nodes_to_add;
            
            let complexity_after = self.calculate_processing_complexity()?;
            
            // Record expansion event
            self.training_history.node_expansions.push(NodeExpansionEvent {
                iteration,
                nodes_added: nodes_to_add,
                reason: "Processing complexity exceeded threshold".to_string(),
                complexity_before,
                complexity_after,
                timestamp: chrono::Utc::now(),
            });
        }
        
        Ok(())
    }
    
    /// Calculate current processing complexity
    fn calculate_processing_complexity(&self) -> Result<f64> {
        // Implementation depends on current workload and data complexity
        // For now, return a placeholder based on variance and node count
        Ok(self.state.current_variance * self.state.active_nodes as f64)
    }
    
    /// Calculate network processing capacity
    fn calculate_network_capacity(&self) -> Result<f64> {
        // Implementation depends on node configuration and capabilities
        // For now, return a placeholder based on active nodes
        Ok(self.state.active_nodes as f64 * 10.0)
    }
    
    /// Check and record training milestones
    fn check_milestones(&mut self, iteration: usize, result: &OptimizationResult) {
        let variance_thresholds = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6];
        
        for &threshold in &variance_thresholds {
            if result.current_variance <= threshold && 
               !self.training_history.milestones.iter().any(|m| m.name.contains(&threshold.to_string())) {
                
                self.training_history.milestones.push(TrainingMilestone {
                    name: format!("Variance below {:.0e}", threshold),
                    iteration,
                    metric_value: result.current_variance,
                    timestamp: chrono::Utc::now(),
                });
            }
        }
        
        // Convergence rate milestones
        if result.convergence_rate > 0.1 && 
           !self.training_history.milestones.iter().any(|m| m.name.contains("High convergence rate")) {
            
            self.training_history.milestones.push(TrainingMilestone {
                name: "High convergence rate achieved".to_string(),
                iteration,
                metric_value: result.convergence_rate,
                timestamp: chrono::Utc::now(),
            });
        }
    }
}

impl Default for NetworkParams {
    fn default() -> Self {
        Self {
            initial_nodes: 10,
            coordinate_dimensions: 3,
            enable_cross_modal: true,
            enable_meta_info: true,
            random_seed: Some(42),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_network_creation() {
        let config = SEntropyConfig::default();
        let network = SEntropyNetwork::new(config);
        assert!(network.is_ok());
        
        let net = network.unwrap();
        assert_eq!(net.state().active_nodes, 10); // Default initial nodes
        assert!(!net.state().is_trained);
        assert!(!net.state().converged);
    }

    #[test]
    fn test_network_with_params() {
        let config = SEntropyConfig::default();
        let params = NetworkParams {
            initial_nodes: 20,
            coordinate_dimensions: 3,
            enable_cross_modal: true,
            enable_meta_info: false,
            random_seed: Some(123),
        };
        
        let network = SEntropyNetwork::with_params(config, params);
        assert!(network.is_ok());
        
        let net = network.unwrap();
        assert_eq!(net.state().active_nodes, 20);
    }

    #[test]
    fn test_network_state_initialization() {
        let config = SEntropyConfig::default();
        let network = SEntropyNetwork::new(config).unwrap();
        let state = network.state();
        
        assert_eq!(state.iteration, 0);
        assert_eq!(state.current_variance, f64::INFINITY);
        assert!(!state.converged);
        assert!(!state.is_trained);
        assert!(!state.cross_modal_integrated);
        assert!(!state.meta_info_extracted);
    }

    #[test]
    fn test_performance_metrics_initialization() {
        let config = SEntropyConfig::default();
        let network = SEntropyNetwork::new(config).unwrap();
        let metrics = &network.state().performance_metrics;
        
        assert_eq!(metrics.training_time_seconds, 0.0);
        assert_eq!(metrics.total_operations, 0);
        assert_eq!(metrics.complexity_reduction_factor, 0.0);
    }
}
