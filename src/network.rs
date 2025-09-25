//! Complete S-Entropy Bayesian Neural Network integration.
//!
//! This module provides the high-level interface for the S-Entropy Bayesian Neural Network,
//! integrating all components: tri-dimensional processing, variance minimization,
//! belief propagation, cross-modal convergence, and meta-information extraction.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use rayon::prelude::*;

use crate::config::{SEntropyConfig, NetworkArchitecture, TrainingStrategy};
use crate::coordinates::{SEntropyCoordinate, Modality, ModalityMapping};
use crate::error::{Result, SEntropyError};
use crate::processing::{TriDimensionalNode, NodeNetwork, NetworkStats, ProcessingResult};
use crate::variance::{VarianceMinimizer, MinimizationTarget, MinimizationResult, MinimizationStats};
use crate::belief::{BeliefPropagator, PropagationResult, NodeBelief, PropagationStats};

/// Complete S-Entropy Bayesian Neural Network
#[derive(Debug)]
pub struct SEntropyBayesianNetwork {
    /// Network configuration
    config: SEntropyConfig,
    
    /// Core processing network
    processing_network: NodeNetwork,
    
    /// Variance minimization engine
    variance_minimizer: VarianceMinimizer,
    
    /// Belief propagation system
    belief_propagator: BeliefPropagator,
    
    /// Network state and metadata
    network_state: NetworkState,
    
    /// Performance metrics
    performance_metrics: NetworkPerformanceMetrics,
    
    /// Training and optimization state
    training_state: TrainingState,
    
    /// Cross-modal coordination mappings
    modality_mappings: HashMap<(Modality, Modality), ModalityMapping>,
}

/// Current state of the S-Entropy network
#[derive(Debug, Clone)]
pub struct NetworkState {
    /// Training phase
    pub current_phase: NetworkPhase,
    
    /// Current training epoch
    pub epoch: usize,
    
    /// Total training iterations performed
    pub iterations: usize,
    
    /// Whether network has converged
    pub converged: bool,
    
    /// Current learning rate
    pub learning_rate: f64,
    
    /// Network energy (sum of all variances)
    pub network_energy: f64,
    
    /// Cross-modal convergence score
    pub cross_modal_score: f64,
    
    /// Last major update timestamp
    pub last_update: chrono::DateTime<chrono::Utc>,
    
    /// Current network capacity utilization
    pub capacity_utilization: f64,
    
    /// Active modalities in the network
    pub active_modalities: Vec<Modality>,
}

/// Training phases for the network
#[derive(Debug, Clone, PartialEq)]
pub enum NetworkPhase {
    /// Network initialization
    Initialization,
    
    /// Pre-training phase
    PreTraining,
    
    /// Main training phase
    Training,
    
    /// Fine-tuning phase
    FineTuning,
    
    /// Inference/prediction phase
    Inference,
    
    /// Network expansion phase
    Expansion,
    
    /// Cross-modal alignment phase
    CrossModalAlignment,
    
    /// Validation phase
    Validation,
    
    /// Completed/idle
    Idle,
}

/// Comprehensive performance metrics for the network
#[derive(Debug, Clone, Default)]
pub struct NetworkPerformanceMetrics {
    /// Processing performance metrics
    pub processing_metrics: NetworkStats,
    
    /// Variance minimization metrics
    pub variance_metrics: MinimizationStats,
    
    /// Belief propagation metrics
    pub belief_metrics: PropagationStats,
    
    /// Overall network accuracy
    pub overall_accuracy: f64,
    
    /// Prediction confidence
    pub prediction_confidence: f64,
    
    /// Training loss history
    pub loss_history: Vec<f64>,
    
    /// Validation accuracy history
    pub validation_accuracy_history: Vec<f64>,
    
    /// Cross-modal integration success rate
    pub cross_modal_success_rate: f64,
    
    /// Memory usage in bytes
    pub memory_usage_bytes: usize,
    
    /// Processing throughput (samples per second)
    pub throughput_samples_per_sec: f64,
    
    /// Energy efficiency (accuracy per unit energy)
    pub energy_efficiency: f64,
    
    /// Convergence stability measure
    pub convergence_stability: f64,
}

/// Training state for the network
#[derive(Debug, Clone)]
pub struct TrainingState {
    /// Training strategy being used
    pub strategy: TrainingStrategy,
    
    /// Current batch size
    pub batch_size: usize,
    
    /// Training data statistics
    pub data_stats: DataStatistics,
    
    /// Optimization state
    pub optimizer_state: OptimizerState,
    
    /// Early stopping state
    pub early_stopping: EarlyStoppingState,
    
    /// Learning rate schedule state
    pub learning_schedule: LearningScheduleState,
    
    /// Training history
    pub training_history: TrainingHistory,
}

/// Statistics about training data
#[derive(Debug, Clone)]
pub struct DataStatistics {
    /// Number of training samples seen
    pub total_samples: usize,
    
    /// Number of unique modalities in data
    pub modality_count: usize,
    
    /// Input dimensionality
    pub input_dimensions: usize,
    
    /// Output dimensionality
    pub output_dimensions: usize,
    
    /// Data distribution statistics
    pub distribution_stats: DistributionStats,
}

/// Distribution statistics for input data
#[derive(Debug, Clone)]
pub struct DistributionStats {
    /// Mean values per dimension
    pub means: Array1<f64>,
    
    /// Standard deviations per dimension
    pub std_devs: Array1<f64>,
    
    /// Minimum values per dimension
    pub mins: Array1<f64>,
    
    /// Maximum values per dimension
    pub maxs: Array1<f64>,
    
    /// Skewness per dimension
    pub skewness: Array1<f64>,
}

/// Optimizer state for training
#[derive(Debug, Clone)]
pub struct OptimizerState {
    /// Current gradient estimates
    pub gradient_estimates: HashMap<usize, Array1<f64>>,
    
    /// Momentum terms
    pub momentum_terms: HashMap<usize, Array1<f64>>,
    
    /// Second moment estimates (for Adam)
    pub second_moments: HashMap<usize, Array1<f64>>,
    
    /// Iteration count for bias correction
    pub iteration_count: usize,
    
    /// Gradient clipping threshold
    pub gradient_clip_threshold: f64,
}

/// Early stopping state
#[derive(Debug, Clone)]
pub struct EarlyStoppingState {
    /// Whether early stopping is enabled
    pub enabled: bool,
    
    /// Patience (epochs without improvement)
    pub patience: usize,
    
    /// Current wait count
    pub wait_count: usize,
    
    /// Best validation score seen
    pub best_score: f64,
    
    /// Whether early stopping has been triggered
    pub triggered: bool,
}

/// Learning rate schedule state
#[derive(Debug, Clone)]
pub struct LearningScheduleState {
    /// Initial learning rate
    pub initial_lr: f64,
    
    /// Current learning rate
    pub current_lr: f64,
    
    /// Learning rate decay factor
    pub decay_factor: f64,
    
    /// Epochs between decay
    pub decay_epochs: usize,
    
    /// Last decay epoch
    pub last_decay_epoch: usize,
    
    /// Minimum learning rate
    pub min_lr: f64,
}

/// Training history tracking
#[derive(Debug, Clone)]
pub struct TrainingHistory {
    /// Loss per epoch
    pub epoch_losses: Vec<f64>,
    
    /// Accuracy per epoch
    pub epoch_accuracies: Vec<f64>,
    
    /// Learning rate per epoch
    pub epoch_learning_rates: Vec<f64>,
    
    /// Training time per epoch
    pub epoch_times_ms: Vec<f64>,
    
    /// Network energy per epoch
    pub epoch_energies: Vec<f64>,
    
    /// Cross-modal scores per epoch
    pub epoch_cross_modal_scores: Vec<f64>,
}

/// Training configuration for the network
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    /// Number of training epochs
    pub epochs: usize,
    
    /// Batch size for training
    pub batch_size: usize,
    
    /// Initial learning rate
    pub learning_rate: f64,
    
    /// Training strategy
    pub strategy: TrainingStrategy,
    
    /// Validation split ratio
    pub validation_split: f64,
    
    /// Enable early stopping
    pub early_stopping: bool,
    
    /// Early stopping patience
    pub early_stopping_patience: usize,
    
    /// Enable learning rate scheduling
    pub lr_scheduling: bool,
    
    /// Learning rate decay factor
    pub lr_decay_factor: f64,
    
    /// Save checkpoints during training
    pub save_checkpoints: bool,
    
    /// Checkpoint save frequency (epochs)
    pub checkpoint_frequency: usize,
}

/// Prediction result from the network
#[derive(Debug, Clone)]
pub struct PredictionResult {
    /// Predicted S-entropy coordinates
    pub predictions: Vec<SEntropyCoordinate>,
    
    /// Prediction confidence scores
    pub confidences: Vec<f64>,
    
    /// Uncertainty estimates
    pub uncertainties: Vec<f64>,
    
    /// Cross-modal consistency scores
    pub consistency_scores: Vec<f64>,
    
    /// Processing time in milliseconds
    pub processing_time_ms: f64,
    
    /// Node-level predictions
    pub node_predictions: Vec<NodePrediction>,
    
    /// Meta-information extracted during prediction
    pub extracted_meta: HashMap<usize, crate::belief::MetaInformation>,
}

/// Individual node prediction
#[derive(Debug, Clone)]
pub struct NodePrediction {
    /// Node ID
    pub node_id: usize,
    
    /// Node's prediction coordinates
    pub prediction: SEntropyCoordinate,
    
    /// Node's confidence
    pub confidence: f64,
    
    /// Node's contribution to final prediction
    pub contribution_weight: f64,
    
    /// Processing time for this node
    pub node_processing_time_ms: f64,
}

/// Training result
#[derive(Debug, Clone)]
pub struct TrainingResult {
    /// Whether training converged
    pub converged: bool,
    
    /// Final training loss
    pub final_loss: f64,
    
    /// Final validation accuracy
    pub final_accuracy: f64,
    
    /// Number of epochs completed
    pub epochs_completed: usize,
    
    /// Total training time
    pub total_training_time_ms: f64,
    
    /// Training history
    pub history: TrainingHistory,
    
    /// Final network state
    pub final_network_state: NetworkState,
    
    /// Performance metrics
    pub performance_metrics: NetworkPerformanceMetrics,
}

/// Evaluation metrics for the network
#[derive(Debug, Clone)]
pub struct EvaluationMetrics {
    /// Mean Squared Error
    pub mse: f64,
    
    /// Mean Absolute Error
    pub mae: f64,
    
    /// R-squared coefficient
    pub r_squared: f64,
    
    /// Cross-modal consistency score
    pub cross_modal_consistency: f64,
    
    /// Prediction stability
    pub prediction_stability: f64,
    
    /// Computational efficiency
    pub computational_efficiency: f64,
    
    /// Memory efficiency
    pub memory_efficiency: f64,
    
    /// Inference speed (predictions per second)
    pub inference_speed: f64,
}

impl SEntropyBayesianNetwork {
    /// Create a new S-Entropy Bayesian Neural Network
    pub fn new(config: SEntropyConfig) -> Result<Self> {
        // Initialize core processing network
        let processing_network = NodeNetwork::new(&config)?;
        
        // Initialize variance minimization engine
        let variance_minimizer = VarianceMinimizer::new(&config);
        
        // Initialize belief propagation system
        let belief_propagator = BeliefPropagator::new(&config);
        
        // Initialize network state
        let network_state = NetworkState {
            current_phase: NetworkPhase::Initialization,
            epoch: 0,
            iterations: 0,
            converged: false,
            learning_rate: config.optimization.learning_rate,
            network_energy: f64::INFINITY,
            cross_modal_score: 0.0,
            last_update: chrono::Utc::now(),
            capacity_utilization: 0.0,
            active_modalities: vec![Modality::Generic],
        };
        
        // Initialize training state
        let training_state = TrainingState {
            strategy: config.training.strategy.clone(),
            batch_size: config.training.batch_size,
            data_stats: DataStatistics::default(),
            optimizer_state: OptimizerState::new(),
            early_stopping: EarlyStoppingState::new(&config),
            learning_schedule: LearningScheduleState::new(&config),
            training_history: TrainingHistory::new(),
        };
        
        // Initialize modality mappings
        let modality_mappings = HashMap::new();
        
        Ok(Self {
            config,
            processing_network,
            variance_minimizer,
            belief_propagator,
            network_state,
            performance_metrics: NetworkPerformanceMetrics::default(),
            training_state,
            modality_mappings,
        })
    }
    
    /// Train the network on provided data
    pub fn train(
        &mut self,
        training_data: &Array2<f64>,
        target_coordinates: &[SEntropyCoordinate],
        config: &TrainingConfig,
    ) -> Result<TrainingResult> {
        let start_time = std::time::Instant::now();
        
        // Initialize training
        self.initialize_training(training_data, target_coordinates, config)?;
        
        // Main training loop
        for epoch in 0..config.epochs {
            self.network_state.epoch = epoch;
            self.network_state.current_phase = NetworkPhase::Training;
            
            let epoch_start = std::time::Instant::now();
            
            // Train one epoch
            let epoch_loss = self.train_epoch(training_data, target_coordinates, config)?;
            
            // Validate if validation data is available
            let epoch_accuracy = self.validate_epoch(training_data, target_coordinates)?;
            
            // Update learning rate schedule
            self.update_learning_rate(epoch)?;
            
            // Record training history
            let epoch_time = epoch_start.elapsed().as_millis() as f64;
            self.record_epoch_results(epoch_loss, epoch_accuracy, epoch_time)?;
            
            // Check early stopping
            if self.check_early_stopping(epoch_accuracy)? {
                println!("Early stopping triggered at epoch {}", epoch);
                break;
            }
            
            // Save checkpoint if configured
            if config.save_checkpoints && epoch % config.checkpoint_frequency == 0 {
                self.save_checkpoint(epoch)?;
            }
            
            // Check convergence
            if self.check_training_convergence()? {
                self.network_state.converged = true;
                println!("Training converged at epoch {}", epoch);
                break;
            }
        }
        
        // Finalize training
        let total_time = start_time.elapsed().as_millis() as f64;
        self.network_state.current_phase = NetworkPhase::Idle;
        
        Ok(TrainingResult {
            converged: self.network_state.converged,
            final_loss: self.training_state.training_history.epoch_losses.last().copied().unwrap_or(f64::INFINITY),
            final_accuracy: self.training_state.training_history.epoch_accuracies.last().copied().unwrap_or(0.0),
            epochs_completed: self.network_state.epoch,
            total_training_time_ms: total_time,
            history: self.training_state.training_history.clone(),
            final_network_state: self.network_state.clone(),
            performance_metrics: self.performance_metrics.clone(),
        })
    }
    
    /// Make predictions on new data
    pub fn predict(&mut self, input_data: &Array2<f64>) -> Result<PredictionResult> {
        let start_time = std::time::Instant::now();
        self.network_state.current_phase = NetworkPhase::Inference;
        
        // Process data through the network
        let processing_results = self.processing_network.process(input_data)?;
        
        // Extract predictions from processing results
        let n_samples = input_data.nrows();
        let mut predictions = Vec::with_capacity(n_samples);
        let mut confidences = Vec::with_capacity(n_samples);
        let mut uncertainties = Vec::with_capacity(n_samples);
        let mut consistency_scores = Vec::with_capacity(n_samples);
        let mut node_predictions = Vec::new();
        
        // Convert network outputs to S-entropy coordinates
        for sample_idx in 0..n_samples {
            let sample_outputs = processing_results.row(sample_idx);
            
            // Aggregate node outputs into final prediction
            let (prediction, confidence, uncertainty, consistency) = 
                self.aggregate_node_outputs(&sample_outputs)?;
            
            predictions.push(prediction);
            confidences.push(confidence);
            uncertainties.push(uncertainty);
            consistency_scores.push(consistency);
            
            // Collect individual node predictions
            for (node_idx, &output) in sample_outputs.iter().enumerate() {
                if let Some(node) = self.processing_network.nodes.get(node_idx) {
                    node_predictions.push(NodePrediction {
                        node_id: node.id,
                        prediction: node.coordinate.clone(),
                        confidence: 1.0 - node.variance,
                        contribution_weight: output.abs(),
                        node_processing_time_ms: 1.0, // Placeholder
                    });
                }
            }
        }
        
        // Perform belief propagation for refined predictions
        let belief_results = self.belief_propagator.propagate_beliefs(
            &mut self.processing_network, 
            &predictions
        )?;
        
        let processing_time = start_time.elapsed().as_millis() as f64;
        
        Ok(PredictionResult {
            predictions,
            confidences,
            uncertainties,
            consistency_scores,
            processing_time_ms: processing_time,
            node_predictions,
            extracted_meta: belief_results.extracted_meta,
        })
    }
    
    /// Evaluate network performance on test data
    pub fn evaluate(
        &mut self,
        test_data: &Array2<f64>,
        true_coordinates: &[SEntropyCoordinate],
    ) -> Result<EvaluationMetrics> {
        // Make predictions
        let predictions = self.predict(test_data)?;
        
        // Calculate evaluation metrics
        let mse = self.calculate_mse(&predictions.predictions, true_coordinates)?;
        let mae = self.calculate_mae(&predictions.predictions, true_coordinates)?;
        let r_squared = self.calculate_r_squared(&predictions.predictions, true_coordinates)?;
        let cross_modal_consistency = predictions.consistency_scores.iter().sum::<f64>() / 
                                     predictions.consistency_scores.len() as f64;
        
        // Calculate stability by making multiple predictions and measuring variance
        let prediction_stability = self.calculate_prediction_stability(test_data)?;
        
        // Calculate efficiency metrics
        let computational_efficiency = test_data.nrows() as f64 / predictions.processing_time_ms * 1000.0;
        let memory_efficiency = self.calculate_memory_efficiency();
        let inference_speed = predictions.predictions.len() as f64 / 
                             (predictions.processing_time_ms / 1000.0);
        
        Ok(EvaluationMetrics {
            mse,
            mae,
            r_squared,
            cross_modal_consistency,
            prediction_stability,
            computational_efficiency,
            memory_efficiency,
            inference_speed,
        })
    }
    
    /// Add new nodes to expand the network capacity
    pub fn expand_network(&mut self, n_new_nodes: usize) -> Result<()> {
        self.network_state.current_phase = NetworkPhase::Expansion;
        
        // Expand the processing network
        self.processing_network.expand_nodes(n_new_nodes)?;
        
        // Update network state
        self.update_network_capacity()?;
        
        self.network_state.current_phase = NetworkPhase::Idle;
        Ok(())
    }
    
    /// Perform cross-modal alignment for multi-modal data
    pub fn align_cross_modal(&mut self, modal_data: &HashMap<Modality, Array2<f64>>) -> Result<()> {
        self.network_state.current_phase = NetworkPhase::CrossModalAlignment;
        
        // Extract modalities from data
        let modalities: Vec<Modality> = modal_data.keys().cloned().collect();
        self.network_state.active_modalities = modalities.clone();
        
        // Create modality mappings
        for i in 0..modalities.len() {
            for j in (i+1)..modalities.len() {
                let modality_pair = (modalities[i], modalities[j]);
                
                // Create mapping between modalities
                let mapping = self.create_modality_mapping(
                    modal_data.get(&modalities[i]).unwrap(),
                    modal_data.get(&modalities[j]).unwrap(),
                )?;
                
                self.modality_mappings.insert(modality_pair, mapping);
            }
        }
        
        // Update cross-modal score
        self.network_state.cross_modal_score = self.calculate_cross_modal_alignment_score()?;
        
        self.network_state.current_phase = NetworkPhase::Idle;
        Ok(())
    }
    
    /// Get comprehensive network statistics
    pub fn get_network_stats(&self) -> NetworkStatistics {
        NetworkStatistics {
            network_state: self.network_state.clone(),
            performance_metrics: self.performance_metrics.clone(),
            processing_stats: self.processing_network.get_stats(),
            variance_stats: self.variance_minimizer.get_stats(),
            belief_stats: self.belief_propagator.get_stats(),
            training_state: self.training_state.clone(),
            active_modalities: self.network_state.active_modalities.clone(),
        }
    }
    
    /// Save network state to file
    pub fn save_to_file(&self, path: &str) -> Result<()> {
        // Serialize network state (simplified implementation)
        let serialized = serde_json::to_string_pretty(&self.network_state)
            .map_err(|e| SEntropyError::io(format!("Failed to serialize network: {}", e)))?;
        
        std::fs::write(path, serialized)
            .map_err(|e| SEntropyError::io(format!("Failed to write to file: {}", e)))?;
        
        Ok(())
    }
    
    /// Load network state from file
    pub fn load_from_file(path: &str, config: SEntropyConfig) -> Result<Self> {
        let serialized = std::fs::read_to_string(path)
            .map_err(|e| SEntropyError::io(format!("Failed to read from file: {}", e)))?;
        
        let network_state: NetworkState = serde_json::from_str(&serialized)
            .map_err(|e| SEntropyError::io(format!("Failed to deserialize network: {}", e)))?;
        
        let mut network = Self::new(config)?;
        network.network_state = network_state;
        
        Ok(network)
    }
    
    // Private helper methods
    
    fn initialize_training(
        &mut self,
        training_data: &Array2<f64>,
        target_coordinates: &[SEntropyCoordinate],
        config: &TrainingConfig,
    ) -> Result<()> {
        // Initialize data statistics
        self.training_state.data_stats = self.calculate_data_statistics(training_data)?;
        
        // Set training parameters
        self.training_state.batch_size = config.batch_size;
        self.network_state.learning_rate = config.learning_rate;
        
        // Initialize optimizer state
        self.training_state.optimizer_state = OptimizerState::new();
        
        // Setup early stopping
        self.training_state.early_stopping.enabled = config.early_stopping;
        self.training_state.early_stopping.patience = config.early_stopping_patience;
        
        // Setup learning rate scheduling
        if config.lr_scheduling {
            self.training_state.learning_schedule.initial_lr = config.learning_rate;
            self.training_state.learning_schedule.current_lr = config.learning_rate;
            self.training_state.learning_schedule.decay_factor = config.lr_decay_factor;
        }
        
        println!("Training initialized with {} samples, {} target coordinates", 
                training_data.nrows(), target_coordinates.len());
        
        Ok(())
    }
    
    fn train_epoch(
        &mut self,
        training_data: &Array2<f64>,
        target_coordinates: &[SEntropyCoordinate],
        config: &TrainingConfig,
    ) -> Result<f64> {
        let mut total_loss = 0.0;
        let n_samples = training_data.nrows();
        let n_batches = (n_samples + config.batch_size - 1) / config.batch_size;
        
        for batch_idx in 0..n_batches {
            let batch_start = batch_idx * config.batch_size;
            let batch_end = (batch_start + config.batch_size).min(n_samples);
            
            // Get batch data
            let batch_data = training_data.slice(ndarray::s![batch_start..batch_end, ..]);
            let batch_targets = &target_coordinates[batch_start..batch_end];
            
            // Forward pass
            let batch_predictions = self.predict(&batch_data.to_owned())?;
            
            // Calculate loss
            let batch_loss = self.calculate_loss(&batch_predictions.predictions, batch_targets)?;
            total_loss += batch_loss;
            
            // Backward pass and optimization
            self.optimize_network(&batch_predictions, batch_targets)?;
            
            self.network_state.iterations += 1;
        }
        
        Ok(total_loss / n_batches as f64)
    }
    
    fn validate_epoch(
        &mut self,
        validation_data: &Array2<f64>,
        validation_targets: &[SEntropyCoordinate],
    ) -> Result<f64> {
        // Simple validation accuracy calculation
        let predictions = self.predict(validation_data)?;
        let accuracy = self.calculate_accuracy(&predictions.predictions, validation_targets)?;
        Ok(accuracy)
    }
    
    fn optimize_network(
        &mut self,
        predictions: &PredictionResult,
        targets: &[SEntropyCoordinate],
    ) -> Result<()> {
        // Create minimization targets for variance minimization
        let minimization_targets: Vec<MinimizationTarget> = targets.iter().map(|target| {
            MinimizationTarget {
                target_coordinates: target.clone(),
                dimensional_weights: Array1::from_vec(vec![1.0, 1.0, 1.0]),
                target_modality: Some(target.modality),
                constraints: vec![],
            }
        }).collect();
        
        // Perform variance minimization
        let minimization_results = self.variance_minimizer.minimize_network_variance(
            &mut self.processing_network.nodes,
            &minimization_targets,
        )?;
        
        // Update network based on minimization results
        for result in minimization_results {
            if result.converged {
                // Update performance metrics
                self.performance_metrics.variance_metrics = self.variance_minimizer.get_stats();
            }
        }
        
        Ok(())
    }
    
    fn update_learning_rate(&mut self, epoch: usize) -> Result<()> {
        if !self.training_state.learning_schedule.decay_factor.is_finite() {
            return Ok(());
        }
        
        let schedule = &mut self.training_state.learning_schedule;
        
        if schedule.decay_epochs > 0 && epoch > 0 && epoch % schedule.decay_epochs == 0 {
            let new_lr = schedule.current_lr * schedule.decay_factor;
            schedule.current_lr = new_lr.max(schedule.min_lr);
            schedule.last_decay_epoch = epoch;
            
            // Update network learning rate
            self.network_state.learning_rate = schedule.current_lr;
        }
        
        Ok(())
    }
    
    fn record_epoch_results(
        &mut self,
        epoch_loss: f64,
        epoch_accuracy: f64,
        epoch_time: f64,
    ) -> Result<()> {
        let history = &mut self.training_state.training_history;
        
        history.epoch_losses.push(epoch_loss);
        history.epoch_accuracies.push(epoch_accuracy);
        history.epoch_learning_rates.push(self.network_state.learning_rate);
        history.epoch_times_ms.push(epoch_time);
        history.epoch_energies.push(self.network_state.network_energy);
        history.epoch_cross_modal_scores.push(self.network_state.cross_modal_score);
        
        // Update performance metrics
        self.performance_metrics.loss_history.push(epoch_loss);
        self.performance_metrics.validation_accuracy_history.push(epoch_accuracy);
        
        Ok(())
    }
    
    fn check_early_stopping(&mut self, validation_accuracy: f64) -> Result<bool> {
        let early_stopping = &mut self.training_state.early_stopping;
        
        if !early_stopping.enabled {
            return Ok(false);
        }
        
        if validation_accuracy > early_stopping.best_score {
            early_stopping.best_score = validation_accuracy;
            early_stopping.wait_count = 0;
        } else {
            early_stopping.wait_count += 1;
        }
        
        if early_stopping.wait_count >= early_stopping.patience {
            early_stopping.triggered = true;
            return Ok(true);
        }
        
        Ok(false)
    }
    
    fn check_training_convergence(&self) -> Result<bool> {
        // Check if loss has stabilized
        let history = &self.training_state.training_history.epoch_losses;
        if history.len() < 10 {
            return Ok(false);
        }
        
        let recent_losses = &history[history.len()-5..];
        let loss_variance: f64 = {
            let mean = recent_losses.iter().sum::<f64>() / recent_losses.len() as f64;
            recent_losses.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / recent_losses.len() as f64
        };
        
        // Converged if loss variance is very small
        Ok(loss_variance < 1e-8)
    }
    
    fn save_checkpoint(&self, epoch: usize) -> Result<()> {
        let checkpoint_path = format!("checkpoint_epoch_{}.json", epoch);
        self.save_to_file(&checkpoint_path)?;
        println!("Checkpoint saved at epoch {} to {}", epoch, checkpoint_path);
        Ok(())
    }
    
    fn aggregate_node_outputs(
        &self,
        node_outputs: &ArrayView1<f64>,
    ) -> Result<(SEntropyCoordinate, f64, f64, f64)> {
        // Simple aggregation - in practice would be more sophisticated
        if node_outputs.len() == 0 {
            return Err(SEntropyError::network("No node outputs to aggregate"));
        }
        
        // Calculate weighted average based on output magnitudes
        let weights: Vec<f64> = node_outputs.iter().map(|&x| x.abs()).collect();
        let total_weight: f64 = weights.iter().sum();
        
        if total_weight == 0.0 {
            return Ok((
                SEntropyCoordinate::new(0.0, 0.0, 1.0, Modality::Generic),
                0.0,
                1.0,
                0.0
            ));
        }
        
        // Aggregate coordinates from nodes
        let mut avg_knowledge = 0.0;
        let mut avg_time = 0.0;
        let mut avg_entropy = 0.0;
        let mut total_confidence = 0.0;
        let mut total_uncertainty = 0.0;
        
        for (i, &output) in node_outputs.iter().enumerate() {
            if let Some(node) = self.processing_network.nodes.get(i) {
                let weight = weights[i] / total_weight;
                avg_knowledge += node.coordinate.knowledge * weight;
                avg_time += node.coordinate.time * weight;
                avg_entropy += node.coordinate.entropy * weight;
                total_confidence += (1.0 - node.variance) * weight;
                total_uncertainty += node.variance * weight;
            }
        }
        
        let prediction = SEntropyCoordinate::new(avg_knowledge, avg_time, avg_entropy, Modality::Generic);
        let consistency = 1.0 - (node_outputs.var(0.0) / (node_outputs.mean() + 1e-8).abs()).min(1.0);
        
        Ok((prediction, total_confidence, total_uncertainty, consistency))
    }
    
    fn calculate_data_statistics(&self, data: &Array2<f64>) -> Result<DataStatistics> {
        let n_samples = data.nrows();
        let n_features = data.ncols();
        
        let means = data.mean_axis(Axis(0)).unwrap();
        let std_devs = data.std_axis(Axis(0), 0.0);
        let mins = data.map_axis(Axis(0), |row| row.fold(f64::INFINITY, |acc, &x| acc.min(x)));
        let maxs = data.map_axis(Axis(0), |row| row.fold(f64::NEG_INFINITY, |acc, &x| acc.max(x)));
        let skewness = Array1::zeros(n_features); // Simplified
        
        Ok(DataStatistics {
            total_samples: n_samples,
            modality_count: 1, // Simplified
            input_dimensions: n_features,
            output_dimensions: 3, // S-space dimensions
            distribution_stats: DistributionStats {
                means,
                std_devs,
                mins,
                maxs,
                skewness,
            },
        })
    }
    
    fn calculate_loss(
        &self,
        predictions: &[SEntropyCoordinate],
        targets: &[SEntropyCoordinate],
    ) -> Result<f64> {
        if predictions.len() != targets.len() {
            return Err(SEntropyError::network("Prediction and target lengths don't match"));
        }
        
        let mut total_loss = 0.0;
        for (pred, target) in predictions.iter().zip(targets.iter()) {
            let knowledge_diff = (pred.knowledge - target.knowledge).powi(2);
            let time_diff = (pred.time - target.time).powi(2);
            let entropy_diff = (pred.entropy - target.entropy).powi(2);
            total_loss += knowledge_diff + time_diff + entropy_diff;
        }
        
        Ok(total_loss / predictions.len() as f64)
    }
    
    fn calculate_accuracy(
        &self,
        predictions: &[SEntropyCoordinate],
        targets: &[SEntropyCoordinate],
    ) -> Result<f64> {
        if predictions.len() != targets.len() {
            return Err(SEntropyError::network("Prediction and target lengths don't match"));
        }
        
        let mut correct = 0;
        let threshold = 0.1; // Accuracy threshold
        
        for (pred, target) in predictions.iter().zip(targets.iter()) {
            let distance = ((pred.knowledge - target.knowledge).powi(2) + 
                           (pred.time - target.time).powi(2) + 
                           (pred.entropy - target.entropy).powi(2)).sqrt();
            
            if distance < threshold {
                correct += 1;
            }
        }
        
        Ok(correct as f64 / predictions.len() as f64)
    }
    
    fn calculate_mse(
        &self,
        predictions: &[SEntropyCoordinate],
        targets: &[SEntropyCoordinate],
    ) -> Result<f64> {
        self.calculate_loss(predictions, targets) // MSE is the same as our loss function
    }
    
    fn calculate_mae(
        &self,
        predictions: &[SEntropyCoordinate],
        targets: &[SEntropyCoordinate],
    ) -> Result<f64> {
        if predictions.len() != targets.len() {
            return Err(SEntropyError::network("Prediction and target lengths don't match"));
        }
        
        let mut total_error = 0.0;
        for (pred, target) in predictions.iter().zip(targets.iter()) {
            let knowledge_error = (pred.knowledge - target.knowledge).abs();
            let time_error = (pred.time - target.time).abs();
            let entropy_error = (pred.entropy - target.entropy).abs();
            total_error += knowledge_error + time_error + entropy_error;
        }
        
        Ok(total_error / (predictions.len() * 3) as f64)
    }
    
    fn calculate_r_squared(
        &self,
        predictions: &[SEntropyCoordinate],
        targets: &[SEntropyCoordinate],
    ) -> Result<f64> {
        if predictions.len() != targets.len() {
            return Err(SEntropyError::network("Prediction and target lengths don't match"));
        }
        
        // Calculate means
        let mean_knowledge = targets.iter().map(|t| t.knowledge).sum::<f64>() / targets.len() as f64;
        let mean_time = targets.iter().map(|t| t.time).sum::<f64>() / targets.len() as f64;
        let mean_entropy = targets.iter().map(|t| t.entropy).sum::<f64>() / targets.len() as f64;
        
        // Calculate sum of squares
        let mut ss_res = 0.0;
        let mut ss_tot = 0.0;
        
        for (pred, target) in predictions.iter().zip(targets.iter()) {
            // Residual sum of squares
            ss_res += (target.knowledge - pred.knowledge).powi(2) + 
                     (target.time - pred.time).powi(2) + 
                     (target.entropy - pred.entropy).powi(2);
            
            // Total sum of squares
            ss_tot += (target.knowledge - mean_knowledge).powi(2) + 
                     (target.time - mean_time).powi(2) + 
                     (target.entropy - mean_entropy).powi(2);
        }
        
        if ss_tot == 0.0 {
            Ok(1.0) // Perfect fit if no variance in targets
        } else {
            Ok(1.0 - ss_res / ss_tot)
        }
    }
    
    fn calculate_prediction_stability(&mut self, test_data: &Array2<f64>) -> Result<f64> {
        // Make multiple predictions and calculate variance
        let n_runs = 5;
        let mut prediction_sets = Vec::new();
        
        for _ in 0..n_runs {
            let predictions = self.predict(test_data)?;
            prediction_sets.push(predictions.predictions);
        }
        
        // Calculate variance across prediction sets
        let mut total_variance = 0.0;
        let n_samples = test_data.nrows();
        
        for sample_idx in 0..n_samples {
            let sample_predictions: Vec<_> = prediction_sets.iter()
                .map(|ps| &ps[sample_idx])
                .collect();
            
            let variance = self.calculate_coordinate_variance(&sample_predictions);
            total_variance += variance;
        }
        
        let stability = 1.0 / (1.0 + total_variance / n_samples as f64);
        Ok(stability)
    }
    
    fn calculate_coordinate_variance(&self, coordinates: &[&SEntropyCoordinate]) -> f64 {
        if coordinates.is_empty() {
            return 0.0;
        }
        
        let n = coordinates.len() as f64;
        
        // Calculate means
        let mean_knowledge = coordinates.iter().map(|c| c.knowledge).sum::<f64>() / n;
        let mean_time = coordinates.iter().map(|c| c.time).sum::<f64>() / n;
        let mean_entropy = coordinates.iter().map(|c| c.entropy).sum::<f64>() / n;
        
        // Calculate variance
        let variance_knowledge = coordinates.iter()
            .map(|c| (c.knowledge - mean_knowledge).powi(2))
            .sum::<f64>() / n;
        let variance_time = coordinates.iter()
            .map(|c| (c.time - mean_time).powi(2))
            .sum::<f64>() / n;
        let variance_entropy = coordinates.iter()
            .map(|c| (c.entropy - mean_entropy).powi(2))
            .sum::<f64>() / n;
        
        variance_knowledge + variance_time + variance_entropy
    }
    
    fn calculate_memory_efficiency(&self) -> f64 {
        // Simplified memory efficiency calculation
        let estimated_memory = self.processing_network.nodes.len() * 1000; // Rough estimate
        1e6 / estimated_memory.max(1) as f64 // Efficiency as inverse of memory usage
    }
    
    fn update_network_capacity(&mut self) -> Result<()> {
        let total_nodes = self.processing_network.nodes.len();
        let active_nodes = self.processing_network.nodes.iter()
            .filter(|n| n.state.is_active)
            .count();
        
        self.network_state.capacity_utilization = active_nodes as f64 / total_nodes as f64;
        
        // Update network energy
        self.network_state.network_energy = self.processing_network.nodes.iter()
            .map(|n| n.variance)
            .sum();
        
        Ok(())
    }
    
    fn create_modality_mapping(
        &self,
        data1: &Array2<f64>,
        data2: &Array2<f64>,
    ) -> Result<ModalityMapping> {
        // Simplified modality mapping creation
        // In practice, this would involve learning transformations between modalities
        
        Ok(ModalityMapping {
            source_modality: Modality::Generic,
            target_modality: Modality::Generic,
            transformation_matrix: Array2::eye(data1.ncols().min(data2.ncols())),
            confidence: 0.8,
            learned_from_samples: data1.nrows().min(data2.nrows()),
        })
    }
    
    fn calculate_cross_modal_alignment_score(&self) -> Result<f64> {
        // Calculate alignment score based on modality mappings
        let mut total_confidence = 0.0;
        let n_mappings = self.modality_mappings.len();
        
        for mapping in self.modality_mappings.values() {
            total_confidence += mapping.confidence;
        }
        
        if n_mappings > 0 {
            Ok(total_confidence / n_mappings as f64)
        } else {
            Ok(0.0)
        }
    }
}

/// Comprehensive network statistics
#[derive(Debug, Clone)]
pub struct NetworkStatistics {
    /// Current network state
    pub network_state: NetworkState,
    
    /// Performance metrics
    pub performance_metrics: NetworkPerformanceMetrics,
    
    /// Processing network statistics
    pub processing_stats: NetworkStats,
    
    /// Variance minimization statistics
    pub variance_stats: MinimizationStats,
    
    /// Belief propagation statistics
    pub belief_stats: PropagationStats,
    
    /// Training state
    pub training_state: TrainingState,
    
    /// Active modalities
    pub active_modalities: Vec<Modality>,
}

// Default implementations and helper functions

impl Default for DataStatistics {
    fn default() -> Self {
        Self {
            total_samples: 0,
            modality_count: 1,
            input_dimensions: 0,
            output_dimensions: 3,
            distribution_stats: DistributionStats {
                means: Array1::zeros(0),
                std_devs: Array1::zeros(0),
                mins: Array1::zeros(0),
                maxs: Array1::zeros(0),
                skewness: Array1::zeros(0),
            },
        }
    }
}

impl OptimizerState {
    fn new() -> Self {
        Self {
            gradient_estimates: HashMap::new(),
            momentum_terms: HashMap::new(),
            second_moments: HashMap::new(),
            iteration_count: 0,
            gradient_clip_threshold: 1.0,
        }
    }
}

impl EarlyStoppingState {
    fn new(config: &SEntropyConfig) -> Self {
        Self {
            enabled: config.optimization.early_stopping.enabled,
            patience: config.optimization.early_stopping.patience,
            wait_count: 0,
            best_score: f64::NEG_INFINITY,
            triggered: false,
        }
    }
}

impl LearningScheduleState {
    fn new(config: &SEntropyConfig) -> Self {
        Self {
            initial_lr: config.optimization.learning_rate,
            current_lr: config.optimization.learning_rate,
            decay_factor: config.optimization.learning_rate_decay,
            decay_epochs: 10, // Default decay every 10 epochs
            last_decay_epoch: 0,
            min_lr: 1e-6,
        }
    }
}

impl TrainingHistory {
    fn new() -> Self {
        Self {
            epoch_losses: Vec::new(),
            epoch_accuracies: Vec::new(),
            epoch_learning_rates: Vec::new(),
            epoch_times_ms: Vec::new(),
            epoch_energies: Vec::new(),
            epoch_cross_modal_scores: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SEntropyConfig;
    use crate::coordinates::{SEntropyCoordinate, Modality};

    #[test]
    fn test_network_creation() {
        let config = SEntropyConfig::default();
        let network = SEntropyBayesianNetwork::new(config);
        
        assert!(network.is_ok());
        let net = network.unwrap();
        assert_eq!(net.network_state.current_phase, NetworkPhase::Initialization);
        assert_eq!(net.network_state.epoch, 0);
        assert!(!net.network_state.converged);
    }

    #[test]
    fn test_prediction() {
        let config = SEntropyConfig::default();
        let mut network = SEntropyBayesianNetwork::new(config).unwrap();
        
        let test_data = Array2::from_shape_vec((5, 10), (0..50).map(|x| x as f64 / 50.0).collect()).unwrap();
        let predictions = network.predict(&test_data);
        
        assert!(predictions.is_ok());
        let pred_result = predictions.unwrap();
        assert_eq!(pred_result.predictions.len(), 5);
        assert_eq!(pred_result.confidences.len(), 5);
    }

    #[test]
    fn test_training_configuration() {
        let config = TrainingConfig {
            epochs: 10,
            batch_size: 32,
            learning_rate: 0.001,
            strategy: TrainingStrategy::Standard,
            validation_split: 0.2,
            early_stopping: true,
            early_stopping_patience: 5,
            lr_scheduling: true,
            lr_decay_factor: 0.95,
            save_checkpoints: false,
            checkpoint_frequency: 5,
        };
        
        assert_eq!(config.epochs, 10);
        assert_eq!(config.batch_size, 32);
        assert!(config.early_stopping);
    }

    #[test]
    fn test_evaluation_metrics_calculation() {
        let config = SEntropyConfig::default();
        let network = SEntropyBayesianNetwork::new(config).unwrap();
        
        let predictions = vec![
            SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic),
            SEntropyCoordinate::new(1.1, 2.1, 3.1, Modality::Generic),
        ];
        
        let targets = vec![
            SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic),
            SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic),
        ];
        
        let mse = network.calculate_mse(&predictions, &targets).unwrap();
        assert!(mse >= 0.0);
        
        let mae = network.calculate_mae(&predictions, &targets).unwrap();
        assert!(mae >= 0.0);
        
        let accuracy = network.calculate_accuracy(&predictions, &targets).unwrap();
        assert!(accuracy >= 0.0 && accuracy <= 1.0);
    }

    #[test]
    fn test_network_expansion() {
        let config = SEntropyConfig::default();
        let mut network = SEntropyBayesianNetwork::new(config).unwrap();
        
        let initial_node_count = network.processing_network.nodes.len();
        let expansion_result = network.expand_network(5);
        
        assert!(expansion_result.is_ok());
        assert_eq!(network.processing_network.nodes.len(), initial_node_count + 5);
    }

    #[test]
    fn test_cross_modal_alignment() {
        let config = SEntropyConfig::default();
        let mut network = SEntropyBayesianNetwork::new(config).unwrap();
        
        let mut modal_data = HashMap::new();
        modal_data.insert(Modality::Visual, Array2::from_shape_vec((10, 5), (0..50).map(|x| x as f64).collect()).unwrap());
        modal_data.insert(Modality::Auditory, Array2::from_shape_vec((10, 5), (0..50).map(|x| x as f64).collect()).unwrap());
        
        let alignment_result = network.align_cross_modal(&modal_data);
        assert!(alignment_result.is_ok());
        
        assert_eq!(network.network_state.active_modalities.len(), 2);
        assert!(network.modality_mappings.len() > 0);
    }
}
