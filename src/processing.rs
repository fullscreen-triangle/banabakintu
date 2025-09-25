//! Tri-dimensional processing nodes and network implementation.
//!
//! This module implements the core tri-dimensional processing architecture that
//! operates simultaneously across knowledge, time, and entropy dimensions with
//! XOR combination of outputs.

use ndarray::{Array1, Array2, ArrayView1};
use serde::{Deserialize, Serialize};
use rand::{thread_rng, Rng};
use rayon::prelude::*;

use crate::config::{SEntropyConfig, ActivationFunction, CombinationOperator, ComplexityAssessment};
use crate::coordinates::{SEntropyCoordinate, Modality};
use crate::error::{Result, SEntropyError, ProcessingDimension};

/// Tri-dimensional processing node that operates across knowledge, time, and entropy dimensions
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriDimensionalNode {
    /// Node unique identifier
    pub id: usize,
    
    /// Current S-entropy coordinate position
    pub coordinate: SEntropyCoordinate,
    
    /// Processing weights for each dimension
    pub weights: DimensionalWeights,
    
    /// Activation functions for each dimension
    pub activations: DimensionalActivations,
    
    /// Node processing state
    pub state: NodeState,
    
    /// Node performance metrics
    pub metrics: NodeMetrics,
    
    /// Node configuration
    pub config: NodeConfig,
}

/// Processing weights for each dimension
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionalWeights {
    /// Knowledge dimension weights
    pub knowledge: Array1<f64>,
    
    /// Time dimension weights
    pub time: Array1<f64>,
    
    /// Entropy dimension weights
    pub entropy: Array1<f64>,
}

/// Activation functions for each dimension
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionalActivations {
    /// Knowledge dimension activation function
    pub knowledge: ActivationFunction,
    
    /// Time dimension activation function
    pub time: ActivationFunction,
    
    /// Entropy dimension activation function
    pub entropy: ActivationFunction,
}

/// Node processing state
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeState {
    /// Current activation level
    pub activation_level: f64,
    
    /// Processing capacity utilization
    pub capacity_utilization: f64,
    
    /// Whether node is currently active
    pub is_active: bool,
    
    /// Number of processing steps performed
    pub processing_steps: u64,
    
    /// Last update timestamp
    pub last_update: chrono::DateTime<chrono::Utc>,
    
    /// Dimensional processing states
    pub dimensional_states: DimensionalStates,
}

/// Processing states for each dimension
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionalStates {
    /// Knowledge dimension state
    pub knowledge: DimensionState,
    
    /// Time dimension state
    pub time: DimensionState,
    
    /// Entropy dimension state
    pub entropy: DimensionState,
}

/// Individual dimension processing state
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionState {
    /// Current output value
    pub output: f64,
    
    /// Processing efficiency (0.0 to 1.0)
    pub efficiency: f64,
    
    /// Whether this dimension is saturated
    pub saturated: bool,
    
    /// Number of activations
    pub activation_count: u64,
}

/// Node performance metrics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NodeMetrics {
    /// Total processing time in milliseconds
    pub total_processing_time_ms: f64,
    
    /// Average processing time per input
    pub avg_processing_time_ms: f64,
    
    /// Successful processing operations
    pub successful_operations: u64,
    
    /// Failed processing operations
    pub failed_operations: u64,
    
    /// XOR combination accuracy
    pub xor_accuracy: f64,
    
    /// Memory usage in bytes
    pub memory_usage_bytes: usize,
    
    /// Processing throughput (operations per second)
    pub throughput_ops_per_sec: f64,
}

/// Node configuration parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    /// Enable simultaneous processing across dimensions
    pub enable_simultaneous: bool,
    
    /// Combination operator for dimensional outputs
    pub combination_operator: CombinationOperator,
    
    /// Processing precision threshold
    pub precision_threshold: f64,
    
    /// Maximum processing time per input (milliseconds)
    pub max_processing_time_ms: u64,
    
    /// Enable adaptive weight updates
    pub adaptive_weights: bool,
}

/// Network of tri-dimensional processing nodes
#[derive(Debug, Clone)]
pub struct NodeNetwork {
    /// All processing nodes in the network
    nodes: Vec<TriDimensionalNode>,
    
    /// Network topology (adjacency matrix)
    topology: Array2<f64>,
    
    /// Network configuration
    config: NetworkConfig,
    
    /// Network processing state
    state: NetworkState,
    
    /// Network performance metrics
    metrics: NetworkMetrics,
}

/// Network-level configuration
#[derive(Debug, Clone)]
pub struct NetworkConfig {
    /// Maximum number of nodes allowed
    pub max_nodes: usize,
    
    /// Node expansion strategy
    pub expansion_strategy: ExpansionStrategy,
    
    /// Parallel processing settings
    pub parallel_config: ParallelConfig,
    
    /// Network optimization settings
    pub optimization_config: OptimizationConfig,
}

/// Network processing state
#[derive(Debug, Clone, Default)]
pub struct NetworkState {
    /// Number of active nodes
    pub active_nodes: usize,
    
    /// Current network capacity utilization
    pub capacity_utilization: f64,
    
    /// Network processing load
    pub processing_load: f64,
    
    /// Whether network is in expansion mode
    pub expanding: bool,
    
    /// Last topology update
    pub last_topology_update: chrono::DateTime<chrono::Utc>,
}

/// Network performance metrics
#[derive(Debug, Clone, Default)]
pub struct NetworkMetrics {
    /// Total network processing time
    pub total_processing_time_ms: f64,
    
    /// Network throughput (samples per second)
    pub throughput_samples_per_sec: f64,
    
    /// Network efficiency (0.0 to 1.0)
    pub efficiency: f64,
    
    /// Node utilization distribution
    pub node_utilization_distribution: Vec<f64>,
    
    /// Processing error rate
    pub error_rate: f64,
}

/// Node expansion strategies
#[derive(Debug, Clone)]
pub enum ExpansionStrategy {
    /// Expand when capacity threshold is exceeded
    CapacityBased(f64),
    
    /// Expand when processing error rate is high
    ErrorBased(f64),
    
    /// Expand when processing time exceeds threshold
    LatencyBased(u64),
    
    /// Adaptive expansion based on multiple factors
    Adaptive,
}

/// Parallel processing configuration
#[derive(Debug, Clone)]
pub struct ParallelConfig {
    /// Number of threads for parallel processing
    pub n_threads: usize,
    
    /// Enable SIMD optimizations
    pub enable_simd: bool,
    
    /// Batch size for parallel processing
    pub batch_size: usize,
}

/// Optimization configuration for network
#[derive(Debug, Clone)]
pub struct OptimizationConfig {
    /// Enable weight optimization
    pub optimize_weights: bool,
    
    /// Enable topology optimization
    pub optimize_topology: bool,
    
    /// Optimization frequency (iterations)
    pub optimization_frequency: usize,
}

/// Processing result from a tri-dimensional node
#[derive(Debug, Clone)]
pub struct ProcessingResult {
    /// Final output after XOR combination
    pub output: f64,
    
    /// Individual dimensional outputs
    pub dimensional_outputs: DimensionalOutputs,
    
    /// Processing metadata
    pub metadata: ProcessingMetadata,
}

/// Outputs from each dimension
#[derive(Debug, Clone)]
pub struct DimensionalOutputs {
    /// Knowledge dimension output
    pub knowledge: f64,
    
    /// Time dimension output
    pub time: f64,
    
    /// Entropy dimension output
    pub entropy: f64,
}

/// Metadata about the processing operation
#[derive(Debug, Clone)]
pub struct ProcessingMetadata {
    /// Processing time in milliseconds
    pub processing_time_ms: f64,
    
    /// Node ID that performed the processing
    pub node_id: usize,
    
    /// Processing quality score
    pub quality_score: f64,
    
    /// Whether processing was successful
    pub successful: bool,
}

impl TriDimensionalNode {
    /// Create a new tri-dimensional processing node
    pub fn new(
        id: usize, 
        coordinate: SEntropyCoordinate, 
        config: &SEntropyConfig
    ) -> Result<Self> {
        // Initialize dimensional weights
        let weight_size = 10; // Default weight vector size
        let weights = DimensionalWeights {
            knowledge: Array1::from_vec((0..weight_size).map(|_| thread_rng().gen::<f64>() - 0.5).collect()),
            time: Array1::from_vec((0..weight_size).map(|_| thread_rng().gen::<f64>() - 0.5).collect()),
            entropy: Array1::from_vec((0..weight_size).map(|_| thread_rng().gen::<f64>() - 0.5).collect()),
        };
        
        // Initialize activation functions
        let activations = DimensionalActivations {
            knowledge: config.processing.dimensions.knowledge_activation.clone(),
            time: config.processing.dimensions.time_activation.clone(),
            entropy: config.processing.dimensions.entropy_activation.clone(),
        };
        
        // Initialize node state
        let state = NodeState {
            activation_level: 0.0,
            capacity_utilization: 0.0,
            is_active: true,
            processing_steps: 0,
            last_update: chrono::Utc::now(),
            dimensional_states: DimensionalStates {
                knowledge: DimensionState {
                    output: 0.0,
                    efficiency: 1.0,
                    saturated: false,
                    activation_count: 0,
                },
                time: DimensionState {
                    output: 0.0,
                    efficiency: 1.0,
                    saturated: false,
                    activation_count: 0,
                },
                entropy: DimensionState {
                    output: 0.0,
                    efficiency: 1.0,
                    saturated: false,
                    activation_count: 0,
                },
            },
        };
        
        // Initialize node configuration
        let node_config = NodeConfig {
            enable_simultaneous: config.processing.enable_simultaneous_processing,
            combination_operator: config.processing.combination_operator.clone(),
            precision_threshold: 1e-6,
            max_processing_time_ms: 1000,
            adaptive_weights: true,
        };
        
        Ok(Self {
            id,
            coordinate,
            weights,
            activations,
            state,
            metrics: NodeMetrics::default(),
            config: node_config,
        })
    }
    
    /// Process input data through tri-dimensional node
    pub fn process(&mut self, input: &ArrayView1<f64>) -> Result<ProcessingResult> {
        let start_time = std::time::Instant::now();
        
        if !self.state.is_active {
            return Err(SEntropyError::processing_node(
                "Node is inactive",
                self.id,
                ProcessingDimension::Knowledge
            ));
        }
        
        // Process simultaneously across all dimensions
        let dimensional_outputs = if self.config.enable_simultaneous {
            self.process_simultaneous(input)?
        } else {
            self.process_sequential(input)?
        };
        
        // Combine dimensional outputs using specified operator
        let final_output = self.combine_outputs(&dimensional_outputs)?;
        
        // Update node state and metrics
        let processing_time = start_time.elapsed().as_millis() as f64;
        self.update_metrics(processing_time, true);
        self.state.processing_steps += 1;
        self.state.last_update = chrono::Utc::now();
        
        // Create processing result
        let result = ProcessingResult {
            output: final_output,
            dimensional_outputs,
            metadata: ProcessingMetadata {
                processing_time_ms: processing_time,
                node_id: self.id,
                quality_score: self.calculate_processing_quality(&dimensional_outputs),
                successful: true,
            },
        };
        
        Ok(result)
    }
    
    /// Process input simultaneously across all dimensions
    fn process_simultaneous(&mut self, input: &ArrayView1<f64>) -> Result<DimensionalOutputs> {
        // Parallel processing across dimensions using rayon
        let (knowledge_output, time_output, entropy_output) = rayon::join(
            || self.process_knowledge_dimension(input),
            || rayon::join(
                || self.process_time_dimension(input),
                || self.process_entropy_dimension(input)
            )
        );
        
        let knowledge_result = knowledge_output
            .map_err(|e| SEntropyError::processing_node(
                format!("Knowledge dimension processing failed: {}", e),
                self.id,
                ProcessingDimension::Knowledge
            ))?;
        
        let (time_result, entropy_result) = time_output;
        let time_result = time_result
            .map_err(|e| SEntropyError::processing_node(
                format!("Time dimension processing failed: {}", e),
                self.id,
                ProcessingDimension::Time
            ))?;
        
        let entropy_result = entropy_result
            .map_err(|e| SEntropyError::processing_node(
                format!("Entropy dimension processing failed: {}", e),
                self.id,
                ProcessingDimension::Entropy
            ))?;
        
        // Update dimensional states
        self.state.dimensional_states.knowledge.output = knowledge_result;
        self.state.dimensional_states.time.output = time_result;
        self.state.dimensional_states.entropy.output = entropy_result;
        
        self.state.dimensional_states.knowledge.activation_count += 1;
        self.state.dimensional_states.time.activation_count += 1;
        self.state.dimensional_states.entropy.activation_count += 1;
        
        Ok(DimensionalOutputs {
            knowledge: knowledge_result,
            time: time_result,
            entropy: entropy_result,
        })
    }
    
    /// Process input sequentially across dimensions
    fn process_sequential(&mut self, input: &ArrayView1<f64>) -> Result<DimensionalOutputs> {
        let knowledge_output = self.process_knowledge_dimension(input)?;
        let time_output = self.process_time_dimension(input)?;
        let entropy_output = self.process_entropy_dimension(input)?;
        
        // Update dimensional states
        self.state.dimensional_states.knowledge.output = knowledge_output;
        self.state.dimensional_states.time.output = time_output;
        self.state.dimensional_states.entropy.output = entropy_output;
        
        self.state.dimensional_states.knowledge.activation_count += 1;
        self.state.dimensional_states.time.activation_count += 1;
        self.state.dimensional_states.entropy.activation_count += 1;
        
        Ok(DimensionalOutputs {
            knowledge: knowledge_output,
            time: time_output,
            entropy: entropy_output,
        })
    }
    
    /// Process input in knowledge dimension
    fn process_knowledge_dimension(&self, input: &ArrayView1<f64>) -> Result<f64> {
        if input.len() != self.weights.knowledge.len() {
            return Err(SEntropyError::processing_node(
                format!("Input size {} doesn't match weight size {}", 
                       input.len(), self.weights.knowledge.len()),
                self.id,
                ProcessingDimension::Knowledge
            ));
        }
        
        // Compute weighted sum
        let weighted_sum: f64 = input.iter()
            .zip(self.weights.knowledge.iter())
            .map(|(x, w)| x * w)
            .sum();
        
        // Add coordinate influence
        let coordinate_influence = self.coordinate.knowledge * 0.1;
        let combined = weighted_sum + coordinate_influence;
        
        // Apply activation function
        let activated = self.apply_activation_function(combined, &self.activations.knowledge)?;
        
        Ok(activated)
    }
    
    /// Process input in time dimension
    fn process_time_dimension(&self, input: &ArrayView1<f64>) -> Result<f64> {
        if input.len() != self.weights.time.len() {
            return Err(SEntropyError::processing_node(
                format!("Input size {} doesn't match weight size {}", 
                       input.len(), self.weights.time.len()),
                self.id,
                ProcessingDimension::Time
            ));
        }
        
        // Compute temporal correlation
        let mut temporal_sum = 0.0;
        for i in 0..input.len() {
            let weight = self.weights.time[i];
            let temporal_factor = if i > 0 {
                // Add temporal dependency from previous element
                input[i] * weight + 0.1 * input[i-1] * weight
            } else {
                input[i] * weight
            };
            temporal_sum += temporal_factor;
        }
        
        // Add coordinate influence
        let coordinate_influence = self.coordinate.time * 0.1;
        let combined = temporal_sum + coordinate_influence;
        
        // Apply activation function
        let activated = self.apply_activation_function(combined, &self.activations.time)?;
        
        Ok(activated)
    }
    
    /// Process input in entropy dimension
    fn process_entropy_dimension(&self, input: &ArrayView1<f64>) -> Result<f64> {
        if input.len() != self.weights.entropy.len() {
            return Err(SEntropyError::processing_node(
                format!("Input size {} doesn't match weight size {}", 
                       input.len(), self.weights.entropy.len()),
                self.id,
                ProcessingDimension::Entropy
            ));
        }
        
        // Compute entropy-based weighted sum with disorder measure
        let weighted_sum: f64 = input.iter()
            .zip(self.weights.entropy.iter())
            .map(|(x, w)| x * w)
            .sum();
        
        // Add disorder/complexity measure
        let variance = input.var(0.0);
        let disorder_factor = variance * 0.1;
        
        // Add coordinate influence
        let coordinate_influence = self.coordinate.entropy * 0.1;
        let combined = weighted_sum + disorder_factor + coordinate_influence;
        
        // Apply activation function
        let activated = self.apply_activation_function(combined, &self.activations.entropy)?;
        
        Ok(activated)
    }
    
    /// Apply activation function to input value
    fn apply_activation_function(&self, input: f64, activation: &ActivationFunction) -> Result<f64> {
        let output = match activation {
            ActivationFunction::Sigmoid => {
                1.0 / (1.0 + (-input).exp())
            },
            ActivationFunction::Tanh => {
                input.tanh()
            },
            ActivationFunction::Relu => {
                input.max(0.0)
            },
            ActivationFunction::Entropy => {
                // Custom entropy-based activation
                if input > 0.0 {
                    -input * input.log2()
                } else {
                    0.0
                }
            },
            ActivationFunction::Temporal => {
                // Custom temporal activation (bounded oscillation)
                (input * std::f64::consts::PI).sin().abs()
            },
            ActivationFunction::Exponential => {
                // Bounded exponential
                if input > 10.0 {
                    10.0_f64.exp()
                } else if input < -10.0 {
                    (-10.0_f64).exp()
                } else {
                    input.exp()
                }
            },
        };
        
        Ok(output)
    }
    
    /// Combine dimensional outputs using specified operator
    fn combine_outputs(&mut self, outputs: &DimensionalOutputs) -> Result<f64> {
        match self.config.combination_operator {
            CombinationOperator::Xor => {
                // Convert to binary values based on threshold (0.5)
                let knowledge_bit = if outputs.knowledge > 0.5 { 1 } else { 0 };
                let time_bit = if outputs.time > 0.5 { 1 } else { 0 };
                let entropy_bit = if outputs.entropy > 0.5 { 1 } else { 0 };
                
                // XOR combination
                let xor_result = knowledge_bit ^ time_bit ^ entropy_bit;
                
                // Update XOR accuracy metrics
                self.update_xor_accuracy(xor_result, outputs);
                
                Ok(xor_result as f64)
            },
            CombinationOperator::WeightedSum => {
                // Weighted average of outputs
                let weights_sum = 1.0; // Normalized weights
                let weighted_sum = (outputs.knowledge * 0.4 + 
                                   outputs.time * 0.3 + 
                                   outputs.entropy * 0.3) / weights_sum;
                Ok(weighted_sum)
            },
            CombinationOperator::Attention => {
                // Attention-based combination
                let attention_weights = self.calculate_attention_weights(outputs)?;
                let attended_output = outputs.knowledge * attention_weights.0 +
                                    outputs.time * attention_weights.1 +
                                    outputs.entropy * attention_weights.2;
                Ok(attended_output)
            },
        }
    }
    
    /// Calculate attention weights for dimensional outputs
    fn calculate_attention_weights(&self, outputs: &DimensionalOutputs) -> Result<(f64, f64, f64)> {
        // Simple attention mechanism based on output magnitudes
        let knowledge_attention = outputs.knowledge.abs();
        let time_attention = outputs.time.abs();
        let entropy_attention = outputs.entropy.abs();
        
        let total_attention = knowledge_attention + time_attention + entropy_attention;
        
        if total_attention > 0.0 {
            Ok((knowledge_attention / total_attention,
                time_attention / total_attention,
                entropy_attention / total_attention))
        } else {
            Ok((1.0/3.0, 1.0/3.0, 1.0/3.0)) // Equal weights if all outputs are zero
        }
    }
    
    /// Update node performance metrics
    fn update_metrics(&mut self, processing_time: f64, successful: bool) {
        self.metrics.total_processing_time_ms += processing_time;
        
        if successful {
            self.metrics.successful_operations += 1;
        } else {
            self.metrics.failed_operations += 1;
        }
        
        // Update average processing time
        let total_operations = self.metrics.successful_operations + self.metrics.failed_operations;
        if total_operations > 0 {
            self.metrics.avg_processing_time_ms = 
                self.metrics.total_processing_time_ms / total_operations as f64;
            
            // Update throughput (operations per second)
            if self.metrics.total_processing_time_ms > 0.0 {
                self.metrics.throughput_ops_per_sec = 
                    (total_operations as f64) / (self.metrics.total_processing_time_ms / 1000.0);
            }
        }
        
        // Update capacity utilization
        self.state.capacity_utilization = (total_operations as f64 / 1000.0).min(1.0);
    }
    
    /// Update XOR accuracy metrics
    fn update_xor_accuracy(&mut self, xor_result: i32, outputs: &DimensionalOutputs) {
        // Simple XOR accuracy based on expected behavior
        // In practice, this would be validated against ground truth
        let expected_behavior = 1.0; // Placeholder
        let accuracy = if xor_result as f64 == expected_behavior { 1.0 } else { 0.0 };
        
        // Exponential moving average of accuracy
        let alpha = 0.1;
        self.metrics.xor_accuracy = alpha * accuracy + (1.0 - alpha) * self.metrics.xor_accuracy;
    }
    
    /// Calculate processing quality score
    fn calculate_processing_quality(&self, outputs: &DimensionalOutputs) -> f64 {
        // Quality based on output consistency and node efficiency
        let output_variance = [outputs.knowledge, outputs.time, outputs.entropy]
            .iter().map(|&x| (x - 0.5).powi(2)).sum::<f64>() / 3.0;
        
        let consistency_score = 1.0 / (1.0 + output_variance);
        
        let efficiency_score = (self.state.dimensional_states.knowledge.efficiency +
                               self.state.dimensional_states.time.efficiency +
                               self.state.dimensional_states.entropy.efficiency) / 3.0;
        
        consistency_score * efficiency_score
    }
    
    /// Update node weights based on processing feedback
    pub fn update_weights(&mut self, feedback: &ProcessingFeedback) -> Result<()> {
        if !self.config.adaptive_weights {
            return Ok(());
        }
        
        let learning_rate = 0.01;
        
        // Update knowledge weights
        for i in 0..self.weights.knowledge.len() {
            self.weights.knowledge[i] += learning_rate * feedback.knowledge_gradient[i];
        }
        
        // Update time weights
        for i in 0..self.weights.time.len() {
            self.weights.time[i] += learning_rate * feedback.time_gradient[i];
        }
        
        // Update entropy weights
        for i in 0..self.weights.entropy.len() {
            self.weights.entropy[i] += learning_rate * feedback.entropy_gradient[i];
        }
        
        Ok(())
    }
    
    /// Check if node should be deactivated due to poor performance
    pub fn should_deactivate(&self) -> bool {
        self.metrics.xor_accuracy < 0.1 || 
        self.state.capacity_utilization > 0.95 ||
        self.metrics.failed_operations > self.metrics.successful_operations
    }
    
    /// Deactivate the node
    pub fn deactivate(&mut self) {
        self.state.is_active = false;
        self.state.activation_level = 0.0;
    }
    
    /// Reactivate the node
    pub fn reactivate(&mut self) {
        self.state.is_active = true;
        self.state.activation_level = 1.0;
        // Reset some metrics for fresh start
        self.metrics.failed_operations = 0;
        self.metrics.xor_accuracy = 0.5; // Neutral starting point
    }
}

/// Feedback for node weight updates
#[derive(Debug, Clone)]
pub struct ProcessingFeedback {
    /// Gradient for knowledge dimension weights
    pub knowledge_gradient: Array1<f64>,
    
    /// Gradient for time dimension weights
    pub time_gradient: Array1<f64>,
    
    /// Gradient for entropy dimension weights
    pub entropy_gradient: Array1<f64>,
    
    /// Overall error signal
    pub error_signal: f64,
}

impl NodeNetwork {
    /// Create a new node network
    pub fn new(config: &SEntropyConfig) -> Result<Self> {
        let initial_node_count = config.processing.nodes.initial_node_count;
        let max_nodes = config.processing.nodes.max_node_count;
        
        // Initialize nodes
        let mut nodes = Vec::with_capacity(initial_node_count);
        for i in 0..initial_node_count {
            let coordinate = SEntropyCoordinate::new(
                thread_rng().gen_range(-1.0..1.0),
                thread_rng().gen_range(-1.0..1.0),
                thread_rng().gen_range(0.0..2.0),
                crate::coordinates::Modality::Generic
            );
            
            let node = TriDimensionalNode::new(i, coordinate, config)?;
            nodes.push(node);
        }
        
        // Initialize network topology (fully connected for now)
        let topology = Array2::eye(initial_node_count);
        
        // Network configuration
        let network_config = NetworkConfig {
            max_nodes,
            expansion_strategy: ExpansionStrategy::CapacityBased(
                config.processing.nodes.expansion_threshold
            ),
            parallel_config: ParallelConfig {
                n_threads: config.performance.n_threads,
                enable_simd: true,
                batch_size: 32,
            },
            optimization_config: OptimizationConfig {
                optimize_weights: true,
                optimize_topology: false,
                optimization_frequency: 100,
            },
        };
        
        let state = NetworkState {
            active_nodes: initial_node_count,
            capacity_utilization: 0.0,
            processing_load: 0.0,
            expanding: false,
            last_topology_update: chrono::Utc::now(),
        };
        
        Ok(Self {
            nodes,
            topology,
            config: network_config,
            state,
            metrics: NetworkMetrics::default(),
        })
    }
    
    /// Process data through the entire network
    pub fn process(&mut self, data: &Array2<f64>) -> Result<Array2<f64>> {
        let start_time = std::time::Instant::now();
        let n_samples = data.nrows();
        let n_nodes = self.nodes.len();
        
        // Initialize output array
        let mut outputs = Array2::zeros((n_samples, n_nodes));
        
        // Process data in parallel if configured
        if self.config.parallel_config.n_threads > 1 && n_samples > self.config.parallel_config.batch_size {
            self.process_parallel(data, &mut outputs)?;
        } else {
            self.process_sequential(data, &mut outputs)?;
        }
        
        // Update network metrics
        let processing_time = start_time.elapsed().as_millis() as f64;
        self.update_network_metrics(processing_time, n_samples);
        
        Ok(outputs)
    }
    
    /// Process data in parallel across nodes
    fn process_parallel(&mut self, data: &Array2<f64>, outputs: &mut Array2<f64>) -> Result<()> {
        // Split data into batches
        let batch_size = self.config.parallel_config.batch_size;
        let n_samples = data.nrows();
        
        for batch_start in (0..n_samples).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(n_samples);
            let batch_data = data.slice(ndarray::s![batch_start..batch_end, ..]);
            let mut batch_outputs = outputs.slice_mut(ndarray::s![batch_start..batch_end, ..]);
            
            // Process batch samples in parallel
            batch_data.axis_iter(ndarray::Axis(0))
                .zip(batch_outputs.axis_iter_mut(ndarray::Axis(0)))
                .collect::<Vec<_>>()
                .par_iter_mut()
                .try_for_each(|(sample, mut output_row)| -> Result<()> {
                    for (node_idx, node) in self.nodes.iter_mut().enumerate() {
                        if node.state.is_active {
                            let result = node.process(&sample)?;
                            output_row[node_idx] = result.output;
                        }
                    }
                    Ok(())
                })?;
        }
        
        Ok(())
    }
    
    /// Process data sequentially through nodes
    fn process_sequential(&mut self, data: &Array2<f64>, outputs: &mut Array2<f64>) -> Result<()> {
        for (sample_idx, sample) in data.axis_iter(ndarray::Axis(0)).enumerate() {
            for (node_idx, node) in self.nodes.iter_mut().enumerate() {
                if node.state.is_active {
                    let result = node.process(&sample)?;
                    outputs[(sample_idx, node_idx)] = result.output;
                } else {
                    outputs[(sample_idx, node_idx)] = 0.0;
                }
            }
        }
        Ok(())
    }
    
    /// Expand network by adding new nodes
    pub fn expand_nodes(&mut self, n_new_nodes: usize) -> Result<()> {
        let current_count = self.nodes.len();
        let max_allowed = (self.config.max_nodes - current_count).min(n_new_nodes);
        
        if max_allowed == 0 {
            return Err(SEntropyError::processing(
                "Cannot expand network: maximum node count reached"
            ));
        }
        
        self.state.expanding = true;
        
        // Create new nodes
        for i in 0..max_allowed {
            let node_id = current_count + i;
            let coordinate = SEntropyCoordinate::new(
                thread_rng().gen_range(-1.0..1.0),
                thread_rng().gen_range(-1.0..1.0),
                thread_rng().gen_range(0.0..2.0),
                crate::coordinates::Modality::Generic
            );
            
            // Use a default configuration for expansion
            let config = crate::config::SEntropyConfig::default();
            let node = TriDimensionalNode::new(node_id, coordinate, &config)?;
            self.nodes.push(node);
        }
        
        // Expand topology matrix
        let new_size = self.nodes.len();
        let mut new_topology = Array2::eye(new_size);
        
        // Copy existing topology
        for i in 0..current_count {
            for j in 0..current_count {
                new_topology[(i, j)] = self.topology[(i, j)];
            }
        }
        
        self.topology = new_topology;
        self.state.active_nodes = new_size;
        self.state.expanding = false;
        self.state.last_topology_update = chrono::Utc::now();
        
        Ok(())
    }
    
    /// Update network-level performance metrics
    fn update_network_metrics(&mut self, processing_time: f64, n_samples: usize) {
        self.metrics.total_processing_time_ms += processing_time;
        
        // Calculate throughput
        if processing_time > 0.0 {
            self.metrics.throughput_samples_per_sec = (n_samples as f64) / (processing_time / 1000.0);
        }
        
        // Calculate network efficiency
        let active_nodes = self.nodes.iter().filter(|n| n.state.is_active).count();
        let total_capacity = self.nodes.len();
        let utilization_efficiency = active_nodes as f64 / total_capacity as f64;
        
        let processing_efficiency = if processing_time > 0.0 {
            1000.0 / processing_time // Inverse of processing time (faster = more efficient)
        } else {
            1.0
        };
        
        self.metrics.efficiency = utilization_efficiency * processing_efficiency.min(1.0);
        
        // Update node utilization distribution
        self.metrics.node_utilization_distribution = self.nodes.iter()
            .map(|node| node.state.capacity_utilization)
            .collect();
        
        // Calculate error rate
        let total_successful = self.nodes.iter().map(|n| n.metrics.successful_operations).sum::<u64>();
        let total_failed = self.nodes.iter().map(|n| n.metrics.failed_operations).sum::<u64>();
        let total_operations = total_successful + total_failed;
        
        if total_operations > 0 {
            self.metrics.error_rate = total_failed as f64 / total_operations as f64;
        }
        
        // Update network state
        self.state.active_nodes = active_nodes;
        self.state.capacity_utilization = self.metrics.node_utilization_distribution.iter().sum::<f64>() / self.nodes.len() as f64;
        self.state.processing_load = (n_samples as f64) / 1000.0; // Normalized processing load
    }
    
    /// Get network statistics
    pub fn get_stats(&self) -> NetworkStats {
        NetworkStats {
            total_nodes: self.nodes.len(),
            active_nodes: self.state.active_nodes,
            network_efficiency: self.metrics.efficiency,
            average_node_utilization: self.state.capacity_utilization,
            total_processing_time_ms: self.metrics.total_processing_time_ms,
            throughput_samples_per_sec: self.metrics.throughput_samples_per_sec,
            error_rate: self.metrics.error_rate,
        }
    }
}

/// Network statistics summary
#[derive(Debug, Clone)]
pub struct NetworkStats {
    /// Total number of nodes in network
    pub total_nodes: usize,
    
    /// Number of currently active nodes
    pub active_nodes: usize,
    
    /// Overall network efficiency
    pub network_efficiency: f64,
    
    /// Average node utilization
    pub average_node_utilization: f64,
    
    /// Total processing time across all operations
    pub total_processing_time_ms: f64,
    
    /// Processing throughput in samples per second
    pub throughput_samples_per_sec: f64,
    
    /// Network error rate
    pub error_rate: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SEntropyConfig;
    use crate::coordinates::{SEntropyCoordinate, Modality};
    use ndarray::Array1;

    #[test]
    fn test_node_creation() {
        let config = SEntropyConfig::default();
        let coordinate = SEntropyCoordinate::new(1.0, 0.5, 2.0, Modality::Generic);
        
        let node = TriDimensionalNode::new(0, coordinate, &config);
        assert!(node.is_ok());
        
        let n = node.unwrap();
        assert_eq!(n.id, 0);
        assert!(n.state.is_active);
        assert_eq!(n.state.processing_steps, 0);
    }

    #[test]
    fn test_node_processing() {
        let config = SEntropyConfig::default();
        let coordinate = SEntropyCoordinate::new(1.0, 0.5, 2.0, Modality::Generic);
        let mut node = TriDimensionalNode::new(0, coordinate, &config).unwrap();
        
        let input = Array1::from_vec(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);
        let result = node.process(&input.view());
        
        assert!(result.is_ok());
        let res = result.unwrap();
        assert!(res.metadata.successful);
        assert_eq!(res.metadata.node_id, 0);
    }

    #[test]
    fn test_xor_combination() {
        let config = SEntropyConfig::default();
        let coordinate = SEntropyCoordinate::new(1.0, 0.5, 2.0, Modality::Generic);
        let mut node = TriDimensionalNode::new(0, coordinate, &config).unwrap();
        
        let outputs = DimensionalOutputs {
            knowledge: 0.7,  // > 0.5, so bit = 1
            time: 0.3,       // < 0.5, so bit = 0  
            entropy: 0.8,    // > 0.5, so bit = 1
        };
        
        // XOR: 1 ^ 0 ^ 1 = 0
        let result = node.combine_outputs(&outputs).unwrap();
        assert_eq!(result, 0.0);
    }

    #[test]
    fn test_network_creation() {
        let config = SEntropyConfig::default();
        let network = NodeNetwork::new(&config);
        
        assert!(network.is_ok());
        let net = network.unwrap();
        assert_eq!(net.nodes.len(), config.processing.nodes.initial_node_count);
        assert_eq!(net.state.active_nodes, config.processing.nodes.initial_node_count);
    }

    #[test]
    fn test_network_expansion() {
        let config = SEntropyConfig::default();
        let mut network = NodeNetwork::new(&config).unwrap();
        let initial_count = network.nodes.len();
        
        let expansion_result = network.expand_nodes(5);
        assert!(expansion_result.is_ok());
        assert_eq!(network.nodes.len(), initial_count + 5);
        assert_eq!(network.state.active_nodes, initial_count + 5);
    }

    #[test]
    fn test_activation_functions() {
        let config = SEntropyConfig::default();
        let coordinate = SEntropyCoordinate::new(0.0, 0.0, 0.0, Modality::Generic);
        let node = TriDimensionalNode::new(0, coordinate, &config).unwrap();
        
        // Test sigmoid activation
        let sigmoid_result = node.apply_activation_function(0.0, &ActivationFunction::Sigmoid).unwrap();
        assert!((sigmoid_result - 0.5).abs() < 1e-10);
        
        // Test tanh activation
        let tanh_result = node.apply_activation_function(0.0, &ActivationFunction::Tanh).unwrap();
        assert!((tanh_result - 0.0).abs() < 1e-10);
        
        // Test ReLU activation
        let relu_result = node.apply_activation_function(-1.0, &ActivationFunction::Relu).unwrap();
        assert_eq!(relu_result, 0.0);
    }
}
