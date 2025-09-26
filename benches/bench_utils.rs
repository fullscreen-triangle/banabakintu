//! Benchmark utilities for S-Entropy Bayesian Neural Networks
//!
//! This module provides helper functions and utilities for performance benchmarking.

use ndarray::{Array1, Array2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use s_entropy_bnn::prelude::*;
use std::collections::HashMap;

/// Create a benchmark-optimized configuration
pub fn create_benchmark_config() -> SEntropyConfig {
    let mut config = SEntropyConfig::default();
    
    // Optimize for benchmarking
    config.processing.nodes.initial_node_count = 50;
    config.processing.nodes.max_node_count = 100;
    config.bayesian.max_belief_iterations = 10;
    config.bayesian.convergence_threshold = 1e-5;
    config.optimization.max_iterations = 50;
    config.optimization.learning_rate = 0.02;
    config.performance.n_threads = 4; // Use multiple threads for benchmarks
    config.performance.enable_parallel_processing = true;
    
    config
}

/// Create a small network configuration for benchmarking
pub fn create_small_network_config() -> SEntropyConfig {
    let mut config = create_benchmark_config();
    config.processing.nodes.initial_node_count = 10;
    config.processing.nodes.max_node_count = 20;
    config
}

/// Create a medium network configuration for benchmarking
pub fn create_medium_network_config() -> SEntropyConfig {
    let mut config = create_benchmark_config();
    config.processing.nodes.initial_node_count = 50;
    config.processing.nodes.max_node_count = 100;
    config
}

/// Create a large network configuration for benchmarking
pub fn create_large_network_config() -> SEntropyConfig {
    let mut config = create_benchmark_config();
    config.processing.nodes.initial_node_count = 100;
    config.processing.nodes.max_node_count = 200;
    config
}

/// Generate benchmark data with specified properties
pub fn generate_benchmark_data(n_samples: usize, n_features: usize, seed: u64) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut data = Array2::zeros((n_samples, n_features));
    
    for i in 0..n_samples {
        for j in 0..n_features {
            // Generate realistic data patterns for benchmarking
            let base_value = ((i as f64 / n_samples as f64) * 2.0 - 1.0) *
                            ((j as f64 / n_features as f64) * std::f64::consts::PI).sin();
            let noise = rng.gen_range(-0.1..0.1);
            data[(i, j)] = base_value + noise;
        }
    }
    
    data
}

/// Generate node input data for benchmarking
pub fn generate_node_input(input_size: usize) -> Array1<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    Array1::from_vec(
        (0..input_size)
            .map(|i| (i as f64 / input_size as f64) + rng.gen_range(-0.05..0.05))
            .collect()
    )
}

/// Generate training data for benchmarking
pub fn generate_training_data(
    n_samples: usize, 
    n_features: usize, 
    seed: u64
) -> (Array2<f64>, Vec<SEntropyCoordinate>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut data = Array2::zeros((n_samples, n_features));
    let mut targets = Vec::with_capacity(n_samples);
    
    for i in 0..n_samples {
        for j in 0..n_features {
            // Generate structured training data
            let pattern = ((i as f64 / n_samples as f64) * std::f64::consts::PI * 2.0).sin() *
                         ((j as f64 / n_features as f64) * std::f64::consts::PI).cos();
            data[(i, j)] = pattern + rng.gen_range(-0.1..0.1);
        }
        
        // Generate corresponding targets
        let sample_factor = i as f64 / n_samples as f64;
        let knowledge = sample_factor * 2.0 - 1.0;
        let time = (sample_factor * std::f64::consts::PI * 2.0).sin();
        let entropy = 1.0 + sample_factor;
        
        targets.push(SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic));
    }
    
    (data, targets)
}

/// Create test nodes for benchmarking variance minimization
pub fn create_test_nodes(count: usize, config: &SEntropyConfig) -> Vec<TriDimensionalNode> {
    let mut nodes = Vec::with_capacity(count);
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    
    for i in 0..count {
        let knowledge = rng.gen_range(-1.0..1.0);
        let time = rng.gen_range(-1.0..1.0);
        let entropy = rng.gen_range(0.5..2.0);
        let coordinate = SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic);
        
        let node = TriDimensionalNode::new(i, coordinate, config)
            .expect("Failed to create test node");
        nodes.push(node);
    }
    
    nodes
}

/// Create minimization targets for benchmarking
pub fn create_minimization_targets(count: usize) -> Vec<s_entropy_bnn::variance::MinimizationTarget> {
    let mut targets = Vec::with_capacity(count);
    let mut rng = ChaCha8Rng::seed_from_u64(456);
    
    for _ in 0..count {
        let knowledge = rng.gen_range(-0.5..0.5);
        let time = rng.gen_range(-0.5..0.5);
        let entropy = rng.gen_range(1.0..1.5);
        let target_coord = SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic);
        
        let target = s_entropy_bnn::variance::MinimizationTarget {
            target_coordinates: target_coord,
            dimensional_weights: Array1::from_vec(vec![1.0, 1.0, 1.0]),
            target_modality: Some(Modality::Generic),
            constraints: vec![],
        };
        
        targets.push(target);
    }
    
    targets
}

/// Create target beliefs for benchmarking belief propagation
pub fn create_target_beliefs(count: usize) -> Vec<SEntropyCoordinate> {
    let mut beliefs = Vec::with_capacity(count);
    let mut rng = ChaCha8Rng::seed_from_u64(789);
    
    for i in 0..count {
        let factor = i as f64 / count as f64;
        let knowledge = factor * 2.0 - 1.0 + rng.gen_range(-0.1..0.1);
        let time = (factor * std::f64::consts::PI).sin() + rng.gen_range(-0.05..0.05);
        let entropy = 1.0 + factor * 0.5 + rng.gen_range(-0.02..0.02);
        
        beliefs.push(SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic));
    }
    
    beliefs
}

/// Generate multi-modal data for cross-modal benchmarking
pub fn generate_multimodal_benchmark_data(
    n_samples: usize,
    n_modalities: usize,
) -> HashMap<Modality, Array2<f64>> {
    let mut modal_data = HashMap::new();
    let mut rng = ChaCha8Rng::seed_from_u64(987);
    
    let modalities = vec![
        (Modality::Visual, 64),
        (Modality::Audio, 32),
        (Modality::Semantic, 128),
        (Modality::Generic, 16),
    ];
    
    for (i, (modality, n_features)) in modalities.into_iter().take(n_modalities).enumerate() {
        let mut data = Array2::zeros((n_samples, n_features));
        
        for sample in 0..n_samples {
            for feature in 0..n_features {
                // Create modality-specific patterns
                let base_pattern = match i {
                    0 => ((sample * feature) as f64 / 100.0).sin(), // Visual: spatial patterns
                    1 => ((sample as f64 / n_samples as f64) * std::f64::consts::PI * 
                         (feature as f64 / n_features as f64)).cos(), // Audio: frequency patterns
                    2 => ((sample + feature) as f64 / 200.0).tanh(), // Semantic: distributed patterns
                    _ => ((sample ^ feature) as f64 / 50.0), // Generic: mixed patterns
                };
                
                data[(sample, feature)] = base_pattern + rng.gen_range(-0.05..0.05);
            }
        }
        
        modal_data.insert(modality, data);
    }
    
    modal_data
}

/// Baseline implementation: direct coordinate mapping
pub fn benchmark_direct_coordinate_mapping(data: &Array2<f64>) -> Array2<f64> {
    let n_samples = data.nrows();
    let mut coordinates = Array2::zeros((n_samples, 3));
    
    for i in 0..n_samples {
        let row = data.row(i);
        
        // Simple direct mapping to S-entropy coordinates
        let knowledge = row.iter().sum::<f64>() / row.len() as f64;
        let time = row.iter().enumerate()
            .map(|(j, &val)| val * (j as f64 / row.len() as f64))
            .sum::<f64>();
        let entropy = row.var(0.0).max(1.0);
        
        coordinates[(i, 0)] = knowledge;
        coordinates[(i, 1)] = time;
        coordinates[(i, 2)] = entropy;
    }
    
    coordinates
}

/// Baseline implementation: matrix multiplication approach
pub fn benchmark_matrix_multiplication_baseline(data: &Array2<f64>) -> Array2<f64> {
    let n_samples = data.nrows();
    let n_features = data.ncols();
    
    // Create a simple transformation matrix
    let transform_matrix = Array2::from_shape_fn((n_features, 3), |(i, j)| {
        ((i + j) as f64 / (n_features + 3) as f64).sin()
    });
    
    // Perform matrix multiplication: data * transform_matrix
    data.dot(&transform_matrix)
}

/// Performance measurement utilities
pub struct BenchmarkProfiler {
    start_time: std::time::Instant,
    measurements: Vec<(String, f64)>,
}

impl BenchmarkProfiler {
    pub fn new() -> Self {
        Self {
            start_time: std::time::Instant::now(),
            measurements: Vec::new(),
        }
    }
    
    pub fn measure<T, F>(&mut self, operation_name: &str, operation: F) -> T
    where
        F: FnOnce() -> T,
    {
        let start = std::time::Instant::now();
        let result = operation();
        let duration = start.elapsed().as_millis() as f64;
        
        self.measurements.push((operation_name.to_string(), duration));
        result
    }
    
    pub fn report(&self) -> String {
        let total_time = self.start_time.elapsed().as_millis() as f64;
        let mut report = format!("Benchmark Profile (Total: {:.2}ms)\n", total_time);
        report.push_str("=====================================\n");
        
        for (name, duration) in &self.measurements {
            let percentage = (duration / total_time) * 100.0;
            report.push_str(&format!("{}: {:.2}ms ({:.1}%)\n", name, duration, percentage));
        }
        
        report
    }
}

/// Memory usage measurement utilities
pub struct MemoryTracker {
    initial_memory: usize,
}

impl MemoryTracker {
    pub fn new() -> Self {
        Self {
            initial_memory: Self::get_current_memory_usage(),
        }
    }
    
    pub fn memory_delta(&self) -> isize {
        let current = Self::get_current_memory_usage();
        current as isize - self.initial_memory as isize
    }
    
    fn get_current_memory_usage() -> usize {
        // Simplified memory tracking - in a real implementation,
        // you might use platform-specific APIs or crates like `memory-stats`
        std::mem::size_of::<usize>() * 1000 // Placeholder
    }
}

/// Generate synthetic data with specific complexity characteristics
pub fn generate_complexity_data(
    n_samples: usize,
    n_features: usize,
    complexity_level: f64,
    seed: u64,
) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut data = Array2::zeros((n_samples, n_features));
    
    for i in 0..n_samples {
        for j in 0..n_features {
            let base_value = if complexity_level > 0.5 {
                // High complexity: non-linear interactions
                let x = i as f64 / n_samples as f64;
                let y = j as f64 / n_features as f64;
                (x * y * std::f64::consts::PI * complexity_level).sin() *
                (x.powi(2) + y.powi(2)).exp()
            } else {
                // Low complexity: linear patterns
                (i as f64 / n_samples as f64) * (j as f64 / n_features as f64) * complexity_level
            };
            
            let noise_scale = complexity_level * 0.1;
            let noise = rng.gen_range(-noise_scale..noise_scale);
            data[(i, j)] = base_value + noise;
        }
    }
    
    data
}

/// Create performance comparison data
pub struct PerformanceComparison {
    pub sentropy_time: f64,
    pub baseline_time: f64,
    pub speedup_factor: f64,
    pub memory_usage: isize,
}

impl PerformanceComparison {
    pub fn new(sentropy_time: f64, baseline_time: f64, memory_usage: isize) -> Self {
        let speedup_factor = if sentropy_time > 0.0 {
            baseline_time / sentropy_time
        } else {
            1.0
        };
        
        Self {
            sentropy_time,
            baseline_time,
            speedup_factor,
            memory_usage,
        }
    }
    
    pub fn report(&self) -> String {
        format!(
            "Performance Comparison:\n\
             - S-Entropy: {:.2}ms\n\
             - Baseline: {:.2}ms\n\
             - Speedup: {:.2}x\n\
             - Memory Delta: {} bytes",
            self.sentropy_time, self.baseline_time, self.speedup_factor, self.memory_usage
        )
    }
}

/// Benchmark data generator with different distributions
pub enum DataDistribution {
    Uniform,
    Normal,
    Exponential,
    Multimodal,
}

pub fn generate_distributed_data(
    n_samples: usize,
    n_features: usize,
    distribution: DataDistribution,
    seed: u64,
) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut data = Array2::zeros((n_samples, n_features));
    
    for i in 0..n_samples {
        for j in 0..n_features {
            let value = match distribution {
                DataDistribution::Uniform => rng.gen_range(-1.0..1.0),
                DataDistribution::Normal => {
                    // Box-Muller transform for normal distribution
                    let u1: f64 = rng.gen();
                    let u2: f64 = rng.gen();
                    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
                },
                DataDistribution::Exponential => {
                    let u: f64 = rng.gen();
                    -u.ln() // Exponential distribution
                },
                DataDistribution::Multimodal => {
                    // Mixture of three modes
                    let mode = rng.gen_range(0..3);
                    let base = match mode {
                        0 => -1.0,
                        1 => 0.0,
                        _ => 1.0,
                    };
                    base + rng.gen_range(-0.3..0.3)
                },
            };
            
            data[(i, j)] = value;
        }
    }
    
    data
}
