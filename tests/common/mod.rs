//! Common test utilities for S-Entropy Bayesian Neural Networks
//!
//! This module provides shared test utilities, data generators, and helper functions
//! used across integration tests and benchmarks.

use ndarray::Array2;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use s_entropy_bnn::prelude::*;

/// Create a test configuration with appropriate settings for testing
pub fn create_test_config() -> SEntropyConfig {
    let mut config = SEntropyConfig::default();
    
    // Adjust for faster testing
    config.processing.nodes.initial_node_count = 20;
    config.processing.nodes.max_node_count = 50;
    config.bayesian.max_belief_iterations = 20;
    config.bayesian.convergence_threshold = 1e-4;
    config.optimization.max_iterations = 100;
    config.optimization.learning_rate = 0.02;
    config.performance.n_threads = 2; // Limited threads for testing
    
    config
}

/// Create a test training configuration
pub fn create_test_training_config() -> TrainingConfig {
    TrainingConfig {
        epochs: 10,
        batch_size: 16,
        learning_rate: 0.01,
        strategy: crate::config::TrainingStrategy::Standard,
        validation_split: 0.2,
        early_stopping: true,
        early_stopping_patience: 5,
        lr_scheduling: false,
        lr_decay_factor: 0.95,
        save_checkpoints: false,
        checkpoint_frequency: 10,
    }
}

/// Generate test data with random but structured patterns
pub fn generate_test_data(n_samples: usize, n_features: usize) -> (Array2<f64>, Vec<SEntropyCoordinate>) {
    let mut rng = ChaCha8Rng::seed_from_u64(42); // Fixed seed for reproducible tests
    
    let mut data = Array2::zeros((n_samples, n_features));
    let mut targets = Vec::with_capacity(n_samples);
    
    for i in 0..n_samples {
        for j in 0..n_features {
            // Generate structured data with some noise
            let base_value = ((i as f64 / n_samples as f64) * 2.0 - 1.0) * 
                            ((j as f64 / n_features as f64) * std::f64::consts::PI).sin();
            let noise = rng.gen_range(-0.1..0.1);
            data[(i, j)] = base_value + noise;
        }
        
        // Generate corresponding S-entropy coordinates
        let knowledge = (i as f64 / n_samples as f64) * 2.0 - 1.0;
        let time = ((i as f64 / n_samples as f64) * std::f64::consts::PI * 2.0).sin();
        let entropy = 1.0 + (i as f64 / n_samples as f64);
        
        targets.push(SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic));
    }
    
    (data, targets)
}

/// Generate test data designed to converge quickly
pub fn generate_convergent_test_data(n_samples: usize, n_features: usize) -> (Array2<f64>, Vec<SEntropyCoordinate>) {
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    
    let mut data = Array2::zeros((n_samples, n_features));
    let mut targets = Vec::with_capacity(n_samples);
    
    // Create data with clear, simple patterns for easy convergence
    for i in 0..n_samples {
        let pattern_factor = i as f64 / n_samples as f64;
        
        for j in 0..n_features {
            // Simple linear pattern with minimal noise
            data[(i, j)] = pattern_factor * (j as f64 / n_features as f64) + 
                          rng.gen_range(-0.05..0.05);
        }
        
        // Create targets that are easy to learn
        let knowledge = pattern_factor;
        let time = pattern_factor * 0.5;
        let entropy = 1.0 + pattern_factor * 0.5;
        
        targets.push(SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic));
    }
    
    (data, targets)
}

/// Generate test data with clear patterns for belief propagation testing
pub fn generate_pattern_test_data(n_samples: usize, n_features: usize) -> (Array2<f64>, Vec<SEntropyCoordinate>) {
    let mut rng = ChaCha8Rng::seed_from_u64(456);
    
    let mut data = Array2::zeros((n_samples, n_features));
    let mut targets = Vec::with_capacity(n_samples);
    
    // Create data with distinct patterns/clusters
    let n_patterns = 3;
    
    for i in 0..n_samples {
        let pattern_id = i % n_patterns;
        let pattern_strength = 0.8; // Strong patterns for belief propagation
        
        for j in 0..n_features {
            let base_value = match pattern_id {
                0 => ((j as f64 / n_features as f64) * std::f64::consts::PI).sin(),
                1 => ((j as f64 / n_features as f64) * std::f64::consts::PI).cos(),
                _ => ((j as f64 / n_features as f64) * std::f64::consts::PI * 2.0).sin(),
            };
            
            data[(i, j)] = base_value * pattern_strength + rng.gen_range(-0.1..0.1);
        }
        
        // Create targets based on pattern
        let (knowledge, time, entropy) = match pattern_id {
            0 => (0.5, 0.2, 1.5),
            1 => (-0.5, 0.8, 2.0),
            _ => (0.0, -0.3, 1.2),
        };
        
        targets.push(SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic));
    }
    
    (data, targets)
}

/// Generate multi-modal test data
pub fn generate_multimodal_test_data(
    n_samples: usize,
) -> (Array2<f64>, Array2<f64>, Vec<SEntropyCoordinate>) {
    let mut rng = ChaCha8Rng::seed_from_u64(789);
    
    // Visual modality data (higher dimensional)
    let n_visual_features = 32;
    let mut visual_data = Array2::zeros((n_samples, n_visual_features));
    
    // Audio modality data (lower dimensional)
    let n_audio_features = 16;
    let mut audio_data = Array2::zeros((n_samples, n_audio_features));
    
    let mut targets = Vec::with_capacity(n_samples);
    
    for i in 0..n_samples {
        let sample_factor = i as f64 / n_samples as f64;
        
        // Generate correlated visual and audio data
        for j in 0..n_visual_features {
            let freq = (j as f64 / n_visual_features as f64) * std::f64::consts::PI * 2.0;
            visual_data[(i, j)] = (sample_factor * freq).sin() * 0.8 + rng.gen_range(-0.2..0.2);
        }
        
        for j in 0..n_audio_features {
            let freq = (j as f64 / n_audio_features as f64) * std::f64::consts::PI;
            audio_data[(i, j)] = (sample_factor * freq).cos() * 0.7 + rng.gen_range(-0.15..0.15);
        }
        
        // Targets should reflect cross-modal correlation
        let knowledge = sample_factor;
        let time = (sample_factor * std::f64::consts::PI).sin() * 0.5;
        let entropy = 1.0 + sample_factor * 0.8;
        
        targets.push(SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic));
    }
    
    (visual_data, audio_data, targets)
}

/// Test data generator for specific modalities
pub fn generate_modality_specific_data(
    n_samples: usize,
    modality: Modality,
) -> (Array2<f64>, Vec<SEntropyCoordinate>) {
    let mut rng = ChaCha8Rng::seed_from_u64(101112);
    
    let (n_features, data_generator): (usize, Box<dyn Fn(usize, usize, &mut ChaCha8Rng) -> f64>) = match modality {
        Modality::Visual => (64, Box::new(|i, j, rng| {
            // Simulate visual features (spatial patterns)
            let x = (i as f64 / 8.0) % 8.0; // Assuming 8x8 spatial grid
            let y = (j as f64) % 8.0;
            let spatial_pattern = ((x * std::f64::consts::PI / 4.0).sin() * 
                                  (y * std::f64::consts::PI / 4.0).cos()) * 0.5;
            spatial_pattern + rng.gen_range(-0.1..0.1)
        })),
        
        Modality::Audio => (32, Box::new(|i, j, rng| {
            // Simulate audio features (spectral patterns)
            let freq = j as f64 / 32.0 * std::f64::consts::PI * 2.0;
            let time_factor = i as f64 / 100.0;
            let spectral_pattern = (freq * time_factor).sin() * 0.7;
            spectral_pattern + rng.gen_range(-0.05..0.05)
        })),
        
        Modality::Semantic => (128, Box::new(|i, j, rng| {
            // Simulate semantic features (distributed representations)
            let semantic_dim = j as f64 / 128.0;
            let context_factor = (i as f64 / 50.0).tanh();
            let semantic_activation = (semantic_dim * std::f64::consts::PI * context_factor).sin();
            semantic_activation * 0.6 + rng.gen_range(-0.08..0.08)
        })),
        
        _ => (16, Box::new(|i, j, rng| {
            // Generic modality
            let base = (i * j) as f64 / 100.0;
            base.sin() * 0.5 + rng.gen_range(-0.1..0.1)
        })),
    };
    
    let mut data = Array2::zeros((n_samples, n_features));
    let mut targets = Vec::with_capacity(n_samples);
    
    for i in 0..n_samples {
        for j in 0..n_features {
            data[(i, j)] = data_generator(i, j, &mut rng);
        }
        
        // Generate modality-appropriate targets
        let sample_factor = i as f64 / n_samples as f64;
        let (knowledge, time, entropy) = match modality {
            Modality::Visual => (
                sample_factor * 0.8,
                (sample_factor * std::f64::consts::PI).sin() * 0.6,
                1.2 + sample_factor * 0.4,
            ),
            Modality::Audio => (
                (sample_factor * std::f64::consts::PI * 2.0).sin() * 0.7,
                sample_factor,
                1.0 + (sample_factor * std::f64::consts::PI).cos() * 0.3,
            ),
            Modality::Semantic => (
                sample_factor,
                (sample_factor * 2.0 - 1.0) * 0.5,
                1.5 + sample_factor * 0.2,
            ),
            _ => (
                sample_factor * 2.0 - 1.0,
                (sample_factor * std::f64::consts::PI).sin(),
                1.0 + sample_factor,
            ),
        };
        
        targets.push(SEntropyCoordinate::new(knowledge, time, entropy, modality));
    }
    
    (data, targets)
}

/// Create a minimal network for testing basic functionality
pub fn create_minimal_test_network() -> SEntropyBayesianNetwork {
    let mut config = SEntropyConfig::default();
    config.processing.nodes.initial_node_count = 5;
    config.processing.nodes.max_node_count = 10;
    config.bayesian.max_belief_iterations = 5;
    config.optimization.max_iterations = 10;
    
    SEntropyBayesianNetwork::new(config).expect("Failed to create minimal test network")
}

/// Assert that two S-entropy coordinates are approximately equal
pub fn assert_coordinates_approx_eq(
    coord1: &SEntropyCoordinate,
    coord2: &SEntropyCoordinate,
    tolerance: f64,
) {
    assert!(
        (coord1.knowledge - coord2.knowledge).abs() < tolerance,
        "Knowledge coordinates differ: {} vs {}, tolerance: {}",
        coord1.knowledge, coord2.knowledge, tolerance
    );
    assert!(
        (coord1.time - coord2.time).abs() < tolerance,
        "Time coordinates differ: {} vs {}, tolerance: {}",
        coord1.time, coord2.time, tolerance
    );
    assert!(
        (coord1.entropy - coord2.entropy).abs() < tolerance,
        "Entropy coordinates differ: {} vs {}, tolerance: {}",
        coord1.entropy, coord2.entropy, tolerance
    );
}

/// Validate that a set of coordinates are reasonable
pub fn validate_coordinate_set(coordinates: &[SEntropyCoordinate]) -> Result<(), String> {
    if coordinates.is_empty() {
        return Err("Coordinate set is empty".to_string());
    }
    
    for (i, coord) in coordinates.iter().enumerate() {
        if !coord.knowledge.is_finite() {
            return Err(format!("Non-finite knowledge coordinate at index {}: {}", i, coord.knowledge));
        }
        if !coord.time.is_finite() {
            return Err(format!("Non-finite time coordinate at index {}: {}", i, coord.time));
        }
        if !coord.entropy.is_finite() {
            return Err(format!("Non-finite entropy coordinate at index {}: {}", i, coord.entropy));
        }
    }
    
    Ok(())
}

/// Generate a deterministic test dataset for reproducible results
pub fn generate_deterministic_test_data() -> (Array2<f64>, Vec<SEntropyCoordinate>) {
    let n_samples = 20;
    let n_features = 8;
    
    let mut data = Array2::zeros((n_samples, n_features));
    let mut targets = Vec::with_capacity(n_samples);
    
    for i in 0..n_samples {
        for j in 0..n_features {
            // Completely deterministic pattern
            data[(i, j)] = ((i * j) as f64).sin() / 10.0 + (i as f64) / (n_samples as f64);
        }
        
        // Deterministic targets
        let knowledge = (i as f64 / n_samples as f64) * 2.0 - 1.0;
        let time = ((i * 2) as f64 / n_samples as f64).sin();
        let entropy = 1.0 + (i as f64 / n_samples as f64) * 0.5;
        
        targets.push(SEntropyCoordinate::new(knowledge, time, entropy, Modality::Generic));
    }
    
    (data, targets)
}

/// Create test data with specific properties for edge case testing
pub fn generate_edge_case_data() -> Vec<(Array2<f64>, Vec<SEntropyCoordinate>)> {
    let mut edge_cases = Vec::new();
    
    // Case 1: Single sample
    let single_data = Array2::from_shape_vec((1, 4), vec![0.1, 0.2, 0.3, 0.4]).unwrap();
    let single_target = vec![SEntropyCoordinate::new(0.0, 0.0, 1.0, Modality::Generic)];
    edge_cases.push((single_data, single_target));
    
    // Case 2: All zeros
    let zero_data = Array2::zeros((5, 6));
    let zero_targets = (0..5).map(|_| 
        SEntropyCoordinate::new(0.0, 0.0, 1.0, Modality::Generic)
    ).collect();
    edge_cases.push((zero_data, zero_targets));
    
    // Case 3: Very large values
    let large_data = Array2::from_elem((3, 4), 1000.0);
    let large_targets = (0..3).map(|i| 
        SEntropyCoordinate::new(i as f64, 0.0, 2.0, Modality::Generic)
    ).collect();
    edge_cases.push((large_data, large_targets));
    
    // Case 4: Very small values
    let small_data = Array2::from_elem((4, 3), 1e-8);
    let small_targets = (0..4).map(|i| 
        SEntropyCoordinate::new(0.0, i as f64 * 1e-4, 1.0, Modality::Generic)
    ).collect();
    edge_cases.push((small_data, small_targets));
    
    edge_cases
}

/// Benchmark helper to measure execution time
pub struct BenchmarkTimer {
    start: std::time::Instant,
    label: String,
}

impl BenchmarkTimer {
    pub fn new(label: &str) -> Self {
        Self {
            start: std::time::Instant::now(),
            label: label.to_string(),
        }
    }
    
    pub fn elapsed_ms(&self) -> f64 {
        self.start.elapsed().as_millis() as f64
    }
    
    pub fn lap(&mut self, operation: &str) -> f64 {
        let elapsed = self.elapsed_ms();
        println!("{} - {}: {:.2}ms", self.label, operation, elapsed);
        self.start = std::time::Instant::now();
        elapsed
    }
}

impl Drop for BenchmarkTimer {
    fn drop(&mut self) {
        println!("{} - Total: {:.2}ms", self.label, self.elapsed_ms());
    }
}
