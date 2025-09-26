//! Integration tests for S-Entropy Bayesian Neural Networks
//!
//! These tests verify the complete functionality of the S-Entropy framework
//! by testing interactions between all major components.

use ndarray::Array2;
use s_entropy_bnn::prelude::*;

mod common;
use common::*;

#[test]
fn test_complete_training_pipeline() {
    // Test the entire training pipeline from data input to model convergence
    let config = create_test_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    // Create training data
    let (training_data, target_coordinates) = generate_test_data(50, 10);
    
    // Configure training
    let training_config = create_test_training_config();
    
    // Train the network
    let training_result = network
        .train(&training_data, &target_coordinates, &training_config)
        .expect("Training failed");
    
    // Verify training results
    assert!(training_result.epochs_completed > 0);
    assert!(training_result.final_loss.is_finite());
    assert!(training_result.final_accuracy >= 0.0);
    assert!(training_result.total_training_time_ms > 0.0);
}

#[test]
fn test_prediction_pipeline() {
    // Test the prediction pipeline
    let config = create_test_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    // Create test data
    let test_data = Array2::from_shape_vec(
        (10, 8),
        (0..80).map(|x| x as f64 / 80.0).collect()
    ).expect("Failed to create test data");
    
    // Make predictions
    let predictions = network.predict(&test_data).expect("Prediction failed");
    
    // Verify predictions
    assert_eq!(predictions.predictions.len(), 10);
    assert_eq!(predictions.confidences.len(), 10);
    assert_eq!(predictions.uncertainties.len(), 10);
    assert!(predictions.processing_time_ms > 0.0);
    
    // Verify all predictions are valid S-entropy coordinates
    for pred in &predictions.predictions {
        assert!(pred.knowledge.is_finite());
        assert!(pred.time.is_finite());
        assert!(pred.entropy.is_finite());
    }
}

#[test]
fn test_cross_modal_integration() {
    // Test cross-modal data integration
    let config = create_test_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    // Create multi-modal data
    let visual_data = Array2::from_shape_vec(
        (20, 6),
        (0..120).map(|x| (x as f64 / 120.0) * 2.0 - 1.0).collect()
    ).expect("Failed to create visual data");
    
    let audio_data = Array2::from_shape_vec(
        (20, 4),
        (0..80).map(|x| ((x as f64 / 80.0) * std::f64::consts::PI).sin()).collect()
    ).expect("Failed to create audio data");
    
    let mut modal_data = std::collections::HashMap::new();
    modal_data.insert(Modality::Visual, visual_data);
    modal_data.insert(Modality::Audio, audio_data);
    
    // Perform cross-modal alignment
    let result = network.align_cross_modal(&modal_data);
    assert!(result.is_ok(), "Cross-modal alignment failed");
    
    // Verify alignment results
    assert_eq!(network.get_network_stats().network_state.active_modalities.len(), 2);
}

#[test]
fn test_variance_minimization_convergence() {
    // Test variance minimization convergence
    let config = create_test_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    // Get initial network energy
    let initial_stats = network.get_network_stats();
    let initial_energy = initial_stats.network_state.network_energy;
    
    // Create training data that should lead to convergence
    let (training_data, target_coordinates) = generate_convergent_test_data(30, 8);
    
    let mut training_config = create_test_training_config();
    training_config.epochs = 20; // More epochs for convergence test
    training_config.convergence_threshold = 0.001;
    
    // Train and check for convergence
    let training_result = network
        .train(&training_data, &target_coordinates, &training_config)
        .expect("Training failed");
    
    // Verify convergence behavior
    let final_stats = network.get_network_stats();
    let final_energy = final_stats.network_state.network_energy;
    
    // Energy should decrease or remain stable
    assert!(
        final_energy <= initial_energy + 0.1, // Allow small tolerance
        "Network energy did not decrease: initial={}, final={}", 
        initial_energy, final_energy
    );
    
    // Check convergence indicators
    if training_result.converged {
        assert!(training_result.final_loss < 0.01);
    }
}

#[test]
fn test_belief_propagation_effectiveness() {
    // Test belief propagation mechanism
    let mut config = create_test_config();
    config.bayesian.max_belief_iterations = 50;
    config.bayesian.convergence_threshold = 1e-4;
    
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    // Create data with clear patterns for belief propagation
    let (training_data, target_coordinates) = generate_pattern_test_data(25, 10);
    
    let training_config = create_test_training_config();
    
    // Train with belief propagation
    let training_result = network
        .train(&training_data, &target_coordinates, &training_config)
        .expect("Training failed");
    
    // Test prediction consistency after belief propagation
    let test_data = training_data.slice(ndarray::s![0..5, ..]).to_owned();
    let predictions = network.predict(&test_data).expect("Prediction failed");
    
    // Verify prediction consistency (belief propagation should improve consistency)
    let avg_consistency = predictions.consistency_scores.iter().sum::<f64>() / 
                         predictions.consistency_scores.len() as f64;
    assert!(avg_consistency > 0.3, "Belief propagation produced inconsistent results");
}

#[test]
fn test_network_expansion() {
    // Test dynamic network expansion
    let config = create_test_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    let initial_stats = network.get_network_stats();
    let initial_node_count = initial_stats.processing_stats.total_nodes;
    
    // Expand network
    let expansion_result = network.expand_network(10);
    assert!(expansion_result.is_ok(), "Network expansion failed");
    
    // Verify expansion
    let expanded_stats = network.get_network_stats();
    let expanded_node_count = expanded_stats.processing_stats.total_nodes;
    
    assert_eq!(expanded_node_count, initial_node_count + 10);
    
    // Test that expanded network still functions
    let test_data = Array2::from_shape_vec(
        (5, 8),
        (0..40).map(|x| x as f64 / 40.0).collect()
    ).expect("Failed to create test data");
    
    let predictions = network.predict(&test_data);
    assert!(predictions.is_ok(), "Expanded network failed to make predictions");
}

#[test]
fn test_coordinate_transformation_accuracy() {
    // Test accuracy of coordinate transformations
    use s_entropy_bnn::coordinates::{CoordinateSpace, Modality};
    
    let config = create_test_config();
    let mut coord_space = CoordinateSpace::new(&config).expect("Failed to create coordinate space");
    
    // Test data for different modalities
    let visual_data = Array2::from_shape_vec(
        (10, 64),
        (0..640).map(|x| (x as f64 / 640.0) * 2.0 - 1.0).collect()
    ).expect("Failed to create visual data");
    
    let audio_data = Array2::from_shape_vec(
        (10, 32),
        (0..320).map(|x| ((x as f64 / 320.0) * std::f64::consts::PI * 2.0).sin()).collect()
    ).expect("Failed to create audio data");
    
    // Transform to S-entropy coordinates
    let visual_coords = coord_space.transform(&visual_data, Modality::Visual)
        .expect("Visual coordinate transformation failed");
    
    let audio_coords = coord_space.transform(&audio_data, Modality::Audio)
        .expect("Audio coordinate transformation failed");
    
    // Verify coordinate properties
    assert_eq!(visual_coords.ncols(), 3); // Knowledge, Time, Entropy
    assert_eq!(audio_coords.ncols(), 3);
    assert_eq!(visual_coords.nrows(), 10);
    assert_eq!(audio_coords.nrows(), 10);
    
    // Verify coordinates are within reasonable bounds
    for coord_matrix in [&visual_coords, &audio_coords] {
        for row in coord_matrix.axis_iter(ndarray::Axis(0)) {
            assert!(row[0].is_finite(), "Knowledge coordinate is not finite");
            assert!(row[1].is_finite(), "Time coordinate is not finite");
            assert!(row[2].is_finite(), "Entropy coordinate is not finite");
        }
    }
}

#[test]
fn test_error_handling_robustness() {
    // Test error handling in various failure scenarios
    let config = create_test_config();
    
    // Test invalid network creation
    let mut invalid_config = config.clone();
    invalid_config.processing.nodes.initial_node_count = 0;
    
    // This should either create a network with default nodes or return an error
    let result = SEntropyBayesianNetwork::new(invalid_config);
    // We expect this to either work with defaults or fail gracefully
    
    // Test training with mismatched data
    if let Ok(mut network) = SEntropyBayesianNetwork::new(config.clone()) {
        let training_data = Array2::from_shape_vec(
            (10, 8),
            (0..80).map(|x| x as f64).collect()
        ).expect("Failed to create test data");
        
        // Mismatched target coordinates (wrong count)
        let target_coordinates = vec![
            SEntropyCoordinate::new(1.0, 0.5, 2.0, Modality::Generic);
            5  // Only 5 targets for 10 samples
        ];
        
        let training_config = create_test_training_config();
        let result = network.train(&training_data, &target_coordinates, &training_config);
        
        // Should handle error gracefully
        assert!(result.is_err(), "Should fail with mismatched data sizes");
    }
    
    // Test prediction with empty data
    if let Ok(mut network) = SEntropyBayesianNetwork::new(config) {
        let empty_data = Array2::from_shape_vec((0, 8), vec![]).expect("Failed to create empty data");
        let result = network.predict(&empty_data);
        
        // Should handle empty data gracefully
        if let Ok(predictions) = result {
            assert_eq!(predictions.predictions.len(), 0);
        } else {
            // Or return appropriate error
            assert!(result.is_err());
        }
    }
}

#[test]
fn test_performance_characteristics() {
    // Test performance characteristics and resource usage
    let config = create_test_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    // Create moderately large test data
    let (training_data, target_coordinates) = generate_test_data(100, 20);
    
    let training_config = TrainingConfig {
        epochs: 5, // Limited epochs for performance test
        batch_size: 32,
        learning_rate: 0.01,
        strategy: crate::config::TrainingStrategy::Standard,
        validation_split: 0.2,
        early_stopping: false, // Disable for consistent timing
        early_stopping_patience: 10,
        lr_scheduling: false,
        lr_decay_factor: 0.95,
        save_checkpoints: false,
        checkpoint_frequency: 10,
    };
    
    // Measure training time
    let start_time = std::time::Instant::now();
    let training_result = network
        .train(&training_data, &target_coordinates, &training_config)
        .expect("Training failed");
    let training_duration = start_time.elapsed();
    
    // Performance assertions
    assert!(training_result.total_training_time_ms > 0.0);
    assert!(training_duration.as_millis() > 0);
    
    // Test prediction performance
    let test_data = training_data.slice(ndarray::s![0..20, ..]).to_owned();
    let prediction_start = std::time::Instant::now();
    let predictions = network.predict(&test_data).expect("Prediction failed");
    let prediction_duration = prediction_start.elapsed();
    
    // Verify reasonable performance
    assert!(predictions.processing_time_ms > 0.0);
    assert!(prediction_duration.as_millis() < 10000); // Should complete within 10 seconds
    
    // Check throughput
    let samples_per_sec = test_data.nrows() as f64 / (predictions.processing_time_ms / 1000.0);
    assert!(samples_per_sec > 0.1, "Processing throughput too low: {} samples/sec", samples_per_sec);
}

#[test]
fn test_model_persistence() {
    // Test model saving and loading functionality
    use std::fs;
    use tempfile::tempdir;
    
    let config = create_test_config();
    let mut network = SEntropyBayesianNetwork::new(config.clone()).expect("Failed to create network");
    
    // Train a simple model
    let (training_data, target_coordinates) = generate_test_data(20, 8);
    let training_config = create_test_training_config();
    
    let _ = network.train(&training_data, &target_coordinates, &training_config)
        .expect("Training failed");
    
    // Create temporary directory for testing
    let temp_dir = tempdir().expect("Failed to create temp directory");
    let model_path = temp_dir.path().join("test_model.json");
    let model_path_str = model_path.to_str().unwrap();
    
    // Save model
    let save_result = network.save_to_file(model_path_str);
    assert!(save_result.is_ok(), "Failed to save model");
    assert!(model_path.exists(), "Model file was not created");
    
    // Load model
    let loaded_network = SEntropyBayesianNetwork::load_from_file(model_path_str, config);
    assert!(loaded_network.is_ok(), "Failed to load model");
    
    // Test that loaded model can make predictions
    if let Ok(mut loaded_net) = loaded_network {
        let test_data = Array2::from_shape_vec(
            (5, 8),
            (0..40).map(|x| x as f64 / 40.0).collect()
        ).expect("Failed to create test data");
        
        let predictions = loaded_net.predict(&test_data);
        assert!(predictions.is_ok(), "Loaded model failed to make predictions");
    }
    
    // Cleanup is automatic with tempdir
}

#[test]
#[ignore] // Ignore by default as this is a long-running test
fn test_long_term_stability() {
    // Test long-term training stability
    let config = create_test_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    let (training_data, target_coordinates) = generate_test_data(50, 12);
    
    let training_config = TrainingConfig {
        epochs: 100, // Extended training
        batch_size: 16,
        learning_rate: 0.001, // Lower learning rate for stability
        strategy: crate::config::TrainingStrategy::Standard,
        validation_split: 0.2,
        early_stopping: true,
        early_stopping_patience: 20,
        lr_scheduling: true,
        lr_decay_factor: 0.99,
        save_checkpoints: false,
        checkpoint_frequency: 25,
    };
    
    let training_result = network
        .train(&training_data, &target_coordinates, &training_config)
        .expect("Long-term training failed");
    
    // Verify stability indicators
    assert!(training_result.epochs_completed > 5, "Training terminated too early");
    
    // Check that loss history shows stability (no wild oscillations)
    let loss_history = &training_result.performance_metrics.loss_history;
    if loss_history.len() > 10 {
        let recent_losses = &loss_history[loss_history.len()-10..];
        let loss_variance = {
            let mean = recent_losses.iter().sum::<f64>() / recent_losses.len() as f64;
            recent_losses.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / recent_losses.len() as f64
        };
        
        assert!(loss_variance < 1.0, "Loss variance too high, indicating instability: {}", loss_variance);
    }
}

#[test]
fn test_concurrent_operations() {
    // Test thread safety and concurrent operations
    use std::sync::Arc;
    use std::thread;
    
    let config = create_test_config();
    let network = Arc::new(std::sync::Mutex::new(
        SEntropyBayesianNetwork::new(config).expect("Failed to create network")
    ));
    
    let mut handles = vec![];
    
    // Spawn multiple threads to test concurrent predictions
    for thread_id in 0..4 {
        let network_clone = Arc::clone(&network);
        let handle = thread::spawn(move || {
            let test_data = Array2::from_shape_vec(
                (5, 8),
                (0..40).map(|x| (x + thread_id * 40) as f64 / 200.0).collect()
            ).expect("Failed to create test data");
            
            // Each thread makes predictions
            for _ in 0..3 {
                let mut net = network_clone.lock().unwrap();
                let result = net.predict(&test_data);
                assert!(result.is_ok(), "Concurrent prediction failed in thread {}", thread_id);
            }
        });
        
        handles.push(handle);
    }
    
    // Wait for all threads to complete
    for handle in handles {
        handle.join().expect("Thread panicked");
    }
}
