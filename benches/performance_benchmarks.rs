//! Performance benchmarks for S-Entropy Bayesian Neural Networks
//!
//! This benchmark suite measures the performance of key components of the S-Entropy framework
//! and compares them against baseline implementations where applicable.

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use ndarray::Array2;
use s_entropy_bnn::prelude::*;
use std::time::Duration;

mod bench_utils;
use bench_utils::*;

/// Benchmark coordinate transformation performance
fn benchmark_coordinate_transformation(c: &mut Criterion) {
    let mut group = c.benchmark_group("coordinate_transformation");
    group.measurement_time(Duration::from_secs(10));
    
    let config = create_benchmark_config();
    let mut coord_space = s_entropy_bnn::coordinates::CoordinateSpace::new(&config)
        .expect("Failed to create coordinate space");
    
    // Test different data sizes and modalities
    let sizes = vec![10, 50, 100, 500, 1000];
    let modalities = vec![
        ("Visual", Modality::Visual, 64),
        ("Audio", Modality::Audio, 32),
        ("Semantic", Modality::Semantic, 128),
        ("Generic", Modality::Generic, 16),
    ];
    
    for (modality_name, modality, n_features) in modalities {
        for &size in &sizes {
            let data = generate_benchmark_data(size, n_features, 42);
            
            group.bench_with_input(
                BenchmarkId::new(format!("{}_transform", modality_name), size),
                &size,
                |b, _| {
                    b.iter(|| {
                        coord_space.transform(black_box(&data), black_box(modality))
                            .expect("Transformation failed")
                    });
                },
            );
        }
    }
    
    group.finish();
}

/// Benchmark tri-dimensional node processing
fn benchmark_node_processing(c: &mut Criterion) {
    let mut group = c.benchmark_group("node_processing");
    group.measurement_time(Duration::from_secs(8));
    
    let config = create_benchmark_config();
    let coordinate = SEntropyCoordinate::new(0.5, -0.3, 1.2, Modality::Generic);
    let mut node = TriDimensionalNode::new(0, coordinate, &config)
        .expect("Failed to create node");
    
    let input_sizes = vec![5, 10, 20, 50, 100];
    
    for &input_size in &input_sizes {
        let input_data = generate_node_input(input_size);
        
        group.bench_with_input(
            BenchmarkId::new("single_node_process", input_size),
            &input_size,
            |b, _| {
                b.iter(|| {
                    node.process(black_box(&input_data.view()))
                        .expect("Node processing failed")
                });
            },
        );
    }
    
    group.finish();
}

/// Benchmark network processing performance
fn benchmark_network_processing(c: &mut Criterion) {
    let mut group = c.benchmark_group("network_processing");
    group.measurement_time(Duration::from_secs(15));
    
    let configs = vec![
        ("Small", create_small_network_config()),
        ("Medium", create_medium_network_config()),
        ("Large", create_large_network_config()),
    ];
    
    let data_sizes = vec![10, 50, 100];
    
    for (config_name, config) in configs {
        let mut network = NodeNetwork::new(&config).expect("Failed to create network");
        
        for &data_size in &data_sizes {
            let input_data = generate_benchmark_data(data_size, 10, 123);
            
            group.bench_with_input(
                BenchmarkId::new(format!("{}_network", config_name), data_size),
                &data_size,
                |b, _| {
                    b.iter(|| {
                        network.process(black_box(&input_data))
                            .expect("Network processing failed")
                    });
                },
            );
        }
    }
    
    group.finish();
}

/// Benchmark variance minimization performance
fn benchmark_variance_minimization(c: &mut Criterion) {
    let mut group = c.benchmark_group("variance_minimization");
    group.measurement_time(Duration::from_secs(12));
    
    let config = create_benchmark_config();
    let mut variance_minimizer = VarianceMinimizer::new(&config);
    
    let node_counts = vec![5, 10, 20, 50];
    
    for &node_count in &node_counts {
        let mut nodes = create_test_nodes(node_count, &config);
        let targets = create_minimization_targets(node_count);
        
        group.bench_with_input(
            BenchmarkId::new("minimize_variance", node_count),
            &node_count,
            |b, _| {
                b.iter(|| {
                    variance_minimizer.minimize_network_variance(
                        black_box(&mut nodes),
                        black_box(&targets),
                    ).expect("Variance minimization failed")
                });
            },
        );
    }
    
    group.finish();
}

/// Benchmark belief propagation performance
fn benchmark_belief_propagation(c: &mut Criterion) {
    let mut group = c.benchmark_group("belief_propagation");
    group.measurement_time(Duration::from_secs(20));
    
    let config = create_benchmark_config();
    let mut belief_propagator = BeliefPropagator::new(&config);
    
    let network_sizes = vec![10, 25, 50];
    let iteration_counts = vec![5, 10, 20];
    
    for &network_size in &network_sizes {
        for &iterations in &iteration_counts {
            let mut config_variant = config.clone();
            config_variant.bayesian.max_belief_iterations = iterations;
            config_variant.processing.nodes.initial_node_count = network_size;
            
            let mut network = NodeNetwork::new(&config_variant)
                .expect("Failed to create network");
            let target_beliefs = create_target_beliefs(network_size);
            
            group.bench_with_input(
                BenchmarkId::new(format!("propagate_{}iter", iterations), network_size),
                &network_size,
                |b, _| {
                    b.iter(|| {
                        belief_propagator.propagate_beliefs(
                            black_box(&mut network),
                            black_box(&target_beliefs),
                        ).expect("Belief propagation failed")
                    });
                },
            );
        }
    }
    
    group.finish();
}

/// Benchmark complete training pipeline
fn benchmark_training_pipeline(c: &mut Criterion) {
    let mut group = c.benchmark_group("training_pipeline");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(10); // Fewer samples for expensive operations
    
    let training_scenarios = vec![
        ("Quick", 10, 5, 8),   // epochs, samples, features
        ("Standard", 5, 25, 12),
        ("Extended", 3, 50, 16),
    ];
    
    for (scenario_name, epochs, n_samples, n_features) in training_scenarios {
        let config = create_benchmark_config();
        
        group.bench_function(
            format!("full_training_{}", scenario_name),
            |b| {
                b.iter(|| {
                    let mut network = SEntropyBayesianNetwork::new(config.clone())
                        .expect("Failed to create network");
                    
                    let (training_data, target_coordinates) = 
                        generate_training_data(n_samples, n_features, 789);
                    
                    let training_config = TrainingConfig {
                        epochs,
                        batch_size: 16,
                        learning_rate: 0.02,
                        strategy: crate::config::TrainingStrategy::Standard,
                        validation_split: 0.0, // No validation for benchmarking
                        early_stopping: false,
                        early_stopping_patience: 10,
                        lr_scheduling: false,
                        lr_decay_factor: 0.95,
                        save_checkpoints: false,
                        checkpoint_frequency: 10,
                    };
                    
                    network.train(
                        black_box(&training_data),
                        black_box(&target_coordinates),
                        black_box(&training_config),
                    ).expect("Training failed")
                });
            },
        );
    }
    
    group.finish();
}

/// Benchmark prediction performance
fn benchmark_prediction_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("prediction_performance");
    group.measurement_time(Duration::from_secs(10));
    
    // Pre-train a network for prediction benchmarking
    let config = create_benchmark_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    // Quick training for consistent prediction performance
    let (training_data, target_coordinates) = generate_training_data(30, 10, 456);
    let training_config = TrainingConfig {
        epochs: 3,
        batch_size: 16,
        learning_rate: 0.03,
        strategy: crate::config::TrainingStrategy::Standard,
        validation_split: 0.0,
        early_stopping: false,
        early_stopping_patience: 5,
        lr_scheduling: false,
        lr_decay_factor: 0.95,
        save_checkpoints: false,
        checkpoint_frequency: 10,
    };
    
    network.train(&training_data, &target_coordinates, &training_config)
        .expect("Pre-training failed");
    
    let prediction_sizes = vec![1, 5, 10, 25, 50, 100];
    
    for &size in &prediction_sizes {
        let test_data = generate_benchmark_data(size, 10, 654);
        
        group.bench_with_input(
            BenchmarkId::new("predict", size),
            &size,
            |b, _| {
                b.iter(|| {
                    network.predict(black_box(&test_data))
                        .expect("Prediction failed")
                });
            },
        );
    }
    
    group.finish();
}

/// Benchmark cross-modal integration performance
fn benchmark_cross_modal_integration(c: &mut Criterion) {
    let mut group = c.benchmark_group("cross_modal_integration");
    group.measurement_time(Duration::from_secs(15));
    
    let config = create_benchmark_config();
    let mut network = SEntropyBayesianNetwork::new(config).expect("Failed to create network");
    
    let data_sizes = vec![10, 25, 50];
    let modality_counts = vec![2, 3, 4];
    
    for &data_size in &data_sizes {
        for &n_modalities in &modality_counts {
            let modal_data = generate_multimodal_benchmark_data(data_size, n_modalities);
            
            group.bench_with_input(
                BenchmarkId::new(format!("{}mod_align", n_modalities), data_size),
                &data_size,
                |b, _| {
                    b.iter(|| {
                        network.align_cross_modal(black_box(&modal_data))
                            .expect("Cross-modal alignment failed")
                    });
                },
            );
        }
    }
    
    group.finish();
}

/// Benchmark memory usage and allocation patterns
fn benchmark_memory_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_efficiency");
    group.measurement_time(Duration::from_secs(8));
    
    let config = create_benchmark_config();
    
    // Benchmark network creation memory footprint
    group.bench_function("network_creation", |b| {
        b.iter(|| {
            let network = SEntropyBayesianNetwork::new(black_box(config.clone()));
            black_box(network)
        });
    });
    
    // Benchmark coordinate transformation memory usage
    let large_data = generate_benchmark_data(1000, 128, 987);
    let mut coord_space = s_entropy_bnn::coordinates::CoordinateSpace::new(&config)
        .expect("Failed to create coordinate space");
    
    group.bench_function("large_coordinate_transform", |b| {
        b.iter(|| {
            coord_space.transform(black_box(&large_data), black_box(Modality::Visual))
                .expect("Transformation failed")
        });
    });
    
    group.finish();
}

/// Compare S-Entropy framework against baseline implementations
fn benchmark_comparison_baselines(c: &mut Criterion) {
    let mut group = c.benchmark_group("baseline_comparison");
    group.measurement_time(Duration::from_secs(15));
    
    let test_data = generate_benchmark_data(100, 20, 111);
    let config = create_benchmark_config();
    
    // S-Entropy framework
    let mut sentropy_network = SEntropyBayesianNetwork::new(config)
        .expect("Failed to create S-Entropy network");
    
    group.bench_function("sentropy_prediction", |b| {
        b.iter(|| {
            sentropy_network.predict(black_box(&test_data))
                .expect("S-Entropy prediction failed")
        });
    });
    
    // Simple baseline: direct coordinate mapping
    group.bench_function("baseline_direct_mapping", |b| {
        b.iter(|| {
            benchmark_direct_coordinate_mapping(black_box(&test_data))
        });
    });
    
    // Matrix multiplication baseline
    group.bench_function("baseline_matrix_multiply", |b| {
        b.iter(|| {
            benchmark_matrix_multiplication_baseline(black_box(&test_data))
        });
    });
    
    group.finish();
}

/// Benchmark scalability with different problem sizes
fn benchmark_scalability(c: &mut Criterion) {
    let mut group = c.benchmark_group("scalability");
    group.measurement_time(Duration::from_secs(25));
    group.sample_size(10);
    
    let problem_sizes = vec![
        ("Tiny", 10, 5, 8),     // samples, nodes, features
        ("Small", 50, 20, 16),
        ("Medium", 100, 50, 32),
        ("Large", 200, 100, 64),
    ];
    
    for (size_name, n_samples, n_nodes, n_features) in problem_sizes {
        let mut config = create_benchmark_config();
        config.processing.nodes.initial_node_count = n_nodes;
        config.processing.nodes.max_node_count = n_nodes * 2;
        
        let data = generate_benchmark_data(n_samples, n_features, 222);
        
        group.bench_function(
            format!("scalability_{}", size_name),
            |b| {
                b.iter(|| {
                    let mut network = SEntropyBayesianNetwork::new(config.clone())
                        .expect("Failed to create network");
                    
                    network.predict(black_box(&data))
                        .expect("Prediction failed")
                });
            },
        );
    }
    
    group.finish();
}

// Criterion group definitions
criterion_group!(
    benches,
    benchmark_coordinate_transformation,
    benchmark_node_processing,
    benchmark_network_processing,
    benchmark_variance_minimization,
    benchmark_belief_propagation,
    benchmark_training_pipeline,
    benchmark_prediction_performance,
    benchmark_cross_modal_integration,
    benchmark_memory_efficiency,
    benchmark_comparison_baselines,
    benchmark_scalability
);

criterion_main!(benches);
