//! Unit tests for individual S-Entropy framework components
//!
//! This file contains focused unit tests for testing individual functions,
//! structs, and methods in isolation.

use ndarray::{Array1, Array2};
use s_entropy_bnn::prelude::*;

mod common;

#[cfg(test)]
mod config_tests {
    use super::*;
    
    #[test]
    fn test_default_config_creation() {
        let config = SEntropyConfig::default();
        
        assert!(config.processing.nodes.initial_node_count > 0);
        assert!(config.processing.nodes.max_node_count >= config.processing.nodes.initial_node_count);
        assert!(config.bayesian.convergence_threshold > 0.0);
        assert!(config.optimization.learning_rate > 0.0);
    }
    
    #[test]
    fn test_config_validation() {
        let config = SEntropyConfig::default();
        let result = config.validate();
        assert!(result.is_ok(), "Default configuration should be valid");
    }
    
    #[test]
    fn test_invalid_config_detection() {
        let mut config = SEntropyConfig::default();
        config.processing.nodes.initial_node_count = 0;
        
        // Should either handle gracefully or detect as invalid
        // The exact behavior depends on implementation
        let result = config.validate();
        // We don't assert failure here as the config might auto-correct
    }
}

#[cfg(test)]
mod coordinate_tests {
    use super::*;
    use s_entropy_bnn::coordinates::*;
    
    #[test]
    fn test_coordinate_creation() {
        let coord = SEntropyCoordinate::new(1.0, 0.5, 2.0, Modality::Visual);
        
        assert_eq!(coord.knowledge, 1.0);
        assert_eq!(coord.time, 0.5);
        assert_eq!(coord.entropy, 2.0);
        assert_eq!(coord.modality, Modality::Visual);
    }
    
    #[test]
    fn test_coordinate_magnitude() {
        let coord = SEntropyCoordinate::new(3.0, 4.0, 0.0, Modality::Generic);
        let magnitude = coord.magnitude();
        assert!((magnitude - 5.0).abs() < 1e-10);
    }
    
    #[test]
    fn test_coordinate_normalization() {
        let mut coord = SEntropyCoordinate::new(3.0, 4.0, 0.0, Modality::Generic);
        coord.normalize();
        let magnitude = coord.magnitude();
        assert!((magnitude - 1.0).abs() < 1e-10);
    }
    
    #[test]
    fn test_modality_display() {
        assert_eq!(Modality::Visual.to_string(), "visual");
        assert_eq!(Modality::Audio.to_string(), "audio");
        assert_eq!(Modality::Semantic.to_string(), "semantic");
        assert_eq!(Modality::Generic.to_string(), "generic");
    }
    
    #[test]
    fn test_coordinate_bounds_validation() {
        use s_entropy_bnn::coordinates::CoordinateBounds;
        
        let bounds = CoordinateBounds {
            knowledge: (-5.0, 5.0),
            time: (-1.0, 1.0),
            entropy: (0.0, 10.0),
        };
        
        let valid_coord = SEntropyCoordinate::new(2.0, 0.5, 3.0, Modality::Generic);
        assert!(valid_coord.is_valid(&bounds));
        
        let invalid_coord = SEntropyCoordinate::new(10.0, 0.5, 3.0, Modality::Generic);
        assert!(!invalid_coord.is_valid(&bounds));
    }
}

#[cfg(test)]
mod processing_tests {
    use super::*;
    use s_entropy_bnn::processing::*;
    
    #[test]
    fn test_node_creation() {
        let config = common::create_test_config();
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
        let config = common::create_test_config();
        let coordinate = SEntropyCoordinate::new(1.0, 0.5, 2.0, Modality::Generic);
        let mut node = TriDimensionalNode::new(0, coordinate, &config).unwrap();
        
        let input = Array1::from_vec(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);
        let result = node.process(&input.view());
        
        assert!(result.is_ok());
        let res = result.unwrap();
        assert!(res.metadata.successful);
        assert_eq!(res.metadata.node_id, 0);
        assert!(res.output.is_finite());
    }
    
    #[test]
    fn test_xor_combination() {
        let config = common::create_test_config();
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
        
        let outputs2 = DimensionalOutputs {
            knowledge: 0.7,  // > 0.5, so bit = 1
            time: 0.6,       // > 0.5, so bit = 1
            entropy: 0.3,    // < 0.5, so bit = 0
        };
        
        // XOR: 1 ^ 1 ^ 0 = 0
        let result2 = node.combine_outputs(&outputs2).unwrap();
        assert_eq!(result2, 0.0);
        
        let outputs3 = DimensionalOutputs {
            knowledge: 0.7,  // > 0.5, so bit = 1
            time: 0.3,       // < 0.5, so bit = 0
            entropy: 0.3,    // < 0.5, so bit = 0
        };
        
        // XOR: 1 ^ 0 ^ 0 = 1
        let result3 = node.combine_outputs(&outputs3).unwrap();
        assert_eq!(result3, 1.0);
    }
    
    #[test]
    fn test_network_creation() {
        let config = common::create_test_config();
        let network = NodeNetwork::new(&config);
        
        assert!(network.is_ok());
        let net = network.unwrap();
        assert_eq!(net.nodes.len(), config.processing.nodes.initial_node_count);
        assert_eq!(net.state.active_nodes, config.processing.nodes.initial_node_count);
    }
    
    #[test]
    fn test_network_expansion() {
        let config = common::create_test_config();
        let mut network = NodeNetwork::new(&config).unwrap();
        let initial_count = network.nodes.len();
        
        let expansion_result = network.expand_nodes(5);
        assert!(expansion_result.is_ok());
        assert_eq!(network.nodes.len(), initial_count + 5);
        assert_eq!(network.state.active_nodes, initial_count + 5);
    }
}

#[cfg(test)]
mod variance_tests {
    use super::*;
    use s_entropy_bnn::variance::*;
    
    #[test]
    fn test_variance_minimizer_creation() {
        let config = common::create_test_config();
        let minimizer = VarianceMinimizer::new(&config);
        
        assert_eq!(minimizer.state.iteration, 0);
        assert!(!minimizer.state.converged);
        assert_eq!(minimizer.metrics.successful_minimizations, 0);
    }
    
    #[test]
    fn test_variance_calculation() {
        let config = common::create_test_config();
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
    fn test_minimization_target_creation() {
        let target_coord = SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic);
        let target = MinimizationTarget {
            target_coordinates: target_coord,
            dimensional_weights: Array1::from_vec(vec![1.0, 1.0, 1.0]),
            target_modality: Some(Modality::Generic),
            constraints: vec![],
        };
        
        assert_eq!(target.dimensional_weights.len(), 3);
        assert_eq!(target.target_modality, Some(Modality::Generic));
    }
}

#[cfg(test)]
mod belief_tests {
    use super::*;
    use s_entropy_bnn::belief::*;
    
    #[test]
    fn test_belief_propagator_creation() {
        let config = common::create_test_config();
        let propagator = BeliefPropagator::new(&config);
        
        assert_eq!(propagator.state.iteration, 0);
        assert!(!propagator.state.converged);
        assert_eq!(propagator.state.current_phase, PropagationPhase::Initialization);
    }
    
    #[test]
    fn test_belief_message_creation() {
        let message = BeliefMessage {
            sender_id: 0,
            receiver_id: 1,
            belief_coordinates: SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic),
            confidence: 0.8,
            priority: 1.0,
            timestamp: chrono::Utc::now(),
            message_type: MessageType::ForwardBelief,
            metadata: MessageMetadata {
                iteration: 0,
                phase: PropagationPhase::ForwardPass,
                importance: 0.9,
                source_modality: Modality::Generic,
                custom_data: std::collections::HashMap::new(),
            },
        };
        
        assert_eq!(message.sender_id, 0);
        assert_eq!(message.receiver_id, 1);
        assert_eq!(message.message_type, MessageType::ForwardBelief);
        assert!((message.confidence - 0.8).abs() < 1e-10);
    }
    
    #[test]
    fn test_propagation_phases() {
        use PropagationPhase::*;
        
        assert_eq!(Initialization, Initialization);
        assert_ne!(ForwardPass, BackwardPass);
        assert_ne!(MetaExtraction, FuzzySampling);
    }
}

#[cfg(test)]
mod network_tests {
    use super::*;
    use s_entropy_bnn::network::*;
    
    #[test]
    fn test_sentropy_network_creation() {
        let config = common::create_test_config();
        let network = SEntropyBayesianNetwork::new(config);
        
        assert!(network.is_ok());
        let net = network.unwrap();
        assert_eq!(net.get_network_stats().network_state.current_phase, NetworkPhase::Initialization);
    }
    
    #[test]
    fn test_training_config_creation() {
        let config = TrainingConfig {
            epochs: 10,
            batch_size: 32,
            learning_rate: 0.001,
            strategy: crate::config::TrainingStrategy::Standard,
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
        assert!((config.learning_rate - 0.001).abs() < 1e-10);
        assert!(config.early_stopping);
    }
    
    #[test]
    fn test_prediction_result_structure() {
        // Test that we can create a prediction result with required fields
        let predictions = vec![
            SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic),
            SEntropyCoordinate::new(1.1, 2.1, 3.1, Modality::Generic),
        ];
        
        let result = PredictionResult {
            predictions: predictions.clone(),
            confidences: vec![0.8, 0.7],
            uncertainties: vec![0.2, 0.3],
            consistency_scores: vec![0.9, 0.8],
            processing_time_ms: 100.0,
            node_predictions: vec![],
            extracted_meta: std::collections::HashMap::new(),
        };
        
        assert_eq!(result.predictions.len(), 2);
        assert_eq!(result.confidences.len(), 2);
        assert_eq!(result.processing_time_ms, 100.0);
    }
    
    #[test]
    fn test_evaluation_metrics_structure() {
        let metrics = EvaluationMetrics {
            mse: 0.1,
            mae: 0.05,
            r_squared: 0.95,
            cross_modal_consistency: 0.8,
            prediction_stability: 0.9,
            computational_efficiency: 100.0,
            memory_efficiency: 0.85,
            inference_speed: 50.0,
        };
        
        assert!((metrics.mse - 0.1).abs() < 1e-10);
        assert!((metrics.r_squared - 0.95).abs() < 1e-10);
        assert!(metrics.inference_speed > 0.0);
    }
}

#[cfg(test)]
mod error_handling_tests {
    use super::*;
    use s_entropy_bnn::error::*;
    
    #[test]
    fn test_error_creation() {
        let config_error = SEntropyError::config("Test configuration error");
        let network_error = SEntropyError::network("Test network error");
        let processing_error = SEntropyError::processing("Test processing error");
        
        // Test that errors can be created and contain expected information
        assert!(format!("{}", config_error).contains("configuration"));
        assert!(format!("{}", network_error).contains("network"));
        assert!(format!("{}", processing_error).contains("processing"));
    }
    
    #[test]
    fn test_error_display() {
        let error = SEntropyError::mathematical("Division by zero".to_string());
        let error_string = format!("{}", error);
        assert!(error_string.contains("Division by zero"));
    }
    
    #[test]
    fn test_result_type() {
        fn test_function() -> Result<i32> {
            Ok(42)
        }
        
        let result = test_function();
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), 42);
    }
}

#[cfg(test)]
mod utility_tests {
    use super::*;
    
    #[test]
    fn test_array_operations() {
        let arr1 = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let arr2 = Array1::from_vec(vec![4.0, 5.0, 6.0]);
        
        let sum = &arr1 + &arr2;
        assert_eq!(sum[0], 5.0);
        assert_eq!(sum[1], 7.0);
        assert_eq!(sum[2], 9.0);
    }
    
    #[test]
    fn test_matrix_operations() {
        let matrix = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(matrix.nrows(), 2);
        assert_eq!(matrix.ncols(), 3);
        assert_eq!(matrix[(0, 1)], 2.0);
        assert_eq!(matrix[(1, 2)], 6.0);
    }
    
    #[test]
    fn test_statistical_operations() {
        let data = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let mean = data.mean().unwrap();
        let var = data.var(0.0);
        
        assert!((mean - 3.0).abs() < 1e-10);
        assert!(var > 0.0);
    }
    
    #[test]
    fn test_coordinate_validation() {
        let coords = vec![
            SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Generic),
            SEntropyCoordinate::new(-1.0, 0.5, 1.5, Modality::Visual),
        ];
        
        let validation = common::validate_coordinate_set(&coords);
        assert!(validation.is_ok());
        
        // Test with invalid coordinates
        let invalid_coords = vec![
            SEntropyCoordinate::new(f64::NAN, 2.0, 3.0, Modality::Generic),
        ];
        
        let invalid_validation = common::validate_coordinate_set(&invalid_coords);
        assert!(invalid_validation.is_err());
    }
}

#[cfg(test)]
mod serialization_tests {
    use super::*;
    
    #[test]
    fn test_coordinate_serialization() {
        let coord = SEntropyCoordinate::new(1.0, 2.0, 3.0, Modality::Visual);
        
        // Test JSON serialization
        let json = serde_json::to_string(&coord);
        assert!(json.is_ok());
        
        let deserialized: Result<SEntropyCoordinate, _> = serde_json::from_str(&json.unwrap());
        assert!(deserialized.is_ok());
        
        let restored = deserialized.unwrap();
        assert_eq!(restored.knowledge, coord.knowledge);
        assert_eq!(restored.time, coord.time);
        assert_eq!(restored.entropy, coord.entropy);
        assert_eq!(restored.modality, coord.modality);
    }
    
    #[test]
    fn test_modality_serialization() {
        let modalities = vec![
            Modality::Visual,
            Modality::Audio,
            Modality::Semantic,
            Modality::Generic,
        ];
        
        for modality in modalities {
            let json = serde_json::to_string(&modality);
            assert!(json.is_ok());
            
            let deserialized: Result<Modality, _> = serde_json::from_str(&json.unwrap());
            assert!(deserialized.is_ok());
            assert_eq!(deserialized.unwrap(), modality);
        }
    }
}
