"""
Configuration settings for S-Entropy Framework Validation Demo
"""

import numpy as np

# General validation settings
VALIDATION_CONFIG = {
    'random_seed': 42,
    'output_precision': 4,
    'enable_visualizations': True,
    'save_intermediate_results': True
}

# S-Entropy framework parameters
SENTROPY_CONFIG = {
    'coordinate_dimensions': 3,  # Knowledge, Time, Entropy
    'convergence_threshold': 1e-6,
    'max_iterations': 1000,
    'variance_minimization_rate': 0.01,
    'fuzzy_window_sizes': {
        'temporal': 0.3,
        'informational': 0.5,
        'entropic': 0.4
    }
}

# Validation thresholds
VALIDATION_THRESHOLDS = {
    'coordinate_convergence': 0.1,
    'cross_modal_convergence': 0.15,
    'variance_equilibrium': 1e-5,
    'bayesian_r_hat': 1.1,
    'performance_improvement_min': 0.05
}

# Test data generation parameters
DATA_GENERATION = {
    'default_n_samples': 1000,
    'default_n_features': 20,
    'noise_levels': [0.01, 0.05, 0.1, 0.2],
    'complexity_levels': [1, 3, 5, 10, 20]
}

# Performance benchmarking settings
BENCHMARKING = {
    'baseline_methods': ['mlp', 'random_forest', 'svm'],
    'cross_validation_folds': 5,
    'performance_metrics': ['accuracy', 'precision', 'recall', 'f1', 'mse', 'r2'],
    'scalability_test_sizes': [100, 500, 1000, 2000, 5000, 10000]
}

# Visualization settings
VISUALIZATION = {
    'figure_size': (12, 8),
    'dpi': 300,
    'color_palette': 'husl',
    'save_format': 'png',
    'font_size': 10
}

# Results storage
RESULTS_CONFIG = {
    'base_output_dir': 'results',
    'create_timestamped_dirs': True,
    'compress_large_results': True,
    'max_result_file_size_mb': 100
}
