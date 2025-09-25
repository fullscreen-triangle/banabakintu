#!/usr/bin/env python3
"""
Quick test script for S-Entropy Framework Validation Demo

Tests core functionality without running full validation suite.
"""

import numpy as np
import sys
import os
from pathlib import Path

# Add demo directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test that all validation modules can be imported."""
    print("Testing imports...")
    
    try:
        from validations.coordinate_transform_validation import CoordinateTransformValidator
        from validations.tri_dimensional_processing import TriDimensionalValidator  
        from validations.variance_minimization_demo import VarianceMinimizationValidator
        from validations.cross_modal_integration import CrossModalValidator
        from validations.meta_information_extraction import MetaInformationValidator
        from validations.bayesian_inference_validation import BayesianInferenceValidator
        from validations.performance_benchmarks import PerformanceBenchmarkValidator
        
        from utils.results_manager import ResultsManager
        from utils.visualization import VisualizationManager
        
        import config
        
        print("✓ All imports successful")
        return True
        
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_coordinate_transformation():
    """Test basic coordinate transformation functionality."""
    print("\nTesting coordinate transformation...")
    
    try:
        from validations.coordinate_transform_validation import CoordinateTransformValidator
        
        validator = CoordinateTransformValidator()
        
        # Test simple coordinate transformation
        test_data = np.random.randn(10, 5)
        coords = validator._transform_to_sentropy_coordinates(test_data, 'test')
        
        # Verify output shape
        assert coords.shape == (3,), f"Expected shape (3,), got {coords.shape}"
        assert not np.any(np.isnan(coords)), "Coordinates contain NaN values"
        
        print("✓ Coordinate transformation working")
        return True
        
    except Exception as e:
        print(f"✗ Coordinate transformation failed: {e}")
        return False

def test_results_manager():
    """Test results manager functionality."""
    print("\nTesting results manager...")
    
    try:
        from utils.results_manager import ResultsManager
        
        manager = ResultsManager(base_dir="test_results")
        
        # Test saving a simple result
        test_result = {
            'test_metric': 0.85,
            'test_array': np.array([1, 2, 3]),
            'test_nested': {'inner': 42}
        }
        
        filepath = manager.save_validation_result('test_validation', test_result)
        assert os.path.exists(filepath), f"Result file not created: {filepath}"
        
        # Test loading result
        loaded_result = manager.load_validation_result(filepath)
        assert 'test_metric' in loaded_result, "Test metric not found in loaded result"
        assert loaded_result['test_metric'] == 0.85, "Test metric value incorrect"
        
        # Cleanup
        if os.path.exists(filepath):
            os.remove(filepath)
        if os.path.exists("test_results"):
            os.rmdir("test_results/validations")
            os.rmdir("test_results/visualizations") 
            os.rmdir("test_results/benchmarks")
            os.rmdir("test_results/logs")
            os.rmdir("test_results")
        
        print("✓ Results manager working")
        return True
        
    except Exception as e:
        print(f"✗ Results manager failed: {e}")
        return False

def test_tri_dimensional_processing():
    """Test tri-dimensional processing functionality."""
    print("\nTesting tri-dimensional processing...")
    
    try:
        from validations.tri_dimensional_processing import TriDimensionalValidator
        
        validator = TriDimensionalValidator()
        
        # Test XOR combination
        result = validator._xor_combination(1, 0, 1)
        assert result == 0, f"XOR(1,0,1) should be 0, got {result}"
        
        result = validator._xor_combination(1, 1, 1)  
        assert result == 1, f"XOR(1,1,1) should be 1, got {result}"
        
        # Test individual dimension processing
        test_input = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        knowledge_output = validator._process_knowledge_dimension(test_input, 1.0)
        time_output = validator._process_time_dimension(test_input, 0.5)
        entropy_output = validator._process_entropy_dimension(test_input, 2.0)
        
        assert isinstance(knowledge_output, (int, float)), "Knowledge output not numeric"
        assert isinstance(time_output, (int, float)), "Time output not numeric"  
        assert isinstance(entropy_output, (int, float)), "Entropy output not numeric"
        
        print("✓ Tri-dimensional processing working")
        return True
        
    except Exception as e:
        print(f"✗ Tri-dimensional processing failed: {e}")
        return False

def test_variance_minimization():
    """Test variance minimization functionality."""
    print("\nTesting variance minimization...")
    
    try:
        from validations.variance_minimization_demo import VarianceMinimizationValidator
        
        validator = VarianceMinizationValidator()
        
        # Test system variance calculation
        test_state = np.random.randn(5, 3)
        variance = validator._calculate_system_variance(test_state)
        
        assert isinstance(variance, float), "Variance should be float"
        assert variance >= 0, "Variance should be non-negative"
        
        # Test variance gradient calculation
        gradient = validator._calculate_variance_gradient(test_state)
        assert gradient.shape == test_state.shape, "Gradient shape mismatch"
        
        print("✓ Variance minimization working")
        return True
        
    except Exception as e:
        print(f"✗ Variance minimization failed: {e}")
        return False

def test_configuration():
    """Test configuration loading."""
    print("\nTesting configuration...")
    
    try:
        import config
        
        assert hasattr(config, 'VALIDATION_CONFIG'), "VALIDATION_CONFIG not found"
        assert hasattr(config, 'SENTROPY_CONFIG'), "SENTROPY_CONFIG not found" 
        assert hasattr(config, 'VALIDATION_THRESHOLDS'), "VALIDATION_THRESHOLDS not found"
        
        # Test specific config values
        assert config.SENTROPY_CONFIG['coordinate_dimensions'] == 3, "Wrong coordinate dimensions"
        assert 'temporal' in config.SENTROPY_CONFIG['fuzzy_window_sizes'], "Temporal window size not found"
        
        print("✓ Configuration working")
        return True
        
    except Exception as e:
        print(f"✗ Configuration failed: {e}")
        return False

def main():
    """Run all tests."""
    print("S-Entropy Framework Validation Demo - Quick Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_coordinate_transformation,
        test_results_manager,
        test_tri_dimensional_processing,
        test_variance_minimization,
        test_configuration
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} crashed: {e}")
            failed += 1
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("✓ All tests passed! Demo is ready to run.")
        print("\nTo run full validation suite:")
        print("python validate_framework.py")
        return True
    else:
        print("✗ Some tests failed. Please check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
