#!/usr/bin/env python3
"""
S-Entropy Bayesian Neural Network Framework Validation

Comprehensive validation suite for all theoretical components of the S-Entropy framework.
Results are stored in JSON format with accompanying visualizations.
"""

import json
import os
import sys
import logging
from datetime import datetime
from pathlib import Path

# Import validation modules
from validations.coordinate_transform_validation import CoordinateTransformValidator
from validations.tri_dimensional_processing import TriDimensionalValidator
from validations.variance_minimization_demo import VarianceMinimizationValidator
from validations.cross_modal_integration import CrossModalValidator
from validations.meta_information_extraction import MetaInformationValidator
from validations.bayesian_inference_validation import BayesianInferenceValidator
from validations.performance_benchmarks import PerformanceBenchmarkValidator
from utils.visualization import VisualizationManager
from utils.results_manager import ResultsManager

def setup_logging():
    """Configure logging for validation session."""
    log_dir = Path("results/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def main():
    """Execute comprehensive S-Entropy framework validation."""
    logger = setup_logging()
    logger.info("Starting S-Entropy Bayesian Neural Network Framework Validation")
    
    # Initialize results manager
    results_manager = ResultsManager()
    viz_manager = VisualizationManager()
    
    # Validation components
    validators = [
        ("Coordinate Transformation", CoordinateTransformValidator()),
        ("Tri-Dimensional Processing", TriDimensionalValidator()),
        ("Variance Minimization", VarianceMinimizationValidator()),
        ("Cross-Modal Integration", CrossModalValidator()),
        ("Meta-Information Extraction", MetaInformationValidator()),
        ("Bayesian Inference", BayesianInferenceValidator()),
        ("Performance Benchmarks", PerformanceBenchmarkValidator())
    ]
    
    validation_results = {}
    
    for name, validator in validators:
        logger.info(f"Executing {name} validation...")
        try:
            # Run validation
            result = validator.validate()
            validation_results[name.lower().replace(" ", "_")] = result
            
            # Generate visualizations
            viz_manager.create_validation_plots(name, result)
            
            # Log success metrics
            if 'success_rate' in result:
                logger.info(f"{name} - Success Rate: {result['success_rate']:.2%}")
            if 'complexity_reduction' in result:
                logger.info(f"{name} - Complexity Reduction: {result['complexity_reduction']:.2f}x")
                
        except Exception as e:
            logger.error(f"Validation failed for {name}: {str(e)}")
            validation_results[name.lower().replace(" ", "_")] = {
                "status": "failed",
                "error": str(e)
            }
    
    # Save comprehensive results
    results_manager.save_validation_session(validation_results)
    
    # Generate summary report
    generate_summary_report(validation_results, logger)
    
    logger.info("S-Entropy framework validation completed successfully")

def generate_summary_report(results, logger):
    """Generate comprehensive validation summary."""
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_validations": len(results),
        "successful_validations": sum(1 for r in results.values() if r.get('status') != 'failed'),
        "overall_metrics": {}
    }
    
    # Aggregate key metrics
    complexity_reductions = []
    convergence_rates = []
    accuracy_scores = []
    
    for validation_name, result in results.items():
        if result.get('status') != 'failed':
            if 'complexity_reduction' in result:
                complexity_reductions.append(result['complexity_reduction'])
            if 'convergence_rate' in result:
                convergence_rates.append(result['convergence_rate'])
            if 'accuracy' in result:
                accuracy_scores.append(result['accuracy'])
    
    if complexity_reductions:
        summary['overall_metrics']['avg_complexity_reduction'] = sum(complexity_reductions) / len(complexity_reductions)
        summary['overall_metrics']['max_complexity_reduction'] = max(complexity_reductions)
    
    if convergence_rates:
        summary['overall_metrics']['avg_convergence_rate'] = sum(convergence_rates) / len(convergence_rates)
    
    if accuracy_scores:
        summary['overall_metrics']['avg_accuracy'] = sum(accuracy_scores) / len(accuracy_scores)
    
    # Save summary
    summary_path = Path("results/validation_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Log summary
    logger.info("=== VALIDATION SUMMARY ===")
    logger.info(f"Successful Validations: {summary['successful_validations']}/{summary['total_validations']}")
    if 'avg_complexity_reduction' in summary['overall_metrics']:
        logger.info(f"Average Complexity Reduction: {summary['overall_metrics']['avg_complexity_reduction']:.2f}x")
    if 'avg_convergence_rate' in summary['overall_metrics']:
        logger.info(f"Average Convergence Rate: {summary['overall_metrics']['avg_convergence_rate']:.2%}")
    if 'avg_accuracy' in summary['overall_metrics']:
        logger.info(f"Average Accuracy: {summary['overall_metrics']['avg_accuracy']:.2%}")

if __name__ == "__main__":
    main()
