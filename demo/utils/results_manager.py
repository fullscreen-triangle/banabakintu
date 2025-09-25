"""
Results Manager for S-Entropy Framework Validation

Handles JSON storage, retrieval, and organization of validation results.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

class ResultsManager:
    """Manages validation results storage and retrieval."""
    
    def __init__(self, base_dir: str = "results"):
        """Initialize results manager with base directory."""
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.base_dir / "validations").mkdir(exist_ok=True)
        (self.base_dir / "visualizations").mkdir(exist_ok=True)
        (self.base_dir / "benchmarks").mkdir(exist_ok=True)
        (self.base_dir / "logs").mkdir(exist_ok=True)
    
    def save_validation_result(self, validation_name: str, result: Dict[str, Any]) -> str:
        """Save individual validation result to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{validation_name}_{timestamp}.json"
        filepath = self.base_dir / "validations" / filename
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_result = self._make_json_serializable(result)
        serializable_result['metadata'] = {
            'validation_name': validation_name,
            'timestamp': timestamp,
            'filepath': str(filepath)
        }
        
        with open(filepath, 'w') as f:
            json.dump(serializable_result, f, indent=2)
        
        return str(filepath)
    
    def save_validation_session(self, results: Dict[str, Dict[str, Any]]) -> str:
        """Save complete validation session results."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"validation_session_{timestamp}.json"
        filepath = self.base_dir / filename
        
        session_data = {
            'session_metadata': {
                'timestamp': timestamp,
                'total_validations': len(results),
                'validation_names': list(results.keys())
            },
            'results': self._make_json_serializable(results)
        }
        
        with open(filepath, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        return str(filepath)
    
    def load_validation_result(self, filepath: str) -> Dict[str, Any]:
        """Load validation result from JSON file."""
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def get_latest_session(self) -> Optional[str]:
        """Get path to most recent validation session."""
        session_files = list(self.base_dir.glob("validation_session_*.json"))
        if not session_files:
            return None
        return str(max(session_files, key=os.path.getctime))
    
    def get_validation_history(self, validation_name: str) -> List[Dict[str, Any]]:
        """Get historical results for specific validation."""
        pattern = f"{validation_name}_*.json"
        validation_files = list((self.base_dir / "validations").glob(pattern))
        
        results = []
        for filepath in sorted(validation_files, key=os.path.getctime):
            results.append(self.load_validation_result(str(filepath)))
        
        return results
    
    def save_benchmark_data(self, benchmark_name: str, data: Dict[str, Any]) -> str:
        """Save performance benchmark data."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{benchmark_name}_{timestamp}.json"
        filepath = self.base_dir / "benchmarks" / filename
        
        benchmark_data = {
            'benchmark_name': benchmark_name,
            'timestamp': timestamp,
            'data': self._make_json_serializable(data)
        }
        
        with open(filepath, 'w') as f:
            json.dump(benchmark_data, f, indent=2)
        
        return str(filepath)
    
    def _make_json_serializable(self, obj: Any) -> Any:
        """Convert complex objects to JSON-serializable format."""
        if isinstance(obj, dict):
            return {key: self._make_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, complex):
            return {'real': obj.real, 'imag': obj.imag}
        else:
            return obj
    
    def generate_comparison_report(self, validation_names: List[str]) -> Dict[str, Any]:
        """Generate comparison report across multiple validations."""
        comparison_data = {}
        
        for validation_name in validation_names:
            history = self.get_validation_history(validation_name)
            if history:
                latest = history[-1]
                comparison_data[validation_name] = {
                    'latest_result': latest,
                    'historical_count': len(history),
                    'trend_analysis': self._analyze_trends(history)
                }
        
        return comparison_data
    
    def _analyze_trends(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze trends in validation history."""
        if len(history) < 2:
            return {'status': 'insufficient_data'}
        
        # Extract time series data for key metrics
        metrics = ['accuracy', 'convergence_rate', 'complexity_reduction', 'success_rate']
        trends = {}
        
        for metric in metrics:
            values = []
            for result in history:
                if metric in result:
                    values.append(result[metric])
            
            if len(values) >= 2:
                # Simple linear trend analysis
                x = np.arange(len(values))
                slope = np.polyfit(x, values, 1)[0]
                trends[metric] = {
                    'values': values,
                    'slope': slope,
                    'trend': 'improving' if slope > 0 else 'declining' if slope < 0 else 'stable'
                }
        
        return trends
