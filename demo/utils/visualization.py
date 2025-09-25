"""
Visualization Manager for S-Entropy Framework Validation

Creates comprehensive plots and visualizations for validation results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Dict, Any, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class VisualizationManager:
    """Manages creation of validation visualizations."""
    
    def __init__(self, output_dir: str = "results/visualizations"):
        """Initialize visualization manager."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure matplotlib
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
    
    def create_validation_plots(self, validation_name: str, result: Dict[str, Any]) -> List[str]:
        """Create comprehensive plots for validation results."""
        plots_created = []
        
        # Determine plot types based on result content
        if 'convergence_history' in result:
            plot_path = self.plot_convergence_analysis(validation_name, result)
            plots_created.append(plot_path)
        
        if 'complexity_data' in result:
            plot_path = self.plot_complexity_reduction(validation_name, result)
            plots_created.append(plot_path)
        
        if 'cross_modal_data' in result:
            plot_path = self.plot_cross_modal_integration(validation_name, result)
            plots_created.append(plot_path)
        
        if 'coordinate_space' in result:
            plot_path = self.plot_coordinate_space(validation_name, result)
            plots_created.append(plot_path)
        
        if 'variance_data' in result:
            plot_path = self.plot_variance_minimization(validation_name, result)
            plots_created.append(plot_path)
        
        if 'bayesian_samples' in result:
            plot_path = self.plot_bayesian_inference(validation_name, result)
            plots_created.append(plot_path)
        
        if 'performance_metrics' in result:
            plot_path = self.plot_performance_comparison(validation_name, result)
            plots_created.append(plot_path)
        
        return plots_created
    
    def plot_convergence_analysis(self, validation_name: str, result: Dict[str, Any]) -> str:
        """Plot convergence analysis visualization."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{validation_name} - Convergence Analysis', fontsize=16)
        
        history = result['convergence_history']
        
        # Plot 1: Convergence over iterations
        axes[0, 0].plot(history['iterations'], history['convergence_values'], 'b-', linewidth=2)
        axes[0, 0].axhline(y=result.get('convergence_threshold', 0.01), color='r', linestyle='--', alpha=0.7)
        axes[0, 0].set_xlabel('Iterations')
        axes[0, 0].set_ylabel('Convergence Value')
        axes[0, 0].set_title('Convergence Over Time')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Error reduction
        if 'error_history' in history:
            axes[0, 1].semilogy(history['iterations'], history['error_history'], 'g-', linewidth=2)
            axes[0, 1].set_xlabel('Iterations')
            axes[0, 1].set_ylabel('Error (log scale)')
            axes[0, 1].set_title('Error Reduction')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Convergence rate histogram
        if 'convergence_rates' in result:
            axes[1, 0].hist(result['convergence_rates'], bins=30, alpha=0.7, color='purple')
            axes[1, 0].axvline(x=np.mean(result['convergence_rates']), color='red', linestyle='--', 
                              label=f'Mean: {np.mean(result["convergence_rates"]):.3f}')
            axes[1, 0].set_xlabel('Convergence Rate')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Convergence Rate Distribution')
            axes[1, 0].legend()
        
        # Plot 4: Success rate by complexity
        if 'complexity_success_data' in result:
            data = result['complexity_success_data']
            axes[1, 1].scatter(data['complexity'], data['success_rate'], alpha=0.6)
            axes[1, 1].set_xlabel('Problem Complexity')
            axes[1, 1].set_ylabel('Success Rate')
            axes[1, 1].set_title('Success Rate vs. Complexity')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / f"{validation_name.lower().replace(' ', '_')}_convergence.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_path)
    
    def plot_complexity_reduction(self, validation_name: str, result: Dict[str, Any]) -> str:
        """Plot complexity reduction analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{validation_name} - Complexity Reduction Analysis', fontsize=16)
        
        data = result['complexity_data']
        
        # Plot 1: Complexity comparison
        categories = data['categories']
        original_complexity = data['original_complexity']
        sentropy_complexity = data['sentropy_complexity']
        
        x = np.arange(len(categories))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, original_complexity, width, label='Original', alpha=0.7)
        axes[0, 0].bar(x + width/2, sentropy_complexity, width, label='S-Entropy', alpha=0.7)
        axes[0, 0].set_xlabel('Problem Category')
        axes[0, 0].set_ylabel('Computational Complexity')
        axes[0, 0].set_title('Complexity Comparison')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(categories, rotation=45)
        axes[0, 0].legend()
        axes[0, 0].set_yscale('log')
        
        # Plot 2: Reduction factors
        reduction_factors = [orig/sent for orig, sent in zip(original_complexity, sentropy_complexity)]
        axes[0, 1].bar(categories, reduction_factors, alpha=0.7, color='green')
        axes[0, 1].set_xlabel('Problem Category')
        axes[0, 1].set_ylabel('Reduction Factor')
        axes[0, 1].set_title('Complexity Reduction Factor')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Processing time comparison
        if 'processing_times' in data:
            times_orig = data['processing_times']['original']
            times_sentropy = data['processing_times']['sentropy']
            
            axes[1, 0].scatter(times_orig, times_sentropy, alpha=0.6)
            max_time = max(max(times_orig), max(times_sentropy))
            axes[1, 0].plot([0, max_time], [0, max_time], 'r--', alpha=0.5, label='Equal performance')
            axes[1, 0].set_xlabel('Original Processing Time (s)')
            axes[1, 0].set_ylabel('S-Entropy Processing Time (s)')
            axes[1, 0].set_title('Processing Time Comparison')
            axes[1, 0].legend()
            axes[1, 0].set_yscale('log')
            axes[1, 0].set_xscale('log')
        
        # Plot 4: Memory usage comparison
        if 'memory_usage' in data:
            memory_orig = data['memory_usage']['original']
            memory_sentropy = data['memory_usage']['sentropy']
            
            x = np.arange(len(categories))
            axes[1, 1].bar(x - width/2, memory_orig, width, label='Original', alpha=0.7)
            axes[1, 1].bar(x + width/2, memory_sentropy, width, label='S-Entropy', alpha=0.7)
            axes[1, 1].set_xlabel('Problem Category')
            axes[1, 1].set_ylabel('Memory Usage (MB)')
            axes[1, 1].set_title('Memory Usage Comparison')
            axes[1, 1].set_xticks(x)
            axes[1, 1].set_xticklabels(categories, rotation=45)
            axes[1, 1].legend()
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / f"{validation_name.lower().replace(' ', '_')}_complexity.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_path)
    
    def plot_coordinate_space(self, validation_name: str, result: Dict[str, Any]) -> str:
        """Plot S-entropy coordinate space visualization."""
        fig = plt.figure(figsize=(18, 12))
        fig.suptitle(f'{validation_name} - S-Entropy Coordinate Space', fontsize=16)
        
        coordinate_data = result['coordinate_space']
        
        # 3D scatter plot of coordinate space
        ax1 = fig.add_subplot(221, projection='3d')
        coords = coordinate_data['coordinates']
        colors = coordinate_data.get('labels', np.arange(len(coords)))
        
        scatter = ax1.scatter(coords[:, 0], coords[:, 1], coords[:, 2], 
                             c=colors, cmap='viridis', alpha=0.6, s=50)
        ax1.set_xlabel('Knowledge Dimension')
        ax1.set_ylabel('Time Dimension')
        ax1.set_zlabel('Entropy Dimension')
        ax1.set_title('3D Coordinate Space')
        
        # 2D projections
        ax2 = fig.add_subplot(222)
        ax2.scatter(coords[:, 0], coords[:, 1], c=colors, cmap='viridis', alpha=0.6)
        ax2.set_xlabel('Knowledge Dimension')
        ax2.set_ylabel('Time Dimension')
        ax2.set_title('Knowledge-Time Projection')
        ax2.grid(True, alpha=0.3)
        
        ax3 = fig.add_subplot(223)
        ax3.scatter(coords[:, 0], coords[:, 2], c=colors, cmap='viridis', alpha=0.6)
        ax3.set_xlabel('Knowledge Dimension')
        ax3.set_ylabel('Entropy Dimension')
        ax3.set_title('Knowledge-Entropy Projection')
        ax3.grid(True, alpha=0.3)
        
        ax4 = fig.add_subplot(224)
        ax4.scatter(coords[:, 1], coords[:, 2], c=colors, cmap='viridis', alpha=0.6)
        ax4.set_xlabel('Time Dimension')
        ax4.set_ylabel('Entropy Dimension')
        ax4.set_title('Time-Entropy Projection')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / f"{validation_name.lower().replace(' ', '_')}_coordinates.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_path)
    
    def plot_cross_modal_integration(self, validation_name: str, result: Dict[str, Any]) -> str:
        """Plot cross-modal integration analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{validation_name} - Cross-Modal Integration Analysis', fontsize=16)
        
        data = result['cross_modal_data']
        
        # Plot 1: Convergence distances over time
        modalities = data['modalities']
        convergence_distances = data['convergence_distances']
        
        for i, modality in enumerate(modalities):
            axes[0, 0].plot(convergence_distances['iterations'], 
                           convergence_distances[f'{modality}_distances'], 
                           label=modality, linewidth=2)
        
        axes[0, 0].axhline(y=result.get('convergence_threshold', 0.1), 
                          color='r', linestyle='--', alpha=0.7, label='Threshold')
        axes[0, 0].set_xlabel('Iterations')
        axes[0, 0].set_ylabel('Distance to Convergence Point')
        axes[0, 0].set_title('Cross-Modal Convergence')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Integration accuracy by modality pair
        if 'integration_accuracy' in data:
            accuracy_matrix = data['integration_accuracy']
            im = axes[0, 1].imshow(accuracy_matrix, cmap='viridis', interpolation='nearest')
            axes[0, 1].set_xticks(range(len(modalities)))
            axes[0, 1].set_yticks(range(len(modalities)))
            axes[0, 1].set_xticklabels(modalities)
            axes[0, 1].set_yticklabels(modalities)
            axes[0, 1].set_title('Integration Accuracy Matrix')
            plt.colorbar(im, ax=axes[0, 1])
        
        # Plot 3: Processing time by modality
        if 'processing_times' in data:
            times = data['processing_times']
            axes[1, 0].bar(modalities, times, alpha=0.7)
            axes[1, 0].set_xlabel('Modality')
            axes[1, 0].set_ylabel('Processing Time (ms)')
            axes[1, 0].set_title('Processing Time by Modality')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot 4: Success rate distribution
        if 'success_rates' in data:
            success_rates = data['success_rates']
            axes[1, 1].boxplot([success_rates[mod] for mod in modalities], labels=modalities)
            axes[1, 1].set_xlabel('Modality')
            axes[1, 1].set_ylabel('Success Rate')
            axes[1, 1].set_title('Success Rate Distribution')
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / f"{validation_name.lower().replace(' ', '_')}_crossmodal.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_path)
    
    def plot_variance_minimization(self, validation_name: str, result: Dict[str, Any]) -> str:
        """Plot variance minimization dynamics."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{validation_name} - Variance Minimization Dynamics', fontsize=16)
        
        variance_data = result['variance_data']
        
        # Plot 1: Variance over time
        axes[0, 0].plot(variance_data['time_steps'], variance_data['variance_values'], 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Time Steps')
        axes[0, 0].set_ylabel('System Variance')
        axes[0, 0].set_title('Variance Minimization Over Time')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_yscale('log')
        
        # Plot 2: Energy landscape
        if 'energy_landscape' in variance_data:
            landscape = variance_data['energy_landscape']
            im = axes[0, 1].imshow(landscape, cmap='terrain', interpolation='bilinear')
            axes[0, 1].set_title('Energy Landscape')
            plt.colorbar(im, ax=axes[0, 1])
        
        # Plot 3: Equilibrium distribution
        if 'equilibrium_states' in variance_data:
            eq_states = variance_data['equilibrium_states']
            axes[1, 0].hist(eq_states, bins=30, alpha=0.7, density=True)
            axes[1, 0].set_xlabel('Equilibrium State Value')
            axes[1, 0].set_ylabel('Probability Density')
            axes[1, 0].set_title('Equilibrium State Distribution')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Convergence rate analysis
        if 'convergence_rates' in variance_data:
            rates = variance_data['convergence_rates']
            axes[1, 1].plot(rates, 'g-', linewidth=2, marker='o', markersize=4)
            axes[1, 1].set_xlabel('Experiment Number')
            axes[1, 1].set_ylabel('Convergence Rate')
            axes[1, 1].set_title('Convergence Rate Analysis')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / f"{validation_name.lower().replace(' ', '_')}_variance.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_path)
    
    def plot_bayesian_inference(self, validation_name: str, result: Dict[str, Any]) -> str:
        """Plot Bayesian inference validation results."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{validation_name} - Bayesian Inference Analysis', fontsize=16)
        
        bayesian_data = result['bayesian_samples']
        
        # Plot 1: Sample distribution
        samples = bayesian_data['samples']
        axes[0, 0].hist(samples[:, 0], bins=50, alpha=0.7, density=True, label='Dimension 1')
        axes[0, 0].hist(samples[:, 1], bins=50, alpha=0.7, density=True, label='Dimension 2')
        axes[0, 0].set_xlabel('Sample Value')
        axes[0, 0].set_ylabel('Probability Density')
        axes[0, 0].set_title('Sample Distribution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Sampling trajectory
        axes[0, 1].plot(samples[:1000, 0], samples[:1000, 1], 'b-', alpha=0.6, linewidth=1)
        axes[0, 1].scatter(samples[0, 0], samples[0, 1], color='green', s=100, label='Start', zorder=5)
        axes[0, 1].scatter(samples[-1, 0], samples[-1, 1], color='red', s=100, label='End', zorder=5)
        axes[0, 1].set_xlabel('Dimension 1')
        axes[0, 1].set_ylabel('Dimension 2')
        axes[0, 1].set_title('Sampling Trajectory (First 1000 samples)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Convergence diagnostics
        if 'convergence_diagnostics' in bayesian_data:
            diagnostics = bayesian_data['convergence_diagnostics']
            axes[1, 0].plot(diagnostics['iterations'], diagnostics['r_hat'], 'r-', linewidth=2)
            axes[1, 0].axhline(y=1.1, color='black', linestyle='--', alpha=0.5, label='Convergence threshold')
            axes[1, 0].set_xlabel('Iterations')
            axes[1, 0].set_ylabel('R-hat statistic')
            axes[1, 0].set_title('Convergence Diagnostics')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Fuzzy window effectiveness
        if 'fuzzy_window_data' in bayesian_data:
            window_data = bayesian_data['fuzzy_window_data']
            window_sizes = window_data['window_sizes']
            effectiveness = window_data['effectiveness']
            
            axes[1, 1].scatter(window_sizes, effectiveness, alpha=0.7)
            axes[1, 1].set_xlabel('Fuzzy Window Size')
            axes[1, 1].set_ylabel('Sampling Effectiveness')
            axes[1, 1].set_title('Fuzzy Window Effectiveness')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / f"{validation_name.lower().replace(' ', '_')}_bayesian.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_path)
    
    def plot_performance_comparison(self, validation_name: str, result: Dict[str, Any]) -> str:
        """Plot performance comparison visualization."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{validation_name} - Performance Comparison', fontsize=16)
        
        perf_data = result['performance_metrics']
        
        # Plot 1: Execution time comparison
        methods = perf_data['methods']
        exec_times = perf_data['execution_times']
        
        axes[0, 0].bar(methods, exec_times, alpha=0.7)
        axes[0, 0].set_xlabel('Method')
        axes[0, 0].set_ylabel('Execution Time (s)')
        axes[0, 0].set_title('Execution Time Comparison')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].set_yscale('log')
        
        # Plot 2: Memory usage comparison
        memory_usage = perf_data['memory_usage']
        axes[0, 1].bar(methods, memory_usage, alpha=0.7, color='orange')
        axes[0, 1].set_xlabel('Method')
        axes[0, 1].set_ylabel('Memory Usage (MB)')
        axes[0, 1].set_title('Memory Usage Comparison')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Accuracy vs Speed tradeoff
        accuracy = perf_data['accuracy']
        axes[1, 0].scatter(exec_times, accuracy, s=100, alpha=0.7)
        for i, method in enumerate(methods):
            axes[1, 0].annotate(method, (exec_times[i], accuracy[i]), 
                               xytext=(5, 5), textcoords='offset points')
        axes[1, 0].set_xlabel('Execution Time (s)')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Accuracy vs Speed Tradeoff')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xscale('log')
        
        # Plot 4: Scalability analysis
        if 'scalability_data' in perf_data:
            scale_data = perf_data['scalability_data']
            problem_sizes = scale_data['problem_sizes']
            
            for method in methods:
                if method in scale_data:
                    axes[1, 1].plot(problem_sizes, scale_data[method], 
                                   label=method, marker='o', linewidth=2)
            
            axes[1, 1].set_xlabel('Problem Size')
            axes[1, 1].set_ylabel('Processing Time (s)')
            axes[1, 1].set_title('Scalability Analysis')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_xscale('log')
            axes[1, 1].set_yscale('log')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / f"{validation_name.lower().replace(' ', '_')}_performance.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_path)
    
    def create_summary_dashboard(self, all_results: Dict[str, Dict[str, Any]]) -> str:
        """Create comprehensive summary dashboard."""
        fig = plt.figure(figsize=(20, 16))
        fig.suptitle('S-Entropy Framework Validation Summary Dashboard', fontsize=20)
        
        # Extract summary metrics
        validation_names = list(all_results.keys())
        success_rates = []
        complexity_reductions = []
        convergence_rates = []
        processing_times = []
        
        for result in all_results.values():
            success_rates.append(result.get('success_rate', 0))
            complexity_reductions.append(result.get('complexity_reduction', 1))
            convergence_rates.append(result.get('convergence_rate', 0))
            processing_times.append(result.get('avg_processing_time', 0))
        
        # Plot 1: Success rates
        ax1 = plt.subplot(3, 3, 1)
        bars = ax1.bar(validation_names, success_rates, alpha=0.7)
        ax1.set_xlabel('Validation')
        ax1.set_ylabel('Success Rate')
        ax1.set_title('Success Rates by Validation')
        ax1.tick_params(axis='x', rotation=45)
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, rate in zip(bars, success_rates):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{rate:.2%}', ha='center', va='bottom')
        
        # Plot 2: Complexity reduction factors
        ax2 = plt.subplot(3, 3, 2)
        ax2.bar(validation_names, complexity_reductions, alpha=0.7, color='green')
        ax2.set_xlabel('Validation')
        ax2.set_ylabel('Complexity Reduction Factor')
        ax2.set_title('Complexity Reduction by Validation')
        ax2.tick_params(axis='x', rotation=45)
        ax2.set_yscale('log')
        
        # Plot 3: Processing time comparison
        ax3 = plt.subplot(3, 3, 3)
        ax3.bar(validation_names, processing_times, alpha=0.7, color='orange')
        ax3.set_xlabel('Validation')
        ax3.set_ylabel('Processing Time (ms)')
        ax3.set_title('Average Processing Time')
        ax3.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # Save dashboard
        dashboard_path = self.output_dir / "validation_summary_dashboard.png"
        plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(dashboard_path)
