//! Configuration management for the S-Entropy Bayesian Neural Network framework.
//!
//! This module handles loading, validation, and management of all configuration parameters
//! for the framework, including S-entropy coordinates, processing nodes, optimization,
//! and cross-modal integration settings.

use std::path::Path;
use serde::{Deserialize, Serialize};
use crate::error::{Result, SEntropyError};

/// Main configuration structure for the S-Entropy framework
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SEntropyConfig {
    /// Framework metadata
    pub framework: FrameworkConfig,
    
    /// S-entropy coordinate system configuration
    pub sentropy: SEntropyParameters,
    
    /// Tri-dimensional processing configuration
    pub processing: ProcessingConfig,
    
    /// Optimization and variance minimization configuration
    pub optimization: OptimizationConfig,
    
    /// Cross-modal integration configuration
    pub cross_modal: CrossModalConfig,
    
    /// Bayesian inference configuration
    pub bayesian: BayesianConfig,
    
    /// Fuzzy window system configuration
    pub fuzzy_windows: FuzzyWindowConfig,
    
    /// Meta-information extraction configuration
    pub meta_information: MetaInformationConfig,
    
    /// Performance optimization configuration
    pub performance: PerformanceConfig,
    
    /// Validation and testing configuration
    pub validation: ValidationConfig,
    
    /// I/O configuration
    pub io: IoConfig,
    
    /// Logging configuration
    pub logging: LoggingConfig,
    
    /// Experimental features configuration
    pub experimental: ExperimentalConfig,
}

/// Framework metadata configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameworkConfig {
    /// Framework name
    pub name: String,
    /// Framework version
    pub version: String,
    /// Framework description
    pub description: String,
}

/// S-entropy coordinate system parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SEntropyParameters {
    /// Number of coordinate dimensions (should be 3)
    pub coordinate_dimensions: usize,
    /// Convergence threshold for coordinate operations
    pub convergence_threshold: f64,
    /// Maximum iterations for coordinate-based algorithms
    pub max_iterations: usize,
    /// Default random seed for reproducible results
    pub default_seed: u64,
    /// Coordinate space configuration
    pub coordinates: CoordinateConfig,
    /// Distance metric configuration
    pub distance: DistanceConfig,
}

/// Coordinate space configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoordinateConfig {
    /// Bounds for knowledge dimension [min, max]
    pub knowledge_bounds: [f64; 2],
    /// Bounds for time dimension [min, max]
    pub time_bounds: [f64; 2],
    /// Bounds for entropy dimension [min, max]
    pub entropy_bounds: [f64; 2],
    /// Normalization method
    pub normalization_method: NormalizationMethod,
}

/// Distance metric configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistanceConfig {
    /// Type of distance metric to use
    pub metric_type: DistanceMetric,
    /// Weight for knowledge dimension
    pub weight_knowledge: f64,
    /// Weight for time dimension
    pub weight_time: f64,
    /// Weight for entropy dimension
    pub weight_entropy: f64,
}

/// Tri-dimensional processing configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessingConfig {
    /// Enable tri-dimensional processing
    pub enable_tri_dimensional: bool,
    /// Combination operator for tri-dimensional outputs
    pub combination_operator: CombinationOperator,
    /// Enable simultaneous processing across dimensions
    pub enable_simultaneous_processing: bool,
    /// Node configuration
    pub nodes: NodeConfig,
    /// Dimension-specific configuration
    pub dimensions: DimensionConfig,
}

/// Node configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    /// Initial number of processing nodes
    pub initial_node_count: usize,
    /// Maximum number of processing nodes
    pub max_node_count: usize,
    /// Threshold for node expansion
    pub expansion_threshold: f64,
    /// Factor for node expansion
    pub expansion_factor: f64,
    /// Method for assessing processing complexity
    pub complexity_assessment_method: ComplexityAssessment,
}

/// Dimension-specific configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionConfig {
    /// Activation function for knowledge dimension
    pub knowledge_activation: ActivationFunction,
    /// Activation function for time dimension
    pub time_activation: ActivationFunction,
    /// Activation function for entropy dimension
    pub entropy_activation: ActivationFunction,
}

/// Optimization configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationConfig {
    /// Optimization method
    pub method: OptimizationMethod,
    /// Variance minimization rate (gamma)
    pub gamma: f64,
    /// Equilibrium threshold
    pub equilibrium_threshold: f64,
    /// Maximum equilibrium iterations
    pub max_equilibrium_iterations: usize,
    /// Stochastic perturbation configuration
    pub perturbations: PerturbationConfig,
    /// Learning rate scheduling configuration
    pub scheduling: SchedulingConfig,
}

/// Stochastic perturbation configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerturbationConfig {
    /// Enable stochastic perturbations
    pub enable_stochastic: bool,
    /// Type of noise to add
    pub noise_type: NoiseType,
    /// Standard deviation of noise
    pub noise_std: f64,
    /// Enable adaptive noise scaling
    pub adaptive_noise: bool,
    /// Noise decay rate
    pub noise_decay_rate: f64,
}

/// Learning rate scheduling configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulingConfig {
    /// Enable learning rate scheduling
    pub enable_scheduling: bool,
    /// Type of schedule
    pub schedule_type: ScheduleType,
    /// Initial learning rate
    pub initial_rate: f64,
    /// Final learning rate
    pub final_rate: f64,
    /// Number of decay steps
    pub decay_steps: usize,
}

/// Cross-modal integration configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossModalConfig {
    /// Enable cross-modal integration
    pub enable_integration: bool,
    /// Convergence threshold for cross-modal integration
    pub convergence_threshold: f64,
    /// Maximum number of modalities to integrate
    pub max_modalities: usize,
    /// Integration method
    pub integration_method: IntegrationMethod,
    /// Modality-specific configuration
    pub modalities: ModalityConfig,
    /// Transformation configuration
    pub transformation: TransformationConfig,
}

/// Modality-specific configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModalityConfig {
    /// Weight for visual modality
    pub visual_weight: f64,
    /// Weight for audio modality
    pub audio_weight: f64,
    /// Weight for semantic modality
    pub semantic_weight: f64,
    /// Weight for genomic modality
    pub genomic_weight: f64,
    /// Default weight for unknown modalities
    pub default_weight: f64,
}

/// Transformation configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformationConfig {
    /// Enable universal coordinate transformation
    pub enable_universal_transform: bool,
    /// Preserve modality information after transformation
    pub preserve_modality_info: bool,
    /// Enable cross-modal learning
    pub cross_modal_learning: bool,
}

/// Bayesian inference configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BayesianConfig {
    /// Inference method
    pub inference_method: InferenceMethod,
    /// Sampling method
    pub sampling_method: SamplingMethod,
    /// Number of samples
    pub n_samples: usize,
    /// Number of chains
    pub n_chains: usize,
    /// Number of burn-in samples
    pub burnin_samples: usize,
    /// Prior distribution configuration
    pub priors: PriorConfig,
    /// Convergence diagnostics configuration
    pub diagnostics: DiagnosticsConfig,
}

/// Prior distribution configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriorConfig {
    /// Type of coordinate prior
    pub coordinate_prior: PriorType,
    /// Prior mean for each dimension
    pub prior_mean: Vec<f64>,
    /// Prior standard deviation for each dimension
    pub prior_std: Vec<f64>,
    /// Use hierarchical priors
    pub hierarchical_priors: bool,
}

/// Convergence diagnostics configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticsConfig {
    /// Enable convergence diagnostics
    pub enable_diagnostics: bool,
    /// R-hat threshold for convergence
    pub r_hat_threshold: f64,
    /// Effective sample size threshold
    pub ess_threshold: usize,
    /// Interval for computing diagnostics
    pub diagnostic_interval: usize,
}

/// Fuzzy window system configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FuzzyWindowConfig {
    /// Enable fuzzy window system
    pub enable_fuzzy_windows: bool,
    /// Use adaptive window sizing
    pub adaptive_windows: bool,
    /// Temporal dimension window configuration
    pub temporal: WindowConfig,
    /// Informational dimension window configuration
    pub informational: WindowConfig,
    /// Entropic dimension window configuration
    pub entropic: WindowConfig,
}

/// Individual window configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowConfig {
    /// Window center point
    pub center: f64,
    /// Window width
    pub width: f64,
    /// Window shape
    pub shape: WindowShape,
}

/// Meta-information extraction configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaInformationConfig {
    /// Enable meta-information extraction
    pub enable_extraction: bool,
    /// Target compression ratio
    pub compression_target: f64,
    /// Pattern recognition method
    pub pattern_recognition_method: PatternMethod,
    /// Pattern-specific configuration
    pub patterns: PatternConfig,
    /// Semantic gravity field configuration
    pub gravity: GravityConfig,
}

/// Pattern recognition configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatternConfig {
    /// Maximum number of patterns to recognize
    pub max_patterns: usize,
    /// Pattern recognition threshold
    pub pattern_threshold: f64,
    /// Enable hierarchical pattern recognition
    pub enable_hierarchical: bool,
    /// Similarity metric for pattern comparison
    pub similarity_metric: SimilarityMetric,
}

/// Semantic gravity field configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GravityConfig {
    /// Enable semantic gravity fields
    pub enable_semantic_gravity: bool,
    /// Gravity field strength
    pub field_strength: f64,
    /// Gravity field type
    pub field_type: GravityFieldType,
    /// Constraint strength
    pub constraint_strength: f64,
}

/// Performance optimization configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceConfig {
    /// Enable parallel processing
    pub enable_parallel_processing: bool,
    /// Number of threads (0 = auto-detect)
    pub n_threads: usize,
    /// Memory limit in GB
    pub memory_limit_gb: f64,
    /// Enable GPU acceleration
    pub enable_gpu: bool,
    /// Caching configuration
    pub caching: CachingConfig,
    /// Monitoring configuration
    pub monitoring: MonitoringConfig,
}

/// Caching configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachingConfig {
    /// Enable coordinate caching
    pub enable_coordinate_cache: bool,
    /// Cache size in MB
    pub cache_size_mb: usize,
    /// Cache eviction policy
    pub cache_eviction_policy: EvictionPolicy,
}

/// Performance monitoring configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitoringConfig {
    /// Enable performance profiling
    pub enable_profiling: bool,
    /// Profiling interval in milliseconds
    pub profile_interval_ms: u64,
    /// Enable memory monitoring
    pub memory_monitoring: bool,
    /// Enable performance logging
    pub performance_logging: bool,
}

/// Validation configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationConfig {
    /// Enable validation
    pub enable_validation: bool,
    /// Validation split ratio
    pub validation_split: f64,
    /// Cross-validation folds
    pub cross_validation_folds: usize,
    /// Use stratified sampling
    pub stratified_sampling: bool,
    /// Metrics configuration
    pub metrics: MetricsConfig,
    /// Statistical testing configuration
    pub statistics: StatisticsConfig,
}

/// Validation metrics configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsConfig {
    /// Classification metrics to compute
    pub classification: Vec<String>,
    /// Regression metrics to compute
    pub regression: Vec<String>,
    /// Custom metrics to compute
    pub custom: Vec<String>,
}

/// Statistical testing configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatisticsConfig {
    /// Enable significance testing
    pub enable_significance_testing: bool,
    /// Significance level (alpha)
    pub significance_level: f64,
    /// Multiple testing correction method
    pub multiple_testing_correction: CorrectionMethod,
}

/// I/O configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IoConfig {
    /// Data format for serialization
    pub data_format: DataFormat,
    /// Numerical precision
    pub precision: Precision,
    /// Compression method
    pub compression: CompressionMethod,
    /// Path configuration
    pub paths: PathConfig,
    /// Checkpointing configuration
    pub checkpoints: CheckpointConfig,
}

/// Path configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathConfig {
    /// Data directory
    pub data_dir: String,
    /// Models directory
    pub models_dir: String,
    /// Results directory
    pub results_dir: String,
    /// Cache directory
    pub cache_dir: String,
    /// Logs directory
    pub logs_dir: String,
}

/// Checkpointing configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointConfig {
    /// Enable checkpointing
    pub enable_checkpointing: bool,
    /// Checkpoint interval (iterations)
    pub checkpoint_interval: usize,
    /// Maximum number of checkpoints to keep
    pub max_checkpoints: usize,
    /// Checkpoint format
    pub checkpoint_format: CheckpointFormat,
}

/// Logging configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoggingConfig {
    /// Log level
    pub level: String,
    /// Log format
    pub format: String,
    /// Timestamp format
    pub timestamp_format: String,
    /// Log filtering configuration
    pub filters: FilterConfig,
}

/// Log filtering configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterConfig {
    /// Modules to include (empty = all)
    pub modules: Vec<String>,
    /// Modules to exclude
    pub exclude_modules: Vec<String>,
    /// Maximum log file size in MB
    pub max_log_size_mb: usize,
}

/// Experimental features configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentalConfig {
    /// Enable quantum processing features
    pub enable_quantum_processing: bool,
    /// Enable neuromorphic optimization
    pub enable_neuromorphic_optimization: bool,
    /// Enable consciousness modeling (secret feature)
    pub enable_consciousness_modeling: bool,
    /// Enable adaptive architecture
    pub adaptive_architecture: bool,
}

// Enum definitions for configuration options

/// Normalization methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum NormalizationMethod {
    /// Standard normalization (z-score)
    Standard,
    /// Min-max normalization
    Minmax,
    /// Robust normalization (median/IQR)
    Robust,
}

/// Distance metrics
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DistanceMetric {
    /// Euclidean distance
    Euclidean,
    /// Manhattan distance
    Manhattan,
    /// Cosine distance
    Cosine,
}

/// Combination operators for tri-dimensional processing
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CombinationOperator {
    /// Exclusive OR combination
    Xor,
    /// Weighted sum combination
    WeightedSum,
    /// Attention-based combination
    Attention,
}

/// Complexity assessment methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ComplexityAssessment {
    /// Static complexity assessment
    Static,
    /// Adaptive complexity assessment
    Adaptive,
    /// Dynamic complexity assessment
    Dynamic,
}

/// Activation functions
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ActivationFunction {
    /// Sigmoid activation
    Sigmoid,
    /// Hyperbolic tangent activation
    Tanh,
    /// Rectified linear unit activation
    Relu,
    /// Entropy-based activation
    Entropy,
    /// Temporal activation
    Temporal,
    /// Exponential activation
    Exponential,
}

/// Optimization methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OptimizationMethod {
    /// Thermodynamic optimization
    Thermodynamic,
    /// Gradient-based optimization
    Gradient,
    /// Hybrid optimization
    Hybrid,
}

/// Noise types for stochastic perturbations
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum NoiseType {
    /// Gaussian noise
    Gaussian,
    /// Uniform noise
    Uniform,
    /// Laplace noise
    Laplace,
}

/// Learning rate schedule types
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ScheduleType {
    /// Exponential decay
    Exponential,
    /// Polynomial decay
    Polynomial,
    /// Cosine annealing
    Cosine,
}

/// Integration methods for cross-modal processing
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum IntegrationMethod {
    /// Coordinate averaging
    CoordinateAveraging,
    /// Weighted fusion
    WeightedFusion,
    /// Attention-based integration
    Attention,
}

/// Bayesian inference methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InferenceMethod {
    /// Standard inference
    Standard,
    /// Meta-information guided inference
    MetaGuided,
    /// Constrained inference
    Constrained,
}

/// Sampling methods for Bayesian inference
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SamplingMethod {
    /// Metropolis-Hastings sampling
    Metropolis,
    /// Gibbs sampling
    Gibbs,
    /// Fuzzy window sampling
    FuzzyWindow,
}

/// Prior distribution types
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PriorType {
    /// Normal prior
    Normal,
    /// Uniform prior
    Uniform,
    /// Gamma prior
    Gamma,
}

/// Window shapes for fuzzy windows
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum WindowShape {
    /// Gaussian window
    Gaussian,
    /// Triangular window
    Triangular,
    /// Rectangular window
    Rectangular,
}

/// Pattern recognition methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PatternMethod {
    /// Clustering-based pattern recognition
    Clustering,
    /// PCA-based pattern recognition
    Pca,
    /// Autoencoder-based pattern recognition
    Autoencoder,
}

/// Similarity metrics for pattern comparison
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SimilarityMetric {
    /// Cosine similarity
    Cosine,
    /// Euclidean similarity
    Euclidean,
    /// Jaccard similarity
    Jaccard,
}

/// Gravity field types
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GravityFieldType {
    /// Gaussian field
    Gaussian,
    /// Polynomial field
    Polynomial,
    /// Exponential field
    Exponential,
}

/// Cache eviction policies
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum EvictionPolicy {
    /// Least recently used
    Lru,
    /// Least frequently used
    Lfu,
    /// First in, first out
    Fifo,
}

/// Multiple testing correction methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CorrectionMethod {
    /// Bonferroni correction
    Bonferroni,
    /// False discovery rate
    Fdr,
    /// No correction
    None,
}

/// Data formats for serialization
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DataFormat {
    /// JSON format
    Json,
    /// CSV format
    Csv,
    /// Parquet format
    Parquet,
    /// HDF5 format
    Hdf5,
}

/// Numerical precision
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Precision {
    /// 32-bit floating point
    #[serde(rename = "f32")]
    F32,
    /// 64-bit floating point
    #[serde(rename = "f64")]
    F64,
}

/// Compression methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CompressionMethod {
    /// No compression
    None,
    /// Gzip compression
    Gzip,
    /// LZ4 compression
    Lz4,
    /// Zstandard compression
    Zstd,
}

/// Checkpoint formats
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CheckpointFormat {
    /// JSON format
    Json,
    /// Binary format
    Binary,
}

impl SEntropyConfig {
    /// Create default configuration
    pub fn default() -> Self {
        Self {
            framework: FrameworkConfig {
                name: "S-Entropy Bayesian Neural Network".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                description: "Tri-dimensional processing with variance minimization".to_string(),
            },
            sentropy: SEntropyParameters {
                coordinate_dimensions: 3,
                convergence_threshold: 1e-6,
                max_iterations: 1000,
                default_seed: 42,
                coordinates: CoordinateConfig {
                    knowledge_bounds: [-10.0, 10.0],
                    time_bounds: [-1.0, 1.0],
                    entropy_bounds: [0.0, 10.0],
                    normalization_method: NormalizationMethod::Standard,
                },
                distance: DistanceConfig {
                    metric_type: DistanceMetric::Euclidean,
                    weight_knowledge: 0.4,
                    weight_time: 0.3,
                    weight_entropy: 0.3,
                },
            },
            processing: ProcessingConfig {
                enable_tri_dimensional: true,
                combination_operator: CombinationOperator::Xor,
                enable_simultaneous_processing: true,
                nodes: NodeConfig {
                    initial_node_count: 10,
                    max_node_count: 1000,
                    expansion_threshold: 0.8,
                    expansion_factor: 1.2,
                    complexity_assessment_method: ComplexityAssessment::Adaptive,
                },
                dimensions: DimensionConfig {
                    knowledge_activation: ActivationFunction::Sigmoid,
                    time_activation: ActivationFunction::Tanh,
                    entropy_activation: ActivationFunction::Exponential,
                },
            },
            optimization: OptimizationConfig {
                method: OptimizationMethod::Thermodynamic,
                gamma: 0.01,
                equilibrium_threshold: 1e-5,
                max_equilibrium_iterations: 5000,
                perturbations: PerturbationConfig {
                    enable_stochastic: true,
                    noise_type: NoiseType::Gaussian,
                    noise_std: 0.005,
                    adaptive_noise: true,
                    noise_decay_rate: 0.995,
                },
                scheduling: SchedulingConfig {
                    enable_scheduling: true,
                    schedule_type: ScheduleType::Exponential,
                    initial_rate: 0.01,
                    final_rate: 1e-6,
                    decay_steps: 1000,
                },
            },
            cross_modal: CrossModalConfig {
                enable_integration: true,
                convergence_threshold: 0.1,
                max_modalities: 5,
                integration_method: IntegrationMethod::CoordinateAveraging,
                modalities: ModalityConfig {
                    visual_weight: 1.0,
                    audio_weight: 1.0,
                    semantic_weight: 1.5,
                    genomic_weight: 1.3,
                    default_weight: 1.0,
                },
                transformation: TransformationConfig {
                    enable_universal_transform: true,
                    preserve_modality_info: true,
                    cross_modal_learning: true,
                },
            },
            bayesian: BayesianConfig {
                inference_method: InferenceMethod::MetaGuided,
                sampling_method: SamplingMethod::FuzzyWindow,
                n_samples: 2000,
                n_chains: 4,
                burnin_samples: 500,
                priors: PriorConfig {
                    coordinate_prior: PriorType::Normal,
                    prior_mean: vec![0.0, 0.0, 0.0],
                    prior_std: vec![1.0, 1.0, 1.0],
                    hierarchical_priors: false,
                },
                diagnostics: DiagnosticsConfig {
                    enable_diagnostics: true,
                    r_hat_threshold: 1.1,
                    ess_threshold: 100,
                    diagnostic_interval: 100,
                },
            },
            fuzzy_windows: FuzzyWindowConfig {
                enable_fuzzy_windows: true,
                adaptive_windows: true,
                temporal: WindowConfig {
                    center: 0.0,
                    width: 0.3,
                    shape: WindowShape::Gaussian,
                },
                informational: WindowConfig {
                    center: 1.0,
                    width: 0.5,
                    shape: WindowShape::Gaussian,
                },
                entropic: WindowConfig {
                    center: 0.5,
                    width: 0.4,
                    shape: WindowShape::Gaussian,
                },
            },
            meta_information: MetaInformationConfig {
                enable_extraction: true,
                compression_target: 1000.0,
                pattern_recognition_method: PatternMethod::Clustering,
                patterns: PatternConfig {
                    max_patterns: 50,
                    pattern_threshold: 0.7,
                    enable_hierarchical: true,
                    similarity_metric: SimilarityMetric::Cosine,
                },
                gravity: GravityConfig {
                    enable_semantic_gravity: true,
                    field_strength: 1.0,
                    field_type: GravityFieldType::Gaussian,
                    constraint_strength: 0.5,
                },
            },
            performance: PerformanceConfig {
                enable_parallel_processing: true,
                n_threads: 0,
                memory_limit_gb: 8.0,
                enable_gpu: false,
                caching: CachingConfig {
                    enable_coordinate_cache: true,
                    cache_size_mb: 256,
                    cache_eviction_policy: EvictionPolicy::Lru,
                },
                monitoring: MonitoringConfig {
                    enable_profiling: false,
                    profile_interval_ms: 1000,
                    memory_monitoring: true,
                    performance_logging: true,
                },
            },
            validation: ValidationConfig {
                enable_validation: true,
                validation_split: 0.2,
                cross_validation_folds: 5,
                stratified_sampling: true,
                metrics: MetricsConfig {
                    classification: vec![
                        "accuracy".to_string(),
                        "precision".to_string(),
                        "recall".to_string(),
                        "f1".to_string(),
                        "auc".to_string(),
                    ],
                    regression: vec![
                        "mse".to_string(),
                        "mae".to_string(),
                        "r2".to_string(),
                        "explained_variance".to_string(),
                    ],
                    custom: vec![
                        "sentropy_distance".to_string(),
                        "coordinate_stability".to_string(),
                        "convergence_rate".to_string(),
                    ],
                },
                statistics: StatisticsConfig {
                    enable_significance_testing: true,
                    significance_level: 0.05,
                    multiple_testing_correction: CorrectionMethod::Bonferroni,
                },
            },
            io: IoConfig {
                data_format: DataFormat::Json,
                precision: Precision::F64,
                compression: CompressionMethod::Gzip,
                paths: PathConfig {
                    data_dir: "./data".to_string(),
                    models_dir: "./models".to_string(),
                    results_dir: "./results".to_string(),
                    cache_dir: "./cache".to_string(),
                    logs_dir: "./logs".to_string(),
                },
                checkpoints: CheckpointConfig {
                    enable_checkpointing: true,
                    checkpoint_interval: 1000,
                    max_checkpoints: 5,
                    checkpoint_format: CheckpointFormat::Binary,
                },
            },
            logging: LoggingConfig {
                level: "info".to_string(),
                format: "json".to_string(),
                timestamp_format: "%Y-%m-%d %H:%M:%S".to_string(),
                filters: FilterConfig {
                    modules: vec![],
                    exclude_modules: vec!["nalgebra".to_string(), "ndarray".to_string()],
                    max_log_size_mb: 100,
                },
            },
            experimental: ExperimentalConfig {
                enable_quantum_processing: false,
                enable_neuromorphic_optimization: false,
                enable_consciousness_modeling: false,
                adaptive_architecture: false,
            },
        }
    }
    
    /// Load configuration from a TOML file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref())
            .map_err(|e| SEntropyError::io(format!("Failed to read config file: {}", e)))?;
            
        let config: Self = toml::from_str(&content)
            .map_err(|e| SEntropyError::config(format!("Failed to parse config: {}", e)))?;
            
        config.validate()?;
        Ok(config)
    }
    
    /// Save configuration to a TOML file
    pub fn to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let content = toml::to_string_pretty(self)
            .map_err(|e| SEntropyError::config(format!("Failed to serialize config: {}", e)))?;
            
        std::fs::write(path.as_ref(), content)
            .map_err(|e| SEntropyError::io(format!("Failed to write config file: {}", e)))?;
            
        Ok(())
    }
    
    /// Validate configuration parameters
    pub fn validate(&self) -> Result<()> {
        // Validate S-entropy parameters
        if self.sentropy.coordinate_dimensions != 3 {
            return Err(SEntropyError::config_field(
                "coordinate_dimensions must be 3 for tri-dimensional processing",
                "sentropy.coordinate_dimensions"
            ));
        }
        
        if self.sentropy.convergence_threshold <= 0.0 {
            return Err(SEntropyError::config_field(
                "convergence_threshold must be positive",
                "sentropy.convergence_threshold"
            ));
        }
        
        // Validate distance weights sum to 1.0
        let weight_sum = self.sentropy.distance.weight_knowledge 
                       + self.sentropy.distance.weight_time 
                       + self.sentropy.distance.weight_entropy;
        if (weight_sum - 1.0).abs() > 1e-6 {
            return Err(SEntropyError::config_field(
                "distance weights must sum to 1.0",
                "sentropy.distance"
            ));
        }
        
        // Validate coordinate bounds
        if self.sentropy.coordinates.knowledge_bounds[0] >= self.sentropy.coordinates.knowledge_bounds[1] {
            return Err(SEntropyError::config_field(
                "knowledge bounds min must be less than max",
                "sentropy.coordinates.knowledge_bounds"
            ));
        }
        
        if self.sentropy.coordinates.time_bounds[0] >= self.sentropy.coordinates.time_bounds[1] {
            return Err(SEntropyError::config_field(
                "time bounds min must be less than max",
                "sentropy.coordinates.time_bounds"
            ));
        }
        
        if self.sentropy.coordinates.entropy_bounds[0] >= self.sentropy.coordinates.entropy_bounds[1] {
            return Err(SEntropyError::config_field(
                "entropy bounds min must be less than max",
                "sentropy.coordinates.entropy_bounds"
            ));
        }
        
        // Validate processing parameters
        if self.processing.nodes.initial_node_count == 0 {
            return Err(SEntropyError::config_field(
                "initial_node_count must be greater than 0",
                "processing.nodes.initial_node_count"
            ));
        }
        
        if self.processing.nodes.initial_node_count > self.processing.nodes.max_node_count {
            return Err(SEntropyError::config_field(
                "initial_node_count cannot exceed max_node_count",
                "processing.nodes"
            ));
        }
        
        if self.processing.nodes.expansion_threshold <= 0.0 || self.processing.nodes.expansion_threshold >= 1.0 {
            return Err(SEntropyError::config_field(
                "expansion_threshold must be between 0.0 and 1.0",
                "processing.nodes.expansion_threshold"
            ));
        }
        
        // Validate optimization parameters
        if self.optimization.gamma <= 0.0 {
            return Err(SEntropyError::config_field(
                "gamma must be positive",
                "optimization.gamma"
            ));
        }
        
        if self.optimization.equilibrium_threshold <= 0.0 {
            return Err(SEntropyError::config_field(
                "equilibrium_threshold must be positive",
                "optimization.equilibrium_threshold"
            ));
        }
        
        // Validate Bayesian parameters
        if self.bayesian.n_samples == 0 {
            return Err(SEntropyError::config_field(
                "n_samples must be greater than 0",
                "bayesian.n_samples"
            ));
        }
        
        if self.bayesian.n_chains == 0 {
            return Err(SEntropyError::config_field(
                "n_chains must be greater than 0",
                "bayesian.n_chains"
            ));
        }
        
        if self.bayesian.burnin_samples >= self.bayesian.n_samples {
            return Err(SEntropyError::config_field(
                "burnin_samples must be less than n_samples",
                "bayesian"
            ));
        }
        
        if self.bayesian.diagnostics.r_hat_threshold <= 1.0 {
            return Err(SEntropyError::config_field(
                "r_hat_threshold must be greater than 1.0",
                "bayesian.diagnostics.r_hat_threshold"
            ));
        }
        
        // Validate prior dimensions
        if self.bayesian.priors.prior_mean.len() != self.sentropy.coordinate_dimensions {
            return Err(SEntropyError::config_field(
                "prior_mean must have same length as coordinate_dimensions",
                "bayesian.priors.prior_mean"
            ));
        }
        
        if self.bayesian.priors.prior_std.len() != self.sentropy.coordinate_dimensions {
            return Err(SEntropyError::config_field(
                "prior_std must have same length as coordinate_dimensions",
                "bayesian.priors.prior_std"
            ));
        }
        
        // Validate validation parameters
        if self.validation.validation_split <= 0.0 || self.validation.validation_split >= 1.0 {
            return Err(SEntropyError::config_field(
                "validation_split must be between 0.0 and 1.0",
                "validation.validation_split"
            ));
        }
        
        if self.validation.cross_validation_folds < 2 {
            return Err(SEntropyError::config_field(
                "cross_validation_folds must be at least 2",
                "validation.cross_validation_folds"
            ));
        }
        
        if self.validation.statistics.significance_level <= 0.0 || self.validation.statistics.significance_level >= 1.0 {
            return Err(SEntropyError::config_field(
                "significance_level must be between 0.0 and 1.0",
                "validation.statistics.significance_level"
            ));
        }
        
        // Validate performance parameters
        if self.performance.memory_limit_gb <= 0.0 {
            return Err(SEntropyError::config_field(
                "memory_limit_gb must be positive",
                "performance.memory_limit_gb"
            ));
        }
        
        if self.performance.caching.cache_size_mb == 0 {
            return Err(SEntropyError::config_field(
                "cache_size_mb must be greater than 0",
                "performance.caching.cache_size_mb"
            ));
        }
        
        Ok(())
    }
    
    /// Get the number of threads to use
    pub fn get_n_threads(&self) -> usize {
        if self.performance.n_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            self.performance.n_threads
        }
    }
    
    /// Check if experimental feature is enabled
    pub fn is_experimental_enabled(&self, feature: &str) -> bool {
        match feature {
            "quantum_processing" => self.experimental.enable_quantum_processing,
            "neuromorphic_optimization" => self.experimental.enable_neuromorphic_optimization,
            "consciousness_modeling" => self.experimental.enable_consciousness_modeling,
            "adaptive_architecture" => self.experimental.adaptive_architecture,
            _ => false,
        }
    }
}

impl Default for SEntropyConfig {
    fn default() -> Self {
        Self::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn test_default_config_validation() {
        let config = SEntropyConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_config_serialization() {
        let config = SEntropyConfig::default();
        let serialized = toml::to_string(&config).unwrap();
        let deserialized: SEntropyConfig = toml::from_str(&serialized).unwrap();
        assert_eq!(config.framework.name, deserialized.framework.name);
    }

    #[test]
    fn test_config_file_operations() {
        let config = SEntropyConfig::default();
        let temp_file = NamedTempFile::new().unwrap();
        
        // Test saving
        assert!(config.to_file(temp_file.path()).is_ok());
        
        // Test loading
        let loaded_config = SEntropyConfig::from_file(temp_file.path()).unwrap();
        assert_eq!(config.framework.name, loaded_config.framework.name);
    }

    #[test]
    fn test_invalid_distance_weights() {
        let mut config = SEntropyConfig::default();
        config.sentropy.distance.weight_knowledge = 0.5;
        config.sentropy.distance.weight_time = 0.3;
        config.sentropy.distance.weight_entropy = 0.3; // Sum = 1.1
        
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_invalid_coordinate_dimensions() {
        let mut config = SEntropyConfig::default();
        config.sentropy.coordinate_dimensions = 5; // Should be 3
        
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_get_n_threads() {
        let mut config = SEntropyConfig::default();
        
        // Test auto-detection (n_threads = 0)
        config.performance.n_threads = 0;
        assert!(config.get_n_threads() >= 1);
        
        // Test specific value
        config.performance.n_threads = 4;
        assert_eq!(config.get_n_threads(), 4);
    }

    #[test]
    fn test_experimental_features() {
        let config = SEntropyConfig::default();
        
        assert!(!config.is_experimental_enabled("quantum_processing"));
        assert!(!config.is_experimental_enabled("consciousness_modeling"));
        assert!(!config.is_experimental_enabled("nonexistent_feature"));
    }
}
