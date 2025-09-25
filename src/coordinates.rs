//! S-Entropy coordinate system implementation.
//!
//! This module provides the core coordinate transformation functionality that maps
//! raw input data to tri-dimensional S-entropy coordinate space, enabling the
//! framework's unique processing capabilities.

use std::collections::HashMap;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use nalgebra::{DVector, DMatrix};
use serde::{Deserialize, Serialize};
use rand::{thread_rng, Rng};
use rand_distr::{Normal, StandardNormal};

use crate::config::{SEntropyConfig, NormalizationMethod, DistanceMetric};
use crate::error::{Result, SEntropyError};

/// S-Entropy coordinate representation in tri-dimensional space
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SEntropyCoordinate {
    /// Knowledge dimension value (information content)
    pub knowledge: f64,
    
    /// Time dimension value (temporal structure)
    pub time: f64,
    
    /// Entropy dimension value (disorder/complexity)
    pub entropy: f64,
    
    /// Original modality this coordinate was derived from
    pub modality: Modality,
    
    /// Confidence/reliability score of the transformation
    pub confidence: f64,
    
    /// Metadata associated with this coordinate
    pub metadata: CoordinateMetadata,
}

/// Metadata associated with coordinate transformation
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CoordinateMetadata {
    /// Original data shape
    pub original_shape: Vec<usize>,
    
    /// Normalization method used
    pub normalization_method: String,
    
    /// Transformation timestamp
    pub transform_time: chrono::DateTime<chrono::Utc>,
    
    /// Statistical properties of original data
    pub original_statistics: DataStatistics,
    
    /// Transformation parameters used
    pub transform_params: TransformParams,
}

/// Statistical properties of input data
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DataStatistics {
    /// Mean values across features
    pub means: Vec<f64>,
    
    /// Standard deviations across features
    pub stds: Vec<f64>,
    
    /// Minimum values across features
    pub mins: Vec<f64>,
    
    /// Maximum values across features
    pub maxs: Vec<f64>,
    
    /// Skewness of the data distribution
    pub skewness: f64,
    
    /// Kurtosis of the data distribution
    pub kurtosis: f64,
}

/// Parameters used during coordinate transformation
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TransformParams {
    /// Knowledge dimension scaling factor
    pub knowledge_scale: f64,
    
    /// Time dimension scaling factor
    pub time_scale: f64,
    
    /// Entropy dimension scaling factor
    pub entropy_scale: f64,
    
    /// Modality-specific weighting applied
    pub modality_weight: f64,
    
    /// Regularization parameter used
    pub regularization: f64,
}

/// Data modality types supported by the framework
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    /// Visual data (images, video frames, etc.)
    Visual,
    
    /// Audio data (spectrograms, time series, etc.)
    Audio,
    
    /// Semantic data (text embeddings, linguistic features, etc.)
    Semantic,
    
    /// Genomic data (sequences, expression profiles, etc.)
    Genomic,
    
    /// Sensor data (environmental, physiological, etc.)
    Sensor,
    
    /// Time series data (general temporal sequences)
    TimeSeries,
    
    /// Graph/network data (adjacency matrices, node features, etc.)
    Graph,
    
    /// Generic/unknown modality
    Generic,
}

/// Coordinate space manager for S-entropy transformations
#[derive(Debug, Clone)]
pub struct CoordinateSpace {
    /// Framework configuration
    config: SEntropyConfig,
    
    /// Modality-specific transformation parameters
    modality_params: HashMap<Modality, ModalityTransformParams>,
    
    /// Statistical properties cache for different modalities
    stats_cache: HashMap<Modality, DataStatistics>,
    
    /// Coordinate bounds for each dimension
    coordinate_bounds: CoordinateBounds,
    
    /// Distance metric calculator
    distance_calculator: DistanceCalculator,
}

/// Modality-specific transformation parameters
#[derive(Debug, Clone)]
pub struct ModalityTransformParams {
    /// Weighting factor for this modality
    pub weight: f64,
    
    /// Expected feature dimensionality range
    pub expected_dimensions: (usize, usize),
    
    /// Preprocessing steps specific to this modality
    pub preprocessing_steps: Vec<PreprocessingStep>,
    
    /// Information density scaling factor
    pub info_density_scale: f64,
    
    /// Temporal structure sensitivity
    pub temporal_sensitivity: f64,
    
    /// Entropy calculation method
    pub entropy_method: EntropyCalculationMethod,
}

/// Coordinate bounds for each dimension
#[derive(Debug, Clone)]
pub struct CoordinateBounds {
    /// Knowledge dimension bounds [min, max]
    pub knowledge: (f64, f64),
    
    /// Time dimension bounds [min, max]
    pub time: (f64, f64),
    
    /// Entropy dimension bounds [min, max]
    pub entropy: (f64, f64),
}

/// Distance calculator for S-entropy coordinates
#[derive(Debug, Clone)]
pub struct DistanceCalculator {
    /// Distance metric type
    metric: DistanceMetric,
    
    /// Dimension weights
    weights: DimensionWeights,
}

/// Weights for each coordinate dimension in distance calculations
#[derive(Debug, Clone)]
pub struct DimensionWeights {
    /// Weight for knowledge dimension
    pub knowledge: f64,
    
    /// Weight for time dimension
    pub time: f64,
    
    /// Weight for entropy dimension
    pub entropy: f64,
}

/// Preprocessing steps for modality-specific data preparation
#[derive(Debug, Clone, PartialEq)]
pub enum PreprocessingStep {
    /// Normalize data using specified method
    Normalize(NormalizationMethod),
    
    /// Remove outliers using z-score threshold
    RemoveOutliers(f64),
    
    /// Apply Principal Component Analysis
    Pca(usize),
    
    /// Apply feature scaling
    FeatureScale,
    
    /// Apply temporal smoothing (for time series)
    TemporalSmooth(f64),
    
    /// Apply spectral analysis (for audio)
    SpectralAnalysis,
}

/// Methods for calculating entropy in the entropy dimension
#[derive(Debug, Clone, PartialEq)]
pub enum EntropyCalculationMethod {
    /// Shannon entropy using histogram
    Shannon,
    
    /// Differential entropy using kernel density estimation
    Differential,
    
    /// Sample entropy (for time series)
    Sample,
    
    /// Approximate entropy
    Approximate,
    
    /// Permutation entropy
    Permutation,
}

impl SEntropyCoordinate {
    /// Create a new S-entropy coordinate
    pub fn new(knowledge: f64, time: f64, entropy: f64, modality: Modality) -> Self {
        Self {
            knowledge,
            time,
            entropy,
            modality,
            confidence: 1.0,
            metadata: CoordinateMetadata {
                transform_time: chrono::Utc::now(),
                ..Default::default()
            },
        }
    }
    
    /// Create coordinate with metadata
    pub fn with_metadata(
        knowledge: f64, 
        time: f64, 
        entropy: f64, 
        modality: Modality,
        metadata: CoordinateMetadata
    ) -> Self {
        Self {
            knowledge,
            time,
            entropy,
            modality,
            confidence: 1.0,
            metadata,
        }
    }
    
    /// Convert to array representation
    pub fn to_array(&self) -> Array1<f64> {
        Array1::from_vec(vec![self.knowledge, self.time, self.entropy])
    }
    
    /// Convert from array representation
    pub fn from_array(arr: &Array1<f64>, modality: Modality) -> Result<Self> {
        if arr.len() != 3 {
            return Err(SEntropyError::coordinate_dimension(
                "Coordinate array must have exactly 3 dimensions",
                arr.len()
            ));
        }
        
        Ok(Self::new(arr[0], arr[1], arr[2], modality))
    }
    
    /// Calculate the magnitude of this coordinate
    pub fn magnitude(&self) -> f64 {
        (self.knowledge.powi(2) + self.time.powi(2) + self.entropy.powi(2)).sqrt()
    }
    
    /// Check if coordinate is within valid bounds
    pub fn is_valid(&self, bounds: &CoordinateBounds) -> bool {
        self.knowledge >= bounds.knowledge.0 && self.knowledge <= bounds.knowledge.1 &&
        self.time >= bounds.time.0 && self.time <= bounds.time.1 &&
        self.entropy >= bounds.entropy.0 && self.entropy <= bounds.entropy.1
    }
    
    /// Normalize coordinate to unit sphere
    pub fn normalize(&mut self) {
        let magnitude = self.magnitude();
        if magnitude > 0.0 {
            self.knowledge /= magnitude;
            self.time /= magnitude;
            self.entropy /= magnitude;
        }
    }
    
    /// Create a normalized copy
    pub fn normalized(&self) -> Self {
        let mut normalized = self.clone();
        normalized.normalize();
        normalized
    }
}

impl CoordinateSpace {
    /// Create a new coordinate space manager
    pub fn new(config: &SEntropyConfig) -> Result<Self> {
        // Initialize coordinate bounds from configuration
        let coordinate_bounds = CoordinateBounds {
            knowledge: (config.sentropy.coordinates.knowledge_bounds[0], 
                       config.sentropy.coordinates.knowledge_bounds[1]),
            time: (config.sentropy.coordinates.time_bounds[0], 
                  config.sentropy.coordinates.time_bounds[1]),
            entropy: (config.sentropy.coordinates.entropy_bounds[0], 
                     config.sentropy.coordinates.entropy_bounds[1]),
        };
        
        // Initialize distance calculator
        let distance_calculator = DistanceCalculator {
            metric: config.sentropy.distance.metric_type.clone(),
            weights: DimensionWeights {
                knowledge: config.sentropy.distance.weight_knowledge,
                time: config.sentropy.distance.weight_time,
                entropy: config.sentropy.distance.weight_entropy,
            },
        };
        
        // Initialize modality-specific parameters
        let modality_params = Self::init_modality_params(config);
        
        Ok(Self {
            config: config.clone(),
            modality_params,
            stats_cache: HashMap::new(),
            coordinate_bounds,
            distance_calculator,
        })
    }
    
    /// Transform input data to S-entropy coordinates
    ///
    /// # Arguments
    ///
    /// * `data` - Input data array (samples × features)
    /// * `modality` - Data modality type
    ///
    /// # Returns
    ///
    /// Array of S-entropy coordinates (samples × 3)
    pub fn transform(&mut self, data: &Array2<f64>, modality: Modality) -> Result<Array2<f64>> {
        if data.is_empty() {
            return Err(SEntropyError::data_validation("Input data cannot be empty"));
        }
        
        // Get modality-specific parameters
        let modality_params = self.modality_params.get(&modality)
            .ok_or_else(|| SEntropyError::coordinate(
                format!("No transformation parameters found for modality: {:?}", modality)
            ))?;
        
        // Preprocess data
        let preprocessed_data = self.preprocess_data(data, &modality_params.preprocessing_steps)?;
        
        // Calculate statistics for caching
        let stats = self.calculate_statistics(&preprocessed_data);
        self.stats_cache.insert(modality, stats.clone());
        
        // Transform each sample to S-entropy coordinates
        let n_samples = preprocessed_data.nrows();
        let mut coordinates = Array2::zeros((n_samples, 3));
        
        for i in 0..n_samples {
            let sample = preprocessed_data.row(i);
            let coord = self.transform_sample(&sample, modality, modality_params)?;
            
            coordinates[(i, 0)] = coord.knowledge;
            coordinates[(i, 1)] = coord.time;
            coordinates[(i, 2)] = coord.entropy;
        }
        
        // Validate and clip coordinates to bounds
        self.validate_and_clip_coordinates(&mut coordinates)?;
        
        Ok(coordinates)
    }
    
    /// Transform a single sample to S-entropy coordinates
    fn transform_sample(
        &self,
        sample: &ArrayView1<f64>,
        modality: Modality,
        params: &ModalityTransformParams
    ) -> Result<SEntropyCoordinate> {
        // Calculate knowledge dimension (information content)
        let knowledge = self.calculate_knowledge_coordinate(sample, modality, params)?;
        
        // Calculate time dimension (temporal structure)
        let time = self.calculate_time_coordinate(sample, modality, params)?;
        
        // Calculate entropy dimension (disorder/complexity)
        let entropy = self.calculate_entropy_coordinate(sample, modality, params)?;
        
        // Create coordinate with metadata
        let metadata = CoordinateMetadata {
            original_shape: vec![sample.len()],
            normalization_method: self.config.sentropy.coordinates.normalization_method.to_string(),
            transform_time: chrono::Utc::now(),
            transform_params: TransformParams {
                knowledge_scale: params.info_density_scale,
                time_scale: params.temporal_sensitivity,
                entropy_scale: 1.0, // Base entropy scaling
                modality_weight: params.weight,
                regularization: 1e-6,
            },
            ..Default::default()
        };
        
        Ok(SEntropyCoordinate::with_metadata(knowledge, time, entropy, modality, metadata))
    }
    
    /// Calculate knowledge dimension coordinate (information content)
    fn calculate_knowledge_coordinate(
        &self,
        sample: &ArrayView1<f64>,
        modality: Modality,
        params: &ModalityTransformParams
    ) -> Result<f64> {
        if sample.is_empty() {
            return Ok(0.0);
        }
        
        // Calculate information entropy
        let entropy = match modality {
            Modality::Visual | Modality::Sensor => {
                // For visual/sensor data, use histogram-based entropy
                self.calculate_histogram_entropy(sample)?
            },
            Modality::Audio | Modality::TimeSeries => {
                // For temporal data, use spectral entropy
                self.calculate_spectral_entropy(sample)?
            },
            Modality::Semantic => {
                // For semantic data, use differential entropy
                self.calculate_differential_entropy(sample)?
            },
            Modality::Genomic => {
                // For genomic data, use sequence entropy
                self.calculate_sequence_entropy(sample)?
            },
            Modality::Graph => {
                // For graph data, use structural entropy
                self.calculate_structural_entropy(sample)?
            },
            Modality::Generic => {
                // Generic calculation
                self.calculate_histogram_entropy(sample)?
            }
        };
        
        // Apply modality-specific scaling and bounds
        let scaled_entropy = entropy * params.info_density_scale * params.weight;
        let bounded = scaled_entropy.max(self.coordinate_bounds.knowledge.0)
                                   .min(self.coordinate_bounds.knowledge.1);
        
        Ok(bounded)
    }
    
    /// Calculate time dimension coordinate (temporal structure)
    fn calculate_time_coordinate(
        &self,
        sample: &ArrayView1<f64>,
        modality: Modality,
        params: &ModalityTransformParams
    ) -> Result<f64> {
        if sample.len() < 2 {
            return Ok(0.0);
        }
        
        let temporal_measure = match modality {
            Modality::Audio | Modality::TimeSeries => {
                // For temporal data, calculate autocorrelation
                self.calculate_autocorrelation(sample)?
            },
            Modality::Visual => {
                // For visual data, calculate spatial continuity
                self.calculate_spatial_continuity(sample)?
            },
            Modality::Semantic => {
                // For semantic data, calculate sequence coherence
                self.calculate_sequence_coherence(sample)?
            },
            Modality::Genomic => {
                // For genomic data, calculate sequence dependency
                self.calculate_sequence_dependency(sample)?
            },
            Modality::Sensor => {
                // For sensor data, calculate temporal correlation
                self.calculate_temporal_correlation(sample)?
            },
            Modality::Graph => {
                // For graph data, calculate path coherence
                self.calculate_path_coherence(sample)?
            },
            Modality::Generic => {
                // Generic autocorrelation calculation
                self.calculate_autocorrelation(sample)?
            }
        };
        
        // Apply modality-specific sensitivity and bounds
        let scaled_temporal = temporal_measure * params.temporal_sensitivity * params.weight;
        let bounded = scaled_temporal.max(self.coordinate_bounds.time.0)
                                    .min(self.coordinate_bounds.time.1);
        
        Ok(bounded)
    }
    
    /// Calculate entropy dimension coordinate (disorder/complexity)
    fn calculate_entropy_coordinate(
        &self,
        sample: &ArrayView1<f64>,
        modality: Modality,
        params: &ModalityTransformParams
    ) -> Result<f64> {
        if sample.is_empty() {
            return Ok(0.0);
        }
        
        // Calculate complexity measure based on entropy method
        let complexity = match params.entropy_method {
            EntropyCalculationMethod::Shannon => {
                self.calculate_histogram_entropy(sample)?
            },
            EntropyCalculationMethod::Differential => {
                self.calculate_differential_entropy(sample)?
            },
            EntropyCalculationMethod::Sample => {
                self.calculate_sample_entropy(sample)?
            },
            EntropyCalculationMethod::Approximate => {
                self.calculate_approximate_entropy(sample)?
            },
            EntropyCalculationMethod::Permutation => {
                self.calculate_permutation_entropy(sample)?
            }
        };
        
        // Add variance-based disorder measure
        let variance_disorder = sample.var(0.0);
        
        // Combine complexity and disorder
        let total_entropy = complexity + 0.5 * variance_disorder;
        
        // Apply bounds
        let bounded = total_entropy.max(self.coordinate_bounds.entropy.0)
                                  .min(self.coordinate_bounds.entropy.1);
        
        Ok(bounded)
    }
    
    /// Calculate S-entropy distance between two coordinates
    pub fn calculate_distance(&self, coord1: &SEntropyCoordinate, coord2: &SEntropyCoordinate) -> f64 {
        self.distance_calculator.calculate_distance(coord1, coord2)
    }
    
    /// Calculate S-entropy distance between coordinate arrays
    pub fn calculate_distance_arrays(&self, coords1: &Array2<f64>, coords2: &Array2<f64>) -> Result<Array1<f64>> {
        if coords1.nrows() != coords2.nrows() {
            return Err(SEntropyError::data_validation(
                "Coordinate arrays must have same number of samples"
            ));
        }
        
        let n_samples = coords1.nrows();
        let mut distances = Array1::zeros(n_samples);
        
        for i in 0..n_samples {
            let coord1 = SEntropyCoordinate::new(
                coords1[(i, 0)], coords1[(i, 1)], coords1[(i, 2)], Modality::Generic
            );
            let coord2 = SEntropyCoordinate::new(
                coords2[(i, 0)], coords2[(i, 1)], coords2[(i, 2)], Modality::Generic
            );
            distances[i] = self.calculate_distance(&coord1, &coord2);
        }
        
        Ok(distances)
    }
    
    /// Validate and clip coordinates to bounds
    fn validate_and_clip_coordinates(&self, coordinates: &mut Array2<f64>) -> Result<()> {
        for mut row in coordinates.axis_iter_mut(Axis(0)) {
            // Clip knowledge dimension
            row[0] = row[0].max(self.coordinate_bounds.knowledge.0)
                          .min(self.coordinate_bounds.knowledge.1);
            
            // Clip time dimension
            row[1] = row[1].max(self.coordinate_bounds.time.0)
                          .min(self.coordinate_bounds.time.1);
            
            // Clip entropy dimension
            row[2] = row[2].max(self.coordinate_bounds.entropy.0)
                          .min(self.coordinate_bounds.entropy.1);
        }
        
        Ok(())
    }
    
    /// Initialize modality-specific transformation parameters
    fn init_modality_params(config: &SEntropyConfig) -> HashMap<Modality, ModalityTransformParams> {
        let mut params = HashMap::new();
        
        // Visual modality parameters
        params.insert(Modality::Visual, ModalityTransformParams {
            weight: config.cross_modal.modalities.visual_weight,
            expected_dimensions: (64, 2048),
            preprocessing_steps: vec![
                PreprocessingStep::Normalize(config.sentropy.coordinates.normalization_method.clone()),
                PreprocessingStep::RemoveOutliers(3.0),
            ],
            info_density_scale: 1.2,
            temporal_sensitivity: 0.8,
            entropy_method: EntropyCalculationMethod::Shannon,
        });
        
        // Audio modality parameters
        params.insert(Modality::Audio, ModalityTransformParams {
            weight: config.cross_modal.modalities.audio_weight,
            expected_dimensions: (32, 512),
            preprocessing_steps: vec![
                PreprocessingStep::Normalize(config.sentropy.coordinates.normalization_method.clone()),
                PreprocessingStep::SpectralAnalysis,
            ],
            info_density_scale: 1.0,
            temporal_sensitivity: 1.5,
            entropy_method: EntropyCalculationMethod::Sample,
        });
        
        // Semantic modality parameters
        params.insert(Modality::Semantic, ModalityTransformParams {
            weight: config.cross_modal.modalities.semantic_weight,
            expected_dimensions: (128, 768),
            preprocessing_steps: vec![
                PreprocessingStep::Normalize(config.sentropy.coordinates.normalization_method.clone()),
            ],
            info_density_scale: 1.5,
            temporal_sensitivity: 1.0,
            entropy_method: EntropyCalculationMethod::Differential,
        });
        
        // Genomic modality parameters
        params.insert(Modality::Genomic, ModalityTransformParams {
            weight: config.cross_modal.modalities.genomic_weight,
            expected_dimensions: (256, 1024),
            preprocessing_steps: vec![
                PreprocessingStep::Normalize(config.sentropy.coordinates.normalization_method.clone()),
                PreprocessingStep::FeatureScale,
            ],
            info_density_scale: 1.3,
            temporal_sensitivity: 1.2,
            entropy_method: EntropyCalculationMethod::Permutation,
        });
        
        // Generic modality parameters
        params.insert(Modality::Generic, ModalityTransformParams {
            weight: config.cross_modal.modalities.default_weight,
            expected_dimensions: (1, 10000),
            preprocessing_steps: vec![
                PreprocessingStep::Normalize(config.sentropy.coordinates.normalization_method.clone()),
            ],
            info_density_scale: 1.0,
            temporal_sensitivity: 1.0,
            entropy_method: EntropyCalculationMethod::Shannon,
        });
        
        params
    }
    
    /// Preprocess data according to modality-specific steps
    fn preprocess_data(&self, data: &Array2<f64>, steps: &[PreprocessingStep]) -> Result<Array2<f64>> {
        let mut processed_data = data.clone();
        
        for step in steps {
            processed_data = match step {
                PreprocessingStep::Normalize(method) => {
                    self.normalize_data(&processed_data, method)?
                },
                PreprocessingStep::RemoveOutliers(threshold) => {
                    self.remove_outliers(&processed_data, *threshold)?
                },
                PreprocessingStep::Pca(n_components) => {
                    self.apply_pca(&processed_data, *n_components)?
                },
                PreprocessingStep::FeatureScale => {
                    self.scale_features(&processed_data)?
                },
                PreprocessingStep::TemporalSmooth(alpha) => {
                    self.apply_temporal_smoothing(&processed_data, *alpha)?
                },
                PreprocessingStep::SpectralAnalysis => {
                    self.apply_spectral_analysis(&processed_data)?
                },
            };
        }
        
        Ok(processed_data)
    }
    
    /// Calculate data statistics
    fn calculate_statistics(&self, data: &Array2<f64>) -> DataStatistics {
        let means = data.mean_axis(Axis(0)).unwrap().to_vec();
        let stds = data.std_axis(Axis(0), 0.0).to_vec();
        let mins = data.fold_axis(Axis(0), f64::INFINITY, |&acc, &x| acc.min(x)).to_vec();
        let maxs = data.fold_axis(Axis(0), f64::NEG_INFINITY, |&acc, &x| acc.max(x)).to_vec();
        
        // Calculate skewness and kurtosis (simplified)
        let flattened: Vec<f64> = data.iter().cloned().collect();
        let mean = flattened.iter().sum::<f64>() / flattened.len() as f64;
        let variance = flattened.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / flattened.len() as f64;
        let std_dev = variance.sqrt();
        
        let skewness = if std_dev > 0.0 {
            flattened.iter().map(|x| ((x - mean) / std_dev).powi(3)).sum::<f64>() / flattened.len() as f64
        } else {
            0.0
        };
        
        let kurtosis = if std_dev > 0.0 {
            flattened.iter().map(|x| ((x - mean) / std_dev).powi(4)).sum::<f64>() / flattened.len() as f64 - 3.0
        } else {
            0.0
        };
        
        DataStatistics {
            means,
            stds,
            mins,
            maxs,
            skewness,
            kurtosis,
        }
    }
    
    // Entropy calculation methods
    
    fn calculate_histogram_entropy(&self, data: &ArrayView1<f64>) -> Result<f64> {
        if data.is_empty() {
            return Ok(0.0);
        }
        
        // Create histogram
        let n_bins = (data.len() as f64).sqrt().ceil() as usize;
        let min_val = data.fold(f64::INFINITY, |acc, &x| acc.min(x));
        let max_val = data.fold(f64::NEG_INFINITY, |acc, &x| acc.max(x));
        
        if (max_val - min_val).abs() < 1e-10 {
            return Ok(0.0); // Constant data has zero entropy
        }
        
        let bin_width = (max_val - min_val) / n_bins as f64;
        let mut histogram = vec![0usize; n_bins];
        
        for &value in data {
            let bin_index = ((value - min_val) / bin_width).floor() as usize;
            let bin_index = bin_index.min(n_bins - 1);
            histogram[bin_index] += 1;
        }
        
        // Calculate Shannon entropy
        let total_count = data.len() as f64;
        let mut entropy = 0.0;
        
        for &count in &histogram {
            if count > 0 {
                let probability = count as f64 / total_count;
                entropy -= probability * probability.log2();
            }
        }
        
        Ok(entropy)
    }
    
    fn calculate_spectral_entropy(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // Simplified spectral entropy calculation
        // In a full implementation, this would use FFT
        
        if data.len() < 2 {
            return Ok(0.0);
        }
        
        // Calculate power spectral density approximation using autocorrelation
        let mut power_spectrum = Vec::new();
        let n = data.len().min(32); // Limit computation
        
        for lag in 0..n {
            let mut autocorr = 0.0;
            let valid_samples = data.len() - lag;
            
            if valid_samples > 0 {
                for i in 0..valid_samples {
                    autocorr += data[i] * data[i + lag];
                }
                autocorr /= valid_samples as f64;
            }
            
            power_spectrum.push(autocorr.abs());
        }
        
        // Calculate entropy of normalized power spectrum
        let total_power: f64 = power_spectrum.iter().sum();
        
        if total_power > 0.0 {
            let mut entropy = 0.0;
            for &power in &power_spectrum {
                let normalized_power = power / total_power;
                if normalized_power > 0.0 {
                    entropy -= normalized_power * normalized_power.log2();
                }
            }
            Ok(entropy)
        } else {
            Ok(0.0)
        }
    }
    
    fn calculate_differential_entropy(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // Simplified differential entropy using variance approximation
        if data.is_empty() {
            return Ok(0.0);
        }
        
        let variance = data.var(0.0);
        
        if variance > 0.0 {
            // For Gaussian distribution: H = 0.5 * log(2πeσ²)
            Ok(0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E * variance).ln())
        } else {
            Ok(0.0)
        }
    }
    
    fn calculate_sequence_entropy(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // Calculate sequence-based entropy for genomic data
        self.calculate_histogram_entropy(data)
    }
    
    fn calculate_structural_entropy(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // Calculate structural entropy for graph data
        self.calculate_histogram_entropy(data)
    }
    
    fn calculate_sample_entropy(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // Simplified sample entropy calculation
        if data.len() < 10 {
            return Ok(0.0);
        }
        
        let m = 2; // Pattern length
        let r = 0.2 * data.std(0.0); // Tolerance
        
        let mut matches_m = 0;
        let mut matches_m1 = 0;
        let n = data.len();
        
        for i in 0..(n - m) {
            for j in (i + 1)..(n - m) {
                // Check if patterns match within tolerance
                let mut match_m = true;
                let mut match_m1 = true;
                
                for k in 0..m {
                    if (data[i + k] - data[j + k]).abs() > r {
                        match_m = false;
                        match_m1 = false;
                        break;
                    }
                }
                
                if match_m {
                    matches_m += 1;
                    
                    // Check m+1 pattern
                    if i + m < n && j + m < n {
                        if (data[i + m] - data[j + m]).abs() <= r {
                            matches_m1 += 1;
                        }
                    }
                }
            }
        }
        
        if matches_m > 0 && matches_m1 > 0 {
            let phi_m = matches_m as f64 / ((n - m) * (n - m - 1)) as f64;
            let phi_m1 = matches_m1 as f64 / ((n - m) * (n - m - 1)) as f64;
            
            if phi_m1 > 0.0 {
                Ok(-phi_m1.ln() + phi_m.ln())
            } else {
                Ok(0.0)
            }
        } else {
            Ok(0.0)
        }
    }
    
    fn calculate_approximate_entropy(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // Simplified approximate entropy
        self.calculate_sample_entropy(data)
    }
    
    fn calculate_permutation_entropy(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // Simplified permutation entropy
        if data.len() < 5 {
            return Ok(0.0);
        }
        
        let order = 3;
        let mut patterns = HashMap::new();
        
        for i in 0..(data.len() - order + 1) {
            let window = &data.slice(s![i..i + order]);
            let mut indices: Vec<usize> = (0..order).collect();
            indices.sort_by(|&a, &b| window[a].partial_cmp(&window[b]).unwrap());
            
            let pattern = indices.into_iter().collect::<Vec<_>>();
            *patterns.entry(pattern).or_insert(0) += 1;
        }
        
        let total_patterns = data.len() - order + 1;
        let mut entropy = 0.0;
        
        for &count in patterns.values() {
            let probability = count as f64 / total_patterns as f64;
            entropy -= probability * probability.log2();
        }
        
        Ok(entropy)
    }
    
    // Temporal structure calculations
    
    fn calculate_autocorrelation(&self, data: &ArrayView1<f64>) -> Result<f64> {
        if data.len() < 2 {
            return Ok(0.0);
        }
        
        let mean = data.mean().unwrap_or(0.0);
        let n = data.len();
        
        // Calculate lag-1 autocorrelation
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        
        for i in 0..n {
            let deviation = data[i] - mean;
            denominator += deviation * deviation;
            
            if i < n - 1 {
                let next_deviation = data[i + 1] - mean;
                numerator += deviation * next_deviation;
            }
        }
        
        if denominator > 0.0 {
            Ok(numerator / denominator)
        } else {
            Ok(0.0)
        }
    }
    
    fn calculate_spatial_continuity(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // For visual data, calculate local continuity
        self.calculate_autocorrelation(data)
    }
    
    fn calculate_sequence_coherence(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // For semantic data, calculate sequence coherence
        self.calculate_autocorrelation(data)
    }
    
    fn calculate_sequence_dependency(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // For genomic data, calculate sequence dependency
        self.calculate_autocorrelation(data)
    }
    
    fn calculate_temporal_correlation(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // For sensor data, calculate temporal correlation
        self.calculate_autocorrelation(data)
    }
    
    fn calculate_path_coherence(&self, data: &ArrayView1<f64>) -> Result<f64> {
        // For graph data, calculate path coherence
        self.calculate_autocorrelation(data)
    }
    
    // Data preprocessing methods
    
    fn normalize_data(&self, data: &Array2<f64>, method: &NormalizationMethod) -> Result<Array2<f64>> {
        match method {
            NormalizationMethod::Standard => {
                let means = data.mean_axis(Axis(0)).unwrap();
                let stds = data.std_axis(Axis(0), 0.0);
                
                let mut normalized = data.clone();
                for mut row in normalized.axis_iter_mut(Axis(0)) {
                    for (j, mut val) in row.iter_mut().enumerate() {
                        if stds[j] > 0.0 {
                            *val = (*val - means[j]) / stds[j];
                        } else {
                            *val = 0.0;
                        }
                    }
                }
                Ok(normalized)
            },
            NormalizationMethod::Minmax => {
                let mins = data.fold_axis(Axis(0), f64::INFINITY, |&acc, &x| acc.min(x));
                let maxs = data.fold_axis(Axis(0), f64::NEG_INFINITY, |&acc, &x| acc.max(x));
                
                let mut normalized = data.clone();
                for mut row in normalized.axis_iter_mut(Axis(0)) {
                    for (j, mut val) in row.iter_mut().enumerate() {
                        let range = maxs[j] - mins[j];
                        if range > 0.0 {
                            *val = (*val - mins[j]) / range;
                        } else {
                            *val = 0.0;
                        }
                    }
                }
                Ok(normalized)
            },
            NormalizationMethod::Robust => {
                // Use median and IQR for robust normalization
                let mut normalized = data.clone();
                
                for j in 0..data.ncols() {
                    let mut column: Vec<f64> = data.column(j).to_vec();
                    column.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    
                    let n = column.len();
                    let q1 = column[n / 4];
                    let median = column[n / 2];
                    let q3 = column[3 * n / 4];
                    let iqr = q3 - q1;
                    
                    for i in 0..data.nrows() {
                        if iqr > 0.0 {
                            normalized[(i, j)] = (data[(i, j)] - median) / iqr;
                        } else {
                            normalized[(i, j)] = 0.0;
                        }
                    }
                }
                
                Ok(normalized)
            }
        }
    }
    
    fn remove_outliers(&self, data: &Array2<f64>, threshold: f64) -> Result<Array2<f64>> {
        // Simple outlier removal using z-score
        let means = data.mean_axis(Axis(0)).unwrap();
        let stds = data.std_axis(Axis(0), 0.0);
        
        let mut filtered_data = Vec::new();
        
        for row in data.axis_iter(Axis(0)) {
            let mut is_outlier = false;
            
            for (j, &val) in row.iter().enumerate() {
                if stds[j] > 0.0 {
                    let z_score = (val - means[j]) / stds[j];
                    if z_score.abs() > threshold {
                        is_outlier = true;
                        break;
                    }
                }
            }
            
            if !is_outlier {
                filtered_data.push(row.to_vec());
            }
        }
        
        if filtered_data.is_empty() {
            return Ok(data.clone());
        }
        
        let n_rows = filtered_data.len();
        let n_cols = filtered_data[0].len();
        let flat: Vec<f64> = filtered_data.into_iter().flatten().collect();
        
        Array2::from_shape_vec((n_rows, n_cols), flat)
            .map_err(|e| SEntropyError::mathematical(format!("Array reshape failed: {}", e)))
    }
    
    fn apply_pca(&self, data: &Array2<f64>, n_components: usize) -> Result<Array2<f64>> {
        // Simplified PCA implementation
        if n_components >= data.ncols() {
            return Ok(data.clone());
        }
        
        // Center the data
        let means = data.mean_axis(Axis(0)).unwrap();
        let mut centered = data.clone();
        for mut row in centered.axis_iter_mut(Axis(0)) {
            for (j, mut val) in row.iter_mut().enumerate() {
                *val -= means[j];
            }
        }
        
        // For simplicity, just return first n_components features
        // A full implementation would compute eigenvalues/eigenvectors
        let reduced = centered.slice(s![.., 0..n_components]).to_owned();
        Ok(reduced)
    }
    
    fn scale_features(&self, data: &Array2<f64>) -> Result<Array2<f64>> {
        // Simple feature scaling to [0, 1] range
        self.normalize_data(data, &NormalizationMethod::Minmax)
    }
    
    fn apply_temporal_smoothing(&self, data: &Array2<f64>, alpha: f64) -> Result<Array2<f64>> {
        // Apply exponential smoothing to each feature
        let mut smoothed = data.clone();
        
        for j in 0..data.ncols() {
            for i in 1..data.nrows() {
                smoothed[(i, j)] = alpha * data[(i, j)] + (1.0 - alpha) * smoothed[(i - 1, j)];
            }
        }
        
        Ok(smoothed)
    }
    
    fn apply_spectral_analysis(&self, data: &Array2<f64>) -> Result<Array2<f64>> {
        // Placeholder spectral analysis - in practice would use FFT
        Ok(data.clone())
    }
}

impl DistanceCalculator {
    /// Calculate distance between two S-entropy coordinates
    pub fn calculate_distance(&self, coord1: &SEntropyCoordinate, coord2: &SEntropyCoordinate) -> f64 {
        match self.metric {
            DistanceMetric::Euclidean => {
                let dk = self.weights.knowledge * (coord1.knowledge - coord2.knowledge).powi(2);
                let dt = self.weights.time * (coord1.time - coord2.time).powi(2);
                let de = self.weights.entropy * (coord1.entropy - coord2.entropy).powi(2);
                (dk + dt + de).sqrt()
            },
            DistanceMetric::Manhattan => {
                let dk = self.weights.knowledge * (coord1.knowledge - coord2.knowledge).abs();
                let dt = self.weights.time * (coord1.time - coord2.time).abs();
                let de = self.weights.entropy * (coord1.entropy - coord2.entropy).abs();
                dk + dt + de
            },
            DistanceMetric::Cosine => {
                // Cosine distance = 1 - cosine similarity
                let dot_product = coord1.knowledge * coord2.knowledge + 
                                coord1.time * coord2.time + 
                                coord1.entropy * coord2.entropy;
                let norm1 = coord1.magnitude();
                let norm2 = coord2.magnitude();
                
                if norm1 > 0.0 && norm2 > 0.0 {
                    1.0 - (dot_product / (norm1 * norm2))
                } else {
                    0.0
                }
            }
        }
    }
}

impl std::fmt::Display for Modality {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Visual => write!(f, "visual"),
            Self::Audio => write!(f, "audio"),
            Self::Semantic => write!(f, "semantic"),
            Self::Genomic => write!(f, "genomic"),
            Self::Sensor => write!(f, "sensor"),
            Self::TimeSeries => write!(f, "timeseries"),
            Self::Graph => write!(f, "graph"),
            Self::Generic => write!(f, "generic"),
        }
    }
}

impl std::fmt::Display for NormalizationMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Standard => write!(f, "standard"),
            Self::Minmax => write!(f, "minmax"),
            Self::Robust => write!(f, "robust"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SEntropyConfig;
    use ndarray::Array2;

    #[test]
    fn test_coordinate_creation() {
        let coord = SEntropyCoordinate::new(1.0, 0.5, 2.0, Modality::Visual);
        assert_eq!(coord.knowledge, 1.0);
        assert_eq!(coord.time, 0.5);
        assert_eq!(coord.entropy, 2.0);
        assert_eq!(coord.modality, Modality::Visual);
    }

    #[test]
    fn test_coordinate_array_conversion() {
        let coord = SEntropyCoordinate::new(1.0, 0.5, 2.0, Modality::Audio);
        let array = coord.to_array();
        assert_eq!(array.len(), 3);
        assert_eq!(array[0], 1.0);
        assert_eq!(array[1], 0.5);
        assert_eq!(array[2], 2.0);

        let coord_from_array = SEntropyCoordinate::from_array(&array, Modality::Audio).unwrap();
        assert_eq!(coord_from_array.knowledge, coord.knowledge);
        assert_eq!(coord_from_array.time, coord.time);
        assert_eq!(coord_from_array.entropy, coord.entropy);
    }

    #[test]
    fn test_coordinate_magnitude() {
        let coord = SEntropyCoordinate::new(3.0, 4.0, 0.0, Modality::Generic);
        assert_eq!(coord.magnitude(), 5.0);
    }

    #[test]
    fn test_coordinate_normalization() {
        let mut coord = SEntropyCoordinate::new(3.0, 4.0, 0.0, Modality::Generic);
        coord.normalize();
        assert!((coord.magnitude() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_coordinate_space_creation() {
        let config = SEntropyConfig::default();
        let coord_space = CoordinateSpace::new(&config);
        assert!(coord_space.is_ok());
    }

    #[test]
    fn test_coordinate_bounds_validation() {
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

    #[test]
    fn test_modality_display() {
        assert_eq!(Modality::Visual.to_string(), "visual");
        assert_eq!(Modality::Audio.to_string(), "audio");
        assert_eq!(Modality::Semantic.to_string(), "semantic");
    }

    #[test]
    fn test_coordinate_transform_empty_data() {
        let config = SEntropyConfig::default();
        let mut coord_space = CoordinateSpace::new(&config).unwrap();
        
        let empty_data = Array2::zeros((0, 10));
        let result = coord_space.transform(&empty_data, Modality::Generic);
        assert!(result.is_err());
    }
}
