//! Error types and handling for the S-Entropy Bayesian Neural Network framework.
//!
//! This module provides comprehensive error handling for all components of the framework,
//! including detailed error messages and recovery strategies where possible.

use std::fmt;
use thiserror::Error;

/// Result type alias for S-Entropy operations
pub type Result<T> = std::result::Result<T, SEntropyError>;

/// Comprehensive error types for the S-Entropy framework
#[derive(Error, Debug, Clone)]
pub enum SEntropyError {
    /// Configuration-related errors
    #[error("Configuration error: {message}")]
    Config {
        /// Descriptive error message
        message: String,
        /// Optional source configuration field
        field: Option<String>,
    },

    /// Coordinate transformation and validation errors
    #[error("Coordinate error: {message}")]
    Coordinate {
        /// Error message
        message: String,
        /// Coordinate dimension that caused the error
        dimension: Option<usize>,
        /// Coordinate values when error occurred
        coordinates: Option<Vec<f64>>,
    },

    /// Tri-dimensional processing errors
    #[error("Processing error: {message}")]
    Processing {
        /// Error description
        message: String,
        /// Node ID if applicable
        node_id: Option<usize>,
        /// Processing dimension that failed
        dimension: Option<ProcessingDimension>,
    },

    /// Optimization and variance minimization errors
    #[error("Optimization error: {message}")]
    Optimization {
        /// Error message
        message: String,
        /// Current iteration when error occurred
        iteration: Option<usize>,
        /// Current variance value
        variance: Option<f64>,
    },

    /// Cross-modal integration errors
    #[error("Cross-modal integration error: {message}")]
    CrossModal {
        /// Error description
        message: String,
        /// Modalities involved in the error
        modalities: Vec<String>,
        /// Convergence distance if applicable
        convergence_distance: Option<f64>,
    },

    /// Bayesian inference errors
    #[error("Bayesian inference error: {message}")]
    BayesianInference {
        /// Error message
        message: String,
        /// Sampling method used
        sampling_method: Option<String>,
        /// Number of samples when error occurred
        n_samples: Option<usize>,
    },

    /// Meta-information extraction errors
    #[error("Meta-information error: {message}")]
    MetaInformation {
        /// Error description
        message: String,
        /// Pattern recognition stage
        stage: Option<String>,
        /// Compression ratio achieved before error
        compression_ratio: Option<f64>,
    },

    /// Mathematical computation errors
    #[error("Mathematical error: {message}")]
    Mathematical {
        /// Error message
        message: String,
        /// Operation that failed
        operation: Option<String>,
        /// Input values that caused the error
        inputs: Option<Vec<f64>>,
    },

    /// Data validation and format errors
    #[error("Data validation error: {message}")]
    DataValidation {
        /// Error description
        message: String,
        /// Expected data shape/format
        expected: Option<String>,
        /// Actual data shape/format received
        received: Option<String>,
    },

    /// I/O and serialization errors
    #[error("I/O error: {message}")]
    Io {
        /// Error message
        message: String,
        /// File path if applicable
        path: Option<String>,
    },

    /// Memory and resource errors
    #[error("Resource error: {message}")]
    Resource {
        /// Error description
        message: String,
        /// Resource type (memory, compute, etc.)
        resource_type: Option<String>,
        /// Requested amount
        requested: Option<u64>,
        /// Available amount
        available: Option<u64>,
    },

    /// Parallelization and concurrency errors
    #[error("Concurrency error: {message}")]
    Concurrency {
        /// Error message
        message: String,
        /// Thread/task ID if applicable
        thread_id: Option<String>,
    },

    /// Validation and testing errors
    #[error("Validation error: {message}")]
    Validation {
        /// Error description
        message: String,
        /// Validation metric that failed
        metric: Option<String>,
        /// Expected vs actual values
        expected_vs_actual: Option<(f64, f64)>,
    },

    /// External library integration errors
    #[error("External library error: {message}")]
    External {
        /// Error message
        message: String,
        /// Library name
        library: Option<String>,
        /// Original error if available
        source: Option<String>,
    },

    /// Generic internal errors
    #[error("Internal error: {message}")]
    Internal {
        /// Error message
        message: String,
        /// File where error occurred
        file: Option<&'static str>,
        /// Line number where error occurred
        line: Option<u32>,
    },
}

/// Processing dimensions for error context
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessingDimension {
    /// Knowledge dimension processing
    Knowledge,
    /// Time dimension processing
    Time,
    /// Entropy dimension processing
    Entropy,
}

impl fmt::Display for ProcessingDimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Knowledge => write!(f, "knowledge"),
            Self::Time => write!(f, "time"),
            Self::Entropy => write!(f, "entropy"),
        }
    }
}

impl SEntropyError {
    /// Create a new configuration error
    pub fn config<S: Into<String>>(message: S) -> Self {
        Self::Config {
            message: message.into(),
            field: None,
        }
    }

    /// Create a configuration error with field context
    pub fn config_field<S: Into<String>, F: Into<String>>(message: S, field: F) -> Self {
        Self::Config {
            message: message.into(),
            field: Some(field.into()),
        }
    }

    /// Create a coordinate error
    pub fn coordinate<S: Into<String>>(message: S) -> Self {
        Self::Coordinate {
            message: message.into(),
            dimension: None,
            coordinates: None,
        }
    }

    /// Create a coordinate error with dimension context
    pub fn coordinate_dimension<S: Into<String>>(message: S, dimension: usize) -> Self {
        Self::Coordinate {
            message: message.into(),
            dimension: Some(dimension),
            coordinates: None,
        }
    }

    /// Create a processing error
    pub fn processing<S: Into<String>>(message: S) -> Self {
        Self::Processing {
            message: message.into(),
            node_id: None,
            dimension: None,
        }
    }

    /// Create a processing error with node and dimension context
    pub fn processing_node<S: Into<String>>(
        message: S, 
        node_id: usize, 
        dimension: ProcessingDimension
    ) -> Self {
        Self::Processing {
            message: message.into(),
            node_id: Some(node_id),
            dimension: Some(dimension),
        }
    }

    /// Create an optimization error
    pub fn optimization<S: Into<String>>(message: S) -> Self {
        Self::Optimization {
            message: message.into(),
            iteration: None,
            variance: None,
        }
    }

    /// Create an optimization error with iteration context
    pub fn optimization_iter<S: Into<String>>(
        message: S, 
        iteration: usize, 
        variance: f64
    ) -> Self {
        Self::Optimization {
            message: message.into(),
            iteration: Some(iteration),
            variance: Some(variance),
        }
    }

    /// Create a cross-modal integration error
    pub fn cross_modal<S: Into<String>>(message: S, modalities: Vec<String>) -> Self {
        Self::CrossModal {
            message: message.into(),
            modalities,
            convergence_distance: None,
        }
    }

    /// Create a Bayesian inference error
    pub fn bayesian<S: Into<String>>(message: S) -> Self {
        Self::BayesianInference {
            message: message.into(),
            sampling_method: None,
            n_samples: None,
        }
    }

    /// Create a meta-information error
    pub fn meta_information<S: Into<String>>(message: S) -> Self {
        Self::MetaInformation {
            message: message.into(),
            stage: None,
            compression_ratio: None,
        }
    }

    /// Create a mathematical error
    pub fn mathematical<S: Into<String>>(message: S) -> Self {
        Self::Mathematical {
            message: message.into(),
            operation: None,
            inputs: None,
        }
    }

    /// Create a data validation error
    pub fn data_validation<S: Into<String>>(message: S) -> Self {
        Self::DataValidation {
            message: message.into(),
            expected: None,
            received: None,
        }
    }

    /// Create an I/O error
    pub fn io<S: Into<String>>(message: S) -> Self {
        Self::Io {
            message: message.into(),
            path: None,
        }
    }

    /// Create a resource error
    pub fn resource<S: Into<String>>(message: S) -> Self {
        Self::Resource {
            message: message.into(),
            resource_type: None,
            requested: None,
            available: None,
        }
    }

    /// Create an internal error with file/line context
    pub fn internal<S: Into<String>>(message: S, file: &'static str, line: u32) -> Self {
        Self::Internal {
            message: message.into(),
            file: Some(file),
            line: Some(line),
        }
    }

    /// Check if error is recoverable
    pub fn is_recoverable(&self) -> bool {
        match self {
            Self::Config { .. } | Self::DataValidation { .. } | Self::Io { .. } => false,
            Self::Mathematical { .. } | Self::Resource { .. } => false,
            Self::Internal { .. } => false,
            Self::Coordinate { .. } | Self::Processing { .. } => true,
            Self::Optimization { .. } | Self::CrossModal { .. } => true,
            Self::BayesianInference { .. } | Self::MetaInformation { .. } => true,
            Self::Concurrency { .. } | Self::Validation { .. } | Self::External { .. } => true,
        }
    }

    /// Get error severity level
    pub fn severity(&self) -> ErrorSeverity {
        match self {
            Self::Config { .. } | Self::DataValidation { .. } => ErrorSeverity::Critical,
            Self::Internal { .. } | Self::Resource { .. } => ErrorSeverity::Critical,
            Self::Mathematical { .. } | Self::Io { .. } => ErrorSeverity::High,
            Self::Processing { .. } | Self::Optimization { .. } => ErrorSeverity::Medium,
            Self::CrossModal { .. } | Self::BayesianInference { .. } => ErrorSeverity::Medium,
            Self::MetaInformation { .. } | Self::Validation { .. } => ErrorSeverity::Low,
            Self::Concurrency { .. } | Self::External { .. } => ErrorSeverity::Medium,
            Self::Coordinate { .. } => ErrorSeverity::Low,
        }
    }

    /// Get suggested recovery action
    pub fn recovery_suggestion(&self) -> Option<&'static str> {
        match self {
            Self::Coordinate { .. } => Some("Verify input data bounds and normalization"),
            Self::Processing { .. } => Some("Adjust node parameters or reduce complexity"),
            Self::Optimization { .. } => Some("Reduce learning rate or adjust convergence criteria"),
            Self::CrossModal { .. } => Some("Check modality compatibility and convergence thresholds"),
            Self::BayesianInference { .. } => Some("Increase sample count or adjust sampling parameters"),
            Self::MetaInformation { .. } => Some("Simplify pattern recognition or adjust compression targets"),
            Self::Validation { .. } => Some("Review validation metrics and expected ranges"),
            _ => None,
        }
    }
}

/// Error severity levels
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ErrorSeverity {
    /// Low severity - operation can continue with degraded performance
    Low,
    /// Medium severity - operation should be retried or adjusted
    Medium,
    /// High severity - operation cannot continue without intervention
    High,
    /// Critical severity - system state may be compromised
    Critical,
}

impl fmt::Display for ErrorSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Low => write!(f, "LOW"),
            Self::Medium => write!(f, "MEDIUM"),
            Self::High => write!(f, "HIGH"),
            Self::Critical => write!(f, "CRITICAL"),
        }
    }
}

/// Macro for creating internal errors with file/line context
#[macro_export]
macro_rules! internal_error {
    ($msg:expr) => {
        $crate::error::SEntropyError::internal($msg, file!(), line!())
    };
    ($fmt:expr, $($arg:tt)*) => {
        $crate::error::SEntropyError::internal(format!($fmt, $($arg)*), file!(), line!())
    };
}

/// Conversion from standard I/O errors
impl From<std::io::Error> for SEntropyError {
    fn from(error: std::io::Error) -> Self {
        Self::Io {
            message: error.to_string(),
            path: None,
        }
    }
}

/// Conversion from configuration errors
impl From<config::ConfigError> for SEntropyError {
    fn from(error: config::ConfigError) -> Self {
        Self::Config {
            message: error.to_string(),
            field: None,
        }
    }
}

/// Conversion from JSON serialization errors
impl From<serde_json::Error> for SEntropyError {
    fn from(error: serde_json::Error) -> Self {
        Self::External {
            message: error.to_string(),
            library: Some("serde_json".to_string()),
            source: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_creation() {
        let error = SEntropyError::coordinate("Invalid coordinate bounds");
        assert!(matches!(error, SEntropyError::Coordinate { .. }));
        assert!(error.is_recoverable());
        assert_eq!(error.severity(), ErrorSeverity::Low);
    }

    #[test]
    fn test_processing_dimension_display() {
        assert_eq!(ProcessingDimension::Knowledge.to_string(), "knowledge");
        assert_eq!(ProcessingDimension::Time.to_string(), "time");
        assert_eq!(ProcessingDimension::Entropy.to_string(), "entropy");
    }

    #[test]
    fn test_error_severity_ordering() {
        assert!(ErrorSeverity::Low < ErrorSeverity::Medium);
        assert!(ErrorSeverity::Medium < ErrorSeverity::High);
        assert!(ErrorSeverity::High < ErrorSeverity::Critical);
    }

    #[test]
    fn test_internal_error_macro() {
        let error = internal_error!("Test internal error");
        assert!(matches!(error, SEntropyError::Internal { .. }));
        assert!(!error.is_recoverable());
        assert_eq!(error.severity(), ErrorSeverity::Critical);
    }

    #[test]
    fn test_recovery_suggestions() {
        let coord_error = SEntropyError::coordinate("bounds error");
        assert!(coord_error.recovery_suggestion().is_some());
        
        let config_error = SEntropyError::config("invalid config");
        assert!(config_error.recovery_suggestion().is_none());
    }
}
