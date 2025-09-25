//! Build script for S-Entropy Bayesian Neural Networks
//!
//! This build script handles:
//! - Environment variable setup
//! - Configuration validation
//! - Feature flag processing
//! - Documentation generation
//! - Benchmark compilation

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=config/");
    println!("cargo:rerun-if-changed=src/");
    
    // Set build timestamp
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    println!("cargo:rustc-env=BUILD_TIMESTAMP={}", timestamp);
    
    // Set git commit hash if available
    if let Ok(output) = Command::new("git")
        .args(&["rev-parse", "--short", "HEAD"])
        .output() 
    {
        let git_hash = String::from_utf8_lossy(&output.stdout);
        println!("cargo:rustc-env=GIT_HASH={}", git_hash.trim());
    } else {
        println!("cargo:rustc-env=GIT_HASH=unknown");
    }
    
    // Set build profile
    let profile = env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    println!("cargo:rustc-env=BUILD_PROFILE={}", profile);
    
    // Validate configuration files exist
    validate_config_files();
    
    // Process feature flags
    process_feature_flags();
    
    // Setup platform-specific optimizations
    setup_platform_optimizations();
    
    // Generate build information
    generate_build_info();
    
    println!("cargo:rustc-link-lib=dylib=m"); // Link math library
    
    // Platform-specific linking
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=dylib=pthread");
    }
    
    if cfg!(target_os = "windows") {
        println!("cargo:rustc-link-lib=dylib=kernel32");
    }
    
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}

fn validate_config_files() {
    let config_dir = Path::new("config");
    if !config_dir.exists() {
        fs::create_dir_all(config_dir).expect("Failed to create config directory");
    }
    
    let default_config = config_dir.join("default.toml");
    if !default_config.exists() {
        println!("cargo:warning=Default configuration file not found at config/default.toml");
        println!("cargo:warning=A default configuration will be created at runtime");
    }
    
    // Validate that config directory is readable
    if let Err(e) = fs::read_dir(config_dir) {
        println!("cargo:warning=Cannot read config directory: {}", e);
    }
}

fn process_feature_flags() {
    // Process SIMD features
    if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
        if is_x86_feature_available("avx2") {
            println!("cargo:rustc-cfg=feature=\"avx2\"");
            println!("cargo:rustc-env=SIMD_LEVEL=AVX2");
        } else if is_x86_feature_available("sse4.1") {
            println!("cargo:rustc-cfg=feature=\"sse41\"");  
            println!("cargo:rustc-env=SIMD_LEVEL=SSE41");
        } else {
            println!("cargo:rustc-env=SIMD_LEVEL=NONE");
        }
    }
    
    // Process parallel processing features
    if cfg!(feature = "rayon") {
        println!("cargo:rustc-env=PARALLEL_PROCESSING=RAYON");
    } else {
        println!("cargo:rustc-env=PARALLEL_PROCESSING=SINGLE_THREADED");
    }
    
    // Process precision features
    if cfg!(feature = "f64") {
        println!("cargo:rustc-env=FLOAT_PRECISION=F64");
    } else {
        println!("cargo:rustc-env=FLOAT_PRECISION=F32");
    }
}

fn setup_platform_optimizations() {
    // Set CPU target features for optimization
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        // Enable native CPU optimizations for x86_64
        if env::var("RUSTFLAGS").is_err() {
            println!("cargo:rustc-env=RUSTFLAGS=-C target-cpu=native");
        }
    }
    
    // Set optimization flags based on profile
    let profile = env::var("PROFILE").unwrap_or_else(|_| "debug".to_string());
    match profile.as_str() {
        "release" => {
            // Maximum optimizations for release builds
            println!("cargo:rustc-env=OPT_LEVEL=3");
            println!("cargo:rustc-link-arg=-O3");
        },
        "bench" => {
            // Benchmark-specific optimizations
            println!("cargo:rustc-env=OPT_LEVEL=3");
            println!("cargo:rustc-cfg=feature=\"bench\"");
        },
        _ => {
            // Debug optimizations
            println!("cargo:rustc-env=OPT_LEVEL=0");
        }
    }
}

fn generate_build_info() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let dest_path = Path::new(&out_dir).join("build_info.rs");
    
    let build_info = format!(
        r#"
/// Build information generated at compile time
pub struct BuildInfo {{
    pub version: &'static str,
    pub build_timestamp: u64,
    pub git_hash: &'static str,
    pub profile: &'static str,
    pub target_arch: &'static str,
    pub target_os: &'static str,
    pub rustc_version: &'static str,
}}

impl BuildInfo {{
    pub const fn new() -> Self {{
        Self {{
            version: env!("CARGO_PKG_VERSION"),
            build_timestamp: {},
            git_hash: env!("GIT_HASH"),
            profile: env!("BUILD_PROFILE"),
            target_arch: env!("CARGO_CFG_TARGET_ARCH"),
            target_os: env!("CARGO_CFG_TARGET_OS"),
            rustc_version: env!("RUSTC_VERSION"),
        }}
    }}
    
    pub fn print_info(&self) {{
        println!("S-Entropy BNN v{{}} ({{}})", self.version, self.git_hash);
        println!("Built: {{}} ({{}} profile)", 
                 std::time::UNIX_EPOCH + std::time::Duration::from_secs(self.build_timestamp),
                 self.profile);
        println!("Target: {{}} on {{}}", self.target_arch, self.target_os);
        println!("Rust: {{}}", self.rustc_version);
    }}
}}

pub const BUILD_INFO: BuildInfo = BuildInfo::new();
"#,
        env::var("BUILD_TIMESTAMP").unwrap_or_else(|_| "0".to_string())
    );
    
    fs::write(&dest_path, build_info).expect("Failed to write build info");
    
    println!("cargo:rerun-if-changed={}", dest_path.display());
}

fn is_x86_feature_available(feature: &str) -> bool {
    // This is a simplified check - in a real implementation you might want to use
    // runtime feature detection or compile-time feature checking
    match feature {
        "avx2" => {
            // Check if AVX2 is available (simplified)
            cfg!(target_feature = "avx2")
        },
        "sse4.1" => {
            // Check if SSE 4.1 is available (simplified)  
            cfg!(target_feature = "sse4.1")
        },
        _ => false,
    }
}

// Additional build utilities

#[cfg(feature = "benchmarks")]
fn setup_benchmarks() {
    println!("cargo:rustc-cfg=feature=\"benchmarks\"");
    
    // Add benchmark-specific compiler flags
    println!("cargo:rustc-env=BENCHMARK_ENABLED=1");
    
    // Create benchmarks directory if it doesn't exist
    let bench_dir = Path::new("benches");
    if !bench_dir.exists() {
        fs::create_dir_all(bench_dir).expect("Failed to create benchmarks directory");
    }
}

#[cfg(feature = "gpu")]
fn setup_gpu_support() {
    println!("cargo:rustc-cfg=feature=\"gpu\"");
    
    // Check for CUDA availability
    if let Ok(_) = env::var("CUDA_PATH") {
        println!("cargo:rustc-cfg=feature=\"cuda\"");
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
    }
    
    // Check for OpenCL availability
    if Path::new("/usr/lib/libOpenCL.so").exists() || 
       Path::new("/opt/cuda/lib64/libOpenCL.so").exists() {
        println!("cargo:rustc-cfg=feature=\"opencl\"");
        println!("cargo:rustc-link-lib=dylib=OpenCL");
    }
}

#[cfg(feature = "python")]
fn setup_python_bindings() {
    println!("cargo:rustc-cfg=feature=\"python\"");
    
    // Setup Python binding compilation
    if let Ok(python_config) = Command::new("python3-config").arg("--cflags").output() {
        let cflags = String::from_utf8_lossy(&python_config.stdout);
        for flag in cflags.split_whitespace() {
            if flag.starts_with("-I") {
                println!("cargo:rustc-link-search=native={}", &flag[2..]);
            }
        }
    }
    
    if let Ok(python_libs) = Command::new("python3-config").arg("--libs").output() {
        let libs = String::from_utf8_lossy(&python_libs.stdout);
        for flag in libs.split_whitespace() {
            if flag.starts_with("-l") {
                println!("cargo:rustc-link-lib=dylib={}", &flag[2..]);
            }
        }
    }
}

#[cfg(feature = "docs")]
fn generate_documentation() {
    println!("cargo:rustc-cfg=feature=\"docs\"");
    
    // Generate additional documentation
    let docs_dir = Path::new("target/doc/extras");
    if !docs_dir.exists() {
        fs::create_dir_all(docs_dir).expect("Failed to create docs directory");
    }
    
    // Create architecture diagram information
    let arch_info = r#"
# S-Entropy Bayesian Neural Network Architecture

## Overview
The framework operates on tri-dimensional coordinate transformation theory,
replacing traditional gradient descent with thermodynamic variance minimization.

## Core Components
1. **Coordinate Transformation**: Input → S-entropy coordinates
2. **Tri-Dimensional Processing**: Knowledge × Time × Entropy processing
3. **Variance Minimization**: Thermodynamic equilibrium seeking
4. **Belief Propagation**: Meta-information guided inference
5. **Cross-Modal Integration**: Unified multi-modal processing

## Mathematical Foundation
S(Ω₁, Ω₂) = ∫₀^∞ ||Ψ_Ω₁(t) - Ψ_Ω₂(t)||_H dt

Where processing occurs in coordinate space:
S = S_knowledge × S_time × S_entropy
"#;
    
    let arch_path = docs_dir.join("architecture.md");
    fs::write(&arch_path, arch_info).expect("Failed to write architecture docs");
}
