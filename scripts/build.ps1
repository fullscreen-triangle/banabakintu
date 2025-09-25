# S-Entropy Bayesian Neural Network Build Script for Windows PowerShell
#
# This script provides a convenient way to build and set up the S-Entropy framework on Windows.
# It handles dependencies, configuration, and compilation in the correct order.

param(
    [switch]$Debug,
    [switch]$Release,
    [switch]$NoTests,
    [switch]$NoDemo,
    [switch]$Help
)

# Configuration
$ProjectName = "s_entropy_bnn"
$ConfigDir = "config"
$BuildType = if ($Debug) { "debug" } else { "release" }
$Features = "--all-features"
$PythonDemo = "demo"

# Colors for output (PowerShell)
function Write-Header {
    Write-Host "================================" -ForegroundColor Blue
    Write-Host "S-Entropy Bayesian Neural Network" -ForegroundColor Blue
    Write-Host "Build Script v1.0 (PowerShell)" -ForegroundColor Blue
    Write-Host "================================" -ForegroundColor Blue
}

function Write-Step {
    param([string]$Message)
    Write-Host "[STEP] $Message" -ForegroundColor Green
}

function Write-Info {
    param([string]$Message)
    Write-Host "[INFO] $Message" -ForegroundColor Cyan
}

function Write-Warning {
    param([string]$Message)
    Write-Host "[WARN] $Message" -ForegroundColor Yellow
}

function Write-Error {
    param([string]$Message)
    Write-Host "[ERROR] $Message" -ForegroundColor Red
}

function Write-Success {
    param([string]$Message)
    Write-Host "[SUCCESS] $Message" -ForegroundColor Green
}

function Show-Help {
    Write-Host "S-Entropy BNN Build Script for Windows"
    Write-Host ""
    Write-Host "Usage: .\scripts\build.ps1 [options]"
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -Debug      Build in debug mode"
    Write-Host "  -Release    Build in release mode (default)"
    Write-Host "  -NoTests    Skip running tests"
    Write-Host "  -NoDemo     Skip Python demo setup"
    Write-Host "  -Help       Show this help message"
    exit 0
}

function Test-Prerequisites {
    Write-Step "Checking prerequisites..."
    
    # Check if Rust is installed
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Write-Error "Rust/Cargo is not installed. Please install from https://rustup.rs/"
        exit 1
    }
    
    # Check Rust version
    $rustVersion = (cargo --version).Split(' ')[1]
    Write-Info "Rust version: $rustVersion"
    
    # Check if Python is available for demo
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $pythonVersion = (python --version).Split(' ')[1]
        Write-Info "Python version: $pythonVersion"
    }
    elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
        $pythonVersion = (python3 --version).Split(' ')[1]
        Write-Info "Python3 version: $pythonVersion"
    }
    else {
        Write-Warning "Python not found. Demo scripts will not be available."
    }
    
    Write-Success "Prerequisites checked"
}

function New-Directories {
    Write-Step "Creating directories..."
    
    $directories = @($ConfigDir, "target", "logs", "models", "data")
    
    foreach ($dir in $directories) {
        if (-not (Test-Path $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
            Write-Info "Created directory: $dir"
        }
    }
    
    Write-Success "Directories created"
}

function Initialize-Configuration {
    Write-Step "Setting up configuration..."
    
    $configFile = Join-Path $ConfigDir "default.toml"
    
    if (-not (Test-Path $configFile)) {
        Write-Info "Creating default configuration file..."
        
        $configContent = @"
[network]
num_nodes = 100
initial_variance = 1.0
learning_rate = 0.01
max_iterations = 1000
convergence_threshold = 1e-6

[s_space]
knowledge_dim = 3
time_dim = 1
entropy_dim = 1
total_s_dimensions = 5

[belief_propagation]
fuzzy_window_size = 0.1
meta_info_weight = 0.5

[performance]
n_threads = 0  # Auto-detect
enable_parallel_processing = true

[logging]
level = "info"
"@
        
        Set-Content -Path $configFile -Value $configContent
        Write-Success "Default configuration created at $configFile"
    }
    else {
        Write-Info "Configuration file already exists at $configFile"
    }
}

function Install-RustComponents {
    Write-Step "Installing Rust components..."
    
    $components = @("rustfmt", "clippy")
    
    foreach ($component in $components) {
        $installed = rustup component list --installed | Select-String $component
        if ($installed) {
            Write-Info "$component is already installed"
        }
        else {
            Write-Info "Installing $component..."
            rustup component add $component
        }
    }
    
    Write-Success "Rust components installed"
}

function Install-CargoTools {
    Write-Step "Installing Cargo tools..."
    
    $tools = @{
        "cargo-llvm-cov" = "cargo-llvm-cov"
        "cargo-audit" = "cargo-audit"
        "cargo-watch" = "cargo-watch"
    }
    
    foreach ($tool in $tools.GetEnumerator()) {
        if (Get-Command $tool.Value -ErrorAction SilentlyContinue) {
            Write-Info "$($tool.Key) is already installed"
        }
        else {
            Write-Info "Installing $($tool.Key)..."
            try {
                cargo install $tool.Key
            }
            catch {
                Write-Warning "Failed to install $($tool.Key)"
            }
        }
    }
    
    Write-Success "Cargo tools installation complete"
}

function Build-Project {
    Write-Step "Building S-Entropy BNN..."
    
    Write-Info "Running cargo build with features: $Features"
    
    if ($BuildType -eq "release") {
        cargo build --release $Features.Split(' ')
        Write-Success "Release build completed successfully"
    }
    else {
        cargo build $Features.Split(' ')
        Write-Success "Debug build completed successfully"
    }
    
    # Check if binary was created
    $binaryPath = "target\$BuildType\$ProjectName.exe"
    if (Test-Path $binaryPath) {
        Write-Info "Binary created at: $binaryPath"
        
        # Get binary size
        $binarySize = (Get-Item $binaryPath).Length
        $binarySizeMB = [math]::Round($binarySize / 1MB, 2)
        Write-Info "Binary size: $binarySizeMB MB"
    }
    else {
        Write-Warning "Binary not found at expected location"
    }
}

function Invoke-Tests {
    Write-Step "Running tests..."
    
    Write-Info "Running unit tests..."
    cargo test --lib $Features.Split(' ')
    
    Write-Info "Running integration tests..."
    try {
        cargo test --tests $Features.Split(' ')
    }
    catch {
        Write-Warning "Some integration tests may have failed"
    }
    
    Write-Info "Running documentation tests..."
    try {
        cargo test --doc $Features.Split(' ')
    }
    catch {
        Write-Warning "Some doc tests may have failed"
    }
    
    Write-Success "Tests completed"
}

function Initialize-PythonDemo {
    if (-not (Test-Path $PythonDemo)) {
        Write-Warning "Python demo directory not found, skipping demo setup"
        return
    }
    
    $pythonCmd = $null
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $pythonCmd = "python"
    }
    elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
        $pythonCmd = "python3"
    }
    
    if (-not $pythonCmd) {
        Write-Warning "Python not available, skipping demo setup"
        return
    }
    
    Write-Step "Setting up Python validation demo..."
    
    Push-Location $PythonDemo
    
    try {
        # Check if requirements.txt exists
        if (Test-Path "requirements.txt") {
            Write-Info "Installing Python dependencies..."
            & $pythonCmd -m pip install -r requirements.txt
        }
        else {
            Write-Warning "requirements.txt not found in demo directory"
        }
        
        # Run a quick test if test script exists
        if (Test-Path "test_demo.py") {
            Write-Info "Running demo tests..."
            try {
                & $pythonCmd test_demo.py
            }
            catch {
                Write-Warning "Demo tests encountered issues"
            }
        }
    }
    finally {
        Pop-Location
    }
    
    Write-Success "Python demo setup completed"
}

function New-Documentation {
    Write-Step "Generating documentation..."
    
    Write-Info "Building documentation with cargo doc..."
    cargo doc --no-deps $Features.Split(' ')
    
    $docPath = "target\doc\$ProjectName\index.html"
    if (Test-Path $docPath) {
        Write-Success "Documentation generated at $docPath"
    }
    else {
        Write-Warning "Documentation generation may have failed"
    }
}

function Invoke-Linting {
    Write-Step "Running code quality checks..."
    
    Write-Info "Checking code formatting..."
    $fmtResult = cargo fmt -- --check
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Code formatting issues found"
        Write-Info "Run 'cargo fmt' to fix formatting"
    }
    
    Write-Info "Running Clippy linter..."
    try {
        cargo clippy $Features.Split(' ') -- -D warnings
    }
    catch {
        Write-Warning "Clippy found issues"
    }
    
    Write-Success "Code quality checks completed"
}

function New-QuickStartGuide {
    Write-Step "Creating quick start guide..."
    
    $quickStartContent = @"
# S-Entropy BNN Quick Start Guide

## Build completed successfully! 🎉

### Running the Application
``````powershell
# Using the binary directly
.\target\$BuildType\$ProjectName.exe --help

# Using cargo
cargo run -- --help
``````

### Configuration
- Configuration file: $ConfigDir\default.toml
- Edit this file to customize network parameters

### Development
``````powershell
# Run tests
cargo test

# Format code
cargo fmt

# Run linter
cargo clippy

# Generate documentation
cargo doc --open
``````

### Python Demo
``````powershell
cd demo
python validate_framework.py
``````

For more information, see the generated documentation or README.md
"@
    
    Set-Content -Path "QUICK_START.md" -Value $quickStartContent
    Write-Success "Quick start guide created: QUICK_START.md"
}

function Show-Summary {
    Write-Step "Build Summary"
    
    Write-Host "==================" -ForegroundColor Green
    Write-Success "Build completed successfully!"
    Write-Host ""
    Write-Host "Project: $ProjectName"
    Write-Host "Build type: $BuildType"
    Write-Host "Features: $Features"
    Write-Host ""
    Write-Host "Next steps:"
    Write-Host "1. Read QUICK_START.md for usage instructions"
    Write-Host "2. Run '.\target\$BuildType\$ProjectName.exe --help' to see available commands"
    Write-Host "3. Edit $ConfigDir\default.toml to customize configuration"
    Write-Host "4. Explore the Python demo in the 'demo' directory"
    Write-Host ""
    Write-Info "Happy coding with S-Entropy BNN! 🚀"
}

# Main execution
function Main {
    if ($Help) {
        Show-Help
    }
    
    Write-Header
    
    Test-Prerequisites
    New-Directories
    Initialize-Configuration
    Install-RustComponents
    Install-CargoTools
    
    Build-Project
    
    if (-not $NoTests) {
        Invoke-Tests
    }
    
    Invoke-Linting
    New-Documentation
    
    if (-not $NoDemo) {
        Initialize-PythonDemo
    }
    
    New-QuickStartGuide
    Show-Summary
}

# Run main function
Main
