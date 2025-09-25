#!/bin/bash
# S-Entropy Bayesian Neural Network Build Script
#
# This script provides a convenient way to build and set up the S-Entropy framework.
# It handles dependencies, configuration, and compilation in the correct order.

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
PROJECT_NAME="s_entropy_bnn"
CONFIG_DIR="config"
BUILD_TYPE="release"
FEATURES="--all-features"
PYTHON_DEMO="demo"

# Functions
print_header() {
    echo -e "${BLUE}================================"
    echo "S-Entropy Bayesian Neural Network"
    echo "Build Script v1.0"
    echo -e "================================${NC}"
}

print_step() {
    echo -e "${GREEN}[STEP]${NC} $1"
}

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

check_prerequisites() {
    print_step "Checking prerequisites..."
    
    # Check if Rust is installed
    if ! command -v cargo &> /dev/null; then
        print_error "Rust/Cargo is not installed. Please install from https://rustup.rs/"
        exit 1
    fi
    
    # Check Rust version
    local rust_version=$(rustc --version | cut -d' ' -f2)
    print_info "Rust version: $rust_version"
    
    # Check if Python is available for demo
    if command -v python3 &> /dev/null; then
        local python_version=$(python3 --version | cut -d' ' -f2)
        print_info "Python version: $python_version"
    else
        print_warning "Python3 not found. Demo scripts will not be available."
    fi
    
    # Check if make is available
    if command -v make &> /dev/null; then
        print_info "Make is available for build automation"
    else
        print_warning "Make not found. Using cargo commands directly."
    fi
    
    print_success "Prerequisites checked"
}

create_directories() {
    print_step "Creating directories..."
    
    directories=("$CONFIG_DIR" "target" "logs" "models" "data")
    
    for dir in "${directories[@]}"; do
        if [ ! -d "$dir" ]; then
            mkdir -p "$dir"
            print_info "Created directory: $dir"
        fi
    done
    
    print_success "Directories created"
}

setup_configuration() {
    print_step "Setting up configuration..."
    
    local config_file="$CONFIG_DIR/default.toml"
    
    if [ ! -f "$config_file" ]; then
        print_info "Creating default configuration file..."
        
        # Create a basic default configuration
        cat > "$config_file" << EOF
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
EOF
        
        print_success "Default configuration created at $config_file"
    else
        print_info "Configuration file already exists at $config_file"
    fi
}

install_rust_components() {
    print_step "Installing Rust components..."
    
    components=("rustfmt" "clippy")
    
    for component in "${components[@]}"; do
        if rustup component list --installed | grep -q "$component"; then
            print_info "$component is already installed"
        else
            print_info "Installing $component..."
            rustup component add "$component"
        fi
    done
    
    print_success "Rust components installed"
}

install_cargo_tools() {
    print_step "Installing Cargo tools..."
    
    tools=(
        "cargo-llvm-cov:cargo-llvm-cov"
        "cargo-audit:cargo-audit"
        "cargo-watch:cargo-watch"
    )
    
    for tool_spec in "${tools[@]}"; do
        IFS=':' read -ra TOOL <<< "$tool_spec"
        tool_name="${TOOL[0]}"
        tool_binary="${TOOL[1]}"
        
        if command -v "$tool_binary" &> /dev/null; then
            print_info "$tool_name is already installed"
        else
            print_info "Installing $tool_name..."
            cargo install "$tool_name" || print_warning "Failed to install $tool_name"
        fi
    done
    
    print_success "Cargo tools installation complete"
}

build_project() {
    print_step "Building S-Entropy BNN..."
    
    print_info "Running cargo build with features: $FEATURES"
    
    if [ "$BUILD_TYPE" = "release" ]; then
        cargo build --release $FEATURES
        print_success "Release build completed successfully"
    else
        cargo build $FEATURES
        print_success "Debug build completed successfully"
    fi
    
    # Check if binary was created
    local binary_path="target/$BUILD_TYPE/$PROJECT_NAME"
    if [ -f "$binary_path" ]; then
        print_info "Binary created at: $binary_path"
        
        # Get binary size
        local binary_size=$(du -h "$binary_path" | cut -f1)
        print_info "Binary size: $binary_size"
    else
        print_warning "Binary not found at expected location"
    fi
}

run_tests() {
    print_step "Running tests..."
    
    print_info "Running unit tests..."
    cargo test --lib $FEATURES
    
    print_info "Running integration tests..."
    cargo test --tests $FEATURES || print_warning "Some integration tests may have failed"
    
    print_info "Running documentation tests..."
    cargo test --doc $FEATURES || print_warning "Some doc tests may have failed"
    
    print_success "Tests completed"
}

setup_python_demo() {
    if [ ! -d "$PYTHON_DEMO" ]; then
        print_warning "Python demo directory not found, skipping demo setup"
        return
    fi
    
    if ! command -v python3 &> /dev/null; then
        print_warning "Python3 not available, skipping demo setup"
        return
    fi
    
    print_step "Setting up Python validation demo..."
    
    cd "$PYTHON_DEMO"
    
    # Check if requirements.txt exists
    if [ -f "requirements.txt" ]; then
        print_info "Installing Python dependencies..."
        python3 -m pip install -r requirements.txt || print_warning "Failed to install some Python dependencies"
    else
        print_warning "requirements.txt not found in demo directory"
    fi
    
    # Run a quick test if test script exists
    if [ -f "test_demo.py" ]; then
        print_info "Running demo tests..."
        python3 test_demo.py || print_warning "Demo tests encountered issues"
    fi
    
    cd ..
    print_success "Python demo setup completed"
}

generate_documentation() {
    print_step "Generating documentation..."
    
    print_info "Building documentation with cargo doc..."
    cargo doc --no-deps $FEATURES
    
    local doc_path="target/doc/$PROJECT_NAME/index.html"
    if [ -f "$doc_path" ]; then
        print_success "Documentation generated at $doc_path"
    else
        print_warning "Documentation generation may have failed"
    fi
}

run_linting() {
    print_step "Running code quality checks..."
    
    print_info "Checking code formatting..."
    cargo fmt -- --check || {
        print_warning "Code formatting issues found"
        print_info "Run 'cargo fmt' to fix formatting"
    }
    
    print_info "Running Clippy linter..."
    cargo clippy $FEATURES -- -D warnings || print_warning "Clippy found issues"
    
    print_success "Code quality checks completed"
}

create_quick_start_guide() {
    print_step "Creating quick start guide..."
    
    cat > "QUICK_START.md" << EOF
# S-Entropy BNN Quick Start Guide

## Build completed successfully! 🎉

### Running the Application
\`\`\`bash
# Using the binary directly
./target/$BUILD_TYPE/$PROJECT_NAME --help

# Using cargo
cargo run -- --help
\`\`\`

### Configuration
- Configuration file: $CONFIG_DIR/default.toml
- Edit this file to customize network parameters

### Development
\`\`\`bash
# Run tests
cargo test

# Format code
cargo fmt

# Run linter
cargo clippy

# Generate documentation
cargo doc --open
\`\`\`

### Using the Makefile (if available)
\`\`\`bash
# Build project
make build

# Run tests
make test

# Generate documentation
make doc-open

# Run all checks
make check-all
\`\`\`

### Python Demo
\`\`\`bash
cd demo
python3 validate_framework.py
\`\`\`

For more information, see the generated documentation or README.md
EOF
    
    print_success "Quick start guide created: QUICK_START.md"
}

show_summary() {
    print_step "Build Summary"
    
    echo "=================="
    print_success "Build completed successfully!"
    echo ""
    echo "Project: $PROJECT_NAME"
    echo "Build type: $BUILD_TYPE"
    echo "Features: $FEATURES"
    echo ""
    echo "Next steps:"
    echo "1. Read QUICK_START.md for usage instructions"
    echo "2. Run './target/$BUILD_TYPE/$PROJECT_NAME --help' to see available commands"
    echo "3. Edit $CONFIG_DIR/default.toml to customize configuration"
    echo "4. Explore the Python demo in the 'demo' directory"
    echo ""
    print_info "Happy coding with S-Entropy BNN! 🚀"
}

# Parse command line arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --debug)
                BUILD_TYPE="debug"
                shift
                ;;
            --release)
                BUILD_TYPE="release"
                shift
                ;;
            --no-tests)
                SKIP_TESTS=true
                shift
                ;;
            --no-demo)
                SKIP_DEMO=true
                shift
                ;;
            --help|-h)
                echo "S-Entropy BNN Build Script"
                echo ""
                echo "Usage: $0 [options]"
                echo ""
                echo "Options:"
                echo "  --debug      Build in debug mode (default: release)"
                echo "  --release    Build in release mode"
                echo "  --no-tests   Skip running tests"
                echo "  --no-demo    Skip Python demo setup"
                echo "  --help, -h   Show this help message"
                exit 0
                ;;
            *)
                print_error "Unknown option: $1"
                print_info "Use --help for usage information"
                exit 1
                ;;
        esac
    done
}

# Main execution
main() {
    parse_args "$@"
    
    print_header
    
    check_prerequisites
    create_directories
    setup_configuration
    install_rust_components
    install_cargo_tools
    
    build_project
    
    if [ "$SKIP_TESTS" != true ]; then
        run_tests
    fi
    
    run_linting
    generate_documentation
    
    if [ "$SKIP_DEMO" != true ]; then
        setup_python_demo
    fi
    
    create_quick_start_guide
    show_summary
}

# Run main function with all arguments
main "$@"
