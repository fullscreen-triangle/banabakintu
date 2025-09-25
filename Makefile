# S-Entropy Bayesian Neural Network Makefile
# 
# This Makefile provides convenient targets for building, testing, and managing
# the S-Entropy Bayesian Neural Network framework.

# Project configuration
PROJECT_NAME := s_entropy_bnn
CARGO := cargo
PYTHON := python3

# Build configuration
RELEASE_FLAGS := --release
DEBUG_FLAGS := 
FEATURES := --all-features
TARGET_DIR := target

# Documentation
DOCS_DIR := docs
DOCS_OUTPUT := $(TARGET_DIR)/doc

# Benchmarking
BENCH_DIR := benches
BENCH_OUTPUT := $(TARGET_DIR)/criterion

# Testing
TEST_FLAGS := --verbose
COVERAGE_DIR := $(TARGET_DIR)/coverage

# Default target
.PHONY: all
all: build

# Build targets
.PHONY: build
build: ## Build the project in debug mode
	@echo "Building S-Entropy BNN in debug mode..."
	$(CARGO) build $(DEBUG_FLAGS) $(FEATURES)

.PHONY: release
release: ## Build the project in release mode with optimizations
	@echo "Building S-Entropy BNN in release mode..."
	$(CARGO) build $(RELEASE_FLAGS) $(FEATURES)

.PHONY: install
install: release ## Install the binary to the system
	@echo "Installing S-Entropy BNN..."
	$(CARGO) install --path . $(FEATURES)

# Testing targets
.PHONY: test
test: ## Run all tests
	@echo "Running tests..."
	$(CARGO) test $(TEST_FLAGS) $(FEATURES)

.PHONY: test-release
test-release: ## Run tests in release mode
	@echo "Running tests in release mode..."
	$(CARGO) test $(RELEASE_FLAGS) $(TEST_FLAGS) $(FEATURES)

.PHONY: test-unit
test-unit: ## Run unit tests only
	@echo "Running unit tests..."
	$(CARGO) test --lib $(TEST_FLAGS) $(FEATURES)

.PHONY: test-integration
test-integration: ## Run integration tests only
	@echo "Running integration tests..."
	$(CARGO) test --test integration $(TEST_FLAGS) $(FEATURES)

.PHONY: test-doc
test-doc: ## Run documentation tests
	@echo "Running documentation tests..."
	$(CARGO) test --doc $(TEST_FLAGS) $(FEATURES)

# Coverage targets
.PHONY: coverage
coverage: ## Generate test coverage report
	@echo "Generating test coverage..."
	@command -v cargo-llvm-cov >/dev/null 2>&1 || { echo "Installing cargo-llvm-cov..."; cargo install cargo-llvm-cov; }
	$(CARGO) llvm-cov --html --output-dir $(COVERAGE_DIR)
	@echo "Coverage report generated at $(COVERAGE_DIR)/index.html"

.PHONY: coverage-open
coverage-open: coverage ## Generate and open coverage report
	@if command -v xdg-open >/dev/null 2>&1; then \
		xdg-open $(COVERAGE_DIR)/index.html; \
	elif command -v open >/dev/null 2>&1; then \
		open $(COVERAGE_DIR)/index.html; \
	else \
		echo "Coverage report available at $(COVERAGE_DIR)/index.html"; \
	fi

# Benchmarking targets
.PHONY: bench
bench: ## Run performance benchmarks
	@echo "Running performance benchmarks..."
	$(CARGO) bench $(FEATURES)

.PHONY: bench-baseline
bench-baseline: ## Save benchmark results as baseline
	@echo "Saving benchmark baseline..."
	$(CARGO) bench $(FEATURES) -- --save-baseline main

.PHONY: bench-compare
bench-compare: ## Compare benchmarks against baseline
	@echo "Comparing benchmarks against baseline..."
	$(CARGO) bench $(FEATURES) -- --baseline main

# Documentation targets
.PHONY: doc
doc: ## Generate documentation
	@echo "Generating documentation..."
	$(CARGO) doc --no-deps $(FEATURES)
	@echo "Documentation generated at $(DOCS_OUTPUT)/$(PROJECT_NAME)/index.html"

.PHONY: doc-open
doc-open: doc ## Generate and open documentation
	$(CARGO) doc --open --no-deps $(FEATURES)

.PHONY: doc-publish
doc-publish: doc ## Publish documentation to GitHub Pages
	@echo "Publishing documentation..."
	@if [ -d "$(DOCS_OUTPUT)" ]; then \
		echo "Copying documentation to docs/"; \
		cp -r $(DOCS_OUTPUT)/* $(DOCS_DIR)/; \
		echo "Documentation ready for publishing"; \
	else \
		echo "Documentation not found. Run 'make doc' first."; \
	fi

# Linting and formatting targets
.PHONY: fmt
fmt: ## Format the code
	@echo "Formatting code..."
	$(CARGO) fmt

.PHONY: fmt-check
fmt-check: ## Check code formatting
	@echo "Checking code formatting..."
	$(CARGO) fmt -- --check

.PHONY: clippy
clippy: ## Run Clippy linter
	@echo "Running Clippy linter..."
	$(CARGO) clippy $(FEATURES) -- -D warnings

.PHONY: clippy-fix
clippy-fix: ## Apply Clippy suggestions
	@echo "Applying Clippy fixes..."
	$(CARGO) clippy --fix $(FEATURES)

.PHONY: audit
audit: ## Check for security vulnerabilities
	@echo "Running security audit..."
	@command -v cargo-audit >/dev/null 2>&1 || { echo "Installing cargo-audit..."; cargo install cargo-audit; }
	$(CARGO) audit

# Python demo targets
.PHONY: demo
demo: ## Run Python validation demo
	@echo "Running Python validation demo..."
	cd demo && $(PYTHON) validate_framework.py

.PHONY: demo-install
demo-install: ## Install Python demo dependencies
	@echo "Installing Python demo dependencies..."
	cd demo && $(PYTHON) -m pip install -r requirements.txt

.PHONY: demo-test
demo-test: ## Run Python demo tests
	@echo "Running Python demo tests..."
	cd demo && $(PYTHON) test_demo.py

# Utility targets
.PHONY: clean
clean: ## Clean build artifacts
	@echo "Cleaning build artifacts..."
	$(CARGO) clean
	@if [ -d "$(COVERAGE_DIR)" ]; then rm -rf $(COVERAGE_DIR); fi
	@if [ -d "$(BENCH_OUTPUT)" ]; then rm -rf $(BENCH_OUTPUT); fi
	@echo "Clean complete"

.PHONY: clean-all
clean-all: clean ## Clean all generated files including config
	@echo "Cleaning all generated files..."
	@if [ -f "Cargo.lock" ]; then rm Cargo.lock; fi
	@find . -name "*.orig" -delete
	@find . -name "*.bk" -delete

.PHONY: deps
deps: ## Update dependencies
	@echo "Updating dependencies..."
	$(CARGO) update

.PHONY: check
check: ## Check that the project compiles
	@echo "Checking compilation..."
	$(CARGO) check $(FEATURES)

.PHONY: check-all
check-all: fmt-check clippy test ## Run all checks (format, lint, test)

# Development targets
.PHONY: dev-setup
dev-setup: ## Setup development environment
	@echo "Setting up development environment..."
	@command -v cargo-llvm-cov >/dev/null 2>&1 || cargo install cargo-llvm-cov
	@command -v cargo-audit >/dev/null 2>&1 || cargo install cargo-audit
	@command -v cargo-criterion >/dev/null 2>&1 || cargo install cargo-criterion
	rustup component add rustfmt clippy
	@echo "Development environment setup complete"

.PHONY: dev-watch
dev-watch: ## Watch for changes and rebuild
	@echo "Watching for changes..."
	@command -v cargo-watch >/dev/null 2>&1 || { echo "Installing cargo-watch..."; cargo install cargo-watch; }
	cargo-watch -x "check $(FEATURES)" -x "test $(FEATURES)"

.PHONY: examples
examples: ## Build and run examples
	@echo "Building examples..."
	$(CARGO) build --examples $(FEATURES)
	@echo "Running basic example..."
	$(CARGO) run --example basic $(FEATURES)

# Configuration targets
.PHONY: config-check
config-check: ## Validate configuration files
	@echo "Validating configuration..."
	@if [ -f "config/default.toml" ]; then \
		echo "✓ Default configuration found"; \
	else \
		echo "⚠ Default configuration missing"; \
		mkdir -p config; \
	fi

.PHONY: config-generate
config-generate: ## Generate default configuration
	@echo "Generating default configuration..."
	mkdir -p config
	$(CARGO) run --bin $(PROJECT_NAME) -- config generate --output config/default.toml

# Analysis targets
.PHONY: analyze
analyze: ## Run static analysis tools
	@echo "Running static analysis..."
	@command -v cargo-machete >/dev/null 2>&1 || cargo install cargo-machete
	@echo "Checking for unused dependencies..."
	cargo-machete
	@echo "Analysis complete"

.PHONY: profile
profile: ## Profile the application
	@echo "Profiling application..."
	@command -v cargo-profiler >/dev/null 2>&1 || cargo install cargo-profiler
	$(CARGO) profiler callgrind --bin $(PROJECT_NAME)

.PHONY: size
size: release ## Analyze binary size
	@echo "Analyzing binary size..."
	@command -v cargo-bloat >/dev/null 2>&1 || cargo install cargo-bloat
	$(CARGO) bloat --release --crates

# Continuous Integration targets
.PHONY: ci
ci: check-all coverage bench ## Run full CI pipeline
	@echo "Continuous Integration pipeline complete"

.PHONY: ci-quick
ci-quick: fmt-check clippy test ## Run quick CI checks
	@echo "Quick CI pipeline complete"

# Package targets
.PHONY: package
package: release ## Create distribution package
	@echo "Creating distribution package..."
	$(CARGO) package

.PHONY: publish-dry-run
publish-dry-run: package ## Dry run package publishing
	@echo "Dry run package publishing..."
	$(CARGO) publish --dry-run

# Information targets
.PHONY: info
info: ## Show project information
	@echo "S-Entropy Bayesian Neural Network Framework"
	@echo "==========================================="
	@echo "Project: $(PROJECT_NAME)"
	@echo "Cargo version: $(shell $(CARGO) --version)"
	@echo "Rust version: $(shell rustc --version)"
	@echo "Build directory: $(TARGET_DIR)"
	@echo ""
	@echo "Available targets:"
	@make help

.PHONY: help
help: ## Show this help message
	@echo "Available targets:"
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

# Default help target
.DEFAULT_GOAL := help

# Performance profiling with different tools
.PHONY: perf-cpu
perf-cpu: release ## Profile CPU usage
	@echo "Profiling CPU usage..."
	@command -v perf >/dev/null 2>&1 || { echo "perf not available"; exit 1; }
	perf record --call-graph=dwarf $(TARGET_DIR)/release/$(PROJECT_NAME) --help
	perf report

.PHONY: perf-memory
perf-memory: release ## Profile memory usage
	@echo "Profiling memory usage..."
	@command -v valgrind >/dev/null 2>&1 || { echo "valgrind not available"; exit 1; }
	valgrind --tool=massif $(TARGET_DIR)/release/$(PROJECT_NAME) --help

# Cross-compilation targets
.PHONY: cross-linux
cross-linux: ## Cross-compile for Linux
	@echo "Cross-compiling for Linux..."
	$(CARGO) build --target x86_64-unknown-linux-gnu $(RELEASE_FLAGS)

.PHONY: cross-windows
cross-windows: ## Cross-compile for Windows
	@echo "Cross-compiling for Windows..."
	$(CARGO) build --target x86_64-pc-windows-gnu $(RELEASE_FLAGS)

.PHONY: cross-macos
cross-macos: ## Cross-compile for macOS
	@echo "Cross-compiling for macOS..."
	$(CARGO) build --target x86_64-apple-darwin $(RELEASE_FLAGS)

# Export all variables to sub-make processes
.EXPORT_ALL_VARIABLES:
