set shell := ["nu", "-c"]

# MNIST Project - Just Commands
# =============================
# This justfile provides commands for training, testing, and deploying
# MNIST handwritten digit recognition models with pure INT8 quantization.

# Default command
_default:
    @just --list

# Training Commands
# -----------------

# Train standard MNIST model with floating-point operations
train:
    @uv run src/train.py

# Quantization & Export Commands
# ------------------------------

# Generate comprehensive test datasets
generate-test-set:
    @uv run src/generate_comprehensive_test_images.py

# Testing Commands
# ----------------

# Test standard model performance
test:
    @uv run src/test_model.py

# Test Python model with C implementation comparison
test-python:
    @uv run src/test_python_model.py

# Run comprehensive testing across multiple datasets
test-comprehensive:
    @uv run src/test_comprehensive_python.py

# C Implementation Commands
# -------------------------

# Compile the pure INT8 C implementation
compile-c:
    @echo "Compiling pure INT8 C implementation..."
    @cd bare; gcc -o mnist_pure_int8 mnist_pure_int8_final.c -lm
    @echo "✅ C implementation compiled: bare/mnist_pure_int8"

# Run the compiled C implementation
run-c:
    @echo "Running pure INT8 C implementation..."
    @cd bare; ./mnist_pure_int8

# Run Rust example
run:
    @just mnist/run

# Rust Implementation Commands
# ----------------------------

# Run the pure INT8 Rust implementation
run-rust:
    @echo "Running pure INT8 Rust implementation..."
    @cd mnist; cargo run

# Build the Rust implementation
build-rust:
    @echo "Building Rust implementation..."
    @cd mnist; cargo build --release
    @echo "✅ Rust implementation built: mnist/target/release/mnist.exe"

# Development & Utility Commands
# ------------------------------

clean:
    # Clean up generated files and directories
    @echo "Cleaning up project..."
    @rm -rf result/
    @echo "✅ Project cleaned"
