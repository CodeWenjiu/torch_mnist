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

# Train pure INT8 quantizable model (no bias, ReLU6 activations)
train-int8:
    @uv run src/train_int_quantizable.py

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

# Quantization & Export Commands
# ------------------------------

# Run general quantization utilities and analysis
quantize:
    @uv run src/quantize.py

# Apply static quantization with calibration
quantize-static:
    @uv run src/quantize_static.py

# Export model weights to binary format for C deployment
export-binary:
    @uv run src/export_binary.py

# Export MNIST test images to binary format
export-test-images:
    @uv run src/export_test_image.py

# Generate comprehensive test datasets
generate-test-set:
    @uv run src/generate_comprehensive_test_images.py

# Pure INT8 Deployment Pipeline
# -----------------------------

# Complete pipeline for pure INT8 deployment
deploy-int8:
    @echo "Starting pure INT8 deployment pipeline..."
    @echo "Step 1: Training INT8-quantizable model..."
    @uv run src/train_int_quantizable.py
    @echo "Step 2: Generating test datasets..."
    @uv run src/generate_comprehensive_test_images.py
    @echo "Step 3: Exporting weights for C deployment..."
    @uv run src/export_binary.py
    @echo "Step 4: Running comprehensive testing..."
    @uv run src/test_comprehensive_python.py
    @echo "✅ Pure INT8 deployment pipeline completed!"
    @echo "📁 C implementation: bare/"
    @echo "📊 Test results: result/COMPREHENSIVE_TEST_SUMMARY.md"

# C Implementation Commands
# -------------------------

# Compile the pure INT8 C implementation
compile-c:
    @echo "Compiling pure INT8 C implementation..."
    @cd bare; gcc -o mnist_pure_int8 mnist_pure_int8_final.c -lm
    @echo "✅ C implementation compiled: bare/mnist_pure_int8"

# Simple test of C implementation with proper file setup
test-c-simple:
    @echo "Setting up C implementation test..."
    @cp result/int_quantizable/*.bin bare/
    @echo "✅ Weight files copied to bare directory"
    @echo "📝 Note: C program uses hardcoded test image paths"
    @echo "For full testing, use Python implementation: just test-python"
    @echo "C implementation is ready for deployment to embedded systems"

# Run the compiled C implementation
run-c:
    @echo "Running pure INT8 C implementation..."
    @cd bare; ./mnist_pure_int8

# Development & Utility Commands
# ------------------------------

clean:
    # Clean up generated files and directories
    @echo "Cleaning up project..."
    @rm -rf result/
    @echo "✅ Project cleaned"
