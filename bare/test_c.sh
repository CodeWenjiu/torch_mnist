#!/bin/bash

# MNIST Pure INT8 C Implementation Test Script
# This script tests the C implementation with proper file paths

echo "🧪 Testing MNIST Pure INT8 C Implementation"
echo "============================================"

# Change to bare directory
cd "$(dirname "$0")"

# Check if C executable exists
if [ ! -f "mnist_pure_int8" ]; then
    echo "❌ C executable not found. Compiling..."
    gcc -o mnist_pure_int8 mnist_pure_int8_final.c -lm
    if [ $? -ne 0 ]; then
        echo "❌ Compilation failed"
        exit 1
    fi
    echo "✅ Compilation successful"
fi

# Check if weight files exist
if [ ! -f "fc1_weight.bin" ] || [ ! -f "fc2_weight.bin" ] || [ ! -f "fc3_weight.bin" ]; then
    echo "❌ Weight files not found in bare directory"
    echo "Please copy weight files from result/int_quantizable/"
    exit 1
fi

# Copy test images to current directory for easier testing
echo "📁 Setting up test environment..."
mkdir -p test_images

# Copy a few test images for testing
if [ -d "../result/static_qua/test_images" ]; then
    cp ../result/static_qua/test_images/test_image_05142.bin test_images/
    cp ../result/static_qua/test_images/test_image_05733.bin test_images/
    cp ../result/static_qua/test_images/test_image_04003.bin test_images/
    echo "✅ Copied test images"
else
    echo "⚠️  Test images directory not found, using existing ones"
fi

# Run the C implementation
echo "🚀 Running pure INT8 inference..."
./mnist_pure_int8

echo ""
echo "🎉 C implementation test completed!"
