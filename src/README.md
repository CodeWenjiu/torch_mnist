# MNIST Project - Source Code Directory

## 📁 File Structure Overview

This directory contains the essential Python scripts for the MNIST handwritten digit recognition project, specifically focused on training, testing, and quantization for pure INT8 deployment.

## 🎯 Core Scripts

### 1. Training Scripts

#### `train.py`
- **Purpose**: Standard MNIST model training with floating-point operations
- **Features**: 
  - Basic neural network training
  - Model evaluation and saving
  - Standard PyTorch workflow

#### `train_int_quantizable.py`
- **Purpose**: Training models specifically designed for pure INT8 quantization
- **Features**:
  - Symmetric quantization-friendly architecture
  - No bias terms to eliminate FP32 operations
  - ReLU6 activations for better quantization behavior
  - Quantization-aware training simulation

### 2. Testing Scripts

#### `test_model.py`
- **Purpose**: Basic model testing and evaluation
- **Features**:
  - Model accuracy testing
  - Performance benchmarking
  - Simple inference validation

#### `test_python_model.py`
- **Purpose**: Comprehensive Python model testing with comparison to C implementation
- **Features**:
  - Cross-dataset testing
  - Per-digit accuracy analysis
  - Python vs C implementation comparison

#### `test_comprehensive_python.py`
- **Purpose**: Extensive testing across multiple test datasets
- **Features**:
  - Testing on comprehensive, balanced, and static_qua datasets
  - Detailed per-digit performance analysis
  - Statistical significance evaluation

### 3. Quantization & Export Scripts

#### `quantize.py`
- **Purpose**: General quantization utilities and functions
- **Features**:
  - Quantization parameter calculation
  - Model quantization simulation
  - Weight distribution analysis

#### `quantize_static.py`
- **Purpose**: Static quantization implementation
- **Features**:
  - PyTorch static quantization
  - Model calibration
  - Quantized model evaluation

#### `export_binary.py`
- **Purpose**: Export model weights to binary format for C deployment
- **Features**:
  - INT8 weight quantization
  - Binary file generation with shape and scale information
  - C header file generation

#### `export_test_image.py`
- **Purpose**: Export MNIST test images to binary format
- **Features**:
  - Image normalization and conversion
  - Binary file format with dimensions and labels
  - Multiple image export capability

#### `generate_comprehensive_test_images.py`
- **Purpose**: Generate comprehensive test datasets
- **Features**:
  - Balanced test set generation (10 images per digit)
  - Comprehensive test set with diverse examples
  - Edge case inclusion (dark, light, high-contrast images)

## 🚀 Usage Workflow

### Standard Training & Testing
1. Train model: `python train.py`
2. Test model: `python test_model.py`

### Pure INT8 Deployment
1. Train quantizable model: `python train_int_quantizable.py`
2. Generate test images: `python generate_comprehensive_test_images.py`
3. Export weights: `python export_binary.py`
4. Comprehensive testing: `python test_comprehensive_python.py`

### Quantization Pipeline
1. Quantize model: `python quantize_static.py`
2. Analyze quantization: `python quantize.py`
3. Export for deployment: `python export_binary.py`

## 📊 Key Achievements

- **Pure INT8 Inference**: Successfully deployed MNIST model using only integer operations
- **Symmetric Quantization**: No zero points, simplified scaling
- **Cross-Platform Compatibility**: Suitable for embedded systems and microcontrollers
- **Comprehensive Testing**: Validated across 216+ test images with detailed analysis

## 🔧 Technical Features

- Fixed-point arithmetic using Q16 format
- Dynamic scaling for intermediate activations
- No floating-point dependencies in deployed C code
- 73.5% model size reduction (921KB → 244KB)

## 📚 Related Files

- **C Implementation**: Located in `result/int_quantizable/`
- **Test Images**: Located in `result/comprehensive_test_images/`, `result/balanced_test_images/`
- **Model Weights**: Located in `result/int_quantizable/`

---
*Project: MNIST Static Quantization C Deployment*
*Focus: Pure INT8 Neural Network Inference*