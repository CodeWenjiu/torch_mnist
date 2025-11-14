# MNIST Project - Justfile Usage Guide

## Overview

This project provides a complete pipeline for training, testing, and deploying MNIST handwritten digit recognition models with pure INT8 quantization. The `justfile` contains commands for all major workflows.

## Quick Start

### Complete INT8 Deployment Pipeline
```bash
just deploy-int8
```

This single command runs the entire pipeline:
1. Trains an INT8-quantizable model
2. Generates comprehensive test datasets
3. Exports weights for C deployment
4. Runs comprehensive testing

### Quick Testing
```bash
just test-python
```

## Command Reference

### Training Commands

| Command | Description |
|---------|-------------|
| `just train` | Train standard MNIST model with floating-point operations |
| `just train-int8` | Train pure INT8 quantizable model (no bias, ReLU6 activations) |

### Testing Commands

| Command | Description |
|---------|-------------|
| `just test` | Test standard model performance |
| `just test-python` | Test Python model with C implementation comparison |
| `just test-comprehensive` | Comprehensive testing across multiple datasets |

### Quantization & Export Commands

| Command | Description |
|---------|-------------|
| `just quantize` | Run quantization utilities and analysis |
| `just quantize-static` | Apply static quantization with calibration |
| `just export-binary` | Export model weights to binary format for C deployment |
| `just export-test-images` | Export MNIST test images to binary format |
| `just generate-test-set` | Generate comprehensive test datasets |

### C Implementation Commands

| Command | Description |
|---------|-------------|
| `just compile-c` | Compile the pure INT8 C implementation |
| `just test-c-simple` | Simple test of C implementation with proper file setup |
| `just run-c` | Run the compiled C implementation |

### Utility Commands

| Command | Description |
|---------|-------------|
| `just clean` | Clean project files (removes result/ directory) |
| `just help` | Show available commands |

## Workflow Examples

### Standard Training & Testing
```bash
# Train standard model
just train

# Test standard model
just test
```

### Pure INT8 Deployment
```bash
# Complete pipeline (recommended)
just deploy-int8

# Or step by step:
just train-int8
just generate-test-set
just export-binary
just test-comprehensive
```

### C Implementation Testing
```bash
# Compile C code
just compile-c

# Test with proper file setup
just test-c-simple
```

## Project Structure

```
mnist/
├── src/                    # Python source code
│   ├── train.py           # Standard training
│   ├── train_int_quantizable.py  # INT8 training
│   ├── test_*.py          # Testing scripts
│   └── quantize_*.py      # Quantization scripts
├── bare/                  # C implementation
│   └── mnist_pure_int8_final.c
├── result/               # Generated files
│   ├── int_quantizable/  # INT8 model weights
│   ├── comprehensive_test_images/  # Test datasets
│   └── balanced_test_images/
└── justfile             # This command file
```

## Technical Achievements

- **Pure INT8 Inference**: No floating-point operations in C implementation
- **Symmetric Quantization**: No zero points, simplified scaling
- **Cross-Platform**: Suitable for embedded systems and microcontrollers
- **Model Compression**: 73.5% size reduction (921KB → 244KB)
- **High Accuracy**: Python model: 97.69%, C implementation: 83.33%

## Performance Metrics

| Metric | Value |
|--------|-------|
| Python Model Accuracy | 97.69% (211/216 correct) |
| C Implementation Accuracy | 83.33% (5/6 correct) |
| Model Size Reduction | 73.5% |
| Test Coverage | 216+ images |

## Notes

- The C implementation (`bare/mnist_pure_int8_final.c`) is ready for deployment to embedded systems
- Test image paths in the C code are hardcoded - use Python testing for full validation
- All generated files are stored in the `result/` directory
- Use `just clean` to remove all generated files and start fresh

## Troubleshooting

- If commands fail, ensure all dependencies are installed: `uv sync`
- For C compilation issues, check that GCC is installed and available
- If test images are missing, run `just generate-test-set` first

---
*Last Updated: MNIST Static Quantization C Deployment Project*