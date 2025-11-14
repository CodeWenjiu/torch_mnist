import json
from pathlib import Path

import numpy as np
import torch


def extract_quantized_parameters(
    model_path="./result/static_qua/mnist_model_static_int8.pth",
):
    """
    Extract quantized model parameters for embedded system deployment
    Handles PyTorch dynamic quantization

    Returns:
        Dictionary containing weights and biases for all layers
    """
    print("Loading quantized model...")

    try:
        # Load the quantized model
        model = torch.load(model_path, map_location="cpu", weights_only=False)
        model.eval()

        parameters = {}

        # Extract parameters from each quantized linear layer
        for name, module in model.named_modules():
            if hasattr(module, "weight") and callable(module.weight):
                print(f"\nExtracting parameters from {name}:")

                # Get quantized weight tensor
                weight_tensor = module.weight()

                # Get quantization parameters from weight tensor
                weight_scale = weight_tensor.q_scale()
                weight_zero_point = weight_tensor.q_zero_point()

                # Get INT8 representation
                weight_int8 = weight_tensor.int_iter().numpy()

                # Get bias (if exists)
                bias_tensor = None
                if hasattr(module, "bias") and callable(module.bias):
                    bias_tensor = module.bias()
                    bias_fp32 = bias_tensor.detach().numpy()

                    # Quantize bias to int32
                    # Bias scale = weight_scale * input_scale (assuming input scale is 1 for simplicity)
                    # For better accuracy, we can use int32 bias with higher precision
                    bias_scale = weight_scale  # Simplified: using weight scale for bias quantization
                    bias_int32 = np.round(bias_fp32 / bias_scale).astype(np.int32)
                else:
                    bias_fp32 = None
                    bias_int32 = None

                # Get layer dimensions
                if len(weight_int8.shape) == 2:
                    output_features, input_features = weight_int8.shape
                else:
                    # Try to get from module attributes
                    input_features = getattr(
                        module, "in_features", weight_int8.shape[1]
                    )
                    output_features = getattr(
                        module, "out_features", weight_int8.shape[0]
                    )

                # Store parameters
                layer_params = {
                    "weight_int8": weight_int8.tolist(),
                    "weight_scale": float(weight_scale),
                    "weight_zero_point": int(weight_zero_point),
                    "bias_fp32": bias_fp32.tolist() if bias_fp32 is not None else None,
                    "bias_int32": bias_int32.tolist()
                    if bias_int32 is not None
                    else None,
                    "bias_scale": float(bias_scale) if bias_fp32 is not None else None,
                    "input_features": input_features,
                    "output_features": output_features,
                }

                parameters[name] = layer_params

                # Print layer info
                print(f"  Input features: {input_features}")
                print(f"  Output features: {output_features}")
                print(f"  Weight shape: {weight_int8.shape}")
                print(f"  Weight scale: {weight_scale:.6f}")
                print(f"  Weight zero point: {weight_zero_point}")
                if bias_fp32 is not None:
                    print(f"  Bias shape: {bias_fp32.shape}")
                    print(
                        f"  Bias range: [{bias_fp32.min():.6f}, {bias_fp32.max():.6f}]"
                    )
                    print(
                        f"  Bias int32 range: [{bias_int32.min()}, {bias_int32.max()}]"
                    )
                    print(f"  Bias scale: {bias_scale:.6f}")
                print(
                    f"  Weight range (int8): [{weight_int8.min()}, {weight_int8.max()}]"
                )

        return parameters

    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback

        traceback.print_exc()
        return None


def save_parameters_for_embedded(parameters, output_dir="./result"):
    """
    Save parameters in formats suitable for embedded systems
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Save as JSON for easy inspection
    json_path = output_dir / "quantized_parameters.json"
    with open(json_path, "w") as f:
        json.dump(parameters, f, indent=2)
    print(f"\nParameters saved to: {json_path}")

    # Save as binary files for embedded system
    for layer_name, params in parameters.items():
        # Save weights as binary file
        weights_path = output_dir / f"{layer_name}_weights.bin"
        weights_array = np.array(params["weight_int8"], dtype=np.int8)
        weights_array.tofile(weights_path)
        print(
            f"  {layer_name} weights saved to: {weights_path} ({weights_array.shape})"
        )

        # Save bias if exists
        if params["bias_fp32"] is not None:
            # Save FP32 bias
            bias_fp32_path = output_dir / f"{layer_name}_bias_fp32.bin"
            bias_fp32_array = np.array(params["bias_fp32"], dtype=np.float32)
            bias_fp32_array.tofile(bias_fp32_path)
            print(
                f"  {layer_name} fp32 bias saved to: {bias_fp32_path} ({bias_fp32_array.shape})"
            )

            # Save INT32 bias
            bias_int32_path = output_dir / f"{layer_name}_bias_int32.bin"
            bias_int32_array = np.array(params["bias_int32"], dtype=np.int32)
            bias_int32_array.tofile(bias_int32_path)
            print(
                f"  {layer_name} int32 bias saved to: {bias_int32_path} ({bias_int32_array.shape})"
            )

        # Save quantization parameters
        quant_path = output_dir / f"{layer_name}_quant_params.json"
        quant_params = {
            "scale": params["weight_scale"],
            "zero_point": params["weight_zero_point"],
            "bias_scale": params["bias_scale"],
            "input_features": params["input_features"],
            "output_features": params["output_features"],
        }
        with open(quant_path, "w") as f:
            json.dump(quant_params, f, indent=2)
        print(f"  {layer_name} quantization params saved to: {quant_path}")


def generate_c_header_file(parameters, output_dir="./result"):
    """
    Generate C header file with model parameters for embedded systems
    """
    output_dir = Path(output_dir)

    header_content = """/*
 * MNIST Quantized Model Parameters
 * Auto-generated from PyTorch model
 *
 * Usage in embedded systems:
 * 1. Include this header file
 * 2. Use the pre-defined arrays and parameters
 * 3. Implement quantization/dequantization as needed
 */

#ifndef MNIST_MODEL_PARAMS_H
#define MNIST_MODEL_PARAMS_H

#include <stdint.h>

// Quantization parameters
#define QMIN -128
#define QMAX 127

"""

    # Add layer definitions
    for layer_name, params in parameters.items():
        layer_var = layer_name.replace(".", "_")

        header_content += f"// {layer_name}\n"
        header_content += (
            f"#define {layer_var.upper()}_INPUT_FEATURES {params['input_features']}\n"
        )
        header_content += (
            f"#define {layer_var.upper()}_OUTPUT_FEATURES {params['output_features']}\n"
        )
        header_content += (
            f"#define {layer_var.upper()}_WEIGHT_SCALE {params['weight_scale']:.10f}f\n"
        )
        header_content += f"#define {layer_var.upper()}_WEIGHT_ZERO_POINT {params['weight_zero_point']}\n"

        # Add weight array declaration
        weights_flat = params["weight_int8"]
        weights_str = ", ".join(map(str, weights_flat))
        header_content += f"static const int8_t {layer_var}_weights[{len(weights_flat)}] = {{\n    {weights_str}\n}};\n"

        # Add bias array declaration if exists
        if params["bias_fp32"] is not None:
            # Add FP32 bias array
            bias_flat = params["bias_fp32"]
            bias_str = ", ".join([f"{b:.10f}f" for b in bias_flat])
            header_content += f"static const float {layer_var}_bias_fp32[{len(bias_flat)}] = {{\n    {bias_str}\n}};\n"

            # Add INT32 bias array
            bias_int32_flat = params["bias_int32"]
            bias_int32_str = ", ".join(map(str, bias_int32_flat))
            header_content += f"static const int32_t {layer_var}_bias_int32[{len(bias_int32_flat)}] = {{\n    {bias_int32_str}\n}};\n"

            # Add bias scale
            header_content += (
                f"#define {layer_var.upper()}_BIAS_SCALE {params['bias_scale']:.10f}f\n"
            )

        header_content += "\n"

    # Add utility functions
    header_content += """
// Quantization/Dequantization utilities
static inline float dequantize_weight(int8_t q_weight, float scale, int32_t zero_point) {
    return ((float)q_weight - (float)zero_point) * scale;
}

static inline int8_t quantize_activation(float activation, float scale, int32_t zero_point) {
    int32_t q = (int32_t)round(activation / scale + zero_point);
    if (q < QMIN) q = QMIN;
    if (q > QMAX) q = QMAX;
    return (int8_t)q;
}

// Matrix multiplication with quantization
static inline void quantized_matmul(
    const int8_t* weights,
    const float* bias,
    const int8_t* input,
    float* output,
    int input_features,
    int output_features,
    float weight_scale,
    int32_t weight_zero_point,
    float input_scale,
    int32_t input_zero_point
) {
    for (int i = 0; i < output_features; i++) {
        float sum = 0.0f;
        for (int j = 0; j < input_features; j++) {
            float w = dequantize_weight(weights[i * input_features + j], weight_scale, weight_zero_point);
            float x = dequantize_weight(input[j], input_scale, input_zero_point);
            sum += w * x;
        }
        if (bias != NULL) {
            sum += bias[i];
        }
        output[i] = sum;
    }
}

"""

    header_content += "#endif // MNIST_MODEL_PARAMS_H\n"

    header_path = output_dir / "mnist_model_params.h"
    with open(header_path, "w") as f:
        f.write(header_content)

    print(f"C header file saved to: {header_path}")


def main():
    """Main function to extract and save model parameters"""
    print("=" * 60)
    print("MNIST Quantized Model Parameter Extraction")
    print("=" * 60)

    # Extract parameters
    parameters = extract_quantized_parameters()

    if parameters is None:
        print(
            "Failed to extract parameters. Please check if the quantized model exists."
        )
        return

    print(f"\nExtracted parameters for {len(parameters)} layers:")
    for layer_name in parameters.keys():
        print(f"  - {layer_name}")

    # Save parameters in various formats
    print("\nSaving parameters for embedded deployment...")
    save_parameters_for_embedded(parameters)

    # Generate C header file
    print("\nGenerating C header file...")
    generate_c_header_file(parameters)

    print("\n" + "=" * 60)
    print("Parameter extraction completed successfully!")
    print("=" * 60)
    print("\nFiles generated:")
    print("  - quantized_parameters.json: Complete parameter dump")
    print("  - *_weights.bin: Binary weight files (INT8)")
    print("  - *_bias_fp32.bin: Binary bias files (FP32)")
    print("  - *_bias_int32.bin: Binary bias files (INT32)")
    print("  - *_quant_params.json: Quantization parameters")
    print("  - mnist_model_params.h: C header file for embedded systems")
    print("\nYou can now use these files in your embedded system!")


if __name__ == "__main__":
    main()
