import os
import struct
import sys

import numpy as np
import torch

# Add the src directory to Python path to import model classes
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from quantize_static import QuantizedMNISTModel


def get_static_qua_dir():
    """Get the static quantization directory path"""
    return os.path.join("result", "static_qua")


def load_quantized_model(model_path="./result/static_qua/mnist_model_static_int8.pth"):
    """Load static quantized model"""
    device = torch.device("cpu")

    # Load the model with the proper class definition
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.eval()
    return model, device


def extract_quantized_parameters(model):
    """Extract all quantized parameters from the model"""
    parameters = {}

    for name, module in model.named_modules():
        if isinstance(module, torch.ao.nn.quantized.Linear):
            # Extract quantized weights
            weight = module.weight()
            bias = module.bias()

            parameters[f"{name}.weight"] = {
                "data": weight.int_repr()
                .numpy()
                .flatten(),  # Get INT8 values as 1D array
                "scale": module.scale,
                "zero_point": module.zero_point,
                "shape": weight.shape,
                "qscheme": weight.qscheme(),
            }

            if bias is not None:
                parameters[f"{name}.bias"] = {
                    "data": bias.detach().numpy().flatten(),
                    "shape": bias.shape,
                }

        elif isinstance(module, torch.ao.nn.quantized.modules.Quantize):
            parameters["input_quant"] = {
                "scale": module.scale.item(),
                "zero_point": module.zero_point.item(),
            }

    return parameters


def export_parameters_to_binary(parameters, output_dir="./result/static_qua/binary"):
    """Export model parameters to binary files"""
    os.makedirs(output_dir, exist_ok=True)

    # Export parameter info
    with open(os.path.join(output_dir, "model_info.txt"), "w") as f:
        f.write("MNIST Quantized Model Parameters\n")
        f.write("=" * 40 + "\n\n")

        for name, param in parameters.items():
            if "weight" in name:
                f.write(f"{name}:\n")
                f.write(f"  Shape: {param['shape']}\n")
                f.write(f"  Scale: {param['scale']}\n")
                f.write(f"  Zero Point: {param['zero_point']}\n")
                f.write(f"  Quantization Scheme: {param['qscheme']}\n")
                f.write(f"  Data Type: INT8\n\n")
            elif "bias" in name:
                f.write(f"{name}:\n")
                f.write(f"  Shape: {param['shape']}\n")
                f.write(f"  Data Type: FP32\n\n")
            elif "input_quant" in name:
                f.write(f"{name}:\n")
                f.write(f"  Scale: {param['scale']}\n")
                f.write(f"  Zero Point: {param['zero_point']}\n\n")

    # Export weights as binary files
    for name, param in parameters.items():
        if "weight" in name:
            # Export INT8 weights
            filename = os.path.join(output_dir, f"{name}.bin")
            with open(filename, "wb") as f:
                # Write shape information (rows, cols)
                f.write(struct.pack("II", param["shape"][0], param["shape"][1]))
                # Write scale and zero point
                f.write(struct.pack("fi", param["scale"], param["zero_point"]))
                # Write INT8 data
                param["data"].tofile(f)
            print(f"Exported {name}: {param['shape']} INT8 values")

        elif "bias" in name:
            # Export FP32 bias
            filename = os.path.join(output_dir, f"{name}.bin")
            with open(filename, "wb") as f:
                # Write shape information
                f.write(struct.pack("I", param["shape"][0]))
                # Write FP32 data
                param["data"].astype(np.float32).tofile(f)
            print(f"Exported {name}: {param['shape']} FP32 values")

    # Export quantization parameters
    if "input_quant" in parameters:
        filename = os.path.join(output_dir, "input_quantization.bin")
        with open(filename, "wb") as f:
            f.write(
                struct.pack(
                    "fi",
                    parameters["input_quant"]["scale"],
                    parameters["input_quant"]["zero_point"],
                )
            )
        print(f"Exported input quantization parameters")

    return output_dir


def export_parameters_as_single_binary(
    parameters, output_dir="./result/static_qua/binary"
):
    """Export all parameters as a single binary file with header"""
    os.makedirs(output_dir, exist_ok=True)

    filename = os.path.join(output_dir, "mnist_model_complete.bin")

    with open(filename, "wb") as f:
        # Write header: magic number and version
        f.write(struct.pack("II", 0x4D4E4953, 1))  # "MNIS" magic number, version 1

        # Write number of layers
        layer_count = sum(1 for name in parameters.keys() if "weight" in name)
        f.write(struct.pack("I", layer_count))

        # Write input quantization parameters
        if "input_quant" in parameters:
            f.write(
                struct.pack(
                    "fi",
                    parameters["input_quant"]["scale"],
                    parameters["input_quant"]["zero_point"],
                )
            )
        else:
            f.write(struct.pack("fi", 1.0, 0))  # Default values

        # Write each layer
        for name, param in parameters.items():
            if "weight" in name:
                # Write layer header: name length + name
                layer_name = name.replace(".weight", "").encode("utf-8")
                f.write(struct.pack("I", len(layer_name)))
                f.write(layer_name)

                # Write weight dimensions
                rows, cols = param["shape"]
                f.write(struct.pack("II", rows, cols))

                # Write quantization parameters
                f.write(struct.pack("fi", param["scale"], param["zero_point"]))

                # Write INT8 weights
                param["data"].tofile(f)

                # Write bias if exists
                bias_name = name.replace("weight", "bias")
                if bias_name in parameters:
                    bias_data = parameters[bias_name]["data"].astype(np.float32)
                    bias_data.tofile(f)
                else:
                    # Write zeros if no bias
                    zeros = np.zeros(rows, dtype=np.float32)
                    zeros.tofile(f)

    print(f"Exported complete model to: {filename}")
    return filename


def export_for_c_implementation(parameters, output_dir="./result/static_qua/c_export"):
    """Export parameters optimized for C/C++ implementation"""
    os.makedirs(output_dir, exist_ok=True)

    # Export as C header file
    header_file = os.path.join(output_dir, "mnist_model.h")
    with open(header_file, "w") as f:
        f.write("#ifndef MNIST_MODEL_H\n")
        f.write("#define MNIST_MODEL_H\n\n")
        f.write("#include <stdint.h>\n\n")

        # Model information
        f.write("// MNIST Quantized Model Parameters\n")
        f.write("// Generated from PyTorch static quantization\n\n")

        # Input quantization
        if "input_quant" in parameters:
            f.write(f"#define INPUT_SCALE {parameters['input_quant']['scale']}f\n")
            f.write(
                f"#define INPUT_ZERO_POINT {parameters['input_quant']['zero_point']}\n\n"
            )

        # Layer dimensions
        layer_info = {}
        for name, param in parameters.items():
            if "weight" in name:
                layer_name = name.replace(".weight", "")
                rows, cols = param["shape"]
                layer_info[layer_name] = (
                    rows,
                    cols,
                    param["scale"],
                    param["zero_point"],
                )

                f.write(f"// {layer_name}\n")
                f.write(f"#define {layer_name.upper()}_ROWS {rows}\n")
                f.write(f"#define {layer_name.upper()}_COLS {cols}\n")
                f.write(f"#define {layer_name.upper()}_SCALE {param['scale']}f\n")
                f.write(
                    f"#define {layer_name.upper()}_ZERO_POINT {param['zero_point']}\n\n"
                )

        f.write("// External declarations for model parameters\n")
        for name in parameters.keys():
            if "weight" in name:
                layer_name = name.replace(".weight", "")
                f.write(
                    f"extern const int8_t {layer_name}_weights[{layer_info[layer_name][0]}][{layer_info[layer_name][1]}];\n"
                )
            elif "bias" in name:
                layer_name = name.replace(".bias", "")
                f.write(
                    f"extern const float {layer_name}_bias[{layer_info[layer_name][0]}];\n"
                )

        f.write("\n#endif // MNIST_MODEL_H\n")

    # Export as C source file
    source_file = os.path.join(output_dir, "mnist_model.c")
    with open(source_file, "w") as f:
        f.write('#include "mnist_model.h"\n\n')
        f.write("// MNIST Quantized Model Parameters\n\n")

        # Export weights as C arrays
        for name, param in parameters.items():
            if "weight" in name:
                layer_name = name.replace(".weight", "")
                rows, cols = param["shape"]

                f.write(f"// {layer_name} weights ({rows}x{cols} INT8)\n")
                f.write(f"const int8_t {layer_name}_weights[{rows}][{cols}] = {{\n")

                # Write weights in row-major order
                for i in range(rows):
                    f.write("    {")
                    for j in range(cols):
                        f.write(f"{param['data'][i * cols + j]}")
                        if j < cols - 1:
                            f.write(", ")
                    f.write("}")
                    if i < rows - 1:
                        f.write(",")
                    f.write("\n")
                f.write("};\n\n")

            elif "bias" in name:
                layer_name = name.replace(".bias", "")
                bias_data = param["data"]

                f.write(f"// {layer_name} bias ({len(bias_data)} FP32)\n")
                f.write(f"const float {layer_name}_bias[{len(bias_data)}] = {{\n    ")

                # Write bias values
                for i, val in enumerate(bias_data):
                    f.write(f"{val:.6f}f")
                    if i < len(bias_data) - 1:
                        f.write(", ")
                    if (i + 1) % 4 == 0 and i < len(bias_data) - 1:
                        f.write("\n    ")
                f.write("\n};\n\n")

    print(f"Exported C implementation files to: {output_dir}")
    return output_dir


def verify_binary_export(output_dir):
    """Verify that binary files can be read back correctly"""
    print("\nVerifying binary export...")

    # Verify individual binary files
    for filename in os.listdir(output_dir):
        if filename.endswith(".bin") and not filename.startswith(
            "mnist_model_complete"
        ):
            filepath = os.path.join(output_dir, filename)
            file_size = os.path.getsize(filepath)
            print(f"  {filename}: {file_size} bytes")

    # Verify complete model binary
    complete_path = os.path.join(output_dir, "mnist_model_complete.bin")
    if os.path.exists(complete_path):
        file_size = os.path.getsize(complete_path)
        print(f"  Complete model: {file_size} bytes")

        # Read and verify header
        with open(complete_path, "rb") as f:
            magic, version = struct.unpack("II", f.read(8))
            layer_count = struct.unpack("I", f.read(4))[0]
            print(f"  Magic: 0x{magic:08X}, Version: {version}, Layers: {layer_count}")


def main():
    """Main function to export quantized model parameters"""
    print("MNIST Quantized Model Binary Export")
    print("=" * 50)

    try:
        # Load quantized model
        print("Loading static quantized model...")
        model, device = load_quantized_model()

        # Extract parameters
        print("Extracting quantized parameters...")
        parameters = extract_quantized_parameters(model)

        print(f"Extracted {len(parameters)} parameter groups:")
        for name in parameters.keys():
            if "weight" in name:
                print(f"  {name}: {parameters[name]['shape']} INT8")
            elif "bias" in name:
                print(f"  {name}: {parameters[name]['shape']} FP32")

        # Export to multiple binary files
        print("\nExporting to individual binary files...")
        binary_dir = export_parameters_to_binary(parameters)

        # Export as single binary file
        print("\nExporting as single binary file...")
        export_parameters_as_single_binary(parameters, binary_dir)

        # Export for C implementation
        print("\nExporting for C/C++ implementation...")
        c_export_dir = export_for_c_implementation(parameters)

        # Verify exports
        print("\n" + "=" * 50)
        print("EXPORT SUMMARY")
        print("=" * 50)
        verify_binary_export(binary_dir)
        verify_binary_export(c_export_dir)

        print(f"\n✅ All exports completed successfully!")
        print(f"📁 Binary files: {binary_dir}")
        print(f"📁 C implementation: {c_export_dir}")
        print(f"📄 Model info: {os.path.join(binary_dir, 'model_info.txt')}")

    except FileNotFoundError:
        print("❌ Error: Static quantized model not found.")
        print("Please run 'just quantize-static' first to generate the model.")
    except Exception as e:
        print(f"❌ Error during export: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
