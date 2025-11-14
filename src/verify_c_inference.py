import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


class QuantizedMNISTModel(nn.Module):
    """Quantized version of MNIST model for static quantization"""

    def __init__(self):
        super(QuantizedMNISTModel, self).__init__()
        self.quant = torch.quantization.QuantStub()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        x = x.view(-1, 784)  # Flatten the image
        x = self.quant(x)  # Quantize input
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        x = self.dequant(x)  # Dequantize output
        return x


def load_quantized_model(model_path="./result/static_qua/mnist_model_static_int8.pth"):
    """Load static quantized model"""
    device = torch.device("cpu")
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.eval()
    return model, device


def read_binary_image(filename):
    """Read binary image file exported by export_test_image.py"""
    with open(filename, "rb") as f:
        width = struct.unpack("I", f.read(4))[0]
        height = struct.unpack("I", f.read(4))[0]
        true_label = struct.unpack("B", f.read(1))[0]
        image_data = np.frombuffer(f.read(784), dtype=np.uint8)

    return image_data.reshape(28, 28), true_label


def preprocess_image_for_model(image_uint8):
    """Preprocess uint8 image for quantized model"""
    # Convert to float32 and normalize
    image_float = image_uint8.astype(np.float32) / 255.0
    # Apply MNIST normalization: (pixel - 0.1307) / 0.3081
    image_normalized = (image_float - 0.1307) / 0.3081
    # Convert to tensor
    image_tensor = (
        torch.tensor(image_normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    )
    return image_tensor


def extract_layer_outputs(model, image_tensor):
    """Extract outputs from each layer for debugging"""
    layer_outputs = {}

    # Register hooks to capture intermediate outputs
    def get_activation_hook(name):
        def hook(module, input, output):
            layer_outputs[name] = output.detach()

        return hook

    hooks = []
    for name, module in model.named_modules():
        if isinstance(
            module,
            (
                torch.ao.nn.quantized.Linear,
                torch.ao.nn.quantized.modules.Quantize,
                torch.ao.nn.quantized.modules.DeQuantize,
                nn.ReLU,
            ),
        ):
            hook = module.register_forward_hook(get_activation_hook(name))
            hooks.append(hook)

    # Run inference
    with torch.no_grad():
        final_output = model(image_tensor)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    return layer_outputs, final_output


def compare_with_c_implementation(model, device, image_path):
    """Compare Python model inference with expected C implementation"""
    print(f"\nComparing Python vs C for image: {os.path.basename(image_path)}")

    # Read image
    image_uint8, true_label = read_binary_image(image_path)
    image_tensor = preprocess_image_for_model(image_uint8)

    # Get layer outputs from Python model
    layer_outputs, final_output = extract_layer_outputs(model, image_tensor)

    # Get predictions
    probabilities = torch.nn.functional.softmax(final_output, dim=1)
    confidence, predicted = torch.max(probabilities, 1)
    predicted_digit = predicted.item()
    confidence_score = confidence.item()

    print(f"True label: {true_label}")
    print(f"Python predicted: {predicted_digit} (confidence: {confidence_score:.4f})")

    # Print layer outputs for debugging
    print("\nLayer outputs (first 5 values):")
    for layer_name, output in layer_outputs.items():
        if "quant" in layer_name or "dequant" in layer_name:
            continue  # Skip quantization layers for now
        if hasattr(output, "int_repr"):
            output_data = output.int_repr().numpy().flatten()
        else:
            output_data = output.numpy().flatten()
        print(f"  {layer_name}: {output_data[:5]}")

    # Print quantization parameters
    print("\nQuantization parameters:")
    for name, module in model.named_modules():
        if isinstance(module, torch.ao.nn.quantized.Linear):
            print(f"  {name}: scale={module.scale}, zero_point={module.zero_point}")
        elif isinstance(module, torch.ao.nn.quantized.modules.Quantize):
            print(f"  {name}: scale={module.scale}, zero_point={module.zero_point}")

    return predicted_digit == true_label, true_label, predicted_digit, confidence_score


def generate_c_debug_data(model, image_path, output_dir="./result/static_qua/debug"):
    """Generate debug data for C program verification"""
    os.makedirs(output_dir, exist_ok=True)

    # Read image
    image_uint8, true_label = read_binary_image(image_path)
    image_tensor = preprocess_image_for_model(image_uint8)

    # Get layer outputs
    layer_outputs, final_output = extract_layer_outputs(model, image_tensor)

    # Save input quantization data
    quantized_input = None
    for name, output in layer_outputs.items():
        if "quant" in name:
            quantized_input = output.int_repr().numpy().flatten()
            break

    if quantized_input is not None:
        # Save quantized input for C program
        input_path = os.path.join(output_dir, "quantized_input.bin")
        with open(input_path, "wb") as f:
            f.write(struct.pack("I", len(quantized_input)))
            quantized_input.astype(np.int8).tofile(f)
        print(f"Saved quantized input to: {input_path}")

    # Save expected outputs for each layer
    for layer_name, output in layer_outputs.items():
        if "quant" in layer_name or "dequant" in layer_name:
            continue

        if hasattr(output, "int_repr"):
            output_data = output.int_repr().numpy().flatten()
        else:
            output_data = output.numpy().flatten()

        output_path = os.path.join(output_dir, f"{layer_name}_output.bin")
        with open(output_path, "wb") as f:
            f.write(struct.pack("I", len(output_data)))
            if output.is_quantized:
                output_data.astype(np.int8).tofile(f)
            else:
                output_data.astype(np.float32).tofile(f)
        print(f"Saved {layer_name} output to: {output_path}")

    # Save final output
    final_output_data = final_output.numpy().flatten()
    final_path = os.path.join(output_dir, "final_output.bin")
    with open(final_path, "wb") as f:
        f.write(struct.pack("I", len(final_output_data)))
        final_output_data.astype(np.float32).tofile(f)
    print(f"Saved final output to: {final_path}")

    # Generate debug report
    report_path = os.path.join(output_dir, "debug_report.txt")
    with open(report_path, "w") as f:
        f.write("MNIST Model Debug Report\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Image: {os.path.basename(image_path)}\n")
        f.write(f"True label: {true_label}\n\n")

        f.write("Quantization Parameters:\n")
        for name, module in model.named_modules():
            if isinstance(module, torch.ao.nn.quantized.Linear):
                f.write(
                    f"  {name}: scale={module.scale}, zero_point={module.zero_point}\n"
                )
            elif isinstance(module, torch.ao.nn.quantized.modules.Quantize):
                f.write(
                    f"  {name}: scale={module.scale}, zero_point={module.zero_point}\n"
                )

        f.write("\nLayer Output Shapes:\n")
        for layer_name, output in layer_outputs.items():
            f.write(f"  {layer_name}: {output.shape}\n")

    print(f"Debug report saved to: {report_path}")


def main():
    """Main function to verify C program inference"""
    print("MNIST C Program Inference Verification")
    print("=" * 50)

    try:
        # Load quantized model
        print("Loading static quantized model...")
        model, device = load_quantized_model()
        print("Model loaded successfully!")

        # Test directory
        test_dir = "./result/static_qua/test_images"

        # Find test images
        image_files = []
        for filename in os.listdir(test_dir):
            if filename.endswith(".bin"):
                image_files.append(os.path.join(test_dir, filename))

        if not image_files:
            print("No test images found!")
            return

        print(f"Found {len(image_files)} test images")

        # Test each image
        results = []
        for image_file in image_files:
            is_correct, true_label, predicted, confidence = (
                compare_with_c_implementation(model, device, image_file)
            )
            results.append((is_correct, true_label, predicted, confidence))

            # Generate debug data for first image
            if image_file == image_files[0]:
                print("\nGenerating debug data for C program...")
                generate_c_debug_data(model, image_file)

        # Calculate accuracy
        correct_count = sum(1 for is_correct, _, _, _ in results if is_correct)
        accuracy = correct_count / len(results) * 100

        print(f"\n{'=' * 50}")
        print(f"SUMMARY")
        print(f"{'=' * 50}")
        print(f"Total images tested: {len(results)}")
        print(f"Correct predictions: {correct_count}")
        print(f"Python Model Accuracy: {accuracy:.2f}%")

        print(f"\nNext steps for C program debugging:")
        print("1. Compare quantized input values")
        print("2. Verify layer-by-layer outputs")
        print("3. Check quantization parameter usage")
        print("4. Validate matrix multiplication results")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure:")
        print("1. Static quantized model exists")
        print("2. Test images exist in ./result/static_qua/test_images/")
        print("3. Run 'python src/export_test_image.py' to generate test images")
    except Exception as e:
        print(f"Unexpected error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
