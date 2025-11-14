import numpy as np
import torch
import torch.nn as nn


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


def debug_quantized_operations(model, test_input):
    """Debug the actual operations happening in quantized model"""
    print("=== DEBUGGING QUANTIZED MODEL OPERATIONS ===")
    print(f"Input shape: {test_input.shape}")
    print(f"Input dtype: {test_input.dtype}")
    print(f"Input range: [{test_input.min():.4f}, {test_input.max():.4f}]")

    # Register hooks to capture intermediate values
    intermediate_values = {}

    def get_hook(name):
        def hook(module, input, output):
            intermediate_values[name] = {
                "input": input[0].detach() if input else None,
                "output": output.detach(),
                "module_type": type(module).__name__,
            }

            # Check if output is quantized and access properties correctly
            if hasattr(output, "is_quantized") and output.is_quantized:
                # Use the correct method to get scale and zero_point
                intermediate_values[name]["q_scale"] = output.q_scale()
                intermediate_values[name]["q_zero_point"] = output.q_zero_point()
                intermediate_values[name]["int_repr"] = output.int_repr()

        return hook

    hooks = []
    for name, module in model.named_modules():
        hook = module.register_forward_hook(get_hook(name))
        hooks.append(hook)

    # Run inference
    with torch.no_grad():
        final_output = model(test_input)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    # Analyze each layer
    for name, data in intermediate_values.items():
        print(f"\n--- {name} ({data['module_type']}) ---")

        if data["input"] is not None:
            input_tensor = data["input"]
            print(f"  Input shape: {input_tensor.shape}")
            print(f"  Input dtype: {input_tensor.dtype}")
            if hasattr(input_tensor, "is_quantized") and input_tensor.is_quantized:
                print(f"  Input scale: {input_tensor.q_scale():.6f}")
                print(f"  Input zero_point: {input_tensor.q_zero_point()}")
                print(
                    f"  Input int range: [{input_tensor.int_repr().min()}, {input_tensor.int_repr().max()}]"
                )
            else:
                print(
                    f"  Input range: [{input_tensor.min():.6f}, {input_tensor.max():.6f}]"
                )

        output_tensor = data["output"]
        print(f"  Output shape: {output_tensor.shape}")
        print(f"  Output dtype: {output_tensor.dtype}")

        if hasattr(output_tensor, "is_quantized") and output_tensor.is_quantized:
            print(f"  Output scale: {output_tensor.q_scale():.6f}")
            print(f"  Output zero_point: {output_tensor.q_zero_point()}")
            int_repr = output_tensor.int_repr()
            print(f"  Output int range: [{int_repr.min()}, {int_repr.max()}]")
            print(f"  Output int values (first 5): {int_repr.flatten()[:5].tolist()}")
        else:
            print(
                f"  Output range: [{output_tensor.min():.6f}, {output_tensor.max():.6f}]"
            )
            print(f"  Output values (first 5): {output_tensor.flatten()[:5].tolist()}")

    return intermediate_values, final_output


def verify_pure_int8_operations(intermediate_values):
    """Verify if all operations are truly INT8"""
    print("\n=== VERIFYING PURE INT8 OPERATIONS ===")

    all_int8 = True
    for name, data in intermediate_values.items():
        output_tensor = data["output"]

        if hasattr(output_tensor, "is_quantized") and output_tensor.is_quantized:
            int_repr = output_tensor.int_repr()
            if int_repr.dtype == torch.int8:
                print(f"✅ {name}: INT8 quantized")
            else:
                print(f"❌ {name}: Quantized but not INT8 - {int_repr.dtype}")
                all_int8 = False
        else:
            print(f"❌ {name}: Not quantized - {output_tensor.dtype}")
            all_int8 = False

    return all_int8


def analyze_quantized_linear(model):
    """Analyze quantized linear layers in detail"""
    print("\n=== ANALYZING QUANTIZED LINEAR LAYERS ===")

    for name, module in model.named_modules():
        if isinstance(module, torch.ao.nn.quantized.Linear):
            print(f"\n--- {name} ---")
            print(f"  Weight shape: {module.weight().shape}")
            print(f"  Weight dtype: {module.weight().dtype}")
            print(f"  Weight scale: {module.scale}")
            print(f"  Weight zero_point: {module.zero_point}")

            weight_int = module.weight().int_repr()
            print(f"  Weight int range: [{weight_int.min()}, {weight_int.max()}]")

            if module.bias() is not None:
                bias = module.bias()
                print(f"  Bias shape: {bias.shape}")
                print(f"  Bias dtype: {bias.dtype}")
                print(f"  Bias range: [{bias.min():.6f}, {bias.max():.6f}]")
            else:
                print(f"  Bias: None")


def test_with_sample_data():
    """Test with sample MNIST-like data"""
    print("=== TESTING WITH SAMPLE DATA ===")

    # Create sample input (normalized MNIST-like data)
    sample_input = torch.randn(1, 1, 28, 28).float()
    sample_input = (sample_input * 0.3081) + 0.1307  # Inverse MNIST normalization
    sample_input = torch.clamp(sample_input, 0, 1)  # Clamp to [0, 1]

    print(f"Sample input shape: {sample_input.shape}")
    print(f"Sample input range: [{sample_input.min():.4f}, {sample_input.max():.4f}]")

    return sample_input


def main():
    """Main function to verify quantized operations"""
    print("MNIST Quantized Operations Verification")
    print("=" * 50)

    try:
        # Load quantized model
        print("Loading static quantized model...")
        model, device = load_quantized_model()
        print("Model loaded successfully!")

        # Test with sample data
        test_input = test_with_sample_data()

        # Debug operations
        intermediate_values, final_output = debug_quantized_operations(
            model, test_input
        )

        # Verify pure INT8 operations
        is_pure_int8 = verify_pure_int8_operations(intermediate_values)

        # Analyze quantized linear layers
        analyze_quantized_linear(model)

        # Final summary
        print("\n" + "=" * 50)
        print("SUMMARY")
        print("=" * 50)
        if is_pure_int8:
            print("✅ Model uses PURE INT8 operations")
        else:
            print("❌ Model does NOT use pure INT8 operations")
            print("   Some operations still use floating point")

        print(f"Final output shape: {final_output.shape}")
        print(f"Final output dtype: {final_output.dtype}")
        print(
            f"Final output range: [{final_output.min():.6f}, {final_output.max():.6f}]"
        )

        # Check if bias values are problematic
        print("\n=== BIAS ANALYSIS ===")
        for name, module in model.named_modules():
            if (
                isinstance(module, torch.ao.nn.quantized.Linear)
                and module.bias() is not None
            ):
                bias = module.bias()
                bias_range = bias.max() - bias.min()
                print(f"{name}: bias range = {bias_range:.6f}")
                if bias_range > 1000:
                    print(
                        f"  ⚠️  Large bias range detected - may cause precision issues"
                    )

    except FileNotFoundError:
        print("❌ Error: Static quantized model not found.")
        print("Please run 'just quantize-static' first to generate the model.")
    except Exception as e:
        print(f"❌ Error during verification: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
