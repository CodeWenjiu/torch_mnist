import os
import sys

import numpy as np
import torch

# Add the src directory to Python path to import model classes
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from quantize_static import QuantizedMNISTModel


def test_weight_extraction():
    """Test weight data extraction from quantized model"""
    print("Testing weight data extraction...")

    # Load quantized model
    model_path = "./result/static_qua/mnist_model_static_int8.pth"
    device = torch.device("cpu")
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.eval()

    print("Model loaded successfully!")

    # Extract weights from each layer
    for name, module in model.named_modules():
        if isinstance(module, torch.ao.nn.quantized.Linear):
            print(f"\n=== {name} ===")
            weight = module.weight()

            print(f"Shape: {weight.shape}")
            print(f"Data type: {weight.dtype}")
            print(f"Is quantized: {weight.is_quantized}")

            if weight.is_quantized:
                print(f"Quantization scheme: {weight.qscheme()}")
                print(f"Scale: {module.scale}")
                print(f"Zero point: {module.zero_point}")

                # Get INT8 representation
                int8_weights = weight.int_repr()
                print(f"INT8 weights shape: {int8_weights.shape}")
                print(f"INT8 weights dtype: {int8_weights.dtype}")

                # Convert to numpy
                weights_np = int8_weights.numpy()
                print(f"Numpy shape: {weights_np.shape}")
                print(f"Numpy dtype: {weights_np.dtype}")

                # Check value range
                print(f"Min value: {weights_np.min()}")
                print(f"Max value: {weights_np.max()}")
                print(f"Mean value: {weights_np.mean():.3f}")

                # Print first few values
                print("First 10 values:")
                if len(weights_np.shape) == 2:
                    print(weights_np[0, :10])
                else:
                    print(weights_np[:10])

                # Check if values are in INT8 range
                if weights_np.min() >= -128 and weights_np.max() <= 127:
                    print("✅ Values are in valid INT8 range")
                else:
                    print("❌ Values are NOT in valid INT8 range")

            # Check bias
            bias = module.bias()
            if bias is not None:
                print(f"Bias shape: {bias.shape}")
                print(f"Bias dtype: {bias.dtype}")
                print(f"Bias min: {bias.min().item():.6f}")
                print(f"Bias max: {bias.max().item():.6f}")
                print(f"Bias mean: {bias.mean().item():.6f}")

        elif isinstance(module, torch.ao.nn.quantized.modules.Quantize):
            print(f"\n=== {name} ===")
            print(f"Scale: {module.scale}")
            print(f"Zero point: {module.zero_point}")


def test_c_export_format():
    """Test the format for C export"""
    print("\n" + "=" * 50)
    print("Testing C export format...")

    # Load quantized model
    model_path = "./result/static_qua/mnist_model_static_int8.pth"
    device = torch.device("cpu")
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.eval()

    # Test fc1 layer
    for name, module in model.named_modules():
        if name == "fc1" and isinstance(module, torch.ao.nn.quantized.Linear):
            weight = module.weight()
            int8_weights = weight.int_repr().numpy()

            print(f"fc1 weights shape: {int8_weights.shape}")
            print(f"fc1 weights as 1D array shape: {int8_weights.flatten().shape}")

            # Test writing to file
            test_output_dir = "./result/static_qua/test_export"
            os.makedirs(test_output_dir, exist_ok=True)

            # Write as binary
            binary_path = os.path.join(test_output_dir, "fc1_weights_test.bin")
            with open(binary_path, "wb") as f:
                int8_weights.flatten().tofile(f)

            print(f"Written to {binary_path}")
            print(f"File size: {os.path.getsize(binary_path)} bytes")

            # Verify reading back
            with open(binary_path, "rb") as f:
                data_read = np.fromfile(f, dtype=np.int8)

            print(f"Read back shape: {data_read.shape}")
            print(f"Data matches: {np.array_equal(int8_weights.flatten(), data_read)}")
            break


if __name__ == "__main__":
    try:
        test_weight_extraction()
        test_c_export_format()
        print("\n✅ All tests completed successfully!")
    except FileNotFoundError:
        print("❌ Error: Static quantized model not found.")
        print("Please run 'just quantize-static' first to generate the model.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()
