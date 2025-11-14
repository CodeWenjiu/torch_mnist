import os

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
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.dequant(x)  # Dequantize output
        return x


def load_test_dataset():
    """Load MNIST test dataset"""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    test_dataset = torchvision.datasets.MNIST(
        root="./result/data", train=False, download=True, transform=transform
    )
    return test_dataset


def verify_int8_operations():
    """Verify that static quantization uses pure INT8 operations"""
    print("INT8 OPERATIONS VERIFICATION")
    print("=" * 80)

    # Load static quantized model
    model_path = "./result/static_qua/mnist_model_static_int8.pth"

    if not os.path.exists(model_path):
        print(f"❌ Static quantized model not found at {model_path}")
        print("Please run 'just quantize-static' first to generate the model.")
        return

    print("Loading static quantized model...")
    device = torch.device("cpu")
    model_static = torch.load(model_path, map_location=device, weights_only=False)
    model_static.eval()

    # Load test dataset
    test_dataset = load_test_dataset()
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    print("\n" + "=" * 60)
    print("MODEL ARCHITECTURE ANALYSIS")
    print("=" * 60)

    # Check model structure
    print("Model structure:")
    print(model_static)

    # Verify quantization layers
    print("\n" + "=" * 60)
    print("QUANTIZATION LAYER VERIFICATION")
    print("=" * 60)

    has_quant_stub = hasattr(model_static, "quant")
    has_dequant_stub = hasattr(model_static, "dequant")

    print(f"✅ QuantStub present: {has_quant_stub}")
    print(f"✅ DeQuantStub present: {has_dequant_stub}")

    if has_quant_stub:
        print(f"   QuantStub type: {type(model_static.quant)}")
    if has_dequant_stub:
        print(f"   DeQuantStub type: {type(model_static.dequant)}")

    # Check weight types
    print("\n" + "=" * 60)
    print("WEIGHT DATA TYPE ANALYSIS")
    print("=" * 60)

    for name, param in model_static.named_parameters():
        if "weight" in name:
            print(f"Layer {name}:")
            print(f"  Data type: {param.dtype}")
            print(f"  Shape: {param.shape}")
            print(f"  Is quantized: {param.is_quantized}")

            if param.is_quantized:
                print(f"  Quantization scheme: {param.qscheme()}")
                print(f"  Scale: {param.q_scale()}")
                print(f"  Zero point: {param.q_zero_point()}")

    # Test inference with single sample
    print("\n" + "=" * 60)
    print("INFERENCE OPERATION ANALYSIS")
    print("=" * 60)

    # Get a test sample
    test_sample, label = test_dataset[0]
    test_sample = test_sample.unsqueeze(0)  # Add batch dimension

    print(f"Input sample:")
    print(f"  Data type: {test_sample.dtype}")
    print(f"  Shape: {test_sample.shape}")
    print(f"  True label: {label}")

    # Perform inference
    with torch.no_grad():
        # Enable hook to inspect intermediate activations
        activation_info = {}

        def get_activation_hook(name):
            def hook(module, input, output):
                activation_info[name] = {
                    "input_dtype": input[0].dtype if input else None,
                    "output_dtype": output.dtype,
                    "input_shape": input[0].shape if input else None,
                    "output_shape": output.shape,
                    "is_quantized": output.is_quantized
                    if hasattr(output, "is_quantized")
                    else False,
                }

            return hook

        # Register hooks for key layers
        hooks = []
        for name, module in model_static.named_modules():
            if isinstance(
                module,
                (
                    nn.quantized.Linear,
                    torch.quantization.QuantStub,
                    torch.quantization.DeQuantStub,
                    nn.ReLU,
                ),
            ):
                hook = module.register_forward_hook(get_activation_hook(name))
                hooks.append(hook)

        # Run inference
        output = model_static(test_sample)

        # Remove hooks
        for hook in hooks:
            hook.remove()

        print(f"Output:")
        print(f"  Data type: {output.dtype}")
        print(f"  Shape: {output.shape}")
        print(f"  Predicted class: {torch.argmax(output).item()}")

    # Print activation information
    print("\n" + "=" * 60)
    print("INTERMEDIATE ACTIVATION ANALYSIS")
    print("=" * 60)

    for layer_name, info in activation_info.items():
        print(f"Layer: {layer_name}")
        print(f"  Input dtype: {info['input_dtype']}")
        print(f"  Output dtype: {info['output_dtype']}")
        print(f"  Output is quantized: {info['is_quantized']}")
        print()

    # Final verification
    print("\n" + "=" * 80)
    print("🎯 INT8 OPERATIONS VERIFICATION SUMMARY")
    print("=" * 80)

    # Check if all linear layers are quantized
    all_linear_quantized = True
    for name, module in model_static.named_modules():
        if isinstance(module, (nn.Linear, nn.quantized.Linear)):
            if isinstance(module, nn.quantized.Linear):
                print(f"✅ Layer {name} is quantized to INT8")
            else:
                all_linear_quantized = False
                print(f"❌ Layer {name} is not quantized!")

    # Check if activations are quantized
    activations_quantized = True
    for layer_name, info in activation_info.items():
        if info["is_quantized"] and info["output_dtype"] in [torch.qint8, torch.quint8]:
            print(f"✅ Layer {layer_name} activations are quantized")
        else:
            activations_quantized = False
            print(f"❌ Layer {layer_name} activations are not quantized")

    if all_linear_quantized:
        print("✅ All linear layers are quantized to INT8")
    else:
        print("❌ Not all linear layers are quantized")

    if activations_quantized:
        print("✅ Activations are quantized to INT8")
    else:
        print("❌ Activations are not quantized to INT8")

    # Overall verification
    if all_linear_quantized and activations_quantized:
        print("\n🎉 SUCCESS! Static quantization achieves PURE INT8 operations!")
        print("   - All weights converted to INT8")
        print("   - All activations converted to INT8")
        print("   - Complete INT8 computation pipeline")
        print("   - Ready for deployment on INT8-accelerated hardware!")
    else:
        print("\n⚠️  WARNING: Not all operations are INT8")
        print("   This may indicate issues with the quantization process")

    # Performance comparison
    print("\n" + "=" * 60)
    print("QUANTIZED OPERATIONS DETAILS")
    print("=" * 60)

    # Detailed analysis of quantized operations
    print("Quantized Linear Layers:")
    for name, module in model_static.named_modules():
        if isinstance(module, nn.quantized.Linear):
            print(f"  {name}:")
            print(f"    Scale: {module.scale}")
            print(f"    Zero point: {module.zero_point}")
            print(f"    Weight dtype: {module.weight().dtype}")
            print(
                f"    Bias dtype: {module.bias().dtype if module.bias() is not None else 'None'}"
            )

    print("\nQuantization Scheme:")
    print(
        f"  Input quantization: {model_static.quant.scale}, {model_static.quant.zero_point}"
    )
    print(f"  Output dequantization: {model_static.dequant}")

    print("\n" + "=" * 60)
    print("PERFORMANCE BENCHMARK")
    print("=" * 60)

    import time

    # Test inference speed
    num_runs = 100
    batch_size = 64

    test_loader_batch = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model_static.eval()
    start_time = time.time()

    with torch.no_grad():
        for _ in range(num_runs):
            for images, _ in test_loader_batch:
                _ = model_static(images)

    static_time = time.time() - start_time

    print(f"INT8 Static Quantized Inference:")
    print(f"  Time for {num_runs} runs: {static_time:.2f}s")
    print(f"  Average time per batch: {static_time / num_runs:.4f}s")
    print(f"  Throughput: {num_runs * batch_size / static_time:.2f} images/sec")


def main():
    """Main function to verify INT8 operations"""
    try:
        verify_int8_operations()
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print(
            "Please ensure the static quantized model exists at ./result/static_qua/mnist_model_static_int8.pth"
        )
        print("Run 'just quantize-static' to generate the model.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
