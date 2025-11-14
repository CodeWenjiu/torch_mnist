import os
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


class MNISTModel(nn.Module):
    def __init__(self):
        super(MNISTModel, self).__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 784)  # Flatten the image
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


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


def load_model(model_path=None):
    """Load the trained model"""
    if model_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "result", "mnist_model.pth")
    """Load the trained model"""
    device = torch.device("cpu")  # Force CPU for quantization compatibility
    model = MNISTModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device


def load_test_dataset():
    """Load MNIST test dataset"""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "result", "data")

    test_dataset = torchvision.datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    return test_dataset


def load_calibration_dataset(num_samples=1000):
    """Load calibration dataset for static quantization"""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "result", "data")

    # Use training data for calibration
    calibration_dataset = torchvision.datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )

    # Take a subset for calibration
    calibration_subset = torch.utils.data.Subset(
        calibration_dataset, list(range(min(num_samples, len(calibration_dataset))))
    )

    return calibration_subset


def quantize_model_dynamic(model):
    """Quantize model using dynamic quantization"""
    print("Applying dynamic quantization to INT8...")

    # Apply dynamic quantization to linear layers
    model_quantized = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )

    return model_quantized


def prepare_model_for_static_quantization(model_fp32):
    """Prepare model for static quantization"""
    model_fp32.eval()
    return model_fp32


def quantize_model_static_post_training(model_fp32, calibration_loader):
    """Static quantization using post-training static quantization"""
    print("Applying post-training static quantization...")

    # Create quantized model structure and copy weights
    model_quantized = QuantizedMNISTModel()
    model_quantized.load_state_dict(model_fp32.state_dict())

    # Set quantization configuration
    model_quantized.qconfig = torch.quantization.get_default_qconfig("fbgemm")

    # Prepare for calibration
    model_prepared = torch.quantization.prepare(model_quantized, inplace=False)

    # Calibrate with calibration data
    print("Calibrating model...")
    model_prepared.eval()
    with torch.no_grad():
        for images, _ in calibration_loader:
            _ = model_prepared(images)

    # Convert to quantized model
    model_quantized = torch.quantization.convert(model_prepared, inplace=False)

    return model_quantized


def evaluate_model(model, test_loader, device):
    """Evaluate model performance"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    return accuracy


def compare_model_sizes(model_fp32, model_quantized):
    """Compare model sizes before and after quantization"""
    # Save models to temporary files to compare sizes
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result_dir = os.path.join(base_dir, "result")

    fp32_path = os.path.join(result_dir, "temp_fp32.pth")
    quantized_path = os.path.join(result_dir, "temp_quantized.pth")

    torch.save(model_fp32.state_dict(), fp32_path)
    torch.save(model_quantized.state_dict(), quantized_path)

    fp32_size = os.path.getsize(fp32_path)
    quantized_size = os.path.getsize(quantized_path)

    # Clean up temporary files
    os.remove(fp32_path)
    os.remove(quantized_path)

    compression_ratio = fp32_size / quantized_size
    size_reduction = (1 - quantized_size / fp32_size) * 100

    return fp32_size, quantized_size, compression_ratio, size_reduction


def test_inference_speed(model_fp32, model_quantized, test_loader, device, num_runs=50):
    """Compare inference speed between FP32 and quantized models"""
    import time

    # Test FP32 model
    model_fp32.eval()
    start_time = time.time()

    with torch.no_grad():
        for _ in range(num_runs):
            for images, _ in test_loader:
                images = images.to(device)
                _ = model_fp32(images)

    fp32_time = time.time() - start_time

    # Test quantized model
    model_quantized.eval()
    start_time = time.time()

    with torch.no_grad():
        for _ in range(num_runs):
            for images, _ in test_loader:
                images = images.to(device)
                _ = model_quantized(images)

    quantized_time = time.time() - start_time

    speedup = fp32_time / quantized_time

    return fp32_time, quantized_time, speedup


def analyze_quantization_effects(
    model_fp32, model_quantized, test_loader, quantization_type
):
    """Analyze the effects of quantization on model outputs"""
    print(f"\nAnalyzing {quantization_type} quantization effects...")

    model_fp32.eval()
    model_quantized.eval()

    total_max_diff = 0
    total_mean_diff = 0
    num_batches = 0

    with torch.no_grad():
        for i, (images, labels) in enumerate(test_loader):
            if i >= 5:  # Analyze first 5 batches
                break

            fp32_outputs = model_fp32(images)
            quantized_outputs = model_quantized(images)

            # Calculate output differences
            output_diff = torch.abs(fp32_outputs - quantized_outputs)
            max_diff = torch.max(output_diff).item()
            mean_diff = torch.mean(output_diff).item()

            total_max_diff += max_diff
            total_mean_diff += mean_diff
            num_batches += 1

            print(
                f"  Batch {i + 1}: Max diff = {max_diff:.6f}, Mean diff = {mean_diff:.6f}"
            )

    avg_max_diff = total_max_diff / num_batches
    avg_mean_diff = total_mean_diff / num_batches
    print(f"  Average - Max diff: {avg_max_diff:.6f}, Mean diff: {avg_mean_diff:.6f}")


def print_comparison_table(results):
    """Print a formatted comparison table"""
    print("\n" + "=" * 80)
    print("QUANTIZATION COMPARISON SUMMARY")
    print("=" * 80)
    print(f"{'Metric':<25} {'FP32':<15} {'Dynamic INT8':<15} {'Static INT8':<15}")
    print(f"{'-' * 25} {'-' * 15} {'-' * 15} {'-' * 15}")

    # Accuracy
    print(
        f"{'Accuracy (%)':<25} {results['fp32']['accuracy']:<15.2f} "
        f"{results['dynamic']['accuracy']:<15.2f} {results['static']['accuracy']:<15.2f}"
    )

    # Model Size
    print(
        f"{'Model Size (KB)':<25} {results['fp32']['size_kb']:<15.2f} "
        f"{results['dynamic']['size_kb']:<15.2f} {results['static']['size_kb']:<15.2f}"
    )

    # Inference Time
    print(
        f"{'Inference Time (s)':<25} {results['fp32']['inference_time']:<15.2f} "
        f"{results['dynamic']['inference_time']:<15.2f} {results['static']['inference_time']:<15.2f}"
    )

    # Speedup
    print(
        f"{'Speedup':<25} {'-':<15} {results['dynamic']['speedup']:<15.2f}x "
        f"{results['static']['speedup']:<15.2f}x"
    )

    # Compression Ratio
    print(
        f"{'Compression Ratio':<25} {'-':<15} {results['dynamic']['compression_ratio']:<15.2f}x "
        f"{results['static']['compression_ratio']:<15.2f}x"
    )

    # Size Reduction
    print(
        f"{'Size Reduction (%)':<25} {'-':<15} {results['dynamic']['size_reduction']:<15.2f} "
        f"{results['static']['size_reduction']:<15.2f}"
    )


def main():
    """Main comparison function for dynamic vs static quantization"""
    try:
        # Load original model
        print("Loading original FP32 model...")
        model_fp32, device = load_model()
        print(f"Using device: {device}")

        # Load datasets
        print("Loading datasets...")
        test_dataset = load_test_dataset()
        calibration_dataset = load_calibration_dataset(num_samples=1000)

        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        calibration_loader = DataLoader(
            calibration_dataset, batch_size=64, shuffle=False
        )

        print(f"Loaded {len(test_dataset)} test images")
        print(f"Loaded {len(calibration_dataset)} calibration images")

        # Results dictionary
        results = {"fp32": {}, "dynamic": {}, "static": {}}

        print("\n" + "=" * 60)
        print("BASELINE FP32 MODEL")
        print("=" * 60)

        # Evaluate original model
        print("\n1. Evaluating original FP32 model...")
        fp32_accuracy = evaluate_model(model_fp32, test_loader, device)
        print(f"FP32 Model Accuracy: {fp32_accuracy:.2f}%")

        # Test inference speed
        fp32_time, _, _ = test_inference_speed(
            model_fp32, model_fp32, test_loader, device, num_runs=20
        )

        # Get model size
        fp32_size, _, _, _ = compare_model_sizes(model_fp32, model_fp32)

        results["fp32"] = {
            "accuracy": fp32_accuracy,
            "inference_time": fp32_time,
            "size_kb": fp32_size / 1024,
        }

        print("\n" + "=" * 60)
        print("DYNAMIC QUANTIZATION")
        print("=" * 60)

        # Dynamic Quantization
        print("\n2. Applying dynamic quantization...")
        model_dynamic = quantize_model_dynamic(model_fp32)

        # Evaluate dynamic quantized model
        dynamic_accuracy = evaluate_model(model_dynamic, test_loader, device)
        print(f"Dynamic INT8 Accuracy: {dynamic_accuracy:.2f}%")

        # Compare model sizes
        _, dynamic_size, dynamic_compression, dynamic_reduction = compare_model_sizes(
            model_fp32, model_dynamic
        )

        # Test inference speed
        _, dynamic_time, dynamic_speedup = test_inference_speed(
            model_fp32, model_dynamic, test_loader, device, num_runs=20
        )

        # Analyze quantization effects
        analyze_quantization_effects(model_fp32, model_dynamic, test_loader, "dynamic")

        results["dynamic"] = {
            "accuracy": dynamic_accuracy,
            "inference_time": dynamic_time,
            "speedup": dynamic_speedup,
            "size_kb": dynamic_size / 1024,
            "compression_ratio": dynamic_compression,
            "size_reduction": dynamic_reduction,
        }

        print("\n" + "=" * 60)
        print("STATIC QUANTIZATION")
        print("=" * 60)

        # Static Quantization
        print("\n3. Applying static quantization...")
        model_static = quantize_model_static_post_training(
            model_fp32, calibration_loader
        )

        # Evaluate static quantized model
        static_accuracy = evaluate_model(model_static, test_loader, device)
        print(f"Static INT8 Accuracy: {static_accuracy:.2f}%")

        # Compare model sizes
        _, static_size, static_compression, static_reduction = compare_model_sizes(
            model_fp32, model_static
        )

        # Test inference speed
        _, static_time, static_speedup = test_inference_speed(
            model_fp32, model_static, test_loader, device, num_runs=20
        )

        # Analyze quantization effects
        analyze_quantization_effects(model_fp32, model_static, test_loader, "static")

        results["static"] = {
            "accuracy": static_accuracy,
            "inference_time": static_time,
            "speedup": static_speedup,
            "size_kb": static_size / 1024,
            "compression_ratio": static_compression,
            "size_reduction": static_reduction,
        }

        # Print comprehensive comparison table
        print_comparison_table(results)

        # Save quantized models
        print("\n4. Saving quantized models...")
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        result_dir = os.path.join(base_dir, "result")
        os.makedirs(result_dir, exist_ok=True)

        dynamic_model_path = os.path.join(result_dir, "mnist_model_dynamic_int8.pth")
        static_model_path = os.path.join(result_dir, "mnist_model_static_int8.pth")

        torch.save(model_dynamic.state_dict(), dynamic_model_path)
        torch.save(model_static.state_dict(), static_model_path)

        print(f"Dynamic quantized model saved as: {dynamic_model_path}")
        print(f"Static quantized model saved as: {static_model_path}")

        # Final recommendations
        print("\n" + "=" * 60)
        print("RECOMMENDATIONS")
        print("=" * 60)

        dynamic_accuracy_drop = fp32_accuracy - dynamic_accuracy
        static_accuracy_drop = fp32_accuracy - static_accuracy

        print(f"Dynamic Quantization - Accuracy Drop: {dynamic_accuracy_drop:.2f}%")
        print(f"Static Quantization - Accuracy Drop: {static_accuracy_drop:.2f}%")

        if static_accuracy_drop <= dynamic_accuracy_drop:
            print("✅ Static quantization provides better accuracy preservation!")
        else:
            print("⚠️  Dynamic quantization provides better accuracy preservation!")

        if static_speedup >= dynamic_speedup:
            print("✅ Static quantization provides better speedup!")
        else:
            print("⚠️  Dynamic quantization provides better speedup!")

        if static_compression >= dynamic_compression:
            print("✅ Static quantization provides better compression!")
        else:
            print("⚠️  Dynamic quantization provides better compression!")

        print(f"\n🎉 Quantization comparison completed successfully!")

    except FileNotFoundError:
        print(
            "Error: Model file not found. Please train the model first (run 'just train')."
        )
    except Exception as e:
        print(f"Error during quantization comparison: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
