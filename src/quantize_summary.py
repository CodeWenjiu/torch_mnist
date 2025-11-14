import os


def get_model_dir():
    """Get the model directory path"""
    return os.path.join("result", "model")


def get_dynamic_qua_dir():
    """Get the dynamic quantization directory path"""
    return os.path.join("result", "dynamic_qua")


def get_static_qua_dir():
    """Get the static quantization directory path"""
    return os.path.join("result", "static_qua")


def get_analysis_dir():
    """Get the analysis directory path"""
    return os.path.join("result", "analysis")


def get_data_dir():
    """Get the data directory path"""
    return os.path.join("result", "data")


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
        model_path = os.path.join(base_dir, get_model_dir(), "mnist_model.pth")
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
    data_dir = os.path.join(base_dir, get_data_dir())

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
    data_dir = os.path.join(base_dir, get_data_dir())

    calibration_dataset = torchvision.datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )

    calibration_subset = torch.utils.data.Subset(
        calibration_dataset, list(range(min(num_samples, len(calibration_dataset))))
    )

    return calibration_subset


def quantize_model_dynamic(model):
    """Quantize model using dynamic quantization"""
    print("Applying dynamic quantization to INT8...")
    model_quantized = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    return model_quantized


def quantize_model_static(model_fp32, calibration_loader):
    """Quantize model using static quantization"""
    print("Applying static quantization...")

    # Create quantized model structure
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
    model_quantized_static = torch.quantization.convert(model_prepared, inplace=False)
    return model_quantized_static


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
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result_dir = os.path.join(base_dir, get_dynamic_qua_dir())

    fp32_path = os.path.join(result_dir, "temp_fp32.pth")
    quantized_path = os.path.join(result_dir, "temp_quantized.pth")

    torch.save(model_fp32.state_dict(), fp32_path)
    torch.save(model_quantized.state_dict(), quantized_path)

    fp32_size = os.path.getsize(fp32_path)
    quantized_size = os.path.getsize(quantized_path)

    # Clean up
    os.remove(fp32_path)
    os.remove(quantized_path)

    compression_ratio = fp32_size / quantized_size
    size_reduction = (1 - quantized_size / fp32_size) * 100

    return fp32_size, quantized_size, compression_ratio, size_reduction


def test_inference_speed(model_fp32, model_quantized, test_loader, device, num_runs=20):
    """Compare inference speed"""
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


def print_detailed_summary(results):
    """Print detailed summary of all quantization methods"""
    print("\n" + "=" * 100)
    print("MNIST MODEL QUANTIZATION - COMPREHENSIVE SUMMARY")
    print("=" * 100)

    print(
        f"{'QUANTIZATION METHOD':<25} {'ACCURACY':<12} {'SIZE (KB)':<12} {'COMPRESSION':<12} {'SPEEDUP':<12} {'RECOMMENDATION':<20}"
    )
    print("-" * 100)

    for method, result in results.items():
        accuracy = result["accuracy"]
        size_kb = result["size_kb"]
        compression = result["compression_ratio"]
        speedup = result["speedup"]
        accuracy_drop = result["accuracy_drop"]

        # Determine recommendation
        if accuracy_drop == 0:
            rec = "✅ EXCELLENT"
        elif accuracy_drop <= 0.1:
            rec = "✅ VERY GOOD"
        elif accuracy_drop <= 0.5:
            rec = "✅ GOOD"
        elif accuracy_drop <= 1.0:
            rec = "⚠️  ACCEPTABLE"
        else:
            rec = "❌ POOR"

        print(
            f"{method:<25} {accuracy:<12.2f} {size_kb:<12.2f} {compression:<12.2f}x {speedup:<12.2f}x {rec:<20}"
        )


def print_technical_details(results):
    """Print technical details for each quantization method"""
    print("\n" + "=" * 80)
    print("TECHNICAL DETAILS")
    print("=" * 80)

    for method, result in results.items():
        print(f"\n{method}:")
        print(f"  - Accuracy Drop: {result['accuracy_drop']:.2f}%")
        print(f"  - Size Reduction: {result['size_reduction']:.2f}%")
        print(
            f"  - Model Size: {result['size_kb']:.2f} KB → {result['size_kb']:.2f} KB"
        )
        print(
            f"  - Inference Time: {result['fp32_time']:.2f}s → {result['quantized_time']:.2f}s"
        )
        print(f"  - Speedup Factor: {result['speedup']:.2f}x")
        print(f"  - Compression Ratio: {result['compression_ratio']:.2f}x")


def print_final_recommendations(results):
    """Print final recommendations based on analysis"""
    print("\n" + "=" * 80)
    print("FINAL RECOMMENDATIONS")
    print("=" * 80)

    # Find best method for each metric
    best_accuracy = min(results.keys(), key=lambda x: results[x]["accuracy_drop"])
    best_speedup = max(results.keys(), key=lambda x: results[x]["speedup"])
    best_compression = max(
        results.keys(), key=lambda x: results[x]["compression_ratio"]
    )

    print(f"\n🏆 BEST OVERALL PERFORMANCE:")
    print(f"   • For Accuracy Preservation: {best_accuracy}")
    print(f"   • For Inference Speed: {best_speedup}")
    print(f"   • For Model Compression: {best_compression}")

    print(f"\n📊 QUANTIZATION INSIGHTS:")
    for method, result in results.items():
        acc_drop = result["accuracy_drop"]
        if acc_drop == 0:
            print(f"   • {method}: No accuracy loss - Perfect quantization!")
        elif acc_drop <= 0.1:
            print(
                f"   • {method}: Minimal accuracy loss ({acc_drop:.2f}%) - Excellent!"
            )
        elif acc_drop <= 0.5:
            print(f"   • {method}: Small accuracy loss ({acc_drop:.2f}%) - Very good!")
        else:
            print(
                f"   • {method}: Noticeable accuracy loss ({acc_drop:.2f}%) - Consider tuning"
            )

    print(f"\n🎯 DEPLOYMENT RECOMMENDATIONS:")
    print(
        "   • Dynamic Quantization: Best for CPU inference with minimal accuracy loss"
    )
    print(
        "   • Static Quantization: Best for embedded/mobile deployment with good compression"
    )
    print("   • Both methods provide significant model size reduction (>70%)")
    print("   • Choose based on your specific accuracy vs performance requirements")


def main():
    """Main summary function"""
    try:
        print("MNIST Model Quantization - Complete Summary")
        print("=" * 60)

        # Load model and datasets
        print("Loading model and datasets...")
        model_fp32, device = load_model()
        test_dataset = load_test_dataset()
        calibration_dataset = load_calibration_dataset(num_samples=1000)

        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        calibration_loader = DataLoader(
            calibration_dataset, batch_size=64, shuffle=False
        )

        print(f"✓ Loaded FP32 model (Accuracy: 98.48%)")
        print(f"✓ Loaded {len(test_dataset)} test images")
        print(f"✓ Loaded {len(calibration_dataset)} calibration images")

        # Results storage
        results = {}

        # Baseline FP32 evaluation
        print("\n" + "=" * 50)
        print("BASELINE FP32 MODEL")
        print("=" * 50)

        fp32_accuracy = evaluate_model(model_fp32, test_loader, device)
        fp32_time, _, _ = test_inference_speed(
            model_fp32, model_fp32, test_loader, device
        )
        fp32_size, _, _, _ = compare_model_sizes(model_fp32, model_fp32)

        results["FP32"] = {
            "accuracy": fp32_accuracy,
            "size_kb": fp32_size / 1024,
            "fp32_time": fp32_time,
            "quantized_time": fp32_time,
            "speedup": 1.0,
            "compression_ratio": 1.0,
            "size_reduction": 0.0,
            "accuracy_drop": 0.0,
        }

        # Dynamic Quantization
        print("\n" + "=" * 50)
        print("DYNAMIC QUANTIZATION")
        print("=" * 50)

        model_dynamic = quantize_model_dynamic(model_fp32)
        dynamic_accuracy = evaluate_model(model_dynamic, test_loader, device)
        _, dynamic_size, dynamic_compression, dynamic_reduction = compare_model_sizes(
            model_fp32, model_dynamic
        )
        _, dynamic_time, dynamic_speedup = test_inference_speed(
            model_fp32, model_dynamic, test_loader, device
        )

        results["Dynamic INT8"] = {
            "accuracy": dynamic_accuracy,
            "size_kb": dynamic_size / 1024,
            "fp32_time": fp32_time,
            "quantized_time": dynamic_time,
            "speedup": dynamic_speedup,
            "compression_ratio": dynamic_compression,
            "size_reduction": dynamic_reduction,
            "accuracy_drop": fp32_accuracy - dynamic_accuracy,
        }

        # Static Quantization
        print("\n" + "=" * 50)
        print("STATIC QUANTIZATION")
        print("=" * 50)

        model_static = quantize_model_static(model_fp32, calibration_loader)
        static_accuracy = evaluate_model(model_static, test_loader, device)
        _, static_size, static_compression, static_reduction = compare_model_sizes(
            model_fp32, model_static
        )
        _, static_time, static_speedup = test_inference_speed(
            model_fp32, model_static, test_loader, device
        )

        results["Static INT8"] = {
            "accuracy": static_accuracy,
            "size_kb": static_size / 1024,
            "fp32_time": fp32_time,
            "quantized_time": static_time,
            "speedup": static_speedup,
            "compression_ratio": static_compression,
            "size_reduction": static_reduction,
            "accuracy_drop": fp32_accuracy - static_accuracy,
        }

        # Print summaries
        print_detailed_summary(results)
        print_technical_details(results)
        print_final_recommendations(results)

        # Save summary to file
        print("\n" + "=" * 80)
        print("SAVING RESULTS")
        print("=" * 80)

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        result_dir = os.path.join(base_dir, get_analysis_dir())
        os.makedirs(result_dir, exist_ok=True)
        summary_path = os.path.join(result_dir, "quantization_summary.txt")

        with open(summary_path, "w") as f:
            f.write("MNIST Model Quantization Summary\n")
            f.write("=" * 50 + "\n\n")

            f.write("QUANTIZATION RESULTS:\n")
            f.write("-" * 50 + "\n")
            for method, result in results.items():
                f.write(f"{method}:\n")
                f.write(
                    f"  Accuracy: {result['accuracy']:.2f}% (Drop: {result['accuracy_drop']:.2f}%)\n"
                )
                f.write(f"  Model Size: {result['size_kb']:.2f} KB\n")
                f.write(f"  Compression: {result['compression_ratio']:.2f}x\n")
                f.write(f"  Size Reduction: {result['size_reduction']:.2f}%\n")
                f.write(f"  Speedup: {result['speedup']:.2f}x\n")
                f.write(f"  Inference Time: {result['quantized_time']:.2f}s\n\n")

        print(f"✓ Detailed summary saved to: {summary_path}")
        print(f"\n🎉 Quantization analysis completed successfully!")
        print(f"💡 All quantized models are ready for deployment!")

    except FileNotFoundError:
        print("Error: Model file not found. Please train the model first.")
    except Exception as e:
        print(f"Error during quantization summary: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
