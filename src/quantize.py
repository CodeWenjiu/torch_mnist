import os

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


def quantize_model_dynamic(model):
    """Quantize model using dynamic quantization"""
    print("Applying dynamic quantization to INT8...")

    # Apply dynamic quantization to linear layers
    model_quantized = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )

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


def main():
    """Main quantization function"""
    try:
        # Load original model
        print("Loading original FP32 model...")
        model_fp32, device = load_model()
        print(f"Using device: {device}")

        # Load test dataset for evaluation
        print("Loading test dataset...")
        test_dataset = load_test_dataset()
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        print(f"Loaded {len(test_dataset)} test images")

        print("\n" + "=" * 60)
        print("DYNAMIC QUANTIZATION ANALYSIS")
        print("=" * 60)

        # Evaluate original model
        print("\n1. Evaluating original FP32 model...")
        fp32_accuracy = evaluate_model(model_fp32, test_loader, device)
        print(f"FP32 Model Accuracy: {fp32_accuracy:.2f}%")

        # Dynamic Quantization
        print("\n2. Applying dynamic quantization...")
        model_quantized = quantize_model_dynamic(model_fp32)

        # Evaluate quantized model
        quantized_accuracy = evaluate_model(model_quantized, test_loader, device)
        print(f"INT8 Quantized Accuracy: {quantized_accuracy:.2f}%")

        # Compare model sizes
        print("\n3. Comparing model sizes...")
        fp32_size, quantized_size, compression_ratio, size_reduction = (
            compare_model_sizes(model_fp32, model_quantized)
        )

        print(f"FP32 Model Size: {fp32_size / 1024:.2f} KB")
        print(f"INT8 Quantized Size: {quantized_size / 1024:.2f} KB")
        print(f"Compression Ratio: {compression_ratio:.2f}x")
        print(f"Size Reduction: {size_reduction:.2f}%")

        # Test inference speed
        print("\n4. Testing inference speed...")
        fp32_time, quantized_time, speedup = test_inference_speed(
            model_fp32, model_quantized, test_loader, device, num_runs=20
        )

        print(f"FP32 Inference Time: {fp32_time:.2f}s")
        print(f"INT8 Inference Time: {quantized_time:.2f}s")
        print(f"Speedup: {speedup:.2f}x")

        # Save quantized model (entire model, not just state dict)
        print("\n5. Saving quantized model...")
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        result_dir = os.path.join(base_dir, "result")
        os.makedirs(result_dir, exist_ok=True)
        quantized_model_path = os.path.join(result_dir, "mnist_model_int8.pth")
        torch.save(model_quantized, quantized_model_path)  # Save entire model
        print(f"Quantized model saved as: {quantized_model_path}")

        # Summary
        print("\n" + "=" * 60)
        print("QUANTIZATION SUMMARY")
        print("=" * 60)
        print(f"{'Metric':<25} {'FP32':<15} {'INT8':<15}")
        print(f"{'-' * 25} {'-' * 15} {'-' * 15}")
        print(
            f"{'Accuracy (%)':<25} {fp32_accuracy:<15.2f} {quantized_accuracy:<15.2f}"
        )
        print(
            f"{'Model Size (KB)':<25} {fp32_size / 1024:<15.2f} {quantized_size / 1024:<15.2f}"
        )
        print(f"{'Inference Time (s)':<25} {fp32_time:<15.2f} {quantized_time:<15.2f}")
        print(f"{'Speedup':<25} {'-':<15} {speedup:<15.2f}x")

        # Accuracy analysis
        accuracy_drop = fp32_accuracy - quantized_accuracy
        print(f"\nAccuracy Drop: {accuracy_drop:.2f}%")

        if accuracy_drop == 0:
            print("✅ No accuracy loss after quantization!")
        elif accuracy_drop <= 0.5:
            print("✅ Minimal accuracy loss - excellent quantization!")
        elif accuracy_drop <= 1.0:
            print("⚠️  Small accuracy loss - acceptable for most applications")
        else:
            print("❌ Significant accuracy loss - consider tuning quantization")

        print(f"\n🎉 Quantization completed successfully!")

    except FileNotFoundError:
        print(
            "Error: Model file not found. Please train the model first (run 'just train')."
        )
    except Exception as e:
        print(f"Error during quantization: {e}")


if __name__ == "__main__":
    main()
