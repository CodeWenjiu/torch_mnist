import os
import time

import matplotlib.pyplot as plt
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


class AdvancedQuantizer:
    """Advanced quantization with multiple configurations and optimizations"""

    def __init__(self, model_fp32, device):
        self.model_fp32 = model_fp32
        self.device = device
        self.results = {}

    def prepare_model_for_quantization(self, model):
        """Prepare model for quantization by fusing layers"""
        model.eval()

        # Return model without fusion for this architecture
        return model

    def get_qconfig(self, qconfig_type="fbgemm", symmetric=True):
        """Get quantization configuration based on type"""
        if qconfig_type == "fbgemm":
            if symmetric:
                return torch.quantization.get_default_qconfig("fbgemm")
            else:
                return torch.quantization.QConfig(
                    activation=torch.quantization.MinMaxObserver.with_args(
                        dtype=torch.quint8, qscheme=torch.per_tensor_affine
                    ),
                    weight=torch.quantization.default_weight_observer,
                )
        elif qconfig_type == "qnnpack":
            return torch.quantization.get_default_qconfig("qnnpack")
        else:
            # Custom configuration
            return torch.quantization.QConfig(
                activation=torch.quantization.HistogramObserver.with_args(
                    dtype=torch.quint8, qscheme=torch.per_tensor_affine
                ),
                weight=torch.quantization.default_weight_observer,
            )

    def quantize_static_with_config(
        self,
        calibration_loader,
        qconfig_type="fbgemm",
        symmetric=True,
        num_calibration_batches=None,
    ):
        """Static quantization with specific configuration"""
        print(
            f"\nApplying static quantization with {qconfig_type} config (symmetric: {symmetric})..."
        )

        # Prepare model
        model_fp32_prepared = self.prepare_model_for_quantization(self.model_fp32)

        # Create quantized model structure
        model_quantized = QuantizedMNISTModel()
        model_quantized.load_state_dict(model_fp32_prepared.state_dict())

        # Set quantization configuration
        model_quantized.qconfig = self.get_qconfig(qconfig_type, symmetric)

        # Prepare for calibration
        model_prepared = torch.quantization.prepare(model_quantized, inplace=False)

        # Calibrate with calibration data
        print("Calibrating model...")
        model_prepared.eval()

        if num_calibration_batches is None:
            num_calibration_batches = len(calibration_loader)

        with torch.no_grad():
            for i, (images, _) in enumerate(calibration_loader):
                if i >= num_calibration_batches:
                    break
                _ = model_prepared(images)

        # Convert to quantized model
        model_quantized_static = torch.quantization.convert(
            model_prepared, inplace=False
        )

        return model_quantized_static

    def quantize_qat(self, train_loader, num_epochs=5):
        """Quantization-Aware Training for better accuracy"""
        print(f"\nApplying Quantization-Aware Training for {num_epochs} epochs...")

        # Prepare model
        model_fp32_prepared = self.prepare_model_for_quantization(self.model_fp32)

        # Create QAT model
        model_qat = QuantizedMNISTModel()
        model_qat.load_state_dict(model_fp32_prepared.state_dict())

        # Set QAT configuration
        model_qat.qconfig = torch.quantization.get_default_qat_qconfig("fbgemm")

        # Prepare for QAT
        model_qat_prepared = torch.quantization.prepare_qat(model_qat, inplace=False)
        model_qat_prepared.train()

        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model_qat_prepared.parameters(), lr=0.001)

        # QAT training
        for epoch in range(num_epochs):
            running_loss = 0.0
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = model_qat_prepared(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

                if batch_idx % 100 == 0:
                    print(
                        f"QAT Epoch [{epoch + 1}/{num_epochs}], Step [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}"
                    )

        # Convert to quantized model
        model_qat_prepared.eval()
        model_quantized_qat = torch.quantization.convert(
            model_qat_prepared, inplace=False
        )

        return model_quantized_qat

    def evaluate_quantization_effect(
        self, model_quantized, test_loader, quantization_type
    ):
        """Comprehensive evaluation of quantization effects"""
        print(f"\nEvaluating {quantization_type} quantization effects...")

        # Accuracy evaluation
        accuracy = self.evaluate_model(model_quantized, test_loader)

        # Model size comparison
        fp32_size, quantized_size, compression_ratio, size_reduction = (
            self.compare_model_sizes(self.model_fp32, model_quantized)
        )

        # Inference speed comparison
        fp32_time, quantized_time, speedup = self.test_inference_speed(
            self.model_fp32, model_quantized, test_loader
        )

        # Output analysis
        output_stats = self.analyze_output_differences(
            self.model_fp32, model_quantized, test_loader
        )

        return {
            "accuracy": accuracy,
            "size_kb": quantized_size / 1024,
            "compression_ratio": compression_ratio,
            "size_reduction": size_reduction,
            "inference_time": quantized_time,
            "speedup": speedup,
            "output_stats": output_stats,
            "quantization_type": quantization_type,
        }

    def evaluate_model(self, model, test_loader):
        """Evaluate model accuracy"""
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        return accuracy

    def compare_model_sizes(self, model_fp32, model_quantized):
        """Compare model sizes before and after quantization"""
        fp32_path = "../result/temp_fp32.pth"
        quantized_path = "../result/temp_quantized.pth"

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

    def test_inference_speed(
        self, model_fp32, model_quantized, test_loader, num_runs=20
    ):
        """Compare inference speed"""
        import time

        # Warm up
        with torch.no_grad():
            for images, _ in test_loader:
                _ = model_fp32(images)
                _ = model_quantized(images)
                break

        # Test FP32
        model_fp32.eval()
        start_time = time.time()

        with torch.no_grad():
            for _ in range(num_runs):
                for images, _ in test_loader:
                    _ = model_fp32(images)

        fp32_time = time.time() - start_time

        # Test quantized
        model_quantized.eval()
        start_time = time.time()

        with torch.no_grad():
            for _ in range(num_runs):
                for images, _ in test_loader:
                    _ = model_quantized(images)

        quantized_time = time.time() - start_time

        speedup = fp32_time / quantized_time

        return fp32_time, quantized_time, speedup

    def analyze_output_differences(self, model_fp32, model_quantized, test_loader):
        """Analyze differences in model outputs"""
        model_fp32.eval()
        model_quantized.eval()

        max_diffs = []
        mean_diffs = []

        with torch.no_grad():
            for i, (images, _) in enumerate(test_loader):
                if i >= 10:  # Analyze first 10 batches
                    break

                fp32_outputs = model_fp32(images)
                quantized_outputs = model_quantized(images)

                output_diff = torch.abs(fp32_outputs - quantized_outputs)
                max_diffs.append(torch.max(output_diff).item())
                mean_diffs.append(torch.mean(output_diff).item())

        return {
            "max_diff_avg": sum(max_diffs) / len(max_diffs),
            "mean_diff_avg": sum(mean_diffs) / len(mean_diffs),
            "max_diff_max": max(max_diffs),
            "max_diff_min": min(max_diffs),
        }

    def plot_comparison_results(self, results_dict):
        """Plot comparison results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Extract data
        methods = list(results_dict.keys())
        accuracies = [results_dict[m]["accuracy"] for m in methods]
        speedups = [results_dict[m]["speedup"] for m in methods]
        compression_ratios = [results_dict[m]["compression_ratio"] for m in methods]
        size_reductions = [results_dict[m]["size_reduction"] for m in methods]

        # Accuracy comparison
        axes[0, 0].bar(
            methods, accuracies, color=["blue", "orange", "green", "red", "purple"]
        )
        axes[0, 0].set_title("Accuracy Comparison")
        axes[0, 0].set_ylabel("Accuracy (%)")
        axes[0, 0].tick_params(axis="x", rotation=45)

        # Speedup comparison
        axes[0, 1].bar(
            methods, speedups, color=["blue", "orange", "green", "red", "purple"]
        )
        axes[0, 1].set_title("Inference Speedup")
        axes[0, 1].set_ylabel("Speedup (x)")
        axes[0, 1].tick_params(axis="x", rotation=45)

        # Compression ratio
        axes[1, 0].bar(
            methods,
            compression_ratios,
            color=["blue", "orange", "green", "red", "purple"],
        )
        axes[1, 0].set_title("Compression Ratio")
        axes[1, 0].set_ylabel("Compression Ratio (x)")
        axes[1, 0].tick_params(axis="x", rotation=45)

        # Size reduction
        axes[1, 1].bar(
            methods, size_reductions, color=["blue", "orange", "green", "red", "purple"]
        )
        axes[1, 1].set_title("Size Reduction")
        axes[1, 1].set_ylabel("Size Reduction (%)")
        axes[1, 1].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        plot_path = "../result/quantization_comparison.png"
        plt.savefig(plot_path)
        print(f"Comparison plot saved as: {plot_path}")
        plt.show()


def load_model(model_path="../result/mnist_model.pth"):
    """Load the trained model"""
    device = torch.device("cpu")  # Force CPU for quantization compatibility
    model = MNISTModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device


def load_datasets():
    """Load test and calibration datasets"""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    # Test dataset
    test_dataset = torchvision.datasets.MNIST(
        root="../result/data", train=False, download=True, transform=transform
    )

    # Calibration dataset (subset of training data)
    calibration_dataset = torchvision.datasets.MNIST(
        root="../result/data", train=True, download=True, transform=transform
    )
    calibration_subset = torch.utils.data.Subset(calibration_dataset, list(range(1000)))

    # Training dataset for QAT
    train_dataset = torchvision.datasets.MNIST(
        root="../result/data", train=True, download=True, transform=transform
    )
    train_subset = torch.utils.data.Subset(train_dataset, list(range(2000)))

    return test_dataset, calibration_subset, train_subset


def main():
    """Main function for advanced quantization comparison"""
    try:
        print("Advanced MNIST Model Quantization")
        print("=" * 50)

        # Load model and datasets
        print("Loading model and datasets...")
        model_fp32, device = load_model()
        test_dataset, calibration_dataset, train_dataset = load_datasets()

        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        calibration_loader = DataLoader(
            calibration_dataset, batch_size=64, shuffle=False
        )
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

        print(f"Loaded {len(test_dataset)} test images")
        print(f"Loaded {len(calibration_dataset)} calibration images")
        print(f"Loaded {len(train_dataset)} training images for QAT")

        # Initialize advanced quantizer
        quantizer = AdvancedQuantizer(model_fp32, device)

        # Evaluate baseline FP32 model
        print("\n" + "=" * 50)
        print("BASELINE FP32 MODEL")
        print("=" * 50)

        fp32_accuracy = quantizer.evaluate_model(model_fp32, test_loader)
        print(f"FP32 Model Accuracy: {fp32_accuracy:.2f}%")

        # Test different quantization configurations
        print("\n" + "=" * 50)
        print("QUANTIZATION CONFIGURATIONS")
        print("=" * 50)

        results = {}

        # Configuration 1: Default symmetric
        model_symmetric = quantizer.quantize_static_with_config(
            calibration_loader, qconfig_type="fbgemm", symmetric=True
        )
        results["Symmetric"] = quantizer.evaluate_quantization_effect(
            model_symmetric, test_loader, "Symmetric Quantization"
        )

        # Configuration 2: Asymmetric
        model_asymmetric = quantizer.quantize_static_with_config(
            calibration_loader, qconfig_type="fbgemm", symmetric=False
        )
        results["Asymmetric"] = quantizer.evaluate_quantization_effect(
            model_asymmetric, test_loader, "Asymmetric Quantization"
        )

        # Configuration 3: QNNPack (for mobile)
        try:
            model_qnnpack = quantizer.quantize_static_with_config(
                calibration_loader, qconfig_type="qnnpack", symmetric=True
            )
            results["QNNPack"] = quantizer.evaluate_quantization_effect(
                model_qnnpack, test_loader, "QNNPack Quantization"
            )
        except Exception as e:
            print(f"QNNPack quantization failed: {e}")

        # Configuration 4: Quantization-Aware Training
        model_qat = quantizer.quantize_qat(train_loader, num_epochs=3)
        results["QAT"] = quantizer.evaluate_quantization_effect(
            model_qat, test_loader, "Quantization-Aware Training"
        )

        # Print comprehensive results
        print("\n" + "=" * 80)
        print("QUANTIZATION RESULTS SUMMARY")
        print("=" * 80)

        print(
            f"{'Method':<20} {'Accuracy':<10} {'Speedup':<10} {'Compression':<12} {'Size Reduction':<15}"
        )
        print("-" * 80)

        for method, result in results.items():
            print(
                f"{method:<20} {result['accuracy']:<10.2f} {result['speedup']:<10.2f}x "
                f"{result['compression_ratio']:<12.2f}x {result['size_reduction']:<15.2f}%"
            )

        # Plot results
        quantizer.plot_comparison_results(results)

        # Save best model
        print("\n" + "=" * 50)
        print("SAVING QUANTIZED MODELS")
        print("=" * 50)

        os.makedirs("../result", exist_ok=True)

        # Find best model based on accuracy
        best_method = max(results.keys(), key=lambda x: results[x]["accuracy"])
        best_model = None

        if best_method == "Symmetric":
            best_model = model_symmetric
        elif best_method == "Asymmetric":
            best_model = model_asymmetric
        elif best_method == "QNNPack":
            best_model = model_qnnpack
        elif best_method == "QAT":
            best_model = model_qat

        if best_model:
            best_model_path = (
                f"../result/mnist_model_advanced_{best_method.lower()}.pth"
            )
            torch.save(best_model.state_dict(), best_model_path)
            print(f"Best model ({best_method}) saved as: {best_model_path}")

        # Save all models
        for method, result in results.items():
            if method == "Symmetric":
                torch.save(
                    model_symmetric.state_dict(), f"../result/mnist_model_symmetric.pth"
                )
            elif method == "Asymmetric":
                torch.save(
                    model_asymmetric.state_dict(),
                    f"../result/mnist_model_asymmetric.pth",
                )
            elif method == "QNNPack" and "model_qnnpack" in locals():
                torch.save(
                    model_qnnpack.state_dict(), f"../result/mnist_model_qnnpack.pth"
                )
            elif method == "QAT":
                torch.save(model_qat.state_dict(), f"../result/mnist_model_qat.pth")

        print("All quantized models saved successfully!")

        # Final recommendations
        print("\n" + "=" * 50)
        print("RECOMMENDATIONS")
        print("=" * 50)

        accuracy_drops = {
            method: fp32_accuracy - result["accuracy"]
            for method, result in results.items()
        }
        best_accuracy_method = min(
            accuracy_drops.keys(), key=lambda x: accuracy_drops[x]
        )

        print(
            f"Best accuracy preservation: {best_accuracy_method} (drop: {accuracy_drops[best_accuracy_method]:.2f}%)"
        )
        print(
            f"Highest speedup: {max(results.keys(), key=lambda x: results[x]['speedup'])}"
        )
        print(
            f"Best compression: {max(results.keys(), key=lambda x: results[x]['compression_ratio'])}"
        )

        print(f"\n🎉 Advanced quantization analysis completed successfully!")

    except FileNotFoundError:
        print("Error: Model file not found. Please train the model first.")
    except Exception as e:
        print(f"Error during advanced quantization: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
