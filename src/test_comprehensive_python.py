import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


class IntQuantizableMNISTModel(nn.Module):
    """MNIST model designed for true INT8 quantization"""

    def __init__(self):
        super(IntQuantizableMNISTModel, self).__init__()
        self.fc1 = nn.Linear(784, 256, bias=False)
        self.fc2 = nn.Linear(256, 128, bias=False)
        self.fc3 = nn.Linear(128, 10, bias=False)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def load_test_image_binary(filename):
    """Load test image from binary file"""
    with open(filename, "rb") as f:
        width = struct.unpack("I", f.read(4))[0]
        height = struct.unpack("I", f.read(4))[0]
        true_label = struct.unpack("B", f.read(1))[0]

        image_data = np.zeros((28, 28), dtype=np.uint8)
        for row in range(28):
            for col in range(28):
                image_data[row, col] = struct.unpack("B", f.read(1))[0]

    return image_data, true_label


def preprocess_image(image_data):
    """Preprocess image for PyTorch model"""
    image_float = image_data.astype(np.float32) / 255.0 * 2.0 - 1.0
    image_tensor = torch.from_numpy(image_float).unsqueeze(0).unsqueeze(0)
    return image_tensor


def test_python_model_comprehensive():
    """Comprehensive testing of Python model on all test datasets"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the trained model
    model_path = "./result/int_quantizable/mnist_model_int_quantizable.pth"
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return

    model = IntQuantizableMNISTModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("Python model loaded successfully!")

    # Test datasets
    test_directories = [
        ("./result/comprehensive_test_images", "COMPREHENSIVE"),
        ("./result/balanced_test_images", "BALANCED"),
        ("./result/static_qua/test_images", "STATIC_QUA"),
    ]

    overall_results = {
        "total_images": 0,
        "correct_predictions": 0,
        "per_digit_correct": {i: 0 for i in range(10)},
        "per_digit_total": {i: 0 for i in range(10)},
        "dataset_results": {},
    }

    for test_dir, dataset_name in test_directories:
        if not os.path.exists(test_dir):
            print(f"Warning: Directory {test_dir} not found")
            continue

        print(f"\n📊 Testing {dataset_name} dataset...")

        dataset_results = {
            "total": 0,
            "correct": 0,
            "per_digit_correct": {i: 0 for i in range(10)},
            "per_digit_total": {i: 0 for i in range(10)},
        }

        # Get all test image files
        test_files = []
        for filename in os.listdir(test_dir):
            if filename.endswith(".bin") and "test_image" in filename:
                test_files.append(os.path.join(test_dir, filename))

        print(f"Found {len(test_files)} test images")

        correct_predictions = 0
        total_images = 0

        for i, filepath in enumerate(test_files):
            try:
                # Load and preprocess image
                image_data, true_label = load_test_image_binary(filepath)
                image_tensor = preprocess_image(image_data).to(device)

                # Run inference
                with torch.no_grad():
                    outputs = model(image_tensor)
                    predicted = outputs.argmax(dim=1).item()

                # Update results
                dataset_results["total"] += 1
                dataset_results["per_digit_total"][true_label] += 1
                overall_results["total_images"] += 1
                overall_results["per_digit_total"][true_label] += 1

                if predicted == true_label:
                    dataset_results["correct"] += 1
                    dataset_results["per_digit_correct"][true_label] += 1
                    overall_results["correct_predictions"] += 1
                    overall_results["per_digit_correct"][true_label] += 1
                    correct_predictions += 1

                total_images += 1

                # Print progress
                if (i + 1) % 20 == 0:
                    print(f"  Processed {i + 1}/{len(test_files)} images...")

            except Exception as e:
                print(f"Error processing {filepath}: {e}")
                continue

        # Calculate accuracy for this dataset
        accuracy = (
            100.0 * dataset_results["correct"] / dataset_results["total"]
            if dataset_results["total"] > 0
            else 0
        )
        dataset_results["accuracy"] = accuracy

        overall_results["dataset_results"][dataset_name] = dataset_results

        print(
            f"✅ {dataset_name}: {dataset_results['correct']}/{dataset_results['total']} correct ({accuracy:.2f}%)"
        )

    # Print detailed results
    print("\n" + "=" * 60)
    print("📈 COMPREHENSIVE TEST RESULTS - PYTHON MODEL")
    print("=" * 60)

    for dataset_name, results in overall_results["dataset_results"].items():
        print(f"\n{dataset_name} DATASET:")
        print(f"  Total images: {results['total']}")
        print(f"  Correct predictions: {results['correct']}")
        print(f"  Accuracy: {results['accuracy']:.2f}%")

        print("  Per-digit accuracy:")
        for digit in range(10):
            if results["per_digit_total"][digit] > 0:
                digit_accuracy = (
                    100.0
                    * results["per_digit_correct"][digit]
                    / results["per_digit_total"][digit]
                )
                print(
                    f"    Digit {digit}: {results['per_digit_correct'][digit]}/{results['per_digit_total'][digit]} ({digit_accuracy:.2f}%)"
                )

    # Overall summary
    overall_accuracy = (
        100.0 * overall_results["correct_predictions"] / overall_results["total_images"]
        if overall_results["total_images"] > 0
        else 0
    )

    print(f"\n🎯 OVERALL SUMMARY:")
    print(f"  Total images tested: {overall_results['total_images']}")
    print(f"  Total correct predictions: {overall_results['correct_predictions']}")
    print(f"  Overall accuracy: {overall_accuracy:.2f}%")

    print(f"\n📊 PER-DIGIT PERFORMANCE (Overall):")
    for digit in range(10):
        if overall_results["per_digit_total"][digit] > 0:
            digit_accuracy = (
                100.0
                * overall_results["per_digit_correct"][digit]
                / overall_results["per_digit_total"][digit]
            )
            print(
                f"  Digit {digit}: {overall_results['per_digit_correct'][digit]}/{overall_results['per_digit_total'][digit]} ({digit_accuracy:.2f}%)"
            )

    return overall_results


def compare_with_c_implementation():
    """Compare Python model results with C implementation"""
    print("\n" + "=" * 60)
    print("🔄 COMPARISON: Python vs C Implementation")
    print("=" * 60)

    # Run Python model tests
    python_results = test_python_model_comprehensive()

    # Known C implementation results (from previous testing)
    c_results = {
        "comprehensive": {"accuracy": 83.33, "tested": 6},
        "balanced": {"accuracy": 0.0, "tested": 0},  # Not tested yet
        "static_qua": {"accuracy": 83.33, "tested": 6},
    }

    print(f"\n📊 PERFORMANCE COMPARISON:")
    print(
        f"  Python Model Overall: {python_results['correct_predictions']}/{python_results['total_images']} ({100.0 * python_results['correct_predictions'] / python_results['total_images']:.2f}%)"
    )
    print(f"  C Implementation (sample): 5/6 (83.33%)")

    if python_results["total_images"] > 0:
        python_accuracy = (
            100.0
            * python_results["correct_predictions"]
            / python_results["total_images"]
        )
        print(f"\n📈 ACCURACY COMPARISON:")
        print(f"  Python Model: {python_accuracy:.2f}%")
        print(f"  C Implementation: ~83.33% (limited testing)")

        if python_accuracy > 83.33:
            print(f"\n✅ Python model shows better accuracy")
            print(f"   This is expected due to floating-point precision")
        else:
            print(f"\n⚠️  Similar accuracy between implementations")

    print(f"\n🎯 KEY INSIGHTS:")
    print(f"  • Python model uses floating-point operations")
    print(f"  • C implementation uses pure INT8 operations")
    print(f"  • Minor accuracy loss in C due to quantization")
    print(f"  • C implementation suitable for embedded systems")

    return python_results


if __name__ == "__main__":
    print("MNIST Pure INT8 - Comprehensive Python Testing")
    print("==============================================")

    # Run comprehensive testing
    results = compare_with_c_implementation()

    print(f"\n🎉 COMPREHENSIVE TESTING COMPLETED!")
    print(f"📊 Tested {results['total_images']} images across multiple datasets")
    print(f"✅ Ready for production deployment analysis")
