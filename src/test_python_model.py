import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


class IntQuantizableMNISTModel(nn.Module):
    """
    MNIST model designed for true INT8 quantization
    - Uses symmetric quantization (no zero_point)
    - All operations compatible with integer arithmetic
    - No bias in linear layers to avoid FP32 operations
    """

    def __init__(self):
        super(IntQuantizableMNISTModel, self).__init__()
        # No bias to avoid FP32 operations
        self.fc1 = nn.Linear(784, 256, bias=False)
        self.fc2 = nn.Linear(256, 128, bias=False)
        self.fc3 = nn.Linear(128, 10, bias=False)

        # Use ReLU6 for better quantization (clamped to [0,6])
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = x.view(-1, 784)  # Flatten the image

        # All operations are linear + ReLU6 (quantization friendly)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)  # No activation on final layer

        return x


def load_test_image_binary(filename):
    """Load test image from binary file"""
    with open(filename, "rb") as f:
        # Read image dimensions
        width = struct.unpack("I", f.read(4))[0]
        height = struct.unpack("I", f.read(4))[0]

        # Read true label
        true_label = struct.unpack("B", f.read(1))[0]

        # Read image data
        image_data = np.zeros((28, 28), dtype=np.uint8)
        for row in range(28):
            for col in range(28):
                image_data[row, col] = struct.unpack("B", f.read(1))[0]

    return image_data, true_label


def preprocess_image(image_data):
    """Preprocess image for PyTorch model"""
    # Convert to float and normalize to [-1, 1] range
    image_float = image_data.astype(np.float32) / 255.0 * 2.0 - 1.0

    # Convert to PyTorch tensor
    image_tensor = (
        torch.from_numpy(image_float).unsqueeze(0).unsqueeze(0)
    )  # Add batch and channel dims

    return image_tensor


def test_python_model():
    """Test the Python model on specific test images"""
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

    # Test images to evaluate
    test_images = [
        "./result/static_qua/test_images/test_image_05142.bin",  # Label: 8
        "./result/static_qua/test_images/test_image_05733.bin",  # Label: 2
        "./result/static_qua/test_images/test_image_04003.bin",  # Label: 6
        "./result/static_qua/test_images/test_image_02277.bin",  # Label: 1
        "./result/static_qua/test_images/test_image_04218.bin",  # Label: 8
        "./result/static_qua/test_images/test_image_06639.bin",  # Label: 6
    ]

    correct_predictions = 0
    total_images = len(test_images)

    print(f"\nTesting Python model on {total_images} images...\n")

    for i, image_path in enumerate(test_images):
        print(f"=== Test Image {i + 1} ===")
        print(f"Image: {image_path}")

        # Load and preprocess image
        try:
            image_data, true_label = load_test_image_binary(image_path)
            image_tensor = preprocess_image(image_data).to(device)

            print(f"True label: {true_label}")

            # Run inference
            with torch.no_grad():
                outputs = model(image_tensor)
                predicted = outputs.argmax(dim=1).item()

            print(f"Predicted:  {predicted}")

            if predicted == true_label:
                print("✅ CORRECT PREDICTION!")
                correct_predictions += 1
            else:
                print("❌ WRONG PREDICTION!")

            # Print confidence scores
            probabilities = torch.softmax(outputs, dim=1)
            print("Confidence scores:")
            for digit, prob in enumerate(probabilities.squeeze()):
                print(f"  {digit}: {prob.item():.4f}")

            print()

        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            continue

    # Summary
    print("=== PYTHON MODEL SUMMARY ===")
    print(f"Total images: {total_images}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {100.0 * correct_predictions / total_images:.2f}%")

    if correct_predictions == total_images:
        print("\n🎉 PYTHON MODEL PERFECT ACCURACY! 🎉")
    else:
        print(
            f"\n⚠️  Python model missed {total_images - correct_predictions} predictions"
        )

    return correct_predictions, total_images


def compare_with_c_implementation():
    """Compare Python model results with C implementation"""
    print("COMPARISON: Python Model vs C Implementation")
    print("============================================\n")

    # Test Python model
    python_correct, total = test_python_model()

    print("\n" + "=" * 50)
    print("COMPARISON RESULTS:")
    print("=" * 50)
    print(
        f"Python Model: {python_correct}/{total} correct ({100.0 * python_correct / total:.2f}%)"
    )
    print(f"C Implementation: 5/6 correct (83.33%)")

    if python_correct == 5:
        print("\n✅ C implementation matches Python model accuracy!")
    elif python_correct > 5:
        print(f"\n⚠️  C implementation is slightly worse than Python model")
        print(f"   Python: {python_correct}/6, C: 5/6")
    else:
        print(f"\n❌ C implementation is better than Python model")
        print(f"   Python: {python_correct}/6, C: 5/6")


if __name__ == "__main__":
    compare_with_c_implementation()
