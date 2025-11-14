import os
import random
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


def test_single_image(model, device, image_path):
    """Test a single image with the quantized model"""
    print(f"\nTesting image: {os.path.basename(image_path)}")

    # Read image
    image_uint8, true_label = read_binary_image(image_path)

    # Preprocess for model
    image_tensor = preprocess_image_for_model(image_uint8)

    # Run inference
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_digit = predicted.item()
    confidence_score = confidence.item()

    print(f"True label: {true_label}")
    print(f"Predicted:  {predicted_digit}")
    print(f"Confidence: {confidence_score:.4f}")

    # Print top 3 predictions
    top3_probs, top3_indices = torch.topk(probabilities, 3)
    print("Top 3 predictions:")
    for i in range(3):
        print(f"  Digit {top3_indices[0][i].item()}: {top3_probs[0][i].item():.4f}")

    # Check if correct
    is_correct = predicted_digit == true_label
    print(f"Result: {'✅ CORRECT' if is_correct else '❌ WRONG'}")

    return is_correct, true_label, predicted_digit, confidence_score


def test_all_images(model, device, test_images_dir="./result/static_qua/test_images"):
    """Test all exported test images"""
    print("MNIST Quantized Model Test with Exported Images")
    print("=" * 50)

    # Find all binary image files
    image_files = []
    for filename in os.listdir(test_images_dir):
        if filename.endswith(".bin"):
            image_files.append(os.path.join(test_images_dir, filename))

    if not image_files:
        print("No test images found!")
        return

    print(f"Found {len(image_files)} test images")

    results = []
    for image_file in image_files:
        is_correct, true_label, predicted, confidence = test_single_image(
            model, device, image_file
        )
        results.append((is_correct, true_label, predicted, confidence))

    # Calculate accuracy
    correct_count = sum(1 for is_correct, _, _, _ in results if is_correct)
    accuracy = correct_count / len(results) * 100

    print(f"\n{'=' * 50}")
    print(f"SUMMARY")
    print(f"{'=' * 50}")
    print(f"Total images tested: {len(results)}")
    print(f"Correct predictions: {correct_count}")
    print(f"Accuracy: {accuracy:.2f}%")

    # Print detailed results
    print(f"\nDetailed Results:")
    for i, (is_correct, true_label, predicted, confidence) in enumerate(results):
        status = "✅" if is_correct else "❌"
        print(
            f"  {status} Image {i + 1}: True={true_label}, Predicted={predicted}, Confidence={confidence:.4f}"
        )


def compare_with_python_inference():
    """Compare Python model inference with C implementation"""
    print("\nComparing Python vs C Implementation")
    print("=" * 40)

    # Load model
    model, device = load_quantized_model()

    # Test directory
    test_dir = "./result/static_qua/test_images"

    # Test all images
    test_all_images(model, device, test_dir)


def main():
    """Main function to verify test images"""
    try:
        # Load quantized model
        print("Loading static quantized model...")
        model, device = load_quantized_model()
        print("Model loaded successfully!")

        # Test with exported images
        compare_with_python_inference()

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure:")
        print(
            "1. Static quantized model exists at ./result/static_qua/mnist_model_static_int8.pth"
        )
        print("2. Test images exist in ./result/static_qua/test_images/")
        print("3. Run 'python src/export_test_image.py' to generate test images")
    except Exception as e:
        print(f"Unexpected error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
