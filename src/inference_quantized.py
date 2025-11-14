import os
import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def get_model_dir():
    """Get the model directory path"""
    return os.path.join("result", "model")


def get_dynamic_qua_dir():
    """Get the dynamic quantization directory path"""
    return os.path.join("result", "dynamic_qua")


def get_static_qua_dir():
    """Get the static quantization directory path"""
    return os.path.join("result", "static_qua")


def get_data_dir():
    """Get the data directory path"""
    return os.path.join("result", "data")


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


def load_quantized_model(model_path="./result/dynamic_qua/mnist_model_int8.pth"):
    """Load quantized model using torch.load with weights_only=False"""
    device = torch.device("cpu")  # Quantized models work on CPU

    try:
        # Load the entire quantized model with weights_only=False
        model = torch.load(model_path, map_location=device, weights_only=False)
        print(f"Successfully loaded quantized model from {model_path}")
        return model, device
    except Exception as e:
        print(f"Error loading quantized model: {e}")
        return None, device


def load_fp32_model(model_path="./result/model/mnist_model.pth"):
    """Load FP32 model for comparison"""
    device = torch.device("cpu")
    model = MNISTModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device


def load_test_dataset():
    """Load MNIST test dataset"""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    test_dataset = torchvision.datasets.MNIST(
        root="./result/data", train=False, download=True, transform=transform
    )
    return test_dataset


def get_random_test_image(test_dataset):
    """Get a random image from test dataset"""
    index = random.randint(0, len(test_dataset) - 1)
    image, true_label = test_dataset[index]
    return image, true_label, index


def predict_digit(model, device, image_tensor):
    """Predict digit from image tensor"""
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        return (
            predicted.item(),
            confidence.item(),
            probabilities.squeeze().cpu().numpy(),
        )


def display_prediction_results(
    image, true_label, predicted_digit, confidence, probabilities, model_type
):
    """Display the image and prediction results"""
    plt.figure(figsize=(12, 5))

    # Display the image
    plt.subplot(1, 2, 1)
    plt.imshow(image.squeeze(), cmap="gray")
    plt.title(
        f"True Label: {true_label}\nPredicted: {predicted_digit}\nModel: {model_type}"
    )
    plt.axis("off")

    # Display confidence probabilities
    plt.subplot(1, 2, 2)
    digits = list(range(10))
    colors = ["red" if i == predicted_digit else "blue" for i in digits]
    bars = plt.bar(digits, probabilities, color=colors, alpha=0.7)
    plt.xlabel("Digit")
    plt.ylabel("Probability")
    plt.title(f"Confidence: {confidence:.4f} ({confidence * 100:.2f}%)")
    plt.xticks(digits)
    plt.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{prob:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.show()


def compare_models():
    """Compare FP32 and quantized models"""
    print("Loading models for comparison...")

    # Load FP32 model
    model_fp32, device = load_fp32_model()

    # Load quantized model
    model_quantized, _ = load_quantized_model()

    if model_quantized is None:
        print("Failed to load quantized model.")
        return None

    # Load test dataset
    test_dataset = load_test_dataset()

    # Test with same random image
    image_tensor, true_label, index = get_random_test_image(test_dataset)
    print(f"\nTesting with image #{index}, true label: {true_label}")

    # FP32 prediction
    pred_fp32, conf_fp32, probs_fp32 = predict_digit(
        model_fp32, device, image_tensor.unsqueeze(0)
    )

    # Quantized prediction
    pred_quantized, conf_quantized, probs_quantized = predict_digit(
        model_quantized, device, image_tensor.unsqueeze(0)
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    print(f"{'Model':<20} {'Prediction':<12} {'Confidence':<12} {'Correct':<10}")
    print(f"{'-' * 20} {'-' * 12} {'-' * 12} {'-' * 10}")
    print(
        f"{'FP32':<20} {pred_fp32:<12} {conf_fp32:<12.4f} {'✓' if pred_fp32 == true_label else '✗':<10}"
    )
    print(
        f"{'INT8 Quantized':<20} {pred_quantized:<12} {conf_quantized:<12.4f} {'✓' if pred_quantized == true_label else '✗':<10}"
    )

    return (
        image_tensor,
        true_label,
        {
            "fp32": (pred_fp32, conf_fp32, probs_fp32),
            "int8": (pred_quantized, conf_quantized, probs_quantized),
        },
    )


def main():
    """Main inference function for quantized models"""
    print("QUANTIZED MODEL INFERENCE")
    print("=" * 40)

    print("Available options:")
    print("1. Use INT8 Quantized Model")
    print("2. Compare FP32 vs INT8 Models")

    try:
        choice = input("\nSelect option (1/2): ").strip()

        if choice == "2":
            result = compare_models()
            if result is None:
                return

            image, true_label, results = result

            # Display results for both models
            for model_name, (pred, conf, probs) in results.items():
                display_prediction_results(
                    image, true_label, pred, conf, probs, model_name.upper()
                )
                input(f"Press Enter to see {model_name} model results...")
            return

        # Default to quantized model
        model_path = "./result/dynamic_qua/mnist_model_int8.pth"
        model_type = "INT8 Quantized"

        # Load selected model
        print(f"\nLoading {model_type} model...")
        model, device = load_quantized_model(model_path)

        if model is None:
            print(
                "Failed to load quantized model. Please run 'python src/main.py quantize' first."
            )
            return

        # Load test dataset
        print("Loading MNIST test dataset...")
        test_dataset = load_test_dataset()
        print(f"Loaded {len(test_dataset)} test images")

        # Interactive inference loop
        while True:
            # Get random test image
            image_tensor, true_label, index = get_random_test_image(test_dataset)
            print(f"\nSelected test image #{index} with true label: {true_label}")

            # Make prediction
            print("Making prediction...")
            predicted_digit, confidence, probabilities = predict_digit(
                model, device, image_tensor.unsqueeze(0)
            )

            # Display results
            print(f"\nPrediction Results:")
            print(f"True Label: {true_label}")
            print(f"Predicted Digit: {predicted_digit}")
            print(f"Confidence: {confidence:.4f} ({confidence * 100:.2f}%)")
            print(f"Correct: {'✓' if predicted_digit == true_label else '✗'}")

            # Display detailed probabilities
            print(f"\nDetailed Probabilities:")
            for digit, prob in enumerate(probabilities):
                marker = " ← PREDICTED" if digit == predicted_digit else ""
                print(f"  Digit {digit}: {prob:.4f} ({prob * 100:.2f}%){marker}")

            # Visualize results
            display_prediction_results(
                image_tensor,
                true_label,
                predicted_digit,
                confidence,
                probabilities,
                model_type,
            )

            # Ask if user wants to try another image
            try_again = (
                input("\nWould you like to try another random image? (y/n): ")
                .strip()
                .lower()
            )
            if try_again not in ["y", "yes"]:
                print("Goodbye!")
                break

    except FileNotFoundError:
        print(
            "Error: Quantized model file './result/dynamic_qua/mnist_model_int8.pth' not found. Please run 'just quantize-dynamic' first."
        )
    except Exception as e:
        print(f"Error during inference: {e}")


if __name__ == "__main__":
    main()
