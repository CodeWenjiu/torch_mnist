import os
import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms


def get_model_dir():
    """Get the model directory path"""
    return os.path.join("result", "model")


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


def load_model(model_path="./result/model/mnist_model.pth"):
    """Load the trained model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    image, true_label, predicted_digit, confidence, probabilities
):
    """Display the image and prediction results"""
    plt.figure(figsize=(12, 5))

    # Display the image
    plt.subplot(1, 2, 1)
    plt.imshow(image.squeeze(), cmap="gray")
    plt.title(f"True Label: {true_label}\nPredicted: {predicted_digit}")
    plt.axis("off")

    # Display confidence probabilities
    plt.subplot(1, 2, 2)
    digits = list(range(10))
    colors = ["red" if i == predicted_digit else "blue" for i in digits]
    bars = plt.bar(digits, probabilities, color=colors, alpha=0.7)
    plt.xlabel("Digit")
    plt.ylabel("Probability")
    plt.title(f"Prediction Confidence: {confidence:.4f} ({confidence * 100:.2f}%)")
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


def main():
    """Main inference function - uses random MNIST test images"""
    try:
        # Load model
        print("Loading model...")
        model, device = load_model()
        print(f"Model loaded successfully on {device}")

        # Load test dataset
        print("Loading MNIST test dataset...")
        test_dataset = load_test_dataset()
        print(f"Loaded {len(test_dataset)} test images")

        # Get random test image
        image_tensor, true_label, index = get_random_test_image(test_dataset)
        print(f"Selected test image #{index} with true label: {true_label}")

        # Make prediction
        print("Making prediction...")
        predicted_digit, confidence, probabilities = predict_digit(
            model, device, image_tensor.unsqueeze(0)
        )

        # Display results
        print("\nPrediction Results:")
        print(f"True Label: {true_label}")
        print(f"Predicted Digit: {predicted_digit}")
        print(f"Confidence: {confidence:.4f} ({confidence * 100:.2f}%)")
        print(f"Correct: {'✓' if predicted_digit == true_label else '✗'}")

        # Display detailed probabilities
        print("\nDetailed Probabilities:")
        for digit, prob in enumerate(probabilities):
            marker = " ← PREDICTED" if digit == predicted_digit else ""
            print(f"  Digit {digit}: {prob:.4f} ({prob * 100:.2f}%){marker}")

        # Visualize results
        display_prediction_results(
            image_tensor, true_label, predicted_digit, confidence, probabilities
        )

        # Ask if user wants to try another image
        while True:
            try_again = (
                input("\nWould you like to try another random image? (y/n): ")
                .strip()
                .lower()
            )
            if try_again in ["y", "yes"]:
                # Get another random test image
                image_tensor, true_label, index = get_random_test_image(test_dataset)
                print(f"\nSelected test image #{index} with true label: {true_label}")

                # Make prediction
                predicted_digit, confidence, probabilities = predict_digit(
                    model, device, image_tensor.unsqueeze(0)
                )

                # Display results
                print("Prediction Results:")
                print(f"True Label: {true_label}")
                print(f"Predicted Digit: {predicted_digit}")
                print(f"Confidence: {confidence:.4f} ({confidence * 100:.2f}%)")
                print(f"Correct: {'✓' if predicted_digit == true_label else '✗'}")

                # Visualize results
                display_prediction_results(
                    image_tensor, true_label, predicted_digit, confidence, probabilities
                )
            else:
                print("Goodbye!")
                break

    except FileNotFoundError:
        print(
            "Error: Model file './result/model/mnist_model.pth' not found. Please train the model first."
        )
    except Exception as e:
        print(f"Error during inference: {e}")


if __name__ == "__main__":
    main()
