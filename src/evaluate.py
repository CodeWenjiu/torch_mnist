import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets.vision import os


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


def evaluate_model(model, device, test_loader):
    """Evaluate model on entire test set"""
    model.eval()
    all_predictions = []
    all_labels = []
    all_confidences = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_confidences.extend(confidence.cpu().numpy())

    return np.array(all_predictions), np.array(all_labels), np.array(all_confidences)


def calculate_metrics(predictions, labels, confidences):
    """Calculate evaluation metrics"""
    accuracy = np.mean(predictions == labels)

    # Per-class accuracy
    class_accuracy = {}
    for digit in range(10):
        mask = labels == digit
        if np.sum(mask) > 0:
            class_accuracy[digit] = np.mean(predictions[mask] == digit)

    # Confusion matrix
    confusion_matrix = np.zeros((10, 10), dtype=int)
    for true_label, pred_label in zip(labels, predictions):
        confusion_matrix[true_label, pred_label] += 1

    # Average confidence for correct and incorrect predictions
    correct_mask = predictions == labels
    avg_confidence_correct = (
        np.mean(confidences[correct_mask]) if np.sum(correct_mask) > 0 else 0
    )
    avg_confidence_incorrect = (
        np.mean(confidences[~correct_mask]) if np.sum(~correct_mask) > 0 else 0
    )

    return {
        "accuracy": accuracy,
        "class_accuracy": class_accuracy,
        "confusion_matrix": confusion_matrix,
        "avg_confidence_correct": avg_confidence_correct,
        "avg_confidence_incorrect": avg_confidence_incorrect,
        "total_samples": len(labels),
    }


def plot_confusion_matrix(confusion_matrix):
    """Plot confusion matrix"""
    plt.figure(figsize=(10, 8))
    plt.imshow(confusion_matrix, cmap="Blues", interpolation="nearest")
    plt.colorbar()
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")

    # Add text annotations
    for i in range(10):
        for j in range(10):
            plt.text(
                j,
                i,
                str(confusion_matrix[i, j]),
                ha="center",
                va="center",
                color="white"
                if confusion_matrix[i, j] > confusion_matrix.max() / 2
                else "black",
            )

    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.tight_layout()
    return plt.gcf()


def plot_class_accuracy(class_accuracy):
    """Plot per-class accuracy"""
    plt.figure(figsize=(12, 6))

    digits = list(class_accuracy.keys())
    accuracies = [class_accuracy[d] * 100 for d in digits]

    bars = plt.bar(digits, accuracies, color="skyblue", alpha=0.7)
    plt.xlabel("Digit")
    plt.ylabel("Accuracy (%)")
    plt.title("Per-Class Accuracy")
    plt.xticks(digits)
    plt.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.5,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
        )

    plt.ylim(0, 100)
    plt.tight_layout()
    return plt.gcf()


def plot_confidence_distribution(confidences, correct_mask):
    """Plot confidence distribution for correct and incorrect predictions"""
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.hist(
        confidences[correct_mask] * 100,
        bins=20,
        alpha=0.7,
        color="green",
        label="Correct",
    )
    plt.hist(
        confidences[~correct_mask] * 100,
        bins=20,
        alpha=0.7,
        color="red",
        label="Incorrect",
    )
    plt.xlabel("Confidence (%)")
    plt.ylabel("Count")
    plt.title("Confidence Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    correct_counts, correct_bins = np.histogram(
        confidences[correct_mask] * 100, bins=20
    )
    incorrect_counts, incorrect_bins = np.histogram(
        confidences[~correct_mask] * 100, bins=20
    )

    plt.plot(correct_bins[:-1], correct_counts, "g-", linewidth=2, label="Correct")
    plt.plot(
        incorrect_bins[:-1], incorrect_counts, "r-", linewidth=2, label="Incorrect"
    )
    plt.xlabel("Confidence (%)")
    plt.ylabel("Count")
    plt.title("Confidence Distribution (Lines)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    return plt.gcf()


def print_detailed_report(metrics):
    """Print detailed evaluation report"""
    print("=" * 60)
    print("MNIST MODEL EVALUATION REPORT")
    print("=" * 60)

    print(f"\nOverall Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Total Samples: {metrics['total_samples']:,}")
    print(
        f"Correct Predictions: {int(metrics['accuracy'] * metrics['total_samples']):,}"
    )
    print(
        f"Wrong Predictions: {int((1 - metrics['accuracy']) * metrics['total_samples']):,}"
    )

    print("\nAverage Confidence:")
    print(f"  Correct predictions: {metrics['avg_confidence_correct'] * 100:.2f}%")
    print(f"  Incorrect predictions: {metrics['avg_confidence_incorrect'] * 100:.2f}%")

    print("\nPer-Class Accuracy:")
    for digit in range(10):
        acc = metrics["class_accuracy"].get(digit, 0) * 100
        print(f"  Digit {digit}: {acc:.2f}%")

    print("\nConfusion Matrix Summary:")
    for i in range(10):
        correct = metrics["confusion_matrix"][i, i]
        total = np.sum(metrics["confusion_matrix"][i, :])
        accuracy = correct / total if total > 0 else 0
        print(f"  Digit {i}: {correct}/{total} ({accuracy * 100:.1f}%)")

    # Most common misclassifications
    misclassifications = []
    for i in range(10):
        for j in range(10):
            if i != j and metrics["confusion_matrix"][i, j] > 0:
                misclassifications.append((i, j, metrics["confusion_matrix"][i, j]))

    misclassifications.sort(key=lambda x: x[2], reverse=True)

    if misclassifications:
        print("\nTop Misclassifications:")
        for true_digit, pred_digit, count in misclassifications[:5]:
            print(f"  {true_digit} → {pred_digit}: {count} times")


def main():
    """Main evaluation function"""
    try:
        # Load model
        print("Loading model...")
        model, device = load_model()
        print(f"Model loaded successfully on {device}")

        # Load test dataset
        print("Loading test dataset...")
        test_dataset = load_test_dataset()
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        print(f"Loaded {len(test_dataset)} test images")

        # Evaluate model
        print("Evaluating model on test set...")
        predictions, labels, confidences = evaluate_model(model, device, test_loader)

        # Calculate metrics
        metrics = calculate_metrics(predictions, labels, confidences)

        # Print report
        print_detailed_report(metrics)

        # Create visualizations
        print("\nGenerating visualizations...")

        # Confusion matrix
        fig1 = plot_confusion_matrix(metrics["confusion_matrix"])
        os.makedirs("./result/model", exist_ok=True)

        fig1.savefig("./result/model/confusion_matrix.png")
        print("Saved confusion matrix to './result/model/confusion_matrix.png'")

        # Class accuracy
        fig2 = plot_class_accuracy(metrics["class_accuracy"])
        fig2.savefig("./result/model/class_accuracy.png")
        print("Saved class accuracy to './result/model/class_accuracy.png'")

        # Confidence distribution
        correct_mask = predictions == labels
        fig3 = plot_confidence_distribution(confidences, correct_mask)
        fig3.savefig("./result/model/confidence_distribution.png")
        print(
            "Saved confidence distribution to './result/model/confidence_distribution.png'"
        )

        print("\nEvaluation completed!")

    except FileNotFoundError:
        print(
            "Error: Model file './result/model/mnist_model.pth' not found. Please train the model first."
        )
    except Exception as e:
        print(f"Error during evaluation: {e}")


if __name__ == "__main__":
    main()
