import json
import struct
from pathlib import Path

import numpy as np
from torchvision import datasets, transforms


def load_quantized_parameters(param_dir="./result"):
    """
    Load quantized model parameters from extracted files
    """
    param_dir = Path(param_dir)

    # Load quantization parameters for each layer
    layers = ["fc1", "fc2", "fc3"]
    parameters = {}

    for layer in layers:
        # Load quantization parameters
        quant_file = param_dir / f"{layer}_quant_params.json"
        with open(quant_file, "r") as f:
            quant_params = json.load(f)

        # Load weights (INT8)
        weight_file = param_dir / f"{layer}_weights.bin"
        with open(weight_file, "rb") as f:
            weight_data = f.read()
            # Convert to numpy array
            weights = np.frombuffer(weight_data, dtype=np.int8)
            # Reshape based on layer dimensions
            weights = weights.reshape(
                quant_params["output_features"], quant_params["input_features"]
            )

        # Load bias (INT32)
        bias_file = param_dir / f"{layer}_bias_int32.bin"
        with open(bias_file, "rb") as f:
            bias_data = f.read()
            bias = np.frombuffer(bias_data, dtype=np.int32)

        parameters[layer] = {
            "weights": weights,
            "bias": bias,
            "weight_scale": quant_params["scale"],
            "bias_scale": quant_params["bias_scale"],
            "zero_point": quant_params["zero_point"],
            "input_features": quant_params["input_features"],
            "output_features": quant_params["output_features"],
        }

    return parameters


def dequantize_weight(q_weight, scale, zero_point):
    """
    Dequantize INT8 weight to FP32
    """
    return (q_weight.astype(np.float32) - zero_point) * scale


def dequantize_bias(q_bias, scale):
    """
    Dequantize INT32 bias to FP32
    """
    return q_bias.astype(np.float32) * scale


def relu(x):
    """
    ReLU activation function
    """
    return np.maximum(0, x)


def quantized_matmul(weights, bias, input_vec, weight_scale, bias_scale, zero_point):
    """
    Perform quantized matrix multiplication
    """
    # Dequantize weights and bias
    weights_fp32 = dequantize_weight(weights, weight_scale, zero_point)
    bias_fp32 = dequantize_bias(bias, bias_scale)

    # Matrix multiplication
    output = np.dot(weights_fp32, input_vec) + bias_fp32

    return output


def forward_pass(input_image, parameters):
    """
    Perform forward pass through the quantized model
    """
    # Flatten input image
    x = input_image.flatten().astype(np.float32)

    # Layer 1: fc1
    fc1_params = parameters["fc1"]
    x = quantized_matmul(
        fc1_params["weights"],
        fc1_params["bias"],
        x,
        fc1_params["weight_scale"],
        fc1_params["bias_scale"],
        fc1_params["zero_point"],
    )
    x = relu(x)

    # Layer 2: fc2
    fc2_params = parameters["fc2"]
    x = quantized_matmul(
        fc2_params["weights"],
        fc2_params["bias"],
        x,
        fc2_params["weight_scale"],
        fc2_params["bias_scale"],
        fc2_params["zero_point"],
    )
    x = relu(x)

    # Layer 3: fc3 (output layer)
    fc3_params = parameters["fc3"]
    x = quantized_matmul(
        fc3_params["weights"],
        fc3_params["bias"],
        x,
        fc3_params["weight_scale"],
        fc3_params["bias_scale"],
        fc3_params["zero_point"],
    )

    # Apply softmax to get probabilities
    x = np.exp(x - np.max(x))  # Numerical stability
    probabilities = x / np.sum(x)

    return probabilities


def load_mnist_test_set():
    """
    Load MNIST test dataset
    """
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    test_dataset = datasets.MNIST(
        "./result/data", train=False, download=True, transform=transform
    )

    return test_dataset


def batch_test_parameters(parameters, num_samples=1000, random_seed=42):
    """
    Perform batch testing on MNIST test set
    """
    print("Loading MNIST test dataset...")
    test_dataset = load_mnist_test_set()

    # Set random seed for reproducibility
    np.random.seed(random_seed)

    # Randomly select samples
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)

    print(f"Testing {num_samples} random samples...")

    correct_predictions = 0
    confidence_scores = []
    failed_samples = []

    for i, idx in enumerate(indices):
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{num_samples} samples...")

        image, true_label = test_dataset[idx]
        image_np = image.numpy()

        # Perform inference
        probabilities = forward_pass(image_np, parameters)
        predicted_label = np.argmax(probabilities)
        confidence = probabilities[predicted_label]

        confidence_scores.append(confidence)

        if predicted_label == true_label:
            correct_predictions += 1
        else:
            failed_samples.append(
                {
                    "index": idx,
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "confidence": confidence,
                    "probabilities": probabilities.tolist(),
                }
            )

    accuracy = correct_predictions / num_samples
    avg_confidence = np.mean(confidence_scores)

    return {
        "accuracy": accuracy,
        "avg_confidence": avg_confidence,
        "total_samples": num_samples,
        "correct_predictions": correct_predictions,
        "failed_samples": failed_samples,
        "confidence_scores": confidence_scores,
    }


def compare_with_original_model(parameters, num_samples=100):
    """
    Compare parameter-based inference with original quantized model
    """
    try:
        import torch

        from inference_quantized import load_quantized_model

        print("Loading original quantized model for comparison...")
        original_model, device = load_quantized_model()
        original_model.eval()

        test_dataset = load_mnist_test_set()
        indices = np.random.choice(len(test_dataset), num_samples, replace=False)

        matching_predictions = 0
        probability_diffs = []

        for i, idx in enumerate(indices):
            if (i + 1) % 20 == 0:
                print(f"  Comparing {i + 1}/{num_samples} samples...")

            image, true_label = test_dataset[idx]
            image_np = image.numpy()

            # Parameter-based inference
            param_probs = forward_pass(image_np, parameters)
            param_pred = np.argmax(param_probs)

            # Original model inference
            image_tensor = torch.from_numpy(image_np).unsqueeze(0)
            with torch.no_grad():
                original_output = original_model(image_tensor)
                original_probs = torch.softmax(original_output, dim=1).numpy()[0]
                original_pred = np.argmax(original_probs)

            # Check if predictions match
            if param_pred == original_pred:
                matching_predictions += 1

            # Calculate probability differences
            max_diff = np.max(np.abs(param_probs - original_probs))
            probability_diffs.append(max_diff)

        match_rate = matching_predictions / num_samples
        avg_prob_diff = np.mean(probability_diffs)
        max_prob_diff = np.max(probability_diffs)

        return {
            "match_rate": match_rate,
            "avg_probability_difference": avg_prob_diff,
            "max_probability_difference": max_prob_diff,
            "total_comparisons": num_samples,
            "matching_predictions": matching_predictions,
        }

    except Exception as e:
        print(f"Could not compare with original model: {e}")
        return None


def print_results(results):
    """
    Print batch testing results
    """
    print("\n" + "=" * 60)
    print("BATCH TESTING RESULTS")
    print("=" * 60)

    print(f"Total samples tested: {results['total_samples']}")
    print(f"Correct predictions: {results['correct_predictions']}")
    print(f"Accuracy: {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)")
    print(f"Average confidence: {results['avg_confidence']:.4f}")

    if results["failed_samples"]:
        print(f"\nFailed predictions: {len(results['failed_samples'])}")
        print("\nFirst 5 failed samples:")
        for i, sample in enumerate(results["failed_samples"][:5]):
            print(
                f"  Sample #{sample['index']}: True={sample['true_label']}, "
                f"Predicted={sample['predicted_label']}, "
                f"Confidence={sample['confidence']:.4f}"
            )

    # Confidence distribution
    conf_scores = results["confidence_scores"]
    high_conf = len([c for c in conf_scores if c > 0.9])
    medium_conf = len([c for c in conf_scores if 0.7 < c <= 0.9])
    low_conf = len([c for c in conf_scores if c <= 0.7])

    print(f"\nConfidence Distribution:")
    print(
        f"  High (>0.9): {high_conf} samples ({high_conf / len(conf_scores) * 100:.1f}%)"
    )
    print(
        f"  Medium (0.7-0.9): {medium_conf} samples ({medium_conf / len(conf_scores) * 100:.1f}%)"
    )
    print(
        f"  Low (≤0.7): {low_conf} samples ({low_conf / len(conf_scores) * 100:.1f}%)"
    )


def main():
    """
    Main function for batch testing parameter-based inference
    """
    print("=" * 60)
    print("BATCH TESTING: Parameter-Based Inference")
    print("=" * 60)

    # Load parameters
    print("Loading quantized parameters...")
    parameters = load_quantized_parameters()
    print("✓ Parameters loaded successfully")

    # Perform batch testing
    print("\nPerforming batch testing...")
    results = batch_test_parameters(parameters, num_samples=1000)

    # Print results
    print_results(results)

    # Compare with original model
    print("\n" + "=" * 40)
    print("COMPARISON WITH ORIGINAL MODEL")
    print("=" * 40)

    comparison_results = compare_with_original_model(parameters, num_samples=100)

    if comparison_results:
        print(
            f"Prediction match rate: {comparison_results['match_rate']:.4f} "
            f"({comparison_results['match_rate'] * 100:.2f}%)"
        )
        print(
            f"Average probability difference: {comparison_results['avg_probability_difference']:.6f}"
        )
        print(
            f"Maximum probability difference: {comparison_results['max_probability_difference']:.6f}"
        )

        if comparison_results["match_rate"] == 1.0:
            print(
                "✓ PERFECT MATCH: Parameter-based inference produces identical results!"
            )
        elif comparison_results["match_rate"] > 0.95:
            print("✓ EXCELLENT MATCH: Parameter-based inference is highly accurate!")
        elif comparison_results["match_rate"] > 0.9:
            print("✓ GOOD MATCH: Parameter-based inference is working well!")
        else:
            print("⚠ WARNING: Significant differences detected!")
    else:
        print("Comparison with original model unavailable")

    print("\n" + "=" * 60)
    print("Batch testing completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
