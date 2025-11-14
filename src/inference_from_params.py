import json
import struct
from pathlib import Path

import numpy as np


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


def quantize_input(input_fp32, scale, zero_point):
    """
    Quantize input to INT8
    """
    q_input = np.round(input_fp32 / scale + zero_point)
    q_input = np.clip(q_input, -128, 127).astype(np.int8)
    return q_input


def integer_matmul(
    weights_int8,
    bias_int32,
    input_int8,
    weight_scale,
    bias_scale,
    input_scale,
    weight_zero_point,
    input_zero_point,
):
    """
    Perform pure integer matrix multiplication
    """
    # Convert to int32 for computation
    weights_i32 = weights_int8.astype(np.int32)
    input_i32 = input_int8.astype(np.int32)

    # Integer matrix multiplication
    output_int32 = np.dot(weights_i32, input_i32)

    # Adjust for zero points (symmetric quantization simplification)
    # For symmetric quantization with zero_point=0, this term becomes 0
    output_int32 = (
        output_int32
        - weight_zero_point * np.sum(input_i32)
        - input_zero_point * np.sum(weights_i32, axis=1)
        + weight_zero_point * input_zero_point * input_i32.shape[0]
    )

    # Add bias
    output_int32 = output_int32 + bias_int32

    return output_int32


def integer_relu(x_int32):
    """
    Integer ReLU activation function
    """
    return np.maximum(x_int32, 0)


def forward_pass_integer(input_image, parameters, input_scale=1.0 / 255.0):
    """
    Perform forward pass using pure integer computation
    """
    # Flatten input image and normalize to [0,1]
    x_fp32 = input_image.flatten().astype(np.float32) / 255.0

    # Input quantization parameters
    input_zero_point = 0  # Symmetric quantization

    # Quantize input to INT8
    x_int8 = quantize_input(x_fp32, input_scale, input_zero_point)

    # Layer 1: fc1
    fc1_params = parameters["fc1"]
    x_int32 = integer_matmul(
        fc1_params["weights"],
        fc1_params["bias"],
        x_int8,
        fc1_params["weight_scale"],
        fc1_params["bias_scale"],
        input_scale,
        fc1_params["zero_point"],
        input_zero_point,
    )

    # ReLU activation
    x_int32 = integer_relu(x_int32)

    # Dequantize for next layer (simplified - use same scale)
    x_fp32 = x_int32.astype(np.float32) * (fc1_params["weight_scale"] * input_scale)

    # Quantize for next layer
    x_int8 = quantize_input(x_fp32, input_scale, input_zero_point)

    # Layer 2: fc2
    fc2_params = parameters["fc2"]
    x_int32 = integer_matmul(
        fc2_params["weights"],
        fc2_params["bias"],
        x_int8,
        fc2_params["weight_scale"],
        fc2_params["bias_scale"],
        input_scale,
        fc2_params["zero_point"],
        input_zero_point,
    )

    # ReLU activation
    x_int32 = integer_relu(x_int32)

    # Dequantize for next layer
    x_fp32 = x_int32.astype(np.float32) * (fc2_params["weight_scale"] * input_scale)

    # Quantize for next layer
    x_int8 = quantize_input(x_fp32, input_scale, input_zero_point)

    # Layer 3: fc3 (output layer)
    fc3_params = parameters["fc3"]
    x_int32 = integer_matmul(
        fc3_params["weights"],
        fc3_params["bias"],
        x_int8,
        fc3_params["weight_scale"],
        fc3_params["bias_scale"],
        input_scale,
        fc3_params["zero_point"],
        input_zero_point,
    )

    # Final dequantization to get logits
    logits = x_int32.astype(np.float32) * (fc3_params["weight_scale"] * input_scale)

    # Apply softmax to get probabilities
    logits = logits - np.max(logits)  # Numerical stability
    exp_logits = np.exp(logits)
    probabilities = exp_logits / np.sum(exp_logits)

    return probabilities


def load_mnist_sample_from_files():
    """
    Load MNIST sample from raw data files (no PyTorch dependency)
    """
    # MNIST file paths (using test set)
    images_file = "./result/data/MNIST/raw/t10k-images-idx3-ubyte"
    labels_file = "./result/data/MNIST/raw/t10k-labels-idx1-ubyte"

    # Read labels
    with open(labels_file, "rb") as f:
        # Skip magic number and read labels
        f.read(8)  # Skip magic number (4 bytes) and number of items (4 bytes)
        labels = np.frombuffer(f.read(), dtype=np.uint8)

    # Read images
    with open(images_file, "rb") as f:
        # Skip magic number and read dimensions
        f.read(
            16
        )  # Skip magic number (4 bytes), number of images (4 bytes), rows (4 bytes), cols (4 bytes)
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(len(labels), 28, 28)

    # Get random sample
    idx = np.random.randint(0, len(labels))
    image = images[idx]
    label = labels[idx]

    return image, label, idx


def visualize_prediction(image, probabilities, true_label, predicted_label):
    """
    Visualize the prediction result using matplotlib
    """
    try:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Plot image
        ax1.imshow(image, cmap="gray")
        ax1.set_title(f"True Label: {true_label}")
        ax1.axis("off")

        # Plot probabilities
        classes = range(10)
        ax2.bar(classes, probabilities)
        ax2.set_xlabel("Digit Class")
        ax2.set_ylabel("Probability")
        ax2.set_title(
            f"Predicted: {predicted_label} (Confidence: {probabilities[predicted_label]:.3f})"
        )
        ax2.set_xticks(classes)

        # Highlight predicted class
        ax2.patches[predicted_label].set_facecolor("red")

        plt.tight_layout()
        plt.savefig("./result/param_inference_result.png", dpi=150, bbox_inches="tight")
        plt.close()  # Close to avoid display issues
        return True
    except ImportError:
        print("Matplotlib not available, skipping visualization")
        return False


def main():
    """
    Main function to test pure integer inference using extracted parameters
    """
    print("=" * 60)
    print("Pure Integer Inference Using Extracted Parameters")
    print("=" * 60)

    # Load parameters
    print("Loading quantized parameters...")
    parameters = load_quantized_parameters()
    print("✓ Parameters loaded successfully")

    # Load MNIST sample
    print("Loading MNIST test sample...")
    image, true_label, sample_idx = load_mnist_sample_from_files()
    print(f"✓ Loaded sample #{sample_idx}: True label = {true_label}")

    # Perform pure integer inference
    print("Performing pure integer inference...")
    probabilities = forward_pass_integer(image, parameters)
    predicted_label = np.argmax(probabilities)

    print(f"\nInference Results:")
    print(f"  True label: {true_label}")
    print(f"  Predicted: {predicted_label}")
    print(f"  Confidence: {probabilities[predicted_label]:.4f}")
    print(f"  Correct: {'✓' if predicted_label == true_label else '✗'}")

    print(f"\nClass Probabilities:")
    for i, prob in enumerate(probabilities):
        print(f"  {i}: {prob:.6f}")

    # Visualize results
    print("\nGenerating visualization...")
    if visualize_prediction(image, probabilities, true_label, predicted_label):
        print("✓ Visualization saved to: result/param_inference_result.png")
    else:
        print("⚠ Visualization skipped (matplotlib not available)")

    # Batch testing for accuracy
    print("\n" + "=" * 40)
    print("BATCH ACCURACY TEST")
    print("=" * 40)

    print("Testing 100 random samples...")
    correct_predictions = 0
    total_samples = 100

    for i in range(total_samples):
        if (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{total_samples} samples...")

        image, true_label, _ = load_mnist_sample_from_files()
        probabilities = forward_pass_integer(image, parameters)
        predicted_label = np.argmax(probabilities)

        if predicted_label == true_label:
            correct_predictions += 1

    accuracy = correct_predictions / total_samples
    print(f"\nBatch Test Results:")
    print(f"  Total samples: {total_samples}")
    print(f"  Correct predictions: {correct_predictions}")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\n" + "=" * 60)
    print("Pure integer inference test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
