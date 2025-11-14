import os
import random
import struct

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms


def generate_comprehensive_test_images():
    """Generate comprehensive test images covering all digits and edge cases"""

    # Load MNIST test dataset
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    test_dataset = torchvision.datasets.MNIST(
        root="./result/data", train=False, download=True, transform=transform
    )

    # Create output directory
    output_dir = "./result/comprehensive_test_images"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Generating comprehensive test images in {output_dir}...")

    # Strategy: Generate 10 images per digit (100 total) + edge cases
    images_per_digit = 10
    total_images = images_per_digit * 10

    # Track statistics
    digit_counts = {i: 0 for i in range(10)}
    selected_indices = []

    # First pass: Select diverse examples for each digit
    for digit in range(10):
        # Get all indices for this digit
        digit_indices = [
            i for i, (_, label) in enumerate(test_dataset) if label == digit
        ]

        if len(digit_indices) < images_per_digit:
            print(
                f"Warning: Only {len(digit_indices)} images available for digit {digit}"
            )
            images_per_digit_actual = len(digit_indices)
        else:
            images_per_digit_actual = images_per_digit

        # Select diverse examples (spread across the dataset)
        step = len(digit_indices) // images_per_digit_actual
        selected_digit_indices = digit_indices[::step][:images_per_digit_actual]

        selected_indices.extend(selected_digit_indices)
        digit_counts[digit] = len(selected_digit_indices)

    # Add some edge cases: very dark, very light, noisy images
    edge_case_indices = []

    # Find images with extreme characteristics
    for i, (image_tensor, label) in enumerate(test_dataset):
        image_np = image_tensor.squeeze().numpy()

        # Very dark image (mean < 0.1)
        if image_np.mean() < 0.1 and len(edge_case_indices) < 5:
            edge_case_indices.append(i)

        # Very light image (mean > 0.9)
        elif image_np.mean() > 0.9 and len(edge_case_indices) < 10:
            edge_case_indices.append(i)

        # High contrast image (std > 0.4)
        elif image_np.std() > 0.4 and len(edge_case_indices) < 15:
            edge_case_indices.append(i)

    selected_indices.extend(edge_case_indices)

    print(f"Selected {len(selected_indices)} images for testing")
    print("Digit distribution:")
    for digit, count in digit_counts.items():
        print(f"  Digit {digit}: {count} images")

    # Export selected images
    exported_count = 0
    for idx in selected_indices:
        image_tensor, true_label = test_dataset[idx]

        # Convert to numpy array and denormalize
        image_np = image_tensor.squeeze().numpy()

        # Denormalize: (pixel * 0.3081) + 0.1307
        image_denormalized = (image_np * 0.3081) + 0.1307

        # Convert to uint8 (0-255)
        image_uint8 = (image_denormalized * 255).astype(np.uint8)

        # Export as binary file
        binary_path = os.path.join(output_dir, f"test_image_{idx:05d}.bin")
        with open(binary_path, "wb") as f:
            # Write image dimensions (28x28)
            f.write(struct.pack("II", 28, 28))
            # Write true label
            f.write(struct.pack("B", true_label))
            # Write image data (784 bytes) in row-major order
            for row in range(28):
                for col in range(28):
                    f.write(struct.pack("B", image_uint8[row, col]))

        # Export as text file for verification
        text_path = os.path.join(output_dir, f"test_image_{idx:05d}.txt")
        with open(text_path, "w") as f:
            f.write(f"Image Index: {idx}\n")
            f.write(f"True Label: {true_label}\n")
            f.write("Image Data (28x28):\n")
            for i in range(28):
                for j in range(28):
                    f.write(f"{image_uint8[i, j]:3d} ")
                f.write("\n")

        exported_count += 1

    # Generate test manifest
    manifest_path = os.path.join(output_dir, "test_manifest.csv")
    with open(manifest_path, "w") as f:
        f.write("filename,index,label\n")
        for idx in selected_indices:
            image_tensor, true_label = test_dataset[idx]
            f.write(f"test_image_{idx:05d}.bin,{idx},{true_label}\n")

    print(f"\n✅ Successfully generated {exported_count} test images")
    print(f"📁 Output directory: {output_dir}")
    print(f"📋 Test manifest: {manifest_path}")

    return exported_count


def generate_digit_specific_test_set():
    """Generate a balanced test set with exactly 10 images per digit"""

    # Load MNIST test dataset
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    test_dataset = torchvision.datasets.MNIST(
        root="./result/data", train=False, download=True, transform=transform
    )

    # Create output directory
    output_dir = "./result/balanced_test_images"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Generating balanced test set in {output_dir}...")

    # Select exactly 10 images per digit
    images_per_digit = 10
    selected_indices = []

    for digit in range(10):
        # Get all indices for this digit
        digit_indices = [
            i for i, (_, label) in enumerate(test_dataset) if label == digit
        ]

        if len(digit_indices) < images_per_digit:
            print(
                f"Warning: Only {len(digit_indices)} images available for digit {digit}"
            )
            continue

        # Select first 10 images for this digit
        selected_digit_indices = digit_indices[:images_per_digit]
        selected_indices.extend(selected_digit_indices)

    print(f"Selected {len(selected_indices)} images (10 per digit)")

    # Export selected images
    for idx in selected_indices:
        image_tensor, true_label = test_dataset[idx]

        # Convert to numpy array and denormalize
        image_np = image_tensor.squeeze().numpy()
        image_denormalized = (image_np * 0.3081) + 0.1307
        image_uint8 = (image_denormalized * 255).astype(np.uint8)

        # Export as binary file
        binary_path = os.path.join(output_dir, f"test_image_{idx:05d}.bin")
        with open(binary_path, "wb") as f:
            f.write(struct.pack("II", 28, 28))
            f.write(struct.pack("B", true_label))
            for row in range(28):
                for col in range(28):
                    f.write(struct.pack("B", image_uint8[row, col]))

    # Generate balanced manifest
    manifest_path = os.path.join(output_dir, "balanced_manifest.csv")
    with open(manifest_path, "w") as f:
        f.write("filename,index,label\n")
        for idx in selected_indices:
            image_tensor, true_label = test_dataset[idx]
            f.write(f"test_image_{idx:05d}.bin,{idx},{true_label}\n")

    print(f"✅ Generated balanced test set with {len(selected_indices)} images")
    print(f"📁 Output directory: {output_dir}")

    return selected_indices


def analyze_test_images():
    """Analyze the generated test images"""

    test_dirs = [
        "./result/comprehensive_test_images",
        "./result/balanced_test_images",
        "./result/static_qua/test_images",
    ]

    for test_dir in test_dirs:
        if not os.path.exists(test_dir):
            print(f"Directory not found: {test_dir}")
            continue

        print(f"\n📊 Analyzing {test_dir}:")

        # Count images by label
        label_counts = {i: 0 for i in range(10)}
        total_images = 0

        for filename in os.listdir(test_dir):
            if filename.endswith(".bin"):
                filepath = os.path.join(test_dir, filename)
                try:
                    with open(filepath, "rb") as f:
                        # Skip dimensions
                        f.read(8)
                        # Read label
                        label = struct.unpack("B", f.read(1))[0]
                        label_counts[label] += 1
                        total_images += 1
                except Exception as e:
                    print(f"Error reading {filename}: {e}")

        print(f"Total images: {total_images}")
        print("Label distribution:")
        for digit, count in label_counts.items():
            if count > 0:
                print(f"  Digit {digit}: {count} images")

    return True


if __name__ == "__main__":
    print("MNIST Comprehensive Test Image Generator")
    print("========================================")

    # Generate comprehensive test set
    comprehensive_count = generate_comprehensive_test_images()

    print("\n" + "=" * 50)

    # Generate balanced test set
    balanced_indices = generate_digit_specific_test_set()

    print("\n" + "=" * 50)

    # Analyze all test sets
    analyze_test_images()

    print(f"\n🎉 Test image generation completed!")
    print(f"📈 Generated {comprehensive_count} comprehensive test images")
    print(f"⚖️  Generated {len(balanced_indices)} balanced test images (10 per digit)")
    print(f"📊 Ready for comprehensive model testing!")
