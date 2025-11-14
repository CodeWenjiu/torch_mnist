import os
import random
import struct

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms


def export_test_image():
    """Export a random MNIST test image as binary file"""

    # Load MNIST test dataset
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    test_dataset = torchvision.datasets.MNIST(
        root="./result/data", train=False, download=True, transform=transform
    )

    # Select a random test image
    index = random.randint(0, len(test_dataset) - 1)
    image_tensor, true_label = test_dataset[index]

    # Convert to numpy array and denormalize
    image_np = image_tensor.squeeze().numpy()

    # Denormalize: (pixel * 0.3081) + 0.1307
    image_denormalized = (image_np * 0.3081) + 0.1307

    # Convert to uint8 (0-255)
    image_uint8 = (image_denormalized * 255).astype(np.uint8)

    # Create output directory
    os.makedirs("./result/static_qua/test_images", exist_ok=True)

    # Export as binary file
    binary_path = f"./result/static_qua/test_images/test_image_{index:05d}.bin"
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
    text_path = f"./result/static_qua/test_images/test_image_{index:05d}.txt"
    with open(text_path, "w") as f:
        f.write(f"Image Index: {index}\n")
        f.write(f"True Label: {true_label}\n")
        f.write("Image Data (28x28):\n")
        for i in range(28):
            for j in range(28):
                f.write(f"{image_uint8[i, j]:3d} ")
            f.write("\n")

    print(f"Exported test image #{index}")
    print(f"True label: {true_label}")
    print(f"Binary file: {binary_path}")
    print(f"Text file: {text_path}")

    return index, true_label, image_uint8


def export_multiple_images(num_images=5):
    """Export multiple test images"""
    print(f"Exporting {num_images} random MNIST test images...")

    for i in range(num_images):
        export_test_image()
        print()


if __name__ == "__main__":
    export_multiple_images(3)
