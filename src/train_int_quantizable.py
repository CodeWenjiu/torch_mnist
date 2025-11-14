import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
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


class QuantizationAwareTrainer:
    """
    Training strategy for quantization-aware training
    Simulates quantization during training to make model robust
    """

    def __init__(self, model, device):
        self.model = model
        self.device = device

    def quantize_weights(self, tensor, num_bits=8):
        """Simulate weight quantization during training"""
        # Symmetric quantization
        max_val = tensor.abs().max()
        scale = max_val / (2 ** (num_bits - 1) - 1)

        # Quantize and dequantize to simulate quantization effect
        quantized = torch.round(tensor / scale).clamp(
            -(2 ** (num_bits - 1)), 2 ** (num_bits - 1) - 1
        )
        dequantized = quantized * scale

        return dequantized

    def quantize_activations(self, tensor, num_bits=8):
        """Simulate activation quantization during training"""
        # For ReLU6 outputs, range is [0,6]
        scale = 6.0 / (2**num_bits - 1)

        # Quantize and dequantize
        quantized = torch.round(tensor / scale).clamp(0, 2**num_bits - 1)
        dequantized = quantized * scale

        return dequantized

    def forward_with_fake_quant(self, x):
        """Forward pass with fake quantization"""
        # Quantize input (MNIST images are already normalized to [0,1])
        x = self.quantize_activations(x, num_bits=8)

        # Layer 1
        x = F.linear(x, self.quantize_weights(self.model.fc1.weight))
        x = self.model.relu(x)
        x = self.quantize_activations(x)

        # Layer 2
        x = F.linear(x, self.quantize_weights(self.model.fc2.weight))
        x = self.model.relu(x)
        x = self.quantize_activations(x)

        # Layer 3 (output)
        x = F.linear(x, self.quantize_weights(self.model.fc3.weight))

        return x


def load_datasets():
    """Load MNIST datasets with proper preprocessing"""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5,), (0.5,)
            ),  # Normalize to [-1, 1] for symmetric quantization
        ]
    )

    train_dataset = torchvision.datasets.MNIST(
        root="./result/data", train=True, download=True, transform=transform
    )

    test_dataset = torchvision.datasets.MNIST(
        root="./result/data", train=False, download=True, transform=transform
    )

    return train_dataset, test_dataset


def train_model_qat(model, train_loader, test_loader, device, num_epochs=10):
    """Train model with quantization-aware training"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    trainer = QuantizationAwareTrainer(model, device)

    print("Starting Quantization-Aware Training...")

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            # Use fake quantization during training
            outputs = trainer.forward_with_fake_quant(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if batch_idx % 100 == 0:
                print(
                    f"Epoch: {epoch + 1}, Batch: {batch_idx}, Loss: {loss.item():.4f}"
                )

        # Calculate training accuracy
        train_acc = 100.0 * correct / total

        # Evaluate on test set
        test_acc = evaluate_model(model, test_loader, device)

        scheduler.step()

        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Loss: {running_loss / len(train_loader):.4f}, "
            f"Train Acc: {train_acc:.2f}%, "
            f"Test Acc: {test_acc:.2f}%, "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

    return model


def train_model_standard(model, train_loader, test_loader, device, num_epochs=10):
    """Standard training without quantization simulation"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    print("Starting Standard Training...")

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            # Standard forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        # Calculate training accuracy
        train_acc = 100.0 * correct / total

        # Evaluate on test set
        test_acc = evaluate_model(model, test_loader, device)

        scheduler.step()

        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Loss: {running_loss / len(train_loader):.4f}, "
            f"Train Acc: {train_acc:.2f}%, "
            f"Test Acc: {test_acc:.2f}%"
        )

    return model


def evaluate_model(model, test_loader, device):
    """Evaluate model performance"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100.0 * correct / total
    return accuracy


def analyze_weight_distribution(model):
    """Analyze weight distribution for quantization suitability"""
    print("\nAnalyzing weight distribution for quantization...")

    for name, param in model.named_parameters():
        if param.requires_grad:
            weights = param.data.cpu().numpy()
            print(f"{name}:")
            print(f"  Shape: {weights.shape}")
            print(f"  Range: [{weights.min():.6f}, {weights.max():.6f}]")
            print(f"  Mean: {weights.mean():.6f}, Std: {weights.std():.6f}")
            print(f"  |Max|: {np.abs(weights).max():.6f}")

            # Check if weights are suitable for symmetric quantization
            max_abs = np.abs(weights).max()
            if max_abs > 2.0:
                print(f"  ⚠️  Large weight range - may need scaling")
            else:
                print(f"  ✅ Good range for INT8 quantization")


def export_for_c_implementation(model, output_dir="./result/int_quantizable"):
    """Export model parameters for pure C implementation"""
    os.makedirs(output_dir, exist_ok=True)

    # Convert weights to INT8 with symmetric quantization
    weights_int8 = {}
    scales = {}

    for name, param in model.named_parameters():
        if "weight" in name:
            weights = param.data.cpu().numpy()

            # Symmetric quantization
            max_val = np.abs(weights).max()
            scale = max_val / 127.0  # INT8 symmetric range: [-127, 127]

            # Quantize to INT8
            weights_quantized = np.round(weights / scale).astype(np.int8)
            weights_quantized = np.clip(weights_quantized, -127, 127)

            weights_int8[name] = weights_quantized
            scales[name] = scale

            print(
                f"{name}: scale = {scale:.6f}, range = [{weights_quantized.min()}, {weights_quantized.max()}]"
            )

    # Save weights as binary files
    for name, weights in weights_int8.items():
        filename = os.path.join(output_dir, f"{name.replace('.', '_')}.bin")
        with open(filename, "wb") as f:
            # Write shape information
            f.write(np.array(weights.shape, dtype=np.int32).tobytes())
            # Write scale
            f.write(np.array(scales[name], dtype=np.float32).tobytes())
            # Write INT8 weights
            f.write(weights.tobytes())
        print(f"Saved {filename}")

    # Generate C header file
    header_file = os.path.join(output_dir, "mnist_model_int8.h")
    with open(header_file, "w") as f:
        f.write("#ifndef MNIST_MODEL_INT8_H\n")
        f.write("#define MNIST_MODEL_INT8_H\n\n")
        f.write("#include <stdint.h>\n\n")

        f.write("// MNIST Model Parameters - True INT8 Quantization\n")
        f.write("// Symmetric quantization, no bias, no zero points\n\n")

        # Layer dimensions
        f.write("// Layer dimensions\n")
        f.write("#define INPUT_SIZE 784\n")
        f.write("#define FC1_OUTPUT 256\n")
        f.write("#define FC2_OUTPUT 128\n")
        f.write("#define OUTPUT_SIZE 10\n\n")

        # Scales
        f.write("// Quantization scales\n")
        for name, scale in scales.items():
            var_name = name.replace(".", "_").upper()
            f.write(f"#define {var_name}_SCALE {scale:.6f}f\n")
        f.write("\n")

        # External declarations
        f.write("// External declarations for INT8 weights\n")
        for name in weights_int8.keys():
            var_name = name.replace(".", "_")
            shape = weights_int8[name].shape
            if len(shape) == 2:
                f.write(f"extern const int8_t {var_name}[{shape[0]}][{shape[1]}];\n")
            else:
                f.write(f"extern const int8_t {var_name}[{shape[0]}];\n")

        f.write("\n#endif // MNIST_MODEL_INT8_H\n")

    print(f"Generated C header: {header_file}")

    return weights_int8, scales


def main():
    """Main function for training truly INT-quantizable model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs("./result/int_quantizable", exist_ok=True)

    # Load datasets
    print("Loading MNIST datasets...")
    train_dataset, test_dataset = load_datasets()

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Create model
    model = IntQuantizableMNISTModel().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Train model (choose one method)
    print("\n" + "=" * 60)
    print("TRAINING STRATEGY SELECTION")
    print("=" * 60)
    print("1. Standard Training (faster, good for initial testing)")
    print("2. Quantization-Aware Training (slower, better quantization robustness)")

    # Default to standard training (no user input required)
    choice = "1"

    if choice == "2":
        print("\nUsing Quantization-Aware Training...")
        model = train_model_qat(model, train_loader, test_loader, device, num_epochs=10)
    else:
        print("\nUsing Standard Training...")
        model = train_model_standard(
            model, train_loader, test_loader, device, num_epochs=10
        )

    # Final evaluation
    final_accuracy = evaluate_model(model, test_loader, device)
    print(f"\nFinal Test Accuracy: {final_accuracy:.2f}%")

    # Analyze weights
    analyze_weight_distribution(model)

    # Export for C implementation
    print("\n" + "=" * 60)
    print("EXPORTING FOR PURE C IMPLEMENTATION")
    print("=" * 60)
    weights_int8, scales = export_for_c_implementation(model)

    # Save PyTorch model
    model_path = "./result/int_quantizable/mnist_model_int_quantizable.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\nPyTorch model saved: {model_path}")

    print("\n🎉 True INT-quantizable model training completed!")
    print("✅ Model uses symmetric quantization (no zero points)")
    print("✅ No bias terms (pure INT8 operations)")
    print("✅ All weights quantized to INT8")
    print("✅ Ready for pure C implementation")


if __name__ == "__main__":
    main()
