import torch
import torch.nn as nn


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
        x = self.dropout(x)  # Apply dropout between first and second layer
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def test_model_structure():
    """Test the model structure and parameters"""
    model = MNISTModel()

    print("MNIST Model Structure:")
    print("=" * 50)

    # Print model architecture
    print(model)
    print()

    # Print parameter counts
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()

    # Test forward pass with dummy data
    dummy_input = torch.randn(1, 1, 28, 28)  # Batch size 1, 1 channel, 28x28 image
    print(f"Input shape: {dummy_input.shape}")

    with torch.no_grad():
        output = model(dummy_input)
        print(f"Output shape: {output.shape}")
        print(f"Output logits: {output}")

        # Test dropout behavior
        model.train()
        output_train = model(dummy_input)
        model.eval()
        output_eval = model(dummy_input)

        print(f"\nDropout test:")
        print(f"Training mode output variance: {output_train.var().item():.6f}")
        print(f"Evaluation mode output variance: {output_eval.var().item():.6f}")

    print("\nLayer details:")
    print("-" * 30)
    for name, param in model.named_parameters():
        print(f"{name}: {param.shape}")


if __name__ == "__main__":
    test_model_structure()
