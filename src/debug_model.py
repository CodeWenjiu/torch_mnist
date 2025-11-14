import torch


def debug_model_structure(model_path="./result/mnist_model_int8.pth"):
    """Debug the structure of the quantized model"""
    print("Loading quantized model...")

    try:
        # Load the quantized model
        model = torch.load(model_path, map_location="cpu", weights_only=False)
        print(f"Model type: {type(model)}")

        print("\nModel attributes:")
        for attr in dir(model):
            if not attr.startswith("_"):
                try:
                    value = getattr(model, attr)
                    print(f"  {attr}: {type(value)}")
                except:
                    print(f"  {attr}: <error accessing>")

        print("\nModel state dict keys:")
        if hasattr(model, "state_dict"):
            for key in model.state_dict().keys():
                print(f"  {key}")

        print("\nNamed modules:")
        for name, module in model.named_modules():
            print(f"  {name}: {type(module)}")
            if hasattr(module, "weight"):
                weight = module.weight
                print(
                    f"    Weight shape: {weight.shape if hasattr(weight, 'shape') else 'N/A'}"
                )
                print(f"    Weight type: {type(weight)}")
            if hasattr(module, "bias") and module.bias is not None:
                bias = module.bias
                print(
                    f"    Bias shape: {bias.shape if hasattr(bias, 'shape') else 'N/A'}"
                )
                print(f"    Bias type: {type(bias)}")

        print("\nModel parameters:")
        for name, param in model.named_parameters():
            print(f"  {name}: {param.shape} - {param.dtype}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    debug_model_structure()
