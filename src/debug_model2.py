import torch


def debug_quantized_model(model_path="./result/mnist_model_int8.pth"):
    """Debug the structure of the quantized model and find correct access methods"""
    print("Loading quantized model...")

    try:
        # Load the quantized model
        model = torch.load(model_path, map_location="cpu", weights_only=False)
        print(f"Model type: {type(model)}")

        print("\n=== Model Structure ===")
        for name, module in model.named_modules():
            print(f"\n{name}: {type(module)}")

            # Check for quantized linear layers
            if hasattr(module, "_packed_params"):
                print(f"  Has _packed_params: True")
                packed_params = module._packed_params
                print(f"  Packed params type: {type(packed_params)}")

                # Try to get state
                try:
                    state = packed_params.__getstate__()
                    print(f"  Packed params state: {state}")
                    print(f"  State type: {type(state)}")
                    print(
                        f"  State length: {len(state) if hasattr(state, '__len__') else 'N/A'}"
                    )
                except Exception as e:
                    print(f"  Error getting state: {e}")

            # Check for scale and zero_point
            if hasattr(module, "scale"):
                print(f"  Scale: {module.scale}")
            if hasattr(module, "zero_point"):
                print(f"  Zero point: {module.zero_point}")

            # Try to access weight and bias
            if hasattr(module, "weight"):
                weight_attr = module.weight
                print(f"  Weight attr type: {type(weight_attr)}")
                if callable(weight_attr):
                    try:
                        weight = weight_attr()
                        print(f"  Weight() result type: {type(weight)}")
                        if hasattr(weight, "q_scale"):
                            print(f"  Weight q_scale: {weight.q_scale()}")
                        if hasattr(weight, "q_zero_point"):
                            print(f"  Weight q_zero_point: {weight.q_zero_point()}")
                        if hasattr(weight, "int_repr"):
                            int_repr = weight.int_repr()
                            print(f"  Weight int_repr shape: {int_repr.shape}")
                            print(f"  Weight int_repr dtype: {int_repr.dtype}")
                    except Exception as e:
                        print(f"  Error calling weight(): {e}")

            if hasattr(module, "bias"):
                bias_attr = module.bias
                print(f"  Bias attr type: {type(bias_attr)}")
                if callable(bias_attr):
                    try:
                        bias = bias_attr()
                        print(f"  Bias() result type: {type(bias)}")
                    except Exception as e:
                        print(f"  Error calling bias(): {e}")
                elif bias_attr is not None:
                    print(f"  Bias value type: {type(bias_attr)}")

        print("\n=== State Dict Analysis ===")
        state_dict = model.state_dict()
        for key, value in state_dict.items():
            print(
                f"{key}: {type(value)} - {value.shape if hasattr(value, 'shape') else 'N/A'}"
            )

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    debug_quantized_model()
