import argparse
import os
import sys


def train_command():
    """Handle train command"""
    print("Starting MNIST model training...")
    from train import train_model

    train_model()


def inference_command():
    """Handle inference command"""
    print("Starting MNIST model inference...")
    from inference import main as inference_main

    inference_main()


def evaluate_command():
    """Handle evaluate command"""
    print("Starting MNIST model evaluation...")
    from evaluate import main as evaluate_main

    evaluate_main()


def retrain_command(additional_epochs=5):
    """Handle retrain command"""
    print(f"Resuming MNIST model training for {additional_epochs} additional epochs...")
    from train import retrain_model

    retrain_model(additional_epochs=additional_epochs)


def quantize_command():
    """Handle quantize command"""
    print("Starting MNIST model quantization to INT8...")
    from quantize import main as quantize_main

    quantize_main()


def main():
    parser = argparse.ArgumentParser(description="MNIST Handwritten Digit Recognition")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["train", "inference", "evaluate", "retrain", "quantize"],
        help="Mode to run: 'train' for training the model, 'inference' for making predictions, 'evaluate' for full test set evaluation, 'retrain' for resuming training from existing model, 'quantize' for converting model to INT8",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of additional epochs for retraining (default: 5)",
    )

    # For script aliases, we'll check sys.argv directly
    args = parser.parse_args()

    # If no mode provided, check if we're running via script alias
    if args.mode is None:
        script_name = os.path.basename(sys.argv[0])
        if script_name == "mnist-train":
            train_command()
            return
        elif script_name == "mnist-inference":
            inference_command()
            return
        elif script_name == "mnist-evaluate":
            evaluate_command()
            return
        elif script_name == "mnist-retrain":
            retrain_command()
            return
        else:
            parser.print_help()
            return

    # Handle mode from command line argument
    if args.mode == "train":
        train_command()
    elif args.mode == "inference":
        inference_command()
    elif args.mode == "evaluate":
        evaluate_command()
    elif args.mode == "retrain":
        retrain_command(additional_epochs=args.epochs)
    elif args.mode == "quantize":
        quantize_command()


if __name__ == "__main__":
    main()
