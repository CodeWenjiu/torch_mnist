import torch


def main():
    print(torch.cuda.is_available())
    print(torch.backends.cudnn.enabled)


if __name__ == "__main__":
    main()
