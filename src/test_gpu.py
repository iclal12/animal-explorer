
import torch

print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")

    x = torch.rand(3000, 3000, device="cuda")
    y = torch.rand(3000, 3000, device="cuda")

    z = torch.matmul(x, y)

    print("GPU calculation successful!")
    print("Result device:", z.device)
else:
    print("CUDA GPU could not be accessed!")
