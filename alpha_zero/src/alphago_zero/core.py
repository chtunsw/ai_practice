import torch

# Check if GPU is available
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)
print("GPU count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("Active device index:", torch.cuda.current_device())
    print("GPU name:", torch.cuda.get_device_name(0))
