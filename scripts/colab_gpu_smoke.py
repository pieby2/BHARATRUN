"""Minimal remote Colab GPU test; no model download or credentials required."""
import json
import torch

assert torch.cuda.is_available(), "No CUDA GPU assigned to this Colab runtime"
device = torch.device("cuda:0")
x = torch.ones(16, device=device)
assert x.sum().item() == 16
print(json.dumps({
    "cuda_available": True,
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "gpu_count": torch.cuda.device_count(),
    "gpu_name": torch.cuda.get_device_name(device),
    "gpu_memory_gib": round(torch.cuda.get_device_properties(device).total_memory / 2**30, 2),
    "tensor_test": "passed",
}, indent=2))
