"""Shared numerical settings for model training and inference."""
import torch

# Avoid reduced-precision accumulation in BF16 matrix products.
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
