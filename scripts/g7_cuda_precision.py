"""Explicit inference precision settings for the native pressure benchmark."""

import torch


def flags():
    return {
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def configure(mode, original):
    if mode not in {"original", "tf32off", "strict"}:
        raise ValueError(mode)
    torch.backends.cudnn.allow_tf32 = mode == "original" and original["cudnn_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = (
        mode == "original" and original["matmul_tf32"]
    )
    torch.set_float32_matmul_precision(
        original["float32_matmul_precision"] if mode == "original" else "highest"
    )
    torch.backends.cudnn.benchmark = (
        False if mode == "strict" else original["cudnn_benchmark"]
    )
    torch.backends.cudnn.deterministic = (
        True if mode == "strict" else original["cudnn_deterministic"]
    )
    return flags()
