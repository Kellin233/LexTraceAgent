from __future__ import annotations


def resolve_torch_device(device: str) -> str:
    """Resolve ``auto`` without forcing CUDA on CPU-only deployments."""

    selected = device.strip().lower()
    if selected != "auto":
        return device.strip()
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


__all__ = ["resolve_torch_device"]
