"""Compute device selection."""

import os

import torch


def mps_available() -> bool:
    """Whether torch can use an Apple chip's GPU here (a Mac with an M1 or later)."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def pick_device(prefer: str | None = None) -> torch.device:
    """The graphics card when there is one: an NVIDIA card (CUDA), else an Apple chip's GPU
    (MPS). `prefer` or `AIRACE_DEVICE` may ask for the CPU, or for one kind of card; one that is
    missing gives the CPU."""
    choice = (prefer or os.environ.get("AIRACE_DEVICE") or "").lower()
    if choice not in ("cpu", "mps") and torch.cuda.is_available():
        return torch.device("cuda")
    if choice not in ("cpu", "cuda") and mps_available():
        return torch.device("mps")
    return torch.device("cpu")
