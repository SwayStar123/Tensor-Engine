"""Shared byte-level TinyStories loading and window sampling for experiments."""
from __future__ import annotations

import glob
import os

import numpy as np
import torch


PATTERN = "~/.cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots/*/TinyStoriesV2-GPT4-valid.txt"


def path() -> str:
    matches = glob.glob(os.path.expanduser(PATTERN))
    if not matches:
        raise FileNotFoundError(f"TinyStories shard not found: {PATTERN}")
    return matches[0]


def bytes_(source: str | os.PathLike[str] | None = None) -> bytes:
    with open(source or path(), "rb") as handle:
        return handle.read()


def splits(parts: tuple[tuple[str, float], ...], source: str | os.PathLike[str] | None = None) -> dict[str, np.ndarray]:
    """Contiguous byte arrays whose fractional endpoints are measured from the full shard."""
    raw = np.frombuffer(bytes_(source), dtype=np.uint8)
    out = {}
    start = 0
    for name, end_fraction in parts:
        end = int(len(raw) * end_fraction)
        out[name] = raw[start:end]
        start = end
    return out


def windows(data: np.ndarray, batch: int, seq: int, rng: np.random.Generator,
            device: str | torch.device | None = "cuda") -> torch.Tensor:
    starts = rng.integers(0, len(data) - seq - 1, batch)
    return torch.tensor(np.stack([data[start:start + seq + 1] for start in starts]),
                        dtype=torch.long, device=device)
