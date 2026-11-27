from __future__ import annotations

import glob
import os

import numpy as np
import torch


SHARD = "hub/datasets--roneneldan--TinyStories/snapshots/*/TinyStoriesV2-GPT4-valid.txt"


def path() -> str:
    pattern = os.path.join(os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface")), SHARD)
    matches = sorted(glob.glob(pattern))  # test-select: the Hugging Face cache, outside the repository
    if not matches:
        raise FileNotFoundError(f"TinyStories shard not found: {pattern}")
    if len(matches) != 1:
        raise RuntimeError(f"multiple TinyStories shards found; choose one explicitly: {matches}")
    return matches[0]


def bytes_(source: str | os.PathLike[str] | None = None) -> bytes:
    with open(path() if source is None else source, "rb") as handle:
        return handle.read()


def splits(parts: tuple[tuple[str, float], ...], source: str | os.PathLike[str] | None = None) -> dict[str, np.ndarray]:
    """Contiguous byte arrays whose fractional endpoints are measured from the full shard."""
    raw = np.frombuffer(bytes_(source), dtype=np.uint8)
    out = {}
    start = 0
    previous_fraction = 0.0
    for name, end_fraction in parts:
        if name in out:
            raise ValueError(f"duplicate TinyStories split name: {name}")
        if not 0.0 <= end_fraction <= 1.0:
            raise ValueError(f"TinyStories split {name} endpoint must be in [0, 1], got {end_fraction}")
        if end_fraction < previous_fraction:
            raise ValueError(
                f"TinyStories split {name} endpoint {end_fraction} precedes {previous_fraction}"
            )
        end = int(len(raw) * end_fraction)
        out[name] = raw[start:end]
        start = end
        previous_fraction = end_fraction
    return out


def windows(data: np.ndarray, batch: int, seq: int, rng: np.random.Generator,
            device: str | torch.device | None = "cuda") -> torch.Tensor:
    starts = rng.integers(0, len(data) - seq - 1, batch)
    return torch.tensor(np.stack([data[start:start + seq + 1] for start in starts]),
                        dtype=torch.long, device=device)
