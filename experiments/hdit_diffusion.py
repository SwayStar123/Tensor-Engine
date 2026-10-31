"""HDiT on CIFAR-10 diffusion (epsilon prediction), CPU, through the public API: the task and the engine trace.

Splits follow `hf_transfer_preregistration.md`: a fixed seeded permutation puts the last 2500 training images in val
and the rest in train; a fixed seeded 2500 of the test images are test. Pixels are in [-1, 1].
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.hf_transfer import derived_rules, split_indices
from tensor_engine import ADAM, derive, trace
from tensor_engine.model_zoo.hdit import HDiT

DEFAULT_ROOT = "/workspace/data/cifar-10-batches-py"
TRACE_SEED = 0
VAL_IMAGES, TEST_IMAGES = 2500, 2500
IMAGE = 32
CIFAR_FILES = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]

BASES = {"width_outer": 32, "width_mid": 64, "depth_outer": 1, "depth_mid": 1}
LAYOUTS = {"x": "BCHW", "c_noise": "BF"}
# HDiT's sliced-feature reshape has no executable rule yet (todo P0.10.1), so the graph-equals-model check cannot run
TRACE_CHECK = False


@dataclass
class Images:
    """uint8 (N, 3, 32, 32) splits; `pixels` converts a batch, so a worker holds 146 MB, not 580 MB, of train set."""
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


def pixels(x: torch.Tensor) -> torch.Tensor:
    """uint8 images to float in [-1, 1]."""
    return x.float() / 127.5 - 1


def split_images(train_x, test_x, val_images=VAL_IMAGES, test_images=TEST_IMAGES) -> Images:
    """uint8 (N, 3, 32, 32) tensors to the three uint8 splits."""
    train, val, test = split_indices(len(train_x), len(test_x), val_images, test_images)
    return Images(train_x[train], train_x[val], test_x[test])


def load_cifar(root=DEFAULT_ROOT, val_images=VAL_IMAGES, test_images=TEST_IMAGES) -> Images:
    """The CIFAR-10 python batches folder."""
    def load(names):
        batches = [pickle.loads((Path(root) / name).read_bytes(), encoding="bytes") for name in names]
        return torch.tensor(np.concatenate([b[b"data"] for b in batches])).view(-1, 3, IMAGE, IMAGE)

    return split_images(load(CIFAR_FILES[:-1]), load(CIFAR_FILES[-1:]), val_images, test_images)


def diffusion_batch(x0, generator):
    """``((noisy, c_noise), eps)``: sigma = exp(-1.2 + 1.2 z), noisy = (x0 + sigma eps) / sqrt(1 + sigma^2)."""
    sigma = torch.exp(-1.2 + 1.2 * torch.randn(len(x0), 1, generator=generator))
    eps = torch.randn(x0.shape, generator=generator)
    s = sigma[:, :, None, None]
    return ((x0 + s * eps) / torch.sqrt(1 + s ** 2), torch.log(sigma) / 4), eps


def train_batch(images: Images, rng: np.random.Generator, n: int):
    """A seeded draw from train (images and noise both follow ``rng``)."""
    x0 = pixels(images.train[torch.as_tensor(rng.integers(0, len(images.train), n))])
    return diffusion_batch(x0, torch.Generator().manual_seed(int(rng.integers(1 << 31))))


def step_batch(images: Images, seed: int, step: int, n: int):
    """The training batch of ``step`` under ``seed``: a function of (seed, step) only, never of the init RNG."""
    return train_batch(images, np.random.default_rng((seed, step)), n)


def eval_batch(images: Images, split: str, n: int, seed: int):
    """A fixed batch of ``n`` distinct images of ``split`` ("val" or "test") and its noise, both from ``seed``."""
    x = getattr(images, split)
    idx = torch.as_tensor(np.random.default_rng(seed).choice(len(x), n, replace=False))
    return diffusion_batch(pixels(x[idx]), torch.Generator().manual_seed(seed))


def loss_fn(output, eps):
    return F.mse_loss(output, eps)


def build_hdit(width_outer=BASES["width_outer"], width_mid=BASES["width_mid"], depth_outer=BASES["depth_outer"],
               depth_mid=BASES["depth_mid"]):
    return HDiT(width_outer=width_outer, width_mid=width_mid, depth_outer=depth_outer, depth_mid=depth_mid)


def example(model):
    return torch.randn(2, 3, IMAGE, IMAGE), torch.randn(2, 1)


def trace_hdit(bases=BASES):
    """The trace with every base doubled along one axis at a time (axes left out of ``bases`` stay at their default).

    Seeded (and so resets the global torch RNG): the engine's init std is the sample std of the base build, so every
    process must trace the same draw.
    """
    torch.manual_seed(TRACE_SEED)
    return trace(build_hdit, example, None, LAYOUTS, axes={axis: (b, 2 * b) for axis, b in bases.items()},
                 check=TRACE_CHECK)


def hdit_engine(bases=BASES):
    """``(traced, derivation, rules)`` of the 4-axis trace under Adam; refuses as `hf_transfer.derived_rules`."""
    traced = trace_hdit(bases)
    derivation = derive(traced.graph)
    rules = derived_rules(derivation, ADAM)
    return traced, derivation, rules
