"""The model zoo's rope tables are built the same on every CPU and whatever ran before (the execution golden hashes
their bytes): positions and frequencies by exact float32 arithmetic, each power, cos and sin rounded once from float64."""
import math
from contextlib import contextmanager, nullcontext
from functools import partial

import numpy as np
import pytest
import torch

from experiments._context import default_dtype
from tensor_engine.model_zoo.hdit import SelfAttentionBlock, float32_linspace
from tensor_engine.model_zoo.torch_models import LlamaBlock


def scalar_linspace(start, end, steps):
    """torch's scalar float32 linspace kernel, element by element."""
    first, last = np.float32(start), np.float32(end)
    if steps == 1:
        return np.array([first])
    step = (last - first) / np.float32(steps - 1)
    return np.array([first + step * np.float32(i) if i < steps // 2 else last - step * np.float32(steps - 1 - i)
                     for i in range(steps)], dtype=np.float32)


def test_float32_linspace_is_bit_identical_to_the_scalar_kernel():
    for start, end, steps in ((-1, 1, 16), (-1, 1, 2), (1.0, 10.0, 4), (0.0, 0.1, 24), (0.3, 7.3, 101), (1.0, 10.0, 1)):
        ours = float32_linspace(start, end, steps)
        assert ours.dtype == torch.float32
        assert ours.numpy().tobytes() == scalar_linspace(start, end, steps).tobytes(), (start, end, steps)


def rounded(fn, values):
    """``fn`` of each entry in Python's float64, rounded once to float32."""
    return np.array([fn(float(v)) for v in values.flat]).astype(np.float32).reshape(values.shape)


def llama_angles(head_dim, block_size):
    inv = np.float32(1) / rounded(lambda e: 10000.0 ** e, np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    angles = np.arange(block_size, dtype=np.float32)[:, None] * inv
    return np.concatenate((angles, angles), -1)


def hdit_angles(d_head, grid):
    quarter = d_head // 8
    freqs = (np.float32(math.pi) * scalar_linspace(1.0, 10.0, d_head // 4))[:quarter]
    yy, xx = np.meshgrid(scalar_linspace(-1, 1, grid), scalar_linspace(-1, 1, grid), indexing="ij")
    angles = np.concatenate((yy.reshape(-1, 1) * freqs, xx.reshape(-1, 1) * freqs), -1)
    return np.concatenate((angles, angles), -1)


@contextmanager
def another_thread_count():
    threads = torch.get_num_threads()
    torch.set_num_threads(threads + 1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


STATES = {"as left": nullcontext, "another thread count": another_thread_count,
          "float64 default": partial(default_dtype, torch.float64)}
# the execution golden's tables (Llama head 16 over 32 positions, HDiT's 16x16 and 8x8 grids) and an inexact exponent
BLOCKS = {"llama head 16": (lambda: LlamaBlock(32, 16, 2, 32), lambda: llama_angles(16, 32)),
          "llama head 24": (lambda: LlamaBlock(48, 24, 2, 20), lambda: llama_angles(24, 20)),
          "hdit grid 16": (lambda: SelfAttentionBlock(32, 16, 8, 16), lambda: hdit_angles(16, 16)),
          "hdit grid 8": (lambda: SelfAttentionBlock(64, 16, 8, 8), lambda: hdit_angles(16, 8))}


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("block", BLOCKS)
def test_rope_tables_are_cos_and_sin_rounded_once_from_float64_whatever_the_state(block, state):
    build, angles = BLOCKS[block]
    with STATES[state]():
        built = build()
    for table, fn in ((built.cos, math.cos), (built.sin, math.sin)):
        assert table.dtype == torch.float32
        assert table.numpy().tobytes() == rounded(fn, angles()).tobytes(), (block, state, fn.__name__)
