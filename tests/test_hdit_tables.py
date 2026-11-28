"""The execution golden hashes the model zoo's RoPE tables byte for byte."""
import math

import numpy as np
import pytest
import torch

from experiments._context import default_dtype
from tensor_engine.model_zoo.hdit import SelfAttentionBlock, float32_linspace
from tensor_engine.model_zoo.torch_models import LlamaBlock
from tests.conftest import torch_threads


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


def assert_rope_tables(build, angles):
    angles = np.concatenate((angles, angles), axis=-1)
    expected = [
        np.array([fn(float(angle)) for angle in angles.flat], dtype=np.float32).reshape(angles.shape)
        for fn in (math.cos, math.sin)
    ]
    with torch.random.fork_rng(devices=[]):
        for threads, dtype in ((1, torch.float32), (2, torch.float64), (1, torch.float32)):
            with torch_threads(threads), default_dtype(dtype):
                block = build()
            for table, reference in zip((block.cos, block.sin), expected):
                assert table.dtype == torch.float32
                np.testing.assert_array_equal(table.numpy().view(np.uint32), reference.view(np.uint32))


@pytest.mark.parametrize("head_dim,positions", [(16, 32), (24, 160)])
def test_llama_rope_table_bytes_after_changing_torch_settings(head_dim, positions):
    exponents = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    powers = np.array([10000 ** float(e) for e in exponents], dtype=np.float32)
    inv = np.float32(1) / powers
    angles = np.arange(positions, dtype=np.float32)[:, None] * inv
    assert_rope_tables(lambda: LlamaBlock(2 * head_dim, head_dim, 2, positions), angles)


@pytest.mark.parametrize("grid", [8, 16, 18])
def test_hdit_rope_table_bytes_after_changing_torch_settings(grid):
    pos = scalar_linspace(-1, 1, grid)
    freqs = np.float32(math.pi) * scalar_linspace(1.0, 10.0, 4)[:2]
    yy, xx = np.meshgrid(pos, pos, indexing="ij")
    angles = np.concatenate((yy.reshape(-1, 1) * freqs, xx.reshape(-1, 1) * freqs), axis=-1)
    assert_rope_tables(lambda: SelfAttentionBlock(32, 16, 8, grid), angles)
