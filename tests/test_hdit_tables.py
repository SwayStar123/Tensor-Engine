"""HDiT's rope tables are built the same on every CPU (the execution golden hashes their bytes)."""
import numpy as np
import torch

from tensor_engine.model_zoo.hdit import float32_linspace
import pytest

pytestmark = pytest.mark.on_change("tools/behaviour_dump.py", "tensor_engine/model_zoo/")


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
