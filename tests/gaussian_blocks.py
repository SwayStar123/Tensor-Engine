"""Blocked Gaussian draws: the same numbers as one `torch.randn`, without holding the whole array."""
import math

import torch


def randn_blocks(rows, row_shape, block, generator, dtype):
    """Consecutive blocks along dim 0 of `torch.randn((rows, *row_shape), generator=generator)`.

    torch draws in vectors of 16 values, so the blocks equal the one draw only if every block but the last holds a
    multiple of 16 values and the last at least 16 (or there is a single block)."""
    size = math.prod(row_shape)
    last = rows - (rows - 1) // block * block
    assert rows <= block or (block * size % 16 == 0 and last * size >= 16), "blocked randn would differ from one draw"
    for start in range(0, rows, block):
        yield torch.randn(min(block, rows - start), *row_shape, generator=generator, dtype=dtype)
