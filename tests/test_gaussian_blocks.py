"""`randn_blocks` draws the numbers of one `torch.randn`, so the calibrated tests' inputs do not depend on the split."""
import pytest
import torch

from tests.gaussian_blocks import randn_blocks


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows, row_shape, block", [
    (40, (4,), 16),         # row size 4, blocks of 64 values, a final block of 32
    (10, (8,), 4),          # a final partial block of 16 values
    (10, (3, 8), 4),        # multi-dim rows
    (7, (5,), 7),           # a single block
])
def test_blocks_equal_one_draw_and_leave_the_generator_in_the_same_state(rows, row_shape, block, dtype):
    whole, split = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    expected = torch.randn(rows, *row_shape, generator=whole, dtype=dtype)
    actual = torch.cat(list(randn_blocks(rows, row_shape, block, split, dtype)))
    assert torch.equal(actual, expected)
    assert torch.equal(split.get_state(), whole.get_state())


@pytest.mark.parametrize("rows, row_shape, block", [
    (17, (1,), 16),         # final block of 1 value
    (9, (8,), 3),           # blocks of 24 values, not a multiple of 16
])
def test_a_violating_split_raises(rows, row_shape, block):
    whole, split = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    with pytest.raises(AssertionError, match="blocked randn would differ"):
        list(randn_blocks(rows, row_shape, block, split, torch.float64))
    expected = torch.randn(rows, *row_shape, generator=whole, dtype=torch.float64)
    unguarded = torch.cat([torch.randn(min(block, rows - start), *row_shape, generator=split, dtype=torch.float64)
                           for start in range(0, rows, block)])
    assert not torch.equal(unguarded, expected)
