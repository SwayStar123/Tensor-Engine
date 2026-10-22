from pathlib import Path

import numpy as np
import torch

from experiments.tinystories import bytes_, splits, windows
from experiments.xarch_common import Text


def _old_numpy_windows(data, batch, seq, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(data) - seq - 1, batch)
    return torch.tensor(np.stack([data[start:start + seq + 1] for start in starts]), dtype=torch.long)


def _old_text_batch(parts, seq, batch, seed):
    data = torch.from_numpy(np.array(parts["train"]))
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(data) - seq - 1, (batch,), generator=generator)
    indices = starts[:, None] + torch.arange(seq + 1)
    sampled = data[indices].long()
    return sampled[:, :-1], sampled[:, 1:]


def test_shared_loader_preserves_all_replaced_batches(tmp_path: Path):
    shard = tmp_path / "TinyStoriesV2-GPT4-valid.txt"
    raw = bytes(range(256)) * 4
    shard.write_bytes(raw)

    two_way = splits((("train", 0.9), ("eval", 1.0)), shard)
    old_split = int(len(raw) * 0.9)
    assert two_way["train"].tobytes() == raw[:old_split]
    assert two_way["eval"].tobytes() == raw[old_split:]
    actual = windows(two_way["train"], 5, 17, np.random.default_rng(31), device=None)
    expected = _old_numpy_windows(np.frombuffer(raw, dtype=np.uint8)[:old_split], 5, 17, 31)
    assert torch.equal(actual, expected)

    three_way = splits((("train", 0.9), ("val", 0.95), ("test", 1.0)), shard)
    text = Text(three_way, seq=19)
    (actual_x,), actual_y = text.batch(torch.Generator().manual_seed(47), 6)
    expected_x, expected_y = _old_text_batch(three_way, 19, 6, 47)
    assert torch.equal(actual_x.cpu(), expected_x)
    assert torch.equal(actual_y.cpu(), expected_y)
    assert bytes_(shard) == raw
