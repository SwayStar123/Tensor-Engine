from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import noise_probe, tinystories
from experiments.tinystories import bytes_, splits, windows
from experiments.xarch_common import Text


def _old_numpy_windows(data, batch, seq, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(data) - seq - 1, batch)
    return torch.tensor(np.stack([data[start:start + seq + 1] for start in starts]), dtype=torch.long)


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
    first = int(len(raw) * 0.9)
    second = int(len(raw) * 0.95)
    old_parts = {
        "train": np.frombuffer(raw[:first], dtype=np.uint8),
        "val": np.frombuffer(raw[first:second], dtype=np.uint8),
        "test": np.frombuffer(raw[second:], dtype=np.uint8),
    }
    for name, old_part in old_parts.items():
        assert three_way[name].tobytes() == old_part.tobytes()

    old_text = Text(old_parts, seq=19, eval_windows=7)
    new_text = Text(three_way, seq=19, eval_windows=7)
    old_train = old_text.batch(torch.Generator().manual_seed(47), 6)
    new_train = new_text.batch(torch.Generator().manual_seed(47), 6)
    assert torch.equal(new_train[0][0], old_train[0][0])
    assert torch.equal(new_train[1], old_train[1])
    for name in ("val", "test"):
        old_eval = list(old_text.eval_batches(name, size=3))
        new_eval = list(new_text.eval_batches(name, size=3))
        for ((new_x,), new_y), ((old_x,), old_y) in zip(new_eval, old_eval, strict=True):
            assert torch.equal(new_x, old_x)
            assert torch.equal(new_y, old_y)
    assert bytes_(shard) == raw


def test_bytes_rejects_empty_explicit_source(monkeypatch, tmp_path: Path):
    cached = tmp_path / "cached.txt"
    cached.write_bytes(b"cached-data")
    monkeypatch.setattr(tinystories, "path", lambda: str(cached))

    with pytest.raises(FileNotFoundError):
        bytes_("")


def test_path_rejects_ambiguous_cached_revisions(monkeypatch):
    candidates = ["/cache/revision-b/shard", "/cache/revision-a/shard"]
    monkeypatch.setattr(tinystories.glob, "glob", lambda _: candidates)

    message = r"choose one explicitly: \['/cache/revision-a/shard', '/cache/revision-b/shard'\]"
    with pytest.raises(RuntimeError, match=message):
        tinystories.path()


def test_noise_probe_gpt_harness_uses_shared_windows(monkeypatch):
    harness = noise_probe.GptHarness.__new__(noise_probe.GptHarness)
    harness.split = {
        False: np.arange(64, dtype=np.uint8),
        True: np.arange(64, 128, dtype=np.uint8),
    }
    harness.B = 3
    harness.seq = 7
    harness.device = "cpu"
    calls = []
    original = tinystories.windows

    def recording_windows(data, batch, seq, rng, device):
        calls.append((data, batch, seq, device))
        return original(data, batch, seq, rng, device)

    monkeypatch.setattr(tinystories, "windows", recording_windows)
    (x,), y = harness.make(np.random.default_rng(19))

    assert calls == [(harness.split[False], 3, 7, "cpu")]
    expected = _old_numpy_windows(harness.split[False], 3, 7, 19)
    assert torch.equal(x, expected[:, :-1])
    assert torch.equal(y, expected[:, 1:])

    harness.model = lambda inputs: (inputs,)
    harness.loss_fn = lambda outputs, targets: torch.tensor(1.0)
    assert harness.evaluate("val") == {"loss": 1.0}
    assert calls[1:] == [(harness.split[True], 32, 7, "cpu")] * 8


@pytest.mark.parametrize(
    ("parts", "message"),
    [
        ((("train", 0.8), ("train", 1.0)), "duplicate TinyStories split name: train"),
        ((("train", 0.8), ("eval", 0.7)), "split eval endpoint 0.7 precedes 0.8"),
        ((("train", -0.1),), r"split train endpoint must be in \[0, 1\], got -0.1"),
        ((("train", 1.1),), r"split train endpoint must be in \[0, 1\], got 1.1"),
    ],
)
def test_splits_reject_malformed_protocols(tmp_path: Path, parts, message):
    shard = tmp_path / "TinyStoriesV2-GPT4-valid.txt"
    shard.write_bytes(bytes(range(32)))

    with pytest.raises(ValueError, match=message):
        splits(parts, shard)
