import json
import numpy as np
import pytest
import torch

from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.release.arms import assert_sparse_matches_dense
from experiments.release.data import Order, Shards


def test_data_order_is_bijective_and_rank_slices_reassemble():
    for count in (1, 17, 1000):
        for seed in (0, 1, 19):
            order = Order(count, seed)
            assert sorted(order.index(index) for index in range(count)) == list(range(count))
    order = Order(100, 7)
    batch = order.global_batch(2, 20)
    for world in (1, 2, 4):
        assert np.array_equal(np.concatenate([order.rank_slice(batch, rank, world) for rank in range(world)]), batch)


def test_shards_windows_cross_file_boundaries(tmp_path):
    first, second = np.arange(7, dtype="<u2"), np.arange(7, 20, dtype="<u2")
    first.tofile(tmp_path / "a.bin")
    second.tofile(tmp_path / "b.bin")
    manifest = {"dtype": "uint16", "splits": {"train": [
        {"file": "a.bin", "tokens": 7, "sha256": ""}, {"file": "b.bin", "tokens": 13, "sha256": ""}]}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    shards = Shards(tmp_path, "train")
    assert np.array_equal(shards.window(1, 6), np.arange(6, 13))


def test_sparse_moe_matches_dense_and_checker_fires(monkeypatch):
    model = DeepSeekV41(64, 1, 4, dims=Dims(), sparse_moe=True)
    assert_sparse_matches_dense(model)
    original = torch.Tensor.index_add_

    def perturbed(tensor, dim, index, source, *args, **kwargs):
        return original(tensor, dim, index, source * 1.01, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "index_add_", perturbed)
    with pytest.raises(RuntimeError, match="sparse MoE"):
        assert_sparse_matches_dense(model)
