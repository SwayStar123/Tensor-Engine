import json
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.release.arms import _width_scaled_shapes, assert_sparse_matches_dense
from experiments.release.config import RunConfig
from experiments.release.data import Order, Shards
from experiments.release.train import _load, _save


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


def test_indexer_kl_only_trains_indexer_and_does_not_change_logits():
    torch.manual_seed(3)
    model = DeepSeekV41(64, 1, 4, vocab=320, dims=Dims(), indexer_loss=True)
    tokens = torch.randint(0, 320, (2, 16))
    logits = model(tokens)
    enabled_logits = logits.detach().clone()
    losses = [module.indexer_kl for module in model.modules() if hasattr(module, "indexer_kl")]
    lm_loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    lm_loss.backward(retain_graph=True)
    lm_grads = {
        name: None if parameter.grad is None else parameter.grad.clone()
        for name, parameter in model.named_parameters()
    }
    model.zero_grad(set_to_none=True)
    (lm_loss + sum(losses)).backward()
    for name, parameter in model.named_parameters():
        if ".indexer." in name:
            assert parameter.grad is not None
            assert torch.count_nonzero(parameter.grad) > 0
        else:
            expected = lm_grads[name]
            if expected is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, expected)
    model.zero_grad(set_to_none=True)
    for module in model.modules():
        if hasattr(module, "compute_indexer_loss"):
            module.compute_indexer_loss = False
    torch.testing.assert_close(model(tokens), enabled_logits, rtol=0, atol=0)


def _classification_config(arch):
    dims = Dims().__dict__ if arch == "deepseek" else {}
    return RunConfig(
        "classify", "smoke", arch, "mup", 64, 1, 4 if arch == "deepseek" else 0,
        dims, 320, 16, 16, True, -8, 1, 2, 32, 2, 0.1, 0.1,
        [0.9, 0.95], 1e-8, 0.1, None, 0.02, 64,
        {"width": [64, 128], "depth": [1, 2]},
        {"batch_seqs": 2, "tokens": 32}, 0, 16, 16, "", False, False,
        "ddp", 30, True, False, 1,
    )


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_mup_classifies_every_parameter_from_its_shape(arch):
    cfg = _classification_config(arch)
    kinds = _width_scaled_shapes(cfg)
    from experiments.release.arms import construct

    small = dict(construct(cfg, sparse_moe=False).named_parameters())
    large = dict(construct(cfg.__class__(**(cfg.__dict__ | {"width": 128})), sparse_moe=False).named_parameters())
    for name, parameter in small.items():
        ratios = [] if parameter.ndim < 2 else [b / a for a, b in zip(parameter.shape[-2:], large[name].shape[-2:])]
        expected = {
            (2, 2): "hidden",
            (2, 1): "input",
            (1, 1): "fixed",
        }.get(tuple(ratios))
        if ratios == [1, 2]:
            path = name.rsplit(".", 1)[0]
            expected = "input" if isinstance(construct(cfg, sparse_moe=False).get_submodule(path), torch.nn.Embedding) else "output"
        if parameter.ndim < 2:
            expected = "vector"
        assert kinds[name] == expected, name


def test_checkpoint_preserves_absent_optimizer_state_and_rejects_incomplete(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    optimizer = torch.optim.AdamW(model.parameters())
    model[0](torch.randn(2, 3)).sum().backward()
    model[1].weight.grad = None
    model[1].bias.grad = None
    optimizer.step()
    assert model[1].weight not in optimizer.state
    _save(tmp_path, model, optimizer, 1, 2.0, 0, 1)
    restored = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    assert _load(tmp_path, restored, restored_optimizer, 0) == (1, 2.0)
    assert restored[1].weight not in restored_optimizer.state
    torch.testing.assert_close(restored[0].weight, model[0].weight)
    (tmp_path / "step_1" / "complete").unlink()
    with pytest.raises(RuntimeError, match="incomplete checkpoint"):
        _load(tmp_path, restored, restored_optimizer, 0)
