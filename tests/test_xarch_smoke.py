"""CPU smoke tests of the cross-architecture validation suite (experiments/xarch_*.py): every model
traces through the frontend, gets engine param groups for each preset, and trains a few steps under
every optimizer arm with a finite loss."""
import math
import sys

import numpy as np
import pytest
import torch

from experiments import xarch_common as X
from experiments import xarch_transfer
from experiments.models.lora import add_lora, load_base
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.torch_models import GPT

SIZES = {"vit": (64, 2), "resnet": (16, 2), "lora": (64, 2)}


@pytest.fixture(scope="module")
def images():
    if not (X.ROOT / "data" / "cifar-10-batches-py").is_dir():
        pytest.skip("data/cifar-10-batches-py is absent")
    return X.Images(limit=64)


@pytest.fixture(scope="module")
def text():
    rng = np.random.default_rng(0)
    return X.Text({k: rng.integers(0, 256, 4000, dtype=np.uint8) for k in ("train", "val", "test")}, eval_windows=16)


@pytest.fixture
def data(request, task):
    return request.getfixturevalue("text" if task == "lora" else "images")


@pytest.mark.parametrize("task", sorted(SIZES))
@pytest.mark.parametrize("preset", ["mup", "hyperp"])
def test_traces_and_groups_cover_trainable_parameters(task, preset):
    traced, rules, geometry = X.engine(task, preset)
    width, depth = SIZES[task]
    model = X.TASKS[task].build(width, depth)
    optimizer = geometry.optimizer if preset == "hyperp" else None
    groups = traced.param_groups(model, rules, {"width": width, "depth": depth}, 1e-3, 1e-8, optimizer=optimizer,
                                 base_betas=(0.9, 0.99), reference=traced.bases, stock=optimizer is None)
    assert {g["name"] for g in groups} == {n for n, p in model.named_parameters() if p.requires_grad}
    assert all(math.isfinite(g["lr"]) and g["lr"] > 0 for g in groups)
    if preset == "hyperp":
        assert any(g["sphere"] for g in X.trainable(groups))


@pytest.mark.parametrize("method", X.TUNED)
@pytest.mark.parametrize("task", sorted(SIZES))
def test_every_arm_trains(task, method, data):
    width, depth = SIZES[task]
    r = X.run(task, method, width, depth, seed=0, steps=3, lr=1e-3, reference=(width, depth), batch_size=4,
              data=data, allow_random_base=True)
    assert r["diverged"] is None
    assert math.isfinite(r["val_loss"]) and math.isfinite(r["test_loss"])


def test_lora_keeps_the_base_frozen_and_puts_only_adapters_in_the_groups(text):
    X.engine("lora", "hyperp")    # Warm the trace before make_arm seeds model initialization.
    arm = X.make_arm(X.TASKS["lora"], "hyperp", 64, 2, seed=0, lr=1e-3, reference=(64, 2), allow_random_base=True)
    names = {n for n, p in arm.model.named_parameters() if p.requires_grad}
    assert names and all(".A." in n or ".B." in n for n in names)
    grouped = {id(p) for g in arm.opt.param_groups for p in g["params"]}
    assert grouped == {id(p) for p in arm.model.parameters() if p.requires_grad}
    # A (width -> rank) is on the sphere, B (rank -> width, zero init) is not: a zero matrix has no sphere
    spheres = {n: g["sphere"] for n, p in arm.model.named_parameters() for g in arm.opt.param_groups
               if g["params"][0] is p}
    assert all(spheres[n] for n in spheres if ".A." in n)
    assert not any(spheres[n] for n in spheres if ".B." in n)
    before = {n: p.detach().clone() for n, p in arm.model.named_parameters() if not p.requires_grad}
    gen = torch.Generator().manual_seed(0)
    for _ in range(3):
        (idx,), target = text.batch(gen, 4)
        loss = X.lm_loss(arm.model(idx), target)
        arm.opt.zero_grad()
        loss.backward()
        arm.opt.step()
    for n, p in arm.model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p.detach(), before[n]), n


def test_lora_base_loads_from_a_plain_gpt_state():
    gpt = GPT(64, n_layer=2, vocab=256, block_size=128, head_dim=32)
    lora = add_lora(GPT(64, n_layer=2, vocab=256, block_size=128, head_dim=32), 4)
    load_base(lora, gpt.state_dict())
    idx = torch.randint(0, 256, (2, 16))
    assert torch.allclose(lora(idx), gpt(idx), atol=1e-5)    # B = 0: the adapted model is the base


def test_hyperp_arm_is_the_shipped_optimizer():
    arm = X.make_arm(X.TASKS["vit"], "hyperp", 64, 1, seed=0, lr=1e-3, reference=(64, 1))
    assert type(arm.opt) is EngineOptimizer


def test_engine_arm_lrs_are_the_base_lr_at_their_reference_and_move_from_there():
    """``reference`` is the build ``lr`` is tuned at: every group gets it there, its rule's factor from there elsewhere."""
    task, (width, depth) = X.TASKS["vit"], SIZES["vit"]
    traced, rules, _ = X.engine("vit", "mup")
    at_reference = X.make_arm(task, "mup", width, depth, seed=0, lr=1e-3, reference=(width, depth))
    assert all(g["lr"] == pytest.approx(1e-3, rel=1e-12) for g in at_reference.opt.param_groups)
    wide = X.make_arm(task, "mup", 2 * width, depth, seed=0, lr=1e-3, reference=(width, depth))
    names = {id(p): n for n, p in wide.model.named_parameters()}
    to_wide, to_reference = (traced.ratios(X.scale_of(task, w, depth)) for w in (2 * width, width))
    factors = []
    for g in wide.opt.param_groups:
        lr = rules[traced.engine_name(names[id(g["params"][0])])].lr
        factors.append(lr.value(to_wide) / lr.value(to_reference))
        assert g["lr"] == pytest.approx(1e-3 * factors[-1], rel=1e-12)
    assert any(factor != pytest.approx(1) for factor in factors)


def test_cosine_schedule_warms_up_and_reaches_zero():
    steps = 100
    f = [X.cosine(t, steps) for t in range(steps)]
    assert f[0] == pytest.approx(1 / 5) and max(f) == pytest.approx(1.0) and f[-1] < 1e-2
    assert X.cosine(0, steps, warmup=0) == 1.0


@pytest.mark.parametrize("spacing", [0.0, -1.0, float("inf"), float("nan")])
def test_transfer_sweep_rejects_nonpositive_or_nonfinite_spacing(spacing, tmp_path):
    with pytest.raises(ValueError, match="spacing must be positive and finite"):
        xarch_transfer.sweep(tmp_path / "unused.jsonl", "vit", "sp", 2, 1, 1, [], -4.0, (2, 1), spacing,
                             max_extend=0)


@pytest.mark.parametrize("centre", [float("inf"), float("nan")])
def test_transfer_sweep_rejects_nonfinite_centre(centre, tmp_path):
    with pytest.raises(ValueError, match="centre must be finite"):
        xarch_transfer.sweep(tmp_path / "unused.jsonl", "vit", "sp", 2, 1, 1, [], centre, (2, 1), max_extend=0)


def test_transfer_fine_grid_remains_distinct_and_extends_by_spacing(monkeypatch, tmp_path):
    def fake_cached_run(path, **kwargs):
        exponent = math.log2(kwargs["lr"])
        optimum = -3.99981 + 0.00002 * math.log2(kwargs["width"] / 2)
        loss = math.exp(((exponent - optimum) / 0.0001) ** 2)
        return {**kwargs, "val_loss": loss, "test_loss": 1.0}

    monkeypatch.setattr(xarch_transfer, "cached_run", fake_cached_run)
    identity = dict(task="vit", method="sp", width=2, depth=1, seed=0, steps=1, reference=(2, 1), wd=0.0)
    assert X.key({**identity, "lr": 2.0 ** -4.0}) != X.key({**identity, "lr": 2.0 ** -3.9999})
    records = xarch_transfer.sweep(
        tmp_path / "unused.jsonl", "vit", "sp", 2, 1, 1, [0, 1], -4.0, (2, 1), spacing=0.0001, max_extend=1
    )
    for seed in (0, 1):
        seed_records = [record for record in records if record["seed"] == seed]
        points = sorted(math.log2(record["lr"]) for record in seed_records)
        assert points == pytest.approx([-4.0003, -4.0002, -4.0001, -4.0, -3.9999, -3.9998, -3.9997])
        assert len(set(points)) == len(points)
        assert points[-1] - points[-2] == pytest.approx(0.0001)
        losses = [next(record["val_loss"] for record in seed_records if math.log2(record["lr"]) == point)
                  for point in points]
        assert xarch_transfer.fit_optimum(points, losses) == pytest.approx(-3.99981, abs=0.00001)

    wider = xarch_transfer.sweep(
        tmp_path / "unused.jsonl", "vit", "sp", 4, 1, 1, [0, 1], -4.0, (2, 1), spacing=0.0001, max_extend=1
    )
    assert xarch_transfer.per_seed_drifts(records + wider, "width") == pytest.approx({0: 0.00002, 1: 0.00002})


def _transfer(monkeypatch, out, *options):
    monkeypatch.setattr(sys, "argv", ["xarch_transfer.py", "--task", "vit", "--axis", "width", "--depth", "2",
                                      "--methods", "mup", "--steps", "1", "--seeds", "0,1", "--out", str(out),
                                      *options])
    xarch_transfer.main()


def _mock_training(monkeypatch):
    """Training whose optimum moves with width and depth away from the build the lr is tuned at."""
    centre = X.TASKS["vit"].centre["mup"]

    def run(task_name, method, width, depth, seed, steps, lr, reference, wd=0.0):
        shift = 0.5 * math.log2(width / reference[0]) + math.log2(depth / reference[1])
        loss = 1 + (math.log2(lr) - centre + shift) ** 2 + 0.01 * seed
        return dict(task=task_name, method=method, width=width, depth=depth, seed=seed, steps=steps, lr=lr,
                    reference=list(reference), wd=wd, batch_size=X.TASKS[task_name].batch_size, val_loss=loss,
                    test_loss=loss, seconds=0.0)

    monkeypatch.setattr(X, "run", run)


def test_sharded_transfer_sweep_matches_the_unsharded_records_and_report(tmp_path, monkeypatch, capsys):
    """One --values entry per shard, every shard naming the sweep's tuning build, reproduces the single run."""
    _mock_training(monkeypatch)
    whole, shards = tmp_path / "whole.jsonl", tmp_path / "shards.jsonl"
    _transfer(monkeypatch, whole, "--values", "64,128")
    for value in ("64", "128"):
        _transfer(monkeypatch, shards, "--values", value, "--reference", "64")
    assert {tuple(r["reference"]) for r in X.load(whole)} == {(64, 2)}
    assert sorted(map(X.key, X.load(shards))) == sorted(map(X.key, X.load(whole)))
    assert X.load(shards) == sorted(X.load(whole), key=lambda r: r["width"])
    capsys.readouterr()
    xarch_transfer.report(whole, "width")
    report = capsys.readouterr().out
    assert "{'width': 64, 'depth': 2}" in report and "lr selected at width 64): 128: " in report
    xarch_transfer.report(shards, "width")
    assert capsys.readouterr().out == report

    with pytest.raises(ValueError, match="different builds"):    # the shard's own report refuses the merge
        _transfer(monkeypatch, shards, "--values", "128", "--reference", "128")
    with pytest.raises(SystemExit):
        _transfer(monkeypatch, tmp_path / "unused.jsonl", "--values", "128")
    assert "requires --reference" in capsys.readouterr().err


def test_a_width_report_leaves_out_a_depth_sweep_sharing_its_file_and_tuning_build(tmp_path, monkeypatch, capsys):
    """Width and depth sweeps both tuned at (64, 2) in one file: the width report is the width sweep's alone."""
    _mock_training(monkeypatch)
    alone, shared = tmp_path / "alone.jsonl", tmp_path / "shared.jsonl"
    _transfer(monkeypatch, alone, "--values", "64,128")
    _transfer(monkeypatch, shared, "--values", "64,128")
    _transfer(monkeypatch, shared, "--axis", "depth", "--width", "64", "--values", "2,8")
    assert any(r["depth"] == 8 and r["width"] == 64 for r in X.load(shared))
    capsys.readouterr()
    xarch_transfer.report(alone, "width")
    report = capsys.readouterr().out
    xarch_transfer.report(shared, "width")
    assert capsys.readouterr().out == report
