"""experiments/coord_check_axes.py and hdit_diffusion.py: the analysis on records of known slopes, the record schema,
resumability, the refusal of undetermined rules, and a tiny real run of both arms."""
from __future__ import annotations

import ast
import dataclasses
import math
import pickle
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import experiments.coord_check_axes as c
import experiments.hdit_diffusion as hd
import tensor_engine
from tensor_engine import ADAM, Graph, Undetermined, derive, parameterize

TOLERANCE = c.EXPONENT_TOLERANCE


def by_ratio(function, seeds=3):
    return {r: [function(r, s) for s in range(seeds)] for r in c.RATIOS}


def records_of(arm, condition, delta, init_rms=None, stacks=("down",), seeds=3):
    """Records (all ratios, ``seeds`` seeds) whose module values are ``delta[name](ratio, seed)``."""
    return [{"schema": c.SCHEMA, "arm": arm, "condition": list(condition), "ratio": r, "seed": s, "steps": 1,
             "lr": 1.0, "batch": 1, "axes": {}, "seconds": 2.0, "losses": [1.0], "stacks": list(stacks), "lrs": {},
             "init_rms": {n: f(r, s) for n, f in (init_rms or {"m": lambda r, s: 1.0}).items()},
             "delta": {n: f(r, s) for n, f in delta.items()}}
            for r in c.RATIOS for s in range(seeds)]


# ---------------------------------------------------------------- slopes of known curves

def test_constant_exponent_is_recovered_by_the_mean_the_seeds_and_the_last_doubling():
    fit = c.fit_module(by_ratio(lambda r, s: 3.0 * r ** 0.1))
    assert fit.status == "fit" and fit.passes and not fit.noise_limited
    assert fit.slope == pytest.approx(0.1) and fit.last == pytest.approx(0.1)
    assert fit.seed_slopes == pytest.approx((0.1, 0.1, 0.1))
    steep = c.fit_module(by_ratio(lambda r, s: r ** -0.5))
    assert steep.slope == pytest.approx(-0.5) and not steep.passes and not steep.noise_limited


def test_flattening_transient_fails_on_the_mean_but_its_last_doubling_is_flat():
    # log2 values 0, -0.6, -0.8, -0.8 at ratios 1, 2, 4, 8: least-squares slope -1.3 / 5, last doubling 0
    fit = c.fit_module({r: [2.0 ** y] * 3 for r, y in zip(c.RATIOS, (0.0, -0.6, -0.8, -0.8))})
    assert fit.slope == pytest.approx(-0.26) and fit.last == pytest.approx(0.0, abs=1e-12)
    assert not fit.passes and not fit.noise_limited


def test_seeds_straddling_the_threshold_are_noise_limited():
    # seed slopes 0, 0, 0.6: the seed-mean slope is 0.29 (fails), two seeds are inside the tolerance
    fit = c.fit_module(by_ratio(lambda r, s: r ** (0.6 if s == 2 else 0.0)))
    assert fit.slope == pytest.approx(0.290, abs=0.005)
    assert not fit.passes and fit.noise_limited
    assert (min(fit.seed_slopes), max(fit.seed_slopes)) == pytest.approx((0.0, 0.6))
    assert not c.fit_module(by_ratio(lambda r, s: r ** 0.5)).noise_limited
    assert not c.fit_module(by_ratio(lambda r, s: r ** (0.05 * s))).noise_limited


def test_zero_and_non_finite_modules_are_not_fitted():
    assert c.fit_module(by_ratio(lambda r, s: 0.0)).status == "structural_zero"
    assert not c.fit_module(by_ratio(lambda r, s: 0.0)).judged
    some = c.fit_module(by_ratio(lambda r, s: 0.0 if r == 8 else 1.0))
    assert some.status == "zero_in_some_runs" and some.judged and not some.passes
    broken = c.fit_module(by_ratio(lambda r, s: math.nan if s == 1 else 1.0))
    assert broken.status == "non_finite" and not broken.passes


def test_blocks_of_a_stack_pool_by_rms_under_one_name():
    records = records_of("engine", ("depth_mid",), {"down.0.x": lambda r, s: 3.0, "down.1.x": lambda r, s: 4.0,
                                                   "other.0.x": lambda r, s: 1.0})
    table = c.pooled(records, "delta")
    assert set(table) == {"down.*.x", "other.0.x"}
    assert table["down.*.x"][1] == pytest.approx([math.sqrt((9 + 16) / 2)] * 3)
    assert c.canonical("down.12.attn.out_proj", ["down"]) == "down.*.attn.out_proj"
    assert c.canonical("down.0", ["down"]) == "down.*" and c.canonical("downy.0", ["down"]) == "downy.0"


# ---------------------------------------------------------------- the report

def test_report_judges_the_engine_arm_and_lists_depth_scaled_failures():
    delta = {"good": lambda r, s: r ** 0.05, "bad": lambda r, s: r ** -1.0, "dead": lambda r, s: 0.0}
    lines = c.condition_lines("engine", ("depth_mid",), records_of("engine", ("depth_mid",), delta), {})
    text = "\n".join(lines)
    assert "3 modules, 1 structurally zero, 2 fitted, 1 fail" in text and "criterion: FAIL" in text
    assert "failing, not depth-scaled: bad -1.00" in text and "dead" not in text.split("worst:")[1].split("\n")[0]
    flagged = "\n".join(c.condition_lines("engine", ("depth_mid",), records_of("engine", ("depth_mid",), delta),
                                          {"bad": "-1"}))
    assert "failing: 1 (1 depth-scaled, 0 noise-limited); without depth-scaled: 0" in flagged
    assert "criterion: FAIL; PASS without depth-scaled" in flagged and "bad -1.00" in flagged
    assert "failing, not depth-scaled: none" in flagged
    passing = "\n".join(c.condition_lines("engine", ("depth_mid",), records_of("engine", ("depth_mid",), {"good": delta["good"]}), {}))
    assert "criterion: PASS" in passing
    standard = "\n".join(c.condition_lines("standard", ("depth_mid",), records_of("standard", ("depth_mid",), delta), {}))
    assert "criterion" not in standard


def test_report_lists_noise_limited_modules_and_focus_slopes():
    delta = {"merge.proj": lambda r, s: r ** (0.6 if s == 2 else 0.0)}
    text = "\n".join(c.condition_lines("engine", ("width_outer",), records_of("engine", ("width_outer",), delta), {}))
    assert "noise-limited" in text and "failing: 1 (0 depth-scaled, 1 noise-limited)" in text
    assert "focus: merge.proj +0.29 seeds [+0.00,+0.60] last +0.35" in text


def test_group_refuses_incomplete_runs():
    records = records_of("engine", ("depth_mid",), {"m": lambda r, s: 1.0})
    assert set(c.group(records)) == {("engine", ("depth_mid",))}
    with pytest.raises(ValueError, match="incomplete"):
        c.group(records[1:])
    with pytest.raises(ValueError, match="incomplete"):
        c.group(records + records[:1])


# ---------------------------------------------------------------- data

def unique_images(n):
    x = torch.zeros(n, 3, hd.IMAGE, hd.IMAGE, dtype=torch.uint8)
    x[:, 0, 0, 0] = torch.arange(n) % 256
    x[:, 0, 0, 1] = torch.arange(n) // 256
    return x


def ids(x):
    """The image index encoded by `unique_images`, from float images in [-1, 1]."""
    raw = ((x[:, 0, 0, :2] + 1) * 127.5).round().long()
    return (raw[:, 0] + 256 * raw[:, 1]).tolist()


def test_splits_are_disjoint_seeded_and_in_range():
    images = hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)
    assert (len(images.train), len(images.val), len(images.test)) == (275, 25, 20)
    assert not set(ids(images.train)) & set(ids(images.val)) and len(set(ids(images.train)) | set(ids(images.val))) == 300
    assert len(set(ids(images.test))) == 20 and set(ids(images.test)) <= set(range(40))
    assert images.train.min() >= -1 and images.train.max() <= 1
    again = hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)
    assert ids(again.val) == ids(images.val) and ids(again.test) == ids(images.test)
    with pytest.raises(ValueError, match="leaves no training images"):
        hd.split_images(unique_images(10), unique_images(10), val_images=10)


def test_loader_reads_the_cifar_batches_folder(tmp_path):
    train = unique_images(100)
    test = unique_images(30)
    for i in range(5):
        chunk = train[20 * i:20 * (i + 1)]
        (tmp_path / f"data_batch_{i + 1}").write_bytes(pickle.dumps({b"data": chunk.reshape(20, -1).numpy(), b"labels": [0] * 20}))
    (tmp_path / "test_batch").write_bytes(pickle.dumps({b"data": test.reshape(30, -1).numpy(), b"labels": [0] * 30}))
    loaded = hd.load_cifar(tmp_path, val_images=10, test_images=12)
    expected = hd.split_images(train, test, 10, 12)
    for part in ("train", "val", "test"):
        assert torch.equal(getattr(loaded, part), getattr(expected, part))


def test_noise_law_and_seeded_batches():
    x0 = torch.zeros(6, 3, 4, 4)
    (noisy, c_noise), eps = hd.diffusion_batch(x0, torch.Generator().manual_seed(0))
    sigma = torch.exp(4 * c_noise)[:, :, None, None]
    assert torch.allclose(noisy, sigma * eps / torch.sqrt(1 + sigma ** 2), atol=1e-6)
    images = hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)
    a, b = (hd.train_batch(images, np.random.default_rng(3), 8) for _ in range(2))
    assert torch.equal(a[0][0], b[0][0]) and torch.equal(a[1], b[1])
    other = hd.train_batch(images, np.random.default_rng(4), 8)
    assert not torch.equal(a[0][0], other[0][0])
    (v1, _), e1 = hd.eval_batch(images, "val", 10, 7)
    (v2, _), e2 = hd.eval_batch(images, "val", 10, 7)
    assert torch.equal(v1, v2) and torch.equal(e1, e2) and v1.shape == (10, 3, 32, 32)
    with pytest.raises(ValueError):
        hd.eval_batch(images, "val", 26, 7)


# ---------------------------------------------------------------- the engine path

@pytest.fixture(scope="module")
def engine():
    """The real 4-axis HDiT derivation (about 90 s), so the tests using it are slow."""
    return hd.hdit_engine()


@pytest.fixture(scope="module")
def images():
    return hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)


def toy_rules():
    """A cheap derivation and its Adam rules (the real HDiT derivation takes minutes)."""
    graph = Graph()
    d_in, width, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
    hidden = graph.act(graph.linear(graph.input("x", d_in), width, "W_in"), "relu")
    graph.loss(graph.linear(hidden, d_out, "W_out"))
    derivation = derive(graph)
    return derivation, parameterize(derivation, ADAM)


def test_engine_refuses_issues_and_undetermined_rules(monkeypatch):
    derivation, rules = toy_rules()
    hd.check_derivation(derivation, rules)
    issues = types.SimpleNamespace(issues=["missing rule"])
    with pytest.raises(RuntimeError, match="derivation issues"):
        hd.check_derivation(issues, rules)
    broken = {**rules, "W_in": dataclasses.replace(rules["W_in"], eps=Undetermined("no theory"))}
    with pytest.raises(RuntimeError, match="engine rules undetermined: .*W_in.eps"):
        hd.check_derivation(derivation, broken)
    # hdit_engine goes through the check (its derivation is replaced: the real one takes minutes)
    monkeypatch.setattr(hd, "derive", lambda graph: derivation)
    monkeypatch.setattr(hd, "parameterize", lambda derived, optimizer: broken)
    with pytest.raises(RuntimeError, match="undetermined"):
        hd.hdit_engine()
    monkeypatch.setattr(hd, "derive", lambda graph: issues)
    with pytest.raises(RuntimeError, match="derivation issues"):
        hd.hdit_engine()


def test_experiments_use_only_the_public_api():
    for module in (c, hd):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] == "tensor_engine" for alias in node.names), module.__name__
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "tensor_engine":
                if node.module == "tensor_engine":
                    assert {alias.name for alias in node.names} <= set(tensor_engine.__all__), module.__name__
                else:
                    assert node.module == "tensor_engine.model_zoo.hdit", node.module


@pytest.fixture(scope="module")
def tiny(engine, images, tmp_path_factory):
    out = tmp_path_factory.mktemp("coord")
    options = dict(seeds=1, steps=1, batch=2, probe_batch=2, log=lambda line: None)
    done = c.run_sweep(images, out, engine, conditions=[("width_outer",)], ratios=(1, 2), **options)
    done += c.run_sweep(images, out, engine, conditions=[("depth_mid",)], ratios=c.RATIOS, **options)
    return out, done, options


@pytest.mark.slow
def test_tiny_run_writes_one_schema_checked_file_per_run(tiny):
    out, done, _ = tiny
    assert done == len(list(out.glob("*.json"))) == 2 * 2 + 2 * 4
    records = c.load_records(out)
    assert {(r["arm"], tuple(r["condition"]), r["ratio"]) for r in records} == \
        {(a, ("width_outer",), r) for a in c.ARMS for r in (1, 2)} | {(a, ("depth_mid",), r) for a in c.ARMS for r in c.RATIOS}
    record = next(r for r in records if r["arm"] == "engine" and r["ratio"] == 2 and r["condition"] == ["width_outer"])
    assert record["axes"] == {"width_outer": 64, "width_mid": 64, "depth_outer": 1, "depth_mid": 1}
    assert len(record["losses"]) == 1 and record["delta"].keys() == record["init_rms"].keys()
    assert all(math.isfinite(v) for v in record["delta"].values())
    assert c.record_path(out, "engine", ("width_outer",), 2, 0).exists()
    (out / "bad.json").write_text("{}")
    with pytest.raises(ValueError, match="not a schema"):
        c.load_records(out)
    (out / "bad.json").unlink()


@pytest.mark.slow
def test_sweep_is_resumable_and_runs_are_deterministic(tiny, engine, images):
    out, _, options = tiny
    before = {p.name: p.stat().st_mtime_ns for p in out.glob("*.json")}
    assert c.run_sweep(images, out, engine, conditions=[("width_outer",)], ratios=(1, 2), **options) == 0
    assert {p.name: p.stat().st_mtime_ns for p in out.glob("*.json")} == before
    victim = c.record_path(out, "standard", ("width_outer",), 2, 0)
    kept = c.load_records(out)
    victim.unlink()
    assert c.run_sweep(images, out, engine, conditions=[("width_outer",)], ratios=(1, 2), **options) == 1
    again = next(r for r in c.load_records(out) if r["arm"] == "standard" and r["ratio"] == 2 and r["condition"] == ["width_outer"])
    original = next(r for r in kept if r["arm"] == "standard" and r["ratio"] == 2 and r["condition"] == ["width_outer"])
    assert again["delta"] == original["delta"] and again["losses"] == original["losses"]


@pytest.mark.slow
def test_engine_arm_applies_the_derived_rules_and_standard_does_not(tiny, engine):
    out, _, _ = tiny
    traced, _, rules = engine
    lr = c.LR
    records = {r["arm"]: r for r in c.load_records(out) if r["ratio"] == 2 and r["condition"] == ["width_outer"]}
    engine_record, standard_record = records["engine"], records["standard"]
    ratios = traced.ratios(engine_record["axes"])
    assert engine_record["lrs"] and engine_record["lrs"].keys() == standard_record["lrs"].keys()
    for name, value in engine_record["lrs"].items():
        assert value == pytest.approx(lr * rules[traced.engine_name(name)].lr.value(ratios)), name
    assert any(v != lr for v in engine_record["lrs"].values())
    assert set(standard_record["lrs"].values()) == {lr}
    assert engine_record["init_rms"] != standard_record["init_rms"]


@pytest.mark.slow
def test_analysis_runs_on_real_records_and_flags_the_depth_scaled_stack(tiny, engine):
    out, _, _ = tiny
    records = [r for r in c.load_records(out) if r["condition"] == ["depth_mid"]]
    text = c.analysis_text(records, engine)
    assert "engine   depth_mid" in text and "standard depth_mid" in text and "criterion:" in text
    traced, _, rules = engine
    assert c.depth_scaled(traced, rules, ("width_outer",)) == {}
    flags = c.depth_scaled(traced, rules, ("depth_mid",))
    assert flags and all(name.startswith("mid.") for name in flags)
    for name, exponents in flags.items():
        owned = [rule.lr.get("depth_mid") for key, rule in rules.items() if c.canonical(key.rsplit(".", 1)[0], traced.stacks) == name]
        assert any(e != 0 for e in owned) and exponents
