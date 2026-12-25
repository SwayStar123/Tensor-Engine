import json
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
import torch.distributed.checkpoint
from experiments.models import deepseek
from experiments.models.deepseek import Dims
from experiments.models.llama import Llama
from experiments.release import arms, train
from experiments.release.arms import (
    target_scale,
    _width_scaled_shapes,
    build,
    construct,
    initialize,
)
from experiments.release.config import RunConfig
from experiments.release.train import main as train_main
from tensor_engine import ADAM, derive_for, trace


TINY_DIMS = {
    "head_dim": 16,
    "rotary_dim": 4,
    "index_dim": 8,
    "index_heads": 2,
    "window": 16,
    "groups": 2,
    "topk_encoder": 8,
    "topk_decoder": 8,
}


def _write_data(root, *, seq=128, windows=40):
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    splits = {}
    for offset, split in enumerate(("train", "val", "test")):
        values = ((np.arange(windows * seq + 1) + offset * 17) % 320).astype("<u2")
        filename = f"{split}.bin"
        values.tofile(data / filename)
        splits[split] = [{"file": filename, "tokens": len(values), "sha256": ""}]
    (data / "manifest.json").write_text(json.dumps({"dtype": "uint16", "splits": splits}))


TINY = set()    # the names of the configs `_tiny_config` built
REAL_AUTHORIZE = train.authorize


@pytest.fixture
def tiny_registry(monkeypatch):
    """For a module that opts in with `pytestmark`: the trainer admits the tiny configs no release phase registers
    (`TINY`) and authorizes every other config for real."""
    monkeypatch.setattr(train, "authorize",
                        lambda config, root: None if config["name"] in TINY else REAL_AUTHORIZE(config, root))


pytestmark = pytest.mark.usefixtures(tiny_registry.__name__)    # the trainer checks train tiny configs no phase registers


def _tiny_config(root, name, arch="llama", arm="engine", **changes):
    values = dict(
        name=name, stage="smoke", arch=arch, arm=arm, width=64, depth=1,
        experts=4 if arch == "deepseek" else 0,
        dims=TINY_DIMS if arch == "deepseek" else {}, vocab=320, seq=128,
        head_dim=16, qk_norm=True, log2_lr=-8, seed=7, batch_seqs=8,
        tokens=2 * 8 * 128, micro_seqs=4, warmup_frac=0.1,
        final_lr_frac=0.1, betas=[0.9, 0.95], eps=1e-8,
        weight_decay=0.1, clip=None if arm == "engine" else 1.0,
        sp_init_std=0.02, mup_base_width=64,
        trace_axes={"width": [64, 128], "depth": [1, 2], **({"experts": [4, 8]} if arch == "deepseek" else {})},
        reference={"width": 64, "depth": 1, **({"experts": 4} if arch == "deepseek" else {}), "batch_seqs": 4,
                   "tokens": 512},
        eval_every=1,
        eval_tokens=128, final_eval_tokens=128, data_dir="data",
        compile=False, act_ckpt=False, parallel="ddp", ckpt_minutes=0,
        deterministic=True, engine_hold_betas=False, nodes=1, ranks_per_node=1,
    )
    values.update(changes)
    cfg = RunConfig(**values)
    path = root / f"{name}.json"
    cfg.dump(path)
    TINY.add(name)
    return cfg, path


def _records(root, name, kind=None):
    rows = [json.loads(line) for line in (root / "runs" / name / "log.jsonl").read_text().splitlines()]
    return rows if kind is None else [row for row in rows if row["kind"] == kind]


def test_engine_group_coefficients_and_controls(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(
        tmp_path, "engine-groups", width=128, batch_seqs=8,
        tokens=2048, reference={"width": 64, "depth": 1, "batch_seqs": 4, "tokens": 512},
        engine_hold_betas=True,
    )
    assert train_main(path) == 0
    start = _records(tmp_path, cfg.name, "start")[0]
    logged = {group["name"]: group for group in start["engine"]["groups"]}
    model, _, info = build(replace(cfg, engine_hold_betas=False))
    ratios = info["traced"].ratios(target_scale(cfg))
    for name in ("blocks.0.mixer.wq.weight", "out.weight"):
        engine_name = info["traced"].engine_name(name)
        expected = info["rules"][engine_name].lr.value(ratios) * 2**cfg.log2_lr
        assert logged[name]["lr"] == expected
    assert all(group["betas"] == cfg.betas for group in logged.values())


def test_engine_groups_are_the_base_values_at_the_tuning_build_and_move_from_there(tmp_path):
    """The reference (here a proxy at width 128, depth 2) is where the base constants are tuned, not the trace base
    (64, 1): there every group's lr, eps, weight decay and betas are the base values; at a target, each moves by its
    rule's proxy-to-target factor (a beta by its complement's)."""
    proxy = {"width": 128, "depth": 2, "batch_seqs": 4, "tokens": 256}
    cfg, _ = _tiny_config(tmp_path, "tuned-at", **proxy, reference=proxy)
    base = {"lr": 2**cfg.log2_lr, "eps": cfg.eps, "weight_decay": cfg.weight_decay}
    _, at_proxy, info = build(cfg)
    assert at_proxy
    for group in at_proxy:
        assert [group[c] for c in base] == pytest.approx(list(base.values()), rel=1e-12), group["name"]
        assert group["betas"] == pytest.approx(cfg.betas, rel=1e-12), group["name"]
    target = replace(cfg, width=256, depth=4, batch_seqs=8, tokens=2048)
    _, at_target, _ = build(target)
    traced, rules = info["traced"], info["rules"]
    to_target, to_proxy = traced.ratios(target_scale(target)), traced.ratios(arms.tuned_scale(cfg))

    def factor(scale):
        return scale.value(to_target) / scale.value(to_proxy)

    moved = set()
    for group in at_target:
        rule = rules[traced.engine_name(group["name"])]
        for coefficient, value in base.items():
            assert group[coefficient] == pytest.approx(value * factor(getattr(rule, coefficient)), rel=1e-12), (
                group["name"], coefficient)
        complements = (rule.one_minus_beta1, rule.one_minus_beta2)
        assert group["betas"] == pytest.approx([1 - (1 - b) * factor(c) for b, c in zip(cfg.betas, complements)],
                                               rel=1e-12), group["name"]
        moved |= {(c, "trace") for c in base if getattr(rule, c).value(to_proxy) != pytest.approx(1, rel=1e-6)}
        moved |= {(c, "target") for c, value in zip(("one_minus_beta1", "one_minus_beta2"), complements)
                  if factor(value) != pytest.approx(1, rel=1e-6)}
    # every value moves: lr, eps and decay from the trace base (which would give other values), the betas to the target
    assert moved == {("lr", "trace"), ("eps", "trace"), ("weight_decay", "trace"), ("one_minus_beta1", "target"),
                     ("one_minus_beta2", "target")}


def test_llama_smoke_dims_trace_derives_with_sdpa_gqa():
    builder = lambda width, depth: Llama(width, depth, vocab=320, seq=128, head_dim=16)
    traced = trace(
        builder,
        lambda model: (torch.randint(0, 320, (2, 128)),),
        None,
        {"idx": "BT"},
        axes={"width": [64, 128], "depth": [1, 2]},
    )
    assert derive_for(traced.graph, ADAM).issues == []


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


def test_axis_rule_diff_width_classes_agree_with_the_arms_shapes():
    """`tools/axis_rule_diff.width_classes` (a graph parameter's class from its fans along width) equals the muP arm's
    `_width_scaled_shapes` (from the shapes of two builds) on the release Llama, for every traced parameter."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from axis_rule_diff import width_classes
    from experiments.release import arms
    cfg = _classification_config("llama")
    traced, _, _ = arms.engine(cfg)
    graph_classes = width_classes(traced.graph)
    shapes = _width_scaled_shapes(cfg)
    assert {traced.engine_name(name): kind for name, kind in shapes.items()} == graph_classes


def test_engine_init_does_not_depend_on_whether_the_trace_was_cached(tmp_path):
    cfg, _ = _tiny_config(tmp_path, "cache-state")

    def initialized():
        model = construct(cfg)
        initialize(cfg, model)
        return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

    arms._cached_engine.cache_clear()
    cold = initialized()    # traces, drawing random inputs
    warm = initialized()    # hits the cache
    for name, parameter in cold.items():
        torch.testing.assert_close(warm[name], parameter, rtol=0, atol=0)


@pytest.mark.parametrize("tamper", ["not_adamw", "ungrouped"])
def test_engine_arm_refuses_rules_adamw_would_drop(tmp_path, tamper):
    cfg, _ = _tiny_config(tmp_path, f"drop-{tamper}", "llama")
    model = construct(cfg)
    info = initialize(cfg, model)
    name = next(iter(info["rules"]))
    if tamper == "not_adamw":       # refused against the arm's descriptor where its groups are rendered
        info["rules"] = {**info["rules"], name: replace(info["rules"][name], stock=None)}
        expected, error = "torch.optim.None where the descriptor executes torch.optim.AdamW", ValueError
    else:
        info["rules"] = {**info["rules"], name: replace(info["rules"][name], lr=None)}
        expected, error = "never be updated", ValueError
    with pytest.raises(error, match=expected):
        arms.make_groups(cfg, model, info)


def test_engine_arm_refuses_a_group_missing_an_adamw_hyperparameter(tmp_path):
    cfg, _ = _tiny_config(tmp_path, "drop-incomplete", "llama")
    model, groups, info = build(cfg)
    arms._require_adamw_executes_rules(info["rules"], model, groups)
    del groups[0]["eps"]
    with pytest.raises(ValueError, match=f"missing an AdamW hyperparameter.*{groups[0]['name']}"):
        arms._require_adamw_executes_rules(info["rules"], model, groups)


def test_deepseek_balancer_updates_the_bias_against_the_load_and_adds_the_sequence_balance_loss():
    """The trainer's MoE balancing as the source states it: the loss term is alpha sum_i f_i P_i per sequence
    (f_i = N / (k T) unbiased top-k memberships of i, P_i the mean normalised score), the bias update after a step moves each
    expert's bias by the speed against its load's side of the mean; a model built without the balancer has neither."""
    torch.manual_seed(0)
    moe = deepseek.MoE(16, 4, balancer=True, sparse_moe=True)
    moe.balance.copy_(torch.tensor([0.3, 0.0, -0.2, 0.0]))
    x = torch.randn(3, 8, 16)
    moe(x)
    scores = torch.sqrt(torch.nn.functional.softplus(moe.router(x)))
    chosen = torch.zeros(3, 8, 4).scatter(-1, (scores + moe.balance).topk(2, dim=-1).indices, 1.0)
    unbiased = torch.zeros(3, 8, 4).scatter(-1, scores.topk(2, dim=-1).indices, 1.0)
    assert not torch.equal(chosen, unbiased)        # the bias moves the selection, not the loss's indicator
    per_sequence = [sum(4 / (2 * 8) * unbiased[b, :, i].sum() * (scores[b, :, i] / scores[b].sum(-1)).mean()
                        for i in range(4)) for b in range(3)]
    assert torch.allclose(moe.balance_loss, deepseek.BALANCE_WEIGHT * torch.stack(per_sequence).mean())
    assert moe.balance_loss.requires_grad and train.training_loss(moe, torch.zeros(1, 1, 2),
                                                                 torch.zeros(1, 1, dtype=torch.long))[2] == [
        moe.balance_loss]
    load = chosen.sum((0, 1))
    assert moe.load.tolist() == load.tolist() and load.max() > load.min()
    before = moe.balance.clone()
    spread = train.rebalance(moe, 1)
    assert spread == (float(load.max() / load.mean()), float(load.min() / load.mean()))
    assert torch.allclose(moe.balance - before, deepseek.BIAS_SPEED * torch.sign(load.mean() - load))
    assert moe.load is None
    off = deepseek.MoE(16, 4, sparse_moe=True)
    off(x)
    assert off.load is None and off.balance_loss is None and train.rebalance(off, 1) is None
    assert not off.balance.any()


def test_a_deepseek_run_balances_its_experts_and_logs_their_exposure(tmp_path, monkeypatch):
    """The trainer runs DeepSeek with its MoE balancing: every train record carries the balance loss and the step's
    exposure spread over the MoEs (its largest max / mean load, its least expert's share)."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "deepseek-balanced", arch="deepseek", arm="sp")
    assert train_main(path) == 0
    rows = _records(tmp_path, cfg.name, "train")
    assert rows and all(row["balance_loss"] > 0 for row in rows)
    assert all(0 <= row["exposure_worst_share"] <= 1 <= row["exposure_max_over_mean"] <= cfg.experts / 2
               for row in rows)


def test_an_engine_deepseek_run_reads_the_same_premises_with_the_balancer_observing(tmp_path, monkeypatch):
    """The balancer's bookkeeping runs inside the step-0 forwards the premise read observes, on a graph traced
    without it: the engine arm starts, and its premise evidence is what the same run reads without the balancer."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "deepseek-engine", arch="deepseek", arm="engine")
    assert train_main(path) == 0
    (balanced,) = _records(tmp_path, cfg.name, "premises")
    assert all(row["exposure_max_over_mean"] >= 1 for row in _records(tmp_path, cfg.name, "train"))
    construct = arms.construct
    monkeypatch.setattr(arms, "run_model", lambda cfg: construct(cfg, indexer_loss=True))
    plain, path = _tiny_config(tmp_path, "deepseek-engine-unbalanced", arch="deepseek", arm="engine")
    assert train_main(path) == 0
    (unbalanced,) = _records(tmp_path, plain.name, "premises")
    assert all(row["exposure_max_over_mean"] is None for row in _records(tmp_path, plain.name, "train"))
    assert balanced == unbalanced
