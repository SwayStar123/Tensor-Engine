import json
import math
import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import signal
import sys
import numpy as np
import pytest
import torch
import torch.distributed.checkpoint
import torch.nn.functional as F
from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.models.llama import MIXERS, Llama
from experiments.release import arms, gates, train
from experiments.release.arms import target_scale, _width_scaled_shapes, assert_fast_matches_reference, build, construct, initialize
from experiments.release.config import RunConfig
from experiments.release.data import Order, Shards
from experiments.release.train import Throughput, _eval_windows, _ema_update, _load, _save, _swap, is_logged, next_logged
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


def test_ema_update_and_swap_match_hand_computation():
    decay = 2 ** (-1 / 3)
    params = {"w": torch.tensor([1.0, -2.0]), "b": torch.tensor([0.5])}
    ema = {name: value.clone() for name, value in params.items()}
    params["w"] += torch.tensor([1.0, 1.0])
    params["b"] -= 1.0
    _ema_update(ema, params, decay)
    torch.testing.assert_close(ema["w"], decay * torch.tensor([1.0, -2.0]) + (1 - decay) * torch.tensor([2.0, -1.0]), rtol=0, atol=1e-7)
    torch.testing.assert_close(ema["b"], decay * torch.tensor([0.5]) + (1 - decay) * torch.tensor([-0.5]), rtol=0, atol=1e-7)
    trained, averaged = {k: v.clone() for k, v in params.items()}, {k: v.clone() for k, v in ema.items()}
    _swap(params, ema)
    assert all(torch.equal(params[k], averaged[k]) and torch.equal(ema[k], trained[k]) for k in params)
    _swap(params, ema)
    assert all(torch.equal(params[k], trained[k]) and torch.equal(ema[k], averaged[k]) for k in params)


def test_ema_update_over_steps_weights_the_init_and_each_value_by_the_closed_form():
    """After T updates the EMA is d^T x_0 + Σ_t (1 - d) d^(T-t) x_t (weights summing to 1), at the half-life decay
    d = 2^(-1/h) the trainer uses: the init's weight after h steps is 1/2."""
    halflife, steps = 3, 7
    decay = 2 ** (-1 / halflife)
    generator = torch.Generator().manual_seed(0)
    values = [torch.randn(5, generator=generator, dtype=torch.float64) for _ in range(steps + 1)]    # x_0 .. x_T
    ema = {"w": values[0].float()}
    for x in values[1:]:
        _ema_update(ema, {"w": x.float()}, decay)
    weights = [decay**steps] + [(1 - decay) * decay ** (steps - t) for t in range(1, steps + 1)]
    assert sum(weights) == pytest.approx(1.0, abs=1e-12)
    expected = sum(w * x.float().double() for w, x in zip(weights, values))
    torch.testing.assert_close(ema["w"].double(), expected, rtol=0, atol=steps * 2**-23 * float(max(abs(x).max() for x in values)))
    assert decay**halflife == pytest.approx(0.5, abs=1e-15)


def test_checkpoint_round_trips_the_ema(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    ema = {name: torch.randn_like(p) for name, p in model.named_parameters()}
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1, ema)
    restored = {name: torch.zeros_like(value) for name, value in ema.items()}
    _load(tmp_path, model, optimizer, 0, 1, restored)
    assert all(torch.equal(restored[name], ema[name]) for name in ema)


def test_ema_evaluates_at_the_end_and_resumes_bit_exact(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=64)
    common = {"tokens": 4 * 8 * 128, "ema_halflife": 2}
    _, full_path = _tiny_config(tmp_path, "ema-full", **common)
    stopped, stopped_path = _tiny_config(tmp_path, "ema-resumed", stop_at_step=2, **common)
    _, plain_path = _tiny_config(tmp_path, "ema-none", tokens=common["tokens"])
    assert train_main(full_path) == 0
    assert train_main(plain_path) == 0
    assert train_main(stopped_path) == 3
    replace(stopped, stop_at_step=None).dump(stopped_path)
    assert train_main(stopped_path) == 0

    final = {name: json.loads((tmp_path / "runs" / name / "final.json").read_text()) for name in ("ema-full", "ema-resumed", "ema-none")}
    full = final["ema-full"]
    assert math.isfinite(full["ema_val_loss"]) and math.isfinite(full["ema_test_loss"])
    assert full["ema_val_loss"] != full["val_loss"] and full["ema_test_loss"] != full["test_loss"]
    assert final["ema-none"]["ema_val_loss"] is None and final["ema-none"]["ema_test_loss"] is None
    for key in ("ema_val_loss", "ema_test_loss"):
        assert final["ema-resumed"][key] == full[key]
    ema_rows = [row for row in _records(tmp_path, "ema-full", "eval") if row.get("weights") == "ema"]
    assert [(row["split"], row["loss"]) for row in ema_rows] == [("val", full["ema_val_loss"]), ("test", full["ema_test_loss"])]


def test_the_trained_ema_is_the_recursion_over_the_parameters_after_every_optimizer_step(tmp_path, monkeypatch):
    """Record the parameters before the first and after every `AdamW.step` and each `_ema_update` call: the updates
    alternate with the steps (one after each), and the final EMA equals the half-life recursion
    ema_t = d ema_(t-1) + (1 - d) x_t from the init, d = 2^(-1/ema_halflife) (an EMA updated before the step, or at another
    decay, moves each tensor by ~lr per step, far above the fp32 rounding tolerance)."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=64)
    halflife = 2
    cfg, path = _tiny_config(tmp_path, "ema-recursion", tokens=4 * 8 * 128, ema_halflife=halflife)
    events, seen = [], {}
    adam_step = torch.optim.AdamW.step
    ema_update = train._ema_update

    def step(self, *args, **kwargs):
        tensors = [p for group in self.param_groups for p in group["params"]]
        if not events:
            events.append(("init", [p.detach().double().clone() for p in tensors]))
        result = adam_step(self, *args, **kwargs)
        events.append(("step", [p.detach().double().clone() for p in tensors]))
        seen["tensors"] = tensors
        return result

    def update(ema, params, decay):
        events.append(("ema", None))
        seen["ema"], seen["params"] = ema, params
        return ema_update(ema, params, decay)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    monkeypatch.setattr(train, "_ema_update", update)
    assert train_main(path) == 0
    kinds = [kind for kind, _ in events]
    steps = cfg.tokens // (cfg.batch_seqs * cfg.seq)
    assert kinds == ["init"] + ["step", "ema"] * steps
    decay = 2 ** (-1 / halflife)
    index = {id(t): i for i, t in enumerate(seen["tensors"])}
    snapshots = [value for kind, value in events if kind != "ema"]    # the init, then after each step
    assert seen["ema"].keys() == seen["params"].keys() and seen["ema"]
    for name, final in seen["ema"].items():
        i = index[id(seen["params"][name])]
        expected = snapshots[0][i]
        for after in snapshots[1:]:
            expected = decay * expected + (1 - decay) * after[i]
        scale = float(max(abs(after[i]).max() for after in snapshots))
        torch.testing.assert_close(final.double(), expected, rtol=0, atol=steps * 2**-23 * scale)
        assert float((snapshots[-1][i] - expected).abs().max()) > 100 * steps * 2**-23 * scale, name    # not the last params


@pytest.mark.skipif(os.name == "nt", reason="SIGUSR1 is unavailable on Windows")
def test_sigusr1_handler_stops_at_step_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "signal-stop")
    def install(signum, handler):
        assert signum == signal.SIGUSR1
        handler(signum, None)

    monkeypatch.setattr(signal, "signal", install)
    assert train_main(path) == 3
    assert _records(tmp_path, cfg.name, "ckpt")[-1] == {
        "kind": "ckpt", "reason": "stop", "step": 1
    }


def test_finished_run_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "idempotent", arm="sp")
    assert train_main(path) == 0
    log = tmp_path / "runs" / cfg.name / "log.jsonl"
    before = log.read_bytes()
    assert train_main(path) == 0
    assert log.read_bytes() == before


@pytest.mark.parametrize("stage,handled", [("bench", True), ("W", False)])
def test_training_oom_is_only_handled_for_bench(
    tmp_path, monkeypatch, stage, handled
):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    monkeypatch.setattr(gates, "authorize", lambda config, root: None)    # a tiny stand-in W run: not gated here
    _write_data(tmp_path)
    cfg, path = _tiny_config(
        tmp_path,
        f"oom-{stage}",
        arm="sp",
        stage=stage,
        bench=handled,
        planned_stage="W" if handled else None,
        eval_every=0,
    )

    def oom(_model, _inputs):
        raise torch.OutOfMemoryError("synthetic training OOM")

    monkeypatch.setattr(Llama, "forward", oom)
    if not handled:
        with pytest.raises(torch.OutOfMemoryError, match="synthetic training OOM"):
            train_main(path)
        assert not (tmp_path / "runs" / cfg.name / "final.json").exists()
        return
    assert train_main(path) == 0
    final = json.loads((tmp_path / "runs" / cfg.name / "final.json").read_text())
    assert final["finished"] is False
    assert final["oom"] is True


def test_mup_matches_sp_only_at_base_width(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    losses = {}
    for width in (64, 128):
        for arm in ("sp", "mup"):
            name = f"equivalence-{width}-{arm}"
            _, path = _tiny_config(tmp_path, name, arm=arm, width=width)
            assert train_main(path) == 0
            final = json.loads((tmp_path / "runs" / name / "final.json").read_text())
            losses[width, arm] = (final["val_loss"], final["test_loss"])
    assert losses[64, "mup"] == losses[64, "sp"]
    assert losses[128, "mup"] != losses[128, "sp"]


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_mup_init_std_scales_by_parameter_kind(tmp_path, arch):
    # TP5 Table 3 in base-width form: hidden std / sqrt(ntilde), output std / ntilde, input std unchanged
    expected = {"hidden": 0.5, "output": 0.25, "input": 1.0}
    stds = {}
    for width in (64, 256):
        cfg, _ = _tiny_config(tmp_path, f"std-{width}", arch=arch, arm="mup", width=width)
        model, _, info = build(cfg)
        parameters = dict(model.named_parameters())
        stds[width] = {
            kind: [float(parameters[name].detach().std()) for name, k in info["mup_shapes"].items() if k == kind]
            for kind in expected
        }
    for kind, ratio in expected.items():
        assert stds[64][kind], kind
        for small, large in zip(stds[64][kind], stds[256][kind]):
            # >= 64 * 64 draws per tensor: the sample std is within ~2% (> 5 sigma) of its scale
            assert large / small == pytest.approx(ratio, rel=0.05), kind


def test_engine_group_coefficients_controls_and_roles(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(
        tmp_path, "engine-groups", width=128, batch_seqs=8,
        tokens=2048, reference={"width": 64, "depth": 1, "batch_seqs": 4, "tokens": 512},
        engine_hold_betas=True, role_lr={"hidden": 3.0},
    )
    assert train_main(path) == 0
    start = _records(tmp_path, cfg.name, "start")[0]
    logged = {group["name"]: group for group in start["engine"]["groups"]}
    model, _, info = build(replace(cfg, role_lr={"hidden": 1.0}, engine_hold_betas=False))
    ratios = info["traced"].ratios(target_scale(cfg))
    for name in ("blocks.0.mixer.wq.weight", "out.weight"):
        engine_name = info["traced"].engine_name(name)
        expected = info["rules"][engine_name].lr.value(ratios) * 2**cfg.log2_lr
        multiplier = 3.0 if logged[name]["role"] == "hidden" else 1.0
        assert logged[name]["lr"] == expected * multiplier
    assert all(group["betas"] == cfg.betas for group in logged.values())


def test_group_lr_scales_its_engine_group_only_and_refuses_unknown_groups(tmp_path):
    cfg, _ = _tiny_config(tmp_path, "group-lr", width=128, role_lr={"hidden": 3.0})
    _, plain, info = build(cfg)
    group = info["traced"].engine_name("blocks.0.mixer.wq.weight")
    _, scaled, _ = build(replace(cfg, group_lr={group: -1.5}))
    for before, after in zip(plain, scaled):
        assert before["name"] == after["name"]
        moved = info["traced"].engine_name(after["name"]) == group
        assert after["lr"] == before["lr"] * (2**-1.5 if moved else 1.0), after["name"]
    assert any(info["traced"].engine_name(g["name"]) == group for g in scaled)
    with pytest.raises(ValueError, match="names no stepped engine group"):
        build(replace(cfg, group_lr={"no.such.weight": 1.0}))
    with pytest.raises(ValueError, match="group_lr is an engine-arm control"):
        replace(cfg, arm="sp", role_lr={}, group_lr={group: 1.0})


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


def test_large_lr_divergence_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=128)
    cfg, path = _tiny_config(
        tmp_path, "diverged", arm="sp", log2_lr=10,
        tokens=16 * 8 * 128, eval_every=0,
    )
    assert train_main(path) == 0
    final = json.loads((tmp_path / "runs" / cfg.name / "final.json").read_text())
    assert final["finished"] is False
    assert isinstance(final["diverged"], int)
    assert final["val_loss"] is None
    assert final["test_loss"] is None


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
    assert_fast_matches_reference(model)
    original = torch.Tensor.index_add_

    def perturbed(tensor, dim, index, source, *args, **kwargs):
        return original(tensor, dim, index, source * 1.01, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "index_add_", perturbed)
    with pytest.raises(RuntimeError, match="fast executor"):
        assert_fast_matches_reference(model)


def test_sparse_moe_runs_forward_and_backward_under_bf16_autocast():
    torch.manual_seed(3)
    model = DeepSeekV41(64, 1, 4, vocab=320, dims=Dims(), sparse_moe=True)
    tokens = torch.randint(0, 320, (2, 16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for n, p in model.named_parameters() if "w_gate" in n)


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


@pytest.mark.parametrize("arch,mixers", [("llama", (mixer,)) for mixer in MIXERS] + [("deepseek", ("attention",))])
def test_the_trained_executors_are_causal(tmp_path, arch, mixers):
    """The executors a release run trains (`construct`: DeepSeek's sparse MoE with its indexer loss, Llama's chunked
    scans), float64: a token changed at position t leaves every logit before t unchanged."""
    cfg, _ = _tiny_config(tmp_path, f"causal-{arch}-{'-'.join(mixers)}", arch, mixers=mixers)
    net = construct(cfg, indexer_loss=arch == "deepseek").double().eval()
    idx = torch.randint(0, cfg.vocab, (2, cfg.seq), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        logits = net(idx)
        for t in (1, cfg.seq // 3, cfg.seq // 2, cfg.seq - 1):
            changed = idx.clone()
            changed[:, t] = (idx[:, t] + 1) % cfg.vocab
            torch.testing.assert_close(net(changed)[:, :t], logits[:, :t], rtol=0, atol=1e-12, msg=f"t={t}")


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_mup_classifies_every_parameter_from_its_shape(arch):
    cfg = _classification_config(arch)
    kinds = _width_scaled_shapes(cfg)
    from experiments.release.arms import construct

    small = dict(construct(cfg, fast=False).named_parameters())
    large = dict(construct(cfg.__class__(**(cfg.__dict__ | {"width": 128})), fast=False).named_parameters())
    for name, parameter in small.items():
        ratios = [] if parameter.ndim < 2 else [b / a for a, b in zip(parameter.shape[-2:], large[name].shape[-2:])]
        expected = {
            (2, 2): "hidden",
            (2, 1): "input",
            (1, 1): "fixed",
        }.get(tuple(ratios))
        if ratios == [1, 2]:
            path = name.rsplit(".", 1)[0]
            expected = "input" if isinstance(construct(cfg, fast=False).get_submodule(path), torch.nn.Embedding) else "output"
        if parameter.ndim < 2:
            expected = "vector"
        assert kinds[name] == expected, name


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


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
@pytest.mark.parametrize("ntilde", [1, 4])
def test_mup_init_and_lr_follow_tp5_table_3_base_width_form(arch, ntilde):
    """Against constant-std SP: hidden std sigma/sqrt(ntilde), output sigma/ntilde, rest as SP; lr / ntilde."""
    base = _classification_config(arch)
    sp_cfg = replace(base, arm="sp", width=64 * ntilde)
    mup_cfg = replace(sp_cfg, arm="mup")
    sp_model = construct(sp_cfg)
    initialize(sp_cfg, sp_model)
    mup_model = construct(mup_cfg)
    info = initialize(mup_cfg, mup_model)
    factor = {"hidden": ntilde**-0.5, "output": 1 / ntilde}
    lr = {group["name"]: group["lr"] for group in arms.make_groups(mup_cfg, mup_model, info)}
    sp_parameters = dict(sp_model.named_parameters())
    kinds_seen = set()
    for name, parameter in mup_model.named_parameters():
        kind = info["mup_shapes"][name]
        kinds_seen.add(kind)
        sp_parameter = sp_parameters[name]
        scale = factor.get(kind, 1)
        if ntilde == 1 or parameter.ndim < 2:
            assert torch.equal(parameter, sp_parameter), name
        else:
            torch.testing.assert_close(parameter, sp_parameter * scale, rtol=1e-6, atol=0, msg=name)
            n = parameter.numel()
            assert abs(float(parameter.detach().std()) / (sp_cfg.sp_init_std * scale) - 1) < 6 / math.sqrt(2 * n), name
        assert lr[name] == pytest.approx(2**mup_cfg.log2_lr * (1 / ntilde if kind in factor else 1)), name
    assert {"hidden", "output", "input", "vector"} <= kinds_seen


def test_checkpoint_preserves_absent_optimizer_state_and_rejects_incomplete(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    optimizer = torch.optim.AdamW(model.parameters())
    model[0](torch.randn(2, 3)).sum().backward()
    model[1].weight.grad = None
    model[1].bias.grad = None
    optimizer.step()
    assert model[1].weight not in optimizer.state
    _save(tmp_path, model, optimizer, 1, 2.0, 5, 0, 1)
    restored = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    assert _load(tmp_path, restored, restored_optimizer, 0, 1) == (1, 2.0, 5, None)
    assert restored[1].weight not in restored_optimizer.state
    torch.testing.assert_close(restored[0].weight, model[0].weight)
    for before, after in zip(model[0].parameters(), restored[0].parameters()):
        assert restored_optimizer.state[after].keys() == optimizer.state[before].keys()
        for key, value in optimizer.state[before].items():
            assert torch.equal(restored_optimizer.state[after][key], value), key
    (tmp_path / "step_1" / ".metadata").unlink()
    with pytest.raises(RuntimeError, match="no complete checkpoint"):
        _load(tmp_path, restored, restored_optimizer, 0, 1)


def test_checkpoint_falls_back_to_previous_complete_checkpoint(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1)
    _save(tmp_path, model, optimizer, 2, 2.0, 0, 0, 1)
    (tmp_path / "step_2" / "rng_0.pt").unlink()
    assert _load(tmp_path, model, optimizer, 0, 1) == (1, 1.0, 0, None)


def test_a_skipped_unusable_checkpoint_is_reported_with_its_reason(tmp_path, capsys):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1)
    _save(tmp_path, model, optimizer, 2, 2.0, 0, 0, 1)
    (tmp_path / "step_2" / "rng_0.pt").unlink()
    assert _load(tmp_path, model, optimizer, 0, 1)[0] == 1
    assert f"skipping checkpoint {tmp_path / 'step_2'}: missing rng_0.pt" in capsys.readouterr().err


def test_dropped_optimizer_state_must_be_exactly_the_parameters_without_a_gradient(tmp_path, capsys):
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    optimizer = torch.optim.AdamW(model.parameters())
    model[0](torch.randn(2, 3)).sum().backward()
    model[1].weight.grad = None
    model[1].bias.grad = None
    optimizer.step()
    _save(tmp_path, model, optimizer, 1, 2.0, 5, 0, 1)

    def restore():
        restored = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
        _load(tmp_path, restored, torch.optim.AdamW(restored.parameters()), 0, 1)

    restore()
    assert "['1.bias', '1.weight']" in capsys.readouterr().err
    meta = tmp_path / "step_1" / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "stateless": ["1.bias"]}))
    with pytest.raises(RuntimeError, match=r"no optimizer state for \['1.bias', '1.weight'\]"):
        restore()


def test_checkpoint_refuses_another_world_size_and_an_unreadable_manifest(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1)
    with pytest.raises(RuntimeError, match="written by 1 processes but this job has 2"):
        _load(tmp_path, model, optimizer, 0, 2)
    (tmp_path / "manifest.json").write_text('{"checkpoints": ["step_1"')
    with pytest.raises(RuntimeError, match="manifest.json is unreadable"):
        _load(tmp_path, model, optimizer, 0, 1)


class _Crash(Exception):
    pass


# where a save of step 3 dies: (module, function, crash after the call?, index of the call within the save)
CRASH_POINTS = {
    "after-rng": (torch, "save", True, 0),
    "after-shards": (torch.distributed.checkpoint, "save", True, 0),
    "before-rename": (os, "replace", False, 0),
    "before-manifest": (os, "replace", True, 0),
    "before-cleanup": (os, "replace", True, 1),
}
WALL_CLOCK = {"seconds", "tokens_per_s", "max_mem_gb"}


def _replayable(root, name):
    """Every record but ``start``, without the fields that depend on the machine rather than the run."""
    return [
        {key: value for key, value in row.items() if key not in WALL_CLOCK}
        for row in _records(root, name) if row["kind"] != "start"
    ]


@pytest.mark.parametrize("point", CRASH_POINTS)
def test_crash_inside_a_save_resumes_from_the_newest_complete_checkpoint(tmp_path, monkeypatch, point):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    common = dict(tokens=4 * 8 * 128, ckpt_minutes=1e-9)    # a timer checkpoint after every step
    _, full_path = _tiny_config(tmp_path, "uninterrupted", **common)
    _, crashed_path = _tiny_config(tmp_path, "crashed", **common)
    assert train_main(full_path) == 0
    owner, function, after, index = CRASH_POINTS[point]
    original_save = train._save

    def save(path, model, optimizer, step, *args):
        if step != 3:
            return original_save(path, model, optimizer, step, *args)
        original, calls = getattr(owner, function), []

        def crash(*call_args, **call_kwargs):
            calls.append(None)
            if len(calls) - 1 == index and not after:
                raise _Crash(point)
            result = original(*call_args, **call_kwargs)
            if len(calls) - 1 == index:
                raise _Crash(point)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(owner, function, crash)
            original_save(path, model, optimizer, step, *args)

    monkeypatch.setattr(train, "_save", save)
    with pytest.raises(_Crash):
        train_main(crashed_path)
    monkeypatch.setattr(train, "_save", original_save)
    assert train_main(crashed_path) == 0
    resumed_from = _records(tmp_path, "crashed", "start")[-1]["resumed_from"]
    assert resumed_from == (3 if point == "before-cleanup" else 2)
    assert _replayable(tmp_path, "crashed") == _replayable(tmp_path, "uninterrupted")
    finals = [json.loads((tmp_path / "runs" / name / "final.json").read_text()) for name in ("uninterrupted", "crashed")]
    assert [final["val_loss"] for final in finals] == [finals[0]["val_loss"]] * 2
    assert [final["test_loss"] for final in finals] == [finals[0]["test_loss"]] * 2


def test_final_record_contains_complete_typed_config(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(
        tmp_path,
        "typed-final",
        role_lr={"hidden": 2.0},
        transfer_source="own",
        duration_factor=4.0,
    )
    assert train_main(path) == 0
    final = json.loads((tmp_path / "runs" / cfg.name / "final.json").read_text())
    assert final["config"] == json.loads(json.dumps(cfg.__dict__))    # JSON reads tuples back as lists
    assert final["transfer_source"] == "own"
    assert final["role_lr"] == {"hidden": 2.0}
    assert final["duration_factor"] == 4.0


def test_checkpoint_manifest_keeps_the_newest_two_and_writes_no_latest_file(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    for step in (1, 2, 3):
        _save(tmp_path, model, optimizer, step, float(step), 0, 0, 1)
    assert json.loads((tmp_path / "manifest.json").read_text()) == {"checkpoints": ["step_3", "step_2"]}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json", "step_2", "step_3"]


def test_finished_run_keeps_no_checkpoint_and_a_rerun_prunes_a_killed_pruning(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    run = tmp_path / "runs" / "pruned"
    _, path = _tiny_config(tmp_path, "pruned", tokens=4 * 8 * 128, ckpt_minutes=1e-9)
    assert train_main(path) == 0
    assert (run / "final.json").exists()
    assert not (run / "ckpt").exists()
    assert not (run / "final.json.tmp").exists()
    (run / "ckpt" / "step_4").mkdir(parents=True)    # what a kill between final.json and the pruning leaves
    assert train_main(path) == 0
    assert not (run / "ckpt").exists()


def test_a_crash_before_final_json_keeps_a_loadable_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    run = tmp_path / "runs" / "unfinished"
    _, path = _tiny_config(tmp_path, "unfinished", tokens=4 * 8 * 128)
    original = os.replace

    def replace_final(source, target):
        if Path(target).name == "final.json":
            raise _Crash("final.json")
        return original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace_final)
        with pytest.raises(_Crash):
            train_main(path)
    assert not (run / "final.json").exists()
    model, groups, _ = build(RunConfig.load(path))
    assert _load(run / "ckpt", model, torch.optim.AdamW(groups), 0, 1)[0] == 4
    assert train_main(path) == 0
    assert _records(tmp_path, "unfinished", "start")[-1]["resumed_from"] == 4
    assert (run / "final.json").exists()
    assert not (run / "ckpt").exists()


def test_manifest_previous_is_the_newest_usable_older_checkpoint(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 10, 1.0, 0, 0, 1)
    _save(tmp_path, model, optimizer, 20, 2.0, 0, 0, 1)
    (tmp_path / "step_20" / "rng_0.pt").unlink()    # a damaged newest checkpoint: the resume falls back to step 10
    assert _load(tmp_path, model, optimizer, 0, 1)[0] == 10
    _save(tmp_path, model, optimizer, 15, 1.5, 0, 0, 1)
    assert json.loads((tmp_path / "manifest.json").read_text()) == {"checkpoints": ["step_15", "step_10"]}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json", "step_10", "step_15"]


def test_a_checkpoint_syncs_the_log_it_records_and_what_the_resume_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "durable", tokens=2 * 8 * 128, stop_at_step=1)
    run = tmp_path / "runs" / cfg.name
    synced = []
    original = train._sync

    def recording_sync(target):
        synced.append(target)
        original(target)

    written = []
    original_write = train._write_durable

    def recording_write(target, text):
        written.append(target)
        original_write(target, text)

    monkeypatch.setattr(train, "_sync", recording_sync)
    monkeypatch.setattr(train, "_write_durable", recording_write)
    assert train_main(path) == 3
    assert synced.index(run / "log.jsonl") < synced.index(run / "ckpt" / "step_1.tmp")    # before its size is recorded
    assert {run / "ckpt", run / "ckpt" / "step_1.tmp", run / "ckpt" / "step_1.tmp" / "rng_0.pt"} <= set(synced)
    assert {run / "ckpt" / "step_1.tmp" / "meta.json", run / "ckpt" / "manifest.json.tmp"} <= set(written)


def test_final_json_is_written_after_the_log_it_summarises_is_durable(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "final-durable", tokens=2 * 8 * 128)
    run = tmp_path / "runs" / cfg.name
    events = []
    original_sync, original_write = train._sync, train._write_durable
    monkeypatch.setattr(train, "_sync", lambda target: (events.append(target), original_sync(target)))
    monkeypatch.setattr(train, "_write_durable", lambda target, text: (events.append(target), original_write(target, text)))
    assert train_main(path) == 0
    assert max(i for i, target in enumerate(events) if target == run / "log.jsonl") < events.index(run / "final.json.tmp")


def test_a_timer_checkpoint_on_the_last_step_is_not_saved_again_as_final(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "timer-last", tokens=2 * 8 * 128, ckpt_minutes=1e-9, eval_every=0)
    saved = []
    original = train._save
    monkeypatch.setattr(train, "_save", lambda directory, model, optimizer, step, *args: (saved.append(step), original(directory, model, optimizer, step, *args)))
    assert train_main(path) == 0
    assert saved == [1, 2]
    assert [(row["reason"], row["step"]) for row in _records(tmp_path, cfg.name, "ckpt")] == [("timer", 1), ("timer", 2)]


@pytest.mark.parametrize(
    "request_stop",
    ["STOP file", pytest.param("SIGUSR1", marks=pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="no SIGUSR1"))],
)
def test_a_stop_during_the_final_evaluation_aborts_it_requeues_and_the_resume_evaluates(
    tmp_path, monkeypatch, request_stop
):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    # two evaluation micro-batches per split: the stop arrives after the first test micro-batch, val already done
    cfg, path = _tiny_config(tmp_path, "late-stop", tokens=2 * 8 * 128, eval_every=0, final_eval_tokens=8 * 128)
    run = tmp_path / "runs" / cfg.name
    original = train._evaluate
    checks = []

    def evaluate_then_stop(*args, should_stop):
        split = "test" if "val" in checks else "val"    # the final evaluation runs val, then test

        def stop_after_one_test_batch():
            checks.append(split)
            if checks.count("test") == 2:
                if request_stop == "STOP file":
                    (run / "STOP").touch()
                else:
                    os.kill(os.getpid(), signal.SIGUSR1)
            return should_stop()

        return original(*args, should_stop=stop_after_one_test_batch)

    monkeypatch.setattr(train, "_evaluate", evaluate_then_stop)
    handler = signal.getsignal(signal.SIGUSR1) if hasattr(signal, "SIGUSR1") else None
    try:
        assert train_main(path) == 3
    finally:
        if handler is not None:
            signal.signal(signal.SIGUSR1, handler)
    assert checks == ["val", "val", "test", "test"]    # val finished; the second test micro-batch never ran
    assert (run / "REQUEUE").exists()
    assert not (run / "final.json").exists()
    assert not _records(tmp_path, cfg.name, "eval")
    monkeypatch.setattr(train, "_evaluate", original)
    assert train_main(path) == 0
    assert _records(tmp_path, cfg.name, "start")[-1]["resumed_from"] == 2
    assert {row["split"] for row in _records(tmp_path, cfg.name, "eval")} == {"val", "test"}
    assert (run / "final.json").exists()


def test_a_diverged_run_keeps_its_checkpoints_for_diagnosis(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=128)
    cfg, path = _tiny_config(
        tmp_path, "diverged-kept", arm="sp", log2_lr=10, tokens=16 * 8 * 128, eval_every=0, ckpt_minutes=1e-9
    )
    run = tmp_path / "runs" / cfg.name
    assert train_main(path) == 0
    assert json.loads((run / "final.json").read_text())["diverged"] > 0
    assert (run / "ckpt" / "manifest.json").exists()
    assert len(json.loads((run / "ckpt" / "manifest.json").read_text())["checkpoints"]) == 1    # the newest only
    assert [path.name for path in (run / "ckpt").glob("step_*")] == json.loads((run / "ckpt" / "manifest.json").read_text())["checkpoints"]
    assert train_main(path) == 0    # a rerun of the finished run does not prune it either
    assert (run / "ckpt" / "manifest.json").exists()


def test_throughput_counts_from_the_end_of_warmup():
    meter = Throughput(tokens_per_step=100, warmup=10)
    # steps 1-10 are slow (compile): 50 s each; later steps take 2 s each
    clock = [50.0 * done for done in range(1, 11)]
    assert [meter.update(done, now) for done, now in enumerate(clock, 1)] == [None] * 10
    assert meter.update(11, clock[-1] + 2) == pytest.approx(50.0)
    assert meter.update(15, clock[-1] + 10) == pytest.approx(4 * 100 / 8)


def test_logged_steps_match_the_trainer_and_the_next_one_is_predictable():
    steps = 40
    logged = [step + 1 for step in range(steps) if is_logged(step, steps)]
    assert logged == [1, 11, 21, 31, 40]
    for done in range(1, steps):
        assert next_logged(done, steps) == min(step for step in logged if step > done)


def test_stop_asks_for_a_requeue_through_a_marker_and_a_finished_run_does_not(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    marker = tmp_path / "runs" / "marker" / "REQUEUE"
    _, path = _tiny_config(tmp_path, "marker", tokens=4 * 8 * 128, stop_at_step=2)
    assert train_main(path) == 3
    assert marker.exists()
    marker.unlink()
    assert train_main(path) == 0
    assert not marker.exists()


def test_eval_windows_give_every_rank_the_same_count():
    for world in (1, 2, 4, 8):
        for available in range(world, 40):
            ranks = [_eval_windows(available, 10 * 128, 128, rank, world) for rank in range(world)]
            assert len({len(windows) for windows in ranks}) == 1
            assert sorted(w for windows in ranks for w in windows) == list(range(len(ranks[0]) * world))
    with pytest.raises(ValueError, match="at least 4 windows"):
        _eval_windows(3, 10 * 128, 128, 0, 4)


def test_shards_windows_in_many_small_files(tmp_path):
    lengths = [5, 2, 3, 7, 1, 9]
    values = np.arange(sum(lengths)).astype("<u2")
    splits = []
    for index, (start, length) in enumerate(zip(np.cumsum([0] + lengths), lengths)):
        values[start : start + length].tofile(tmp_path / f"shard{index}.bin")
        splits.append({"file": f"shard{index}.bin"})
    (tmp_path / "manifest.json").write_text(json.dumps({"dtype": "uint16", "splits": {"train": splits}}))
    shards = Shards(tmp_path, "train")
    for seq in (1, 2, 3, 4, 5, 8):
        for j in range(shards.windows(seq)):
            np.testing.assert_array_equal(shards.window(j, seq), values[j * seq : j * seq + seq + 1])
    with pytest.raises(IndexError):
        shards.window(shards.windows(8), 8)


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


def test_throughput_is_reported_only_after_the_warmup_steps(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=200)
    for name, steps in (("short", 8), ("long", 14)):
        cfg, path = _tiny_config(tmp_path, name, tokens=steps * 8 * 128, eval_every=0)
        assert train_main(path) == 0
    short = json.loads((tmp_path / "runs" / "short" / "final.json").read_text())
    long = json.loads((tmp_path / "runs" / "long" / "final.json").read_text())
    assert short["tokens_per_s"] is None and short["mfu"] is None    # no step has followed the warm-up yet
    assert long["tokens_per_s"] > 0 and long["mfu"] > 0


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


def test_the_trainer_waits_as_long_as_the_probe_for_the_slowest_rank_to_trace(monkeypatch):
    seen = {}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(train.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(train.dist, "init_process_group", lambda backend, **options: seen.update(backend=backend, **options))
    train._distributed(torch.device("cpu"))
    assert seen == {"backend": "gloo", "timeout": timedelta(minutes=60)}
