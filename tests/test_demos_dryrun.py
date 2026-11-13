"""The demos' variants on CPU at tiny sizes (experiments/demos/PROTOCOL.md): every variant traces through the frontend's
graph check, derives without unresolved issues, builds every arm's groups with its training executors checked against
the traced paths, and takes two AdamW steps; the plan's phases follow the finished runs."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from experiments import verdicts
from experiments.demos import analyze, architecture_part, plan, predictions
from experiments.demos.vast import run
from experiments.models import llama
from experiments.release import arms, sweep
from experiments.release.config import RunConfig
from tensor_engine import ADAM
from tensor_engine.errors import FirstStepRefused
from tensor_engine.exponents import ONE
from tensor_engine.sde import Exposure, Undetermined
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import DEFAULT_EPS, EngineOptimizer
from tensor_engine.validate import _draw_inputs, _draw_targets, _mean_loss
from tests.step_constants_cases import sampling_sds

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.fixture(autouse=True)
def no_refusals(monkeypatch):
    """The plan's tests run with no variant refused, independent of the registered predictions.json (its own test reads
    it); a test refusing one sets `plan.refused` itself."""
    monkeypatch.setattr(plan, "refused", dict)

def tiny(variant, arm="engine"):
    """The variant's run config at CPU sizes: width 32 (heads of 8), one block, 2 scan tiles of positions."""
    c = plan.config(variant, arm, plan.PROXY, sweep.PROTOCOL["centres"]["llama"][arm], 1)
    tokens = 2 * 4 * 2 * llama.SCAN_CHUNK
    c.update(width=32, depth=1, vocab=64, seq=2 * llama.SCAN_CHUNK, head_dim=8, batch_seqs=4, micro_seqs=4,
             tokens=tokens, reference={"batch_seqs": 4, "tokens": tokens}, mup_base_width=32, compile=False,
             trace_axes={**c["trace_axes"], "width": [32, 64]})
    return RunConfig(**c)


@pytest.mark.parametrize("variant", list(plan.VARIANTS))
def test_variant_derives_builds_and_steps(variant):
    cfg = tiny(variant)
    _, derivation, _ = arms.engine(cfg)    # an EngineRefusal names the unresolved issues or the undetermined rule
    assert derivation.unresolved == []
    for arm in plan.ARMS:
        model, groups, _ = arms.build(replace(cfg, arm=arm))
        arms.assert_fast_matches_reference(model)
        optimizer = torch.optim.AdamW(groups)
        before = [p.detach().clone() for p in model.parameters()]
        tokens = torch.randint(0, cfg.vocab, (cfg.batch_seqs, cfg.seq + 1), generator=torch.Generator().manual_seed(0))
        for _ in range(2):
            optimizer.zero_grad()
            logits = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
            loss.backward()
            optimizer.step()
            assert math.isfinite(loss.item()), (variant, arm)
        moved = [not torch.equal(a, b) for a, b in zip(before, model.parameters())]
        assert all(moved), (variant, arm, [n for (n, _), m in zip(model.named_parameters(), moved) if not m])


# what the first-step constants of each variant whose engine arm runs refuse today, verbatim (the first refusal in graph
# order; an arm (d) blocker)
KAPPA_REFUSALS = dict.fromkeys(("gdn", "kda"), "first-step coefficients of normalize: an L2 norm")
KAPPA_SEEDS = 16         # inits and batches of the measured first step
EPS_STEP = 1e-6          # base lr of the measured step: small enough that the logits move linearly in it


@lru_cache(maxsize=None)
def _pair_part(name):
    return architecture_part.pair_part(name, tiny)


def _routed_fractions(variant):
    """{engine group: k / N} of the variant's routed experts' parameters (router included: a row's score enters the loss
    only where it is selected), by construction of `llama.RoutedSwiGLU`."""
    cfg = tiny(variant)
    traced, _, _ = arms.derived(cfg)
    return {traced.engine_name(f"{prefix}.{name}"): Fraction(module.k, module.router.out_features)
            for prefix, module in arms.construct(cfg).named_modules() if isinstance(module, llama.RoutedSwiGLU)
            for name, _ in module.named_parameters()}


@pytest.mark.parametrize("name", list(plan.PAIRS))
def test_architecture_part_reports_every_group_once_kappa_or_its_refusal_and_exact_exposures(name):
    """Every B group once, matched (to its namesake when A has one, else to A-only groups) or unmatched with why; every A
    group matched or listed unmatched; every engine arm runs; κ undetermined with the first-step constants' refusal
    (pinned in KAPPA_REFUSALS), else a positive number (its value: the measured-step test below);
    exposure ratios the rules' at the targets, k / N of each routed variant's construction."""
    part = _pair_part(name)
    cfgs = {variant: tiny(variant) for variant in plan.PAIRS[name]}
    models = {variant: architecture_part.graph_model(cfg) for variant, cfg in cfgs.items()}
    (a, source), (b, target) = ((variant, model.graph.params) for variant, model in models.items())
    assert list(part.groups) == list(target)
    for group in part.groups.values():
        assert bool(group.matches) != bool(group.unmatched), group.name
        names = [m.name for m in group.matches]
        if group.name in source:
            assert names == [group.name]
        else:
            assert set(names) <= source.keys() - target.keys(), group.name
    taken = {m.name for group in part.groups.values() for m in group.matches}
    assert taken | part.unmatched_sources.keys() == source.keys() and not taken & part.unmatched_sources.keys()
    kappas = {a: {m.name: m.kappa for group in part.groups.values() for m in group.matches},
              b: {group.name: group.kappa for group in part.groups.values()}}
    for variant, cfg in cfgs.items():
        assert architecture_part.refusal(cfg) is None, variant
        try:
            step_constants(models[variant], ADAM, betas=tuple(cfg.betas), batch=cfg.batch_seqs, seq_len=cfg.seq)
        except FirstStepRefused as step_refused:
            assert str(step_refused) == KAPPA_REFUSALS.get(variant), variant
            assert set(kappas[variant].values()) == {Undetermined(f"first-step constants refused: {step_refused}")}
            continue
        assert variant not in KAPPA_REFUSALS
        assert all(isinstance(kappa, float) and math.isfinite(kappa) and kappa > 0
                   for kappa in kappas[variant].values()), variant
    fractions = {variant: _routed_fractions(variant) for variant in cfgs}
    for variant, model in models.items():
        for group, rule in model.rules.items():
            exposure = rule.exposure.constant * Fraction(rule.exposure.scale.value(model.shape.ratios))
            assert exposure == fractions[variant].get(group, 1), (variant, group)
    for group in part.groups.values():
        for match in group.matches:
            ratio = fractions[b].get(group.name, Fraction(1)) / fractions[a].get(match.name, Fraction(1))
            assert match.exposure == Exposure(ONE, ratio), (group.name, match.name)


def _measured_kappa(cfg, group, seed):
    """The logits' first-order move along -dL/df per unit base lr when only ``group`` takes its first executed engine
    step (`param_groups`, `EngineOptimizer`), on a fresh init and batch: <Δf, -dL/df> / (lr ||dL/df||)."""
    torch.manual_seed(seed)
    model = architecture_part.graph_model(cfg).double()
    inputs = _draw_inputs(model, cfg.batch_seqs, cfg.seq)
    (logits,), _ = model(None, inputs=inputs)
    logits.retain_grad()
    targets = _draw_targets(None, cfg.batch_seqs, cfg.seq, logits.shape[-1])
    _mean_loss(model.graph, [logits], targets, cfg.batch_seqs).backward()
    groups = param_groups(model, EPS_STEP, DEFAULT_EPS, optimizer=ADAM, base_betas=tuple(cfg.betas))
    EngineOptimizer([{**g, "lr": g["lr"] if g["name"].rsplit("__", 1)[0] == group else 0.0} for g in groups]).step()
    with torch.no_grad():
        (after,), _ = model(None, inputs=inputs)
    return float(-((after - logits.detach()) * logits.grad).sum()) / (EPS_STEP * float(logits.grad.norm()))


def test_qk_norm_pair_matches_every_group_at_its_exact_key():
    part = _pair_part("qk_norm")
    assert {group.agreement for group in part.groups.values()} == {"exact key"} and not part.unmatched_sources


# the query and key projections (whose κ QK-norm moves) and two controls it leaves
QK_GROUPS = [f"blocks.0.{group}.weight" for group in ("mixer.wq", "mixer.wk", "mixer.wv", "mlp.w1")]


@pytest.mark.parametrize("group", QK_GROUPS)
def test_qk_norm_kappa_ratio_is_the_measured_paired_first_step_ratio(group):
    """κ_A / κ_B of a qk_norm group (what the conversion reads) against the ratio of the measured first steps on the
    same init and batch (the two variants have the same parameters), within the sampling margin of the paired ratios'
    mean over the QK_GROUPS comparisons."""
    part = _pair_part("qk_norm")
    a, b = plan.PAIRS["qk_norm"]
    engine = part.groups[group].matches[0].kappa / part.groups[group].kappa
    ratios = np.array([_measured_kappa(tiny(a), group, seed) / _measured_kappa(tiny(b), group, seed)
                       for seed in range(KAPPA_SEEDS)])
    se = ratios.std(ddof=1) / np.sqrt(KAPPA_SEEDS)
    assert abs(engine - ratios.mean()) <= sampling_sds(KAPPA_SEEDS, len(QK_GROUPS)) * se, (engine, ratios.mean(), se)


@pytest.mark.parametrize("variant", ["gdn", "kda", "moe4"])
def test_the_fast_executor_check_fires_on_a_perturbed_executor(variant, monkeypatch):
    """Negative control: a fast path off by 1% is refused (the delta rule's off by 1% of v, a change its output norm,
    which cancels any per-head scale, keeps)."""
    model = arms.construct(tiny(variant))
    arms.assert_fast_matches_reference(model)
    if variant == "moe4":
        original = torch.Tensor.index_add_
        monkeypatch.setattr(torch.Tensor, "index_add_",
                            lambda tensor, dim, index, source, *a, **k: original(tensor, dim, index, 1.01 * source, *a, **k))
    else:
        original = llama.chunked_delta_rule
        monkeypatch.setattr(llama, "chunked_delta_rule", lambda q, k, v, *a: original(q, k, v, *a) + 0.01 * v)
    with pytest.raises(RuntimeError, match="fast executor"):
        arms.assert_fast_matches_reference(model)


@pytest.mark.parametrize("decay_shape", ["head", "channel"])
def test_chunked_delta_rule_matches_the_scan_across_tiles_and_bounded_decays(decay_shape):
    """`chunked_delta_rule` equals `torch_ops.delta_rule` in float64 over 4 tiles, with decays down to the bounded map's
    floor e^-5 (a tile's cumulative decay at its extreme)."""
    generator = torch.Generator().manual_seed(3)
    B, T, H, d = 2, 4 * llama.SCAN_CHUNK, 3, 5
    q, k = (F.normalize(torch.randn(B, T, H, d, dtype=torch.float64, generator=generator), dim=-1) for _ in range(2))
    v = torch.randn(B, T, H, d, dtype=torch.float64, generator=generator)
    logits = 8 * torch.randn(B, T, H, *((d,) if decay_shape == "channel" else ()), dtype=torch.float64,
                             generator=generator)
    decay = llama.bounded_decay(logits)
    beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.float64, generator=generator))
    expected = llama.delta_rule(q, k, v, decay, beta)
    assert torch.allclose(llama.chunked_delta_rule(q, k, v, decay, beta), expected, rtol=0,
                          atol=1e-10 * float(expected.abs().max()))
    assert float(decay.min()) < math.exp(-4.9)


def _rows(optimum, losses=None):
    """Finished-run records of every phase-P run, val loss (log2 lr - ``optimum``)^2 unless ``losses`` names it."""
    rows = []
    for variant, arm in plan.cells():
        for c in plan._phase_runs("P", [], variant, arm):
            loss = (losses or {}).get((variant, arm, c["log2_lr"]), (c["log2_lr"] - optimum) ** 2)
            rows.append({**c, "val_loss": loss})
    return rows


def test_phases_centre_the_width_grids_on_the_proxy_optimum_and_extend_at_an_edge():
    rows = _rows(-9.0)
    assert plan.phase_configs("Px", rows) == ([], [])
    configs, _ = plan.phase_configs("W1", rows)
    grid = sweep.half_grid(-9.0, plan.POINTS["width"])
    assert {(c["width"], c["log2_lr"]) for c in configs} == {(w, lr) for w in plan.WIDTHS[1:] for lr in grid}
    assert len(configs) == len(plan.VARIANTS) * len(plan.ARMS) * len(plan.WIDTHS[1:]) * len(grid)
    with pytest.raises(verdicts.Pending):
        plan.phase_configs("W2", rows)
    configs, _ = plan.phase_configs("Px", _rows(-20.0))    # below every arm's grid: each extends below its edge
    for arm in {plan.run_arm(arm, plan.PROXY) for arm in plan.ARMS}:
        edge = sweep.half_grid(sweep.PROTOCOL["centres"]["llama"][arm], plan.POINTS["proxy"])[0]
        found = {(plan.variant_of(c), c["log2_lr"]) for c in configs if c["arm"] == arm}
        assert found == {(v, lr) for v in plan.VARIANTS for lr in (edge - 1, edge - 0.5)}, arm


def test_compared_seeds_run_on_seed_ones_finite_block():
    rows = _rows(-9.0)
    widths = plan.WIDTHS[1:]
    rows += [{**c, "val_loss": math.inf if c["log2_lr"] == -7.5 else (c["log2_lr"] + 9) ** 2}
             for c in plan.phase_configs("W1", rows)[0]]
    configs, _ = plan.phase_configs("W2", rows)
    wide = {c["log2_lr"] for c in configs if c["width"] in widths}
    assert wide == {-10.5, -10.0, -9.5, -9.0, -8.5, -8.0}    # the diverged -7.5 ends the block
    assert {c["seed"] for c in configs} == set(plan.COMPARED)


def test_drift_prediction_reads_the_sign_of_every_update_mismatch():
    def entries(**updates):
        return {name: {"init": {"width": 0}, "update": {"width": u}} for name, u in updates.items()}

    engine = entries(a=-1, b=-1, c=0)
    assert predictions.drift(engine, entries(a=0, b=0, c=0), "width")["direction"] == "falls"
    assert predictions.drift(engine, entries(a=0, b=-1, c=0), "width")["interval"] == ["-1", "0"]
    assert predictions.drift(engine, entries(a=-1, b=-1, c=0), "width")["direction"] == "none"
    assert predictions.drift(engine, entries(a=-2, b=-1, c=0), "width")["direction"] == "rises"
    assert predictions.drift(engine, entries(a=-2, b=0, c=0), "width")["direction"] == "mixed"


def _curves(variant, arm, optimum, noise=1e-4, losses=None):
    """Finished records of a variant's full curve set: P's grid at the proxy, elsewhere 7 points centred on the proxy
    optimum, seeds 1 and the arm's compared seeds; val loss (lr - optimum(width))² / 4 + 3 + noise unless ``losses``
    (width, lr) gives it."""
    rows, centre = [], optimum(plan.PROXY)
    for width in plan.WIDTHS:
        if width == plan.PROXY:
            grid = sweep.half_grid(sweep.PROTOCOL["centres"]["llama"][plan.run_arm(arm, width)], plan.POINTS["proxy"])
        else:
            grid = sweep.half_grid(centre, plan.POINTS["width"])
        rows += [{**plan.config(variant, arm, width, lr, seed),
                  "val_loss": (losses or {}).get((width, lr), (lr - optimum(width)) ** 2 / 4 + 3
                                                 + random.Random(f"{variant} {arm} {width} {lr} {seed}").gauss(0, noise))}
                 for lr in grid for seed in (1, *plan.compared(arm))]
    return rows


def _fixed(lr):
    return lambda width: lr


def _drifting(slope):
    """An optimum at -9 on the proxy moving ``slope`` octaves per doubling of width."""
    return lambda width: -9.0 + slope * math.log2(width / plan.PROXY)


@pytest.fixture
def one_variant(monkeypatch):
    monkeypatch.setattr(plan, "VARIANTS", {"qk": plan.VARIANTS["qk"]})
    monkeypatch.setattr(plan, "ARMS", ("engine", "sp"))


def _predicting(direction):
    return {"variants": {"qk": {"drift": {"sp": {"width": {"direction": direction}}}}}}


def test_width_verdicts_pass_a_fixed_optimum_and_leave_a_diverged_grid_undetermined(one_variant):
    rows = _curves("qk", "engine", _fixed(-9.0))
    rows += [{**row, "val_loss": math.inf} for row in _curves("qk", "sp", _fixed(-9.0))]
    found = analyze.width_verdicts(rows, _predicting("falls"))
    assert found["qk", "engine"][:2] == ("fixed", "PASS") and abs(found["qk", "engine"][2]) < 1e-3
    assert found["qk", "sp"][:2] == ("falls", "undetermined")


def test_width_verdicts_fail_a_drifting_optimum_as_fixed_and_pass_it_as_rises_or_falls(one_variant):
    """A drift of a quarter octave per doubling (3τ) fails the Engine's "fixed" and passes SP's predicted direction:
    the "rises" path (the test on the negated lr axis) and "falls"."""
    rows = _curves("qk", "engine", _drifting(0.25)) + _curves("qk", "sp", _drifting(0.25))
    found = analyze.width_verdicts(rows, _predicting("rises"))
    assert found["qk", "engine"][:2] == ("fixed", "FAIL") and found["qk", "engine"][2] == pytest.approx(0.25, abs=0.01)
    assert found["qk", "sp"][:2] == ("rises", "PASS") and found["qk", "sp"][2] == pytest.approx(0.25, abs=0.01)
    rows = _curves("qk", "engine", _drifting(-0.25)) + _curves("qk", "sp", _drifting(-0.25))
    found = analyze.width_verdicts(rows, _predicting("falls"))
    assert found["qk", "engine"][1] == "FAIL" and found["qk", "sp"][:2] == ("falls", "PASS")
    found = analyze.width_verdicts(rows, _predicting("rises"))
    assert found["qk", "sp"][:2] == ("rises", "FAIL")


def _seed_one(rows, width, lrs, slope):
    """``rows`` plus seed 1's runs of ``lrs`` at ``width`` on a loss falling ``slope`` per octave of lr."""
    return rows + [{**plan.config("qk", "sp", width, lr, 1), "val_loss": 3 + slope * lr} for lr in lrs]


def test_an_edge_optimum_extends_until_bracketed_or_beyond_the_capped_grid(one_variant):
    """Seed 1 falling below the d2048 grid is extended two lrs at a time, EXTENSION_ROUNDS times; then the optimum is
    beyond the grid: "beyond grid, consistent" for a predicted fall, FAIL for a predicted rise; a bracket stops it."""
    widths = {width: sweep.half_grid(-9.0, plan.POINTS["width"]) for width in plan.WIDTHS[1:]}
    base = [row for row in _curves("qk", "sp", _fixed(-9.0)) + _curves("qk", "engine", _fixed(-9.0))
            if not (row["width"] == plan.WIDTHS[-1] and row["arm"] == "sp")]
    rows = _seed_one(base, plan.WIDTHS[-1], widths[plan.WIDTHS[-1]], slope=1.0)
    low = widths[plan.WIDTHS[-1]][0]
    for step in range(plan.EXTENSION_ROUNDS):
        expected = [low - 1 - step, low - 0.5 - step]
        assert plan.extension(rows, "qk", "sp", plan.WIDTHS[-1]) == expected
        configs, _ = plan.phase_configs("Wx", rows)
        assert {(c["width"], c["log2_lr"]) for c in configs} == {(plan.WIDTHS[-1], lr) for lr in expected}
        rows = _seed_one(rows, plan.WIDTHS[-1], expected, slope=1.0)
    with pytest.raises(plan.BeyondGrid, match="below"):
        plan.extension(rows, "qk", "sp", plan.WIDTHS[-1])
    assert plan.phase_configs("Wx", rows) == ([], [])
    assert analyze.width_verdicts(rows, _predicting("falls"))["qk", "sp"][1] == "beyond grid, consistent"
    assert analyze.width_verdicts(rows, _predicting("rises"))["qk", "sp"][1] == "FAIL"
    bracketed = _seed_one(base, plan.WIDTHS[-1], [*widths[plan.WIDTHS[-1]], low - 1], slope=1.0)
    bracketed += [{**plan.config("qk", "sp", plan.WIDTHS[-1], low - 0.5, 1), "val_loss": -100.0}]    # interior best
    assert plan.extension(bracketed, "qk", "sp", plan.WIDTHS[-1]) == []
    assert plan.curve(bracketed, "qk", "sp", plan.WIDTHS[-1])[0] == [low - 1, low - 0.5, *widths[plan.WIDTHS[-1]]]


def test_pair_verdicts_test_bs_optimum_against_as_and_cost_as_constants_on_b(monkeypatch):
    """A granularity pair over 2 octaves: the Engine's B optimum equal to A's passes "fixed"; SP's a whole octave lower
    passes its predicted fall; the cost of A's constants on B is 0 for the Engine and positive for SP."""
    monkeypatch.setattr(plan, "ARMS", ("engine", "sp"))
    a, b = plan.PAIRS["granularity"]
    rows = (_curves(a, "engine", _fixed(-9.0)) + _curves(b, "engine", _fixed(-9.0)) + _curves(a, "sp", _fixed(-9.0))
            + _curves(b, "sp", _fixed(-10.0)))
    data = {"pairs": {name: {"refused": [a]} for name in plan.PAIRS}}
    data["pairs"]["granularity"] = {"shift": {"log2_ratio": "2"},
                                    "cross": {"engine": "fixed", "sp": {"direction": "falls"}}}
    found = analyze.pair_verdicts(rows, data)
    assert set(found) == {("granularity", "engine"), ("granularity", "sp")}
    expected, verdict, slope, bounds, costs = found["granularity", "engine"]
    assert (expected, verdict) == ("fixed", "PASS") and abs(slope) < 1e-3
    assert all(abs(interval[0]) < 1e-3 and diverged == 0 for interval, diverged in costs.values())
    expected, verdict, slope, bounds, costs = found["granularity", "sp"]
    assert (expected, verdict) == ("falls", "PASS") and slope == pytest.approx(-0.5, abs=0.01)
    assert all(interval[0] > 0.2 for interval, _ in costs.values())    # (−9 − (−10))² / 4 = 0.25 at every width


def test_headline_compares_the_engines_zero_shot_loss_with_the_baseline_tuned_at_the_width(one_variant):
    """The Engine at its proxy optimum (-9, drifting) against SP tuned per width (fixed): the cost is the Engine's
    distance from its own width optimum."""
    rows = _curves("qk", "engine", _drifting(-0.5)) + _curves("qk", "sp", _fixed(-9.0))
    found = analyze.headline(rows)
    for width in plan.WIDTHS[1:]:
        (estimate, *_), diverged = found["qk", "sp", width]
        assert estimate == pytest.approx((0.5 * math.log2(width / plan.PROXY)) ** 2 / 4, abs=0.01) and diverged == 0


def test_a_refused_variant_has_no_runs_and_is_noted(monkeypatch):
    monkeypatch.setattr(plan, "refused", lambda: {"moe4": "engine derivation issues: [...]"})
    configs, notes = plan.phase_configs("smoke", [])
    assert "moe4" not in {plan.variant_of(c) for c in configs} and notes == [
        "moe4: refused by the engine, no runs (engine derivation issues: [...])"]
    assert all(variant != "moe4" for variant, _ in plan.cells())
    rows = _rows(-9.0)
    configs, notes = plan.phase_configs("W1", rows)
    assert {plan.variant_of(c) for c in configs} == set(plan.VARIANTS) - {"moe4"} and notes[0].startswith("moe4")
    assert all(plan.variant_of(c) != "moe4" for _, c, _ in plan.planned())


def test_mup_is_sp_at_the_proxy():
    """μP at its base width is SP (every init std and lr per unit base lr), so the plan runs it once."""
    cfg = tiny("qk", "mup")
    assert cfg.width == cfg.mup_base_width
    assert arms._ordinary_coefficients(cfg) == arms._ordinary_coefficients(replace(cfg, arm="sp"))
    assert plan.config("qk", "mup", plan.PROXY, -9.0, 2) == plan.config("qk", "sp", plan.PROXY, -9.0, 2)
    assert plan.config("qk", "mup", plan.WIDTHS[1], -9.0, 2)["arm"] == "mup"


@pytest.mark.parametrize("variant", ["gdn", "kda"])
def test_the_decay_bias_is_its_constant_after_initialize_in_every_arm_and_width(variant):
    for arm in plan.ARMS:
        for width in (32, 64):
            model, _, _ = arms.build(replace(tiny(variant, arm), width=width))
            biases = [m.decay_bias for m in model.modules() if isinstance(m, llama.DeltaMixer)]
            assert biases and all(torch.equal(b, torch.full_like(b, llama.DECAY_BIAS)) for b in biases), (arm, width)


class _GradientScaled(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad * (1 + 1e-8)


def test_the_fast_executor_check_fires_on_a_gradient_only_perturbation(monkeypatch):
    """Negative control: a fast path whose output is exact but whose backward is off by 1e-8 is refused."""
    model = arms.construct(tiny("gdn"))
    original = llama.chunked_delta_rule
    monkeypatch.setattr(llama, "chunked_delta_rule", lambda *a: _GradientScaled.apply(original(*a)))
    with pytest.raises(RuntimeError, match="fast executor's gradient"):
        arms.assert_fast_matches_reference(model)


def _delta_inputs(decay_shape, dtype, d, logit):
    generator = torch.Generator().manual_seed(5)
    B, T, H = 2, 4 * llama.SCAN_CHUNK, 3
    q, k = (F.normalize(torch.randn(B, T, H, d, dtype=torch.float64, generator=generator), dim=-1) for _ in range(2))
    v = torch.randn(B, T, H, d, dtype=torch.float64, generator=generator)
    logits = logit(torch.randn(B, T, H, *((d,) if decay_shape == "channel" else ()), dtype=torch.float64,
                               generator=generator))
    beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.float64, generator=generator))
    return [t.to(dtype).requires_grad_() for t in (q, k, v, llama.bounded_decay(logits), beta)]


@pytest.mark.parametrize("decay_shape", ["head", "channel"])
def test_chunked_delta_rule_backward_matches_the_scan_at_the_decay_floor(decay_shape):
    """Every input's gradient of `chunked_delta_rule` equals the scan's in float64 with every decay at the bounded map's
    floor (a tile's inverse cumulative decay at its largest), within 1e-10 of its largest entry."""
    inputs = _delta_inputs(decay_shape, torch.float64, 5, lambda x: x.abs() + 40)
    assert float(inputs[3].detach().max()) == pytest.approx(math.exp(llama.DECAY_LOG_FLOOR), rel=1e-12)
    cotangent = torch.randn(2, 4 * llama.SCAN_CHUNK, 3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    grads = [torch.autograd.grad(rule(*inputs), inputs, cotangent) for rule in (llama.delta_rule, llama.chunked_delta_rule)]
    for name, expected, found in zip("q k v decay beta".split(), *grads):
        assert torch.allclose(found, expected, rtol=0, atol=1e-10 * float(expected.abs().max())), name


@pytest.mark.parametrize("decay_shape", ["head", "channel"])
def test_chunked_delta_rule_in_float32_matches_the_float64_scan(decay_shape):
    """`chunked_delta_rule` as trained (float32 inputs) against the float64 scan at head dim 64: within the float32
    rounding bound of its longest accumulations, (head dim + SCAN_CHUNK) ulps of the output's largest entry."""
    d = 64
    inputs = _delta_inputs(decay_shape, torch.float64, d, lambda x: 8 * x)
    expected = llama.delta_rule(*inputs).detach()
    found = llama.chunked_delta_rule(*(t.detach().float() for t in inputs))
    assert found.dtype == torch.float32
    bound = (d + llama.SCAN_CHUNK) * torch.finfo(torch.float32).eps * float(expected.abs().max())
    assert float((found.double() - expected).abs().max()) <= bound


class _Store:
    def __init__(self, objects):
        self.objects = dict(objects)

    def list(self, prefix):
        return [(key, None, len(data), None) for key, data in self.objects.items() if key.startswith(prefix)]

    def get(self, key):
        return SimpleNamespace(data=self.objects[key])

    def put(self, key, data):
        self.objects[key] = data


def test_synchronise_restores_and_uploads_finished_runs_only(tmp_path):
    for name in ("local", "started"):
        (tmp_path / "runs" / name).mkdir(parents=True)
        for record in run.RECORDS[:-1]:
            (tmp_path / "runs" / name / record).write_text(f"{name} {record}")
    (tmp_path / "runs" / "local" / "final.json").write_text("local final")
    store = _Store({f"{run.PREFIX}remote/{record}": f"remote {record}".encode() for record in run.RECORDS})
    run.synchronise(store, tmp_path)
    assert (tmp_path / "runs" / "remote" / "final.json").read_text() == "remote final.json"
    assert store.objects[f"{run.PREFIX}local/final.json"] == b"local final"
    assert not any(key.startswith(f"{run.PREFIX}started/") for key in store.objects)


def test_trainer_env_holds_one_gpu_and_neither_rendezvous_nor_credentials(monkeypatch):
    for key, value in {"RANK": "3", "LOCAL_RANK": "1", "MASTER_PORT": "1", "TORCHELASTIC_RUN_ID": "x",
                       "R2_SECRET_ACCESS_KEY": "s", "CUDA_VISIBLE_DEVICES": "4,5,6", "RELEASE_ROOT": "/r"}.items():
        monkeypatch.setenv(key, value)
    env = run.trainer_env(1)
    assert env["CUDA_VISIBLE_DEVICES"] == "5" and env["RELEASE_ROOT"] == "/r"
    assert not {"RANK", "LOCAL_RANK", "MASTER_PORT", "TORCHELASTIC_RUN_ID", "R2_SECRET_ACCESS_KEY"} & env.keys()


def test_registration_refuses_missing_predictions_and_logs_the_digest_once_per_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(predictions, "JSON", tmp_path / "absent.json")
    with pytest.raises(predictions.Unregistered, match="missing"):
        predictions.registered()
    monkeypatch.setattr(predictions, "JSON", tmp_path / "predictions.json")
    predictions.JSON.write_text("{}")
    digest = hashlib.sha256(b"{}").hexdigest()
    checks = []
    monkeypatch.setattr(predictions, "registered", lambda: checks.append(1) or digest)
    for phase in ("P", "W1"):
        run.register(tmp_path, phase)
    log = [json.loads(line) for line in (tmp_path / "launches.jsonl").read_text().splitlines()]
    assert [(r["phase"], r["predictions_sha256"]) for r in log] == [("P", digest), ("W1", digest)] and checks == [1]
    predictions.JSON.write_text('{"changed": 1}')    # a changed file at the same commit is checked again
    monkeypatch.setattr(predictions, "registered", lambda: (_ for _ in ()).throw(predictions.Unregistered("stale")))
    with pytest.raises(predictions.Unregistered):
        run.register(tmp_path, "W2")


def test_a_failed_upload_of_any_kind_leaves_the_worker_running(tmp_path, monkeypatch):
    configs = []
    for name in ("a", "b"):
        (tmp_path / "runs" / name).mkdir(parents=True)
        configs.append(tmp_path / f"{name}.json")
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("".join(f"{c}\n" for c in configs))

    def train(command, env):
        for record in run.RECORDS:
            (tmp_path / "runs" / Path(command[-1]).stem / record).write_text("x")
        return SimpleNamespace(returncode=0)

    class Failing(_Store):
        def put(self, key, data):
            raise OSError("connection reset")
    monkeypatch.setattr(run.subprocess, "run", train)
    assert run.work(Failing({}), tmp_path, jobs, {}) == []
    assert all((tmp_path / "runs" / name / "final.json").exists() for name in ("a", "b"))


@pytest.mark.slow
def test_registered_predictions_are_current_and_qk_norm_is_the_null_control():
    """PROTOCOL.md's generated block and predictions.json equal the engine's current derivations (at TRACE_SEQ), and
    the engine changes no QK-norm rule along width (the registered null control, PROTOCOL "Questions" 1)."""
    data = predictions.generate()
    stale = [path.name for path, text in predictions.outputs(data).items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert stale == [], f"stale {stale}: python -m experiments.demos.predictions --write"
    assert data["pairs"]["qk_norm"]["same_along_width"] and data["pairs"]["qk_norm"]["rule_diff"] == {}
