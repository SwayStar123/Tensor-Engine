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
from scipy import stats
import torch
import torch.nn.functional as F

from experiments import verdicts
from experiments.demos import analyze, architecture_part, arm_d, plan, predictions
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
from tensor_engine.validate import draw_inputs, draw_targets, mean_loss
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
KAPPA_REFUSALS = {**dict.fromkeys(("gdn", "kda"), "first-step coefficients of normalize: an L2 norm"),
                  **dict.fromkeys(("moe1", "moe4"), "first-step coefficients of blocks.0.mlp.w1: a transposed (tied), "
                                                    "convolutional or grouped use")}    # route's first step: PR #235
# what the engine arm refuses at the plan's depth (untraced): the routed variants' built shares (task 132's monomial cap)
DEPTH_REFUSALS = dict.fromkeys(("moe1", "moe4"), "engine derivation issues: ['the built shares of the changes are not "
                               "derived (a reduced scale of 41 monomials (more than 32)): read as the whole change built "
                               "(the operator-norm bound)']")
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


def _measured_kappas(cfg, seed):
    """{stepped group: the logits' first-order move along -dL/df per unit base lr when only it takes its first executed
    engine step (`param_groups`, `EngineOptimizer`)}, each from the same init and batch: <Δf, -dL/df> / (lr ||dL/df||)."""
    torch.manual_seed(seed)
    model = architecture_part.graph_model(cfg).double()
    inputs = draw_inputs(model, cfg.batch_seqs, cfg.seq)
    (logits,), _ = model(None, inputs=inputs)
    logits.retain_grad()
    targets = draw_targets(None, cfg.batch_seqs, cfg.seq, logits.shape[-1])
    mean_loss(model.graph, [logits], targets, cfg.batch_seqs).backward()
    groups = param_groups(model, EPS_STEP, DEFAULT_EPS, optimizer=ADAM, base_betas=tuple(cfg.betas))
    init = [p.detach().clone() for p in model.parameters()]
    out = {}
    for group in dict.fromkeys(g["name"].rsplit("__", 1)[0] for g in groups):
        EngineOptimizer([{**g, "lr": g["lr"] if g["name"].rsplit("__", 1)[0] == group else 0.0} for g in groups]).step()
        with torch.no_grad():
            (after,), _ = model(None, inputs=inputs)
            out[group] = float(-((after - logits.detach()) * logits.grad).sum()) / (EPS_STEP * float(logits.grad.norm()))
            for p, p0 in zip(model.parameters(), init):
                p.copy_(p0)
    return out


def test_qk_norm_pair_matches_every_group_at_its_exact_key():
    part = _pair_part("qk_norm")
    assert {group.agreement for group in part.groups.values()} == {"exact key"} and not part.unmatched_sources


def _ratio_misses(kappas, measured):
    """The groups whose κ_A / κ_B (``kappas``) lies outside the sampling margin of the measured paired first steps'
    ratio of means (``measured``: {variant: seeds x groups}): the delta-method SE sd(m_A − R m_B) / (√n mean m_B), the
    two-sided t quantile with n − 1 = 15 df at `validate.ERROR_RATE` split over the groups (`sampling_sds`)."""
    a, b = (np.array([[seed[group] for group in kappas] for seed in seeds]) for seeds in measured.values())
    ratio = a.mean(axis=0) / b.mean(axis=0)
    se = (a - ratio * b).std(axis=0, ddof=1) / (np.sqrt(KAPPA_SEEDS) * b.mean(axis=0))
    margin = sampling_sds(KAPPA_SEEDS, len(kappas))
    return {group: (kappa, ratio[i], se[i]) for i, (group, kappa) in enumerate(kappas.items())
            if abs(kappa - ratio[i]) > margin * se[i]}


def test_qk_norm_kappa_ratio_is_the_measured_paired_first_step_ratio(monkeypatch):
    """Regression check written after the measurement (2026-11-13): every matched qk_norm group's κ_A / κ_B (what the
    conversion reads) lies within the sampling margin of the measured first steps' ratio of means on the same inits and
    batches (the two variants share their parameters). Negative control: the norm's E 1/m read at its mean (the
    chi^2 average `step_constants.chi2_mean` replaced by its integrand at the mean statistic; W_q's ratio 0.935
    instead of 1.080 at head dim 8) misses."""
    a, b = plan.PAIRS["qk_norm"]
    measured = {variant: [_measured_kappas(tiny(variant), seed) for seed in range(KAPPA_SEEDS)] for variant in (a, b)}

    def kappas(part):
        assert part.groups.keys() == measured[a][0].keys()    # every matched group pinned
        return {h: group.matches[0].kappa / group.kappa for h, group in part.groups.items()}

    assert _ratio_misses(kappas(_pair_part("qk_norm")), measured) == {}
    monkeypatch.setattr("tensor_engine.step_constants.chi2_mean", lambda h, ms, dof, eps: h(ms))
    mutant = kappas(architecture_part.pair_part("qk_norm", tiny))
    assert mutant["blocks.0.mixer.wq.weight"] == pytest.approx(0.935, abs=5e-4)
    assert "blocks.0.mixer.wq.weight" in _ratio_misses(mutant, measured)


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


def test_a_proxy_optimum_beyond_its_extended_grid_leaves_the_cell_undetermined(one_variant):
    """Seed 1 falling below every extension of the proxy grid: no optimum to transfer, so no width verdict, for any
    prediction; no later phase runs the cell."""
    rows = [row for row in _curves("qk", "sp", _fixed(-9.0)) if row["width"] != plan.PROXY]
    rows += _curves("qk", "engine", _fixed(-9.0))
    grid = plan.registered([], "qk", "sp", plan.PROXY)
    lrs = [*grid, *(grid[0] - 0.5 * i for i in range(1, 2 * plan.EXTENSION_ROUNDS + 1))]
    rows += [{**plan.config("qk", "sp", plan.PROXY, lr, 1), "val_loss": 3 + lr} for lr in lrs]
    for direction in ("falls", "rises"):
        assert analyze.width_verdicts(rows, _predicting(direction))["qk", "sp"][1] == "undetermined"
    configs, notes = plan.phase_configs("W1", rows)
    assert {c["arm"] for c in configs} == {"engine"} and any("qk sp" in note for note in notes)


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
    monkeypatch.setattr(predictions, "clean", lambda: None)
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


def test_graph_model_holds_every_block_of_an_untraced_depth():
    """With depth untraced the trace unrolls every block (no stack, so no base depth); the engine's model then carries
    exactly the module's parameters."""
    cfg = replace(tiny("qk"), depth=2)
    model = architecture_part.graph_model(cfg)
    assert model.shape.base_depth == {}
    assert sorted(p.numel() for p in model.parameters()) == sorted(p.numel() for p in arms.construct(cfg).parameters())


def test_query_and_key_kappa_ratios_do_not_depend_on_the_sequence():
    """What the export's reduced trace sequence leaves exact: W_q's and W_k's κ_A / κ_B at sequence 32 and 64."""
    def ratios(seq):
        part = architecture_part.pair_part("qk_norm", lambda variant: replace(tiny(variant), seq=seq))
        return [part.groups[f"blocks.0.mixer.{w}.weight"].matches[0].kappa / part.groups[f"blocks.0.mixer.{w}.weight"].kappa
                for w in ("wq", "wk")]
    assert ratios(2 * llama.SCAN_CHUNK) == pytest.approx(ratios(4 * llama.SCAN_CHUNK), rel=1e-12)


def _match(name, kappa, exposure=1.0):
    return {"name": name, "kappa": kappa, "why": None, "exposure": exposure}


def _export(exposure=1.0, scale=1.0, **engine_arm):
    """A synthetic arm (d) export (`arm_d`'s module doc) of the pair qk → noqk: a matched group, the two factors of a
    composed map matched to one A group, a gated, an unmatched and an undetermined one; κ ratios scaled by ``scale``."""
    def group(kappa, matches, share="1", gates=(), unmatched=None, why=None):
        return {"kappa": kappa, "why": why, "matches": matches, "share": share, "gates": list(gates),
                "unmatched": unmatched}
    groups = {"w1": group(2.0, [_match("w1", 2.0 * scale, exposure)]),
              "f_down": group(1.0, [_match("a", 2.0 * scale)], share="1/2"),
              "f_up": group(1.0 / scale, [_match("a", 2.0 * scale)], share="1/2"),
              "gate": group(1.0, [_match("gate", 2.0)], gates=["w1"]),
              "new": group(1.0, [], unmatched="no candidate"),
              "odd": group(None, [_match("odd", 1.0)], why="first-step constants refused: an L2 norm")}
    return {"A": "qk", "B": "noqk", "engine_arm": {"qk": None, "noqk": None, **engine_arm},
            "stepped": {"qk": ["w1", "a", "gate", "odd"], "noqk": list(groups)}, "groups": groups}


def test_arm_d_conversion_follows_the_export():
    """c_B,h = s_h Σ_g c*_A,g (κ_g/κ_h)(e_h/e_g)^(1/(α̂+1)) on the converted groups; U = gated, unmatched and κ
    undetermined; b at the match's optimum, an unmatched group at A's; e_h/e_g ≠ 1 refused without α̂."""
    pair = _export(scale=2.0)
    optima = {"w1": -8.0, "a": -9.0, "gate": -10.0, "odd": -7.0}
    assert {h: kind for h, (kind, _) in arm_d.unconverted(pair).items()} == {
        "gate": "gated", "new": "unmatched", "odd": "κ undetermined"}
    expected = {"w1": -8.0 + 1.0, "f_down": math.log2(0.5 * 2.0**-9 * 4.0), "f_up": math.log2(0.5 * 2.0**-9 * 4.0 * 2.0)}
    assert arm_d.conversion(pair, optima) == pytest.approx(expected)
    zero = {"w1": -8.0, "f_down": -9.0, "f_up": -9.0, "gate": -10.0, "new": -8.5, "odd": -7.0}
    assert arm_d.zero_shot(pair, optima, -8.5) == zero
    assert arm_d.moves(pair) == pytest.approx({h: expected[h] - zero[h] for h in expected})
    routed = _export(exposure=0.25, scale=2.0)
    with pytest.raises(ValueError, match="needs α̂"):
        arm_d.conversion(routed, optima)
    assert arm_d.conversion(routed, optima, alpha=1.0)["w1"] == pytest.approx(expected["w1"] + math.log2(0.25**0.5))
    assert any("needs α̂" in why for why in arm_d.blockers(routed, 3))


def test_arm_d_power_is_the_paired_t_tests_rejection_rate():
    """`arm_d.power` against the stated model drawn: per seed d0 − b ~ N(−κ Σ m²/2, 2σ²), σ = r κ h², the one-sided t
    test at `verdicts.LEVEL` with seeds − 1 df; within 4 Monte Carlo SEs."""
    pair, seeds, r, draws = _export(scale=2.0), 3, 5.0, 20000
    expected = arm_d.power(pair, seeds, r=r)
    assert 0.2 < expected < 0.8
    gain = sum(m * m for m in arm_d.moves(pair).values()) / 2
    sigma = r * verdicts.STEP**2
    d = np.random.default_rng(5).normal(-gain, math.sqrt(2) * sigma, size=(draws, seeds))
    t = d.mean(axis=1) / (d.std(axis=1, ddof=1) / math.sqrt(seeds))
    rate = float(np.mean(t < -stats.t.isf(verdicts.LEVEL, seeds - 1)))
    assert abs(rate - expected) <= 4 * math.sqrt(expected * (1 - expected) / draws), (rate, expected)


def test_arm_d_blockers_name_a_refusal_a_vacuous_pair_and_let_a_detectable_one_fire():
    assert arm_d.blockers(_export(scale=2.0), 3) == []
    vacuous = arm_d.blockers(_export(scale=1.01), 3)
    assert len(vacuous) == 1 and vacuous[0].startswith("vacuous: ")
    assert arm_d.blockers(_export(scale=2.0, qk="engine derivation issues"), 3) == [
        "qk's engine arm refuses: engine derivation issues"]


def test_arm_d_vertex_is_the_parabolas_and_the_best_point_beside_a_divergence():
    points = [-2, -1, 0, 1, 2]
    assert arm_d.vertex(points, [(x - 0.3) ** 2 for x in points]) == pytest.approx(0.3)
    assert arm_d.vertex(points, [4.0, 1.0, 0.5, math.inf, math.inf]) == 0.0
    with pytest.raises(ValueError, match="edge"):
        arm_d.vertex(points, [0.0, 1.0, 2.0, 3.0, 4.0])


def _arm_d_runs(noise):
    """Synthetic arm (d) losses over seeds 2-4 (U = {"gate"}): reg(w1) 0.02, reg(gate) 0.01, b − a 0.03, d0 − a 0.01
    (= S) plus ``noise`` {label: per-seed offsets}."""
    runs = {}
    for i, seed in enumerate(plan.ARM_D_SEEDS):
        a = 3.0 + 0.1 * i
        def at(label, value):
            return a + value + noise.get(label, (0.0,) * 3)[i]
        runs[seed] = {"a": a, "b": at("b", 0.03), "d0": at("d0", 0.01), "d1": at("d1", 0.005),
                      "replaced": {"w1": at("w1", 0.02), "gate": at("gate", 0.01)}}
    return runs


def test_arm_d_verdict_reads_void_pass_fail_and_the_secondary_rule():
    noise = {"b": (0.001, -0.002, 0.0015), "d0": (-0.001, 0.0005, 0.001)}
    found = arm_d.verdict(_arm_d_runs(noise), {"gate"})
    assert (found["verdict"], found["secondary"]) == ("pass", "substantial")    # D − H ≈ 0.01 − 0.015
    assert found["D"][0] == pytest.approx(0.01 + sum(noise["d0"]) / 3)
    assert found["D1"][0] == pytest.approx(0.005)
    assert arm_d.verdict(_arm_d_runs({**noise, "d0": (0.03, 0.031, 0.029)}), {"gate"})["verdict"] == "fail"
    assert arm_d.verdict(_arm_d_runs({**noise, "b": (0.05, 0.051, 0.049)}), {"gate"})["verdict"] == "void"
    insufficient = arm_d.verdict(_arm_d_runs({**noise, "d0": (0.01, 0.0105, 0.011)}), {"gate"})["secondary"]
    assert insufficient == "insufficient"
    assert arm_d.verdict(_arm_d_runs({"d1": (math.inf, 0.0, 0.0)}), {"gate"})["verdict"] == "undetermined"


def test_arm_d_phase_scans_each_group_in_turn_then_runs_b_and_reads_the_rule(monkeypatch):
    """Phase D on a synthetic export whose losses are separable quadratics in each group's log2 lr, B's optimum the
    conversion of A's on the converted groups: rerun until it lists nothing, the scans recover every per-group optimum,
    and the analysis reads I_b = 0 and D = S (the additive premise and a right conversion) and a zero signature; a pair
    that cannot fire gets a note and no runs."""
    pair = _export(scale=2.0)
    blocked = {**pair, "engine_arm": {"qk": "refused", "noqk": None}}
    monkeypatch.setattr(arm_d, "inputs", lambda: {"qk_norm": pair, "decay": blocked})
    centre = -9.0
    truth = {"qk": {"w1": -9.3, "a": -8.6, "gate": -9.0, "odd": -9.4}}
    truth["noqk"] = {"gate": -8.7, "new": -9.2, "odd": -9.1, **arm_d.conversion(pair, truth["qk"])}

    def loss(c):
        variant = plan.variant_of(c)
        lrs = {g: c["log2_lr"] + c["group_lr"].get(g, 0.0) for g in truth[variant]}
        return 3.0 + 0.01 * c["seed"] + sum((lrs[g] - x) ** 2 for g, x in truth[variant].items())

    rows = [{**plan.config(variant, "engine", plan.PROXY, lr, 1), "val_loss": (lr - centre) ** 2} for variant in truth
            for lr in plan.registered([], variant, "engine", plan.PROXY)]    # phase P's seed 1: the proxy optima
    rounds = 0
    while configs := plan.phase_configs("D", rows)[0]:
        rows += [{**c, "val_loss": loss(c)} for c in configs]
        rounds += 1
    # each scan step waits for the one before (f_up's optimum lies beyond the scan: one extension), then B's runs; d1's
    # best is d0's base lr here, so its seeds are d0's runs
    assert rounds == len(pair["stepped"]["noqk"]) + 1 + 1
    assert plan.arm_d_plan(rows, pair)["runs"]["d1"] == plan.arm_d_plan(rows, pair)["runs"]["d0"]
    _, notes = plan.phase_configs("D", rows)
    assert notes == ["arm (d) decay: cannot fire, no runs (qk's engine arm refuses: refused)"]
    planned = plan.arm_d_plan(rows, pair)
    assert planned["optima"] == pytest.approx(truth["noqk"])
    found = analyze.arm_d_verdicts(rows)["qk_norm"]
    for key in ("I_b", "D - S"):
        assert found[key][0] == pytest.approx(0.0, abs=1e-12), key
    assert found["signature"] == pytest.approx(dict.fromkeys(arm_d.conversion(pair, truth["qk"]), 0.0), abs=1e-12)


def test_arm_d_cost_counts_the_runs_and_waits_for_each_scan_step(monkeypatch):
    pair = _export()
    hours = sweep.config_gpu_hours(plan.config("noqk", "engine", plan.PROXY, 0.0, 1))
    cost = plan.arm_d_cost({"qk_norm": pair})["qk_norm"]
    assert cost["runs"] == {"qk": 5 * 4, "noqk": 5 * 6 + (6 + 4) * 3 + plan.ARM_D_GRID}
    assert cost["gpu_hours"] == pytest.approx(sum(cost["runs"].values()) * hours)
    monkeypatch.setattr(plan, "ARM_D_GPUS", 10**6)    # no queueing: one run time per sequential step
    assert plan.arm_d_cost({"qk_norm": pair})["qk_norm"]["wall_hours"] == pytest.approx((6 + 2) * hours)


def test_granularity_pair_is_pending_on_both_blockers():
    """The frozen export holds arm (d)'s moe1 → moe4 pair back on both engine arms' refusal at the plan's depth
    (DEPTH_REFUSALS: task 132's monomial cap, live in the slow test below) and on route's first step (KAPPA_REFUSALS: PR
    #235, live in `test_architecture_part_reports_every_group_once_kappa_or_its_refusal_and_exact_exposures`). When a
    live test fails, its blocker cleared: regenerate the export (`python -m experiments.demos.architecture_part --write`)
    and update these."""
    pair = arm_d.inputs()["granularity"]
    assert pair["engine_arm"] == {variant: DEPTH_REFUSALS[variant] for variant in plan.PAIRS["granularity"]}
    route = f"first-step constants refused: {KAPPA_REFUSALS[pair['B']]}"
    assert {kind for kind, _ in arm_d.unconverted(pair).values()} <= {"gated", "κ undetermined"}
    assert {detail for kind, detail in arm_d.unconverted(pair).values() if kind == "κ undetermined"} == {route}
    blocked = arm_d.blockers(pair, len(plan.ARM_D_SEEDS))
    assert any(DEPTH_REFUSALS["moe1"] in why for why in blocked) and any(route in why for why in blocked)


@pytest.mark.slow
@pytest.mark.parametrize("variant", sorted(DEPTH_REFUSALS))
def test_routed_engine_arms_refuse_at_the_plans_depth(variant):
    assert architecture_part.refusal(replace(tiny(variant), depth=plan.DEPTH)) == DEPTH_REFUSALS[variant]


@pytest.mark.slow
def test_arm_d_inputs_are_current():
    """arm_d_inputs.json and PROTOCOL.md's arm (d) block equal a regeneration (every variant's proxy trace)."""
    assert architecture_part.stale() == [], "stale: python -m experiments.demos.architecture_part --write"
