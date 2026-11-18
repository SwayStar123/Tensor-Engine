"""The demos' variants on CPU at tiny sizes (experiments/demos/PROTOCOL.md): every variant traces through the frontend's
graph check, derives without unresolved issues, builds every arm's groups with its training executors checked against
the traced paths, and takes two AdamW steps; the plan's phases and the analysis follow the finished runs."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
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
from tensor_engine.roles import role_writes
from tensor_engine.rules_data import COEFFICIENTS
from tensor_engine.sde import Exposure, Undetermined
from tensor_engine.step_constants import step_constants

pytestmark = pytest.mark.usefixtures("one_thread")
FIRST = plan.COMPARED[:plan.LOOKS[0]]    # the first look's compared seeds


@pytest.fixture(autouse=True)
def no_refusals(monkeypatch):
    """The plan's tests run with no variant refused, independent of the registered predictions.json (its own test reads
    it); a test refusing one sets `plan.refused` itself."""
    monkeypatch.setattr(plan, "refused", dict)


def tiny(variant, arm="engine", depth=None):
    """The variant's run config at CPU sizes: width 32 (heads of 8), one layer pattern of blocks unless ``depth``, 2
    scan tiles of positions."""
    c = plan.config(variant, arm, plan.PROXY, sweep.PROTOCOL["centres"]["llama"][arm], 1)
    tokens = 2 * 4 * 2 * llama.SCAN_CHUNK
    c.update(width=32, depth=depth or len(c["mixers"]), vocab=64, seq=2 * llama.SCAN_CHUNK, head_dim=8, batch_seqs=4,
             micro_seqs=4, tokens=tokens, reference={"batch_seqs": 4, "tokens": tokens}, mup_base_width=32,
             compile=False, trace_axes={**c["trace_axes"], "width": [32, 64]})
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
# order; arm (d)'s blocker on every pair)
KAPPA_REFUSALS = dict.fromkeys(("gdn", "kda"), "first-step coefficients of normalize: an L2 norm")


def _paired(variant):
    """A pair's tiny config: both sides at the plan's depth (whole layer patterns of every variant)."""
    return tiny(variant, depth=plan.DEPTH)


@lru_cache(maxsize=None)
def _pair_part(name):
    return architecture_part.pair_part(name, _paired)


@pytest.mark.parametrize("name", list(plan.PAIRS))
def test_architecture_part_reports_every_group_once_kappa_or_its_refusal_and_unit_exposures(name):
    """Every B group once, matched (to its namesake when A has one, else to A-only groups) or unmatched with why (dense's
    four attention blocks are ambiguous for a hybrid's one); the shared embedding, FFNs, final norm and head match their
    namesakes; every A group matched or listed unmatched; every engine arm runs; κ undetermined with the first-step
    constants' refusal (pinned in KAPPA_REFUSALS), else a positive number; every exposure, so every ratio, 1."""
    part = _pair_part(name)
    cfgs = {variant: _paired(variant) for variant in plan.PAIRS[name]}
    models = {variant: architecture_part.graph_model(cfg) for variant, cfg in cfgs.items()}
    (a, source), (b, target) = ((variant, model.graph.params) for variant, model in models.items())
    assert list(part.groups) == list(target)
    for group in part.groups.values():
        assert bool(group.matches) != bool(group.unmatched), group.name
        names = [m.name for m in group.matches]
        if names and group.name in source:
            assert names == [group.name]
        elif names:
            assert set(names) <= source.keys() - target.keys(), group.name
    mlp = [f"blocks.{i}.mlp.w{j}.weight" for i in range(plan.DEPTH) for j in (1, 2, 3)]
    shared = ["tok.weight", "norm.weight", "out.weight", *mlp]
    assert all([m.name for m in part.groups[name].matches] == [name] for name in shared)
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
    for variant, model in models.items():
        for group, rule in model.rules.items():
            exposure = rule.exposure.constant * Fraction(rule.exposure.scale.value(model.shape.ratios))
            assert exposure == 1, (variant, group)
    for group in part.groups.values():
        for match in group.matches:
            assert match.exposure == Exposure(ONE, Fraction(1)), (group.name, match.name)


@pytest.mark.parametrize("variant", ["gdn", "kda"])
def test_the_fast_executor_check_fires_on_a_perturbed_executor(variant, monkeypatch):
    """Negative control: a fast path off by 1% of v is refused (a change the delta mixers' output norm, which cancels
    any per-head scale, keeps)."""
    model = arms.construct(tiny(variant))
    arms.assert_fast_matches_reference(model)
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


def _rows(optimum, loss=None):
    """Finished-run records of every phase-P run (seeds 1-3), LOSS (log2 lr - ``optimum``)² unless ``loss``
    (variant, arm, lr, seed) gives it."""
    rows = []
    for variant, arm in plan.cells():
        for c in plan._phase_runs("P", [], variant, arm):
            lr = c["log2_lr"]
            value = (lr - optimum) ** 2 if loss is None else loss(variant, c["arm"], lr, c["seed"])
            rows.append({**c, plan.LOSS: value})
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
    """W2 runs each cell's compared seeds (a gated arm's first look, its runs not in yet; μP's 3) on seed 1's finite
    block."""
    rows = _rows(-9.0)
    widths = plan.WIDTHS[1:]
    rows += [{**c, plan.LOSS: math.inf if c["log2_lr"] == -7.5 else (c["log2_lr"] + 9) ** 2}
             for c in plan.phase_configs("W1", rows)[0]]
    configs, _ = plan.phase_configs("W2", rows)
    wide = {c["log2_lr"] for c in configs if c["width"] in widths}
    assert wide == {-10.5, -10.0, -9.5, -9.0, -8.5, -8.0}    # the diverged -7.5 ends the block
    assert {c["seed"] for c in configs if c["arm"] in plan.GATED} == set(FIRST)
    assert {c["seed"] for c in configs if c["arm"] == "mup"} == set(plan.COMPARED[:plan.MUP_SEEDS])


def test_phase_x_runs_each_pairs_b_engine_at_the_a_engines_proxy_optimum_over_the_first_looks_seeds():
    """dense's optimum at -9, the hybrids' own at -8: kda's fixed there stops at the first look, gdn's drifting 3τ per
    doubling continues to the second; X lists each hybrid's Engine at dense's -9 and kda's also at gdn's -8 (the
    gdn → kda pair), every width, on the first look's 8 seeds (`plan.fixed_seeds`) whatever look the gate is at, and
    nothing else."""
    rows = (_curves(plan.SOURCE, "engine", _fixed(-9.0)) + _curves("kda", "engine", _fixed(-8.0))
            + _curves("gdn", "engine", _drifting(3 * plan.TAU, at=-8.0)))
    assert len(plan.compared(rows, "gdn", "engine")) == plan.LOOKS[1] and len(plan.compared(rows, "kda", "engine")) == 8
    configs, notes = plan.phase_configs("X", rows)
    assert notes == [] and plan.fixed_seeds("engine") == FIRST
    assert sorted((plan.variant_of(c), c["arm"], c["width"], c["log2_lr"], c["seed"]) for c in configs) == sorted(
        (b, "engine", width, plan.proxy_optimum(rows, a, "engine"), seed) for a, b in plan.PAIRS.values()
        for width in plan.WIDTHS for seed in FIRST)
    assert {(plan.variant_of(c), c["log2_lr"]) for c in configs} == {("gdn", -9.0), ("kda", -9.0), ("kda", -8.0)}


@pytest.mark.parametrize("undetermined", ["beyond", "diverged"])
def test_w2_runs_the_engines_zero_shot_point_at_a_width_without_a_block_and_the_headline_reads_it(
        one_variant, predicting, undetermined):
    """dense's Engine at d2048 has no block (seed 1's optimum beyond its extended grid, or every seed-1 run diverged):
    W2 still runs the Engine at the proxy optimum there for the compared seeds (and no SP run at d2048 changes), so
    `analyze.headline` is Pending until they finish, then reads dense × SP × d2048 (Engine 0.01 better: "superior")."""
    width = plan.WIDTHS[-1]
    rows = [row for row in _curves("dense", "engine", _fixed(-9.0)) + _curves("dense", "sp", _fixed(-9.0))
            if not (row["arm"] == "engine" and row["width"] == width)]
    grid = sweep.half_grid(-9.0, plan.POINTS["width"])
    if undetermined == "beyond":
        lrs = [*grid, *(grid[0] - 0.5 * i for i in range(1, 2 * plan.EXTENSION_ROUNDS + 1))]
        loss = lambda lr: 3 + lr
        error = plan.BeyondGrid
    else:
        lrs, loss, error = grid, lambda lr: math.inf, plan.Diverged
    rows += [{**plan.config("dense", "engine", width, lr, 1), plan.LOSS: loss(lr)} for lr in lrs]
    with pytest.raises(error):
        plan.block(rows, "dense", "engine", width)
    seeds = plan.compared(rows, "dense", "engine")
    assert seeds == FIRST    # a width without a block decides the cell without the test: it stops at the first look
    configs, _ = plan.phase_configs("W2", rows)
    found = {(c["arm"], c["width"]): set() for c in configs}
    for c in configs:
        found[c["arm"], c["width"]].add((c["log2_lr"], c["seed"]))
    assert found["engine", width] == {(-9.0, seed) for seed in seeds}
    assert all(("engine", w) in found for w in plan.WIDTHS) and ("sp", width) in found
    assert min(lr for lr, _ in found["sp", width]) < -9.0    # SP's own block at d2048 is untouched
    with pytest.raises(verdicts.Pending):
        analyze.headline(rows)
    rows += [{**c, plan.LOSS: 2.99} for c in configs if (c["arm"], c["width"]) == ("engine", width)]
    found = analyze.headline(rows)
    assert found[plan.SOURCE, "dense", "sp", width]["verdict"] == "superior"
    assert found.keys() == {(plan.SOURCE, plan.SOURCE, "sp", w) for w in plan.WIDTHS[1:]}
    verdict = _verdicts(predicting, rows, "none")["dense", "engine"][1]
    assert verdict == ("FAIL" if undetermined == "beyond" else "undetermined")    # fixed optimum vs beyond; diverged


def test_headline_wraps_mups_verdict_as_descriptive_and_leaves_sps(monkeypatch):
    """Both baselines 0.01 worse than the Engine on dense: SP's verdict is bare, μP's "descriptive (<verdict>)"."""
    monkeypatch.setattr(plan, "VARIANTS", {plan.SOURCE: plan.VARIANTS[plan.SOURCE]})
    monkeypatch.setattr(plan, "PAIRS", {})
    rows = []
    for arm, shift in (("engine", 0.0), ("sp", 0.01), ("mup", 0.01)):
        rows += _curves(plan.SOURCE, arm, _fixed(-9.0), shift=shift)
    found = analyze.headline(rows)
    assert found.keys() == {(plan.SOURCE, plan.SOURCE, arm, w) for arm in ("sp", "mup") for w in plan.WIDTHS[1:]}
    for width in plan.WIDTHS[1:]:
        assert found[plan.SOURCE, plan.SOURCE, "sp", width]["verdict"] == "superior"
        assert found[plan.SOURCE, plan.SOURCE, "mup", width]["verdict"] == "descriptive (superior)"


def test_drift_prediction_reads_the_sign_of_every_update_mismatch():
    def entries(**updates):
        return {name: {"init": {"width": 0}, "update": {"width": u}} for name, u in updates.items()}

    engine = entries(a=-1, b=-1, c=0)
    assert predictions.drift(engine, entries(a=0, b=0, c=0), "width")["direction"] == "falls"
    assert predictions.drift(engine, entries(a=0, b=-1, c=0), "width")["interval"] == ["-1", "0"]
    assert predictions.drift(engine, entries(a=-1, b=-1, c=0), "width")["direction"] == "none"
    assert predictions.drift(engine, entries(a=-2, b=-1, c=0), "width")["direction"] == "rises"
    assert predictions.drift(engine, entries(a=-2, b=0, c=0), "width")["direction"] == "mixed"


def _curves(variant, arm, optimum, noise=1e-4, shift=0.0, loss=None, seeds=FIRST):
    """Finished records of a cell's curve set: seed 1, P's seeds and the compared ``seeds`` (default the first look's)
    on the proxy's registered grid, elsewhere seed 1 and ``seeds`` on 7 points centred on the proxy optimum; LOSS (lr -
    optimum(width))² / 4 + 3 + ``shift`` + noise unless ``loss`` (width, lr, seed) gives it."""
    def value(width, lr, seed):
        if loss is not None:
            return loss(width, lr, seed)
        noisy = random.Random(f"{variant} {arm} {width} {lr} {seed}").gauss(0, noise)
        return (lr - optimum(width)) ** 2 / 4 + 3 + shift + noisy

    def runs(width, grid, seeds):
        return [{**plan.config(variant, arm, width, lr, seed), plan.LOSS: value(width, lr, seed)}
                for lr in grid for seed in seeds]

    proxy = plan.registered([], variant, arm, plan.PROXY)
    rows = runs(plan.PROXY, proxy, sorted({*plan.PROXY_SEEDS, *seeds}))
    for width in plan.WIDTHS[1:]:
        rows += runs(width, sweep.half_grid(optimum(plan.PROXY), plan.POINTS["width"]), (1, *seeds))
    return rows


def _fixed(lr):
    return lambda width: lr


def _drifting(slope, at=-9.0):
    """An optimum ``at`` on the proxy moving ``slope`` octaves per doubling of width."""
    return lambda width: at + slope * math.log2(width / plan.PROXY)


@pytest.fixture
def one_variant(monkeypatch):
    monkeypatch.setattr(plan, "VARIANTS", {plan.SOURCE: plan.VARIANTS[plan.SOURCE]})
    monkeypatch.setattr(plan, "PAIRS", {})
    monkeypatch.setattr(plan, "ARMS", ("engine", "sp"))


@pytest.fixture
def predicting(tmp_path, monkeypatch):
    """Registers dense SP's predicted width drift ``direction`` (the Engine's "none"; SP's "none" until set): a
    predictions.json `plan` reads."""
    path = tmp_path / "predictions.json"
    monkeypatch.setattr(plan, "PREDICTIONS", path)

    def write(direction):
        drift = {arm: {"width": {"direction": d}} for arm, d in (("engine", "none"), ("sp", direction))}
        path.write_text(json.dumps({"variants": {variant: {"drift": drift} for variant in plan.VARIANTS}}), encoding="utf-8")
    write("none")
    return write


def _verdicts(predicting, rows, direction):
    """`analyze.width_verdicts` with dense SP's predicted drift ``direction``."""
    predicting(direction)
    return analyze.width_verdicts(rows)


def _new(phase, rows, arm):
    """The seeds of the phase's runs of dense's ``arm`` not among ``rows``."""
    done = {row["name"] for row in rows}
    return {c["seed"] for c in plan.phase_configs(phase, rows)[0] if c["arm"] == arm and c["name"] not in done}


def test_width_verdicts_pass_a_fixed_optimum_and_leave_a_diverged_grid_undetermined(one_variant, predicting):
    """Both cells stop at the first look: the Engine's gate passes there, SP's every seed-1 run diverged (no test)."""
    rows = _curves("dense", "engine", _fixed(-9.0))
    rows += [{**row, plan.LOSS: math.inf} for row in _curves("dense", "sp", _fixed(-9.0))]
    found = _verdicts(predicting, rows, "falls")
    assert found["dense", "engine"][:2] == ("none", "PASS") and abs(found["dense", "engine"][2]) < 1e-3
    assert found["dense", "sp"][:2] == ("falls", "undetermined")
    assert plan.compared(rows, "dense", "engine") == plan.compared(rows, "dense", "sp") == FIRST


def test_width_verdicts_fail_a_drifting_optimum_as_fixed_and_pass_it_as_rises_or_falls(one_variant, predicting):
    """A drift of a quarter octave per doubling (3τ) fails the Engine's "none" (on every look's seeds, so it runs to
    the last) and passes SP's predicted direction at the first look: the "rises" path (the test on the negated lr axis)
    and "falls"; SP's wrong direction also runs to the last look."""
    curves = lambda slope: [row for arm in ("engine", "sp")
                            for row in _curves("dense", arm, _drifting(slope), seeds=plan.COMPARED)]
    rows = curves(0.25)
    found = _verdicts(predicting, rows, "rises")
    assert found["dense", "engine"][:2] == ("none", "FAIL")
    assert found["dense", "engine"][2] == pytest.approx(0.25, abs=0.01)
    assert found["dense", "sp"][:2] == ("rises", "PASS") and found["dense", "sp"][2] == pytest.approx(0.25, abs=0.01)
    assert plan.look(rows, "dense", "engine") == plan.LOOKS[-1] and plan.look(rows, "dense", "sp") == plan.LOOKS[0]
    rows = curves(-0.25)
    found = _verdicts(predicting, rows, "falls")
    assert found["dense", "engine"][1] == "FAIL" and found["dense", "sp"][:2] == ("falls", "PASS")
    found = _verdicts(predicting, rows, "rises")
    assert found["dense", "sp"][:2] == ("rises", "FAIL") and plan.look(rows, "dense", "sp") == plan.LOOKS[-1]


def test_a_cell_stops_at_the_first_look_its_gate_passes_and_w2_relists_look_by_look(one_variant, predicting):
    """The Engine's fixed optimum at low noise passes at look 8: its compared seeds are the first 8 and W2 lists no
    more runs. SP's optimum drifting τ per doubling (its prediction fixed) fails every look: W2 lists each next look's
    new seeds (10..17 first) once the look before is in, until the last."""
    predicting("none")
    assert "W2" in plan.EXTENDING
    rows = _curves("dense", "engine", _fixed(-9.0)) + _curves("dense", "sp", _drifting(plan.TAU))
    assert plan.stops(rows, "dense", "engine", plan.LOOKS[0])
    assert plan.compared(rows, "dense", "engine") == FIRST and _new("W2", rows, "engine") == set()
    assert not plan.stops(rows, "dense", "sp", plan.LOOKS[0])
    for n, later in zip(plan.LOOKS, plan.LOOKS[1:]):
        assert plan.look(rows, "dense", "sp") == later and _new("W2", rows, "sp") == set(plan.COMPARED[n:later])
        rows = [row for row in rows if row["arm"] != "sp"]
        rows += _curves("dense", "sp", _drifting(plan.TAU), seeds=plan.COMPARED[:later])
    assert plan.compared(rows, "dense", "sp") == plan.COMPARED and _new("W2", rows, "sp") == set()
    assert plan.compared(rows, "dense", "engine") == FIRST


def test_a_missing_run_of_the_current_look_keeps_the_look(one_variant, predicting):
    """SP drifting τ per doubling on the first two looks' seeds: the third look is next; without one run of seed 12
    the second look's gate is Pending, naming that run, and the cell stays at the second look."""
    predicting("none")
    rows = _curves("dense", "sp", _drifting(plan.TAU), seeds=plan.COMPARED[:plan.LOOKS[1]])
    rows += _curves("dense", "engine", _fixed(-9.0))
    assert plan.look(rows, "dense", "sp") == plan.LOOKS[2]
    width = plan.WIDTHS[2]
    rows = [row for row in rows if (row["arm"], row["width"], row["log2_lr"], row["seed"]) != ("sp", width, -9.0, 12)]
    with pytest.raises(verdicts.Pending) as wait:
        plan.stops(rows, "dense", "sp", plan.LOOKS[1])
    assert wait.value.missing == [(-9.0, 12)]
    assert plan.look(rows, "dense", "sp") == plan.LOOKS[1]
    assert _new("W2", rows, "sp") == {12}


def test_a_width_beyond_its_extended_grid_stops_the_cell_at_the_first_look(one_variant, predicting):
    """SP's fixed optimum fails its predicted fall at look 8, so the cell continues; with seed 1 falling below the
    d2048 grid through every extension, the width decides without the test and the cell stops at look 8."""
    predicting("falls")
    rows = _curves("dense", "sp", _fixed(-9.0))
    assert not plan.stops(rows, "dense", "sp", plan.LOOKS[0]) and plan.look(rows, "dense", "sp") == plan.LOOKS[1]
    width = plan.WIDTHS[-1]
    grid = sweep.half_grid(-9.0, plan.POINTS["width"])
    rows = [row for row in rows if row["width"] != width]
    rows += [{**plan.config("dense", "sp", width, lr, 1), plan.LOSS: 3 + lr}
             for lr in [*grid, *(grid[0] - 0.5 * i for i in range(1, 2 * plan.EXTENSION_ROUNDS + 1))]]
    rows += _curves("dense", "engine", _fixed(-9.0))
    gate = plan.width_gate(rows, "dense", "sp", FIRST, plan.look_levels(plan.LOOKS[0]))
    assert gate[0] == "beyond grid, consistent" and gate[3] is False
    assert plan.stops(rows, "dense", "sp", plan.LOOKS[0]) and plan.compared(rows, "dense", "sp") == FIRST
    assert _new("W2", rows, "sp") == set()
    assert analyze.width_verdicts(rows)["dense", "sp"][1] == "beyond grid, consistent"


def test_width_verdicts_read_the_stopping_looks_share_of_the_level(one_variant, predicting):
    """At noise 0.016 the Engine's fixed optimum passes on the first look's seeds at the whole level but not at that
    look's 1/20 share: the cell continues (its verdict waits for the second look's seeds), passes at the second look's
    share, and its verdict is that look's test, whose bounds are wider than the whole level's on the same seeds."""
    predicting("none")
    sp = _curves("dense", "sp", _fixed(-9.0))
    rows = _curves("dense", "engine", _fixed(-9.0), noise=0.016) + sp
    gate = lambda seeds, levels: plan.width_gate(rows, "dense", "engine", seeds, levels)
    assert gate(FIRST, verdicts.DRIFT_LEVELS)[0] == "PASS"
    assert gate(FIRST, plan.look_levels(plan.LOOKS[0]))[0] == "FAIL"
    assert plan.look(rows, "dense", "engine") == plan.LOOKS[1]
    with pytest.raises(verdicts.Pending):
        analyze.width_verdicts(rows)
    rows = _curves("dense", "engine", _fixed(-9.0), noise=0.016, seeds=plan.COMPARED) + sp
    second = plan.COMPARED[:plan.LOOKS[1]]
    assert plan.compared(rows, "dense", "engine") == second
    at_look = gate(second, plan.look_levels(plan.LOOKS[1]))
    whole = gate(second, verdicts.DRIFT_LEVELS)
    assert analyze.width_verdicts(rows)["dense", "engine"] == ("none", "PASS", at_look[1], at_look[2])
    assert at_look[2][0] < whole[2][0] and whole[2][1] < at_look[2][1]


def _gate_input(broken=None):
    """Gate 2.1's input on dense's 7-point block at every width: (lr + 9)² / 4 + 3 on the first look's seeds, noise sd
    1e-4; width ``broken``'s losses monotone in lr (all finite: no interior minimum)."""
    grid = sweep.half_grid(-9.0, plan.POINTS["width"])
    rng = random.Random(0)
    return [(grid, [[(3 - lr if k == broken else (lr + 9) ** 2 / 4 + 3) + rng.gauss(0, 1e-4) for lr in grid]
                    for _ in FIRST]) for k in range(len(plan.WIDTHS))]


def test_drift_test_fails_a_width_without_an_interior_minimum():
    """`verdicts.NoOptimum` (a width's complete seed-mean curve monotone) is the gate's FAIL for every prediction; the
    same curves with that width bracketed pass "none"."""
    axis = [math.log2(width) for width in plan.WIDTHS]
    assert plan.drift_test(_gate_input(), axis, plan.TAU, "none")[0] == "PASS"
    for expected in ("none", "falls", "rises"):
        verdict, slope, why = plan.drift_test(_gate_input(broken=2), axis, plan.TAU, expected)
        assert (verdict, slope) == ("FAIL", None) and "no interior minimum" in why, expected


def test_a_mixed_prediction_has_no_test(monkeypatch):
    """"mixed": (None, None, None) before any test, even on curves whose gate would raise `verdicts.NoOptimum`."""
    axis = [math.log2(width) for width in plan.WIDTHS]
    assert plan.drift_test(_gate_input(broken=2), axis, plan.TAU, "none")[0] == "FAIL"
    monkeypatch.setattr(verdicts, "optimum_drift", lambda *args, **kwargs: pytest.fail("tested a mixed prediction"))
    for curves in (_gate_input(), _gate_input(broken=2)):
        assert plan.drift_test(curves, axis, plan.TAU, "mixed") == (None, None, None)


def test_only_no_optimum_is_a_fail_and_any_other_error_propagates(one_variant, predicting, monkeypatch):
    """`drift_test` reads `verdicts.NoOptimum` from the gate as FAIL; any other error (a bug) leaves `drift_test`,
    `plan.stops`, `plan.look` and the width verdicts, never read as a FAIL."""
    predicting("none")
    rows = _curves("dense", "engine", _fixed(-9.0)) + _curves("dense", "sp", _fixed(-9.0))
    axis = [math.log2(width) for width in plan.WIDTHS]
    assert plan.stops(rows, "dense", "engine", plan.LOOKS[0])

    def raising(error):
        def optimum_drift(*args, **kwargs):
            raise error
        return optimum_drift

    monkeypatch.setattr(verdicts, "optimum_drift", raising(verdicts.NoOptimum("no optimum here")))
    assert plan.drift_test(_gate_input(), axis, plan.TAU, "none") == ("FAIL", None, "no optimum here")
    assert not plan.stops(rows, "dense", "engine", plan.LOOKS[0])
    monkeypatch.setattr(verdicts, "optimum_drift", raising(ValueError("bug")))
    for call in (lambda: plan.drift_test(_gate_input(), axis, plan.TAU, "none"),
                 lambda: plan.stops(rows, "dense", "engine", plan.LOOKS[0]), lambda: plan.look(rows, "dense", "engine"),
                 lambda: analyze.width_verdicts(rows)):
        with pytest.raises(ValueError, match="^bug$") as error:
            call()
        assert type(error.value) is ValueError


@pytest.mark.parametrize("block", [[-9.0], [-9.0, -8.5]])
def test_a_seed_one_block_under_three_points_fails_the_gate_and_the_cell_stops(one_variant, predicting, block):
    """Seed 1 at d512 finite only on ``block`` (diverged around its best) and compared seed 2 diverged at -9 there: no
    interpolant at that width. `drift_test` reads `verdicts.NoOptimum` as FAIL; `width_gate` decides FAIL before the
    test (more seeds cannot add points to seed 1's block), so the cell stops at look 8. With seed 1's whole grid finite
    the same cell passes by the test and stops there too."""
    width = plan.WIDTHS[1]
    clean = _curves("dense", "engine", _fixed(-9.0)) + _curves("dense", "sp", _fixed(-9.0))
    assert plan.stops(clean, "dense", "engine", plan.LOOKS[0])

    def broken(row):
        at = (row["arm"], row["width"], row["log2_lr"], row["seed"])
        lost = at[:2] == ("engine", width) and (row["seed"] == 1 and row["log2_lr"] not in block or at[2:] == (-9.0, 2))
        return {**row, plan.LOSS: math.inf} if lost else row

    rows = [broken(row) for row in clean]
    assert plan.block(rows, "dense", "engine", width) == block
    curves = [plan.gate_curve(rows, "dense", "engine", w, FIRST) for w in plan.WIDTHS]
    verdict, slope, why = plan.drift_test(curves, [math.log2(w) for w in plan.WIDTHS], plan.TAU, "none")
    assert (verdict, slope) == ("FAIL", None) and f"{len(block)} point(s)" in why
    verdict, slope, why, tested = plan.width_gate(rows, "dense", "engine", FIRST, plan.look_levels(plan.LOOKS[0]))
    assert (verdict, slope, tested) == ("FAIL", None, False) and f"d{width} has {len(block)} point(s)" in why
    assert plan.stops(rows, "dense", "engine", plan.LOOKS[0]) and plan.look(rows, "dense", "engine") == plan.LOOKS[0]
    assert plan.width_gate(clean, "dense", "engine", FIRST, plan.look_levels(plan.LOOKS[0]))[::3] == ("PASS", True)


def test_the_curve_index_sees_a_replaced_record():
    """`plan.losses` re-reads rows whose records changed at an unchanged length: a new list with one record swapped,
    and the same list with one record replaced in place."""
    rows = _curves("dense", "engine", _fixed(-9.0))
    width, at = plan.WIDTHS[1], (-9.0, 1)
    i = next(i for i, row in enumerate(rows) if (row["width"], row["log2_lr"], row["seed"]) == (width, *at))
    assert plan.losses(rows, "dense", "engine", width)[at] < 4
    swapped = [*rows[:i], {**rows[i], plan.LOSS: 7.0}, *rows[i + 1:]]
    assert plan.losses(swapped, "dense", "engine", width)[at] == 7.0
    rows[i] = {**rows[i], plan.LOSS: 8.0}
    assert plan.losses(rows, "dense", "engine", width)[at] == 8.0


def test_the_curve_index_reads_a_new_list_after_the_old_one_is_freed():
    """Three W records read, the list deleted, a new same-length list of new records: their losses are read (freed
    records' identities can be reused; guards against an index keyed on bare ids)."""
    def fresh(value):
        return [{**plan.config("dense", "engine", plan.WIDTHS[1], lr, 1), plan.LOSS: value} for lr in (-9.5, -9.0, -8.5)]

    rows = fresh(3.0)
    assert set(plan.losses(rows, "dense", "engine", plan.WIDTHS[1]).values()) == {3.0}
    del rows
    rows = fresh(5.0)
    assert set(plan.losses(rows, "dense", "engine", plan.WIDTHS[1]).values()) == {5.0}


def test_a_finished_run_without_its_loss_is_an_error_and_a_diverged_one_reads_inf():
    """`plan.loss`: a diverged run (not finished, no LOSS) is inf; a finished one without LOSS raises, also through
    `plan.losses` (a new rows list rebuilds the index)."""
    c = plan.config("dense", "engine", plan.WIDTHS[1], -9.0, 1)
    assert plan.loss({**c, "finished": True, plan.LOSS: 3.0}) == 3.0
    assert plan.loss({**c, "finished": False}) == math.inf
    with pytest.raises(ValueError, match=f"finished without its {plan.LOSS}"):
        plan.loss({**c, "finished": True})
    rows = _curves("dense", "engine", _fixed(-9.0))
    assert plan.losses(rows, "dense", "engine", plan.WIDTHS[1])[-9.0, 1] < 4
    diverged = [{**row, "finished": False, plan.LOSS: None} if row["name"] == c["name"] else row for row in rows]
    assert plan.losses(diverged, "dense", "engine", plan.WIDTHS[1])[-9.0, 1] == math.inf
    lost = [{**row, "finished": True, plan.LOSS: None} if row["name"] == c["name"] else row for row in rows]
    with pytest.raises(ValueError, match=f"{c['name']} finished without"):
        plan.losses(lost, "dense", "engine", plan.WIDTHS[1])


def test_arm_d_reads_a_finished_run_without_its_loss_as_an_error_and_a_diverged_one_as_inf(monkeypatch):
    """Arm (d)'s first scan run on dense finished without LOSS: `plan.arm_d_plan` and `analyze.arm_d_verdicts` raise
    (neither an undetermined cell nor a divergence); diverged instead, it is a finished point of the scan (not
    missing)."""
    pair = _export(scale=2.0)
    monkeypatch.setattr(arm_d, "inputs", lambda: {"gdn": pair})
    rows = [{**plan.config(variant, "engine", plan.PROXY, lr, 1), plan.LOSS: (lr + 9) ** 2} for variant in ("dense", "gdn")
            for lr in plan.registered([], variant, "engine", plan.PROXY)]
    first = plan.arm_d_config("dense", -9.0, {pair["stepped"]["dense"][0]: float(plan.ARM_D_SCAN[0])}, 1)
    lost = rows + [{**first, "finished": True}]
    for call in (lambda: plan.arm_d_plan(lost, pair), lambda: analyze.arm_d_verdicts(lost)):
        with pytest.raises(ValueError, match="finished without") as error:
            call()
        assert type(error.value) is ValueError
    missing = plan.arm_d_plan(rows + [{**first, "finished": False}], pair)["missing"]
    assert missing and first["name"] not in {c["name"] for c in missing}
    assert first["name"] in {c["name"] for c in plan.arm_d_plan(rows, pair)["missing"]}


def test_report_prints_each_section_and_pending_for_those_waiting(two_architectures, predicting, monkeypatch):
    """dense's and gdn's Engine and SP curves in, none of arm (d)'s runs: the width, checkpoint, headline and
    cross-architecture cost sections print their rows, the arm (d) section its pending runs; one dense SP run missing
    makes the width and headline sections pending too."""
    predicting("none")
    monkeypatch.setattr(arm_d, "inputs", lambda: {"gdn": _export(scale=2.0)})
    full = _architectures(-9.0, 0.0)
    gap = [row for row in full if (row["arm"], row["width"], row["log2_lr"], row["seed"]) != ("sp", 512, -9.0, 2)]
    for rows, waiting in ((full, ("arm d",)), (gap, ("width", "headline", "arm d"))):
        monkeypatch.setattr(plan, "finished", lambda root: rows)
        sections = dict(zip(("width", "checkpoint", "headline", "cost", "arm d"),
                            (part.split("\n")[2:] for part in analyze.report("unused").split("\n\n"))))
        builders = {"width": analyze.width_verdicts, "checkpoint": plan.checkpoint, "headline": analyze.headline,
                    "cost": analyze.cross_costs, "arm d": analyze.arm_d_verdicts}
        for name, build in builders.items():
            if name in waiting:
                with pytest.raises(verdicts.Pending) as wait:
                    build(rows)
                assert sections[name] == [f"pending ({wait.value})"], name
            else:
                assert len(sections[name]) == len(build(rows)) and not sections[name][0].startswith("pending"), name
    assert sections["width"] == ["pending (dense sp d512 lacks runs (lr, seed) [(-9.0, 2)])"]


def _seed_one(rows, width, lrs, slope):
    """``rows`` plus dense SP's seed-1 runs of ``lrs`` at ``width`` on a loss falling ``slope`` per octave of lr."""
    return rows + [{**plan.config("dense", "sp", width, lr, 1), plan.LOSS: 3 + slope * lr} for lr in lrs]


def test_an_edge_optimum_extends_until_bracketed_or_beyond_the_capped_grid(one_variant, predicting):
    """Seed 1 falling below the d2048 grid is extended two lrs at a time, EXTENSION_ROUNDS times; then the optimum is
    beyond the grid: "beyond grid, consistent" for a predicted fall, FAIL for a predicted rise; a bracket stops it."""
    widths = {width: sweep.half_grid(-9.0, plan.POINTS["width"]) for width in plan.WIDTHS[1:]}
    base = [row for row in _curves("dense", "sp", _fixed(-9.0)) + _curves("dense", "engine", _fixed(-9.0))
            if not (row["width"] == plan.WIDTHS[-1] and row["arm"] == "sp")]
    rows = _seed_one(base, plan.WIDTHS[-1], widths[plan.WIDTHS[-1]], slope=1.0)
    low = widths[plan.WIDTHS[-1]][0]
    for step in range(plan.EXTENSION_ROUNDS):
        expected = [low - 1 - step, low - 0.5 - step]
        assert plan.extension(rows, "dense", "sp", plan.WIDTHS[-1]) == expected
        configs, _ = plan.phase_configs("Wx", rows)
        assert {(c["width"], c["log2_lr"]) for c in configs} == {(plan.WIDTHS[-1], lr) for lr in expected}
        rows = _seed_one(rows, plan.WIDTHS[-1], expected, slope=1.0)
    with pytest.raises(plan.BeyondGrid, match="below"):
        plan.extension(rows, "dense", "sp", plan.WIDTHS[-1])
    assert plan.phase_configs("Wx", rows) == ([], [])
    assert _verdicts(predicting, rows, "falls")["dense", "sp"][1] == "beyond grid, consistent"
    assert _verdicts(predicting, rows, "rises")["dense", "sp"][1] == "FAIL"
    bracketed = _seed_one(base, plan.WIDTHS[-1], [*widths[plan.WIDTHS[-1]], low - 1], slope=1.0)
    bracketed += [{**plan.config("dense", "sp", plan.WIDTHS[-1], low - 0.5, 1), plan.LOSS: -100.0}]    # interior best
    assert plan.extension(bracketed, "dense", "sp", plan.WIDTHS[-1]) == []
    assert plan.curve(bracketed, "dense", "sp", plan.WIDTHS[-1])[0] == [low - 1, low - 0.5, *widths[plan.WIDTHS[-1]]]


def test_a_proxy_optimum_beyond_its_extended_grid_leaves_the_cell_undetermined(one_variant, predicting):
    """Seed 1 falling below every extension of the proxy grid: no optimum to transfer, so no width verdict, for any
    prediction; no later phase runs the cell."""
    rows = [row for row in _curves("dense", "sp", _fixed(-9.0)) if row["width"] != plan.PROXY]
    rows += _curves("dense", "engine", _fixed(-9.0))
    grid = plan.registered([], "dense", "sp", plan.PROXY)
    lrs = [*grid, *(grid[0] - 0.5 * i for i in range(1, 2 * plan.EXTENSION_ROUNDS + 1))]
    rows += [{**plan.config("dense", "sp", plan.PROXY, lr, 1), plan.LOSS: 3 + lr} for lr in lrs]
    for direction in ("falls", "rises"):
        assert _verdicts(predicting, rows, direction)["dense", "sp"][1] == "undetermined"
    configs, notes = plan.phase_configs("W1", rows)
    assert {c["arm"] for c in configs} == {"engine"} and any("dense sp" in note for note in notes)


@pytest.fixture
def two_architectures(monkeypatch):
    monkeypatch.setattr(plan, "VARIANTS", {variant: plan.VARIANTS[variant] for variant in (plan.SOURCE, "gdn")})
    monkeypatch.setattr(plan, "PAIRS", {"gdn": plan.PAIRS["gdn"]})
    monkeypatch.setattr(plan, "ARMS", ("engine", "sp"))


def _architectures(own, shift):
    """dense's and gdn's Engine and SP curve sets: dense's optima at -9, gdn's at ``own``, SP's losses ``shift`` up."""
    return [row for variant, optimum in ((plan.SOURCE, -9.0), ("gdn", own))
            for arm, by in (("engine", 0.0), ("sp", shift)) for row in _curves(variant, arm, _fixed(optimum), shift=by)]


def test_headline_reads_each_architecture_zero_shot_from_dense_against_its_tuned_baseline(two_architectures):
    """Engine minus SP tuned on the same architecture, gdn at every width and dense above the proxy, Δ ≈ κh²/8 = 1/64:
    SP 0.01 worse is "superior"; 0.005 better "non-inferior"; with gdn's own optimum half an octave below dense's, its
    Engine at dense's -9 costs (1/2)²/4 = 1/16 more at every width, "not shown"."""
    keys = ({(plan.SOURCE, plan.SOURCE, "sp", w) for w in plan.WIDTHS[1:]}
            | {(plan.SOURCE, "gdn", "sp", w) for w in plan.WIDTHS})
    for own, shift, cost, verdict in ((-9.0, 0.01, -0.01, {"dense": "superior", "gdn": "superior"}),
                                      (-9.0, -0.005, 0.005, {"dense": "non-inferior", "gdn": "non-inferior"}),
                                      (-9.5, -0.005, 0.005, {"dense": "non-inferior", "gdn": "not shown"})):
        rows = _architectures(own, shift)
        found = analyze.headline(rows)
        assert found.keys() == keys
        for (_, variant, _, _), record in found.items():
            assert record["verdict"] == verdict[variant] and record["diverged"] == []
            assert record["margin"] == plan.margin(rows, variant) == pytest.approx(1 / 64, rel=0.01)
            excess = cost + (1 / 16 if variant == "gdn" and own != -9.0 else 0.0)
            assert record["interval"] == pytest.approx([excess, excess], abs=1e-3)


def test_headline_without_a_margin_has_no_verdict(two_architectures, monkeypatch):
    rows = _architectures(-9.0, 0.01)
    monkeypatch.setattr(plan, "margin", lambda rows, variant: None)
    found = analyze.headline(rows)
    assert {record["verdict"] for record in found.values()} == {None}
    assert all(record["interval"][1] < 0 for record in found.values())


def test_margin_is_the_tolerance_of_the_curvature_bound_at_the_proxy_anchor():
    """Δ from the compared seeds (here the first look's) at seed 1's best ± 1 (-9.5, -9, -8.5); none where they curve
    down there (they then fail every look's gate: all of them)."""
    rows = _curves("dense", "engine", _fixed(-9.0))
    assert plan.compared(rows, "dense", "engine") == FIRST
    found = plan.losses(rows, "dense", "engine", plan.PROXY)
    table = [[found[lr, seed] for lr in (-9.5, -9.0, -8.5)] for seed in FIRST]
    delta = plan.margin(rows, "dense")
    assert delta == verdicts.tolerance(verdicts.curvature_bound(table, verdicts.LEVEL)[1])
    assert delta == pytest.approx(0.5 * verdicts.STEP**2 / 8, rel=0.01)    # κ = 1/2
    concave = _curves("dense", "engine", _fixed(-9.0), seeds=plan.COMPARED,
                      loss=lambda width, lr, seed: (lr + 9) ** 2 / 4 * (1 if seed == 1 else -1))
    assert plan.compared(concave, "dense", "engine") == plan.COMPARED
    assert plan.margin(concave, "dense") is None


@pytest.mark.parametrize("own, shift, verdict", [(-9.0, 0.0, "go"), (-9.2, -0.2, "go"), (-9.3, -0.3, "no-go"),
                                                 (-9.5, -0.5, "no-go"), (-8.5, 0.5, "no-go")])
def test_checkpoint_goes_where_the_own_optimum_is_within_half_a_step_of_the_sources(two_architectures, own, shift, verdict):
    """dense's optimum at -9, gdn's at ``own`` (an exact quadratic, so the vertex of its seed-1 curve is ``own``, off the
    grid for -9.2 and -9.3): the shift is the octaves between them, "go" iff within h/2 = 1/4."""
    rows = _curves("dense", "engine", _fixed(-9.0), noise=0) + _curves("gdn", "engine", _fixed(own), noise=0)
    found = plan.checkpoint(rows)
    assert found.keys() == {"gdn"} and found["gdn"]["verdict"] == verdict
    assert found["gdn"]["shift"] == pytest.approx(shift, abs=1e-9)


def test_checkpoint_reads_the_proxy_seeds_mean_and_seed_one_only_beyond_the_registered_grid(two_architectures):
    """gdn's seed 1 has its optimum at -9.5, seeds 2 and 3 at -9: the seed mean's vertex, -9 1/6, is within h/2 of
    dense's -9, so go, where seed 1 alone would be a no-go; with the optimum below the registered grid the mean's best
    is an edge and seed 1's extended curve decides."""
    dense = _curves("dense", "engine", _fixed(-9.0), noise=0)
    split = _curves("gdn", "engine", _fixed(-9.0), noise=0,
                    loss=lambda width, lr, seed: (lr - (-9.5 if seed == 1 else -9.0)) ** 2 / 4 + 3)
    grid = plan.registered([], "gdn", "engine", plan.PROXY)
    means = [((lr + 9.5) ** 2 + 2 * (lr + 9.0) ** 2) / 12 + 3 for lr in grid]
    assert plan.own_optimum(split, "gdn") == pytest.approx(arm_d.vertex(grid, means)) == pytest.approx(-9.5 / 3 - 6)
    assert plan.checkpoint(dense + split)["gdn"]["verdict"] == "go"
    low = grid[0] - 0.6
    below = _curves("gdn", "engine", _fixed(low), noise=0)
    below += [{**plan.config("gdn", "engine", plan.PROXY, lr, 1), plan.LOSS: (lr - low) ** 2 / 4 + 3}
              for lr in (grid[0] - 1, grid[0] - 0.5)]
    assert plan.own_optimum(below, "gdn") == pytest.approx(low)


def test_checkpoint_gives_the_reason_for_an_undetermined_optimum_and_waits_for_missing_runs(two_architectures):
    dense = _curves("dense", "engine", _fixed(-9.0))
    diverged = _curves("gdn", "engine", _fixed(-9.0), loss=lambda width, lr, seed: math.inf)
    found = plan.checkpoint(dense + diverged)["gdn"]
    assert found.keys() == {"why"} and "gdn" in found["why"]
    with pytest.raises(verdicts.Pending):
        plan.checkpoint(dense)


def test_checkpoint_command_exits_1_on_a_no_go_or_a_pending_pair(two_architectures, monkeypatch, capsys):
    dense = _curves("dense", "engine", _fixed(-9.0))
    for own, code, word in ((-9.0, 0, "go"), (-9.5, 1, "no-go")):
        rows = dense + _curves("gdn", "engine", _fixed(own))
        monkeypatch.setattr(plan, "finished", lambda root: rows)
        assert plan.main(["checkpoint", "--root", "x"]) == code
        assert f"dense → gdn: {word}, " in capsys.readouterr().out
    monkeypatch.setattr(plan, "finished", lambda root: dense)
    assert plan.main(["checkpoint", "--root", "x"]) == 1
    assert capsys.readouterr().out.startswith("pending (")
    diverged = dense + _curves("gdn", "engine", _fixed(-9.0), loss=lambda width, lr, seed: math.inf)
    monkeypatch.setattr(plan, "finished", lambda root: diverged)
    assert plan.main(["checkpoint", "--root", "x"]) == 1    # undetermined: fails closed
    assert "dense → gdn: undetermined (" in capsys.readouterr().out


def test_a_refused_source_has_no_headline_and_a_refused_side_no_cross_cost(two_architectures, monkeypatch):
    """dense refused: no headline (no source to transfer from); gdn refused: its pair has no cross cost. Unrefused, both
    read the same rows."""
    rows = _architectures(-9.0, 0.01)
    assert analyze.headline(rows) and analyze.cross_costs(rows).keys() == {"gdn"}
    monkeypatch.setattr(plan, "refused", lambda: {plan.SOURCE: "engine derivation issues"})
    assert analyze.headline(rows) == {} and analyze.cross_costs(rows) == {}
    monkeypatch.setattr(plan, "refused", lambda: {"gdn": "engine derivation issues"})
    assert analyze.cross_costs(rows) == {}
    assert {(a, b) for a, b, _, _ in analyze.headline(rows)} == {(plan.SOURCE, plan.SOURCE)}


def test_cross_costs_price_denses_base_lr_on_each_hybrid(two_architectures):
    """gdn's Engine at dense's proxy optimum minus at its own: 0 where they agree, (1/2)²/4 at every width where gdn's
    lies half an octave below."""
    for own, cost in ((-9.0, 0.0), (-9.5, 1 / 16)):
        rows = _curves(plan.SOURCE, "engine", _fixed(-9.0)) + _curves("gdn", "engine", _fixed(own))
        found = analyze.cross_costs(rows)
        assert found.keys() == {"gdn"} and found["gdn"]["shift"] == own + 9.0
        assert found["gdn"]["costs"].keys() == set(plan.WIDTHS)
        for interval, diverged in found["gdn"]["costs"].values():
            assert diverged == 0 and interval == pytest.approx((cost, cost), abs=1e-3)


def test_a_refused_variant_has_no_runs_and_is_noted(monkeypatch):
    monkeypatch.setattr(plan, "refused", lambda: {"kda": "engine derivation issues: [...]"})
    configs, notes = plan.phase_configs("smoke", [])
    assert "kda" not in {plan.variant_of(c) for c in configs} and notes == [
        "kda: refused by the engine, no runs (engine derivation issues: [...])"]
    assert all(variant != "kda" for variant, _ in plan.cells())
    rows = _rows(-9.0)
    configs, notes = plan.phase_configs("W1", rows)
    assert {plan.variant_of(c) for c in configs} == set(plan.VARIANTS) - {"kda"} and notes[0].startswith("kda")
    assert all(plan.variant_of(c) != "kda" for _, c, _ in plan.planned())


def test_mup_is_sp_at_the_proxy():
    """μP at its base width is SP (every init std and lr per unit base lr), so the plan runs it once."""
    cfg = tiny("dense", "mup")
    assert cfg.width == cfg.mup_base_width
    assert arms._ordinary_coefficients(cfg) == arms._ordinary_coefficients(replace(cfg, arm="sp"))
    assert plan.config("dense", "mup", plan.PROXY, -9.0, 2) == plan.config("dense", "sp", plan.PROXY, -9.0, 2)
    assert plan.config("dense", "mup", plan.WIDTHS[1], -9.0, 2)["arm"] == "mup"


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


def _rule(lr="1"):
    return {c: "1" for c in COEFFICIENTS} | {"lr": lr}


def test_pair_diffs_rules_by_structural_role_and_never_reads_names():
    """Groups are compared by role key only: "mlp" (one name per side, different names) is one shared role, equal, so
    not in the diff; "attn" (two groups on A, one on B) differs in lr and is listed with each side's distinct rules; A's
    "wq" and B's "wq" share a name but not a role, so each is a role only its side has; a refused side has no diff."""
    dense = {"blocks.0.mlp.w1.weight": ("mlp", _rule()), "blocks.0.mixer.wo.weight": ("attn", _rule()),
             "blocks.1.mixer.wo.weight": ("attn", _rule()), "blocks.0.mixer.wq.weight": ("query", _rule())}
    gdn = {"blocks.0.ffn.up.weight": ("mlp", _rule()), "blocks.3.mixer.wo.weight": ("attn", _rule("d^-1")),
           "blocks.0.mixer.wq.weight": ("delta query", _rule("d^-1"))}
    found = predictions._pair("dense", "gdn", {"dense": dense, "gdn": gdn})
    assert found == {
        "A": "dense", "B": "gdn",
        "shared": [{"A": ["blocks.0.mlp.w1.weight"], "B": ["blocks.0.ffn.up.weight"]},
                   {"A": ["blocks.0.mixer.wo.weight", "blocks.1.mixer.wo.weight"], "B": ["blocks.3.mixer.wo.weight"]}],
        "rule_diff": [{"A": {"groups": ["blocks.0.mixer.wo.weight", "blocks.1.mixer.wo.weight"], "rules": [_rule()]},
                       "B": {"groups": ["blocks.3.mixer.wo.weight"], "rules": [_rule("d^-1")]}}],
        "only_A": [{"groups": ["blocks.0.mixer.wq.weight"], "rules": [_rule()]}],
        "only_B": [{"groups": ["blocks.0.mixer.wq.weight"], "rules": [_rule("d^-1")]}]}
    split = {**dense, "blocks.1.mixer.wo.weight": ("attn", _rule("d^-2"))}    # one role, two rules on A
    assert predictions._pair("dense", "gdn", {"dense": split, "gdn": gdn})["rule_diff"][0]["A"]["rules"] == [
        _rule(), _rule("d^-2")]
    renamed = predictions._pair("dense", "gdn", {"dense": dense, "gdn": {f"p{i}": entry for i, entry in
                                                                          enumerate(gdn.values())}})
    assert [role["B"] for role in renamed["shared"]] == [["p0"], ["p1"]]    # names carry nothing
    assert renamed["only_A"] == found["only_A"] and renamed["only_B"] == [{"groups": ["p2"], "rules": [_rule("d^-1")]}]
    assert predictions._pair("dense", "gdn", {"dense": dense, "gdn": None}) == {"refused": ["gdn"]}


@pytest.mark.slow
def test_pair_at_depth_eight_matches_every_attention_block_by_role():
    """dense and gdn traced at depth 8 (two gdn patterns): dense's eight attention blocks and gdn's two (blocks 3 and
    7) share one role per projection, nothing of dense is a role only it has, and gdn's delta-rule projections are
    roles only gdn has."""
    groups = {variant: predictions._variant(tiny(variant, depth=8))[1] for variant in ("dense", "gdn")}
    found = predictions._pair("dense", "gdn", groups)
    assert found["only_A"] == []
    wq = [role for role in found["shared"] if "blocks.0.mixer.wq.weight" in role["A"]]
    assert wq == [{"A": [f"blocks.{i}.mixer.wq.weight" for i in range(8)],
                   "B": ["blocks.3.mixer.wq.weight", "blocks.7.mixer.wq.weight"]}]
    delta = [entry["groups"] for entry in found["only_B"] if "blocks.0.mixer.wq.weight" in entry["groups"]]
    assert delta == [[f"blocks.{i}.mixer.wq.weight" for i in (0, 1, 2, 4, 5, 6)]]


def test_role_table_lists_each_roles_groups_mixer_kinds_and_whether_the_rules_agree():
    """`predictions._role_table` on a pair of rule dumps: a shared role with equal rules, one with differing rules, a role
    only A has and one only B has, each side's groups (first and how many more) and the mixer kinds
    (`llama.layer_mixers` of `plan.VARIANTS`) of the blocks they sit in, "-" outside the blocks."""
    dense = {"blocks.0.mlp.w1.weight": ("mlp", _rule()), "blocks.1.mixer.wo.weight": ("attn", _rule()),
             "blocks.2.mixer.wo.weight": ("attn", _rule()), "blocks.0.mixer.wq.weight": ("query", _rule()),
             "tok.weight": ("tok", _rule())}
    gdn = {"blocks.0.ffn.up.weight": ("mlp", _rule()), "blocks.3.mixer.wo.weight": ("attn", _rule("d^-1")),
           "blocks.0.mixer.wq.weight": ("delta query", _rule("d^-1")), "tok.weight": ("tok", _rule())}
    pair = predictions._pair("dense", "gdn", {"dense": dense, "gdn": gdn})
    kinds = {variant: llama.layer_mixers(plan.VARIANTS[variant]["mixers"], plan.DEPTH) for variant in ("dense", "gdn")}
    assert kinds["gdn"][0] != kinds["gdn"][3] and kinds["dense"][1] == kinds["dense"][2]    # blocks told apart
    expected = [
        "| dense groups | dense mixer | gdn groups | gdn mixer | rules |", "|---|---|---|---|---|",
        f"| `blocks.0.mlp.w1.weight` | {kinds['dense'][0]} | `blocks.0.ffn.up.weight` | {kinds['gdn'][0]} | equal |",
        f"| `blocks.1.mixer.wo.weight` +1 | {kinds['dense'][1]} | `blocks.3.mixer.wo.weight` | {kinds['gdn'][3]} | differ |",
        "| `tok.weight` | - | `tok.weight` | - | equal |",
        f"| `blocks.0.mixer.wq.weight` | {kinds['dense'][0]} | - | - | only A |",
        f"| - | - | `blocks.0.mixer.wq.weight` | {kinds['gdn'][0]} | only B |"]
    assert predictions._role_table("dense", "gdn", pair) == expected


def test_architecture_part_renders_one_line_per_pair_naming_its_blockers():
    """A pair that fires and one whose A side refuses: one line each, the blockers (`arm_d.blockers`) and the run count
    and GPU-hours of `plan.arm_d_cost`."""
    pairs = {"fires": _export(scale=2.0), "refused": _export(scale=2.0, dense="engine derivation issues")}
    net = plan.arm_d_cost(pairs)
    alone = plan.arm_d_cost({"refused": pairs["refused"]})["refused"]
    assert sum(net["refused"]["runs"].values()) < sum(alone["runs"].values())    # the second pair shares the scans

    def cost(found):
        return f"{sum(found['runs'].values())}, {found['gpu_hours']:.1f} GPU-h"
    lines = architecture_part.render({"pairs": pairs}).split("\n")
    assert lines == [architecture_part.BEGIN, "",
                     f"- **dense → gdn**: fires. Runs {cost(net['fires'])} before extensions beyond the earlier pairs' "
                     f"({cost(net['fires'])} alone).",
                     f"- **dense → gdn**: cannot fire: dense's engine arm refuses: engine derivation issues. Runs "
                     f"{cost(net['refused'])} before extensions beyond the earlier pairs' ({cost(alone)} alone).",
                     "", architecture_part.END]


@pytest.mark.slow
def test_registered_predictions_are_current_and_no_variant_is_refused():
    """PROTOCOL.md's generated block and predictions.json equal the engine's current derivations (at TRACE_SEQ); every
    variant derives and every pair is a pair of `plan.PAIRS`."""
    data = predictions.generate()
    stale = [path.name for path, text in predictions.outputs(data).items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert stale == [], f"stale {stale}: python -m experiments.demos.predictions --write"
    assert data["variants"].keys() == plan.VARIANTS.keys()
    assert not [variant for variant, dump in data["variants"].items() if "refused" in dump]
    assert data["pairs"].keys() == plan.PAIRS.keys()
    for name, pair in data["pairs"].items():
        assert (pair["A"], pair["B"]) == plan.PAIRS[name], name


def test_graph_model_holds_every_block_of_an_untraced_depth():
    """With depth untraced the trace unrolls every block (no stack, so no base depth); the engine's model then carries
    exactly the module's parameters."""
    cfg = tiny("gdn")
    model = architecture_part.graph_model(cfg)
    assert cfg.depth == len(plan.VARIANTS["gdn"]["mixers"]) and model.shape.base_depth == {}
    assert sorted(p.numel() for p in model.parameters()) == sorted(p.numel() for p in arms.construct(cfg).parameters())


def _match(name, kappa, exposure=1.0):
    return {"name": name, "kappa": kappa, "why": None, "exposure": exposure}


def _export(exposure=1.0, scale=1.0, **engine_arm):
    """A synthetic arm (d) export (`arm_d`'s module doc) of the pair dense → gdn: a matched group, the two factors of a
    composed map matched to one A group, a gated, an unmatched and an undetermined one; κ ratios scaled by ``scale``."""
    def group(kappa, matches, share="1", gates=(), unmatched=None, why=None, changed=(), unchanged_paths=0):
        return {"kappa": kappa, "why": why, "matches": matches, "share": share, "gates": list(gates),
                "unmatched": unmatched, "changed": list(changed), "unchanged_paths": unchanged_paths}
    groups = {"w1": group(2.0, [_match("w1", 2.0 * scale, exposure)]),
              "f_down": group(1.0, [_match("a", 2.0 * scale)], share="1/2"),
              "f_up": group(1.0 / scale, [_match("a", 2.0 * scale)], share="1/2"),
              "gate": group(1.0, [_match("gate", 2.0)], gates=["w1"]),
              "new": group(1.0, [], unmatched="no candidate"),
              "odd": group(None, [_match("odd", 1.0)], why="first-step constants refused: an L2 norm")}
    return {"A": "dense", "B": "gdn", "engine_arm": {"dense": None, "gdn": None, **engine_arm},
            "stepped": {"dense": ["w1", "a", "gate", "odd"], "gdn": list(groups)}, "groups": groups}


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
    assert arm_d.blockers(_export(scale=2.0, dense="engine derivation issues"), 3) == [
        "dense's engine arm refuses: engine derivation issues"]


def test_arm_d_vertex_is_the_parabolas_and_the_best_point_beside_a_divergence():
    points = [-2, -1, 0, 1, 2]
    assert arm_d.vertex(points, [(x - 0.3) ** 2 for x in points]) == pytest.approx(0.3)
    half = [-1.0, -0.5, 0.0, 0.5, 1.0]    # a half-octave grid: the step scales the offset
    assert arm_d.vertex(half, [3 * (x - 0.3) ** 2 for x in half]) == pytest.approx(0.3)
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


def _separable(truth):
    """Arm (d)'s loss of a config: separable quadratics in each group's log2 lr around ``truth`` {variant: {group:
    optimum}}, a seed offset."""
    def loss(c):
        variant = plan.variant_of(c)
        lrs = {g: c["log2_lr"] + c["group_lr"].get(g, 0.0) for g in truth[variant]}
        return 3.0 + 0.01 * c["seed"] + sum((lrs[g] - x) ** 2 for g, x in truth[variant].items())
    return loss


def _proxy_rows(variants, centre):
    """Phase P's seed 1 of each variant's Engine, its proxy optimum ``centre``."""
    return [{**plan.config(variant, "engine", plan.PROXY, lr, 1), plan.LOSS: (lr - centre) ** 2} for variant in variants
            for lr in plan.registered([], variant, "engine", plan.PROXY)]


def _finish_phase_d(rows, loss):
    """(``rows`` and every run phase D lists, the configs of each round) rerunning it with LOSS ``loss(config)`` until it
    lists nothing."""
    rounds = []
    while configs := plan.phase_configs("D", rows)[0]:
        rows = rows + [{**c, plan.LOSS: loss(c)} for c in configs]
        rounds.append(configs)
    return rows, rounds


def _changing(pair, **fields):
    """``pair`` with the fields of the named groups replaced (``name=dict(changed=[...], ...)``)."""
    return {**pair, "groups": {**pair["groups"], **{h: {**pair["groups"][h], **new} for h, new in fields.items()}}}


def test_arm_d_phase_scans_each_group_in_turn_then_runs_b_and_reads_the_rule(monkeypatch):
    """Phase D on a synthetic export whose losses are separable quadratics in each group's log2 lr, B's optimum the
    conversion of A's on the converted groups: rerun until it lists nothing, the scans recover every per-group optimum,
    and the analysis reads I_b = 0 and D = S (the additive premise and a right conversion) and a zero signature; a pair
    that cannot fire gets a note and no runs."""
    pair = _export(scale=2.0)
    blocked = {**pair, "engine_arm": {"dense": "refused", "gdn": None}}
    monkeypatch.setattr(arm_d, "inputs", lambda: {"gdn": pair, "decay": blocked})
    monkeypatch.setattr(plan, "margin", lambda rows, variant: 1.0)    # above the unmatched group's regret: no tune
    centre = -9.0
    truth = {"dense": {"w1": -9.3, "a": -8.6, "gate": -9.0, "odd": -9.4}}
    truth["gdn"] = {"gate": -8.7, "new": -9.2, "odd": -9.1, **arm_d.conversion(pair, truth["dense"])}

    rows, listed = _finish_phase_d(_proxy_rows(truth, centre), _separable(truth))
    rounds = len(listed)
    # each scan step waits for the one before (f_up's optimum lies beyond the scan: one extension), then B's runs; d1's
    # best is d0's base lr here, so its seeds are d0's runs
    assert rounds == len(pair["stepped"]["gdn"]) + 1 + 1
    assert plan.arm_d_plan(rows, pair)["runs"]["d1"] == plan.arm_d_plan(rows, pair)["runs"]["d0"]
    _, notes = plan.phase_configs("D", rows)
    assert notes == ["arm (d) decay: cannot fire, no runs (dense's engine arm refuses: refused)"]
    planned = plan.arm_d_plan(rows, pair)
    assert planned["optima"] == pytest.approx(truth["gdn"])
    assert planned["residual"] == {"tuned": False, "margin": 1.0} and "residual" not in planned["runs"]
    found = analyze.arm_d_verdicts(rows)["gdn"]
    for key in ("I_b", "D - S"):
        assert found[key][0] == pytest.approx(0.0, abs=1e-12), key
    assert found["signature"] == pytest.approx(dict.fromkeys(arm_d.conversion(pair, truth["dense"]), 0.0), abs=1e-12)


def test_changed_operand_groups_are_unconverted_and_the_whole_ones_are_residual(monkeypatch):
    """A group wholly on a changed operand (nothing unchanged on its paths) is in U as "changed operand", ahead of its
    gate, and in the residual set with the unmatched; one with an unchanged path is in U but not the residual set; for
    an `arm_d.EMBEDDED` pair they fall to their next kind (gated) or are converted, and leave the residual set."""
    pair = _changing(_export(scale=2.0), w1={"changed": ["B:decay"]}, gate={"changed": ["B:decay"]},
                     f_down={"changed": ["B:decay"], "unchanged_paths": 1})
    optima = dict.fromkeys(pair["stepped"]["dense"], -9.0)

    def kinds():
        return {h: kind for h, (kind, _) in arm_d.unconverted(pair).items()}

    assert kinds() == {"w1": "changed operand", "f_down": "changed operand", "gate": "changed operand",
                       "new": "unmatched", "odd": "κ undetermined"}
    found = arm_d.unconverted(pair)
    assert (found["w1"], found["new"]) == (("changed operand", "optimizer mismatch, unverified finite-horizon Q: B:decay"),
                                           ("unmatched", "no source, novelty untested, unverified finite-horizon Q: "
                                                         "no candidate"))
    assert arm_d.residual(pair) == ["w1", "gate", "new"]
    assert arm_d.conversion(pair, optima).keys() == {"f_up"}
    zero = arm_d.zero_shot(pair, optima | {"w1": -7.0, "gate": -6.0}, -8.5)    # a changed operand's match is unused
    assert (zero["w1"], zero["gate"], zero["f_down"], zero["new"]) == (-8.5, -8.5, -8.5, -8.5)
    monkeypatch.setattr(arm_d, "EMBEDDED", {("dense", "gdn"): "embeds"})
    assert arm_d.zero_shot(pair, optima | {"w1": -7.0, "gate": -6.0}, -8.5)["w1"] == -7.0
    assert kinds() == {"gate": "gated", "new": "unmatched", "odd": "κ undetermined"}
    assert arm_d.unconverted(pair)["gate"] == ("gated", "interaction, unverified finite-horizon Q: w1")
    assert arm_d.residual(pair) == ["new"]
    assert arm_d.conversion(pair, optima).keys() == {"w1", "f_down", "f_up"}


@lru_cache(maxsize=None)
def _pair_models(name):
    return tuple(architecture_part.graph_model(_paired(variant)) for variant in plan.PAIRS[name])


def test_gdn_kda_changed_operands_are_the_kda_groups_written_only_through_the_bounded_decay():
    """On the tiny gdn → kda pair `architecture_part.changed_operands` marks as wholly changed (a one-sided writer, no
    unchanged path) exactly the B groups all of whose structural paths (`roles.role_writes`) pass through the bounded
    decay, all in KDA blocks; the frozen export's residual set is the same groups."""
    assert ("gdn", "kda") not in arm_d.EMBEDDED    # P130: the demo's KDA breaks the training embedding
    source, target = _pair_models("gdn_kda")
    changed = architecture_part.changed_operands(source, target)
    whole = [h for h, (writers, unchanged) in changed.items() if writers and unchanged == 0]
    through = [h for h, role in role_writes(target.graph)[0].items()
               if role.paths and all("bounded_decay" in path for path in role.paths)]
    assert whole and whole == through
    kinds = llama.layer_mixers(plan.VARIANTS["kda"]["mixers"], plan.DEPTH)
    assert {kinds[int(re.match(r"blocks\.(\d+)\.", h).group(1))] for h in whole} == {"kda"}
    assert arm_d.residual(arm_d.inputs()["gdn_kda"]) == whole


@pytest.mark.parametrize("name", ["gdn", "kda"])
def test_changed_operands_leave_every_converted_group_of_a_dense_pair_alone(name):
    """With κ determined everywhere (the first-step refusal cleared, so some groups convert), U holds the same groups
    with and without the export's changed field: no group converted otherwise becomes a "changed operand"."""
    pair = architecture_part.export(name, _paired)
    determined = {**pair, "groups": {h: {**g, "why": None, "matches": [{**m, "why": None} for m in g["matches"]]}
                                     for h, g in pair["groups"].items()}}
    plain = {**determined, "groups": {h: {**g, "changed": []} for h, g in determined["groups"].items()}}
    assert set(pair["stepped"][pair["B"]]) - set(arm_d.unconverted(plain))    # something converts
    assert set(arm_d.unconverted(determined)) == set(arm_d.unconverted(plain))


@pytest.mark.parametrize("gate_optimum, delta, tuned", [(-7.6, 0.5, True), (-8.7, 1.0, False)])
def test_arm_d_residual_tune_scans_one_multiplier_on_the_residual_groups_when_their_regret_exceeds_delta(
        monkeypatch, gate_optimum, delta, tuned):
    """Phase D on a synthetic export whose "gate" group sits wholly on a changed operand (residual set: gate and the
    unmatched "new"), separable quadratic losses, Δ fixed: when the two groups' replacement regret (zero-shot lr against
    B's optimum) exceeds Δ the phase lists the joint scan of a common multiplier on top of d0, then the residual seeds at
    its fit, which is the mean octave gap between B's optima and the zero-shot values; the analysis reports the regret,
    Δ, the multiplier and R. Below Δ no residual run is listed."""
    pair = _changing(_export(scale=2.0), gate={"changed": ["B:decay"]})
    members = arm_d.residual(pair)
    assert members == ["gate", "new"]
    monkeypatch.setattr(arm_d, "inputs", lambda: {"gdn": pair})
    monkeypatch.setattr(plan, "margin", lambda rows, variant: delta)
    centre = -9.0
    truth = {"dense": {"w1": -9.3, "a": -8.6, "gate": -9.0, "odd": -9.4}}
    truth["gdn"] = {"gate": gate_optimum, "new": -9.2, "odd": -9.1, **arm_d.conversion(pair, truth["dense"])}
    loss = _separable(truth)
    rows, rounds = _finish_phase_d(_proxy_rows(truth, centre), loss)
    planned = plan.arm_d_plan(rows, pair)
    zero = arm_d.zero_shot(pair, truth["dense"], centre)
    regret = sum((zero[h] - truth["gdn"][h]) ** 2 for h in members)
    assert (regret > delta) is tuned
    assert planned["residual"]["tuned"] is tuned and planned["residual"]["margin"] == delta
    found = analyze.arm_d_verdicts(rows)["gdn"]
    assert found["residual regret"][0] == pytest.approx(regret) and found["margin"] == delta
    steps = len(pair["stepped"]["gdn"]) + 1 + 1    # the scans (f_up's with an extension), then B's runs
    if not tuned:
        assert len(rounds) == steps and "residual" not in planned["runs"]
        assert "R" not in found and found["residual multiplier"] is None and "multiplier" not in planned["residual"]
        return
    fit = statistics.fmean(truth["gdn"][h] - zero[h] for h in members)    # Σ_h (zero_h + m - optimum_h)² is least here
    assert found["residual multiplier"] == pytest.approx(fit) == pytest.approx(planned["residual"]["multiplier"])
    d0 = planned["runs"]["d0"][plan.ARM_D_SEEDS[0]]["group_lr"]
    scan = [plan.arm_d_config("gdn", centre, {**d0, **{h: d0.get(h, 0.0) + m for h in members}}, 1)
            for m in plan.ARM_D_SCAN]    # a zero shift is dropped from the config
    seeds = list(planned["runs"]["residual"].values())

    def listed_in(group):
        return [i for i, listed in enumerate(rounds) if {c["name"] for c in group} & {c["name"] for c in listed}]

    grid = {c["name"] for c in planned["runs"]["grid"].values()}
    fresh = [c for c in scan if c["name"] not in grid]    # the scan's m = 0 is d1's grid point at A's centre
    assert len(fresh) == len(scan) - 1
    assert listed_in(fresh) == [steps] and listed_in(seeds) == [steps + 1] and len(rounds) == steps + 2
    for c in seeds:
        shifts = {h: d0.get(h, 0.0) + (fit if h in members else 0.0) for h in {*d0, *members}}
        assert c["group_lr"] == pytest.approx(shifts) and c["log2_lr"] == centre
    assert sorted(c["seed"] for c in seeds) == list(plan.ARM_D_SEEDS)
    expected = statistics.fmean(loss(planned["runs"]["residual"][s]) - loss(planned["runs"]["a"][s])
                                for s in plan.ARM_D_SEEDS)
    assert found["R"][0] == pytest.approx(expected)
    original = plan._scan

    def unbracketed(found, variant, centre, base, members, what):
        if what.endswith("residual tune"):
            raise plan.BeyondGrid(what, "below")
        return original(found, variant, centre, base, members, what)
    monkeypatch.setattr(plan, "_scan", unbracketed)
    beyond = analyze.arm_d_verdicts(rows)["gdn"]    # the residual is reported only: its failure leaves the verdict
    assert beyond["verdict"] == found["verdict"] != "undetermined" and "R" not in beyond
    assert beyond["residual undetermined"] == "gdn arm (d) residual tune: the optimum lies below the extended grid"


def test_arm_d_cost_counts_the_runs_and_waits_for_each_scan_step(monkeypatch):
    pair = _export()
    hours = {variant: sweep.config_gpu_hours(plan.config(variant, "engine", plan.PROXY, 0.0, 1))
             for variant in ("dense", "gdn")}
    cost = plan.arm_d_cost({"gdn": pair})["gdn"]
    residual = len(plan.ARM_D_SCAN) + len(plan.ARM_D_SEEDS)    # "new" is unmatched: a residual group
    assert arm_d.residual(pair) == ["new"]
    assert cost["runs"] == {"dense": 5 * 4, "gdn": 5 * 6 + (6 + 4) * 3 + plan.ARM_D_GRID + residual}
    assert cost["gpu_hours"] == pytest.approx(sum(runs * hours[variant] for variant, runs in cost["runs"].items()))
    monkeypatch.setattr(plan, "ARM_D_GPUS", 10**6)    # no queueing: the slower variant's run time per sequential step
    assert plan.arm_d_cost({"gdn": pair})["gdn"]["wall_hours"] == pytest.approx((6 + 4) * max(hours.values()))


def test_arm_d_cost_counts_a_shared_variants_scan_and_a_once(monkeypatch):
    """Three pairs in order, dense → gdn, gdn → kda, dense → kda: each omits the scans an earlier pair makes (gdn's in the
    second, dense's and kda's in the third) and the third also the a runs of kda the second made; the first and the
    kda scan of the second are as alone, and the GPU-hours follow the counted runs."""
    first = _export(scale=2.0)
    second = {**first, "A": "gdn", "B": "kda", "engine_arm": {"gdn": None, "kda": None},
              "stepped": {"gdn": first["stepped"]["dense"], "kda": first["stepped"]["gdn"]}}
    third = {**second, "A": "dense", "stepped": {"dense": first["stepped"]["dense"], "kda": first["stepped"]["gdn"]},
             "engine_arm": {"dense": None, "kda": None}}
    pairs = {"dense_gdn": first, "gdn_kda": second, "dense_kda": third}
    alone = {name: plan.arm_d_cost({name: pair})[name]["runs"] for name, pair in pairs.items()}
    together = plan.arm_d_cost(pairs)
    scan = lambda pair, variant: len(plan.ARM_D_SCAN) * len(pair["stepped"][variant])
    assert together["dense_gdn"]["runs"] == alone["dense_gdn"]
    assert together["gdn_kda"]["runs"] == {"gdn": alone["gdn_kda"]["gdn"] - scan(second, "gdn"),
                                           "kda": alone["gdn_kda"]["kda"]}
    assert together["dense_kda"]["runs"] == {"dense": alone["dense_kda"]["dense"] - scan(third, "dense"),
                                             "kda": alone["dense_kda"]["kda"] - scan(third, "kda") - len(plan.ARM_D_SEEDS)}
    for name, cost in together.items():
        hours = {variant: sweep.config_gpu_hours(plan.config(variant, "engine", plan.PROXY, 0.0, 1))
                 for variant in cost["runs"]}
        assert cost["gpu_hours"] == pytest.approx(sum(runs * hours[variant] for variant, runs in cost["runs"].items()))


@pytest.mark.parametrize("name", list(plan.PAIRS))
def test_every_hybrid_pair_is_held_back_by_the_delta_mixers_first_step(name):
    """The frozen export holds arm (d) back on each dense → hybrid pair: both engine arms run, but B's first-step
    constants refuse (KAPPA_REFUSALS, live in
    `test_architecture_part_reports_every_group_once_kappa_or_its_refusal_and_unit_exposures`), so no group converts
    and phase D notes the pair with no runs. When that test fails, its blocker cleared: regenerate the export
    (`python -m experiments.demos.architecture_part --write`) and update this."""
    pair = arm_d.inputs()[name]
    assert (pair["A"], pair["B"]) == plan.PAIRS[name] and pair["engine_arm"] == dict.fromkeys(plan.PAIRS[name])
    route = f"first-step constants refused: {KAPPA_REFUSALS[pair['B']]}"
    assert {group["why"] for group in pair["groups"].values()} == {route}
    assert {detail for kind, detail in arm_d.unconverted(pair).values() if kind == "κ undetermined"} == {route}
    assert arm_d.conversion(pair, dict.fromkeys(pair["stepped"][pair["A"]], -9.0)) == {}
    blocked = arm_d.blockers(pair, len(plan.ARM_D_SEEDS))
    assert len(blocked) == 1 and blocked[0].startswith("no group is converted") and route in blocked[0]
    configs, notes = plan.phase_configs("D", [])
    assert configs == [] and f"arm (d) {name}: cannot fire, no runs ({blocked[0]})" in notes


@pytest.mark.slow
def test_arm_d_inputs_are_current():
    """arm_d_inputs.json and PROTOCOL.md's arm (d) block equal a regeneration (every variant's proxy trace)."""
    assert architecture_part.stale() == [], "stale: python -m experiments.demos.architecture_part --write"


def test_a_pair_without_residual_groups_neither_tunes_nor_waits_for_delta(monkeypatch):
    """No residual group: no tune, and Δ (whose runs come from W2) is not read, so phase D never waits on it."""
    pair = _changing(_export(), new={"unmatched": None, "matches": [_match("gate", 2.0)]})
    assert arm_d.residual(pair) == []

    def pending(rows, variant):
        raise verdicts.Pending("Δ lacks runs", [])
    monkeypatch.setattr(plan, "margin", pending)
    assert plan.residual_tuned([], pair, {s: {} for s in plan.ARM_D_SEEDS}) == (False, None)
