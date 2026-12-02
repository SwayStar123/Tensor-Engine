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
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import optimize, stats
import torch
import torch.nn.functional as F

from experiments import verdicts
from experiments.demos import analyze, architecture_part, arm_d, plan, predictions
from experiments.demos.vast import run
from experiments.models import llama
from experiments.release import arms, sweep
from experiments.release.config import RunConfig
from tensor_engine import finite_width as fw
from tensor_engine.effective_positions import declared
from tensor_engine.exponents import ONE
from tensor_engine.rules_data import COEFFICIENTS
from tensor_engine.sde import Exposure, Undetermined
from tests import bands
from tests.known_misses import listed

pytestmark = pytest.mark.usefixtures("one_thread")
FIRST = plan.COMPARED[:plan.LOOKS[0]]    # the first look's compared seeds


@pytest.fixture(autouse=True)
def no_refusals(monkeypatch):
    """The plan's tests run with no variant refused, independent of the registered predictions.json (its own test reads
    it); a test refusing one sets `plan.refused` itself."""
    monkeypatch.setattr(plan, "refused", dict)


@pytest.fixture
def engine_none(monkeypatch):
    """The gate's mechanics for a "none" prediction: the Engine cells predicted "none" (registered: "undetermined", off
    the sign crossover's plateau, `predictions.plateau`), the others as registered."""
    registered = plan.expected_drift
    monkeypatch.setattr(plan, "expected_drift",
                        lambda variant, arm: "none" if arm == "engine" else registered(variant, arm))


def tiny(variant, arm="engine", depth=None):
    """The variant's run config at CPU sizes: width 32 (heads of 8), one layer pattern of blocks unless ``depth``, 2
    scan tiles of positions."""
    c = plan.config(variant, arm, plan.PROXY, sweep.PROTOCOL["centres"]["llama"][arm], 1)
    tokens = 2 * 4 * 2 * llama.SCAN_CHUNK
    c.update(width=32, depth=depth or len(c["mixers"]), vocab=64, seq=2 * llama.SCAN_CHUNK, head_dim=8, batch_seqs=4,
             micro_seqs=4, tokens=tokens, reference={"width": 32, "batch_seqs": 4, "tokens": tokens}, mup_base_width=32,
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


def test_dense_kappa_check_reaches_the_executed_pilot_at_its_probe_eps(monkeypatch):
    from types import SimpleNamespace

    from experiments.demos import kappa_check
    from tensor_engine.tp import kappa

    def limit(model, *args, **kwargs):
        group = next(name for name, rule in model.rules.items() if rule.lr is not None)
        return {group: SimpleNamespace(kappa=1.0, se=0.0, error=1.0, bias=0.0, step_error=0.0,
                                       a_error=0.0, b_error=0.0, stated=())}

    def stop_at_pilot(change):
        raise kappa.LimitRefusal("reached the pilot after rendering and stepping")

    monkeypatch.setattr(kappa_check, "first_steps", limit)
    monkeypatch.setattr(kappa, "_pilot", stop_at_pilot)
    (row,) = kappa_check.check("dense", widths=(1,), seeds=2)["groups"].values()
    assert "reached the pilot after rendering and stepping" in row["executed"][1]["refused"]




def _paired(variant):
    """A pair's tiny config: both sides at the plan's depth (whole layer patterns of every variant)."""
    return tiny(variant, depth=plan.DEPTH)


@lru_cache(maxsize=None)
def _pair_part(name):
    return architecture_part.pair_part(name, _paired)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(plan.PAIRS))
def test_architecture_part_reports_every_group_once_without_first_steps_and_unit_exposures(name):
    """Every B group once, matched (to its namesake when A has one, else to A-only groups) or unmatched with why (dense's
    four attention blocks are ambiguous for a hybrid's one); the shared embedding, final norm and head match their
    namesakes and each FFN does or is ambiguous between layers whose first steps are not shown equal; every A group
    matched or listed unmatched; every engine arm runs; no first step run (κ is `tp.kappa.estimate`'s, per match);
    every exposure, so every ratio, 1."""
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
    assert all([m.name for m in part.groups[name].matches] == [name] for name in ("tok.weight", "norm.weight", "out.weight"))
    for i in range(plan.DEPTH):    # interchangeable layers pair only on first steps shown equal (`cross_arch._paired`)
        for j in (1, 2, 3):
            group = part.groups[f"blocks.{i}.mlp.w{j}.weight"]
            assert [m.name for m in group.matches] == [group.name] or group.unmatched.startswith(
                "ambiguous at its exact key (the sources are not shown equivalent in first_step")
    taken = {m.name for group in part.groups.values() for m in group.matches}
    assert taken | part.unmatched_sources.keys() == source.keys() and not taken & part.unmatched_sources.keys()
    steps = [m.first_step for group in part.groups.values() for m in group.matches]
    steps += [group.first_step for group in part.groups.values()]
    for variant, cfg in cfgs.items():
        assert architecture_part.refusal(cfg) is None, variant
    assert all(isinstance(step, Undetermined) and step.reason == "first steps not run" for step in steps)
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


def test_phase_x_runs_each_hybrids_engine_at_denses_proxy_optimum_over_the_first_looks_seeds(engine_none):
    """dense's optimum at -9, the hybrids' own at -8: kda's fixed there stops at the first look, gdn's drifting 3τ per
    doubling continues to the second; X lists each hybrid's Engine at -9, every width, on the first look's 8 seeds
    (`plan.fixed_seeds`) whatever look the hybrid's gate is at, and nothing else."""
    rows = (_curves(plan.SOURCE, "engine", _fixed(-9.0)) + _curves("kda", "engine", _fixed(-8.0))
            + _curves("gdn", "engine", _drifting(3 * plan.TAU, at=-8.0)))
    assert len(plan.compared(rows, "gdn", "engine")) == plan.LOOKS[1] and len(plan.compared(rows, "kda", "engine")) == 8
    configs, notes = plan.phase_configs("X", rows)
    assert notes == [] and plan.fixed_seeds("engine") == FIRST
    assert sorted((plan.variant_of(c), c["arm"], c["width"], c["log2_lr"], c["seed"]) for c in configs) == sorted(
        (variant, "engine", width, -9.0, seed) for variant in ("gdn", "kda") for width in plan.WIDTHS for seed in FIRST)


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
    assert found["dense", "sp", width]["verdict"] == "superior"
    assert found.keys() == {(plan.SOURCE, "sp", w) for w in plan.WIDTHS[1:]}
    verdict = _verdicts(predicting, rows, "none")["dense", "engine"][1]
    assert verdict == ("FAIL" if undetermined == "beyond" else "undetermined")    # fixed optimum vs beyond; diverged


def test_headline_wraps_mups_verdict_as_descriptive_and_leaves_sps(monkeypatch):
    """Both baselines 0.01 worse than the Engine on dense: SP's verdict is bare, μP's "descriptive (<verdict>)"."""
    monkeypatch.setattr(plan, "VARIANTS", {plan.SOURCE: plan.VARIANTS[plan.SOURCE]})
    rows = []
    for arm, shift in (("engine", 0.0), ("sp", 0.01), ("mup", 0.01)):
        rows += _curves(plan.SOURCE, arm, _fixed(-9.0), shift=shift)
    found = analyze.headline(rows)
    assert found.keys() == {(plan.SOURCE, arm, w) for arm in ("sp", "mup") for w in plan.WIDTHS[1:]}
    for width in plan.WIDTHS[1:]:
        assert found[plan.SOURCE, "sp", width]["verdict"] == "superior"
        assert found[plan.SOURCE, "mup", width]["verdict"] == "descriptive (superior)"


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
    monkeypatch.setattr(plan, "ARMS", ("engine", "sp"))


@pytest.fixture
def predicting(tmp_path, monkeypatch):
    """Registers dense SP's predicted width drift ``direction`` (the Engine's "none"; SP's "none" until set): a
    predictions.json `plan` reads."""
    path = tmp_path / "predictions.json"
    monkeypatch.setattr(plan, "PREDICTIONS", path)

    def write(direction):
        drift = {arm: {"width": {"direction": d}} for arm, d in (("engine", "none"), ("sp", direction))}
        path.write_text(json.dumps({"variants": {plan.SOURCE: {"drift": drift}}}), encoding="utf-8")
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
    assert found["dense", "engine"][:2] == ("none", "PASS")
    low, high = found["dense", "engine"][3]
    assert low <= 0 <= high         # the fixed optimum's true drift is 0: inside the gate's own interval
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


def test_an_untested_prediction_is_reported_descriptively():
    """"mixed" and "undetermined" (`plan.UNTESTED`): no verdict, the gate's slope and bounds as `verdicts.optimum_drift`
    gives them, or its `verdicts.NoOptimum` message where the data show no optimum (a FAIL for a tested prediction)."""
    axis = [math.log2(width) for width in plan.WIDTHS]
    assert plan.drift_test(_gate_input(broken=2), axis, plan.TAU, "none")[0] == "FAIL"
    found = verdicts.optimum_drift(_gate_input(), axis, plan.TAU)
    for untested in plan.UNTESTED:
        assert plan.drift_test(_gate_input(), axis, plan.TAU, untested) == (None, found["slope"], sorted(found["bounds"]))
        verdict, slope, why = plan.drift_test(_gate_input(broken=2), axis, plan.TAU, untested)
        assert verdict is None and slope is None and "interpolant" in why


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
            for lr in plan.registered([], variant, "engine", plan.PROXY)] + _anchor("gdn", -9.0)
    first = plan.arm_d_config("dense", -9.0, {pair["stepped"]["dense"][0]: plan.ARM_D_SCAN[0]}, 1)
    lost = rows + [{**first, "finished": True}]
    for call in (lambda: plan.arm_d_plan(lost, pair), lambda: analyze.arm_d_verdicts(lost)):
        with pytest.raises(ValueError, match="finished without") as error:
            call()
        assert type(error.value) is ValueError
    missing = plan.arm_d_plan(rows + [{**first, "finished": False}], pair)["missing"]
    assert missing and first["name"] not in {c["name"] for c in missing}
    assert first["name"] in {c["name"] for c in plan.arm_d_plan(rows, pair)["missing"]}


def test_report_prints_each_section_and_pending_for_those_waiting(one_variant, predicting, monkeypatch):
    """dense's Engine and SP curves in, nothing of gdn: the width and headline sections print their rows, the
    cross-architecture cost and arm (d) sections their pending runs; one SP run missing makes the first two pending
    too."""
    predicting("none")
    monkeypatch.setattr(arm_d, "inputs", lambda: {"gdn": _export(scale=2.0)})
    full = _curves("dense", "engine", _fixed(-9.0)) + _curves("dense", "sp", _fixed(-9.0))
    gap = [row for row in full if (row["arm"], row["width"], row["log2_lr"], row["seed"]) != ("sp", 512, -9.0, 2)]
    for rows, waiting in ((full, ("cost", "arm d")), (gap, ("width", "headline", "cost", "arm d"))):
        monkeypatch.setattr(plan, "finished", lambda root: rows)
        sections = dict(zip(("width", "headline", "cost", "arm d"),
                            (part.split("\n")[2:] for part in analyze.report("unused").split("\n\n"))))
        builders = {"width": analyze.width_verdicts, "headline": analyze.headline, "cost": analyze.cross_costs,
                    "arm d": analyze.arm_d_verdicts}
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
    beyond the grid: "beyond grid, consistent" for a predicted fall, FAIL for a predicted rise, no verdict for an
    untested one; a bracket stops it."""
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
    assert all(_verdicts(predicting, rows, untested)["dense", "sp"][1] is None for untested in plan.UNTESTED)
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
    keys = {(plan.SOURCE, "sp", w) for w in plan.WIDTHS[1:]} | {("gdn", "sp", w) for w in plan.WIDTHS}
    for own, shift, cost, verdict in ((-9.0, 0.01, -0.01, {"dense": "superior", "gdn": "superior"}),
                                      (-9.0, -0.005, 0.005, {"dense": "non-inferior", "gdn": "non-inferior"}),
                                      (-9.5, -0.005, 0.005, {"dense": "non-inferior", "gdn": "not shown"})):
        rows = _architectures(own, shift)
        found = analyze.headline(rows)
        assert found.keys() == keys
        for (variant, _, _), record in found.items():
            assert record["verdict"] == verdict[variant] and record["diverged"] == []
            assert record["margin"] == analyze.margin(rows, variant) == pytest.approx(1 / 64, rel=0.01)
            excess = cost + (1 / 16 if variant == "gdn" and own != -9.0 else 0.0)
            assert record["interval"] == pytest.approx([excess, excess], abs=1e-3)


def test_headline_without_a_margin_has_no_verdict(two_architectures, monkeypatch):
    rows = _architectures(-9.0, 0.01)
    monkeypatch.setattr(analyze, "margin", lambda rows, variant: None)
    found = analyze.headline(rows)
    assert {record["verdict"] for record in found.values()} == {None}
    assert all(record["interval"][1] < 0 for record in found.values())


def test_margin_is_the_tolerance_of_the_curvature_bound_at_the_proxy_anchor(engine_none):
    """Δ from the compared seeds (here the first look's) at seed 1's best ± 1 (-9.5, -9, -8.5); none where they curve
    down there (they then fail every look's gate: all of them)."""
    rows = _curves("dense", "engine", _fixed(-9.0))
    assert plan.compared(rows, "dense", "engine") == FIRST
    found = plan.losses(rows, "dense", "engine", plan.PROXY)
    table = [[found[lr, seed] for lr in (-9.5, -9.0, -8.5)] for seed in FIRST]
    delta = analyze.margin(rows, "dense")
    assert delta == verdicts.tolerance(verdicts.curvature_bound(table, verdicts.LEVEL)[1])
    assert delta == pytest.approx(0.5 * verdicts.STEP**2 / 8, rel=0.01)    # κ = 1/2
    concave = _curves("dense", "engine", _fixed(-9.0), seeds=plan.COMPARED,
                      loss=lambda width, lr, seed: (lr + 9) ** 2 / 4 * (1 if seed == 1 else -1))
    assert plan.compared(concave, "dense", "engine") == plan.COMPARED
    assert analyze.margin(concave, "dense") is None


def test_a_refused_source_has_no_headline_and_a_refused_side_no_cross_cost(two_architectures, monkeypatch):
    """dense refused: no headline (no source to transfer from); gdn refused: its pair has no cross cost. Unrefused, both
    read the same rows."""
    rows = _architectures(-9.0, 0.01)
    assert analyze.headline(rows) and analyze.cross_costs(rows).keys() == {"gdn"}
    monkeypatch.setattr(plan, "refused", lambda: {plan.SOURCE: "engine derivation issues"})
    assert analyze.headline(rows) == {} and analyze.cross_costs(rows) == {}
    monkeypatch.setattr(plan, "refused", lambda: {"gdn": "engine derivation issues"})
    assert analyze.cross_costs(rows) == {}
    assert {variant for variant, _, _ in analyze.headline(rows)} == {plan.SOURCE}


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
    cfgs = {variant: tiny(variant, depth=8) for variant in ("dense", "gdn")}
    groups = {variant: predictions._variant(cfg, cfg)[1] for variant, cfg in cfgs.items()}     # its own run
    found = predictions._pair("dense", "gdn", groups)
    assert found["only_A"] == []
    wq = [role for role in found["shared"] if "blocks.0.mixer.wq.weight" in role["A"]]
    assert wq == [{"A": [f"blocks.{i}.mixer.wq.weight" for i in range(8)],
                   "B": ["blocks.3.mixer.wq.weight", "blocks.7.mixer.wq.weight"]}]
    delta = [entry["groups"] for entry in found["only_B"] if "blocks.0.mixer.wq.weight" in entry["groups"]]
    assert delta == [[f"blocks.{i}.mixer.wq.weight" for i in (0, 1, 2, 4, 5, 6)]]


def test_architecture_part_renders_one_line_per_pair_naming_its_blockers():
    """A pair that fires and one whose A side refuses: one line each, the blockers (`arm_d.blockers`) and the run count
    and GPU-hours of `plan.arm_d_cost`."""
    pairs = {"fires": _export(scale=2.0), "refused": _export(scale=2.0, dense="engine derivation issues")}
    costs = plan.arm_d_cost(pairs)
    lines = architecture_part.render({"pairs": pairs}).split("\n")
    assert lines == [architecture_part.BEGIN, "",
                     f"- **dense → gdn**: {architecture_part.FIRES}. Runs {sum(costs['fires']['runs'].values())}, "
                     f"{costs['fires']['gpu_hours']:.1f} GPU-h before extensions.",
                     f"- **dense → gdn**: cannot fire: dense's engine arm refuses: engine derivation issues. Runs "
                     f"{sum(costs['refused']['runs'].values())}, {costs['refused']['gpu_hours']:.1f} GPU-h before "
                     "extensions.",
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
    for variant, dump in data["variants"].items():     # onsets at the run's uses per step, not the trace's
        run = predictions.proxy_config(variant)
        hard = fw.SignAction(declared(run.batch_seqs * run.seq, "hard uses")).onsets(plan.TAU).slope
        found = dump["plateau"]["width"]
        assert found["onsets"] == [pytest.approx(hard)] * 2
        assert found["off"] == sorted(found["off"]) and len(found["off"]) == found["of"] > 0
        assert found["fans"][1] < hard
        for drift in dump["drift"].values():     # no update mismatch: "none" by exponents, off the plateau here
            untested = drift["width"]["direction"] == "undetermined"
            assert untested == (not drift["width"]["update"]) and untested == (drift["width"]["interval"] is None)


def test_a_sign_stepped_arm_has_no_none_and_its_plateau_is_read_at_the_runs_shape():
    """`predictions.plateau` enumerates the stepped sign reads from the graph, not from the trace's crossovers: traced at
    one use per step (no crossover recorded, P_eff = 1) both reads (fans 32, 64) are listed and past the slope onset
    5 (pi / 2 - 1); run at 200 times the trace's tokens (T = 200, onset 5 (100 pi - 1) = 1566) both are off it. A
    "none" is "undetermined", with no slope interval, for any sign-stepped arm, on its plateau too (P_eff does not fix
    the optimum's drift); it stands for an arm with no sign read (SGD), and a "falls" is kept. Uses that are not per
    traced token are refused."""
    from tensor_engine import ADAM, SGD, derive_for
    from tensor_engine.claims import SIGN_UPDATE_COHERENCE
    from tests.test_finite_width import head
    none = {"direction": "none", "interval": ["0", "0"], "update": {}, "init": {}, "factors": {}}
    undetermined = {**none, "direction": "undetermined", "interval": None}
    d = derive_for(head(base_uses=1), ADAM)
    assert not [c for cs in d.crossovers.values() for c in cs if c.claim == SIGN_UPDATE_COHERENCE.name]
    at_trace, at_run = (predictions.plateau(d, ADAM, "width", scale, 1) for scale in (1, 200))
    assert at_trace == {"off": [], "of": 2, "fans": [32, 64], "onsets": [pytest.approx(5 * (math.pi / 2 - 1))] * 2}
    assert at_run["off"] == ["W1", "head"] and at_run["onsets"][0] == pytest.approx(5 * (100 * math.pi - 1))
    assert predictions._undetermined(none, at_trace) == predictions._undetermined(none, at_run) == undetermined
    unsigned = predictions.plateau(derive_for(head(base_uses=1), SGD), SGD, "width", 200, 1)
    assert unsigned == {"off": [], "of": 0, "fans": None, "onsets": None}
    assert predictions._undetermined(none, unsigned) == none
    falls = {**none, "direction": "falls", "interval": ["-1", "0"]}
    assert predictions._undetermined(falls, at_run) == falls
    with pytest.raises(ValueError, match="not per token"):
        predictions.plateau(derive_for(head(base_uses=2), ADAM), ADAM, "width", 1, 4)


def test_graph_model_holds_every_block_of_an_untraced_depth():
    """With depth untraced the trace unrolls every block (no stack, so no base depth); the engine's model then carries
    exactly the module's parameters."""
    cfg = tiny("gdn")
    model = architecture_part.graph_model(cfg)
    assert cfg.depth == len(plan.VARIANTS["gdn"]["mixers"]) and model.shape.base_depth == {}
    assert sorted(p.numel() for p in model.parameters()) == sorted(p.numel() for p in arms.construct(cfg).parameters())


def _match(name, ratio, exposure=1.0, relative_se=1e-3):
    """A match whose κ_g/κ_h estimate is ``ratio`` (None: undetermined) with standard error ``relative_se`` · ratio."""
    if ratio is None:
        return {"name": name, "exposure": exposure, "ratio": None, "ratio_se": None, "ratio_rounding": None,
                "ratio_why": "first-step constants refused: an L2 norm"}
    return {"name": name, "exposure": exposure, "ratio": ratio, "ratio_se": relative_se * ratio, "ratio_rounding": 0.0,
            "ratio_why": None}


def _export(exposure=1.0, scale=1.0, relative_se=1e-3, **engine_arm):
    """A synthetic arm (d) export (`arm_d`'s module doc) of the pair dense → gdn: a matched group, the two factors of a
    composed map matched to one A group, a gated, an unmatched and an undetermined one; κ ratios scaled by ``scale``,
    each with standard error ``relative_se`` · ratio."""
    def group(matches, share="1", gates=(), unmatched=None):
        return {"matches": matches, "share": share, "gates": list(gates), "unmatched": unmatched}
    groups = {"w1": group([_match("w1", scale, exposure, relative_se)]),
              "f_down": group([_match("a", 2.0 * scale, relative_se=relative_se)], share="1/2"),
              "f_up": group([_match("a", 2.0 * scale**2, relative_se=relative_se)], share="1/2"),
              "gate": group([_match("gate", 2.0)], gates=["w1"]),
              "new": group([], unmatched="no candidate"),
              "odd": group([_match("odd", None)])}
    return {"A": "dense", "B": "gdn", "replicas": 12, "engine_arm": {"dense": None, "gdn": None, **engine_arm},
            "stepped": {"dense": ["w1", "a", "gate", "odd"], "gdn": list(groups)}, "groups": groups}


def test_arm_d_conversion_follows_the_export():
    """c_B,h = s_h Σ_g c*_A,g (κ_g/κ_h)(e_h/e_g)^(1/(α̂+1)) on the converted groups, κ_g/κ_h the paired estimate; U =
    gated, unmatched and κ ratio undetermined; b at the match's optimum, an unmatched group at A's; e_h/e_g ≠ 1 refused
    without α̂."""
    pair = _export(scale=2.0)
    optima = {"w1": -8.0, "a": -9.0, "gate": -10.0, "odd": -7.0}
    assert {h: kind for h, (kind, _) in arm_d.unconverted(pair).items()} == {
        "gate": "gated", "new": "unmatched", "odd": "κ ratio undetermined"}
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


def _anchor(variant, centre, noise=0.02):
    """``variant``'s Engine fixed seeds on the proxy's registered grid, LOSS (lr − centre)² plus per-run noise: the
    curvature `plan.curvature_interval` reads."""
    return [{**plan.config(variant, "engine", plan.PROXY, lr, seed),
             plan.LOSS: (lr - centre) ** 2 + random.Random(f"{lr} {seed}").gauss(0, noise)}
            for lr in plan.registered([], variant, "engine", plan.PROXY) for seed in plan.fixed_seeds("engine")]


def _relative_se(log_error):
    """The relative se whose `arm_d.log_error` (2 SE band's lower endpoint, octaves) is ``log_error``: (1 − 2^−w) / SES."""
    return (1 - 2.0 ** -log_error) / arm_d.SES


def test_arm_d_log_error_is_the_bands_farthest_endpoint_and_replicas_scale_its_se_as_one_over_root_r():
    """The band r ± 2 SE's farthest endpoint from r in log₂ (the lower: log₂(r / (r − 2 SE)), above the upper's); the
    regression case r = 1, 2 SE = 1/6: the geometric half-width log₂(7/5)/2 = 0.243 passed τ = 1/4 while the lower
    endpoint lies 0.263 octave from the applied ratio, so it now blocks; the plug-in count R at which the se scaled by
    √(12/R) fits τ, R − 1 not; a band reaching 0 is infinitely far."""
    match = _match("w1", 3.0, relative_se=0.05)
    assert arm_d.log_error(match) == pytest.approx(math.log2(1 / 0.9)) and math.log2(1 / 0.9) > math.log2(1.1)
    case = _match("w1", 1.0, relative_se=1 / 12)
    assert math.log2(7 / 5) / 2 < 0.25 < arm_d.log_error(case) == pytest.approx(math.log2(6 / 5))
    assert not arm_d.tolerance({"stepped": {"gdn": ["w1"]}, "B": "gdn", "replicas": 12, "groups": {
        "w1": {"matches": [case], "share": "1", "gates": [], "unmatched": None}}}, 0.25)["w1"]["within"]
    tau = 0.05
    needed = arm_d.replicas(match, 12, tau)
    def width(n):
        return arm_d.log_error({**match, "ratio_se": match["ratio_se"] * math.sqrt(12 / n)})
    assert width(needed) <= tau < width(needed - 1)
    assert arm_d.log_error(_match("w1", 3.0, relative_se=0.5)) == math.inf


def test_arm_d_plans_replicas_by_its_neediest_match_and_none_under_a_rounding_floor():
    """A group's replica count is the most any of its matches needs; a match whose estimated rounding alone exceeds
    the band's room (r (1 - 2^-tau)) gives no finite count, whatever the other matches need."""
    tight, loose = _match("w1", 3.0, relative_se=0.05), _match("w2", 3.0, relative_se=0.02)
    floored = {**_match("w3", 3.0, relative_se=0.001), "ratio_rounding": 3.0 * (1 - 2.0 ** -0.05)}
    assert arm_d.replicas(floored, 12, 0.05) == math.inf
    pair = {"stepped": {"gdn": ["w1"]}, "B": "gdn", "replicas": 12,
            "groups": {"w1": {"matches": [loose, tight], "share": "1", "gates": [], "unmatched": None}}}
    assert arm_d.tolerance(pair, 0.05)["w1"]["replicas"] == arm_d.replicas(tight, 12, 0.05)
    pair["groups"]["w1"]["matches"].append(floored)
    assert arm_d.tolerance(pair, 0.05)["w1"]["replicas"] == math.inf


def test_arm_d_blockers_from_the_runs_shrink_tau_by_the_curvatures_bounds():
    """τ = (h/2)√(κ_lcb/κ_ucb) from B's fixed seeds (the t interval of their second differences, recomputed here); a
    pair the export's upper limit passes is blocked at it, named as an estimate; no positive κ_lcb blocks with no
    budget."""
    pair = _export(scale=2.0, relative_se=_relative_se(arm_d.RADIUS * 0.97))
    rows = [{**plan.config(variant, "engine", plan.PROXY, lr, 1), plan.LOSS: (lr + 9) ** 2}
            for variant in ("dense", "gdn") for lr in plan.registered([], variant, "engine", plan.PROXY)]
    rows += _anchor("gdn", -9.0)
    found = plan.losses(rows, "gdn", "engine", plan.PROXY)
    draws = [(found[-9.5, s] - 2 * found[-9.0, s] + found[-8.5, s]) / verdicts.STEP**2
             for s in plan.fixed_seeds("engine")]
    spread = stats.t.isf(verdicts.LEVEL, len(draws) - 1) * np.std(draws, ddof=1) / math.sqrt(len(draws))
    lcb, ucb = np.mean(draws) - spread, np.mean(draws) + spread
    assert plan.curvature_interval(rows, "gdn") == pytest.approx((lcb, ucb))
    assert arm_d.blockers(pair, 3) == []
    blocked, tau = plan.arm_d_blockers(rows, pair)
    assert tau == pytest.approx(verdicts.STEP / 2 * math.sqrt(lcb / ucb)) and tau < arm_d.RADIUS
    assert len(blocked) == 1 and blocked[0].startswith(
        f"κ ratio estimate wider than the loss budget: τ = {tau:.3g} octave at 12 replicas (estimated, not certified: ")
    assert plan.arm_d_blockers(rows, _export(scale=2.0)) == ([], tau)
    flat = [{**row, plan.LOSS: 1.0} if row["seed"] != 1 else row for row in rows]
    assert plan.arm_d_blockers(flat, pair) == (
        ["no loss budget: gdn's Engine curvature has no positive lower bound at the proxy"], None)


def _worst_regret(tau, curvatures, budget):
    """The largest Σ k_h y_h²/2 − budget over the log box |y_h| ≤ ``tau`` octaves (a convex form, so a corner) and over
    the curvature allocations given (each summing to κ)."""
    corners = np.array(np.meshgrid(*[[-tau, tau]] * curvatures.shape[1])).reshape(curvatures.shape[1], -1)
    return float(np.max(curvatures @ corners**2 / 2)) - budget


def test_arm_d_radius_is_the_largest_log_box_inside_the_regret_budget():
    """τ against a numerical solve of the quadratic-in-log regret region: Δ = κh²/8 (`verdicts.tolerance`) with the
    three groups' curvatures any split of κ (the vertices and random splits), so τ = h/2 whatever κ; a box just wider
    breaks the budget."""
    kappa = 3.7
    budget = verdicts.tolerance(kappa)
    splits = np.vstack([np.eye(3), np.random.default_rng(3).dirichlet(np.ones(3), size=50)]) * kappa
    solved = optimize.brentq(lambda t: _worst_regret(t, splits, budget), 1e-6, 2.0, xtol=1e-14)
    assert arm_d.radius(budget, kappa) == pytest.approx(solved, rel=1e-9)
    assert arm_d.RADIUS == pytest.approx(solved, rel=1e-9) == verdicts.STEP / 2    # κ cancels
    assert _worst_regret(solved * (1 + 1e-6), splits, budget) > 0
    with pytest.raises(ValueError, match="no radius"):
        arm_d.radius(0.0, 1.0)


def test_arm_d_tolerance_passes_inside_tau_and_blocks_outside_naming_the_replica_count():
    """A converted ratio passes iff its estimated band's farthest endpoint from r is within τ: just inside passes, just outside
    blocks with `arm_d.replicas`' count; a smaller τ blocks what the export's upper limit passes; a blocked tolerance
    is reported beside a refused α̂."""
    inside = _export(scale=2.0, relative_se=_relative_se(arm_d.RADIUS * (1 - 1e-9)))
    assert all(found["within"] for found in arm_d.tolerance(inside).values())
    assert arm_d.blockers(inside, 3) == []
    tau = arm_d.RADIUS * 0.9
    assert arm_d.blockers(inside, 3, tau=tau)[0].startswith(f"κ ratio estimate wider than the loss budget: τ = {tau:.3g}")
    outside = _export(scale=2.0, relative_se=_relative_se(arm_d.RADIUS * (1 + 1e-6)))
    found = arm_d.tolerance(outside)
    assert sorted(found) == ["f_down", "f_up", "w1"] and not any(g["within"] for g in found.values())
    (blocked,) = arm_d.blockers(outside, 3)
    assert blocked.startswith(f"κ ratio estimate wider than the loss budget: τ = {arm_d.RADIUS:.3g} octave (the "
                              "export's upper limit) at 12 replicas (estimated, not certified: ")
    needed = arm_d.replicas(outside["groups"]["w1"]["matches"][0], 12, arm_d.RADIUS)
    assert found["w1"]["replicas"] == needed == 13
    assert f"w1 off by up to {found['w1']['log_error']:.3g} octave, ~{needed} replicas would fit it (plug-in)" in blocked
    routed = _export(exposure=0.25, scale=2.0, relative_se=0.3)
    reasons = arm_d.blockers(routed, 3)
    assert len(reasons) == 2 and reasons[0].startswith("κ ratio estimate wider") and "needs α̂" in reasons[1]


def test_arm_d_power_is_the_paired_t_tests_rejection_rate():
    """`arm_d.power` against the stated model drawn: per seed d0 − b ~ N(−κ max m²/2, 2σ²) (Σ_C k_h ≤ κ, all on the
    farthest moved group), σ = r κ h², the one-sided t test at `verdicts.LEVEL` with seeds − 1 df; within the
    binomial band."""
    pair, seeds, r, draws = _export(scale=2.0), 3, 5.0, 20000
    expected = arm_d.power(pair, seeds, r=r)
    assert 0.2 < expected < 0.8
    gain = max(m * m for m in arm_d.moves(pair).values()) / 2
    sigma = r * verdicts.STEP**2
    d = np.random.default_rng(5).normal(-gain, math.sqrt(2) * sigma, size=(draws, seeds))
    t = d.mean(axis=1) / (d.std(axis=1, ddof=1) / math.sqrt(seeds))
    rate = float(np.mean(t < -stats.t.isf(verdicts.LEVEL, seeds - 1)))
    assert abs(rate - expected) <= bands.proportion(draws, expected), (rate, expected)


def test_arm_d_blockers_name_a_refusal_a_vacuous_pair_and_let_a_detectable_one_fire():
    assert arm_d.blockers(_export(scale=2.0), 3) == []
    vacuous = arm_d.blockers(_export(scale=1.01), 3)
    assert len(vacuous) == 1 and vacuous[0].startswith("vacuous: ")
    assert arm_d.blockers(_export(scale=2.0, dense="engine derivation issues"), 3) == [
        "dense's engine arm refuses: engine derivation issues"]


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
    blocked = {**pair, "engine_arm": {"dense": "refused", "gdn": None}}
    monkeypatch.setattr(arm_d, "inputs", lambda: {"gdn": pair, "decay": blocked})
    centre = -9.0
    truth = {"dense": {"w1": -9.3, "a": -8.6, "gate": -9.0, "odd": -9.4}}
    truth["gdn"] = {"gate": -8.7, "new": -9.2, "odd": -9.1, **arm_d.conversion(pair, truth["dense"])}

    def loss(c):
        variant = plan.variant_of(c)
        lrs = {g: c["log2_lr"] + c["group_lr"].get(g, 0.0) for g in truth[variant]}
        return 3.0 + 0.01 * c["seed"] + sum((lrs[g] - x) ** 2 for g, x in truth[variant].items())

    rows = [{**plan.config(variant, "engine", plan.PROXY, lr, 1), plan.LOSS: (lr - centre) ** 2} for variant in truth
            for lr in plan.registered([], variant, "engine", plan.PROXY)]    # phase P's seed 1: the proxy optima
    rows += _anchor("gdn", centre)    # B's curvature bounds: the tolerance's τ
    rounds = 0
    while configs := plan.phase_configs("D", rows)[0]:
        rows += [{**c, plan.LOSS: loss(c)} for c in configs]
        rounds += 1
    # each scan step waits for the one before (f_up's optimum lies beyond the scan: one extension), then B's runs; d1's
    # best is d0's base lr here, so its seeds are d0's runs
    assert rounds == len(pair["stepped"]["gdn"]) + 1 + 1
    assert plan.arm_d_plan(rows, pair)["runs"]["d1"] == plan.arm_d_plan(rows, pair)["runs"]["d0"]
    _, notes = plan.phase_configs("D", rows)
    assert notes == ["arm (d) decay: cannot fire, no runs (dense's engine arm refuses: refused)"]
    planned = plan.arm_d_plan(rows, pair)
    assert planned["optima"] == pytest.approx(truth["gdn"])
    found = analyze.arm_d_verdicts(rows)["gdn"]
    for key in ("I_b", "D - S"):
        assert found[key][0] == pytest.approx(0.0, abs=1e-12), key
    assert found["signature"] == pytest.approx(dict.fromkeys(arm_d.conversion(pair, truth["dense"]), 0.0), abs=1e-12)


def test_arm_d_cost_counts_the_runs_and_waits_for_each_scan_step(monkeypatch):
    pair = _export()
    hours = {variant: sweep.config_gpu_hours(plan.config(variant, "engine", plan.PROXY, 0.0, 1))
             for variant in ("dense", "gdn")}
    cost = plan.arm_d_cost({"gdn": pair})["gdn"]
    assert cost["runs"] == {"dense": 5 * 4, "gdn": 5 * 6 + (6 + 4) * 3 + plan.ARM_D_GRID}
    assert cost["gpu_hours"] == pytest.approx(sum(runs * hours[variant] for variant, runs in cost["runs"].items()))
    monkeypatch.setattr(plan, "ARM_D_GPUS", 10**6)    # no queueing: the slower variant's run time per sequential step
    assert plan.arm_d_cost({"gdn": pair})["gdn"]["wall_hours"] == pytest.approx((6 + 2) * max(hours.values()))


@pytest.mark.parametrize("name", list(plan.PAIRS))
def test_every_hybrid_pair_is_held_back_by_its_stale_export(name):
    """The frozen export holds arm (d) back on each dense → hybrid pair: both engine arms run, but it predates
    `tp.kappa.estimate`, so no paired ratio is estimated, no group converts and phase D notes the pair with no runs."""
    pair = arm_d.inputs()[name]
    assert (pair["A"], pair["B"]) == plan.PAIRS[name] and pair["engine_arm"] == dict.fromkeys(plan.PAIRS[name])
    (route,) = {m["ratio_why"] for group in pair["groups"].values() for m in group["matches"]}
    assert "predates `tp.kappa.estimate`" in route
    assert {detail for kind, detail in arm_d.unconverted(pair).values() if kind == "κ ratio undetermined"} == {route}
    assert arm_d.conversion(pair, dict.fromkeys(pair["stepped"][pair["A"]], -9.0)) == {}
    blocked = arm_d.blockers(pair, len(plan.ARM_D_SEEDS))
    assert len(blocked) == 1 and blocked[0].startswith("no group is converted") and route in blocked[0]
    configs, notes = plan.phase_configs("D", [])
    assert configs == [] and f"arm (d) {name}: cannot fire, no runs ({blocked[0]})" in notes


@pytest.mark.slow
def test_arm_d_inputs_are_current():
    """arm_d_inputs.json and PROTOCOL.md's arm (d) block equal a regeneration (every variant's proxy trace). Listed
    (`tests/known_misses.py`): not run, as its regeneration does not fit a test machine."""
    if "regeneration" in listed("arm d inputs"):
        pytest.xfail("listed in tests/known_misses.py ('arm d inputs'): owned by pool task eba33f6e")
    assert architecture_part.stale() == [], "stale: python -m experiments.demos.architecture_part --write"


def test_an_undetermined_cell_is_reported_without_a_test():
    """The registered Engine cell is "undetermined" (`predictions.plateau`): its gate reports no verdict, so it stops
    at the first look, and the slope and bounds `verdicts.optimum_drift` gives the same curves, descriptively."""
    rows = _curves("dense", "engine", _fixed(-9.0))
    assert plan.expected_drift("dense", "engine") == "undetermined"
    levels = plan.look_levels(plan.LOOKS[0])
    verdict, slope, bounds, tested = plan.width_gate(rows, "dense", "engine", FIRST, levels)
    assert verdict is None and not tested and plan.compared(rows, "dense", "engine") == FIRST
    curves = [plan.gate_curve(rows, "dense", "engine", width, FIRST) for width in plan.WIDTHS]
    found = verdicts.optimum_drift(curves, [math.log2(width) for width in plan.WIDTHS], plan.TAU, levels)
    assert slope == found["slope"] is not None and bounds == sorted(found["bounds"])
