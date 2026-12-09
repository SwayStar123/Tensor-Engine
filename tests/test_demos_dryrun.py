"""The demos' variants on CPU at tiny sizes (experiments/demos/PROTOCOL.md): every variant traces through the frontend's
graph check, derives without unresolved issues, builds every arm's groups with its training executors checked against
the traced paths, and takes two AdamW steps; the plan's phases and the analysis follow the finished runs."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from experiments import verdicts
from experiments.demos import analyze, plan, predictions
from experiments.demos.vast import run
from experiments.models import llama
from experiments.release import arms, sweep
from experiments.release.config import RunConfig
from tensor_engine import finite_width as fw
from tensor_engine.effective_positions import declared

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


def delta(mixer, arm="engine"):
    """`tiny` dense with a ``mixer`` (gdn or kda) delta layer before its attention layer: the release Llama's fast delta
    executor (`llama.chunked_delta_rule`; no run trains it since the hybrids were dropped, todo R1)."""
    return replace(tiny("dense", arm), mixers=(mixer, "attention"), depth=2)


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




@pytest.mark.parametrize("mixer", ["gdn", "kda"])
def test_the_fast_executor_check_fires_on_a_perturbed_executor(mixer, monkeypatch):
    """Negative control: a fast path off by 1% of v is refused (a change the delta mixers' output norm, which cancels
    any per-head scale, keeps)."""
    model = arms.construct(delta(mixer))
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
    assert found.keys() == {("dense", "sp", w) for w in plan.WIDTHS[1:]}
    verdict = _verdicts(predicting, rows, "none")["dense", "engine"][1]
    assert verdict == ("FAIL" if undetermined == "beyond" else "undetermined")    # fixed optimum vs beyond; diverged


def test_headline_wraps_mups_verdict_as_descriptive_and_leaves_sps(monkeypatch):
    """Both baselines 0.01 worse than the Engine on dense: SP's verdict is bare, μP's "descriptive (<verdict>)"."""
    rows = []
    for arm, shift in (("engine", 0.0), ("sp", 0.01), ("mup", 0.01)):
        rows += _curves("dense", arm, _fixed(-9.0), shift=shift)
    found = analyze.headline(rows)
    assert found.keys() == {("dense", arm, w) for arm in ("sp", "mup") for w in plan.WIDTHS[1:]}
    for width in plan.WIDTHS[1:]:
        assert found["dense", "sp", width]["verdict"] == "superior"
        assert found["dense", "mup", width]["verdict"] == "descriptive (superior)"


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
    monkeypatch.setattr(plan, "ARMS", ("engine", "sp"))


@pytest.fixture
def predicting(tmp_path, monkeypatch):
    """Registers dense SP's predicted width drift ``direction`` (the Engine's "none"; SP's "none" until set): a
    predictions.json `plan` reads."""
    path = tmp_path / "predictions.json"
    monkeypatch.setattr(plan, "PREDICTIONS", path)

    def write(direction):
        drift = {arm: {"width": {"direction": d}} for arm, d in (("engine", "none"), ("sp", direction))}
        path.write_text(json.dumps({"variants": {"dense": {"drift": drift}}}), encoding="utf-8")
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


def test_report_prints_each_section_and_pending_for_those_waiting(one_variant, predicting, monkeypatch):
    """dense's Engine and SP curves in: the width and headline sections print their rows; one SP run missing makes
    both pending."""
    predicting("none")
    full = _curves("dense", "engine", _fixed(-9.0)) + _curves("dense", "sp", _fixed(-9.0))
    gap = [row for row in full if (row["arm"], row["width"], row["log2_lr"], row["seed"]) != ("sp", 512, -9.0, 2)]
    for rows, waiting in ((full, ()), (gap, ("width", "headline"))):
        monkeypatch.setattr(plan, "finished", lambda root: rows)
        sections = dict(zip(("width", "headline"),
                            (part.split("\n")[2:] for part in analyze.report("unused").split("\n\n"))))
        builders = {"width": analyze.width_verdicts, "headline": analyze.headline}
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


def test_headline_reads_the_engine_zero_shot_from_its_own_proxy_against_the_tuned_baseline(one_variant):
    """Engine at its proxy optimum minus SP at seed 1's best at each width above the proxy, noiseless, Δ = κh²/8 = 1/64:
    SP 0.01 worse is "superior"; 0.005 better "non-inferior"; with the Engine's optimum drifting half an octave per
    doubling, its proxy optimum costs (k/2)²/4 more k doublings up, "not shown"."""
    for slope, shift, verdict in ((0.0, 0.01, "superior"), (0.0, -0.005, "non-inferior"), (0.5, -0.005, "not shown")):
        rows = (_curves("dense", "engine", _drifting(slope), noise=0.0)
                + _curves("dense", "sp", _fixed(-9.0), noise=0.0, shift=shift))
        found = analyze.headline(rows)
        assert found.keys() == {("dense", "sp", w) for w in plan.WIDTHS[1:]}
        for (_, _, width), record in found.items():
            assert record["verdict"] == verdict and record["diverged"] == []
            assert record["margin"] == analyze.margin(rows, "dense") == pytest.approx(1 / 64, rel=1e-12)
            excess = (slope * math.log2(width / plan.PROXY)) ** 2 / 4 - shift
            assert record["interval"] == pytest.approx([excess, excess], rel=1e-12)


def test_headline_tunes_the_baseline_on_seed_one_not_on_the_seeds_it_compares(one_variant):
    """SP's seed 1 has its optimum at -9, its compared seeds at -8.5: the headline reads SP at seed 1's -9 (the
    Engine there is 1/16 better), not at the compared seeds' own best (where the two would tie)."""
    def sp(width, lr, seed):
        return (lr - (-9.0 if seed == 1 else -8.5)) ** 2 / 4 + 3
    rows = _curves("dense", "engine", _fixed(-9.0), noise=0.0) + _curves("dense", "sp", _fixed(-9.0), loss=sp)
    for record in analyze.headline(rows).values():
        assert record["interval"] == pytest.approx([-1 / 16, -1 / 16], rel=1e-12) and record["verdict"] == "superior"


def test_headline_drops_a_seed_only_the_baseline_diverged_at_and_fails_on_an_engine_divergence(one_variant):
    """Conditional on both finishing: SP diverged at seed 2 is dropped and counted, the interval reads the 7 other
    pairs and the Engine's divergence bound is 1 − 0.05^(1/8); an Engine divergence at seed 3 fails the verdict, with
    no interval and no bound."""
    def diverging(arm_seed, shift=0.0):
        def loss(width, lr, seed):
            return math.inf if width > plan.PROXY and seed == arm_seed else (lr + 9) ** 2 / 4 + 3 + shift
        return loss
    rows = (_curves("dense", "engine", _fixed(-9.0), noise=0.0)
            + _curves("dense", "sp", _fixed(-9.0), loss=diverging(2, 0.01)))
    for record in analyze.headline(rows).values():
        assert record["dropped"] == [2] and record["diverged"] == [] and record["verdict"] == "superior"
        assert record["interval"] == pytest.approx([-0.01, -0.01], rel=1e-12)
        assert record["divergence_bound"] == 1 - 0.05 ** (1 / 8)
    rows = _curves("dense", "engine", _fixed(-9.0), loss=diverging(3)) + _curves("dense", "sp", _fixed(-9.0), noise=0.0)
    for record in analyze.headline(rows).values():
        assert record["diverged"] == [3] and record["interval"] is None and record["divergence_bound"] is None
        assert record["verdict"] == "not shown"


def test_headline_without_a_margin_has_no_verdict(one_variant, monkeypatch):
    rows = _curves("dense", "engine", _fixed(-9.0)) + _curves("dense", "sp", _fixed(-9.0), shift=0.01)
    monkeypatch.setattr(analyze, "margin", lambda rows, variant: None)
    found = analyze.headline(rows)
    assert {record["verdict"] for record in found.values()} == {None}
    assert all(record["interval"][1] < 0 for record in found.values())


def test_an_engine_divergence_fails_the_headline_without_a_margin_too(one_variant, monkeypatch):
    """No Δ leaves a finished comparison without a verdict, but a recorded Engine divergence still fails it."""
    def engine(width, lr, seed):
        return math.inf if width > plan.PROXY and seed == 3 else (lr + 9) ** 2 / 4 + 3
    rows = _curves("dense", "engine", _fixed(-9.0), loss=engine) + _curves("dense", "sp", _fixed(-9.0), noise=0.0)
    monkeypatch.setattr(analyze, "margin", lambda rows, variant: None)
    for record in analyze.headline(rows).values():
        assert record["diverged"] == [3] and record["verdict"] == "not shown"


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


def test_a_refused_variant_has_no_runs_and_is_noted(monkeypatch):
    rows = _rows(-9.0)
    monkeypatch.setattr(plan, "refused", lambda: {"dense": "engine derivation issues: [...]"})
    note = "dense: refused by the engine, no runs (engine derivation issues: [...])"
    assert plan.phase_configs("smoke", []) == ([], [note]) and plan.phase_configs("W1", rows) == ([], [note])
    assert plan.cells() == [] and plan.planned() == []


def test_mup_is_sp_at_the_proxy():
    """μP at its base width is SP (every init std and lr per unit base lr), so the plan runs it once."""
    cfg = tiny("dense", "mup")
    assert cfg.width == cfg.mup_base_width
    assert arms._ordinary_coefficients(cfg) == arms._ordinary_coefficients(replace(cfg, arm="sp"))
    assert plan.config("dense", "mup", plan.PROXY, -9.0, 2) == plan.config("dense", "sp", plan.PROXY, -9.0, 2)
    assert plan.config("dense", "mup", plan.WIDTHS[1], -9.0, 2)["arm"] == "mup"


@pytest.mark.parametrize("mixer", ["gdn", "kda"])
def test_the_decay_bias_is_its_constant_after_initialize_in_every_arm_and_width(mixer):
    for arm in plan.ARMS:
        for width in (32, 64):
            model, _, _ = arms.build(replace(delta(mixer, arm), width=width))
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
    model = arms.construct(delta("gdn"))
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
def test_registered_predictions_are_current_and_no_variant_is_refused():
    """PROTOCOL.md's generated block and predictions.json equal the engine's current derivations (at TRACE_SEQ); every
    variant derives."""
    data = predictions.generate()
    stale = [path.name for path, text in predictions.outputs(data).items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert stale == [], f"stale {stale}: python -m experiments.demos.predictions --write"
    assert data["variants"].keys() == plan.VARIANTS.keys()
    assert not [variant for variant, dump in data["variants"].items() if "refused" in dump]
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
