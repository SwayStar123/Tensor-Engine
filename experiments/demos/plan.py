"""The demos' plan (PROTOCOL.md): variants, pairs, and every phase's runs as release `RunConfig`s, their job lists and
their cost.

    python -m experiments.demos.plan jobs PHASE --root ROOT      # ROOT/configs/*.json and ROOT/jobs/PHASE.txt
    python -m experiments.demos.plan cost                         # the planned GPU-hours and $ (PROTOCOL "Compute")
    python -m experiments.demos.plan mfu --root ROOT              # the smoke runs' measured MFU against the assumed
    python -m experiments.demos.plan checkpoint --root ROOT       # stage 1's go / no-go per pair; exit 1 on a no-go

A phase's runs follow from the finished runs under ROOT (`finished`); a run already finished is not listed again. A
variant the registered predictions (predictions.json) mark refused has no runs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from fractions import Fraction
from functools import cache
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.demos import arm_d
from experiments.release import analyze, sweep
from experiments.release.config import RunConfig

HYBRID = 3    # delta-rule layers per attention layer in each group of HYBRID + 1 (the attention layer last)
VARIANTS = {    # each architecture's layer pattern (`llama.layer_mixers`), QK-norm on in every attention layer
    "dense": {"mixers": ("attention",)},
    "gdn": {"mixers": ("gdn",) * HYBRID + ("attention",)},
    "kda": {"mixers": ("kda",) * HYBRID + ("attention",)},
}
SOURCE = "dense"    # the architecture whose proxy base constants every architecture receives zero-shot
# (A, B): dense → each hybrid; GDN → KDA, whose hybrids differ only in the decay gate
PAIRS = {**{variant: (SOURCE, variant) for variant in VARIANTS if variant != SOURCE}, "gdn_kda": ("gdn", "kda")}
ARMS = ("engine", "sp", "mup")
WIDTHS = (256, 512, 1024, 2048)
PROXY = WIDTHS[0]
DEPTH = 4                              # fixed and untraced: its constants are in the tuned base lr
TOKENS = 2**27                         # every run's training tokens, at batch 256 x 1024 (512 steps)
POINTS = {"proxy": 9, "width": 7}      # half-octave lr grid points
EXTENSION_ROUNDS = 3                   # at most 3 two-point extensions beyond an edge optimum (Px, Wx), then BeyondGrid
PROXY_SEEDS = (1, 2, 3)                # P's seeds (seeds 2-3 are W2's, run early)
LOOKS = (8, 16, 24, 40)                # gate 2.1's group-sequential looks, in compared seeds (Engine, SP)
SPENDING = tuple(Fraction(k, 20) for k in (1, 3, 6, 10))    # each look's share of the level: a weighted Bonferroni
COMPARED_SEEDS = LOOKS[-1]
MUP_SEEDS = 3                          # μP's compared seeds: descriptive, not gated
GATED = ("engine", "sp")
COMPARED = tuple(range(2, COMPARED_SEEDS + 2))    # seeds 2..41 on seed 1's finite block
EMA_HALFLIFE = 32                      # the evaluated weights' EMA half-life in steps (1/16 of every run's 512)
LOSS = "ema_val_loss"                  # the loss every verdict reads: the EMA weights' on the fixed val windows
ARM_D_SEEDS = (2, 3, 4)                # arm (d)'s repeats (PROTOCOL "Arm (d)")
ARM_D_SCAN = (-2, -1, 0, 1, 2)         # arm (d)'s per-group scan: log2 multipliers of a group's lr
ARM_D_GRID = 7                         # d1's half-octave grid points
ARM_D_GPUS = 8                         # the instance's GPUs, for arm (d)'s wall-clock (`arm_d_cost`)
TAU = verdicts.drift_tolerance(math.log2(WIDTHS[-1] / PROXY))    # ±τ octaves per doubling over the 3 doublings
SMOKE_STEPS = 40
PHASES = ("smoke", "P", "Px", "W1", "Wx", "W2", "X", "D")
EXTENDING = ("Px", "Wx", "W2", "D")    # phases relisted round by round until they list nothing new (`vast.run`)
CONTINGENCY = sweep.PROTOCOL["contingency"]
USD_PER_GPU_HOUR = (2.0, 1.5)
PREDICTIONS = Path(__file__).with_name("predictions.json")


class Diverged(ValueError):
    """Every seed-1 run of a grid diverged: the cell is undetermined (a result, not an error)."""


class BeyondGrid(ValueError):
    """Seed 1's best is still an edge of its curve after EXTENSION_ROUNDS extensions: the optimum lies beyond it, on
    ``side`` ("below" or "above") at ``width`` (a result, not an error)."""

    def __init__(self, what, side, width=None):
        super().__init__(f"{what}: the optimum lies {side} the extended grid")
        self.side, self.width = side, width


def registered_predictions():
    """predictions.json, parsed once per content (shared: callers do not mutate it)."""
    return _parsed(PREDICTIONS.read_bytes())


@cache
def _parsed(content):
    return json.loads(content)


def refused():
    """{variant: why} of the variants the registered predictions mark refused (the engine cannot derive them)."""
    variants = registered_predictions()["variants"]
    return {variant: dump["refused"] for variant, dump in variants.items() if "refused" in dump}


def run_arm(arm, width):
    """The arm whose runs ``arm`` reads at ``width``: μP at its base width (the proxy) is SP, run for run (TP5 Table 3's
    width ratios are all 1; `test_mup_is_sp_at_the_proxy`)."""
    return "sp" if (arm, width) == ("mup", PROXY) else arm


def best(values, what):
    """The index of the least of ``values``; `Diverged` when none is finite."""
    if not any(math.isfinite(value) for value in values):
        raise Diverged(f"{what}: every run diverged")
    return min(range(len(values)), key=values.__getitem__)


def config(variant, arm, width, log2_lr, seed):
    """One run of ``variant``'s ``arm`` (`run_arm`): the release's W-stage Llama run (`sweep.base_config`, one GPU) at
    DEPTH and TOKENS, the variant's layer pattern, μP's base width the proxy's. Its micro-batch is the release's memory
    model's (attention Llama, 80 GiB), halved for a pattern with delta mixers, whose activations it does not model
    (assumed; the smoke phase measures the peak)."""
    arm = run_arm(arm, width)
    c = sweep.base_config("small", "W", "llama", arm, width, DEPTH, log2_lr, seed, nodes=1, tokens=TOKENS)
    shape = VARIANTS[variant]
    c.update(shape, mup_base_width=PROXY, ema_halflife=EMA_HALFLIFE,
             name=f"{variant}-{arm}-d{width}-lr{log2_lr:g}-s{seed}")
    c["trace_axes"] = {"width": c["trace_axes"]["width"]}    # depth fixed at DEPTH, untraced (PROTOCOL "Model")
    if set(shape["mixers"]) != {"attention"}:
        c["micro_seqs"] = max(1, c["micro_seqs"] // 2)
    return c


def smoke(variant):
    """SMOKE_STEPS steps of the variant's engine arm at the largest width: throughput (MFU) and peak memory."""
    c = config(variant, "engine", WIDTHS[-1], sweep.PROTOCOL["centres"]["llama"]["engine"], 1)
    tokens = SMOKE_STEPS * c["batch_seqs"] * c["seq"]
    c.update(stage="smoke", name="smoke-" + c["name"], tokens=tokens, eval_every=0, final_eval_tokens=2**20,
             reference={"batch_seqs": c["batch_seqs"], "tokens": tokens})
    return c


def variant_of(row):
    found = [name for name, shape in VARIANTS.items() if tuple(row["mixers"]) == shape["mixers"]]
    if not found:
        raise ValueError(f"{row['name']} is none of the demos' variants")
    return found[0]


def finished(root):
    """The final records of the finished runs under ``root``."""
    return sweep._results(Path(root) / "runs")


def loss(row):
    """The run's LOSS, inf where it diverged: the one reader every verdict uses; ValueError for a finished run without
    its LOSS (never read as a divergence)."""
    if row.get("finished") and row.get(LOSS) is None:
        raise ValueError(f"{row['name']} finished without its {LOSS}")
    return analyze.measured_loss(row, LOSS)


_INDEX = [(), {}]    # the records last indexed (held, so their identities stay theirs), {(variant, arm, width): {...}}


def _curves_of(rows):
    """``rows``' W runs by curve (`loss`); the index of the records last read, rebuilt when the records differ (by
    identity: a finished run's record is never edited)."""
    held = _INDEX[0]
    if len(held) != len(rows) or any(a is not b for a, b in zip(held, rows)):
        index = {}
        for row in rows:
            if row["stage"] == "W":
                index.setdefault((variant_of(row), row["arm"], row["width"]), {})[row["log2_lr"], row["seed"]] = loss(row)
        _INDEX[:] = [tuple(rows), index]
    return _INDEX[1]


def losses(rows, variant, arm, width):
    """{(log2 lr, seed): its `loss`} of a curve's grid runs."""
    return dict(_curves_of(rows).get((variant, run_arm(arm, width), width), {}))


def registered(rows, variant, arm, width):
    """A curve's registered grid: POINTS["proxy"] around the arm's release centre at the proxy; elsewhere
    POINTS["width"] around the proxy optimum, its zero-shot transfer."""
    if width == PROXY:
        return sweep.half_grid(sweep.PROTOCOL["centres"]["llama"][run_arm(arm, width)], POINTS["proxy"])
    return sweep.half_grid(proxy_optimum(rows, variant, arm), POINTS["width"])


def seed_one(rows, variant, arm, width):
    """(seed 1's {lr: loss}, the registered grid); `verdicts.Pending` until the registered grid is in."""
    found = {lr: loss for (lr, seed), loss in losses(rows, variant, arm, width).items() if seed == 1}
    grid = registered(rows, variant, arm, width)
    if missing := [lr for lr in grid if lr not in found]:
        raise verdicts.Pending(f"{variant} {arm} d{width}: seed 1 lacks log2 lrs {missing}", missing)
    return found, grid


def _extended(rows, variant, arm, width):
    """(seed 1's lrs, its losses, the next extension's lrs it lacks): the registered grid, then while seed 1's best is
    an edge of the curve so far, two lrs beyond that edge, at most EXTENSION_ROUNDS times; `BeyondGrid` when the best is
    still an edge after them."""
    found, grid = seed_one(rows, variant, arm, width)
    what, lrs = f"{variant} {arm} d{width} seed 1", grid
    while True:
        values = [found[lr] for lr in lrs]
        lowest = lrs[best(values, what)]
        beyond = [lrs[0] - 1, lrs[0] - 0.5] if lowest == lrs[0] else [lrs[-1] + 0.5, lrs[-1] + 1] if lowest == lrs[-1] else []
        if not beyond:
            return lrs, values, []
        if len(lrs) == len(grid) + 2 * EXTENSION_ROUNDS:
            raise BeyondGrid(what, "below" if lowest == lrs[0] else "above", width)
        if missing := [lr for lr in beyond if lr not in found]:
            return lrs, values, missing
        lrs = sorted([*lrs, *beyond])


def extension(rows, variant, arm, width):
    """The next two lrs beyond seed 1's curve where its best is an edge (else none)."""
    return _extended(rows, variant, arm, width)[2]


def curve(rows, variant, arm, width):
    """Seed 1's lrs (registered and extensions) and losses; Pending while an extension it needs is absent."""
    lrs, values, missing = _extended(rows, variant, arm, width)
    if missing:
        raise verdicts.Pending(f"{variant} {arm} d{width}: seed 1 lacks its extension {missing}", missing)
    return lrs, values


def proxy_optimum(rows, variant, arm):
    """Seed 1's best lr at the proxy, its extension included: the base constant every width receives zero-shot."""
    lrs, values = curve(rows, variant, arm, PROXY)
    return lrs[best(values, f"{variant} {arm} proxy seed 1")]


def block(rows, variant, arm, width):
    """Seed 1's finite block around its best point (`sweep.finite_block`): the lrs the compared seeds run."""
    return sweep.finite_block(*curve(rows, variant, arm, width))


def gate_curve(rows, variant, arm, width, seeds):
    """Gate 2.1's input at one width (as `collect._seed_curves`): seed 1's finite block and ``seeds``' losses there, a
    diverged run's inf a missing value; `verdicts.Pending` while a run is absent, `Diverged` where every seed-1 run
    diverged."""
    lrs = block(rows, variant, arm, width)
    found = losses(rows, variant, arm, width)
    if missing := [(lr, seed) for seed in seeds for lr in lrs if (lr, seed) not in found]:
        raise verdicts.Pending(f"{variant} {arm} d{width} lacks runs (lr, seed) {missing}", missing)
    return lrs, [[found[lr, seed] for lr in lrs] for seed in seeds]


def _mirrored(curves):
    """The curves on the negated lr axis: an optimum rising along the axis reads as one falling."""
    return [([-x for x in reversed(grid)], [row[::-1] for row in table]) for grid, table in curves]


def drift_test(curves, axis, tolerance, expected, levels=verdicts.DRIFT_LEVELS):
    """(verdict, slope, bounds) of `verdicts.optimum_drift` at ``levels`` for the predicted ``expected`` drift: "none"
    (TOST within ±tolerance), "falls" / "rises" (one-sided), "mixed" no test (verdict None). FAIL: not shown
    (the data show no optimum, `verdicts.NoOptimum`, or the bounds miss)."""
    key = {"none": "fixed", "falls": "falls", "rises": "falls"}.get(expected)
    if key is None:
        return None, None, None
    try:
        found = verdicts.optimum_drift(_mirrored(curves) if expected == "rises" else curves, axis, tolerance, levels)
    except verdicts.NoOptimum as failure:
        return "FAIL", None, str(failure)
    sign = -1 if expected == "rises" else 1
    slope = None if found["slope"] is None else sign * found["slope"]
    bounds = sorted(sign * bound for bound in found["bounds"])
    return ("PASS" if found[key] else "FAIL"), slope, bounds


CONSISTENT = {"falls": "below", "rises": "above"}    # the side of the extended grid a predicted drift leaves it on


def expected_drift(variant, arm):
    """The cell's predicted width drift (`predictions.drift`, the Engine's against itself: "none")."""
    return registered_predictions()["variants"][variant]["drift"][arm]["width"]["direction"]


def share_levels(share):
    """Gate 2.1's level split (verdicts.DRIFT_LEVELS) at ``share`` of it."""
    return {key: value * share for key, value in verdicts.DRIFT_LEVELS.items()}


def look_levels(n):
    """`share_levels` at look ``n``'s share (SPENDING)."""
    return share_levels(SPENDING[LOOKS.index(n)])


def width_gate(rows, variant, arm, seeds, levels):
    """(verdict, slope, bounds, tested) of the cell's width drift on ``seeds`` at ``levels``: `drift_test`'s; a width
    whose optimum lies beyond its extended grid (`BeyondGrid`) decides without the test, "beyond grid, consistent"
    where the prediction drifts that way, else FAIL (undetermined at the proxy: no optimum to transfer); every seed-1
    run of a grid diverged: undetermined; a seed-1 block under 3 points: FAIL (no interpolant, whatever the seeds).
    ``tested``: whether the verdict came from the test (more seeds can move it)."""
    expected = expected_drift(variant, arm)
    try:
        curves = [gate_curve(rows, variant, arm, width, seeds) for width in WIDTHS]
    except Diverged as undetermined:
        return "undetermined", None, str(undetermined), False
    except BeyondGrid as beyond:
        if beyond.width == PROXY:
            return "undetermined", None, str(beyond), False
        return ("beyond grid, consistent" if CONSISTENT.get(expected) == beyond.side else "FAIL"), None, str(beyond), False
    if short := [(width, len(lrs)) for width, (lrs, _) in zip(WIDTHS, curves) if len(lrs) < 3]:
        verdict = "FAIL" if expected in ("none", "falls", "rises") else None
        return verdict, None, f"seed 1's block at d{short[0][0]} has {short[0][1]} point(s): no interpolant", False
    verdict, slope, bounds = drift_test(curves, [math.log2(width) for width in WIDTHS], TAU, expected, levels)
    return verdict, slope, bounds, verdict is not None


def stops(rows, variant, arm, n):
    """Whether a gated cell stops at look ``n``: its gate passes at the look's share (`look_levels`), or its verdict
    is not the test's (more seeds cannot move it); `verdicts.Pending` while a run of the look is absent."""
    verdict, _, _, tested = width_gate(rows, variant, arm, COMPARED[:n], look_levels(n))
    return verdict == "PASS" or not tested


def look(rows, variant, arm):
    """The cell's look (LOOKS): the first whose runs are not all in or at which it `stops`, else the last."""
    for n in LOOKS[:-1]:
        try:
            if stops(rows, variant, arm, n):
                return n
        except verdicts.Pending:
            return n
    return LOOKS[-1]


def fixed_seeds(arm):
    """The compared seeds every comparison but the width gate reads (the headline, Δ, the cross-architecture cost): the
    first look's, or μP's; fixed before any data, so no gate's stopping decision selects them."""
    return COMPARED[:MUP_SEEDS if arm == "mup" else LOOKS[0]]


def compared(rows, variant, arm):
    """The cell's compared seeds: μP's MUP_SEEDS; a gated arm's up to its current `look`."""
    return COMPARED[:MUP_SEEDS if arm == "mup" else look(rows, variant, arm)]


def cells():
    """Every (variant, arm) of a variant the registered predictions do not mark refused."""
    skipped = refused()
    return [(variant, arm) for variant in VARIANTS if variant not in skipped for arm in ARMS]


def _per_width(lrs, rows, variant, arm, widths):
    """{width: ``lrs``(rows, variant, arm, width)}, none at a width whose optimum lies beyond its extended grid or
    whose seed-1 grid diverged everywhere (the analysis reports it)."""
    out = {}
    for width in widths:
        try:
            out[width] = lrs(rows, variant, arm, width)
        except (BeyondGrid, Diverged):
            out[width] = []
    return out


def _phase_runs(phase, rows, variant, arm):
    if phase == "P":
        return [config(variant, arm, PROXY, lr, seed) for lr in registered(rows, variant, arm, PROXY)
                for seed in PROXY_SEEDS]
    if phase == "Px":
        return [config(variant, arm, PROXY, lr, 1) for lr in extension(rows, variant, arm, PROXY)]
    if phase == "W1":
        return [config(variant, arm, width, lr, 1) for width in WIDTHS[1:]
                for lr in registered(rows, variant, arm, width)]
    if phase == "Wx":
        return [config(variant, arm, width, lr, 1)
                for width, lrs in _per_width(extension, rows, variant, arm, WIDTHS[1:]).items() for lr in lrs]
    if phase == "W2":    # the Engine also at its proxy optimum at every width, its zero-shot point (`demos.analyze.headline`)
        zero_shot = [proxy_optimum(rows, variant, arm)] if arm == "engine" else []
        seeds = compared(rows, variant, arm)
        return [config(variant, arm, width, lr, seed)
                for width, lrs in _per_width(block, rows, variant, arm, WIDTHS).items()
                for lr in sorted({*lrs, *zero_shot}) for seed in seeds]
    raise ValueError(f"unknown phase {phase!r}: one of {PHASES}")


def cross_runs(rows):
    """(phase X's configs, notes): per pair whose sides the engine derives, B's Engine zero-shot from A (at A's Engine
    proxy optimum), every width, `fixed_seeds`; a pair whose source optimum is undetermined gets a note;
    `verdicts.Pending` while a source's proxy curve waits."""
    skipped = refused()
    configs, notes, pending = {}, [], []
    for name, (a, b) in PAIRS.items():
        if {a, b} & skipped.keys():
            continue
        try:
            lr = proxy_optimum(rows, a, "engine")
        except verdicts.Pending as wait:
            pending.append(wait)
            continue
        except (Diverged, BeyondGrid) as undetermined:
            notes.append(f"X {name}: {undetermined}")
            continue
        for width in WIDTHS:
            for seed in fixed_seeds("engine"):
                c = config(b, "engine", width, lr, seed)
                configs[c["name"]] = c
    if pending:
        raise verdicts.Pending("; ".join(map(str, pending)), [m for wait in pending for m in wait.missing])
    return list(configs.values()), notes


def margin(rows, variant):
    """Δ = κ_lcb h²/8 (`verdicts.tolerance`) of ``variant``: κ_lcb the one-sided 0.95 lower bound on the curvature from
    its Engine cell's `fixed_seeds` at the proxy, at seed 1's best ± 1 (`verdicts.curvature_bound`); None without a
    positive bound, or where the compared seeds' block lacks a neighbour of the best (seed 1 diverged there)."""
    lrs, values = curve(rows, variant, "engine", PROXY)
    i = best(values, f"{variant} engine proxy seed 1")
    anchor = lrs[i - 1:i + 2]
    if not set(anchor) <= set(block(rows, variant, "engine", PROXY)):
        return None
    found = losses(rows, variant, "engine", PROXY)
    seeds = fixed_seeds("engine")
    if missing := [(lr, seed) for seed in seeds for lr in anchor if (lr, seed) not in found]:
        raise verdicts.Pending(f"{variant}: Δ lacks runs (lr, seed) {missing}", missing)
    table = [[found[lr, seed] for lr in anchor] for seed in seeds]
    if not all(math.isfinite(x) for row in table for x in row):
        return None
    bound = verdicts.curvature_bound(table, verdicts.LEVEL)[1]
    return verdicts.tolerance(bound) if bound > 0 else None


def own_optimum(rows, variant):
    """The variant's Engine proxy optimum for the checkpoint: the vertex (`arm_d.vertex`) of P's seed-mean curve over
    PROXY_SEEDS on the registered grid; of seed 1's extended curve where that mean's best is an edge or not finite."""
    found = losses(rows, variant, "engine", PROXY)
    grid = registered(rows, variant, "engine", PROXY)
    if missing := [(lr, seed) for lr in grid for seed in PROXY_SEEDS if (lr, seed) not in found]:
        raise verdicts.Pending(f"{variant} engine proxy lacks runs (lr, seed) {missing}", missing)
    means = [sum(found[lr, seed] for seed in PROXY_SEEDS) / len(PROXY_SEEDS) for lr in grid]
    finite = [value for value in means if math.isfinite(value)]
    if finite and 0 < means.index(min(finite)) < len(grid) - 1:
        return arm_d.vertex(grid, means)
    return arm_d.vertex(*curve(rows, variant, "engine", PROXY))


def checkpoint(rows):
    """Stage 1's go / no-go (PROTOCOL "Stage-1 checkpoint"), per pair whose sides the engine derives: {pair: {"shift":
    x, "verdict": "go" or "no-go"}}, or {pair: {"why": ...}} where a proxy optimum is undetermined. x = B's
    `own_optimum` minus A's transferred `proxy_optimum`, in octaves; no-go iff |x| > h/2 (the quadratic excess κx²/2
    outside Δ = κh²/8). `verdicts.Pending` while P or Px lacks a run."""
    skipped = refused()
    out = {}
    for name, (a, b) in PAIRS.items():
        if {a, b} & skipped.keys():
            continue
        try:
            x = own_optimum(rows, b) - proxy_optimum(rows, a, "engine")
        except (Diverged, BeyondGrid) as undetermined:
            out[name] = {"why": str(undetermined)}
            continue
        out[name] = {"shift": x, "verdict": "no-go" if abs(x) > verdicts.STEP / 2 else "go"}
    return out


def phase_configs(phase, rows):
    """(the phase's configs, notes): `verdicts.Pending` (every missing prerequisite) while a cell waits for runs; a
    variant the registered predictions mark refused, and a cell the data leave undetermined (every seed-1 run of a grid
    diverged, or the proxy optimum beyond its extended grid), get a note and no runs."""
    if phase == "D":
        return arm_d_phase(rows)
    skipped = refused()
    notes = [f"{variant}: refused by the engine, no runs ({why})" for variant, why in skipped.items()]
    if phase == "smoke":
        return [smoke(variant) for variant in VARIANTS if variant not in skipped], notes
    if phase == "X":
        configs, more = cross_runs(rows)
        return configs, notes + more
    configs, pending = {}, []
    for variant, arm in cells():
        try:
            runs = _phase_runs(phase, rows, variant, arm)
        except verdicts.Pending as wait:
            pending.append(wait)
            continue
        except (Diverged, BeyondGrid) as undetermined:
            notes.append(f"{variant} {arm}: {undetermined}")
            continue
        configs.update((c["name"], c) for c in runs)
    if pending:
        raise verdicts.Pending("; ".join(map(str, pending)), [m for wait in pending for m in wait.missing])
    return list(configs.values()), notes


def arm_d_config(variant, log2_lr, group_lr, seed):
    """One arm (d) run on ``variant``: its engine proxy run at base lr 2^log2_lr, each engine group's lr times
    2^group_lr[group] (zeros dropped), named by a digest of both (one point is one run, whichever step asks for it)."""
    group_lr = {group: m for group, m in sorted(group_lr.items()) if m}
    c = config(variant, "engine", PROXY, log2_lr, seed)
    digest = hashlib.sha256(json.dumps([log2_lr, group_lr]).encode()).hexdigest()[:16]
    c.update(stage="armd", group_lr=group_lr, name=f"{variant}-armd-{digest}-s{seed}")
    return c


def _scan(found, variant, centre, base, members, what):
    """(fitted log2 multiplier or None, missing runs): seed 1 at base lr 2^centre and group shifts ``base``, the lrs of
    ``members`` times a further 2^m over ARM_D_SCAN, two points beyond an edge best (at most EXTENSION_ROUNDS times,
    then `BeyondGrid`), the fit `arm_d.vertex`; None with the runs missing from ``found`` ({name: loss})."""
    points = list(ARM_D_SCAN)
    while True:
        runs = [arm_d_config(variant, centre, {**base, **{g: base.get(g, 0.0) + m for g in members}}, 1)
                for m in points]
        if missing := [c for c in runs if c["name"] not in found]:
            return None, missing
        values = [found[c["name"]] for c in runs]
        lowest = best(values, what)
        if 0 < lowest < len(points) - 1:
            return arm_d.vertex(points, values), []
        if len(points) == len(ARM_D_SCAN) + 2 * EXTENSION_ROUNDS:
            raise BeyondGrid(what, "below" if lowest == 0 else "above")
        beyond = [points[0] - 2, points[0] - 1] if lowest == 0 else [points[-1] + 1, points[-1] + 2]
        points = sorted([*points, *beyond])


def arm_d_scan(found, variant, groups, centre):
    """(fitted {group: log2 multiplier}, missing runs): one coordinate pass over ``groups`` in order (`_scan`), the
    groups before each at their fits; it stops at the first group whose runs are missing, as each step waits for the
    one before."""
    fitted = {}
    for group in groups:
        fit, missing = _scan(found, variant, centre, fitted, [group], f"{variant} arm (d) scan of {group}")
        if missing:
            return fitted, missing
        fitted[group] = fit
    return fitted, []


def residual_tuned(rows, pair, regrets):
    """(whether the residual tune runs, Δ of B): the residual groups (`arm_d.residual`) exist and their summed
    replacement regret's seed mean (``regrets``: {seed: {group: reg_h(b)}}) is not within B's Δ (`margin`: above it,
    not finite, or no Δ)."""
    groups = arm_d.residual(pair)
    if not groups:
        return False, None
    delta = margin(rows, pair["B"])
    summed = sum(sum(regret[h] for h in groups) for regret in regrets.values()) / len(regrets)
    return delta is None or not summed <= delta, delta


def arm_d_plan(rows, pair):
    """Arm (d) on one exported pair (`arm_d.inputs`) from the finished runs: {"runs": {label: {key: config}} (a, b, d0,
    d1 by seed; grid by log2 lr; replaced by (group, seed)), "missing": the runs the next step waits for (the scans
    first), "conversion": {converted group: log2 c_B,h}, "optima": B's {group: log2 c*_B,h}}. Each variant's scan
    starts at its Engine proxy optimum; b, d0 and d1's grid run at A's, U at its b value."""
    a, b = pair["A"], pair["B"]
    found = {row["name"]: loss(row) for row in rows if row["stage"] == "armd"}
    centres = {variant: proxy_optimum(rows, variant, "engine") for variant in (a, b)}
    fitted, missing = {}, []
    for variant in (a, b):
        fitted[variant], wait = arm_d_scan(found, variant, pair["stepped"][variant], centres[variant])
        missing += wait
    if missing:
        return {"runs": {}, "missing": missing}
    optima = {variant: {g: centres[variant] + fitted[variant].get(g, 0.0) for g in pair["stepped"][variant]}
              for variant in (a, b)}
    zero = arm_d.zero_shot(pair, optima[a], centres[a])
    conversion = arm_d.conversion(pair, optima[a])
    at_a = {label: {h: x - centres[a] for h, x in lrs.items()} for label, lrs in
            (("b", zero), ("d0", {**zero, **conversion}))}
    runs = {"a": {s: arm_d_config(b, centres[b], fitted[b], s) for s in ARM_D_SEEDS},
            **{label: {s: arm_d_config(b, centres[a], shifts, s) for s in ARM_D_SEEDS} for label, shifts in at_a.items()},
            "grid": {lr: arm_d_config(b, lr, at_a["d0"], 1) for lr in sweep.half_grid(centres[a], ARM_D_GRID)},
            "replaced": {(h, s): arm_d_config(b, centres[b], {**fitted[b], h: zero[h] - centres[b]}, s)
                         for h in pair["stepped"][b] for s in ARM_D_SEEDS}}
    grid = list(runs["grid"].values())
    if all(c["name"] in found for c in grid):
        top = grid[best([found[c["name"]] for c in grid], f"{b} arm (d) d1 grid")]
        runs["d1"] = {s: arm_d_config(b, top["log2_lr"], at_a["d0"], s) for s in ARM_D_SEEDS}
    out = {"runs": runs, "conversion": conversion, "optima": optima[b], "residual": None}
    regret_runs = [runs["a"][s] for s in ARM_D_SEEDS] + list(runs["replaced"].values())
    if all(c["name"] in found for c in regret_runs):
        regrets = {s: {h: found[runs["replaced"][h, s]["name"]] - found[runs["a"][s]["name"]] for h in pair["stepped"][b]}
                   for s in ARM_D_SEEDS}
        tuned, delta = residual_tuned(rows, pair, regrets)
        out["residual"] = {"tuned": tuned, "margin": delta}
    wait = []
    if out["residual"] and out["residual"]["tuned"]:    # a reported residual: its failure leaves the verdict standing
        members = arm_d.residual(pair)
        try:
            fit, wait = _scan(found, b, centres[a], at_a["d0"], members, f"{b} arm (d) residual tune")
        except (Diverged, BeyondGrid) as undetermined:
            out["residual"]["why"] = str(undetermined)
        else:
            out["residual"]["multiplier"] = fit
            if not wait:
                shifts = {**at_a["d0"], **{h: at_a["d0"][h] + fit for h in members}}
                runs["residual"] = {s: arm_d_config(b, centres[a], shifts, s) for s in ARM_D_SEEDS}
    missing = [c for label in runs.values() for c in label.values() if c["name"] not in found]
    return {**out, "missing": wait + missing}


def arm_d_phase(rows):
    """(arm (d)'s next runs on every exported pair that can fire, notes): a pair that cannot (`arm_d.blockers`) or
    whose scan the data leave undetermined gets a note and no runs; `verdicts.Pending` while a proxy optimum waits."""
    configs, notes, pending = {}, [], []
    for name, pair in arm_d.inputs().items():
        if why := arm_d.blockers(pair, len(ARM_D_SEEDS)):
            notes.append(f"arm (d) {name}: cannot fire, no runs ({'; '.join(why)})")
            continue
        try:
            configs.update((c["name"], c) for c in arm_d_plan(rows, pair)["missing"])
        except verdicts.Pending as wait:
            pending.append(wait)
        except (Diverged, BeyondGrid) as undetermined:
            notes.append(f"arm (d) {name}: {undetermined}")
    if pending:
        raise verdicts.Pending("; ".join(map(str, pending)), [m for wait in pending for m in wait.missing])
    return list(configs.values()), notes


def arm_d_cost(pairs=None):
    """{pair: {"runs": {variant: count}, "gpu_hours", "wall_hours", "fires"}} of arm (d) on each exported pair
    (``pairs``, default `arm_d.inputs`, in order) before extensions, less the runs an earlier pair of ``pairs`` makes: on
    A and B a seed-1 scan of every stepped group over ARM_D_SCAN (a variant's scan and a are the same in every pair); on
    B also a, b, d0, a replacement per stepped group and d1's best over ARM_D_SEEDS, d1's grid, and where B has
    the residual groups (`arm_d.residual`) the residual tune's scan and seeds (counted: an upper bound). The wall-clock
    on ARM_D_GPUS GPUs at the slower variant's run time: each scan step waits for the one before (A's and B's side by
    side), then B's runs, then d1's best and the residual tune."""
    out, scanned, a_run = {}, set(), set()
    for name, pair in (arm_d.inputs() if pairs is None else pairs).items():
        stepped = {variant: len(pair["stepped"][variant]) if variant not in scanned else 0
                   for variant in (pair["A"], pair["B"])}
        hours = {variant: sweep.config_gpu_hours(config(variant, "engine", PROXY, 0.0, 1)) for variant in stepped}
        b = len(pair["stepped"][pair["B"]])
        residual = [len(ARM_D_SCAN), len(ARM_D_SEEDS)] if arm_d.residual(pair) else []
        tail = [(b + 2 + (pair["B"] not in a_run)) * len(ARM_D_SEEDS) + ARM_D_GRID, len(ARM_D_SEEDS), *residual]
        scanned.update(stepped)
        a_run.add(pair["B"])
        runs = {variant: len(ARM_D_SCAN) * count for variant, count in stepped.items()}
        runs[pair["B"]] += sum(tail)
        rounds = [len(ARM_D_SCAN) * sum(count > step for count in stepped.values())
                  for step in range(max(stepped.values()))] + tail
        out[name] = {"runs": runs, "gpu_hours": sum(runs[variant] * hours[variant] for variant in runs),
                     "wall_hours": max(hours.values()) * sum(math.ceil(count / ARM_D_GPUS) for count in rounds),
                     "fires": not arm_d.blockers(pair, len(ARM_D_SEEDS))}
    return out


def write_jobs(root, phase):
    """Write the phase's unfinished configs to ROOT/configs and their paths to ROOT/jobs/PHASE.txt; a config already on
    disk must be the same (a changed plan never resumes an old run's checkpoint)."""
    root = Path(root)
    rows = finished(root)
    done = {row["name"] for row in rows}
    configs, notes = phase_configs(phase, rows)
    paths = []
    for c in configs:
        if c["name"] in done:
            continue
        path, run = root / "configs" / f"{c['name']}.json", RunConfig(**c)
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(asdict(run))):
            raise ValueError(f"{path} differs from the plan's config")
        run.dump(path)
        paths.append(path)
    jobs = root / "jobs" / f"{phase}.txt"
    jobs.parent.mkdir(parents=True, exist_ok=True)
    jobs.write_text("".join(f"{path}\n" for path in paths))
    return jobs, len(paths), notes


def planned(seeds=COMPARED_SEEDS):
    """(phase, config, runs) of every phase before divergences (CONTINGENCY covers them) at ``seeds`` compared seeds on
    the gated arms (MUP_SEEDS on μP), each run once (μP at the proxy is SP's, `run_arm`), Px / Wx at their cap (every
    seed-1 curve extended EXTENSION_ROUNDS times: an upper bound), X off the hybrid's compared block (an upper bound):
    its lr only labels the config. The Engine's zero-shot point is its width grid's centre, so W2 counts it."""
    lr = 0.0
    skipped = refused()
    count = {arm: MUP_SEEDS if arm == "mup" else seeds for arm in ARMS}
    out = [("smoke", smoke(variant), 1) for variant in VARIANTS if variant not in skipped]
    for variant, arm in cells():
        if run_arm(arm, PROXY) == arm:
            proxy = config(variant, arm, PROXY, lr, 1)
            out += [("P", proxy, POINTS["proxy"] * len(PROXY_SEEDS)), ("Px", proxy, 2 * EXTENSION_ROUNDS),
                    ("W2", proxy, POINTS["proxy"] * len(set(COMPARED[:count[arm]]) - set(PROXY_SEEDS)))]
        for width in WIDTHS[1:]:
            wide = config(variant, arm, width, lr, 1)
            out += [("W1", wide, POINTS["width"]), ("Wx", wide, 2 * EXTENSION_ROUNDS),
                    ("W2", wide, POINTS["width"] * count[arm])]
        if arm == "engine":
            out += [("X", config(variant, arm, width, lr, 1), len(fixed_seeds(arm))) for a, b in PAIRS.values()
                    if b == variant and a not in skipped for width in WIDTHS]
    return out


def cost_table(seeds=COMPARED_SEEDS):
    """The planned GPU-hours per variant and phase at ``seeds`` compared seeds (`planned`) and `sweep`'s assumed MFU
    (`sweep.config_gpu_hours`), and their total in $ at each of USD_PER_GPU_HOUR."""
    phases = list(PHASES)
    hours = {(variant, phase): 0.0 for variant in VARIANTS for phase in phases}
    for phase, c, runs in planned(seeds):
        hours[variant_of(c), phase] += sweep.config_gpu_hours(c) * runs
    pairs = arm_d.inputs()
    alone = {name: arm_d_cost({name: pair})[name] for name, pair in pairs.items()}
    counted = arm_d_cost({name: pair for name, pair in pairs.items() if alone[name]["fires"]})
    for cost in counted.values():
        for variant, runs in cost["runs"].items():
            hours[variant, "D"] += sweep.config_gpu_hours(config(variant, "engine", PROXY, 0.0, 1)) * runs
    lines = [f"{seeds} compared seeds (Engine, SP), {MUP_SEEDS} (μP):", "",
             "| variant | " + " | ".join(phases) + " | total |", "|---" * (len(phases) + 2) + "|"]
    for variant in VARIANTS:
        row = [hours[variant, phase] for phase in phases]
        lines.append(f"| {variant} | " + " | ".join(f"{h:.1f}" for h in row) + f" | {sum(row):.1f} |")
    total = sum(hours.values())
    with_margin = total * (1 + CONTINGENCY)
    lines.append(f"\nTotal {total:.0f} GPU-h; with {CONTINGENCY:.0%} contingency {with_margin:.0f} GPU-h: "
                 + " and ".join(f"${with_margin * usd:,.0f} at ${usd:g}" for usd in USD_PER_GPU_HOUR)
                 + f" per GPU-hour. TOKENS 2^{math.log2(TOKENS):g}. MFU assumed (`sweep._assumed_mfu`, H100 peak "
                 f"{sweep.PROTOCOL['peak_flops']:.3g} FLOP/s) until the smoke phase measures it.")
    lines.append("\nArm (d), phase D (`arm_d_cost`; counted only where the pair fires, less the earlier firing pairs' "
                 "runs): " + "; ".join(
        f"{name} alone {cost['gpu_hours']:.1f} GPU-h, {cost['wall_hours']:.1f} h wall-clock on {ARM_D_GPUS} GPUs "
        + (f"(fires; {counted[name]['gpu_hours']:.1f} GPU-h counted)" if name in counted else "(cannot fire)")
        for name, cost in alone.items()) + ".")
    return "\n".join(lines)


def mfu_table(root):
    """The smoke runs' measured MFU and peak memory against the assumed MFU."""
    lines = ["| run | assumed MFU | measured MFU | peak GiB |", "|---|---|---|---|"]
    for row in finished(root):
        if row["stage"] == "smoke":
            measured = "n/a" if row["mfu"] is None else f"{row['mfu']:.3f}"
            lines.append(f"| {row['name']} | {sweep._assumed_mfu('llama', row['width']):.3f} | {measured} | "
                         f"{row['max_mem_gb']} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    jobs = sub.add_parser("jobs")
    jobs.add_argument("phase", choices=PHASES)
    jobs.add_argument("--root", required=True)
    cost = sub.add_parser("cost")
    cost.add_argument("--seeds", type=int, nargs="+", default=[COMPARED_SEEDS])
    for command in ("mfu", "checkpoint"):
        sub.add_parser(command).add_argument("--root", required=True)
    args = parser.parse_args(argv)
    if args.command == "checkpoint":
        try:
            found = checkpoint(finished(args.root))
        except verdicts.Pending as wait:
            print(f"pending ({wait})")
            return 1
        print("\n".join(f"{name} {PAIRS[name][0]} → {PAIRS[name][1]}: " + (
            f"{result['verdict']}, B's own optimum {result['shift']:+.3g} octaves from A's" if "verdict" in result
            else f"undetermined ({result['why']})") for name, result in found.items()))
        return int(not found or any(result.get("verdict") != "go" for result in found.values()))    # fail closed
    if args.command == "jobs":
        path, count, notes = write_jobs(args.root, args.phase)
        print("\n".join([*notes, f"{path}: {count} runs"]))
    elif args.command == "cost":
        print("\n\n".join(cost_table(seeds) for seeds in args.seeds))
    else:
        print(mfu_table(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
