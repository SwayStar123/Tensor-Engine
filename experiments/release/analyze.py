"""Analyze release landscapes and pre-registered gates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, replace
from functools import cache
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.reporting import quadratic_vertex
from experiments.verdicts import Pending
from . import sweep


@dataclass(frozen=True)
class ExperimentIdentity:
    stage: str
    arch: str
    arm: str
    width: int
    depth: int
    experts: int
    tokens: int
    batch: int
    role_lr: str
    engine_hold_betas: bool
    transfer_source: str
    duration_factor: float
    reference: str

    @classmethod
    def from_row(cls, row):
        if "config" not in row or not isinstance(row["config"], dict):
            raise ValueError("final result is missing embedded config")
        config = row["config"]
        required = (
            "stage", "arch", "arm", "width", "depth", "experts", "tokens",
            "batch_seqs", "role_lr", "engine_hold_betas",
            "transfer_source", "duration_factor", "reference",
        )
        missing = [field for field in required if field not in config]
        if missing:
            raise ValueError(f"final config is missing identity field {missing[0]!r}")
        for field in required:
            if field in row and row[field] != config[field]:
                raise ValueError(f"final identity field {field!r} disagrees with config")
        return cls(
            config["stage"], config["arch"], config["arm"], config["width"],
            config["depth"], config["experts"], config["tokens"],
            config["batch_seqs"],
            json.dumps(config["role_lr"], sort_keys=True),
            config["engine_hold_betas"], config["transfer_source"],
            config["duration_factor"], json.dumps(config["reference"], sort_keys=True),
        )


def measured_loss(row, field="val_loss"):
    """A diverged run (loss None) counts as loss = infinity (PROTOCOL.md)."""
    value = row.get(field)
    return float(value) if value is not None and math.isfinite(value) else math.inf


def finite_min(values, what):
    if not any(math.isfinite(value) for value in values):
        raise ValueError(f"every run diverged: {what}")
    return min(range(len(values)), key=values.__getitem__)


def log2_lr(row):
    return row["log2_lr"]


def best_lr(rows, coordinate=log2_lr):
    """The best seed-1 point of a curve: where its seeds 2 and 3 run and where its completeness and stability are
    checked (the seed-averaged parabola locates the optimum)."""
    rows = sorted((row for row in rows if row["seed"] == 1), key=coordinate)
    if not rows:
        return None
    names = ", ".join(sorted(row["name"] for row in rows))
    return coordinate(rows[finite_min([measured_loss(row) for row in rows], names)])


def best_point(rows):
    """The rows at the best seed-1 grid point, where a grid's seeds 2 and 3 run (tuned SP, retuned transfer); none when
    no seed-1 run is finite: a diverged grid is a result, never an error."""
    if not any(math.isfinite(measured_loss(row)) for row in rows if row["seed"] == 1):
        return []
    lr = best_lr(rows)
    return [row for row in rows if row["log2_lr"] == lr]


def target_arm(row):
    """A T run's (or config's) arm in the target comparisons."""
    identity = ExperimentIdentity.from_row(row if "config" in row else {"config": row})
    if identity.arm == "engine" and not identity.transfer_source:
        return "beta control" if identity.engine_hold_betas else "engine"
    if identity.transfer_source == "proxy":
        return f"{identity.arm}-transfer"
    if identity.arm == "sp" and not identity.transfer_source:
        return "tuned sp"
    raise ValueError(f"unexpected target run {row['name']}")


def seed_losses(rows, field="val_loss"):
    """{seed: loss} of one arm's runs, one run per seed."""
    losses = {}
    for row in rows:
        if row["seed"] in losses:
            raise ValueError(f"seed {row['seed']} has two runs: {row['name']}")
        losses[row["seed"]] = measured_loss(row, field)
    return losses


TARGET_GRIDS = {"tuned sp": "tuned sp", "retuned engine": "engine"}    # arms tuned on a seed-1 target grid: their runs' `target_arm`


def terminal(row):
    """A run with an outcome: finished, or diverged (loss ∞); a crash or an OOM has none."""
    return row.get("finished") is True or row.get("diverged") is not None


def tuned_grids(variant):
    """The tuned target grids ``variant`` runs: tuned SP's, and the retuned Engine's in `sweep.RETUNED_VARIANTS`."""
    return [label for label in TARGET_GRIDS if label == "tuned sp" or variant in sweep.RETUNED_VARIANTS]


def tuned_best(rows, arch, label, variant):
    """The terminal registered runs at the best seed-1 point of tuned target grid ``label`` (its target-phase configs,
    and its confirmation seeds there) once every registered seed-1 point is terminal; [] when they all diverged; None
    before (an unreported point could still win)."""
    try:
        lrs = sweep.target_grid(rows, arch, label, variant)
        grid = [c for c in sweep.phase_configs(variant, "T", "target", rows, (arch,))
                if c["seed"] == 1 and target_arm(c) == TARGET_GRIDS[label] and c["log2_lr"] in lrs]
    except ValueError:    # not known before the W SP optima, P's lr and the seed counts: nothing to choose yet
        return None
    first = [row for row in sweep.registered(rows, grid) if terminal(row)]
    if {row["log2_lr"] for row in first} != {c["log2_lr"] for c in grid}:
        return None
    point = best_point(first)
    if not point:
        return []
    seeds = sweep.confirmation_seeds(arch_seed_count(rows, arch))
    best = {**grid[0], "log2_lr": point[0]["log2_lr"]}
    return point + [row for row in sweep.registered(rows, [{**best, "seed": seed} for seed in seeds]) if terminal(row)]


TARGET_ARMS = ("engine", "tuned sp", "sp-transfer", "mup-transfer", "beta control")    # `target_arm` of T's runs


def target_losses(rows, arch, variant, labels):
    """Test losses {seed: loss} of the terminal runs of each target arm ``labels`` names (`TARGET_ARMS`, `tuned_grids`),
    only those validated (a seed with two runs: ValueError); the tuned grids' are their best registered point's seeds
    (none until every registered point is in, or when all diverged: `tuned_best`), the Engine its seeds at P's lr."""
    arms = {label: [] for label in labels}
    for row in sweep.registered(rows, sweep.registered_configs(variant, "T", rows)):    # only the runs T registers now
        if row["arch"] == arch and terminal(row) and target_arm(row) in arms:
            arms[target_arm(row)].append(row)
    if arms.get("engine"):
        carried = sweep.proxy_lr(rows, arch)
        arms["engine"] = [row for row in arms["engine"] if row["log2_lr"] == carried and row["seed"] != 1]
    for label in set(labels) & set(tuned_grids(variant)):
        arms[label] = tuned_best(rows, arch, label, variant) or []
    return {label: seed_losses(values, "test_loss") for label, values in arms.items()}


def plot_landscapes(rows, output):
    from matplotlib.figure import Figure    # no pyplot: it may pick a GUI backend on a login node

    output = Path(output)
    grouped = {}
    for row in rows:
        if "val_loss" in row:
            identity = ExperimentIdentity.from_row(row)
            scan_role = row.get("scan_role", "")
            role_lr = json.loads(identity.role_lr)
            role_lr.pop(scan_role, None)
            identity = replace(identity, role_lr=json.dumps(role_lr, sort_keys=True))
            key = (identity, scan_role)
            grouped.setdefault(key, []).append(row)
    for index, ((identity, scan_role), values) in enumerate(sorted(grouped.items(), key=lambda item: repr(item[0]))):
        figure = Figure()
        axis = figure.subplots()
        by_lr = {}
        for row in values:
            coordinate = math.log2(row["role_lr"][scan_role]) if scan_role else row["log2_lr"]
            by_lr.setdefault(coordinate, []).append(measured_loss(row))
        points = sorted((lr, float(np.mean(losses))) for lr, losses in by_lr.items())
        axis.plot(*zip(*points), marker="o")
        axis.set(xlabel="log2 peak learning rate", ylabel="validation loss", title=f"{identity.stage} {identity.arch} {identity.arm}")
        name = f"landscape-{identity.stage}-{identity.arch}-{identity.arm}-{index}.png"
        figure.savefig(output / name, dpi=120, bbox_inches="tight")


def interior_minimum(ys):
    """Index of the curve's minimum (lowest lr on a tie) if it is not a grid edge and its neighbours are finite, else None."""
    i = min(range(len(ys)), key=lambda j: (ys[j], j))
    if i in (0, len(ys) - 1) or not all(math.isfinite(ys[j]) for j in (i - 1, i, i + 1)):
        return None
    return i


def parabola_fit(xs, ys):
    """(the vertex, its offset from the fit's centre grid point) of the parabola through the curve's minimum ± 1."""
    i = interior_minimum(ys)
    if i is None:
        raise ValueError("the curve lacks a finite interior minimum")
    vertex, a = quadratic_vertex(np.asarray(xs[i - 1 : i + 2]), np.asarray(ys[i - 1 : i + 2]))
    vertex = vertex if a > 0 else float(xs[i])    # a flat top: the grid point
    return vertex, vertex - xs[i]


def drift_tolerance(arch):
    """τ for gate 2.1: the width doublings MEDIUM's transfer extrapolates over (proxy width to MEDIUM's target width)."""
    (target, _), = sweep._shape("T", arch, "medium")
    return verdicts.drift_tolerance(math.log2(target / sweep.PROTOCOL["proxy"][arch][0]))


def _w_blocks(runs, arch, arm):
    """Prepare each width's seed-1 block and its compared rows on demand, from registered points only: seed 1 on the
    grid and its extension (`sweep.seed_one`), the compared seeds of every look on the block (and the carried lr at the
    Engine's target widths). Two terminal runs of one point invalidate the curve once a look reading that point's seed
    reads it (its `single` check), so a later look's duplicate fails that look, not an earlier one."""
    @cache
    def prepare(width):
        name = f"{arch} {arm} W d{width}"
        lrs, first = sweep.seed_one(runs, "W", arch, arm, width=width)
        losses = {}
        for row in first:
            if (row["log2_lr"], 1) in losses:
                raise ValueError(f"{name}: two runs at log2 lr {row['log2_lr']}, seed 1: {row['name']}")
            losses[row["log2_lr"], 1] = measured_loss(row)
        if not set(sweep.stage_grid("W", arch, arm)) <= {x for x, _ in losses}:
            raise Pending(f"{name}: seed 1's grid is incomplete")
        if not set(lrs) <= {x for x, _ in losses}:
            raise Pending(f"{name}: seed 1's best point is a grid edge and its extension has not run")
        xs = sorted(lrs)
        block = sweep.finite_block(xs, [losses[x, 1] for x in xs])
        lrs = {*block, _carried(prepare, arch)} if arm == "engine" and width in target_widths(arch) else set(block)
        points = {(x, seed) for x in lrs for seed in verdicts.drift_seeds(len(verdicts.DRIFT_LOOKS) - 1)}
        tests = {(row["log2_lr"], 1): measured_loss(row, "test_loss") for row in first}
        twice = defaultdict(list)    # seed -> [(lr, a second run's name)]
        for row in filter(terminal, sweep.curve_runs(runs, "W", arch, arm, points, width=width)):    # a crash: pending
            if (row["log2_lr"], row["seed"]) in losses:
                twice[row["seed"]].append((row["log2_lr"], row["name"]))
                continue
            losses[row["log2_lr"], row["seed"]] = measured_loss(row)
            tests[row["log2_lr"], row["seed"]] = measured_loss(row, "test_loss")

        def single(seeds):
            if doubled := [(x, seed, other) for seed in seeds for x, other in twice[seed]]:
                x, seed, other = doubled[0]
                raise ValueError(f"{name}: two runs at log2 lr {x}, seed {seed}: {other}")

        @cache
        def seed_row(seed):
            single([seed])
            values = [losses.get((x, seed)) for x in block]
            return values, [(x, seed) for x, value in zip(block, values) if value is None]

        return block, seed_row, losses, tests, single

    return prepare


def _w_curves(prepare, arch, arm, compared):
    """Compared losses and point optima on the seed-1 blocks; an invalid curve takes precedence over missing runs."""
    curves, optima, pending = [], [], []
    for width in sweep.PROTOCOL["widths"]:
        try:
            block, seed_row, *_ = prepare(width)
        except Pending as error:
            pending.append(error)
            continue
        name = f"{arch} {arm} W d{width}"
        if missing := [cell for seed in compared for cell in seed_row(seed)[1]]:
            pending.append(Pending(f"{name} lacks runs (lr, seed) {missing}", missing))
            continue
        table = [seed_row(seed)[0] for seed in compared]
        try:
            optima.append(verdicts.point_optimum(block, table))
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        curves.append((block, table))
    if pending:
        raise pending[0]
    return curves, optima


class DriftWalk(NamedTuple):
    status: str            # "PASS", "FAIL", or "MISSING" while ``look``'s runs are absent
    look: int              # the look that decided, or the one due
    reason: str | None     # why it failed or waits; None on a pass
    found: dict | None     # `verdicts.drift_look`'s record at the deciding look, if evaluated
    curves: list[tuple[list[float], list[list[float]]]] | None  # the grids and loss tables used to compute `found`


def drift_walk(rows, arch, arm):
    """Walk Gate 2.1's registered looks on each W width's seed-1 finite block, with diverged losses represented by inf.
    PASS at the first look showing the Engine's slope within ±τ or SP's below 0. FAIL on an invalid curve or an
    inconclusive last look, MISSING while the due look lacks runs. Include the curves used for the returned statistic."""
    axis = [math.log2(width) for width in sweep.PROTOCOL["widths"]]
    prepare = _w_blocks(rows, arch, arm)
    for look in range(len(verdicts.DRIFT_LOOKS)):
        try:
            curves, optima = _w_curves(prepare, arch, arm, verdicts.drift_seeds(look))
            found = verdicts.drift_look(curves, axis, drift_tolerance(arch), look, optima=optima)
        except Pending as error:
            return DriftWalk("MISSING", look, str(error), None, None)
        except ValueError as error:
            return DriftWalk("FAIL", look, f"{arch} {arm}: {error}", None, None)
        if found["fixed" if arm == "engine" else "falls"]:
            return DriftWalk("PASS", look, None, found, curves)
    reason = f"{arch} {arm}: not shown by the last look ({verdicts.DRIFT_LOOKS[-1]} seeds)"
    return DriftWalk("FAIL", look, reason, found, curves)


def slope_lines(rows, arch):
    """Gate 2.1's reported slope lines at look 0 (SP runs no later look): SP's θ (`verdicts.drift_look`, its "falls")
    and SP's θ minus the Engine's (`verdicts.drift_difference`); `Pending` / ValueError as `_w_curves`."""
    sp, engine = (_w_curves(_w_blocks(rows, arch, arm), arch, arm, verdicts.drift_seeds(0))[0] for arm in ("sp", "engine"))
    axis = [math.log2(width) for width in sweep.PROTOCOL["widths"]]
    return verdicts.drift_look(sp, axis, drift_tolerance(arch), 0), verdicts.drift_difference(sp, engine, axis, 0)


def drift_report(rows, arch, arm, look):
    """`verdicts.drift_look` of one arm at registered look ``look`` (the Engine's slope diagnostic, read at its regret
    walk's deciding look)."""
    curves, optima = _w_curves(_w_blocks(rows, arch, arm), arch, arm, verdicts.drift_seeds(look))
    axis = [math.log2(width) for width in sweep.PROTOCOL["widths"]]
    return verdicts.drift_look(curves, axis, drift_tolerance(arch), look, optima=optima)


def target_widths(arch):
    """Gate 2.1's claimed target widths: W's widths above the proxy's."""
    return [width for width in sweep.PROTOCOL["widths"] if width > sweep.PROTOCOL["proxy"][arch][0]]


def _carried(prepare, arch):
    block, _, losses, *_ = prepare(sweep.PROTOCOL["proxy"][arch][0])
    return min(block, key=lambda x: losses[x, 1])


def carried_lr(rows, arch):
    """The Engine's lr a user tuning at the proxy keeps: seed 1's best val-loss point at W's proxy width."""
    return _carried(_w_blocks(rows, arch, "engine"), arch)


def _regret_targets(prepare, arch, compared):
    """(carried lr, per target width (carried, rivals) of `verdicts.regret_bound` at the ``compared`` seeds, per target
    width the seed-1-finite lrs outside its block): the carried lr's test losses against seed 1's finite block's there (a
    stable lr past a seed-1 divergence is not a rival); `Pending` while a run is absent."""
    carried = _carried(prepare, arch)
    targets, excluded, pending = [], [], []
    for width in target_widths(arch):
        block, _, vals, losses, single = prepare(width)
        single(compared)
        excluded.append(sorted({x for (x, seed), loss in vals.items() if seed == 1 and math.isfinite(loss)} - set(block)))
        if missing := [(x, seed) for x in sorted({*block, carried}) for seed in compared if (x, seed) not in losses]:
            pending.append(Pending(f"{arch} engine W d{width} lacks runs (lr, seed) {missing}", missing))
            continue
        targets.append(({seed: losses[carried, seed] for seed in compared},
                        {x: {seed: losses[x, seed] for seed in compared} for x in block}))
    if pending:
        raise pending[0]
    return carried, targets, excluded


def _carried_divergence(prepare, arch, seeds):
    """The (width, seed) of each recorded run of the carried lr at the compared ``seeds`` (a look's: its registered
    points) whose test loss diverged, at any target width whose block is known (E L(c) = ∞ either way); [] while the
    carried lr is not known yet."""
    try:
        carried = _carried(prepare, arch)
    except ValueError:    # Pending, or an invalid curve the walk fails on
        return []
    diverged = []
    for width in target_widths(arch):
        try:
            losses = prepare(width)[3]
        except ValueError:    # this width's block is pending or invalid: the others still decide
            continue
        diverged += [(width, seed) for seed in seeds
                     if (carried, seed) in losses and not math.isfinite(losses[carried, seed])]
    return sorted(diverged)


class RegretWalk(NamedTuple):
    status: str            # "PASS", "FAIL", or "MISSING" while ``look``'s runs or Δ are absent
    look: int              # the look that decided, or the one due (0 while Δ is pending)
    reason: str | None     # why it failed or waits; None on a pass
    carried: float | None  # the carried log2 lr
    found: dict | None     # `verdicts.regret_look`'s record at the deciding look, if evaluated


def regret_walk(rows, arch) -> RegretWalk:
    """Gate 2.1's Engine test: walk the registered looks (`verdicts.DRIFT_LOOKS`) of `verdicts.regret_look` at the
    architecture's Δ on the W target widths; PASS at the first look showing every regret below Δ, FAIL on an invalid
    curve or the last look, MISSING while Δ or the due look's runs are absent."""
    prepare = _w_blocks(rows, arch, "engine")
    if diverged := _carried_divergence(prepare, arch, verdicts.drift_seeds(0)):    # final, whatever is missing (Δ too)
        return RegretWalk("FAIL", 0, f"the carried lr diverged at a target width: {diverged}", None, None)
    try:
        delta = arch_tolerance(rows, arch)
    except Pending as error:
        return RegretWalk("MISSING", 0, str(error), None, None)
    except ValueError as error:
        return RegretWalk("FAIL", 0, str(error), None, None)
    for look in range(len(verdicts.DRIFT_LOOKS)):
        if diverged := _carried_divergence(prepare, arch, verdicts.drift_seeds(look)):    # this look's seeds, before Δ
            return RegretWalk("FAIL", look, f"the carried lr diverged at a target width: {diverged}", None, None)
        try:
            carried, targets, excluded = _regret_targets(prepare, arch, verdicts.drift_seeds(look))
            found = {**verdicts.regret_look(targets, delta, look), "delta": delta, "excluded": excluded}
        except Pending as error:
            return RegretWalk("MISSING", look, str(error), None, None)
        except ValueError as error:
            return RegretWalk("FAIL", look, str(error), None, None)
        if found["shown"]:
            return RegretWalk("PASS", look, None, carried, found)
    short = [width for width, bound in zip(target_widths(arch), found["bounds"]) if bound == math.inf]
    reason = (f"a regret not shown below Δ by the last look ({verdicts.DRIFT_LOOKS[-1]} seeds)"
              + (f"; at d{short} a rival finished with c on fewer than 2 seeds" if short else ""))
    return RegretWalk("FAIL", look, reason, carried, found)


def anchor(rows, arch, arm):
    """P's seed-1 best lr and its two neighbours (the anchor) and {log2 lr: {seed: loss}} of the arm's registered runs:
    seed 1 on its grid and extension (`sweep.seed_one`), the seeds phase's and the κ looks' seeds at the anchor."""
    lrs, first = sweep.seed_one(rows, "P", arch, arm)
    name = f"{arch} {arm}"
    xs = sorted(row["log2_lr"] for row in first)
    if not set(sweep.stage_grid("P", arch, arm)) <= set(xs):
        raise Pending(f"{name}: P's seed-1 grid is incomplete")
    if not set(lrs) <= set(xs):
        raise Pending(f"{name}: P's seed-1 best point is a grid edge and its extension has not run")
    index = xs.index(best_lr(first))
    if not 0 < index < len(xs) - 1:
        raise ValueError(f"{name}: P's seed-1 best point is a grid edge")
    seeds = range(2, sweep.P_SEEDS.stop) if arm == "engine" else sweep.PROTOCOL["seeds"][1:]
    points = {(x, seed) for x in xs[index - 1 : index + 2] for seed in seeds}
    curve = {}
    for row in first + [row for row in sweep.curve_runs(rows, "P", arch, arm, points) if terminal(row)]:
        if row["seed"] in curve.setdefault(row["log2_lr"], {}):
            raise ValueError(f"{arch} {arm}: P has two runs at log2 lr {row['log2_lr']}, seed {row['seed']}: {row['name']}")
        curve[row["log2_lr"]][row["seed"]] = measured_loss(row)
    return xs[index - 1 : index + 2], curve


def anchor_losses(rows, arch, arm, seeds):
    """P's val losses of one arm at its anchor: a seeds × 3 lrs table (`verdicts.anchor_table`)."""
    lrs, curve = anchor(rows, arch, arm)
    losses = {(x, seed): loss for x, by_seed in curve.items() for seed, loss in by_seed.items()}
    return verdicts.anchor_table(losses, lrs, seeds, f"{arch} {arm}: P")


def kappa_walk(rows, arch):
    """P's Engine arm walks the registered looks at the anchor (`verdicts.walk`)."""
    return verdicts.walk(lambda seeds: anchor_losses(rows, arch, "engine", seeds))


def _tolerance(rows, arch):
    """(Δ, the walk): Δ = κ_lcb h²/8 at the largest positive bound the looks walk (Bonferroni over the looks keeps
    P(Δ_lcb > Δ) ≤ LEVEL); Pending while the due look's runs are absent, ValueError when the walk ends without one."""
    try:
        walked = kappa_walk(rows, arch)
        if walked.due is not None:
            raise Pending(f"{walked.wait} (look {walked.due} of {len(verdicts.LOOKS)})", walked.wait.missing)
        if walked.bound is None:
            raise ValueError(f"the curvature bound is not positive after the last look ({verdicts.LOOKS[-1]} seeds besides seed 1)")
        return verdicts.tolerance(walked.bound), walked
    except Pending as error:
        raise Pending(f"{arch} has no tolerance yet: {error}", error.missing) from error
    except ValueError as error:
        raise ValueError(f"{arch} has no tolerance: {error}") from error


def arch_tolerance(rows, arch):
    """The architecture's Δ (needs no SP run)."""
    return _tolerance(rows, arch)[0]


def arch_design(rows, arch):
    """What the architecture's seed count rests on, from one walk of the looks: Δ, n (the power rule's seed count), σ̂_d
    (the difference's sd, the Engine's seeds pooled up to the last look walked), κ̂ (of the look whose bound gave Δ;
    positive, as its bound is) and r̂ = σ̂/(κ̂h²) with σ̂ the shift-free run noise (`verdicts.run_noise`) of that same
    look's seeds. Pending / ValueError as `arch_tolerance`, and for the SP anchor."""
    delta, walked = _tolerance(rows, arch)
    try:
        engine = anchor_losses(rows, arch, "engine", [1, *verdicts.look_seeds(walked.last)])
        sp = anchor_losses(rows, arch, "sp", sweep.PROTOCOL["seeds"])
        spread = verdicts.difference_spread(engine, sp)
        count = verdicts.seed_count(delta, spread)
    except Pending as error:
        raise Pending(f"{arch} has no seed count yet: {error}", error.missing) from error
    except ValueError as error:
        raise ValueError(f"{arch} has no seed count: {error}") from error
    sigma = verdicts.run_noise(anchor_losses(rows, arch, "engine", verdicts.look_seeds(walked.look)))
    return {"delta": delta, "seeds": count, "sigma": sigma, "kappa": walked.kappa, "spread": spread,
            "r": sigma / (walked.kappa * verdicts.STEP**2)}


def arch_seed_count(rows, arch):
    return arch_design(rows, arch)["seeds"]


def design_line(arch, design, variant):
    """One architecture's seed-count design with the ``variant``'s T target GPU-hours at its n."""
    hours = sweep.target_runs(design["seeds"], variant) * sweep.run_gpu_hours(variant, "T", arch)
    return (f"{arch}: r̂ = σ̂/(κ̂h²) = {design['r']:.3g} (σ̂ {design['sigma']:.4g}, κ̂ {design['kappa']:.4g}), Δ {design['delta']:.4g}, "
            f"σ̂_d {design['spread']:.4g}, n {design['seeds']}, T {hours:.4g} GPU-h")


def compared_seeds(losses, seeds):
    """``losses`` at a comparison's registered ``seeds`` (`sweep.confirmation_seeds`, `sweep.exploratory_seeds`: never
    seed 1, which chose a grid point or an anchor, so its loss there is biased), None while one is missing."""
    return {seed: losses[seed] for seed in seeds} if all(seed in losses for seed in seeds) else None


def paired_report(losses, reference, delta):
    """One line: the paired mean gap, its 90% interval, Δ, the seeds the non-inferiority test drops and the verdicts."""
    record = verdicts.paired(losses, reference, delta)
    gap = verdicts.gap_text(record)
    if record["dropped"]:
        gap += f" (reference diverged at seeds {record['dropped']}: dropped from the non-inferiority test)"
    return (
        f"{gap}; Δ {delta:.4g}; matches: {'yes' if record['equivalent'] else 'no'}; "
        f"not worse by Δ: {'yes' if record['non_inferior'] else 'no'}"
    )


def tuning_gpu_hours(rows):
    """PROTOCOL (c), per (architecture, arm): the P sweep for every arm that transfers from it, the target sweep for
    tuned SP. Landscapes (W, L, D) and the target runs of the transfer arms are not tuning."""
    hours = {}
    for row in rows:
        tuned_sp = row.get("stage") == "T" and row.get("arm") == "sp" and not row.get("transfer_source")
        if row.get("stage") == "P" or tuned_sp:
            key = (row["arch"], row["arm"] + ("-tuned" if tuned_sp else ""))
            hours[key] = hours.get(key, 0.0) + float(row["gpu_seconds"]) / 3600
    return hours


def load_runs(root):
    """The runs under ``root`` on its current data (`sweep.current`), each with its directory."""
    result = []
    for p in (Path(root) / "runs").glob("*/final.json"):
        row = json.loads(p.read_text())
        ExperimentIdentity.from_row(row)
        row["path"] = p.parent
        result.append(row)
    return sweep.current(result, root)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--variant", choices=sweep.PROTOCOL["variants"], required=True)
    p.add_argument("--bench", action="store_true")
    a = p.parse_args(argv)
    from . import gates    # the gate table imports this module
    rows = [row for row in load_runs(a.root) if sweep.in_variant(a.variant, row)]
    evidence = sweep.registered_runs(rows, a.variant)    # the plots, optima and tuning hours read registered runs only
    out = Path(a.root) / "analysis" / a.variant
    out.mkdir(parents=True, exist_ok=True)
    plot_landscapes(evidence, out)
    curves = {}
    for r in evidence:
        if "val_loss" in r:
            curves.setdefault(ExperimentIdentity.from_row(r), {}).setdefault(
                r["log2_lr"], []
            ).append(r["val_loss"])
    opt = []
    for key, points in curves.items():
        xs = sorted(points)
        ys = [
            float(np.mean([measured_loss({"val_loss": value}) for value in points[x]]))
            for x in xs
        ]
        optimum = math.nan if interior_minimum(ys) is None else parabola_fit(xs, ys)[0]
        opt.append((*key.__dict__.values(), optimum))
    with (out / "optima.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*ExperimentIdentity.__dataclass_fields__, "log2_lr_optimum"])
        w.writerows(opt)
    lines = ["# Transfer", ""]
    for arch in ("llama", "deepseek"):
        for label in [*TARGET_ARMS, *(label for label in tuned_grids(a.variant) if label not in TARGET_ARMS)]:
            try:
                values = target_losses(rows, arch, a.variant, [label])[label]
            except ValueError as error:    # e.g. a duplicate seed: that arm's line, not a crash
                lines.append(f"- {arch} {label}: {error}.")
                continue
            if values:
                lines.append(f"- {arch} {label}: mean {np.mean(list(values.values())):.6g} over {len(values)} seeds")
    (out / "transfer.md").write_text("\n".join(lines) + "\n")
    target_lines = ["# Gates", "", "## Target results", ""]
    found = gates.record(("2.3", "2.4"), rows, a.root, a.variant)    # the lines render the gates' verdicts alone
    designs = found["p-design"].value or {}
    target_lines += [f"- {design_line(arch, design, a.variant)}." if isinstance(design, dict) else
                     f"- {arch}: undetermined: {design}." for arch, design in designs.items()]
    target_lines += [f"- pending: {found['p-design'].missing}."] if found["p-design"].missing else []
    for number in ("2.3", "2.4"):
        verdict = gates.verdict(number, found, a.variant)
        label = f"diagnostic, gate {number} incomplete: " if verdict.status == "MISSING" else f"gate {number}: "
        target_lines += [f"- {label}{item.name}: {item.status}: {item.detail}." for item in verdict.components]
        target_lines += [f"- gate {number} waits for: {reason}." for reason in verdict.waiting]
    target_lines += ["", "Tuning GPU-hours:"]
    target_lines += [
        f"- {arch} {arm}: {hours:.6g}" for (arch, arm), hours in sorted(tuning_gpu_hours(evidence).items())
    ]
    (out / "gates.md").write_text("\n".join(target_lines) + "\n")
    exploratory = [row for row in evidence if row["stage"] in ("X", "XT")]
    lines = ["# Exploratory cross-architecture constants", ""]
    if not exploratory:
        lines.append("No exploratory results are available.")
    else:
        vectors = {}
        for arch in ("llama", "deepseek"):
            try:
                vectors[arch] = sweep.fitted_role_lrs(rows, arch)    # from the registered role scans
            except ValueError:    # P's lr not known yet
                pass
        shifts = {role: math.log2(vectors["deepseek"][role] / vectors["llama"][role]) for role in vectors.get("llama", {}) if role in vectors.get("deepseek", {})}
        if shifts:
            lines.append("- role shifts (octaves): " + ", ".join(f"{role}={value:.6g}" for role, value in sorted(shifts.items())))
        try:
            design = arch_design(rows, "deepseek")
            delta, count = design["delta"], design["seeds"]
        except Pending as error:
            lines.append(f"- transfer gaps pending: {error}.")
        except ValueError as error:
            lines.append(f"- transfer gaps undetermined: {error}.")
        else:
            points = sweep.exploratory_points(rows)
            seeds = sweep.exploratory_seeds(count)
            try:
                own = compared_seeds(seed_losses(points["own"] or []), seeds)
            except ValueError as error:
                lines.append(f"- own: {error}.")
            else:
                for source in ("llama-zero", "llama-retuned"):
                    point = points[source]
                    try:
                        transferred = compared_seeds(seed_losses([r for r in point or [] if r["seed"] != 1]), seeds)
                    except ValueError as error:
                        lines.append(f"- {source}: {error}.")
                        continue
                    report = paired_report(transferred, own, delta) if own and transferred else (
                        "every seed-1 run diverged" if point == [] else "missing"
                    )
                    lines.append(f"- {source} vs own, seeds 2..{count + 1}: {report}.")
        lines.append(f"- Exploratory GPU-hours: {sum(float(r['gpu_seconds']) for r in exploratory) / 3600:.6g}.")
    (out / "exploratory.md").write_text("\n".join(lines) + "\n")
    if a.bench:
        with (out / "bench.csv").open("w", newline="") as f:
            csv.writer(f).writerow(
                ["arch", "width", "depth", "tokens_per_s_per_gpu", "mfu"]
            )
    print(f"analyzed {len(rows)} runs")


if __name__ == "__main__":
    main()
