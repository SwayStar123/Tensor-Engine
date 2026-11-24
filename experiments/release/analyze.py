"""Analyze release landscapes and pre-registered gates."""

from __future__ import annotations

import argparse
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


def transfer_point(runs, source):
    """The runs of exploratory transfer ``source`` that enter its comparison: zero-shot's one lr, the retuned grid's best
    point (none when the grid diverged at every seed-1 point)."""
    return runs if source == "llama-zero" else best_point(runs)


def target_arm(row):
    identity = ExperimentIdentity.from_row(row)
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
    """The terminal runs at the best seed-1 point of tuned target grid ``label`` once every registered point
    (`sweep.target_grid`) has a terminal seed-1 run; [] when they all diverged; None before (an unreported point could
    still win). Runs off the registered points are no part of it."""
    try:
        grid = set(sweep.target_grid(rows, arch, label, variant))
    except ValueError:    # not known before the W SP optima or P's lr: nothing to choose yet
        return None
    runs = [row for row in rows if row.get("stage") == "T" and row.get("arch") == arch and terminal(row)
            and row["log2_lr"] in grid and target_arm(row) == TARGET_GRIDS[label]]
    if {row["log2_lr"] for row in runs if row["seed"] == 1} != grid:
        return None
    return best_point(runs)


def target_losses(rows, arch, variant):
    """Test losses {seed: loss} per PROTOCOL target arm of the terminal runs; the tuned grids' (`tuned_grids`) are their
    best registered point's seeds (none until every registered point is in, or when all diverged: `tuned_best`), the
    Engine its seeds at P's lr."""
    arms = {label: [] for label in ("engine", "tuned sp", "sp-transfer", "mup-transfer", "beta control")}
    for row in rows:
        if row.get("stage") == "T" and row.get("arch") == arch and terminal(row):
            arms[target_arm(row)].append(row)
    if arms["engine"]:
        carried = sweep.proxy_lr(rows, arch)
        arms["engine"] = [row for row in arms["engine"] if row["log2_lr"] == carried and row["seed"] != 1]
    for label in tuned_grids(variant):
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
    """Index the runs once and prepare each width's seed-1 block and compared rows on demand."""
    widths = tuple(sweep.PROTOCOL["widths"])
    rows_by_width = {width: [] for width in widths}
    for row in runs:
        if row.get("stage") == "W" and row.get("arch") == arch and row.get("arm") == arm:
            if (width := row.get("width")) in widths:
                rows_by_width[width].append(row)

    @cache
    def prepare(width):
        name = f"{arch} {arm} W d{width}"
        rows = rows_by_width[width]
        losses, tests = {}, {}
        for row in rows:
            if (row["log2_lr"], row["seed"]) in losses:
                raise ValueError(f"{name}: two runs at log2 lr {row['log2_lr']}, seed {row['seed']}: {row['name']}")
            losses[row["log2_lr"], row["seed"]] = measured_loss(row)
            tests[row["log2_lr"], row["seed"]] = measured_loss(row, "test_loss")
        first = sorted(x for x, seed in losses if seed == 1)
        registered = sweep.half_grid(sweep.PROTOCOL["centres"][arch][arm], sweep.PROTOCOL["grid_points"]["W"])
        if not set(registered) <= set(first):
            raise Pending(f"{name}: seed 1's grid is incomplete")
        if not set(sweep.extension_lrs("W", arch, arm, [row for row in rows if row["seed"] == 1])) <= set(first):
            raise Pending(f"{name}: seed 1's best point is a grid edge and its extension has not run")
        block = sweep.finite_block(first, [losses[x, 1] for x in first])

        @cache
        def seed_row(seed):
            values = [losses.get((x, seed)) for x in block]
            return values, [(x, seed) for x, value in zip(block, values) if value is None]

        return block, seed_row, losses, tests

    return prepare


def _w_curves(prepare, arch, arm, compared):
    """Compared losses and point optima on the seed-1 blocks; an invalid curve takes precedence over missing runs."""
    curves, optima, pending = [], [], []
    for width in sweep.PROTOCOL["widths"]:
        try:
            block, seed_row, _, _ = prepare(width)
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
    block, _, losses, _ = prepare(sweep.PROTOCOL["proxy"][arch][0])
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
        block, _, vals, losses = prepare(width)
        excluded.append(sorted({x for (x, seed), loss in vals.items() if seed == 1 and math.isfinite(loss)} - set(block)))
        if missing := [(x, seed) for x in sorted({*block, carried}) for seed in compared if (x, seed) not in losses]:
            pending.append(Pending(f"{arch} engine W d{width} lacks runs (lr, seed) {missing}", missing))
            continue
        targets.append(({seed: losses[carried, seed] for seed in compared},
                        {x: {seed: losses[x, seed] for seed in compared} for x in block}))
    if pending:
        raise pending[0]
    return carried, targets, excluded


def _carried_divergence(rows, prepare, arch):
    """The (width, seed) of each recorded compared W run at the carried lr whose test loss diverged, at any target width
    and whichever look's seed it is (E L(c) = ∞ either way); [] while the carried lr is not known yet."""
    try:
        carried = _carried(prepare, arch)
    except ValueError:    # Pending, or an invalid curve the walk fails on
        return []
    return sorted((row["width"], row["seed"]) for row in rows
                  if row.get("stage") == "W" and row.get("arch") == arch and row.get("arm") == "engine"
                  and row.get("width") in target_widths(arch) and row["log2_lr"] == carried and row["seed"] > 1
                  and terminal(row) and not math.isfinite(measured_loss(row, "test_loss")))


class RegretWalk(NamedTuple):
    status: str            # "PASS", "FAIL", or "MISSING" while ``look``'s runs or Δ are absent
    look: int              # the look that decided, or the one due (0 while Δ is pending)
    reason: str | None     # why it failed or waits; None on a pass
    carried: float | None  # the carried log2 lr
    found: dict | None     # `verdicts.regret_look`'s record at the deciding look, if evaluated


def regret_walk(rows, arch):
    """Gate 2.1's Engine test: walk the registered looks (`verdicts.DRIFT_LOOKS`) of `verdicts.regret_look` at the
    architecture's Δ on the W target widths; PASS at the first look showing every regret below Δ, FAIL on an invalid
    curve or the last look, MISSING while Δ or the due look's runs are absent."""
    try:
        delta = arch_tolerance(rows, arch)
    except Pending as error:
        return RegretWalk("MISSING", 0, str(error), None, None)
    except ValueError as error:
        return RegretWalk("FAIL", 0, str(error), None, None)
    prepare = _w_blocks(rows, arch, "engine")
    if diverged := _carried_divergence(rows, prepare, arch):    # a recorded divergence is final, whatever is still missing
        return RegretWalk("FAIL", 0, f"the carried lr diverged at a target width: {diverged}", None, None)
    for look in range(len(verdicts.DRIFT_LOOKS)):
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
    """P's seed-1 best lr and its two neighbours (the anchor) and {log2 lr: {seed: loss}} of the arm's runs."""
    curve = {}
    for row in rows:
        if row.get("stage") == "P" and row.get("arch") == arch and row.get("arm") == arm:
            if row["seed"] in curve.setdefault(row["log2_lr"], {}):
                raise ValueError(f"{arch} {arm}: P has two runs at log2 lr {row['log2_lr']}, seed {row['seed']}: {row['name']}")
            curve[row["log2_lr"]][row["seed"]] = measured_loss(row)
    name = f"{arch} {arm}"
    first = sorted(x for x, losses in curve.items() if 1 in losses)
    grid = sweep.half_grid(sweep.PROTOCOL["centres"][arch][arm], sweep.PROTOCOL["grid_points"]["P"])
    if not all(x in first for x in grid):
        raise Pending(f"{name}: P's seed-1 grid is incomplete")
    runs = [row for row in rows if row.get("stage") == "P" and row.get("arch") == arch and row.get("arm") == arm]
    index = first.index(best_lr(runs))
    if not 0 < index < len(first) - 1:
        if not all(x in first for x in sweep.extension_lrs("P", arch, arm, [row for row in runs if row["seed"] == 1])):
            raise Pending(f"{name}: P's seed-1 best point is a grid edge and its extension has not run")
        raise ValueError(f"{name}: P's seed-1 best point is a grid edge")
    return first[index - 1 : index + 2], curve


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


def compared_seeds(losses, count):
    """``losses`` at seeds 2..count + 1, the registered seeds of a comparison (seed 1 chose a grid point or an anchor, so
    its loss there is biased), None while one is missing."""
    seeds = range(2, count + 2)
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
    result = []
    for p in (Path(root) / "runs").glob("*/final.json"):
        row = json.loads(p.read_text())
        ExperimentIdentity.from_row(row)
        row["path"] = p.parent
        result.append(row)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--variant", choices=sweep.PROTOCOL["variants"], required=True)
    p.add_argument("--bench", action="store_true")
    a = p.parse_args(argv)
    from . import gates    # the gate table imports this module
    rows = [row for row in load_runs(a.root) if sweep.in_variant(a.variant, row)]
    out = Path(a.root) / "analysis" / a.variant
    out.mkdir(parents=True, exist_ok=True)
    plot_landscapes(rows, out)
    curves = {}
    for r in rows:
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
    targets, broken = {}, {}
    for arch in ("llama", "deepseek"):
        try:
            targets[arch] = target_losses(rows, arch, a.variant)
        except ValueError as error:    # e.g. a duplicate seed: that architecture's line, not a crash
            broken[arch] = error
    lines = ["# Transfer", ""] + [f"- {arch}: {error}." for arch, error in broken.items()]
    for arch, arms in targets.items():
        lines.extend(
            f"- {arch} {label}: mean {np.mean(list(values.values())):.6g} over {len(values)} seeds"
            for label, values in arms.items() if values
        )
    (out / "transfer.md").write_text("\n".join(lines) + "\n")
    target_lines = ["# Gates", "", "## Target results", ""]
    found = gates.inputs(("2.3", "2.4"), rows, a.root, a.variant)    # a line of a gate whose inputs are incomplete
    waiting = {number: gates.missing(gates.GATES[number], found) for number in ("2.3", "2.4")}    # is a diagnostic
    for arch in ("llama", "deepseek"):
        if arch in broken:
            target_lines.append(f"- {arch}: {broken[arch]}.")
            continue
        arms = targets[arch]
        try:
            design = arch_design(rows, arch)
        except Pending as error:
            target_lines.append(f"- {arch}: pending: {error}.")
            continue
        except ValueError as error:
            target_lines.append(f"- {arch}: undetermined: {error}.")
            continue
        delta, count = design["delta"], design["seeds"]
        target_lines.append(f"- {design_line(arch, design, a.variant)}.")
        engine = compared_seeds(arms["engine"], count)
        for number, name, label in [*(("2.3", *pair) for pair in gates.references(a.variant)),
                                    ("2.4", "β control", "beta control")]:
            reference = compared_seeds(arms[label], count)
            report = paired_report(engine, reference, delta) if engine and reference else "missing"
            label_text = f"diagnostic, gate {number} incomplete ({'; '.join(waiting[number])}): " if waiting[number] else ""
            target_lines.append(f"- {label_text}{arch} Engine vs {name}, seeds 2..{count + 1}: {report}.")
    target_lines += ["", "Tuning GPU-hours:"]
    target_lines += [
        f"- {arch} {arm}: {hours:.6g}" for (arch, arm), hours in sorted(tuning_gpu_hours(rows).items())
    ]
    (out / "gates.md").write_text("\n".join(target_lines) + "\n")
    exploratory = [row for row in rows if row.get("stage") in ("X", "XT")]
    lines = ["# Exploratory cross-architecture constants", ""]
    if not exploratory:
        lines.append("No exploratory results are available.")
    else:
        vectors = {}
        for arch in ("llama", "deepseek"):
            own = [r for r in exploratory if r.get("arch") == arch and r.get("transfer_source") == "own"]
            if own:
                vectors[arch] = json.loads(ExperimentIdentity.from_row(own[0]).role_lr)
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
            try:
                own = compared_seeds(seed_losses([r for r in exploratory if r.get("arch") == "deepseek" and r.get("transfer_source") == "own"]), count)
            except ValueError as error:
                lines.append(f"- own: {error}.")
            else:
                for source in ("llama-zero", "llama-retuned"):
                    runs = [r for r in exploratory if r.get("stage") == "X" and r.get("arch") == "deepseek" and r.get("transfer_source") == source]
                    try:
                        transferred = compared_seeds(seed_losses(transfer_point(runs, source)), count)
                    except ValueError as error:
                        lines.append(f"- {source}: {error}.")
                        continue
                    report = paired_report(transferred, own, delta) if own and transferred else (
                        "every seed-1 run diverged" if runs and not transfer_point(runs, source) else "missing"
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
