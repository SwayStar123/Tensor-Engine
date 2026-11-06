"""Analyze release landscapes and pre-registered gates."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import numpy as np

from . import paired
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
    gauge: str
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
            "batch_seqs", "gauge", "role_lr", "engine_hold_betas",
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
            config["batch_seqs"], config["gauge"],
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
    return {row["seed"]: measured_loss(row, field) for row in rows}


def target_losses(rows, arch):
    """Test losses {seed: loss} per PROTOCOL target arm of the finished or diverged runs; tuned SP is its best point's
    seeds."""
    arms = {label: [] for label in ("engine", "tuned sp", "sp-transfer", "mup-transfer", "beta control")}
    for row in rows:
        if row.get("stage") == "T" and row.get("arch") == arch and (row.get("finished") is True or row.get("diverged") is not None):
            arms[target_arm(row)].append(row)
    arms["tuned sp"] = best_point(arms["tuned sp"])    # none when its grid diverged everywhere (collect: 2.3 FAIL)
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
    """The best ± 1 parabola ax² + bx + c of a curve: its minimum's index, a and b."""
    i = interior_minimum(ys)
    if i is None:
        raise ValueError("the curve lacks a finite interior minimum")
    a, b, _ = np.polyfit(np.asarray(xs[i - 1 : i + 2]), np.asarray(ys[i - 1 : i + 2]), 2)
    return i, float(a), float(b)


def parabola_optimum(xs, ys):
    i, a, b = parabola_fit(xs, ys)
    return -b / (2 * a) if a > 0 else float(xs[i])    # a flat top: the grid point


def curvature(xs, ys):
    """κ = 2a of the best ± 1 parabola: the loss curvature in nats per octave²."""
    return 2 * parabola_fit(xs, ys)[1]


def drift_slope(sizes, optima):
    return float(np.polyfit(np.log2(sizes), optima, 1)[0])


def proxy_curve(rows, arch, arm):
    """P's val loss {log2 lr: {seed: loss}} of one arm (μP gauge)."""
    curve = {}
    for row in rows:
        if row.get("stage") == "P" and row.get("arch") == arch and row.get("arm") == arm:
            curve.setdefault(row["log2_lr"], {})[row["seed"]] = measured_loss(row)
    if not curve:
        raise ValueError(f"no P runs of {arch} {arm}")
    return curve


def first_seeds(losses, count):
    """``losses`` at seeds 1..count (the registered seeds of a comparison), None while one is missing."""
    seeds = range(1, count + 1)
    return {seed: losses[seed] for seed in seeds} if all(seed in losses for seed in seeds) else None


def arch_tolerance(rows, arch):
    """The architecture's Δ = κ̂h²/8, κ̂ from the seed-averaged curve of P's Engine; ValueError when it has none."""
    curve = proxy_curve(rows, arch, "engine")
    xs = sorted(curve)
    try:
        kappa = curvature(xs, [float(np.mean(list(curve[x].values()))) for x in xs])
    except ValueError as error:
        raise ValueError(f"{arch} has no tolerance: P's Engine curve {error}") from error
    delta = paired.tolerance(kappa)
    if delta is None:
        raise ValueError(f"{arch} has no tolerance: P's Engine curvature is {kappa:.4g} (not positive)")
    return delta


def arm_spread(rows, arch, arm):
    """σ̂: the across-seed sd of P's val loss, pooled over the seed-1 best point and its two neighbours."""
    curve = proxy_curve(rows, arch, arm)
    xs = sorted(curve)
    anchor = best_lr([row for row in rows if row.get("stage") == "P" and row.get("arch") == arch and row.get("arm") == arm])
    if anchor is None:
        raise ValueError(f"{arch} {arm}: no seed-1 P run")
    index = xs.index(anchor)
    if not 0 < index < len(xs) - 1:
        raise ValueError(f"{arch} {arm}: P's seed-1 best point is a grid edge")
    seeds = set(sweep.PROTOCOL["seeds"])
    variances = []
    for x in xs[index - 1 : index + 2]:
        if set(curve[x]) < seeds or not all(math.isfinite(loss) for loss in curve[x].values()):
            raise ValueError(f"{arch} {arm}: P at log2 lr {x} lacks finite losses of seeds {sorted(seeds)}")
        variances.append(float(np.var(list(curve[x].values()), ddof=1)))
    return math.sqrt(sum(variances) / len(variances))


def arch_seed_count(rows, arch):
    """The power rule's seed count of the architecture's paired comparisons; ValueError when it has none."""
    delta = arch_tolerance(rows, arch)
    spread = math.sqrt(2) * max(arm_spread(rows, arch, arm) for arm in ("engine", "sp"))    # the per-seed difference's sd
    try:
        return paired.seed_count(delta, spread)
    except ValueError as error:
        raise ValueError(f"{arch} has no seed count: {error}") from error


def paired_report(losses, reference, delta):
    """One line: the paired mean gap, its 90% interval, Δ and the two verdicts."""
    d = paired.differences(losses, reference)
    gap = (
        "a diverged seed" if not all(math.isfinite(x) for x in d)
        else "gap {:+.4g}, 90% interval [{:.4g}, {:.4g}]".format(sum(d) / len(d), *paired.interval(d))
    )
    return (
        f"{gap}; Δ {delta:.4g}; matches: {'yes' if paired.equivalent(losses, reference, delta) else 'no'}; "
        f"not worse by Δ: {'yes' if paired.non_inferior(losses, reference, delta) else 'no'}"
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
        optimum = math.nan if interior_minimum(ys) is None else parabola_optimum(xs, ys)
        opt.append((*key.__dict__.values(), optimum))
    with (out / "optima.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*ExperimentIdentity.__dataclass_fields__, "log2_lr_optimum"])
        w.writerows(opt)
    targets = {arch: target_losses(rows, arch) for arch in ("llama", "deepseek")}
    lines = ["# Transfer", ""]
    for arch, arms in targets.items():
        lines.extend(
            f"- {arch} {label}: mean {np.mean(list(values.values())):.6g} over {len(values)} seeds"
            for label, values in arms.items() if values
        )
    (out / "transfer.md").write_text("\n".join(lines) + "\n")
    target_lines = ["# Gates", "", "## Target results", ""]
    for arch, arms in targets.items():
        try:
            delta, count = arch_tolerance(rows, arch), arch_seed_count(rows, arch)
        except ValueError as error:
            target_lines.append(f"- {arch}: undetermined: {error}.")
            continue
        engine, sp = first_seeds(arms["engine"], count), first_seeds(arms["tuned sp"], count)
        if engine and sp:
            target_lines.append(f"- {arch} Engine vs tuned SP, seeds 1..{count}: {paired_report(engine, sp, delta)}.")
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
        for gauge in ("mup", "unit"):
            vectors = {}
            for arch in ("llama", "deepseek"):
                own = [r for r in exploratory if r.get("arch") == arch and r.get("gauge") == gauge and r.get("transfer_source") == "own"]
                if own:
                    vectors[arch] = json.loads(ExperimentIdentity.from_row(own[0]).role_lr)
            shifts = {role: math.log2(vectors["deepseek"][role] / vectors["llama"][role]) for role in vectors.get("llama", {}) if role in vectors.get("deepseek", {})}
            if shifts:
                lines.append(f"- {gauge} role shifts (octaves): " + ", ".join(f"{role}={value:.6g}" for role, value in sorted(shifts.items())))
                lines.append(f"- {gauge} H1 sum: {sum(abs(value) for value in shifts.values()):.6g}")
        try:
            delta, count = arch_tolerance(rows, "deepseek"), arch_seed_count(rows, "deepseek")
        except ValueError as error:
            lines.append(f"- transfer gaps undetermined: {error}.")
        else:
            for gauge in ("mup", "unit"):
                own = first_seeds(seed_losses([r for r in exploratory if r.get("arch") == "deepseek" and r.get("gauge") == gauge and r.get("transfer_source") == "own"], "test_loss"), count)
                for source in ("llama-zero", "llama-retuned"):
                    runs = [r for r in exploratory if r.get("stage") == "X" and r.get("arch") == "deepseek" and r.get("gauge") == gauge and r.get("transfer_source") == source]
                    transferred = first_seeds(seed_losses(best_point(runs), "test_loss"), count)
                    if own and transferred:
                        lines.append(f"- {gauge} {source} vs own, seeds 1..{count}: {paired_report(transferred, own, delta)}.")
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
