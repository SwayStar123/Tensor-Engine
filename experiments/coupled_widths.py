"""Gate 1a.1's measurement under three seed designs: per-seed RMS at every width with independent, registered and
coupled (nested init, common data) randomness across widths."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import numpy as np
import torch

from experiments import coupling_stats as cs
from experiments.release import coord
from experiments.release.arms import predicted
from experiments.release.coord import (ARCHS, ARMS, STEPS, WIDTHS, _config, _publish, append_sample, criteria,
                                       gated_positions, load_checkpoint, run_sample)
from experiments.release.train import git_commit, git_edits

CALIBRATION_LEVEL = 0.05    # the calibration's rejection-rate level: at `coord.test_level`'s tiny level Monte Carlo is too coarse
REPS = 4000

# design: (seed of the k-th width from the nominal seed, nested init)
DESIGNS = {
    "independent": (lambda seed, k: seed + 1000 * k, False),
    "registered": (lambda seed, k: seed, False),
    "coupled": (lambda seed, k: seed, True),
}


def measure_designs(args, widths, seeds, designs, checkpoint, done):
    """{design: criteria rows}: every (design, arm, width, seed) sample measured as coord.main does, checkpointed."""
    rows = {design: [] for design in designs}
    for arm in ARMS:
        args.log2_lr = -8 if arm == "engine" else -10
        traced, derivation = predicted(_config(args, args.arch, arm, widths[0], 1, widths))
        positions = gated_positions(_config(args, args.arch, arm, widths[0], 1, widths), traced)
        for design in designs:
            seed_at, nested = DESIGNS[design]
            rms = {}
            for k, width in enumerate(widths):
                samples = []
                for seed in seeds:
                    key = (f"{design}/{arm}", width, seed)
                    if key not in done:
                        cfg = replace(_config(args, args.arch, arm, width, seed_at(seed, k), widths),
                                      nested_init=nested)
                        done[key] = run_sample(args, cfg, traced, positions)
                        append_sample(checkpoint, key, done[key])
                    samples.append(done[key])
                rms[width] = {name: [sample[name] for sample in samples] for name in samples[0]}
            rows[design] += criteria(arm, derivation, widths, rms, args.steps)
    return rows


def log_rms(row, widths):
    """The row's log RMS, seeds x widths, or None where an RMS is not positive."""
    rms = np.array([row["rms"][str(width)] for width in widths], dtype=float).T
    return np.log(rms) if (rms > 0).all() else None


def mean_correlation(corr):
    """The mean off-diagonal entry of a correlation matrix."""
    width = len(corr)
    return float((corr.sum() - width) / (width * (width - 1)))


def reductions(values):
    """{"independent/coupled", "registered/coupled"}: each design's ``values`` (per design: a number or an array of
    variances) over the coupled design's, for those present."""
    if "coupled" not in values:
        return {}
    return {f"{design}/coupled": np.asarray(values[design]) / np.asarray(values["coupled"])
            for design in ("independent", "registered") if design in values}


def table(header, rows):
    """A markdown table of ``rows`` (lists of cells)."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def log_statistics(logs, widths):
    """Seed covariance of a seeds x widths matrix of log RMS: per-width variance, correlation (mean off-diagonal),
    and the variance of each successive difference and of the OLS log-slope over the width ratios."""
    sigma, corr = cs.covariance(logs)
    contrasts = np.hstack([cs.difference_contrasts(len(widths)), cs.slope_contrast([w / widths[0] for w in widths])])
    var = cs.variances(sigma, contrasts)
    return {"variance": np.diag(sigma), "correlation": corr, "mean_correlation": mean_correlation(corr),
            "differences": var[:-1], "slope": float(var[-1])}


def counted(count, reason, *args):
    """{"n", "reason"}: ``count(*args)``, with why there is none (``reason``, or the error's) where it gives None."""
    try:
        n = count(*args)
    except (ValueError, np.linalg.LinAlgError) as error:
        return {"n": None, "reason": str(error)}
    return {"n": n, "reason": None if n is not None else reason}


def fit_statistics(fit, rms, level):
    """One design's view of a low-side ``fit`` of its per-seed ``rms`` (seeds x widths): the relative covariance
    (y / mean, y = RMS^power), the lack-of-fit numerator trace tr(QᵀΣQ) and the implied seed counts at ``level``."""
    y = np.asarray(rms, dtype=float) ** fit["power"]
    mean = y.mean(axis=0)
    sigma, _ = cs.covariance(y / mean)
    q = cs.lack_of_fit_basis(fit["exponents"], fit["ratios"], mean)
    return {"sigma": sigma, "trace": float(np.trace(q.T @ sigma @ q)),
            "t_count": counted(cs.t_count, "", fit["a"], fit["se"] * math.sqrt(len(y)), level),
            "decay_naive": counted(cs.naive_decay_count, "the decay is lost in the law's span or within the remainder",
                                   fit, level),
            "decay_hotelling": counted(cs.decay_count, "the decay's noncentrality is within the null's bound",
                                       fit, sigma, level)}


def calibrate(fit, sigma, n, reps, rng):
    """`cs.lack_of_fit_rates` on the law's mean curve at the measured covariance and seed count, at CALIBRATION_LEVEL."""
    power = fit["power"]
    e = fit["exponents"][0] / power
    drops = [e - x / power for x in fit["exponents"][1:]]
    try:
        return cs.lack_of_fit_rates(sigma, fit["curve"], e, power, drops, fit["ratios"], n, CALIBRATION_LEVEL, reps, rng)
    except ValueError:    # fewer seeds than lack-of-fit df: Hotelling has no test
        return None


def analyse(record, reps=REPS, seed=0):
    """{"levels", "rows": {(arm, quantity, tensor): ...}} of a record: per gated row and design the log-RMS statistics,
    the reduction factors of the slope and differences, and per low-side fit the lack-of-fit trace, its factors, the
    implied seed counts at the design's `coord.test_level` of its fits (conformance tests not counted) and the
    coupled design's calibration. Rows undetermined or with a non-positive RMS are skipped."""
    widths, designs = record["widths"], record["designs"]
    rng = np.random.default_rng(seed)
    levels = {design: coord.test_level(coord.n_fits(data["criteria"])) for design, data in designs.items()}
    out = {}
    for rows in zip(*(data["criteria"] for data in designs.values())):
        by_design = dict(zip(designs, rows))
        logs = {design: log_rms(row, widths) for design, row in by_design.items()}
        if any(row["undetermined"] for row in rows) or any(value is None for value in logs.values()):
            continue
        stats = {design: log_statistics(value, widths) for design, value in logs.items()}
        entry = out[rows[0]["arm"], rows[0]["quantity"], rows[0]["tensor"]] = {
            "designs": stats,
            "slope_reduction": reductions({d: s["slope"] for d, s in stats.items()}),
            "difference_reduction": reductions({d: s["differences"] for d, s in stats.items()}),
            "fits": []}
        for fits in zip(*(row["low_side"] for row in rows)):
            by_fit = {design: fit_statistics(fit, np.array([row["rms"][str(w)] for w in widths]).T, levels[design])
                      for design, fit, row in zip(designs, fits, rows)}
            first = fits[0]
            coupled = by_fit.get("coupled")
            entry["fits"].append({
                "designs": by_fit, "trace_reduction": reductions({d: f["trace"] for d, f in by_fit.items()}),
                "calibration": coupled and calibrate(first, coupled["sigma"], len(by_design["coupled"]["rms"][str(widths[0])]),
                                                     reps, rng)})
    return {"levels": levels, "calibration_level": CALIBRATION_LEVEL, "reps": reps, "rows": out}


def _cell(values):
    return "/".join("-" if value is None else f"{value:.3g}" for value in values)


def render(result):
    """The markdown table of `analyse`'s data (one line per gated row and fit: coupled correlation, variance
    reduction factors independent/coupled and registered/coupled, seed counts per independent/registered/coupled design,
    calibrated rejection rates on the law) and the reasons counts are missing."""
    header = ["arm", "quantity", "tensor", "corr (coupled)", "slope x ind/reg", "diff x ind/reg", "LoF x ind/reg",
              "t n i/r/c", "decay n naive i/r/c", "decay n Hotelling i/r/c", "level naive/Hotelling"]
    lines, notes = [], []
    for (arm, quantity, tensor), row in result["rows"].items():
        coupled = row["designs"].get("coupled")
        factors = [_cell(r.values()) for r in (row["slope_reduction"], {k: v.mean() for k, v in
                                                                      row["difference_reduction"].items()})]
        for fit in row["fits"] or [None]:
            counts, rates = ["-"] * 4, "-"
            if fit:
                designs = fit["designs"]
                counts = [_cell(fit["trace_reduction"].values())] + [
                    "/".join("-" if d not in designs or designs[d][name]["n"] is None else str(designs[d][name]["n"])
                             for d in DESIGNS) for name in ("t_count", "decay_naive", "decay_hotelling")]
                if fit["calibration"]:
                    rates = " / ".join(f"{r:.3f}±{se:.3f}" for r, se in fit["calibration"].values())
                for d, f in designs.items():
                    notes += [f"{arm} {quantity} {tensor} {d} {name}: {f[name]['reason']}"
                              for name in ("t_count", "decay_naive", "decay_hotelling") if f[name]["reason"]]
            lines.append([arm, quantity, tensor, "-" if coupled is None else f"{coupled['mean_correlation']:.2f}",
                          factors[0], factors[1], *counts, rates])
    levels = ", ".join(f"{d} {level:.2g}" for d, level in result["levels"].items())
    return "\n".join([
        f"Seed counts at each design's `coord.test_level` ({levels}; conformance tests not counted); factors are "
        "variance ratios independent/coupled then registered/coupled (diff x: mean over successive differences); "
        f"calibration: rejection rate on the law at level {result['calibration_level']}, {result['reps']} reps.",
        "", table(header, lines), "", *[f"- {note}" for note in notes]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyse", help="print the tables of this output JSON; nothing is measured")
    parser.add_argument("--reps", type=int, default=REPS, help="calibration draws")
    parser.add_argument("--arch", choices=ARCHS)
    parser.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    parser.add_argument("--seeds", type=int, help="seeds 1..N")
    parser.add_argument("--designs", default=",".join(DESIGNS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.analyse:
        print(render(analyse(json.loads(Path(args.analyse).read_text()), args.reps)))
        return 0
    if not (args.arch and args.seeds and args.out):
        parser.error("--arch, --seeds and --out are required to measure")
    output = Path(args.out)
    if output.exists():     # published atomically: an existing output is complete
        return 0
    widths = [int(value) for value in args.widths.split(",")]
    designs = args.designs.split(",")
    unknown = sorted(set(designs) - set(DESIGNS))
    if unknown:
        parser.error(f"unknown designs {unknown}")
    seeds = range(1, args.seeds + 1)
    checkpoint = output.with_name(output.name + ".partial.jsonl")
    identity = {"arch": args.arch, "widths": widths, "steps": args.steps, "seeds": list(seeds), "designs": designs,
                "device": args.device, "commit": git_commit(), "edits": git_edits()}
    done = load_checkpoint(checkpoint, identity, parser)
    rows = measure_designs(args, widths, seeds, designs, checkpoint, done)
    record = {key: identity[key] for key in ("arch", "widths", "steps", "seeds", "device")}
    record["designs"] = {design: {"criteria": rows[design]} for design in designs}
    print(render(analyse(record, args.reps)))
    _publish(output, json.dumps(record, indent=2) + "\n")
    checkpoint.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
