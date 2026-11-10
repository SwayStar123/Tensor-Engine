"""Fixed-horizon tuned-peak-lr sweep for the duration exponent gamma (todo P1.7), on CPU, over schedules and horizons.

Sweep: per (preset, width, schedule, T, seed) a half-octave grid of log2 peak lrs, placed at ``center - slope *
log2(T / 1000)`` and extended until every seed's best point has two grid points on each side (one json line per run,
resumable). ``--report``: optima of the seed-median and seed-mean curves with seed-bootstrap and jackknife slopes against
the engine's gamma, bend test and p23 predictions (experiments/duration_stats.py).

    python -m experiments.duration_gamma --steps 1000,2000,4000 --schedules cosine,linear,constant
    python -m experiments.duration_gamma --report --summary-out results/duration_gamma_summary.json
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from experiments.duration_stats import (
    DEFAULT_INTERVAL,
    HALF,
    LEVEL,
    MIN_SEEDS,
    MODE_MARGIN,
    false_alarm_bound,
    ENDPOINT,
    curve_report,
    gamma_of_q,
    mapped_percentiles,
    operating_point,
    power_study,
    q_of_gamma,
    schedule,
    trajectories,
)
from tensor_engine import derive_for, parameterize
from tensor_engine.calculus import BaseHyperparameters
from tensor_engine.sde import TrainingScale, Undetermined, parameter_schedules
from tensor_engine.geometry import PRESETS
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

KEY = ("preset", "width", "depth", "seq", "batch", "schedule", "steps", "seed", "log2_peak")
CELL = KEY[:7]
EVAL_BATCHES = EVAL_WINDOWS = 32


def load(path, repair=False):
    """Rows of a sweep file; a truncated last line is skipped with a warning (cut from the file with repair), a non-finite
    val counts as diverged."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        lines = f.read().splitlines(keepends=True)
    rows, end = [], 0
    for i, line in enumerate(lines):
        try:
            row = json.loads(line) if line.strip() else None
        except json.JSONDecodeError:
            if i < len(lines) - 1:
                raise
            print(f"warning: skipping truncated last line of {path}")
            if repair:
                os.truncate(path, end)
            break
        end += len(line)
        if row is not None:
            row["val"] = row["val"] if np.isfinite(row["val"]) else float("inf")
            rows.append(row)
    return rows


def _optimizer(preset, betas):
    return PRESETS[preset].optimizer.with_base(betas, BaseHyperparameters().eps)


@functools.lru_cache(maxsize=None)
def _derived(preset, betas=(0.9, 0.99)):
    geometry = PRESETS[preset]
    optimizer = _optimizer(preset, betas)
    graph = deep_transformer(stream=geometry.stream, modern=True)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    return geometry, graph, d, parameterize(d, optimizer, geometry.gauge)


def engine_gamma(preset):
    """The engine's duration exponent of the peak lr of ``preset``'s sweep (lr ~ tokens^-gamma at fixed horizon) under the
    weak-force training scale; ValueError if a parameter's lr is undetermined or the exponents differ."""
    geometry, _, d, _ = _derived(preset)
    schedules = parameter_schedules(d, geometry.optimizer, TrainingScale.weak_force())
    undetermined = [n for n, sch in schedules.items() if isinstance(sch.lr, Undetermined)]
    if undetermined:
        raise ValueError(f"{preset}: lr undetermined for {undetermined}: no engine gamma")
    gammas = {n: -float(sch.lr.get("tokens")) for n, sch in schedules.items()}
    if len(set(gammas.values())) > 1:
        raise ValueError(f"{preset}: the exponents differ across parameters: {gammas}")
    return next(iter(gammas.values()))


@functools.lru_cache(maxsize=None)
def _data(seq, eval_batches, eval_windows):
    """Train bytes and fixed val / test windows (seeded as gpt_long, the same split as geometry_presets.data)."""
    from experiments.tinystories import splits, windows

    split = splits(((False, 0.9), (True, 1.0)))
    rng = {name: np.random.default_rng(seed) for name, seed in (("val", 456), ("test", 123))}
    ev = {
        name: [windows(split[True], eval_windows, seq, rng[name], device="cpu") for _ in range(eval_batches)]
        for name in rng
    }
    return split[False], ev


def eta_at(key, t):
    """The sweep's lr before step t: linear warmup over T // 20 steps, then the schedule to 0 at T."""
    T = key["steps"]
    warm = max(1, T // 20)
    return (
        2 ** key["log2_peak"]
        * min(1.0, (t + 1) / warm)
        * float(schedule(key["schedule"], max(0, t - warm) / (T - warm)))
    )


def setup(key, betas=(0.9, 0.99)):
    """The sweep's model and engine groups (base lr 1: each group's lr is its ratio to the peak)."""
    from experiments.geometry_presets import BASE, BASE_DEPTH

    _, graph, d, rules = _derived(key["preset"], betas)
    torch.manual_seed(key["seed"])
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": key["width"], "depth": key["depth"]}, BASE_DEPTH))
    return model, param_groups(model, 1.0, optimizer=_optimizer(key["preset"], betas))


def train(key, hook=None):
    """One run through GraphModel + param_groups + EngineOptimizer; val / test are inf if the loss diverged.
    ``hook(t, model, opt, ratios, eta)`` runs before each step t (eta: its lr) and after the last (t = T)."""
    from experiments.tinystories import windows

    train_bytes, ev = _data(key["seq"], EVAL_BATCHES, EVAL_WINDOWS)
    model, groups = setup(key)
    ratio = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups)
    T = key["steps"]
    warm = max(1, T // 20)
    rng = np.random.default_rng(key["seed"])
    tail = []
    for t in range(T):
        eta = eta_at(key, t)
        if hook is not None:
            hook(t, model, opt, ratio, eta)
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = eta * r
        s = windows(train_bytes, key["batch"], key["seq"], rng, device="cpu")
        loss = loss_fn(model(s[:, :-1])[0], s[:, 1:])
        if not torch.isfinite(loss):
            return {"val": float("inf"), "test": float("inf"), "train": float("inf")}
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t >= T - warm:
            tail.append(loss.item())
    if hook is not None:
        hook(T, model, opt, ratio, eta_at(key, T))
    with torch.no_grad():
        scores = {
            w: float(np.mean([loss_fn(model(s[:, :-1])[0], s[:, 1:]).item() for s in ev[w]])) for w in ("val", "test")
        }
    return {**scores, "train": float(np.mean(tail))}


def _work(job):
    start = time.time()
    return {**job, **train(job), "seconds": round(time.time() - start, 1)}


def initial_grid(T, center, slope, points):
    c = round((center - slope * np.log2(T / 1000)) / HALF) * HALF
    return {c + HALF * k for k in range(-(points // 2), points - points // 2)}


def extension(grid, need=2):
    """Points to add below / above so the best of {log2 peak: val} has ``need`` grid points on each side (inf is worst)."""
    pts = sorted(grid)
    i = int(np.argmin([grid[p] for p in pts]))
    return [pts[0] - HALF * k for k in range(1, need - i + 1)] + [
        pts[-1] + HALF * k for k in range(1, need - (len(pts) - 1 - i) + 1)
    ]


def split_list(text, cast):
    return [cast(x) for x in text.split(",")]


def sweep(args):
    torch.set_num_threads(1)
    rows = load(args.sweep_out, repair=True)
    results = {tuple(r[k] for k in KEY): r for r in rows}
    seeds = split_list(args.seeds, int)
    start = {
        (p, w, args.depth, args.seq, args.batch, sch, T): initial_grid(T, args.center, args.slope, args.points)
        for p, w, sch, T in itertools.product(
            split_list(args.presets, str),
            split_list(args.widths, float),
            split_list(args.schedules, str),
            split_list(args.steps, int),
        )
    }
    limit = {cell: (min(g) - args.max_extend * HALF, max(g) + args.max_extend * HALF) for cell, g in start.items()}
    cells = {
        cell: set(g) | {r["log2_peak"] for r in rows if tuple(r[k] for k in CELL) == cell} for cell, g in start.items()
    }
    pool = (
        multiprocessing.get_context("spawn").Pool(args.workers, torch.set_num_threads, (1,))
        if args.workers > 1
        else None
    )
    while True:
        jobs = [
            {**dict(zip(CELL, cell)), "seed": s, "log2_peak": k}
            for cell, grid in cells.items()
            for k in sorted(grid)
            for s in seeds
        ]
        jobs = [j for j in jobs if tuple(j[f] for f in KEY) not in results]
        jobs.sort(key=lambda j: -j["steps"] * j["width"])  # longest first
        for rec in pool.imap_unordered(_work, jobs) if pool else map(_work, jobs):
            results[tuple(rec[k] for k in KEY)] = rec
            with open(args.sweep_out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        added = 0
        for cell, grid in cells.items():
            new = {
                k
                for s in seeds
                for k in extension({k: results[(*cell, s, k)]["val"] for k in grid})
                if limit[cell][0] <= k <= limit[cell][1]
            }
            grid |= new
            added += len(new)
        if not added:
            break
    if pool:
        pool.close()
    for cell, grid in cells.items():
        for s in seeds:
            if extension({k: results[(*cell, s, k)]["val"] for k in grid}):
                print(
                    f"UNBRACKETED {dict(zip(CELL, cell))} seed {s} after --max-extend {args.max_extend}: the median curve keeps it"
                )


def _grouped(rows):
    """[(cell, T, {seed: {peak: val}}, reasons)]: the shared exclusion reasons are fewer than MIN_SEEDS seeds and a seed
    another T of the cell has being absent."""
    runs = defaultdict(lambda: defaultdict(dict))  # (preset, width, schedule, T) -> seed -> {peak: val}
    for r in rows:
        runs[(r["preset"], r["width"], r["schedule"], r["steps"])][r["seed"]][r["log2_peak"]] = r["val"]
    cell_seeds = defaultdict(set)
    for (*cell, T), per_seed in runs.items():
        cell_seeds[tuple(cell)] |= set(per_seed)
    out = []
    for (*cell, T), per_seed in sorted(runs.items()):
        cell = tuple(cell)
        why = [f"{len(per_seed)} seeds < {MIN_SEEDS}"] if len(per_seed) < MIN_SEEDS else []
        if set(per_seed) != cell_seeds[cell]:
            why.append(f"seeds {sorted(cell_seeds[cell] - set(per_seed))} absent")
        out.append((cell, T, per_seed, why))
    return out


def median_curves(rows):
    """{(preset, width, schedule): ({T: (grid, seeds x grid vals)}, {T: reason excluded})}: the seeds' common grid points
    (per-seed extensions differ); a T is excluded whole for a shared reason (`_grouped`) or under 3 common points."""
    out = defaultdict(lambda: ({}, {}))
    for cell, T, per_seed, why in _grouped(rows):
        curves, excluded = out[cell]
        seeds = sorted(per_seed)
        grid = sorted(set.intersection(*(set(g) for g in per_seed.values())))
        if len(grid) < 3:
            why.append(f"{len(grid)} grid points common to all seeds < 3")
        if why:
            excluded[T] = "; ".join(why)
        else:
            curves[T] = (np.array(grid), np.array([[per_seed[s][g] for g in grid] for s in seeds]))
    return out


WARN_FALLBACK = 0.05


def interval_line(d):
    """Percentile, basic and jackknife-t intervals, bootstrap mean / bias (flagged), delete-one range and jackknife SE."""
    iv = lambda k: f"{k}[{d[k][0]:+.3f},{d[k][1]:+.3f}]"
    return (
        f"{iv('percentile')} {iv('basic')} {iv('jackknife_t')} boot mean {d['boot_mean']:+.3f} bias {d['bias']:+.3f}"
        f"{' BIAS > 1/4 OF PERCENTILE WIDTH' if d['bias_flag'] else ''}; jackknife {d['jack_range'][0]:+.3f}..{d['jack_range'][1]:+.3f} se {d['jack_se']:.3f}"
    )


def label(slope):
    return f"engine gamma (weak-force fixed-horizon rule, {slope:g})"


def slope_line(s, slope, kind="gamma"):
    return (
        f"  {kind} {s['label']:>11s}: {s['value']:+.3f}  "
        + interval_line(s)
        + f"  -> {'excludes' if s['excludes_0'] else 'includes'} 0, "
        f"{'excludes' if s['excludes_engine'] else 'includes'} engine gamma {slope:g}"
    )


def report_cell(args, curves, slope):
    """Prints and returns one cell's median- and mean-curve reports: optima, slopes, bend test (median only)."""
    Ts = sorted(curves)
    x, cs, n = np.log2(Ts), [curves[T] for T in Ts], len(curves[Ts[0]][1])
    m = curve_report(cs, x, slope, args.draws)
    for T, o, pf, fb, (grid, V), modes in zip(Ts, m["optima"], m["point_fallback"], m["fallback"], cs, m["modes"]):
        print(
            f"  T {T:6d}: median-curve log2 eta* {o:+.2f} ({n} seeds, bootstrap fallback to grid best {fb:.1%}{', POINT ESTIMATE FELL BACK' if pf else ''})"
        )
        print(
            f"           slow-mode runs (> {MODE_MARGIN} above seed-median) by log2 lr: "
            + " ".join(f"{g:g}:{c}" for g, c in zip(grid, modes))
        )
        if fb > WARN_FALLBACK:
            print(
                f"  WARNING T {T}: {fb:.1%} of bootstrap draws (> {WARN_FALLBACK:.0%}) had an unusable median-curve optimum and used the grid best"
            )
    for s in m["slopes"]:
        print(slope_line(s, slope))
    if "bend" in m:
        b = m["bend"]
        for key, kind in (("dSS", "delta_ss_intervals"), ("trend", "trend_intervals")):
            print(f"  bend {key:>5s}: " + interval_line(b[kind]))
        print(
            f"  bend (cap vs power law gamma {b['gamma_power']:.3f}, break T {b['break_T']:.0f}): dSS {b['delta_ss']:+.4f} p {b['p_delta_ss']:.3f}; "
            f"trend {b['trend']:+.3f} p {b['p_trend']:.3f} -> {'power law REJECTED' if b['rejects'] else 'power law not rejected'}"
        )
    else:
        print(f"  bend: {len(Ts)} usable Ts (< 4), cap against power law not tested")
    mean = curve_report(cs, x, slope, args.draws, reduce=np.mean, bend=False)
    lost = [T for T, pf in zip(Ts, mean["point_fallback"]) if pf]
    for T, o in zip(Ts, mean["optima"]):
        print(
            f"  T {T:6d}: mean-curve "
            + (
                "NO optimum (diverged runs or an unusable fit), no mean-curve slope"
                if T in lost
                else f"log2 eta* {o:+.2f}"
            )
        )
    if not lost:
        print(slope_line(next(s for s in mean["slopes"] if s["label"] == "full"), slope, "mean-curve gamma"))
    keep = lambda r: (
        {k: v for k, v in r.items() if k != "slopes"}
        | {"slopes": [{k: v for k, v in s.items() if k != "draws"} for s in r["slopes"]]}
    )
    return m, mean, {"Ts": Ts, "median": keep(m), "mean": keep(mean) if not lost else {"no_optimum_Ts": lost}}


def report(args):
    rows = load(args.sweep_out)
    if not rows:
        print(f"no rows in {args.sweep_out}")
    print(
        f"Estimand: the optimum of the seed-median loss curve, the typical run's optimum, not the expected-loss optimum p23 Theorems 5/7 concern "
        f"(they differ when the slow-mode rate depends on lr); the seed-mean curve's optimum is reported alongside.\n"
        f"Engine gamma: the weak-force convention (sigma fixed, A ~ sigma D^-1/2, noise dominant) is asserted by the engine, not derived.\n"
        f"Seed bootstrap (whole seeds, jointly across T), {args.draws} draws, {100 * (1 - LEVEL):.0f}% intervals (percentile, basic, jackknife-t with n - 1 df); "
        f"a verdict excludes a value only when all three do."
    )
    summary, full, bends = {}, {}, {}
    for (p, w, sch), (curves, excluded) in sorted(median_curves(rows).items()):
        slope = engine_gamma(p)
        print(f"\n{p} width {w:g} {sch}: {label(slope)}")
        for T, reason in excluded.items():
            print(f"  T {T:6d}: EXCLUDED, {reason}")
        entry = summary[f"{p}|{w:g}|{sch}"] = {"excluded": excluded, "engine_gamma": slope}
        if len(curves) < 3:
            print(f"  only {len(curves)} usable T (< 3): slope statistics need at least 3, none reported")
            continue
        m, _, entry_cell = report_cell(args, curves, slope)
        entry.update(entry_cell)
        full[(p, w, sch)] = next(s for s in m["slopes"] if s["label"] == "full")
        if "bend" in m:
            bends[(p, w, sch)] = m["bend"]["rejects"]
    summary = print_predictions(summary, full, bends)
    if args.summary_out:
        with open(args.summary_out, "w") as f:
            json.dump(summary, f, indent=1)


def print_predictions(summary, full, bends):
    """The p23 block per (preset, width) from the cosine full-range gamma, with intervals over the bootstrap draws."""
    for p, w in sorted({(p, w) for p, w, _ in full}):
        if (p, w, "cosine") not in full:
            continue
        g = full[(p, w, "cosine")]
        pred = {
            k: mapped_percentiles(g["value"], g["draws"], lambda x, f=f: f(q_of_gamma(x)) if x < 1 else float("nan"))
            for k, f in {
                "q": lambda q: q,
                "linear": lambda q: gamma_of_q(q, ENDPOINT["linear"]),
                "constant": lambda q: gamma_of_q(q, ENDPOINT["constant"]),
            }.items()
        }
        verdict = {
            True: "bend test REJECTS the power law: the full-range gamma is not one exponent, read the prediction with that caveat",
            False: "bend test does not reject the power law",
            None: "bend not tested",
        }[bends.get((p, w, "cosine"))]
        print(
            f"\n{p} width {w:g} p23 spectrum endpoint (conditional hypothesis) from full-range cosine gamma {g['value']:.3f}; {verdict}"
        )
        print(
            f"  q {pred['q'][0]:.3f} [{pred['q'][1]:.3f},{pred['q'][2]:.3f}] (value at the point gamma; interval over resampled gammas)"
        )
        for sch in ("linear", "constant"):
            m = full.get((p, w, sch))
            print(
                f"  gamma_{sch}: predicted {pred[sch][0]:.3f} [{pred[sch][1]:.3f},{pred[sch][2]:.3f}]  measured "
                + (f"{m['value']:.3f} [{m['ci'][0]:.3f},{m['ci'][1]:.3f}]" if m else "n/a")
            )
        summary[f"{p}|{w:g}|prediction"] = {"verdict": verdict, **{k: list(v) for k, v in pred.items()}}
    return summary


def power(args, rows):
    """Operating point of each selected cell, and false-alarm / discrimination / bias / bend rates of the verdicts at it."""
    for (p, w, sch), (curves, _) in sorted(median_curves(rows).items()):
        if args.cells and f"{p}:{w:g}:{sch}" not in args.cells.split(","):
            continue
        slope = engine_gamma(p)
        Ts = sorted(curves)
        x, cs = np.log2(Ts), [curves[T] for T in Ts]
        (op, shift_sd), points, n = operating_point(cs), len(cs[0][0]), len(cs[0][1])
        real = curve_report(cs, x, slope, args.power_draws)
        truths, cap = trajectories(real["optima"], x, slope)
        real_bias = next(s["bias"] for s in real["slopes"] if s["label"] == "full")
        print(
            f"\n{p} width {w:g} {sch}: {label(slope)}; operating point per T (curvature per octave^2, level / run noise sd, "
            f"slow-mode rate / size), {n} real seeds, {points} grid points"
        )
        for T, o in zip(Ts, op):
            print(
                f"  T {T:6d}: a {o['curvature']:.4f}  level sd {o['level_sd']:.4f}  sd {o['sd']:.4f}  slow {o['slow_rate']:.3f} / +{o['slow_size']:.3f}"
            )
        print(f"  seed shift sd (per-seed optimum offset shared across T, upper bound) {shift_sd:.3f} octaves")
        print(
            f"  models: power gamma {cap['gamma']:.3f}; cap C {cap['C']:+.2f} up to T_c {cap['T_c']:.0f}, then slope {slope:g}. "
            f"{args.power_reps} sweeps, {args.power_draws} draws"
        )
        bound = false_alarm_bound(args.power_reps)
        for k in sorted({n, *(int(v) for v in args.power_seeds.split(",") if v)}):
            res = power_study(op, shift_sd, x, truths, slope, k, points, args.power_reps, args.power_draws)
            for name, r in res.items():
                full = r["labels"].index("full")
                print(
                    f"  n {k:3d} truth {name:5s}: bend rejects {r['bend']:.2f}; full-slope bootstrap bias simulated {r['bias'][full]:+.4f}"
                    f" (real data at n {n}: {real_bias:+.4f})"
                )
                for lab, fa, d in zip(r["labels"], r["false_alarm"], r["discrimination"]):
                    print(
                        f"      {lab:>11s} false alarm {fa:.3f} discriminates from {r['other']} {d:.3f}"
                        + (
                            f"   MISCALIBRATED: false alarm > {bound:.3f}, the 99% bound of {LEVEL:.0%} at {args.power_reps} sweeps"
                            if fa > bound
                            else ""
                        )
                    )


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--power", action="store_true", help="operating point and power analysis of the report's verdicts")
    ap.add_argument("--power-seeds", default="", help="extra seed counts, besides the real one")
    ap.add_argument("--power-reps", type=int, default=200)
    ap.add_argument("--power-draws", type=int, default=300)
    ap.add_argument("--cells", default="", help="--power only: comma list of preset:width:schedule")
    ap.add_argument("--presets", default="mup")
    ap.add_argument("--widths", default="0.5,1")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", default="1000,2000,4000")
    ap.add_argument("--schedules", default="cosine,linear,constant")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--center", type=float, default=-7.0, help="log2 peak at T = 1000")
    ap.add_argument("--slope", type=float, default=0.36, help="grid centre moves by -slope per octave of T")
    ap.add_argument("--points", type=int, default=7)
    ap.add_argument(
        "--max-extend", type=int, default=8, help="most points added on a side, counted from the initial grid"
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--sweep-out", default="results/duration_gamma_sweep.jsonl")
    ap.add_argument("--summary-out", default=None)
    return ap


def main():
    args = parser().parse_args()
    if args.power:
        power(args, load(args.sweep_out))
    elif args.report:
        report(args)
    else:
        sweep(args)


if __name__ == "__main__":
    main()
