"""Variance of gate 2.1's per-width lr vertices and cross-width slope under three seed designs, CPU Llama, engine arm.

Designs: independent (every run its own randomness), registered (seed s at every width and lr: CRN across lr, common
data across widths, init not nested), coupled (registered plus `RunConfig.nested_init`).  Runs go through
`release.train.main`; the data is a fixed random sparse Markov chain written in `Shards`' format.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from experiments import coupled_widths, verdicts
from experiments import coupling_stats as cs
from experiments.release import analyze, sweep

ROOT = Path(__file__).parents[1] / "results" / "coupled_optimum"
DESIGNS = ("independent", "registered", "coupled")
WIDTHS = (32, 64, 128)
# PROTOCOL's half-octave step; pilot (1 seed, 1-octave grid) vertices at widths 32/64/128 were -3.4/-3.8/-4.2, so
# -5.25..-2.25 keeps every width's seeds off the edge by at least two points
GRID = tuple(-3.75 + 0.5 * i for i in range(-3, 4))
DOUBLINGS = 2    # PROTOCOL Llama D: widths 32..128
TAU = verdicts.drift_tolerance(DOUBLINGS)
CALIBRATION_LEVEL = 0.05
REPS = 4000
DEPTH, VOCAB, SEQ, BATCH, STEPS = 2, 256, 32, 16, 200
HEAD_DIM = 8    # width 32 then has the 4 heads GQA kv_heads = heads // 4 needs to scale
SUCCESSORS = 16    # a state non-zero transitions: the source entropy is below log 16 nats
SPLITS = {"train": 1 << 19, "val": 1 << 15, "test": 1 << 15}


def write_data(directory=ROOT / "data"):
    """The fixed source (law drawn from seed 0) as manifest.json plus one uint16 shard per split."""
    directory = Path(directory)
    if (directory / "manifest.json").exists():
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    nxt = np.stack([rng.choice(VOCAB, SUCCESSORS, replace=False) for _ in range(VOCAB)])
    cum = rng.dirichlet(np.ones(SUCCESSORS), VOCAB).cumsum(1)
    splits = {}
    for name, count in SPLITS.items():
        draws, tokens = rng.random(count), np.empty(count, dtype="<u2")
        tokens[0] = rng.integers(VOCAB)
        for t in range(1, count):
            state = tokens[t - 1]
            tokens[t] = nxt[state, min(int(np.searchsorted(cum[state], draws[t])), SUCCESSORS - 1)]
        tokens.tofile(directory / f"{name}.bin")
        splits[name] = [{"file": f"{name}.bin"}]
    (directory / "manifest.json").write_text(json.dumps({"dtype": "uint16", "splits": splits}))
    return directory


def run_seed(design, k, j, seed):
    """The training seed of seed ``seed`` at width index ``k`` and lr index ``j``."""
    return seed + 1000 * k + 100000 * j if design == "independent" else seed


def config(design, width, lr, seed, k, j, data):
    tokens = STEPS * BATCH * SEQ
    # base_config sizes a 64-head_dim Llama for its resource plan, which these widths overrule below
    c = sweep.base_config("small", "W", "llama", "engine", 64, DEPTH, lr, run_seed(design, k, j, seed), tokens=tokens)
    c.update(
        width=width, name=f"{design}-d{width}-lr{lr:g}-s{seed}", vocab=VOCAB, seq=SEQ, head_dim=HEAD_DIM,
        trace_axes={"width": [min(WIDTHS), 2 * min(WIDTHS)], "depth": [1, 2]}, batch_seqs=BATCH, micro_seqs=BATCH,
        reference={"batch_seqs": BATCH, "tokens": tokens}, mup_base_width=min(WIDTHS), eval_every=0,
        eval_tokens=SPLITS["val"], final_eval_tokens=SPLITS["val"], data_dir=str(data), compile=False,
        act_ckpt=False, parallel="ddp", ckpt_minutes=0, nodes=1, nested_init=design == "coupled",
    )
    return c


def run_one(job):
    """Train one config through `release.train.main`; returns (key, final val loss, wall seconds)."""
    import time
    import torch
    from experiments.release import train
    torch.set_num_threads(1)
    key, path = job
    start = time.monotonic()
    train.main(path)
    final = json.loads((train._root() / "runs" / Path(path).stem / "final.json").read_text())
    return key, final["val_loss"], time.monotonic() - start


def measure(designs, seeds, grid, widths, workers, out):
    data = write_data()
    os.environ["RELEASE_ROOT"] = str(ROOT / "root")
    configs = ROOT / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    jobs, losses, done = [], {}, 0
    for design, (k, width), (j, lr), seed in product(designs, enumerate(widths), enumerate(grid), range(1, seeds + 1)):
        c = config(design, width, lr, seed, k, j, data)
        path = configs / f"{c['name']}.json"
        path.write_text(json.dumps(c))
        final = Path(os.environ["RELEASE_ROOT"]) / "runs" / c["name"] / "final.json"
        key = (design, width, lr, seed)
        if final.exists():
            losses[key] = json.loads(final.read_text())["val_loss"]
        else:
            jobs.append((key, str(path)))
    with mp.get_context("spawn").Pool(workers) as pool:
        for key, loss, seconds in pool.imap_unordered(run_one, jobs):
            losses[key] = loss
            done += 1
            print(f"{key} val {loss} ({seconds:.1f}s, {done}/{len(jobs)})", flush=True)
    record = {"widths": list(widths), "grid": list(grid), "seeds": seeds, "designs": {}}
    for design in designs:
        record["designs"][design] = {
            "losses": {str(w): {str(lr): [losses[design, w, lr, s] for s in range(1, seeds + 1)] for lr in grid}
                       for w in widths}}
        record["designs"][design].update(estimates(record, design))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(record, indent=1))
    return record


def vertex(grid, ys):
    """(vertex, offset, False), or (None, None, True) where the curve's minimum is on the grid edge."""
    try:
        return (*analyze.parabola_fit(grid, ys), False)
    except ValueError:
        return None, None, True


def bounds(axis, fits):
    """`drift_bounds` of (vertex, offset) fits."""
    return verdicts.drift_bounds(axis, [v for v, _ in fits], [d for _, d in fits])


def estimates(record, design):
    """Per-seed vertices (+ edge flags) and slopes, the seed-mean-curve vertex per width and its drift bounds."""
    grid, widths = record["grid"], record["widths"]
    axis = [math.log2(w) for w in widths]
    cube = np.array([[record["designs"][design]["losses"][str(w)][str(lr)] for lr in grid] for w in widths], dtype=float)
    cube = np.where(np.isnan(cube), np.inf, cube)    # width, lr, seed; a diverged run is the worst loss
    vertices = [[vertex(grid, cube[i, :, s]) for s in range(cube.shape[2])] for i in range(len(widths))]
    slopes = []
    for s in range(cube.shape[2]):
        fits = [vertices[i][s] for i in range(len(widths))]
        slopes.append(None if any(edge for *_, edge in fits) else
                      verdicts.weighted_line(axis, [v for v, _, _ in fits], [d for _, d, _ in fits]).slope)
    mean_fits = [vertex(grid, cube[i].mean(axis=1)) for i in range(len(widths))]
    return {
        "vertices": [[{"vertex": v, "offset": d, "edge": e} for v, d, e in row] for row in vertices],
        "slopes": slopes,
        "mean_curve_vertex": [{"vertex": v, "offset": d, "edge": e} for v, d, e in mean_fits],
        "drift_bounds": None if any(e for *_, e in mean_fits) else bounds(axis, [(v, d) for v, d, _ in mean_fits]),
    }


def design_statistics(record, design):
    """One design's vertex statistics over the seeds with every vertex interior (``excluded``: the others, never
    dropped silently): per-width variance, cross-width correlation, the per-seed slope (`verdicts.weighted_line` at the
    seed-mean offsets, so the weights are fixed and the t is exact, as `cs.drift_tost`) and its TOST at τ."""
    data, axis = record["designs"][design], [math.log2(w) for w in record["widths"]]
    cells = np.array([[x["edge"] for x in row] for row in data["vertices"]]).T    # seeds x widths
    interior = ~cells.any(axis=1)
    if interior.sum() < 3:
        return {"seeds": int(interior.sum()), "excluded": int((~interior).sum()),
                "reason": "fewer than 3 seeds with every vertex interior"}
    vertices, offsets = ([[row[s][key] for row in data["vertices"]] for s in np.flatnonzero(interior)]
                         for key in ("vertex", "offset"))
    vertices, offsets = np.array(vertices), np.array(offsets).mean(axis=0)
    sigma, corr = cs.covariance(vertices)
    tost = cs.drift_tost(axis, vertices, offsets, TAU)
    return {"seeds": len(vertices), "excluded": int((~interior).sum()), "axis": axis, "offsets": offsets, "sigma": sigma,
            "variance": np.diag(sigma), "correlation": corr, "mean_correlation": coupled_widths.mean_correlation(corr),
            "slope_variance": tost["spread"] ** 2, "tost": tost,
            "count": coupled_widths.counted(cs.drift_count, "", TAU, tost["spread"], verdicts.LEVEL)}


def analyse(record, reps=REPS, seed=0):
    """{design: `design_statistics`, "reduction": slope-variance factors, "calibration": ...} of a record. The
    calibration is `cs.drift_rates` (naive `verdicts.drift_bounds` vs the per-seed TOST) on the coupled design's
    measured vertex covariance at slope ±TAU, level CALIBRATION_LEVEL, at its seed count."""
    out = {design: design_statistics(record, design) for design in record["designs"]}
    ok = {d: s["slope_variance"] for d, s in out.items() if "sigma" in s}
    out["reduction"] = coupled_widths.reductions(ok)
    out["calibration"] = None
    if "coupled" in ok:
        c, rng = out["coupled"], np.random.default_rng(seed)
        out["calibration"] = {sign * TAU: cs.drift_rates(c["sigma"], c["axis"], c["offsets"], sign * TAU, TAU, c["seeds"],
                                                         CALIBRATION_LEVEL, reps, rng) for sign in (1, -1)}
    return out


def render(result):
    """The markdown table of `analyse`'s data (a row per design) with the slope-variance factors and calibration."""
    rows = []
    for design, s in result.items():
        if design in ("reduction", "calibration"):
            continue
        if "sigma" not in s:
            rows.append([design, s["seeds"], s["excluded"], s["reason"], *["-"] * 5])
            continue
        factor = " / ".join(f"{k} {v:.2f}" for k, v in result["reduction"].items()) if design == "coupled" else "-"
        low, high = s["tost"]["bounds"]
        rows.append([design, s["seeds"], s["excluded"], f"{s['mean_correlation']:.2f}", f"{s['slope_variance']:.3g}",
                     factor, f"[{low:.3f}, {high:.3f}]", s["tost"]["fixed"], s["count"]["n"] or s["count"]["reason"]])
    lines = [f"Drift tolerance tau = {TAU:g} (PROTOCOL Llama D = {DOUBLINGS} doublings); seeds with an edge vertex are "
             "excluded from every per-seed statistic.", "",
             coupled_widths.table(["design", "seeds used", "edge seeds excluded", "mean corr", "slope var",
                                   "reduction", "slope 90% bounds", "fixed", "drift n"], rows)]
    if result["calibration"]:
        lines += ["", f"Calibration (coupled covariance, level {CALIBRATION_LEVEL}): rate of declaring fixed at slope "
                  "+-tau (should not exceed the level)"]
        for slope, rates in result["calibration"].items():
            lines.append(f"- slope {slope:+g}: " + ", ".join(f"{k} {r:.3f}+-{se:.3f}" for k, (r, se) in rates.items()))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--analyse", help="print the tables of this record JSON; nothing is measured")
    p.add_argument("--reps", type=int, default=REPS, help="calibration draws")
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--out", default=str(ROOT / "llama.json"))
    p.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--grid", type=float, nargs="+", default=list(GRID))
    p.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    args = p.parse_args()
    record = (json.loads(Path(args.analyse).read_text()) if args.analyse
              else measure(args.designs, args.seeds, args.grid, args.widths, args.workers, args.out))
    print(render(analyse(record, args.reps)))


if __name__ == "__main__":
    main()
