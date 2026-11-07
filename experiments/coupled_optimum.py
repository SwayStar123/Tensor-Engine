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
from experiments.release import analyze, sweep, train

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


def check_scheme(seeds, grid, widths):
    """`run_seed`'s seed s + 1000 k + 100000 j is unique per run only below these bounds."""
    if seeds >= 1000 or len(grid) > 100 or len(widths) > 100:
        raise ValueError(f"run seeds collide: {seeds} seeds (< 1000), {len(grid)} lrs and {len(widths)} widths (<= 100)")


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


def identity():
    """What the runs under `ROOT / "root"` depend on besides their configs: the code and the data law."""
    return {"commit": train.git_commit(), "edits": train.git_edits(), "data_law_seed": 0, "successors": SUCCESSORS,
            "splits": SPLITS, "vocab": VOCAB, "seq": SEQ, "depth": DEPTH, "batch": BATCH, "steps": STEPS,
            "head_dim": HEAD_DIM}


def check_identity(root, current):
    """Write ``current`` to ``root``'s identity file, or refuse where runs exist that another code or setup made."""
    path = root / "identity.json"
    if None in (current["commit"], current["edits"]):
        raise ValueError("git cannot tell this code, so earlier runs cannot be checked against it")
    if path.exists():
        stored = json.loads(path.read_text())
        if stored != current:
            raise ValueError(f"{path} holds {stored}, not this run's {current}: use another root or delete it")
    elif (root / "runs").exists():
        raise ValueError(f"{root / 'runs'} holds runs without {path}: their code is unknown; delete them")
    else:
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=1))


def reusable(run, c):
    """The final val loss of a finished ``run`` made from config ``c`` (None if not finished); refused if its stored
    config differs from ``c`` (the data directory, a path, is covered by `identity`)."""
    if not (run / "final.json").exists():
        return None
    stored, wanted = json.loads((run / "config.json").read_text()), json.loads(json.dumps(c))
    wrong = {k: (stored.get(k), v) for k, v in wanted.items() if k != "data_dir" and stored.get(k) != v}
    if wrong:
        raise ValueError(f"{run} was run with another config (stored, current): {wrong}")
    return json.loads((run / "final.json").read_text())["val_loss"]


def measure(designs, seeds, grid, widths, workers, out):
    check_scheme(seeds, grid, widths)
    data = write_data()
    root = ROOT / "root"
    check_identity(root, identity())
    os.environ["RELEASE_ROOT"] = str(root)
    configs = ROOT / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    jobs, losses, done = [], {}, 0
    for design, (k, width), (j, lr), seed in product(designs, enumerate(widths), enumerate(grid), range(1, seeds + 1)):
        c = config(design, width, lr, seed, k, j, data)
        path = configs / f"{c['name']}.json"
        path.write_text(json.dumps(c))
        key = (design, width, lr, seed)
        loss = reusable(root / "runs" / c["name"], c)
        if loss is None:
            jobs.append((key, str(path)))
        else:
            losses[key] = loss
    with mp.get_context("spawn").Pool(workers) as pool:
        for key, loss, seconds in pool.imap_unordered(run_one, jobs):
            losses[key] = loss
            done += 1
            print(f"{key} val {loss} ({seconds:.1f}s, {done}/{len(jobs)})", flush=True)
    record = {"widths": list(widths), "grid": list(grid), "seeds": seeds, "designs": {
        design: {"losses": {str(w): {str(lr): [losses[design, w, lr, s] for s in range(1, seeds + 1)] for lr in grid}
                            for w in widths}} for design in designs}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(record, indent=1))
    return record


def vertex(grid, ys):
    """(vertex, offset, False), or (None, None, True) where the curve's minimum is on the grid edge."""
    try:
        return (*analyze.parabola_fit(grid, ys), False)
    except ValueError:
        return None, None, True


def losses_cube(record, design):
    """The design's losses, width x lr x seed; a diverged (non-finite) run is the worst loss."""
    data = record["designs"][design]["losses"]
    cube = np.array([[data[str(w)][str(lr)] for lr in record["grid"]] for w in record["widths"]], dtype=float)
    return np.where(np.isfinite(cube), cube, np.inf)


def mean_curve_fit(grid, axis, cube):
    """(vertices, offsets, drift slope) of gate 2.1's statistic: each width's seed-mean-curve vertex
    (`analyze.parabola_fit`) and the `verdicts.drift_slope` of them; None where a mean curve has no interior minimum."""
    fits = [vertex(grid, cube[i].mean(axis=1)) for i in range(len(axis))]
    if any(edge for *_, edge in fits):
        return None
    vertices, offsets = np.array([v for v, _, _ in fits]), np.array([d for _, d, _ in fits])
    return vertices, offsets, verdicts.drift_slope(axis, vertices, offsets)


def mean_curve_statistics(record, design):
    """Gate 2.1's own statistic (`mean_curve_fit`) with its variance and cross-width covariance by the delete-one-seed
    jackknife over all seeds (none excluded), the gate's 90% bounds (`verdicts.drift_bounds`) and the implied seed count
    from the per-seed spread sqrt(n x slope variance)."""
    axis, grid, cube = [math.log2(w) for w in record["widths"]], record["grid"], losses_cube(record, design)
    n = cube.shape[2]
    full = mean_curve_fit(grid, axis, cube)
    if full is None:
        return {"reason": "a seed-mean curve has its minimum on the grid edge or next to a diverged run"}
    leave = [mean_curve_fit(grid, axis, np.delete(cube, s, axis=2)) for s in range(n)]
    if any(fit is None for fit in leave):
        return {"reason": "a leave-one-seed-out mean curve has its minimum on the grid edge or next to a diverged run"}
    stats = np.array([[*v, slope] for v, _, slope in leave])
    deviation = stats - stats.mean(axis=0)
    sigma = (n - 1) / n * deviation.T @ deviation    # the mean statistic's covariance, vertices then slope
    sd = np.sqrt(np.diag(sigma)[:-1])
    corr = sigma[:-1, :-1] / np.outer(sd, sd)
    vertices, offsets, slope = full
    spread = math.sqrt(n * sigma[-1, -1])
    return {"seeds": n, "axis": axis, "vertices": vertices, "offsets": offsets, "slope": slope,
            "vertex_variance": np.diag(sigma)[:-1], "mean_correlation": coupled_widths.mean_correlation(corr),
            "per_seed_sigma": n * sigma[:-1, :-1], "slope_variance": float(sigma[-1, -1]),
            "bounds": verdicts.drift_bounds(axis, vertices, offsets),
            "fixed": verdicts.drift_fixed(axis, vertices, offsets, TAU),
            "count": coupled_widths.counted(cs.drift_count, "", TAU, spread, verdicts.LEVEL)}


def failures(record, design):
    """Per width, seeds with a diverged run (a non-finite loss at some lr) and, separately, seeds whose own finite curve
    has its minimum on the grid edge."""
    cube, grid = losses_cube(record, design), record["grid"]
    rows = []
    for width, curves in zip(record["widths"], cube):
        diverged = np.isinf(curves).any(axis=0)
        edge = [vertex(grid, curves[:, s])[2] and not diverged[s] for s in range(curves.shape[1])]
        rows.append({"width": width, "diverged": int(diverged.sum()), "edge": int(sum(edge))})
    return rows


def per_seed_statistics(record, design):
    """Secondary: per-seed vertices over the seeds with every vertex interior (``excluded``: the others, never dropped
    silently): per-width variance, cross-width correlation, the per-seed slope (`verdicts.weighted_line` at the
    seed-mean offsets, so the weights are fixed and the t is exact, as `cs.drift_tost`) and its TOST at τ."""
    axis, grid, cube = [math.log2(w) for w in record["widths"]], record["grid"], losses_cube(record, design)
    fits = [[vertex(grid, cube[i, :, s]) for i in range(len(axis))] for s in range(cube.shape[2])]
    interior = [s for s, row in enumerate(fits) if not any(edge for *_, edge in row)]
    excluded = len(fits) - len(interior)
    if len(interior) < 3:
        return {"seeds": len(interior), "excluded": excluded, "reason": "fewer than 3 seeds with every vertex interior"}
    vertices = np.array([[v for v, _, _ in fits[s]] for s in interior])
    offsets = np.array([[d for _, d, _ in fits[s]] for s in interior]).mean(axis=0)
    sigma, corr = cs.covariance(vertices)
    tost = cs.drift_tost(axis, vertices, offsets, TAU)
    return {"seeds": len(vertices), "excluded": excluded, "variance": np.diag(sigma),
            "mean_correlation": coupled_widths.mean_correlation(corr), "slope_variance": tost["spread"] ** 2,
            "tost": tost, "count": coupled_widths.counted(cs.drift_count, "", TAU, tost["spread"], verdicts.LEVEL)}


def analyse(record, reps=REPS, seed=0):
    """{"designs": {design: {"mean_curve", "failures", "per_seed"}}, "reduction", "calibration"} of a record.
    `mean_curve_statistics` is primary; the reduction factors are its slope variances' ratios; the calibration is
    `cs.drift_rates` (gate 2.1's `verdicts.drift_bounds` vs the per-seed TOST) on the coupled design's jackknife
    covariance of per-seed vertices (n x the mean's) at slope ±TAU, level CALIBRATION_LEVEL, at its seed count."""
    designs = {design: {"mean_curve": mean_curve_statistics(record, design), "failures": failures(record, design),
                        "per_seed": per_seed_statistics(record, design)} for design in record["designs"]}
    ok = {d: s["mean_curve"]["slope_variance"] for d, s in designs.items() if "reason" not in s["mean_curve"]}
    calibration = None
    if "coupled" in ok:
        c, rng = designs["coupled"]["mean_curve"], np.random.default_rng(seed)
        calibration = {sign * TAU: cs.drift_rates(c["per_seed_sigma"], c["axis"], c["offsets"], sign * TAU, TAU,
                                                  c["seeds"], CALIBRATION_LEVEL, reps, rng) for sign in (1, -1)}
    return {"designs": designs, "reduction": coupled_widths.reductions(ok), "calibration": calibration}


def render(result):
    """The markdown tables of `analyse`'s data: the primary mean-curve statistic, run failures, the per-seed secondary."""
    primary, failed, secondary = [], [], []
    for design, s in result["designs"].items():
        m, p = s["mean_curve"], s["per_seed"]
        if "reason" in m:
            primary.append([design, m["reason"], *["-"] * 7])
        else:
            factor = " / ".join(f"{k} {v:.2f}" for k, v in result["reduction"].items()) if design == "coupled" else "-"
            low, high = m["bounds"]
            primary.append([design, m["seeds"], f"{m['mean_correlation']:.2f}", f"{m['slope']:+.3f}",
                            f"{math.sqrt(m['slope_variance']):.3f}", factor, f"[{low:.3f}, {high:.3f}]", m["fixed"],
                            m["count"]["n"] or m["count"]["reason"]])
        failed += [[design, f["width"], f["diverged"], f["edge"]] for f in s["failures"]]
        if "reason" in p:
            secondary.append([design, p["seeds"], p["excluded"], p["reason"], "-", "-", "-"])
        else:
            low, high = p["tost"]["bounds"]
            secondary.append([design, p["seeds"], p["excluded"], f"{p['mean_correlation']:.2f}",
                              f"{p['slope_variance']:.3g}", f"[{low:.3f}, {high:.3f}]", p["tost"]["fixed"]])
    lines = [f"Drift tolerance tau = {TAU:g} (PROTOCOL Llama D = {DOUBLINGS} doublings). Every design is evaluated on the "
             f"same fixed val split ({SPLITS['val']} tokens, one source).", "",
             "Primary: gate 2.1's statistic (vertex of the seed-mean curve per width, weighted drift slope); variances by "
             "the delete-one-seed jackknife over all seeds; reduction = slope-variance ratio to the coupled design; "
             "drift n = seeds the per-seed spread sqrt(n x slope var) implies.", "",
             coupled_widths.table(["design", "seeds", "mean corr", "slope", "slope se", "reduction", "gate 90% bounds",
                                   "fixed", "drift n"], primary),
             "", "Failures per width: seeds with a diverged run, and (apart) seeds whose finite curve has its minimum "
             "on the grid edge.", "",
             coupled_widths.table(["design", "width", "diverged seeds", "edge seeds"], failed), "",
             "Secondary: per-seed vertices; seeds with an edge vertex or a diverged neighbour are excluded.", "",
             coupled_widths.table(["design", "seeds used", "seeds excluded", "mean corr", "slope var",
                                   "per-seed TOST 90% bounds", "fixed"], secondary)]
    if result["calibration"]:
        lines += ["", f"Calibration (coupled jackknife covariance, level {CALIBRATION_LEVEL}): rate of declaring fixed at "
                  "slope +-tau (should not exceed the level)"]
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
