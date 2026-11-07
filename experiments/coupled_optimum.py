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
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments import coupled_widths, verdicts
from experiments import coupling_stats as cs
from experiments.release import analyze, sweep, train
from experiments.release.config import RunConfig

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
COUNT_REPS = 200    # the draws per seed count of `cs.ratio_free_count`: its power is simulated (Monte Carlo se 0.015 at POWER)
COUNT_CAP = 256    # `cs.ratio_free_count`'s and `shipped_count`'s search cap (8 x the 32 seeds run): beyond it, none
PIPELINE_REPS = 2000    # draws per seed count of `shipped_count`: Monte Carlo se 0.005 at POWER
SHIPPED_ASSUMES = ("the shipped decision (seed-mean curves, `analyze.parabola_fit`, `verdicts.drift_fixed`) simulated on "
                   "Gaussian loss vectors at the measured loss covariance and a zero-drift mean (`drifting_curves`), "
                   "every seed on the full grid (PROTOCOL runs seed 1 on the full grid, the others at its best +-1)")
STEPS_FROM_CENTRE = (1, 2)    # the finite-difference step h of D, K in grid steps
CONTROLS = ("none", "init")
TESTS = ("shipped", "per-seed", *(f"{test} {h}h" for test in ("ratio-free", "derivative") for h in STEPS_FROM_CENTRE))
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
    """(vertex, offset, False), or (None, None, True) where the curve's minimum is on the grid edge or next to a
    non-finite loss (`analyze.interior_minimum`)."""
    if analyze.interior_minimum(ys) is None:
        return None, None, True
    return (*analyze.parabola_fit(grid, ys), False)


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


def mean_curve_statistics(cube, grid, widths):
    """Gate 2.1's own statistic (`mean_curve_fit`) with its variance and cross-width covariance by the delete-one-seed
    jackknife over all seeds (none excluded), the gate's 90% bounds (`verdicts.drift_bounds`) and the implied seed count
    from the per-seed spread sqrt(n x slope variance)."""
    axis, n = [math.log2(w) for w in widths], cube.shape[2]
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
    return {"seeds": n, "axis": axis, "vertices": vertices, "offsets": offsets, "slope": slope,
            "vertex_variance": np.diag(sigma)[:-1], "mean_correlation": coupled_widths.mean_correlation(corr),
            "per_seed_sigma": n * sigma[:-1, :-1], "slope_variance": float(sigma[-1, -1]),
            "spread_variance": float(n * sigma[-1, -1]),
            "bounds": verdicts.drift_bounds(axis, vertices, offsets),
            "fixed": verdicts.drift_fixed(axis, vertices, offsets, TAU)}


def drifting_curves(grid, axis, curves, slope):
    """Each width's mean loss curve (``curves``: widths x lrs) shifted along log lr, a natural cubic spline of it read
    at the grid plus a shift (extrapolated past the grid), the shift solved so its `analyze.parabola_fit` vertex lies on
    the line of ``slope`` per doubling through the widths' mean vertex: the mean of a drift ``slope`` (0: none)."""
    grid = np.asarray(grid, dtype=float)
    vertices = [analyze.parabola_fit(grid, curve)[0] for curve in curves]
    targets = np.mean(vertices) + slope * (np.asarray(axis) - np.mean(axis))
    step, shifted = grid[1] - grid[0], []
    for curve, at, target in zip(curves, vertices, targets):
        spline = CubicSpline(grid, curve, bc_type="natural")
        shift = brentq(lambda d: analyze.parabola_fit(grid, spline(grid + d))[0] - target,
                       at - target - step, at - target + step, xtol=1e-12)
        shifted.append(spline(grid + shift))
    return np.array(shifted)


def shipped_rate(mean, sigma, grid, axis, n, reps, seed=0):
    """The rate at which gate 2.1's shipped decision declares the optimum fixed, over ``reps`` draws of ``n`` seeds'
    loss vectors N(``mean``, ``sigma``) (``mean`` widths x lrs, flattened for ``sigma``), every seed on the full grid:
    each width's seed-mean curve, its vertex (`analyze.parabola_fit`, minimum ± 1) and `verdicts.drift_fixed` at TAU; a
    seed-mean curve with an edge minimum is not fixed. Seeds nested across ``n`` (common random numbers)."""
    u, s, _ = np.linalg.svd(np.asarray(sigma, dtype=float))
    noise = np.random.default_rng(seed).standard_normal((n, reps, len(s))).mean(axis=0) @ (u * np.sqrt(s)).T
    fixed = 0
    for curves in (np.ravel(mean) + noise).reshape(reps, *np.shape(mean)):
        fits = [vertex(grid, curve) for curve in curves]
        if not any(edge for *_, edge in fits):
            fixed += verdicts.drift_fixed(axis, [v for v, _, _ in fits], [d for _, d, _ in fits], TAU)
    return fixed / reps


def loss_law(cube, grid, widths, slope):
    """(mean, sigma, axis): the Gaussian law `shipped_rate` draws for ``cube`` (width x lr x seed), its seed-mean
    curves moved to drift ``slope`` (`drifting_curves`) and the seeds' measured loss covariance."""
    if not np.isfinite(cube).all():
        raise ValueError("a diverged run: the loss vectors have no covariance")
    axis = [math.log2(w) for w in widths]
    return (drifting_curves(grid, axis, cube.mean(axis=2), slope), np.cov(cube.reshape(-1, cube.shape[2]), ddof=1),
            axis)


def shipped_count(cube, grid, widths, reps, seed=0):
    """The seed count in [2, COUNT_CAP] at which `shipped_rate` reaches verdicts.POWER on ``cube``'s `loss_law` at zero
    drift; None above the cap. An assumption: the toy's measured drift would fail at every count."""
    mean, sigma, axis = loss_law(cube, grid, widths, 0.0)
    return cs._first(lambda n: shipped_rate(mean, sigma, grid, axis, n, reps, seed) >= verdicts.POWER, 2, COUNT_CAP)


def shipped_counted(cube, grid, widths, reps, seed=0):
    """`shipped_count` as `coupled_widths.counted`."""
    return coupled_widths.counted(shipped_count, f"the simulated shipped test does not reach {verdicts.POWER} at zero "
                                  f"drift by {COUNT_CAP} seeds", cube, grid, widths, reps, seed)


def failures(cube, grid, widths):
    """Per width, seeds with a diverged run (a non-finite loss at some lr) and, separately, seeds whose own finite curve
    has its minimum on the grid edge."""
    rows = []
    for width, curves in zip(widths, cube):
        diverged = np.isinf(curves).any(axis=0)
        edge = [vertex(grid, curves[:, s])[2] and not diverged[s] for s in range(curves.shape[1])]
        rows.append({"width": width, "diverged": int(diverged.sum()), "edge": int(sum(edge))})
    return rows


def per_seed_statistics(cube, grid, widths):
    """Secondary: per-seed vertices over the seeds with every vertex interior (``excluded``: the others, never dropped
    silently): per-width variance, cross-width correlation, the per-seed slope (`verdicts.weighted_line` at the
    seed-mean offsets, so the weights are fixed and the t is exact, as `cs.drift_tost`) and its TOST at τ."""
    axis = [math.log2(w) for w in widths]
    fits = [[vertex(grid, cube[i, :, s]) for i in range(len(axis))] for s in range(cube.shape[2])]
    interior = [s for s, row in enumerate(fits) if not any(edge for *_, edge in row)]
    excluded = len(fits) - len(interior)
    if len(interior) < 3:
        return {"seeds": len(interior), "excluded": excluded, "reason": "fewer than 3 seeds with every vertex interior"}
    vertices = np.array([[v for v, _, _ in fits[s]] for s in interior])
    offsets = np.array([[d for _, d, _ in fits[s]] for s in interior]).mean(axis=0)
    sigma, corr = cs.covariance(vertices)
    tost = cs.drift_tost(axis, vertices, offsets, TAU)
    return {"seeds": len(vertices), "excluded": excluded, "variance": np.diag(sigma), "sigma": sigma, "axis": axis,
            "offsets": offsets, "mean_correlation": coupled_widths.mean_correlation(corr), "slope_variance": tost["spread"] ** 2,
            "tost": tost, "count": coupled_widths.counted(cs.drift_count, "", TAU, tost["spread"], verdicts.LEVEL)}


def control_features(record):
    """The controls file of a ``record``: per design, width, lr (as strings) and seed, {"init": init_features} of the
    model the run builds (`coupled_widths.init_draws` of its config, as `train.main` builds it), computed once per
    distinct (design, width, run seed): the seed's init is the same at every lr where `run_seed` is. Builds models only."""
    widths, grid = record["widths"], record["grid"]
    check_scheme(record["seeds"], grid, widths)
    cache, out = {}, {}
    for design in record["designs"]:
        out[design] = {}
        for k, width in enumerate(widths):
            out[design][str(width)] = {}
            for j, lr in enumerate(grid):
                column = []
                for seed in range(1, record["seeds"] + 1):
                    key = design, width, run_seed(design, k, j, seed)
                    if key not in cache:
                        cfg = RunConfig(**json.loads(json.dumps(config(design, width, lr, seed, k, j, ROOT / "data"))))
                        cache[key] = coupled_widths.init_features(coupled_widths.init_draws(cfg))
                    column.append({"init": cache[key]})
                out[design][str(width)][str(lr)] = column
    return {**{key: record[key] for key in ("widths", "grid", "seeds")}, "designs": out}


def check_controls(record, controls):
    """Raise unless ``controls`` (`control_features`) were made for ``record``'s widths, grid and seeds."""
    for key in ("widths", "grid", "seeds"):
        if controls[key] != record[key]:
            raise ValueError(f"the controls were made for another {key}: {controls[key]} vs {record[key]}")


def difference_quotients(cube, grid, steps):
    """(D, K), seeds x widths: P28 eq. (55)'s central differences D = (L(h) − L(−h)) / 2h, K = (L(h) − 2 L(0) + L(−h)) / h²
    of each seed's losses at the grid's centre (an odd, uniform grid), h = ``steps`` grid steps."""
    step, centre = grid[1] - grid[0], len(grid) // 2
    if len(grid) % 2 == 0 or not np.allclose(np.diff(grid), step) or steps > centre:
        raise ValueError(f"need an odd uniform grid with {steps} steps either side of its centre: {grid}")
    if not np.isfinite(cube).all():
        raise ValueError("a non-finite loss: no finite difference")
    low, mid, high = cube[:, centre - steps], cube[:, centre], cube[:, centre + steps]
    h = steps * step
    return ((high - low) / (2 * h)).T, ((high - 2 * mid + low) / h**2).T


def derivative_variance(D, K, z):
    """Var(U), the per-seed variance of `cs.derivative_drift`'s statistic."""
    return cs.derivative_drift(D, K, z, TAU)["variance"]


def derivative_count(D, K, z):
    """The seed count of `cs.derivative_drift` at slope 0 (`cs.drift_count` at its per-seed spread)."""
    return cs.drift_count(TAU, math.sqrt(derivative_variance(D, K, z)), verdicts.LEVEL)


def ratio_free_law(D, K):
    """(mean D, mean K, covariance) of `cs.ratio_free_count`'s draws: the seeds' covariance of (D, K) and mean K, and a
    common optimum t0 (the mean of the widths' −D̄ / K̄: slope 0); a non-positive mean curvature or a singular
    covariance raises."""
    mean_D, mean_K = D.mean(axis=0), K.mean(axis=0)
    if not (mean_K > 0).all():
        raise ValueError(f"the seeds' mean curvature K is not positive at every width: {mean_K}, no optimum to simulate")
    t0 = float(np.mean(-mean_D / mean_K))
    cov = np.cov(np.hstack([D, K]), rowvar=False, ddof=1)
    eigenvalues = np.linalg.eigvalsh(cov)
    if eigenvalues[0] <= 1e-10 * eigenvalues[-1]:    # draws from it would have no Hotelling set, and no count to find
        raise ValueError("the covariance of (D, K) over the seeds is singular")
    return -t0 * mean_K, mean_K, cov


def ratio_free_n(D, K, z, count_reps, seed):
    """`cs.ratio_free_count` (cap COUNT_CAP) on `ratio_free_law`."""
    return cs.ratio_free_count(*ratio_free_law(D, K), z, TAU, verdicts.LEVEL, count_reps, COUNT_CAP, seed)


def ratio_free_unresolved(D, K, z, n, count_reps, seed):
    """The rate of draws `cs.ratio_free` leaves unresolved (fixed None, counted as not fixed) at ``n`` seeds, on the
    draws `ratio_free_n` searched."""
    rates = cs.ratio_free_rates(*ratio_free_law(D, K), z, 0.0, TAU, n, verdicts.LEVEL, count_reps,
                                np.random.default_rng(seed))
    return rates["ratio_free_unresolved"][0]


def difference_counts(cube, grid, widths, count_reps, seed):
    """{test: {"n", "reason", "v"}} of the ratio-free and derivative tests at each step of STEPS_FROM_CENTRE; the
    ratio-free test has no single variance (``v`` None)."""
    z, out = [math.log2(w) for w in widths], {}
    for steps in STEPS_FROM_CENTRE:
        try:
            D, K = difference_quotients(cube, grid, steps)
        except ValueError as error:
            out.update({f"{test} {steps}h": {"n": None, "reason": str(error), "v": None}
                        for test in ("ratio-free", "derivative")})
            continue
        ratio = coupled_widths.counted(ratio_free_n, f"the simulated ratio-free test does not reach {verdicts.POWER} "
                                       f"at slope 0 by {COUNT_CAP} seeds", D, K, z, count_reps, seed)
        out[f"ratio-free {steps}h"] = {**ratio, "v": None, "unresolved": None if ratio["n"] is None else
                                       ratio_free_unresolved(D, K, z, ratio["n"], count_reps, seed)}
        variance = coupled_widths.valued(derivative_variance, "", D, K, z)
        out[f"derivative {steps}h"] = {**coupled_widths.counted(derivative_count, "", D, K, z), "v": variance["value"]}
    return out


def curve_counts(mean_curve, per_seed, shipped):
    """{"shipped", "per-seed"}: ``shipped`` (`shipped_counted`) and the per-seed TOST's count, each with its ``v``, the
    per-seed variance of the drift statistic (shipped: n x the jackknife slope variance)."""
    return {"shipped": {**shipped, "v": mean_curve.get("spread_variance")},
            "per-seed": {**per_seed["count"], "v": per_seed["slope_variance"]} if "count" in per_seed
            else {"n": None, "reason": per_seed["reason"], "v": None}}


def controlled_cube(cube, features):
    """The evaluation seeds' losses (width x lr x seed after the first CONTROL_PILOT) adjusted by `cs.control_adjust`
    (``features``: seeds x (width x lr) x r, widths major); refused where a run diverged."""
    if not np.isfinite(cube).all():
        raise ValueError("a diverged run: the controls' coefficients need finite losses")
    width, lrs, seeds = cube.shape
    adjusted, _ = cs.control_adjust(cube.reshape(width * lrs, seeds).T, features, coupled_widths.CONTROL_PILOT)
    return adjusted.T.reshape(width, lrs, -1)


def combinations(record, designs, controls, count_reps, seed, pipeline_reps=PIPELINE_REPS):
    """{(design, control): {test: {"n", "reason", "v"}}} (`TESTS`). Without ``controls`` only "none" on all seeds, reusing the
    full-seed statistics; with them "none" and "init" on the seeds after the first CONTROL_PILOT, the same seeds."""
    widths, grid, pilot = record["widths"], record["grid"], coupled_widths.CONTROL_PILOT
    out = {}
    for design in record["designs"]:
        cube = losses_cube(record, design)
        if controls is None:
            found = designs[design]
            out[design, "none"] = {**curve_counts(found["mean_curve"], found["per_seed"], found["shipped"]),
                                   **difference_counts(cube, grid, widths, count_reps, seed)}
            continue
        if cube.shape[2] <= pilot:
            raise ValueError(f"{cube.shape[2]} seeds leave none after the {pilot} of the controls' pilot")
        features = coupled_widths.feature_matrix([controls["designs"][design][str(w)][str(lr)]
                                                  for w in widths for lr in grid])
        out[design, "none"] = view_counts(cube[:, :, pilot:], grid, widths, count_reps, seed, pipeline_reps)
        try:
            view = controlled_cube(cube, features)
        except ValueError as error:
            out[design, "init"] = {test: {"n": None, "reason": str(error), "v": None} for test in TESTS}
        else:
            out[design, "init"] = view_counts(view, grid, widths, count_reps, seed, pipeline_reps)
    return out


def view_counts(cube, grid, widths, count_reps, seed, pipeline_reps):
    """{test: {"n", "reason", "v"}} (`TESTS`) of the losses ``cube`` (width x lr x seed)."""
    return {**curve_counts(mean_curve_statistics(cube, grid, widths), per_seed_statistics(cube, grid, widths),
                           shipped_counted(cube, grid, widths, pipeline_reps, seed)),
            **difference_counts(cube, grid, widths, count_reps, seed)}


def vertex_contrasts(sigma, axis, offsets):
    """(the variance of each successive difference, of gate 2.1's weighted drift slope) of a vertex covariance ``sigma``
    (the slope is linear in the vertices at fixed weights: its contrast is the slope of each unit vector)."""
    slope = np.array([[verdicts.drift_slope(axis, unit, offsets)] for unit in np.eye(len(axis))])
    var = cs.variances(sigma, np.hstack([cs.difference_contrasts(len(axis)), slope]))
    return var[:-1], float(var[-1])


def nested_comparison(designs):
    """{"differences", "slope"}: (measured, nested prediction) variances of the coupled design's per-seed vertices'
    successive differences and drift slope; the prediction is `cs.nested_prediction` from the independent design's
    per-width variances. None without both designs' per-seed statistics."""
    found = [designs.get(d, {}).get("per_seed") for d in ("independent", "coupled")]
    if any(p is None or "reason" in p for p in found):
        return None
    independent, coupled = found
    measured = vertex_contrasts(coupled["sigma"], coupled["axis"], coupled["offsets"])
    nested = vertex_contrasts(cs.nested_prediction(independent["variance"], [2**z for z in coupled["axis"]]),
                              coupled["axis"], coupled["offsets"])
    return {"differences": (measured[0], nested[0]), "slope": (measured[1], nested[1])}


def pipeline_rate(cube, grid, widths, slope, reps, seed=0):
    """(rate, Monte Carlo se) of `shipped_rate` on ``cube``'s `loss_law` at drift ``slope`` and its seed count."""
    mean, sigma, axis = loss_law(cube, grid, widths, slope)
    rate = shipped_rate(mean, sigma, grid, axis, cube.shape[2], reps, seed)
    return rate, math.sqrt(rate * (1 - rate) / reps)


def analyse(record, reps=REPS, seed=0, controls=None, count_reps=COUNT_REPS, pipeline_reps=PIPELINE_REPS):
    """{"designs": {design: {"mean_curve", "failures", "per_seed", "shipped"}}, "reduction", "calibration", "nested",
    "combinations", "gate"} of a record. ``shipped``: `shipped_counted` on all seeds; ``reduction``: ratios of
    `mean_curve_statistics`' slope variances; ``calibration``: at slope ±TAU on the registered and coupled designs,
    `cs.drift_rates` at the jackknife per-seed vertex covariance and the shipped pipeline (`pipeline_rate`) at the loss
    covariance, each at the design's seed count; ``gate`` (`coupled_widths.gate_counts` of `combinations`): per design
    x control x test the count, the per-seed variance ``v`` of its statistic and the information TAU² / v."""
    if controls is not None:
        check_controls(record, controls)
    grid, widths = record["grid"], record["widths"]
    cubes = {design: losses_cube(record, design) for design in record["designs"]}
    designs = {design: {"mean_curve": mean_curve_statistics(cube, grid, widths), "failures": failures(cube, grid, widths),
                        "per_seed": per_seed_statistics(cube, grid, widths),
                        "shipped": shipped_counted(cube, grid, widths, pipeline_reps, seed)}
               for design, cube in cubes.items()}
    ok = {d: s["mean_curve"]["slope_variance"] for d, s in designs.items() if "reason" not in s["mean_curve"]}
    rng = np.random.default_rng(seed)
    calibration = {design: {sign * TAU: {"rates": cs.drift_rates(c["per_seed_sigma"], c["axis"], c["offsets"], sign * TAU,
                                                                 TAU, c["seeds"], CALIBRATION_LEVEL, reps, rng),
                                         "pipeline": coupled_widths.valued(pipeline_rate, "", cubes[design], grid,
                                                                           widths, sign * TAU, reps, seed)}
                            for sign in (1, -1)}
                   for design in ("registered", "coupled") if design in ok for c in [designs[design]["mean_curve"]]}
    found = combinations(record, designs, controls, count_reps, seed, pipeline_reps)
    combos = [(design, control, test) for (design, control) in found for test in TESTS]
    gate = coupled_widths.gate_counts(
        {c: [found[c[:2]][c[2]]["n"]] for c in combos},
        {c: [TAU**2 / found[c[:2]][c[2]]["v"] if found[c[:2]][c[2]]["v"] else None] for c in combos})
    for c in combos:
        gate[c]["v"] = found[c[:2]][c[2]]["v"]
    return {"designs": designs, "reduction": coupled_widths.reductions(ok), "calibration": calibration,
            "nested": nested_comparison(designs), "combinations": found, "gate": gate,
            "pilot": None if controls is None else coupled_widths.CONTROL_PILOT}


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
                            s["shipped"]["n"] or s["shipped"]["reason"]])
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
             f"drift n = the shipped decision's simulated seed count (`shipped_count`), {SHIPPED_ASSUMES}.", "",
             coupled_widths.table(["design", "seeds", "mean corr", "slope", "slope se", "reduction", "gate 90% bounds",
                                   "fixed", "drift n"], primary),
             "", "Failures per width: seeds with a diverged run, and (apart) seeds whose finite curve has its minimum "
             "on the grid edge.", "",
             coupled_widths.table(["design", "width", "diverged seeds", "edge seeds"], failed), "",
             "Secondary: per-seed vertices; seeds with an edge vertex or a diverged neighbour are excluded.", "",
             coupled_widths.table(["design", "seeds used", "seeds excluded", "mean corr", "slope var",
                                   "per-seed TOST 90% bounds", "fixed"], secondary)]
    if result["calibration"]:
        lines += ["", f"Calibration at level {CALIBRATION_LEVEL}, {coupled_widths.CONDITIONAL}, each design's seed count: rate "
                  "of declaring fixed at slope +-tau (should not exceed the level). naive: `verdicts.drift_bounds` on "
                  "vertices drawn at the jackknife vertex covariance; per_seed: `cs.drift_tost`; pipeline: the shipped "
                  "decision on loss vectors drawn at the measured loss covariance, mean shifted to the drift (`pipeline_rate`)."]
        for design, by_slope in result["calibration"].items():
            for slope, found in by_slope.items():
                pipeline = found["pipeline"]
                rates = {**found["rates"], **({"pipeline": pipeline["value"]} if pipeline["value"] else {})}
                lines.append(f"- {design}, slope {slope:+g}: " + ", ".join(
                    f"{k} {r:.3f}+-{se:.3f}" for k, (r, se) in rates.items())
                             + (f"; pipeline: {pipeline['reason']}" if pipeline["reason"] else ""))
    return "\n".join([*lines, "", render_combinations(result), "", render_nested(result)])


def render_combinations(result):
    """Gate 2.1's seed count per design x control x test (`coupled_widths.gate_table`, baseline independent / none /
    shipped) and the notes of the counts that are missing."""
    pilot = result["pilot"]
    seeds = "all seeds" if pilot is None else f"the seeds after the first {pilot} (the pilot fitting B)"
    notes = [f"- {design}/{control} {test}: {stats[test]['reason']}"
             for (design, control), stats in result["combinations"].items() for test in TESTS
             if stats[test]["n"] is None and stats[test]["reason"]]
    notes += [f"- {design}/{control} {test}: {stats[test]['unresolved']:.3f} of the draws unresolved at its count "
              "(counted as not fixed)" for (design, control), stats in result["combinations"].items()
              for test in TESTS if stats[test].get("unresolved")]
    return "\n".join([
        f"Gate 2.1 drift seed count by design x control x test, on {seeds}, {coupled_widths.CONDITIONAL}. Each count "
        f"assumes zero drift (the toy's measured drift would fail at every count). shipped: {SHIPPED_ASSUMES}; per-seed: "
        "TOST on per-seed vertices, the t power rule (`cs.drift_count`) at their measured slope spread (exact t for "
        "Gaussian per-seed vertices; assumes every seed's vertex interior); ratio-free: Hotelling set over (t0, tau) "
        f"(P28 Thm 21), simulated at the measured (D, K) covariance and a common optimum, unresolved draws not fixed (searched to "
        f"{COUNT_CAP}); "
        "derivative: TOST on -sum w D / kappa (eq. 66), the t power rule at U's measured spread (exact only at "
        "kappa-hat = kappa); h: the finite-difference step of D, K, in grid steps. Control init: role norms of the "
        "init, exact mean 0. v: the per-seed variance of the statistic (ratio-free has none: blank, compared by counts "
        "only); information = tau^2 / v; cut = v_baseline / v (P28 eq. 43); count ratio = N_baseline / N.", "",
        coupled_widths.gate_table(result["gate"], ("independent", "none", "shipped")), "",
        "Ranked against the shipped count of the same design and control (N_shipped / N; above 1: fewer seeds):", "",
        coupled_widths.table(["design", "control", "ranking"], ranking(result["combinations"])), "", *notes])


def ranking(combinations):
    """Per design and control, the tests with a count in ascending order, each with N_shipped / N."""
    rows = []
    for (design, control), stats in combinations.items():
        shipped = stats["shipped"]["n"]
        ranked = sorted((stats[test]["n"], test) for test in TESTS if stats[test]["n"] is not None)
        rows.append([design, control, ", ".join(
            f"{test} {n}" + (f" ({shipped / n:.2f})" if shipped else "") for n, test in ranked) or "-"])
    return rows


def render_nested(result):
    """The coupled design's measured per-seed vertex contrast variances beside the nested model's prediction."""
    nested = result["nested"]
    if nested is None:
        return "Nested model: needs the independent and coupled designs' per-seed vertices."
    rows = [[f"difference {i + 1}", f"{m:.3g}", f"{p:.3g}"] for i, (m, p) in enumerate(zip(*nested["differences"]))]
    rows.append(["drift slope", f"{nested['slope'][0]:.3g}", f"{nested['slope'][1]:.3g}"])
    return "\n".join(["Nested model (`cs.nested_prediction` from the independent design's per-width vertex variances) vs "
                       "the coupled design's per-seed vertices:", "",
                       coupled_widths.table(["contrast", "measured variance", "nested prediction"], rows)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--analyse", help="print the tables of this record JSON; nothing is measured")
    p.add_argument("--controls", help="write the control features of this record JSON to --out; builds models only")
    p.add_argument("--with-controls", help="with --analyse: the controls JSON (--controls's output) of the record")
    p.add_argument("--reps", type=int, default=REPS, help="calibration draws")
    p.add_argument("--count-reps", type=int, default=COUNT_REPS, help="draws per seed count of the ratio-free count")
    p.add_argument("--pipeline-reps", type=int, default=PIPELINE_REPS, help="draws per seed count of the shipped count")
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--out", default=str(ROOT / "llama.json"))
    p.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--grid", type=float, nargs="+", default=list(GRID))
    p.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    args = p.parse_args()
    if args.controls:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(control_features(json.loads(Path(args.controls).read_text())), indent=1) + "\n")
        return
    record = (json.loads(Path(args.analyse).read_text()) if args.analyse
              else measure(args.designs, args.seeds, args.grid, args.widths, args.workers, args.out))
    controls = json.loads(Path(args.with_controls).read_text()) if args.with_controls else None
    print(render(analyse(record, args.reps, controls=controls, count_reps=args.count_reps,
                         pipeline_reps=args.pipeline_reps)))


if __name__ == "__main__":
    main()
