"""Variance of gate 2.1's per-width lr vertices and cross-width slope under three seed designs, CPU Llama, engine arm.

Designs: independent (every run its own randomness), registered (seed s at every width and lr: CRN across lr, common
data across widths, init not nested), coupled (registered plus `RunConfig.nested_init`).  Runs go through
`release.train.main`; the data is a fixed random sparse Markov chain written in `Shards`' format.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import cache
from itertools import product
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
from typing import Callable, NamedTuple
from unittest import mock

import numpy as np
from scipy import stats
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments import coupled_widths, verdicts
from experiments import coupling_stats as cs
from experiments.release import analyze, collect, sweep, train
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
NULL_REPS = 300    # draws per size cell of `calibration_rows`: no pass bounds the size below 0.0123 (95 %)
COUNT_CAP = 256    # `gate_count`'s search cap (8 x the 32 seeds run): beyond it, none
PIPELINE_REPS = 2000    # draws per seed count of `gate_count`: Monte Carlo se 0.005 at POWER
GATE_ASSUMES = ("gate 2.1 as `release.collect` decides it (`gate_rates`: the sweep's runs, seed 1's extension included, "
                "the collector's own decision) on Gaussian loss vectors at the measured loss covariance and the seed-mean "
                "curves moved so their optima drift (`loss_law`); n counts the compared seeds")
STEPS_FROM_CENTRE = (1, 2)    # the finite-difference step h of D, K in grid steps
CONTROLS = ("none", "init")
TESTS = ("gate", "per-seed", *(f"derivative {h}h" for h in STEPS_FROM_CENTRE))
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
        mup_base_width=min(WIDTHS), eval_every=0,
        eval_tokens=SPLITS["val"], final_eval_tokens=SPLITS["val"], data_dir=str(data), compile=False,
        act_ckpt=False, parallel="ddp", ckpt_minutes=0, nodes=1, ranks_per_node=1, nested_init=design == "coupled",
        experiment="coupled",
    )
    c["reference"] = {**sweep.trace_base(c), "batch_seqs": BATCH, "tokens": tokens}    # GRID's lrs state no build
    return c


def authorize(config, root):
    """Why ``config`` may not train, or None: it must be a run `measure` listed, exactly (`ROOT/configs`)."""
    listed = ROOT / "configs" / f"{config['name']}.json"
    if not listed.exists() or (json.loads(json.dumps(asdict(RunConfig(**json.loads(listed.read_text())))))
                               != json.loads(json.dumps(config))):
        return f"{config['name']} is no run the coupled study listed"
    return None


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
    """The seed-mean-curve drift statistic (`mean_curve_fit`, task 94's design comparison) with its variance and
    cross-width covariance by the delete-one-seed jackknife over all seeds (none excluded) and the per-seed spread
    sqrt(n x slope variance)."""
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
            "spread_variance": float(n * sigma[-1, -1])}


def drifting_curves(grid, axis, curves, slope):
    """Each width's mean loss curve (``curves``: widths x lrs) shifted along log lr, a natural cubic spline of it read
    at the grid plus a shift (extrapolated past the grid), the shift solved so its `verdicts.interpolant_optimum` lies on
    the line of ``slope`` per doubling through the widths' mean optimum: the mean of a drift ``slope`` (0: none)."""
    grid = np.asarray(grid, dtype=float)
    optima = [verdicts.interpolant_optimum(grid, curve) for curve in curves]
    targets = np.mean(optima) + slope * (np.asarray(axis) - np.mean(axis))
    step, shifted = grid[1] - grid[0], []
    for curve, at, target in zip(curves, optima, targets):
        spline = CubicSpline(grid, curve, bc_type="natural")
        shift = brentq(lambda d: verdicts.interpolant_optimum(grid, spline(grid + d)) - target,
                       at - target - step, at - target + step, xtol=1e-12)
        shifted.append(spline(grid + shift))
    return np.array(shifted)


class GateLaw(NamedTuple):
    """A Gaussian law of W's runs for `gate_rates`: per seed one loss vector over widths x offsets (log2 lr − the arm's
    grid centre; the registered grid and its extensions), each run diverging independently with probability
    ``diverge`` and whenever its loss exceeds ``ceiling`` (both widths x offsets; the ceiling makes divergence depend on
    the loss: missing not at random)."""
    widths: tuple
    offsets: np.ndarray
    mean: np.ndarray    # widths x offsets
    sigma: np.ndarray    # (widths · offsets)², widths major
    diverge: np.ndarray
    ceiling: np.ndarray


def law_offsets():
    """W's registered grid offsets and the extension's two past each end (`sweep.extension_lrs`)."""
    half = sweep.PROTOCOL["grid_points"]["W"] // 2 + 2
    return verdicts.STEP * np.arange(-half, half + 1)


class GateDesign(NamedTuple):
    """A design of gate 2.1 for `gate_rates`: its τ, the widths its calibration laws live at, the registered grid's
    offsets (`curve_law` places a law's argmins on it and reads θ there), every offset its runs can reach, an arm's log2
    lr at offset 0, its registered looks (compared seeds at each), and ``decide(law, looks, arm, loss)``: the runs of
    seed 1 and compared seeds 2..looks[-1] + 1 at ``law``'s widths (``loss(k, log2 lr, seed)``, inf where diverged) and
    the shipped gate's decision on them at ``looks``, as (passed, per width the compared seeds' block, the index of the
    look it stopped at)."""
    tau: float
    widths: tuple
    grid: np.ndarray
    offsets: np.ndarray
    centre: Callable
    looks: Callable
    decide: Callable


def _release_decision(law, looks, arm, loss):
    """`collect._arm21` (Llama) on the sweep's runs: seed 1 on W's registered grid plus `sweep.extension_lrs`, the
    compared seeds on `sweep.finite_block` of seed 1's, W's widths ``law``'s."""
    registered = sweep.half_grid(sweep.PROTOCOL["centres"]["llama"][arm], sweep.PROTOCOL["grid_points"]["W"])

    def row(k, lr, seed):
        value = loss(k, lr, seed)
        return {"stage": "W", "arch": "llama", "arm": arm, "width": law.widths[k], "log2_lr": lr, "seed": seed,
                "val_loss": float(value) if math.isfinite(value) else None, "name": f"d{law.widths[k]} lr{lr:g} s{seed}",
                "finished": math.isfinite(value), "diverged": None if math.isfinite(value) else 1}

    def on_curve(rows, stage, arch, arm, points, width):    # the law's widths have no release config (base_config's
        # head_dim 64 does not divide them): every simulated run is on its curve by construction (`sweep.curve_runs`)
        return [row for row in rows if (row["stage"], row["arch"], row["arm"], row["width"]) == (stage, arch, arm, width)
                and (row["log2_lr"], row["seed"]) in points]

    with (mock.patch.dict(sweep.PROTOCOL, widths=list(law.widths)), mock.patch.object(verdicts, "DRIFT_LOOKS", looks),
          mock.patch.object(sweep, "curve_runs", on_curve)):
        runs, blocks = [], []
        for k in range(len(law.widths)):
            first = [row(k, lr, 1) for lr in registered]
            first += [row(k, lr, 1) for lr in sweep.extension_lrs("W", "llama", arm, first)]
            first.sort(key=analyze.log2_lr)
            block = sweep.finite_block([r["log2_lr"] for r in first], [analyze.measured_loss(r) for r in first])
            runs += first + [row(k, lr, seed) for seed in range(2, looks[-1] + 2) for lr in block]
            blocks.append(block)
        status, _, walk = collect._arm21(runs, "llama", arm)
        return status == "PASS", blocks, walk.look


RELEASE = GateDesign(analyze.drift_tolerance("llama"), tuple(sweep.PROTOCOL["widths"]),
                     np.asarray(sweep.half_grid(0.0, sweep.PROTOCOL["grid_points"]["W"])), law_offsets(),
                     lambda arm: sweep.PROTOCOL["centres"]["llama"][arm], lambda: verdicts.DRIFT_LOOKS, _release_decision)


def curve_law(widths, shape, slope, sigma, diverge=0.0, centre=0.0, design=RELEASE):
    """`GateLaw` of curves ``shape(k, x)`` (width index k, offsets x; an interior minimum on ``design``'s registered
    grid) over ``design``'s offsets, with noise covariance ``sigma`` and divergence probability ``diverge``: at ``slope``
    0 each shifted along log lr so its own argmin is ``centre``; otherwise the own argmins on a line through ``centre``
    whose slope λ puts the estimand's θ (`law_theta`) at ``slope``, or where θ jumps across it (the C⁰ interpolant's
    argmin jumps across knots) just on the null side of the jump."""
    offsets, grid = design.offsets, design.grid
    xs = np.linspace(grid[0], grid[-1], 3001)
    axis = np.log2(widths) - np.mean(np.log2(widths))
    own = []
    for k in range(len(widths)):
        i = int(np.clip(np.argmin(shape(k, xs)), 1, len(xs) - 2))
        slope_at = lambda x: shape(k, x + 1e-5) - shape(k, x - 1e-5)    # its root: the argmin, to ~1e-10
        own.append(brentq(slope_at, xs[i - 1], xs[i + 1], xtol=1e-13))

    def law(drift):
        means = np.array([shape(k, offsets - (centre + drift * z - at)) for k, (z, at) in enumerate(zip(axis, own))])
        return GateLaw(tuple(widths), offsets, means, np.asarray(sigma, dtype=float),
                       np.broadcast_to(diverge, (len(widths), len(offsets))), np.full((len(widths), len(offsets)), np.inf))

    if slope == 0:
        return law(0.0)
    drift = brentq(lambda d: law_theta(law(d), grid) - slope, *sorted((0.0, 2 * slope)), xtol=1e-14)
    step = math.ulp(drift) * 2**10
    null = [d for d in (drift, drift + step, drift - step) if abs(law_theta(law(d), grid)) >= abs(slope)]
    if not null:
        raise ValueError(f"no drift puts the estimand's θ on the null side of {slope}")
    return law(null[0])


def law_theta(law, grid):
    """θ = Σ a_k m*_k of ``law``'s mean on the registered ``grid`` (`verdicts.interpolant_minimum`)."""
    index = [int(np.argmin(np.abs(law.offsets - x))) for x in grid]
    z = np.log2(law.widths) - np.mean(np.log2(law.widths))
    return float(sum(z_k / (z @ z) * verdicts.interpolant_minimum(grid, mean[index])[0]
                     for z_k, mean in zip(z, law.mean)))


def _cubic(scale):
    return lambda k, x: 1 + 2 * x**2 + scale * (0.8, 0.0, -0.8, 0.4)[k] * x**3


def _double_well(k, x):
    u = x + 0.5    # wells at -0.5 and +0.5 (the deeper)
    return 1 + u**4 / 4 - 1.4 * u**3 / 3 + 0.2 * u**2


# PROTOCOL "Gate 2.1, size and power"'s synthetic laws at W's widths: `curve_law` shape, noise sd per run, per-seed tilt sd
# per octave of offset common to all widths, centre; from the design's top grid point on (the release's 1.5) a run
# diverges with probability ``diverge`` (at random) or where its loss exceeds its mean by ``excess`` of its sd (MNAR)
CALIBRATION_LAWS = {
    "cubic": dict(shape=_cubic(1), sd=0.3, tilt=0.1),
    "quartic": dict(shape=_double_well, sd=0.01, tilt=0.005),
    "edge": dict(shape=_cubic(0.25), sd=0.3, tilt=0.1, centre=1.0),    # seed 1's best often on the edge: its extension runs
    "diverge": dict(shape=_cubic(1), sd=0.3, tilt=0.1, diverge=0.15),
    "mnar": dict(shape=_cubic(1), sd=0.3, tilt=0.1, excess=1.645),    # 5 % of runs there
}


def calibration_law(name, slope, record=None, design=RELEASE, noise=1.0):
    """`GateLaw` of the named calibration law at drift ``slope``, ``design``'s widths and offsets, its noise sd and tilt
    times ``noise``; "toy" is the CPU record ``record``'s registered design, on the release's W grid."""
    if name == "toy":
        if design is not RELEASE or noise != 1.0:
            raise ValueError("the toy law is the CPU record's, on the release's W grid")
        return loss_law(losses_cube(json.loads(Path(record).read_text()), "registered"), GRID, WIDTHS, slope)
    spec = dict(CALIBRATION_LAWS[name])
    offsets = np.tile(design.offsets, len(design.widths))
    sigma = (noise * spec.pop("sd"))**2 * np.eye(len(offsets)) + (noise * spec.pop("tilt"))**2 * np.outer(offsets, offsets)
    top = design.offsets >= design.grid[-1]
    excess = spec.pop("excess", np.inf)
    law = curve_law(design.widths, slope=slope, sigma=sigma, diverge=np.where(top, spec.pop("diverge", 0.0), 0.0),
                    design=design, **spec)
    spread = np.sqrt(np.diag(sigma)).reshape(law.mean.shape)
    return law._replace(ceiling=np.where(top, law.mean + excess * spread, np.inf))


CALIBRATION_HEADER = ("| law | fixed at +τ / −τ | falls at 0 | drift-0 pass | expected seeds | pass per look | SP falls at "
                      "−τ / −2τ: pass, expected seeds | a compared divergence in the block |")


def _rate(rate, reps):
    """A rate over ``reps`` draws with its 95 % Clopper–Pearson interval."""
    low, high = stats.binomtest(round(rate * reps), reps).proportion_ci()
    return f"{rate:.3f} [{low:.3f}, {high:.3f}]"


def calibration_rows(names, reps, null_reps, record=None, seed=7, design=RELEASE):
    """PROTOCOL's calibration table rows of ``design``'s gate (`gate_rates`): per law the size (pass rate among null
    draws of the Engine's test at drift ±τ and of SP's at 0, ``null_reps`` draws each), the Engine's drift-0 pass rate,
    expected compared seeds, pass share per look and share of draws with a compared divergence inside seed 1's block,
    and SP's pass rate and expected seeds at drifts −τ and −2τ (``reps`` draws each; a larger fall moves the synthetic
    cubics' minima off the grid); rates with 95 % Clopper–Pearson intervals."""
    tau = design.tau
    rows = []
    for name in names:
        def rates(slope, test, draws):
            return gate_rates(calibration_law(name, slope, record, design), draws, seed, test, design=design)

        size = [rates(slope, test, null_reps) for slope, test in ((tau, "fixed"), (-tau, "fixed"), (0.0, "falls"))]
        size = ["–" if r["null pass"] is None else _rate(r["null pass"], round(r["null"] * null_reps)) for r in size]
        power = rates(0.0, "fixed", reps)
        falls = [rates(slope, "falls", reps) for slope in (-tau, -2 * tau)]
        rows.append(f"| {name} | {size[0]} / {size[1]} | {size[2]} | {_rate(power['pass'], reps)} | "
                    f"{power['seeds']:.1f} | {' / '.join(f'{share:.2f}' for share in power['looks'])} | "
                    + " / ".join(f"{_rate(r['pass'], reps)}, {r['seeds']:.1f}" for r in falls)
                    + f" | {power['diverged']:.2f} |")
    return rows


def calibration_counts(names, reps, record=None, seed=7, design=RELEASE):
    """Per law, `law_count` of its Engine test at drift 0 under ``design``."""
    return {name: law_count(calibration_law(name, 0.0, record, design), reps, seed, design=design) for name in names}


def gate_rates(law, reps, seed=0, test="fixed", looks=None, design=RELEASE):
    """{"pass", "seeds", "looks", "diverged", "diverged seeds", "null", "null pass"}: over ``reps`` draws of ``law``'s
    runs at seed 1 and compared seeds 2..cap + 1, the rate at which ``design``'s gate (`GateDesign.decide`; Engine rows
    for ``test`` "fixed", SP rows for "falls") passes at its registered looks (``looks`` in their place where given: an
    analysis of another schedule, never the gate), the mean compared seeds its decision read, the pass rate at each
    look, the share of draws with a compared run diverged inside seed 1's block among the seeds read, the mean count per
    width of compared seeds read with such a run, the share of draws whose truth is in the test's null, and the pass
    rate among those. The truth is the OLS slope of `verdicts.interpolant_minimum`'s argmin of ``law``'s mean on the
    compared blocks; null: |slope| ≥ τ (fixed), slope ≥ 0 (falls). Seed s's draw is the same under every schedule
    (common random numbers)."""
    looks = design.looks() if looks is None else tuple(looks)
    n = looks[-1]
    arm = "engine" if test == "fixed" else "sp"
    centre = design.centre(arm)
    index = {centre + x: j for j, x in enumerate(law.offsets)}
    u, s, _ = np.linalg.svd(np.asarray(law.sigma, dtype=float))
    root, shape = u * np.sqrt(s), np.shape(law.mean)
    a = np.asarray([math.log2(w) for w in law.widths]) - np.mean([math.log2(w) for w in law.widths])
    a /= a @ a
    hits = dict.fromkeys(("pass", "seeds", "diverged", "diverged seeds", "null", "null pass"), 0)
    at_look = [0] * len(looks)

    @cache
    def optimum(k, block):    # width k's interpolant argmin on a block: a draw's blocks repeat across draws
        return verdicts.interpolant_minimum(np.asarray(block) - centre, law.mean[k][[index[x] for x in block]])[0]

    for rep in range(reps):
        losses = (np.ravel(law.mean) + np.random.default_rng([seed, rep]).standard_normal((n + 1, len(s))) @ root.T)
        losses = losses.reshape(n + 1, *shape)
        at_random = np.random.default_rng([seed, rep, 1]).random((n + 1, *shape)) < law.diverge
        losses[at_random | (losses > law.ceiling)] = np.inf
        passed, blocks, look = design.decide(law, looks, arm, lambda k, lr, run: losses[run - 1, k, index[lr]])
        read = looks[look]
        truth = sum(a_k * optimum(k, tuple(block)) for k, (a_k, block) in enumerate(zip(a, blocks)))
        null = bool(abs(truth) >= design.tau - 1e-9 if test == "fixed" else truth >= -1e-9)
        hits["pass"] += passed
        hits["seeds"] += read
        at_look[look] += passed
        lost = [(~np.isfinite(losses[1:read + 1, k, [index[x] for x in grid]])).any(axis=1).sum()
                for k, grid in enumerate(blocks)]    # per width, the compared seeds read with a diverged run
        hits["diverged"] += any(lost)
        hits["diverged seeds"] += np.mean(lost)
        hits["null"] += null
        hits["null pass"] += passed and null
    return {**{key: float(hits[key] / reps) for key in ("pass", "seeds", "diverged", "diverged seeds", "null")},
            "looks": [count / reps for count in at_look],
            "null pass": hits["null pass"] / hits["null"] if hits["null"] else None}


def loss_law(cube, grid, widths, slope):
    """`GateLaw` of ``cube`` (width x lr x seed on the registered grid ``grid``): its seed-mean curves moved to drift
    ``slope`` (`drifting_curves`) continued past the grid along their end chords, the seeds' measured loss covariance
    with an extension's noise that of the nearest grid end (both stated: unmeasured), no divergence."""
    if not np.isfinite(cube).all():
        raise ValueError("a diverged run: the loss vectors have no covariance")
    if len(grid) != sweep.PROTOCOL["grid_points"]["W"]:
        raise ValueError(f"a {len(grid)}-point grid is not W's registered {sweep.PROTOCOL['grid_points']['W']}")
    centre, offsets = np.mean(grid), law_offsets()
    axis = [math.log2(w) for w in widths]
    at = np.round((centre + offsets - grid[0]) / verdicts.STEP).astype(int)    # grid index, past the ends too
    nearest = np.zeros((len(offsets), len(grid)))
    nearest[np.arange(len(offsets)), np.clip(at, 0, len(grid) - 1)] = 1
    spread = np.kron(np.eye(len(widths)), nearest)
    curves = drifting_curves(grid, axis, cube.mean(axis=2), slope)
    chords = np.where(at < 0, curves[:, :1] + at * (curves[:, 1:2] - curves[:, :1]),
                      curves[:, -1:] + (at - len(grid) + 1) * (curves[:, -1:] - curves[:, -2:-1]))
    mean = np.where((at >= 0) & (at < len(grid)), curves[:, np.clip(at, 0, len(grid) - 1)], chords)
    return GateLaw(tuple(widths), offsets, mean, spread @ np.cov(cube.reshape(-1, cube.shape[2]), ddof=1) @ spread.T,
                   np.zeros((len(widths), len(offsets))), np.full((len(widths), len(offsets)), np.inf))


def law_count(law, reps, seed=0, test="fixed", design=RELEASE):
    """The compared-seed count n in [2, COUNT_CAP] at which `gate_rates`' pass rate of ``test`` on ``law`` under
    ``design`` with one look at n (spending half of each share: `verdicts.drift_levels`) reaches verdicts.POWER (a
    `coupling_stats.estimate` over ``reps`` draws); None above the cap. A design comparison: the registered gate's looks
    are `verdicts.DRIFT_LOOKS`."""
    return cs.estimate(lambda n: gate_rates(law, reps, seed, test, looks=(n,), design=design)["pass"], verdicts.POWER,
                       reps, 2, COUNT_CAP)


def gate_count(cube, grid, widths, reps, seed=0, slope=0.0, test="fixed"):
    """`law_count` on ``cube``'s `loss_law` at drift ``slope``."""
    return law_count(loss_law(cube, grid, widths, slope), reps, seed, test)


def gate_counted(cube, grid, widths, reps, seed=0, slope=0.0, test="fixed"):
    """`gate_count` as `coupled_widths.counted`."""
    return coupled_widths.counted(gate_count, f"the simulated gate's {test} test does not reach {verdicts.POWER} at drift "
                                  f"{slope:+g} by {COUNT_CAP} seeds", cube, grid, widths, reps, seed, slope, test)


def gate_calibration(cube, grid, widths, count, reps, pipeline_reps, seed=0):
    """Gate 2.1's calibration on ``cube``'s `loss_law`: {"rates": [{"slope", "n", "test", `gate_rates`' rates}] at
    drift ±τ (Llama's, the fixed test's null edges) and 0 (the falls test's null edge, the fixed test's power) at 2, 3
    and ``count`` compared seeds, "mutants": {name: `gate_counted`} at drift τ / 2 (fixed) and −τ (falls)}."""
    rows = []
    tau = analyze.drift_tolerance("llama")
    for slope in (tau, -tau, 0.0):
        law = loss_law(cube, grid, widths, slope)
        for n in sorted({2, 3, *([count] if count else [])}):
            for test in ("fixed", "falls") if slope == 0 else ("fixed",):
                rows.append({"slope": slope, "n": n, "test": test,
                             **gate_rates(law, reps, seed, test=test, looks=(n,))})
    mutants = {"fixed at +tau/2": gate_counted(cube, grid, widths, pipeline_reps, seed, tau / 2, "fixed"),
               "falls at -tau": gate_counted(cube, grid, widths, pipeline_reps, seed, -tau, "falls")}
    return {"rates": rows, "mutants": mutants}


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
    silently): per-width variance, cross-width correlation, the per-seed slope (`verdicts.drift_slope` at the
    seed-mean offsets, data-dependent, so the t is approximate) and its TOST at τ (`verdicts.drift_tost`)."""
    axis = [math.log2(w) for w in widths]
    fits = [[vertex(grid, cube[i, :, s]) for i in range(len(axis))] for s in range(cube.shape[2])]
    interior = [s for s, row in enumerate(fits) if not any(edge for *_, edge in row)]
    excluded = len(fits) - len(interior)
    if len(interior) < 3:
        return {"seeds": len(interior), "excluded": excluded, "reason": "fewer than 3 seeds with every vertex interior"}
    vertices = np.array([[v for v, _, _ in fits[s]] for s in interior])
    offsets = np.array([[d for _, d, _ in fits[s]] for s in interior]).mean(axis=0)
    sigma, corr = cs.covariance(vertices)
    tost = verdicts.drift_tost(axis, vertices, offsets, TAU)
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


def difference_counts(cube, grid, widths):
    """{test: {"n", "reason", "v"}} of the derivative test at each step of STEPS_FROM_CENTRE."""
    z, out = [math.log2(w) for w in widths], {}
    for steps in STEPS_FROM_CENTRE:
        try:
            D, K = difference_quotients(cube, grid, steps)
        except ValueError as error:
            out[f"derivative {steps}h"] = {"n": None, "reason": str(error), "v": None}
            continue
        variance = coupled_widths.valued(derivative_variance, "", D, K, z)
        out[f"derivative {steps}h"] = {**coupled_widths.counted(derivative_count, "", D, K, z), "v": variance["value"]}
    return out


def curve_counts(cube, grid, widths, per_seed, gate):
    """{"gate", "per-seed"}: ``gate`` (`gate_counted`) and the per-seed TOST's count, each with its ``v``, the
    per-seed variance of the drift statistic (the gate's bounds have none: None)."""
    return {"gate": {**gate, "v": None},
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


def combinations(record, designs, controls, seed, pipeline_reps=PIPELINE_REPS):
    """{(design, control): {test: {"n", "reason", "v"}}} (`TESTS`). Without ``controls`` only "none" on all seeds, reusing the
    full-seed statistics; with them "none" and "init" on the seeds after the first CONTROL_PILOT, the same seeds."""
    widths, grid, pilot = record["widths"], record["grid"], coupled_widths.CONTROL_PILOT
    out = {}
    for design in record["designs"]:
        cube = losses_cube(record, design)
        if controls is None:
            found = designs[design]
            out[design, "none"] = {**curve_counts(cube, grid, widths, found["per_seed"], found["gate"]),
                                   **difference_counts(cube, grid, widths)}
            continue
        if cube.shape[2] <= pilot:
            raise ValueError(f"{cube.shape[2]} seeds leave none after the {pilot} of the controls' pilot")
        features = coupled_widths.feature_matrix([controls["designs"][design][str(w)][str(lr)]
                                                  for w in widths for lr in grid])
        out[design, "none"] = view_counts(cube[:, :, pilot:], grid, widths, seed, pipeline_reps)
        try:
            view = controlled_cube(cube, features)
        except ValueError as error:
            out[design, "init"] = {test: {"n": None, "reason": str(error), "v": None} for test in TESTS}
        else:
            out[design, "init"] = view_counts(view, grid, widths, seed, pipeline_reps)
    return out


def view_counts(cube, grid, widths, seed, pipeline_reps):
    """{test: {"n", "reason", "v"}} (`TESTS`) of the losses ``cube`` (width x lr x seed)."""
    return {**curve_counts(cube, grid, widths, per_seed_statistics(cube, grid, widths),
                           gate_counted(cube, grid, widths, pipeline_reps, seed)),
            **difference_counts(cube, grid, widths)}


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


def analyse(record, reps=REPS, seed=0, controls=None, pipeline_reps=PIPELINE_REPS):
    """{"designs": {design: {"mean_curve", "failures", "per_seed", "gate"}}, "reduction", "calibration", "nested",
    "combinations", "gate"} of a record. ``gate`` (per design): `gate_counted` on all seeds; ``reduction``: ratios of
    `mean_curve_statistics`' slope variances; ``calibration``: on the registered and coupled designs, {"rates": at slope
    ±TAU `cs.drift_rates` at the jackknife per-seed vertex covariance, each at the design's seed count, "gate":
    `coupled_widths.valued` of `gate_calibration` at the gate's count}; ``gate`` (`coupled_widths.gate_counts` of
    `combinations`): per design x control x test the count, the per-seed variance ``v`` of its statistic and the
    information TAU² / v."""
    if controls is not None:
        check_controls(record, controls)
    grid, widths = record["grid"], record["widths"]
    cubes = {design: losses_cube(record, design) for design in record["designs"]}
    designs = {design: {"mean_curve": mean_curve_statistics(cube, grid, widths), "failures": failures(cube, grid, widths),
                        "per_seed": per_seed_statistics(cube, grid, widths),
                        "gate": gate_counted(cube, grid, widths, pipeline_reps, seed)}
               for design, cube in cubes.items()}
    ok = {d: s["mean_curve"]["slope_variance"] for d, s in designs.items() if "reason" not in s["mean_curve"]}
    rng = np.random.default_rng(seed)
    calibration = {design: {"rates": {sign * TAU: cs.drift_rates(c["per_seed_sigma"], c["axis"], c["offsets"], sign * TAU,
                                                                 TAU, c["seeds"], CALIBRATION_LEVEL, reps, rng)
                                      for sign in (1, -1)},
                            "gate": coupled_widths.valued(gate_calibration, "", cubes[design], grid, widths,
                                                          designs[design]["gate"]["n"], reps, pipeline_reps, seed)}
                   for design in ("registered", "coupled") if design in ok for c in [designs[design]["mean_curve"]]}
    found = combinations(record, designs, controls, seed, pipeline_reps)
    combos = [(design, control, test) for (design, control) in found for test in TESTS]
    gate = coupled_widths.gate_counts(
        {c: [found[c[:2]][c[2]]] for c in combos},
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
            primary.append([design, m["reason"], *["-"] * 5])
        else:
            factor = " / ".join(f"{k} {v:.2f}" for k, v in result["reduction"].items()) if design == "coupled" else "-"
            primary.append([design, m["seeds"], f"{m['mean_correlation']:.2f}", f"{m['slope']:+.3f}",
                            f"{math.sqrt(m['slope_variance']):.3f}", factor,
                            coupled_widths.count_text(s["gate"]) if s["gate"]["n"] else s["gate"]["reason"]])
        failed += [[design, f["width"], f["diverged"], f["edge"]] for f in s["failures"]]
        if "reason" in p:
            secondary.append([design, p["seeds"], p["excluded"], p["reason"], "-", "-", "-"])
        else:
            low, high = p["tost"]["bounds"]
            secondary.append([design, p["seeds"], p["excluded"], f"{p['mean_correlation']:.2f}",
                              f"{p['slope_variance']:.3g}", f"[{low:.3f}, {high:.3f}]", p["tost"]["fixed"]])
    lines = [f"Drift tolerance tau = {TAU:g} (PROTOCOL Llama D = {DOUBLINGS} doublings). Every design is evaluated on the "
             f"same fixed val split ({SPLITS['val']} tokens, one source).", "",
             "Primary: the seed-mean-curve drift statistic (vertex of the seed-mean curve per width, weighted drift "
             "slope); variances by the delete-one-seed jackknife over all seeds; reduction = slope-variance ratio to the "
             f"coupled design; gate n = gate 2.1's simulated compared-seed count (`gate_count`), {GATE_ASSUMES}; "
             f"{coupled_widths.ESTIMATE}.", "",
             coupled_widths.table(["design", "seeds", "mean corr", "slope", "slope se", "reduction", "gate n"], primary),
             "", "Failures per width: seeds with a diverged run, and (apart) seeds whose finite curve has its minimum "
             "on the grid edge.", "",
             coupled_widths.table(["design", "width", "diverged seeds", "edge seeds"], failed), "",
             "Secondary: per-seed vertices; seeds with an edge vertex or a diverged neighbour are excluded.", "",
             coupled_widths.table(["design", "seeds used", "seeds excluded", "mean corr", "slope var",
                                   "per-seed TOST 90% bounds", "fixed"], secondary)]
    if result["calibration"]:
        lines += ["", f"Calibration at level {CALIBRATION_LEVEL}, {coupled_widths.CONDITIONAL}, each design's seed count: rate "
                  "of declaring fixed at slope +-tau (should not exceed the level). per_seed: `verdicts.drift_tost` on "
                  "vertices drawn at the jackknife vertex covariance."]
        for design, found in result["calibration"].items():
            for slope, rates in found["rates"].items():
                lines.append(f"- {design}, slope {slope:+g}: " + ", ".join(
                    f"{k} {r:.3f}+-{se:.3f}" for k, (r, se) in rates.items()))
        lines += ["", render_gate_calibration(result["calibration"])]
    return "\n".join([*lines, "", render_combinations(result), "", render_nested(result)])


def render_gate_calibration(calibration):
    """`gate_calibration`'s rates and its mutants' counts, per design."""
    rows, counts, notes = [], [], []
    for design, found in calibration.items():
        gate = found["gate"]["value"]
        if gate is None:
            notes.append(f"- {design}: {found['gate']['reason']}")
            continue
        rows += [[design, f"{r['slope']:+g}", r["test"], r["n"], f"{r['pass']:.3f}", f"{r['null']:.3f}",
                  "-" if r["null pass"] is None else f"{r['null pass']:.3f}"] for r in gate["rates"]]
        counts += [[design, name, coupled_widths.count_text(c) if c["n"] else c["reason"]]
                   for name, c in gate["mutants"].items()]
    return "\n".join([
        f"Gate 2.1 through the collector ({GATE_ASSUMES}), {coupled_widths.CONDITIONAL}: per drift, test and n compared "
        "seeds, the pass rate, the share of draws whose truth on the collector's grids is in the test's null (fixed: "
        "|slope| >= tau; falls: slope >= 0) and the pass rate among those (at most the level).", "",
        coupled_widths.table(["design", "drift", "test", "n", "pass", "null", "null pass"], rows), "",
        f"Mutant counts (power {verdicts.POWER}; {coupled_widths.ESTIMATE}):", "",
        coupled_widths.table(["design", "mutant", "compared seeds"], counts), *notes])


def render_combinations(result):
    """Gate 2.1's seed count per design x control x test (`coupled_widths.gate_table`, baseline independent / none /
    per-seed: the gate's bounds have no per-seed variance) and the notes of the counts that are missing or carry a reason."""
    pilot = result["pilot"]
    seeds = "all seeds" if pilot is None else f"the seeds after the first {pilot} (the pilot fitting B)"
    notes = [f"- {design}/{control} {test}: {stats[test]['reason']}"
             for (design, control), stats in result["combinations"].items() for test in TESTS
             if stats[test]["reason"]]
    return "\n".join([
        f"Gate 2.1 drift seed count by design x control x test, on {seeds}, {coupled_widths.CONDITIONAL}. Each count "
        f"assumes zero drift (the toy's measured drift would fail at every count). gate: {GATE_ASSUMES}; per-seed: "
        "TOST on per-seed vertices with every seed on the full grid, the t power rule (`cs.drift_count`) at their measured slope spread (exact t for "
        "Gaussian per-seed vertices; assumes every seed's vertex interior); derivative: TOST on -sum w D / kappa "
        "(eq. 66), the t power rule at U's measured spread (exact only at kappa-hat = kappa); h: the finite-difference "
        "step of D, K, in grid steps. Control init: role norms of the init, exact mean 0. v: the per-seed variance of "
        "the statistic; information = tau^2 / v; cut "
        f"= v_baseline / v (P28 eq. 43); count ratio = N_baseline / N. {coupled_widths.ESTIMATE}.", "",
        coupled_widths.gate_table(result["gate"], ("independent", "none", "per-seed")), "",
        "Ranked against the gate's count of the same design and control (N_gate / N; above 1: fewer seeds):", "",
        coupled_widths.table(["design", "control", "ranking"], ranking(result["combinations"])), "", *notes])


def ranking(combinations):
    """Per design and control, the tests with a count in ascending order, each with N_gate / N."""
    rows = []
    for (design, control), stats in combinations.items():
        gate = stats["gate"]["n"]
        ranked = sorted((stats[test]["n"], test) for test in TESTS if stats[test]["n"] is not None)
        rows.append([design, control, ", ".join(
            f"{test} {coupled_widths.count_text(stats[test])}" + (f" ({gate / n:.2f})" if gate else "")
            for n, test in ranked) or "-"])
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
    p.add_argument("--families", nargs="+", choices=("toy", *CALIBRATION_LAWS),
                   help="print PROTOCOL's gate 2.1 calibration table rows of these laws (--reps draws; nothing is measured)")
    p.add_argument("--null-reps", type=int, default=NULL_REPS, help="with --families: draws per size cell")
    p.add_argument("--record", help="with --families toy: the CPU record JSON (this module's own output)")
    p.add_argument("--analyse", help="print the tables of this record JSON; nothing is measured")
    p.add_argument("--controls", help="write the control features of this record JSON to --out; builds models only")
    p.add_argument("--with-controls", help="with --analyse: the controls JSON (--controls's output) of the record")
    p.add_argument("--reps", type=int, default=REPS, help="calibration draws")
    p.add_argument("--pipeline-reps", type=int, default=PIPELINE_REPS, help="draws per seed count of the gate count")
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--out", default=str(ROOT / "llama.json"))
    p.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--grid", type=float, nargs="+", default=list(GRID))
    p.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    args = p.parse_args()
    if args.families:
        print("\n".join([CALIBRATION_HEADER, *calibration_rows(args.families, args.reps, args.null_reps, args.record)]))
        return
    if args.controls:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(control_features(json.loads(Path(args.controls).read_text())), indent=1) + "\n")
        return
    record = (json.loads(Path(args.analyse).read_text()) if args.analyse
              else measure(args.designs, args.seeds, args.grid, args.widths, args.workers, args.out))
    controls = json.loads(Path(args.with_controls).read_text()) if args.with_controls else None
    print(render(analyse(record, args.reps, controls=controls, pipeline_reps=args.pipeline_reps)))


if __name__ == "__main__":
    main()
