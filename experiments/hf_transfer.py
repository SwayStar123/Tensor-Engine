"""CPU learning-rate transfer on Hugging Face / timm models, as pre-registered in hf_transfer_preregistration.md.

    python -m experiments.hf_transfer run --model llama --sweep W --out results/hf_transfer
    python -m experiments.hf_transfer analyze --out results/hf_transfer
    python -m experiments.hf_transfer plot --out results/hf_transfer
    python -m experiments.hf_transfer run --model llama --sweep W --followup --out results/hf_transfer_matched
    python -m experiments.hf_transfer run --model vit --diagnostic --data <cifar> --out results/hf_transfer_diag
    python -m experiments.hf_transfer analyze --diagnostic --compare results/hf_transfer_matched

The engine arm uses only the public API (`trace`, `derive_for`, `parameterize`, `Traced.init_`, `apply_multipliers`,
`param_groups`); per-role lr multipliers also use the release experiment's graph-derived `engine_roles`.
Everything the schedule decides is a pure function of the run files, so a sweep resumes and the analysis recomputes
every grid centre.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import math
import multiprocessing
import os
import pickle
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from packaging.version import Version
from torch import nn

import tensor_engine
from experiments import verdicts
from experiments.tinystories import path as default_shard
from experiments.tinystories import splits, windows
from tensor_engine import ADAM, Undetermined, derive_for, format_table, parameterize, trace

MODELS = ("llama", "vit")
ARMS = {"W": ("sp", "mup", "engine"), "L": ("sp", "engine")}
AXIS = {"W": 0, "L": 1}                       # index into a (width, depth) condition
SEEDS = (1, 2, 3)
VOCAB, TRACE_LEN, IMAGE, CLASSES = 256, 16, 32, 10
BETAS, EPS, WEIGHT_DECAY, CLIP = (0.9, 0.95), 1e-8, 0.1, 1.0
WARMUP, FLOOR = 0.02, 0.1                      # warmup fraction of steps; cosine floor as a fraction of peak
LOG2_STEP = verdicts.STEP                      # grid spacing in log2 lr
VAL_SEED, TEST_SEED, SPLIT_SEED = 1000, 1001, 2000
EVAL_CHUNK = 128
RULE_FIELDS = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
MIN_SLOPE_POINTS = 3


@dataclass(frozen=True)
class Protocol:
    steps: int = 400
    head_dim: int = 32
    seq: int = 128
    llama_batch: int = 16
    vit_batch: int = 32
    eval_windows: int = 512
    val_images: int = 2500
    test_images: int = 2500
    proxy: tuple = (128, 2)                    # (width, depth)
    widths: tuple = (64, 128, 256, 512)
    depths: tuple = (2, 4, 8)
    centre: float = -9.0                       # log2 lr at the proxy
    radius: int = 3                            # grid points each side of the centre
    extend_by: int = 2
    max_extensions: int = 4
    max_shifts: int = 2
    mup_seeds: tuple = (1,)                    # budget drop: muP runs these seeds only
    baseline_transfer_seeds: tuple = (1,)      # budget drop: SP / muP transfer at the targets uses these seeds
    matched_policies: bool = False             # no arm clips; no arm decays a parameter with ndim < 2
    sweeps: tuple = ("W", "L")


# The matched-policy follow-up at the width target (pre-registration, "Follow-up").
FOLLOWUP = {"widths": (128, 512), "mup_seeds": SEEDS, "baseline_transfer_seeds": SEEDS, "matched_policies": True,
            "sweeps": ("W",)}


# The registered diagnostic (pre-registration, "Diagnostic"): the engine at ViT d512 L2, log2 lr -10.0, with SP's eps
# and SP's >=2-D weight decay, under the follow-up's matched policies.
DIAGNOSTIC = "engine_sp_eps_wd"
DIAGNOSTIC_MODEL, DIAGNOSTIC_COND, DIAGNOSTIC_K = "vit", (512, 2), -20
ENGINE_ARMS = ("engine", DIAGNOSTIC)
DEFAULT_OUT, DIAGNOSTIC_OUT = "results/hf_transfer", "results/hf_transfer_diag"
MATCHED_OUT = "results/hf_transfer_matched"


class Point(NamedTuple):
    arm: str
    width: int
    depth: int
    k: int                                     # log2 lr = k * LOG2_STEP
    seed: int


Runs = dict[tuple, dict]  # (arm, width, depth) -> {(k, seed): run record}


# ---------------------------------------------------------------- conditions and schedule (pure)

def conditions(p: Protocol, sweep: str) -> list[tuple[int, int]]:
    """The sweep's (width, depth) conditions, outward from the proxy."""
    values = p.widths if sweep == "W" else p.depths
    conds = [(v, p.proxy[1]) if sweep == "W" else (p.proxy[0], v) for v in values]
    if p.proxy not in conds:
        raise ValueError(f"proxy {p.proxy} is not in the {sweep} sweep {conds}")
    return sorted(conds, key=lambda c: (abs(math.log2(c[AXIS[sweep]] / p.proxy[AXIS[sweep]])), c))


def grid_index(log2_lr: float) -> int:
    return math.floor(log2_lr / LOG2_STEP + 0.5)


def vertex(xs, ys) -> float | None:
    """Vertex of the parabola through three equally spaced points; None if a loss is infinite or it is not convex."""
    if not all(math.isfinite(y) for y in ys):
        return None
    curvature = ys[0] - 2 * ys[1] + ys[2]
    if curvature <= 0:
        return None
    return xs[1] + (xs[1] - xs[0]) * (ys[0] - ys[2]) / (2 * curvature)


def seed_optimum(xs, ys) -> float | None:
    """One seed's optimum: the vertex if convex with an interior minimum, else its best of the three points."""
    v = vertex(xs, ys)
    if v is not None and xs[0] < v < xs[2]:
        return v
    finite = [(y, x) for x, y in zip(xs, ys) if math.isfinite(y)]
    return min(finite)[1] if finite else None


def _best(losses: dict[int, float]) -> int | None:
    """Lowest-index minimiser, None if no loss is finite."""
    k = min(sorted(losses), key=losses.get)
    return k if math.isfinite(losses[k]) else None


def arm_seeds(p: Protocol, arm: str) -> tuple:
    return p.mup_seeds if arm == "mup" else SEEDS


def transfer_seeds(p: Protocol, arm: str) -> tuple:
    return SEEDS if arm == "engine" else p.baseline_transfer_seeds


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def seed1_grid(val, centre: int, p: Protocol):
    """Seed-1 grid after its edge extensions: (lo, hi, seed-1 points still missing)."""
    lo, hi = centre - p.radius, centre + p.radius
    extensions = 0
    while True:
        missing = [(k, 1) for k in range(lo, hi + 1) if (k, 1) not in val]
        if missing:
            return lo, hi, missing
        best = _best({k: val[(k, 1)] for k in range(lo, hi + 1)})
        if extensions == p.max_extensions or best not in (lo, hi):
            return lo, hi, []
        lo, hi = (lo - p.extend_by, hi) if best == lo else (lo, hi + p.extend_by)
        extensions += 1


def seed1_optimum(val, lo: int, hi: int) -> float | None:
    """Seed 1's vertex over its best point +- 1 if convex, else its best grid point (log2 lr); None if all infinite."""
    best = _best({k: val[(k, 1)] for k in range(lo, hi + 1)})
    if best is None:
        return None
    if lo < best < hi:
        xs = [(best + d) * LOG2_STEP for d in (-1, 0, 1)]
        v = vertex(xs, [val[(best + d, 1)] for d in (-1, 0, 1)])
        if v is not None:
            return v
    return best * LOG2_STEP


def grid_centres(conds: list, distance: Callable, p, val_of: Callable) -> tuple[dict[tuple, int | None], set[tuple]]:
    """Grid centre (index) of each condition (outward from the proxy `p.proxy`), None while the nearest earlier
    condition's seed-1 grid is unfinished, and the conditions that never get one: that grid has no finite seed-1 loss
    (or itself has no centre). `distance(a, b)` is the octave distance between conditions, `val_of(c)` the val
    losses."""
    out: dict[tuple, int | None] = {}
    dead: set[tuple] = set()
    for i, cond in enumerate(conds):
        if cond == p.proxy:
            out[cond] = grid_index(p.centre)
            continue
        near = min(conds[:i], key=lambda c: distance(c, cond))
        out[cond] = None
        if near in dead:
            dead.add(cond)
        elif out[near] is not None:
            val = val_of(near)
            lo, hi, missing = seed1_grid(val, out[near], p)
            if not missing:
                optimum = seed1_optimum(val, lo, hi)
                if optimum is None:
                    dead.add(cond)
                else:
                    out[cond] = grid_index(optimum)
    return out, dead


def centres(runs: Runs, p: Protocol, sweep: str, arm: str) -> tuple[dict[tuple, int | None], set[tuple]]:
    """`grid_centres` of one arm along a (width, depth) sweep."""
    axis = AXIS[sweep]
    return grid_centres(conditions(p, sweep), lambda a, b: abs(math.log2(a[axis] / b[axis])), p,
                        lambda c: losses(runs, arm, c))


def plan(val, centre: int, p: Protocol, seeds: tuple = SEEDS):
    """(points the schedule still needs, the multi-seed points tuned so far) for one arm at one condition."""
    lo, hi, missing = seed1_grid(val, centre, p)
    if missing:
        return missing, []
    best = _best({k: val[(k, 1)] for k in range(lo, hi + 1)})
    if best is None:
        return [], []
    points = [best - 1, best, best + 1]
    while True:
        missing = [(k, s) for k in points for s in seeds if (k, s) not in val]
        if missing:
            return missing, points
        means = {k: mean(val[(k, s)] for s in seeds) for k in points}
        top = _best(means)
        if top not in (points[0], points[-1]) or len(points) - 3 == p.max_shifts:
            return [], points
        points = [top - 1] + points if top == points[0] else points + [top + 1]


@dataclass
class Fit:
    points: list
    best: int | None                           # seed-averaged best grid index
    optimum: float | None                      # log2 lr
    why: str | None                            # reason the optimum is undetermined
    seed_optima: list


def fit_condition(val, centre: int | None, p: Protocol, seeds: tuple = SEEDS, step: float = LOG2_STEP) -> Fit:
    """The pre-registered optimum location of one arm at one condition; grid indices are `step` apart (log2 lr)."""
    missing, points = plan(val, centre, p, seeds) if centre is not None else (True, [])
    if missing:
        return Fit([], None, None, "incomplete", [None] * len(seeds))
    means = {k: mean(val[(k, s)] for s in seeds) for k in points}
    best = _best(means) if points else None
    if best is None:
        return Fit(points, None, None, "no finite loss", [None] * len(seeds))
    if best in (points[0], points[-1]):
        return Fit(points, best, None, "edge", [None] * len(seeds))
    trio = (best - 1, best, best + 1)
    xs = [k * step for k in trio]
    seed_optima = [seed_optimum(xs, [val[(k, s)] for k in trio]) for s in seeds]
    optimum = vertex(xs, [means[k] for k in trio])
    why = None
    if optimum is None:
        why = "diverged neighbour" if any(math.isinf(means[k]) for k in trio) else "not convex"
    return Fit(points, best, optimum, why, seed_optima)


def ls_slope(xs, ys) -> float | None:
    """Least-squares slope, None with fewer than MIN_SLOPE_POINTS points."""
    if len(xs) < MIN_SLOPE_POINTS:
        return None
    return float(np.polyfit(xs, ys, 1)[0])


def arm_stats(axis: list[float], fits: list[Fit], tolerance: float) -> dict:
    """Drift slope of one arm's determined optima over a sweep (axis in doublings), its two one-sided (1 - LEVEL)
    bounds and the calibrated drift tests at tolerance τ: fixed within ±τ (TOST), falling, past ±τ (one-sided); with
    fewer than MIN_SLOPE_POINTS optima no test passes."""
    pairs = [(a, f.optimum) for a, f in zip(axis, fits) if f.optimum is not None]
    xs, ys = [a for a, _ in pairs], [o for _, o in pairs]
    out = {"fits": fits, "determined": all(f.optimum is not None for f in fits), "slope": ls_slope(xs, ys),
           "tolerance": tolerance, "bounds": None, "fixed": False, "negative": False, "drifts": False}
    if len(xs) >= MIN_SLOPE_POINTS:
        low, high = verdicts.drift_bounds(xs, ys)
        out.update(bounds=[low, high], fixed=verdicts.drift_fixed(xs, ys, tolerance),
                   negative=verdicts.drift_negative(xs, ys), drifts=low > tolerance or high < -tolerance)
    return out


def doublings(proxy: tuple, target: tuple, axes) -> float:
    """D: doublings from the proxy to the transfer target, the same along every grown axis (a pair grows them
    together)."""
    values = {math.log2(target[i] / proxy[i]) for i in axes}
    if len(values) != 1:
        raise ValueError(f"the axes {list(axes)} grow by different doublings {sorted(values)} from {proxy} to {target}")
    return values.pop()


def engine_verdict(stats: dict) -> dict:
    """The engine's optimum is determined everywhere and shown fixed within ±τ (`verdicts.drift_fixed`)."""
    checks = {"determined": stats["determined"], "fixed": stats["fixed"]}
    return {"checks": checks, "pass": all(checks.values())}


def gate(sweep: str, arms: dict) -> dict:
    """Gate verdict of one model and sweep; W adds SP's falling optimum (`verdicts.drift_negative`) and the reading of
    an engine failure: an engine finding if μP passes the engine's verdict, finite-size first if μP is shown to drift
    past ±τ."""
    out = engine_verdict(arms["engine"])
    if sweep == "W":
        out["checks"]["sp_drift"] = arms["sp"]["negative"]
        mup = arms["mup"]
        out["reading"] = None if out["pass"] else ("engine finding" if engine_verdict(mup)["pass"] else (
            "finite-size first" if mup["drifts"] else None))
        out["pass"] = all(out["checks"].values())
    return out


def anchor(val, centre: int, p) -> list[int]:
    """The proxy's seed-1 grid argmin and its neighbours (grid indices), where seeds 2.. run; ValueError while the grid
    is incomplete or when its best point is no interior one."""
    lo, hi, missing = seed1_grid(val, centre, p)
    if missing:
        raise ValueError("the proxy's seed-1 grid is incomplete")
    best = _best({k: val[(k, 1)] for k in range(lo, hi + 1)})
    if best is None or best in (lo, hi):
        raise ValueError(f"the proxy's seed-1 best point is no interior grid point ({best} in [{lo}, {hi}])")
    return [best - 1, best, best + 1]


def missing_at(val, ks, seeds) -> list[tuple]:
    return [(k, s) for s in seeds for k in ks if (k, s) not in val]


def anchor_table(val, ks, seeds) -> list[list[float]]:
    """Val losses at the anchor ``ks``, one row per seed; ValueError when a run is missing or diverged."""
    if missing := missing_at(val, ks, seeds):
        raise ValueError(f"the anchor lacks {missing}")
    table = [[val[(k, s)] for k in ks] for s in seeds]
    if not all(math.isfinite(v) for row in table for v in row):
        raise ValueError("a seed diverged at the anchor")
    return table


def spread(val, ks, seeds) -> float:
    """σ̂: the across-seed sd of an arm's val loss at the anchor, pooled over its three lrs (seed shift included)."""
    return math.sqrt(mean(float(np.var(column, ddof=1)) for column in zip(*anchor_table(val, ks, seeds))))


def paired_design(engine_val, sp_val, centre: int, p, looks: tuple = ()) -> dict:
    """Δ = tolerance(κ's lower bound) from the Engine's proxy curve at seed 1's anchor without seed 1, which chose it,
    and the power rule's seed count n at the spread √2 max(σ̂_Engine, σ̂_SP) over seeds SEEDS. Without ``looks`` κ is
    bounded once at LEVEL from SEEDS[1:]; with them (verdicts.LOOKS) by `verdicts.sequential_curvature` over that many seeds
    2.., and ``pending`` lists the Engine's proxy points (k, seed) the next look needs. Undetermined: None, `why`."""
    out = {"delta": None, "spread": None, "seeds": None, "pending": [], "why": None}
    try:
        ks = anchor(engine_val, centre, p)
        if not looks:
            bound = verdicts.curvature_bound(anchor_table(engine_val, ks, SEEDS[1:]), verdicts.LEVEL)[1]
        else:
            tables = []
            for count in looks:
                seeds = range(2, count + 2)
                if pending := missing_at(engine_val, ks, seeds):
                    return {**out, "pending": pending, "why": f"the look at {count} seeds besides seed 1 is pending"}
                tables.append(anchor_table(engine_val, ks, seeds))
                bound, done = verdicts.sequential_curvature(tables)
                if done:
                    break
            if bound is None:
                raise ValueError("the curvature bound is not positive after the last look")
        out["delta"] = float(verdicts.tolerance(bound))    # ValueError unless the bound is positive
        sp_ks = anchor(sp_val, centre, p)
        out["spread"] = math.sqrt(2) * max(spread(engine_val, ks, SEEDS), spread(sp_val, sp_ks, SEEDS))
        out["seeds"] = verdicts.seed_count(out["delta"], out["spread"])
    except ValueError as error:
        out["why"] = str(error)
    return out


def claim(a: dict | None, b: dict | None, delta: float | None) -> dict | None:
    """Rows a and b (test losses) compared seed against seed (a seed sets both arms' init draw and data order): the
    differences a - b, their mean and 90% interval, and at Δ the TOST ("matches", `verdicts.equivalent`) and the
    non-inferiority test ("not worse", `verdicts.non_inferior`); untested (`why`) when the rows ran other seeds, or
    fewer than 2, or Δ is undetermined."""
    if not (a and b):
        return None
    out = {"seeds": [a["seed_ids"], b["seed_ids"]], "delta": delta, "diffs": None, "gap": None, "interval": None,
           "dropped": [], "matches": None, "not_worse": None, "why": None}
    if a["seed_ids"] != b["seed_ids"] or len(a["seed_ids"]) < 2:
        return {**out, "why": f"not paired: seeds {a['seed_ids']} vs {b['seed_ids']}"}
    ours, theirs = dict(zip(a["seed_ids"], a["test"])), dict(zip(b["seed_ids"], b["test"]))
    diffs = verdicts.differences(ours, theirs)
    finite = [d for d in diffs if math.isfinite(d)]
    out.update(seeds=a["seed_ids"], diffs=diffs, dropped=verdicts.dropped(ours, theirs))
    if len(finite) >= 2:
        out.update(gap=mean(finite), interval=[float(x) for x in verdicts.interval(finite)])
    if delta is None:
        return {**out, "why": "Δ undetermined"}
    return {**out, "matches": verdicts.equivalent(ours, theirs, delta),
            "not_worse": verdicts.non_inferior(ours, theirs, delta)}


def losses(runs: Runs, arm: str, cond: tuple, field: str = "val") -> dict[tuple, float]:
    return {ks: (math.inf if r[field] is None else r[field]) for ks, r in runs.get((arm, *cond), {}).items()}


def sweep_points(runs: Runs, p: Protocol, sweep: str) -> list[Point]:
    """Points the schedule can run now, earlier conditions first."""
    arms = ARMS[sweep]
    starts = {arm: centres(runs, p, sweep, arm)[0] for arm in arms}
    points = []
    for cond in conditions(p, sweep):
        for arm in arms:
            if starts[arm][cond] is not None:
                missing, _ = plan(losses(runs, arm, cond), starts[arm][cond], p, arm_seeds(p, arm))
                points += [Point(arm, *cond, k, s) for k, s in missing]
    return points


def sweep_fits(runs: Runs, p: Protocol, sweep: str) -> dict[str, list[Fit]]:
    """Each arm's fits, in `conditions` order; a condition with no centre (see `centres`) is undetermined."""
    conds = conditions(p, sweep)
    out = {}
    for arm in ARMS[sweep]:
        starts, dead = centres(runs, p, sweep, arm)
        seeds = arm_seeds(p, arm)
        out[arm] = [Fit([], None, None, "no centre", [None] * len(seeds)) if c in dead
                    else fit_condition(losses(runs, arm, c), starts[c], p, seeds) for c in conds]
    return out


def transfer_indices(fits: dict[str, list[Fit]]) -> dict[str, int | None]:
    """Each arm's proxy optimum rounded to the grid (the proxy is the first condition); None if undetermined."""
    return {arm: (None if f[0].optimum is None else grid_index(f[0].optimum)) for arm, f in fits.items()}


def target(p: Protocol, sweep: str) -> tuple[int, int]:
    """The sweep's farthest condition from the proxy."""
    return conditions(p, sweep)[-1]


def transfer_points(runs: Runs, p: Protocol, sweep: str) -> list[Point]:
    """Seeds of each arm's proxy lr at the sweep's target that have not run yet."""
    cond = target(p, sweep)
    ks = transfer_indices(sweep_fits(runs, p, sweep))
    return [Point(arm, *cond, k, s) for arm, k in ks.items() if k is not None
            for s in transfer_seeds(p, arm) if (k, s) not in runs.get((arm, *cond), {})]


# ---------------------------------------------------------------- models and data

class TokenLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model(tokens, return_dict=False)[0]


class ImageLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image)


def build_llama(width: int, depth: int, p: Protocol) -> nn.Module:
    import transformers
    heads = width // p.head_dim
    config = transformers.LlamaConfig(
        vocab_size=VOCAB, hidden_size=width, intermediate_size=11 * width // 4, num_hidden_layers=depth,
        num_attention_heads=heads, num_key_value_heads=max(1, heads // 2), head_dim=p.head_dim,
        max_position_embeddings=p.seq, attention_dropout=0.0, tie_word_embeddings=False)
    return TokenLogits(transformers.LlamaForCausalLM(config))


def build_vit(width: int, depth: int, p: Protocol) -> nn.Module:
    from timm.models.vision_transformer import VisionTransformer
    return ImageLogits(VisionTransformer(img_size=IMAGE, patch_size=4, embed_dim=width, depth=depth,
                                         num_heads=width // p.head_dim, mlp_ratio=4, num_classes=CLASSES))


BUILD = {"llama": build_llama, "vit": build_vit}
LIBRARY = {"llama": "transformers", "vit": "timm"}


@dataclass
class Data:
    train_batch: Callable[[np.random.Generator], tuple]
    val: list
    test: list


def _chunks(x, y) -> list:
    return [(x[i:i + EVAL_CHUNK], y[i:i + EVAL_CHUNK]) for i in range(0, len(x), EVAL_CHUNK)]


def text_data(p: Protocol, source) -> Data:
    parts = splits((("train", 0.9), ("val", 0.95), ("test", 1.0)), source)
    def pairs(name, count, rng):
        w = windows(parts[name], count, p.seq, rng, device="cpu")
        return w[:, :-1], w[:, 1:]

    def fixed(name, seed):
        return _chunks(*pairs(name, p.eval_windows, np.random.default_rng(seed)))
    return Data(lambda rng: pairs("train", p.llama_batch, rng), fixed("val", VAL_SEED), fixed("test", TEST_SEED))


def split_indices(n_train: int, n_test: int, val_images: int, test_images: int) -> tuple[torch.Tensor, ...]:
    """Index tensors (train, val, test): a fixed seeded permutation puts the last ``val_images`` training images in val,
    a fixed seeded ``test_images`` of the test images are test."""
    if val_images >= n_train:
        raise ValueError(f"val_images {val_images} leaves no training images of {n_train}")
    if test_images > n_test:
        raise ValueError(f"test_images {test_images} exceeds the {n_test} test images")
    order = torch.as_tensor(np.random.default_rng(SPLIT_SEED).permutation(n_train))
    test = torch.as_tensor(np.random.default_rng(TEST_SEED).permutation(n_test)[:test_images])
    return order[:-val_images], order[-val_images:], test


def read_cifar(root, names) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 (N, 3, 32, 32) images and their labels from CIFAR-10 python batch files of the folder `root`."""
    batches = [pickle.loads((Path(root) / name).read_bytes(), encoding="bytes") for name in names]
    x = torch.tensor(np.concatenate([b[b"data"] for b in batches])).view(-1, 3, IMAGE, IMAGE)
    return x, torch.tensor(np.concatenate([b[b"labels"] for b in batches]), dtype=torch.long)


def pixels(x: torch.Tensor) -> torch.Tensor:
    """uint8 images to float in [-1, 1]."""
    return x.float() / 127.5 - 1


def image_data(p: Protocol, root) -> Data:
    x, y = read_cifar(root, [f"data_batch_{i}" for i in range(1, 6)])
    test_x, test_y = read_cifar(root, ["test_batch"])
    train, val, test = split_indices(len(x), len(test_x), p.val_images, p.test_images)

    def batch(rng):
        idx = train[torch.as_tensor(rng.integers(0, len(train), p.vit_batch))]
        return pixels(x[idx]), y[idx]
    return Data(batch, _chunks(pixels(x[val]), y[val]), _chunks(pixels(test_x[test]), test_y[test]))


@cache
def load_data(model: str, source, p: Protocol) -> Data:
    return (text_data if model == "llama" else image_data)(p, source)


# ---------------------------------------------------------------- arms

def derived_rules(derivation, optimizer) -> dict:
    """The optimizer's rules of a derivation; refuses a derivation with issues and rules the theory leaves
    undetermined."""
    if derivation.issues:
        raise RuntimeError(f"engine derivation issues: {derivation.issues}")
    rules = parameterize(derivation, optimizer)
    undetermined = [f"{name}.{field}" for name, rule in rules.items() for field in RULE_FIELDS
                    if isinstance(getattr(rule, field), Undetermined)]
    if undetermined:
        raise RuntimeError(f"engine rules undetermined: {undetermined}")
    return rules


def check_adamw_executable(rules: dict) -> None:
    """Refuse a rule that has a step torch AdamW cannot execute (frozen parameters, `lr` None, are exempt)."""
    unsupported = [name for name, rule in rules.items()
                   if rule.lr is not None and not (rule.plain_step and not rule.gradient_coupled_l2)]
    if unsupported:
        raise RuntimeError(f"engine rules torch AdamW cannot execute (plain_step / gradient_coupled_l2): {unsupported}")


@cache
def engine(model: str, p: Protocol):
    """Traced model, derivation and rules at the proxy width; refuses issues, undetermined rules and steps AdamW
    cannot execute."""
    widths = (p.proxy[0], 2 * p.proxy[0])
    if model == "llama":
        traced = trace(lambda width: build_llama(width, 1, p), lambda m: (torch.randint(0, VOCAB, (2, TRACE_LEN)),),
                       widths, {"tokens": "BT"}, stacks={"model.model.layers": "depth"})
    else:
        traced = trace(lambda width, depth: build_vit(width, depth, p), lambda m: (torch.randn(2, 3, IMAGE, IMAGE),),
                       None, {"image": "BCHW"}, axes={"width": widths, "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    rules = derived_rules(derivation, ADAM)
    check_adamw_executable(rules)
    return traced, derivation, rules


def width_role(name: str, shape: tuple, wide_shape: tuple) -> str:
    """Role of a tensor from its (fan_out, fan_in) ratios under width doubling, never from its name: (2, 2) hidden,
    (1, 2) output, any other doubling input; 1-D tensors are vectors."""
    ratios = [b / a for a, b in zip(shape[:2], wide_shape[:2])]
    if any(r not in (1, 2) for r in ratios):
        raise ValueError(f"{name}: unsupported width shape ratios {ratios}")
    if len(shape) < 2:
        return "vector"
    return "hidden" if ratios == [2, 2] else "output" if ratios == [1, 2] else "input"


@cache
def width_roles(model: str, depth: int, p: Protocol):
    """Parameter name -> (role, base shape) from the shapes of the proxy-width build and its double (never names).

    Both leading dims width-scaled = hidden; only fan-in = output; else input. An embedding table is input.
    """
    base, twice = (BUILD[model](w, depth, p) for w in (p.proxy[0], 2 * p.proxy[0]))
    tables = {f"{m}.{n}" if m else n for m, mod in base.named_modules() if isinstance(mod, nn.Embedding)
              for n, _ in mod.named_parameters(recurse=False)}
    wide = dict(twice.named_parameters())
    roles = {}
    for name, parameter in base.named_parameters():
        role = width_role(name, tuple(parameter.shape), tuple(wide[name].shape))
        roles[name] = ("input" if role == "output" and name in tables else role, tuple(parameter.shape))
    return roles


def ordinary_groups(net: nn.Module, lr: float, lr_scale: dict) -> list[dict]:
    return [{"params": [prm], "lr": lr * lr_scale.get(name, 1.0), "betas": BETAS, "eps": EPS,
             "weight_decay": WEIGHT_DECAY if prm.ndim >= 2 else 0.0} for name, prm in net.named_parameters()]


def _mup_groups(net: nn.Module, roles: dict, lr: float) -> list[dict]:
    """TP5 Table 3 in base-width form: SP init x n~^-1/2 (hidden) or n~^-1 (output); Adam lr / n~ for both."""
    lr_scale = {}
    with torch.no_grad():
        for name, prm in net.named_parameters():
            role, base_shape = roles[name]
            if role in ("hidden", "output"):
                ntilde = prm.shape[1] / base_shape[1]
                prm.mul_(ntilde ** -0.5 if role == "hidden" else 1 / ntilde)
                lr_scale[name] = 1 / ntilde
    return ordinary_groups(net, lr, lr_scale)


def _scale_role_lr(traced, rules, groups: list[dict], role_lr: dict) -> None:
    """Multiply each group's lr by the multiplier of its graph-derived role; AdamW's lr-coupled decay follows."""
    from experiments.release.arms import apply_role_lr, engine_roles   # the release stack loads only for role runs
    roles = engine_roles(traced, rules)
    absent = set(role_lr) - set(roles.values())
    if absent:
        raise ValueError(f"role_lr names roles no parameter has: {sorted(absent)} "
                         f"(the model's: {sorted(set(roles.values()))})")
    apply_role_lr(traced, groups, roles, role_lr)


def _engine_groups(p: Protocol, arm: str, net: nn.Module, setup: tuple, scale: dict, lr: float,
                   role_lr: dict | None) -> list[dict]:
    traced, derivation, rules = setup
    traced.init_(net, rules, scale)
    traced.apply_multipliers(net, rules, scale, factors=derivation.factors)
    groups = traced.param_groups(net, rules, scale, lr, base_eps=EPS, base_weight_decay=WEIGHT_DECAY,
                                 base_betas=BETAS)
    for group in groups:
        vector = group["params"][0].ndim < 2
        if arm == DIAGNOSTIC:                  # SP's eps and decay in every group; init, lr and betas stay the engine's
            group["eps"], group["weight_decay"] = EPS, 0.0 if vector else WEIGHT_DECAY
        elif p.matched_policies and vector:    # base weight decay 0 for these groups; every rule factor is untouched
            group["weight_decay"] = 0.0
    if role_lr:
        _scale_role_lr(traced, rules, groups, role_lr)
    return groups


def make_arm(p: Protocol, model: str, arm: str, width: int, depth: int, log2_lr: float, seed: int,
             role_lr: dict | None = None):
    """Seeded network and AdamW of one arm; the seed controls the init and nothing else.

    `role_lr` (engine arms only) maps a graph-derived role to a multiplier on that role's groups' lr.

    SP and muP groups decay only ndim >= 2 tensors already; `matched_policies` gives the engine's 1-D groups the same.
    """
    if role_lr and arm not in ENGINE_ARMS:
        raise ValueError(f"role_lr applies to the engine arms, not {arm}")
    lr = 2.0 ** log2_lr
    setup = engine(model, p) if arm in ENGINE_ARMS else width_roles(model, depth, p) if arm == "mup" else None
    torch.manual_seed(seed)          # after the cached setup: tracing and probe builds draw random numbers
    net = BUILD[model](width, depth, p)
    if arm == "sp":
        groups = ordinary_groups(net, lr, {})
    elif arm == "mup":
        groups = _mup_groups(net, setup, lr)
    else:
        groups = _engine_groups(p, arm, net, setup, {"width": width, "depth": depth}, lr, role_lr)
    return net, torch.optim.AdamW(groups)


def lr_factor(step: int, steps: int) -> float:
    """Linear warmup to the peak over WARMUP of the steps, then cosine decay toward FLOOR of the peak (reached just
    after the last step)."""
    warm = max(1, round(WARMUP * steps))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, steps - warm)
    return FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * progress))


def _loss(net, x, y):
    return F.cross_entropy(net(x).flatten(0, -2), y.flatten())


@torch.no_grad()
def evaluate(net, chunks) -> float:
    total = sum(float(_loss(net, x, y)) * y.numel() for x, y in chunks)
    return total / sum(y.numel() for _, y in chunks)


@cache
def code_version(repo: Path = Path(__file__).parent) -> dict:
    """HEAD commit and whether tracked files differ from it, read once per process; recorded, never checked."""
    def git(*args):
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
        return done.stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


@cache
def tree_hash() -> str:
    """SHA-256 of the files of the imported `tensor_engine/` tree as they are on disk, read once per process: the code
    a run executes, committed or not."""
    root = Path(tensor_engine.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


def train(p: Protocol, model: str, point: Point, source, role_lr: dict | None = None) -> dict:
    """One run: p.steps of the arm's AdamW, then val and test loss (None if non-finite).

    `diverged`: the training or val loss went non-finite; a non-finite test loss alone does not void val.
    """
    data = load_data(model, source, p)
    start = time.time()
    net, optimizer = make_arm(p, model, point.arm, point.width, point.depth, point.k * LOG2_STEP, point.seed, role_lr)
    peaks = [g["lr"] for g in optimizer.param_groups]
    rng = np.random.default_rng(point.seed)
    clips = point.arm not in ENGINE_ARMS and not p.matched_policies
    clipped, val, test, blew_up = 0, None, None, False
    for step in range(p.steps):
        for group, peak in zip(optimizer.param_groups, peaks):
            group["lr"] = peak * lr_factor(step, p.steps)
        loss = _loss(net, *data.train_batch(rng))
        if not torch.isfinite(loss):
            blew_up = True
            break
        optimizer.zero_grad()
        loss.backward()
        if clips:
            clipped += float(nn.utils.clip_grad_norm_(net.parameters(), CLIP)) > CLIP
        optimizer.step()
    if not blew_up:
        val, test = finite(evaluate(net, data.val)), finite(evaluate(net, data.test))
    record = {"model": model, "arm": point.arm, "width": point.width, "depth": point.depth,
              "log2_lr": point.k * LOG2_STEP, "seed": point.seed, "steps": p.steps, "val": val, "test": test,
              "diverged": blew_up or val is None, "seconds": time.time() - start,
              "clipped_fraction": clipped / p.steps if clips else None, "code": code_version()}
    if role_lr:
        record["role_lr"] = role_lr
    return record


# ---------------------------------------------------------------- execution

def run_path(out: Path, model: str, point: Point) -> Path:
    return out / "runs" / f"{model}_w{point.width}_d{point.depth}_{point.arm}_k{point.k}_s{point.seed}.json"


def init_worker():
    torch.set_num_threads(1)


def write_atomic(path: Path, text: str) -> None:
    path.with_suffix(".tmp").write_text(text)
    os.replace(path.with_suffix(".tmp"), path)


def _execute(job) -> tuple:
    p, model, source, out, point = job
    record = train(p, model, point, source)
    write_atomic(run_path(Path(out), model, point), json.dumps(record))
    return point, record


def load_runs(out: Path, model: str) -> Runs:
    runs: Runs = {}
    for path in sorted((out / "runs").glob(f"{model}_*.json")):
        r = json.loads(path.read_text())
        runs.setdefault((r["arm"], r["width"], r["depth"]), {})[(grid_index(r["log2_lr"]), r["seed"])] = r
    return runs


def protocol_of(raw: dict, protocol: type = Protocol):
    """A protocol from its JSON dict (lists back to tuples)."""
    return protocol(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def read_protocol(out: Path, protocol: type = Protocol):
    return protocol_of(json.loads((out / "protocol.json").read_text()), protocol)


def provenance(model: str, source) -> dict:
    """What a model's runs depend on beyond the protocol: module constants, data source path, library versions (the
    runtime ``__version__``, PEP 440-normalised; its local label, e.g. ``+cu130``, names the build and is kept)."""
    constants = {"BETAS": BETAS, "EPS": EPS, "WEIGHT_DECAY": WEIGHT_DECAY, "CLIP": CLIP, "WARMUP": WARMUP,
                 "FLOOR": FLOOR, "LOG2_STEP": LOG2_STEP, "VAL_SEED": VAL_SEED, "TEST_SEED": TEST_SEED,
                 "SPLIT_SEED": SPLIT_SEED, "EVAL_CHUNK": EVAL_CHUNK}
    versions = {name: str(Version(importlib.import_module(name).__version__)) for name in ("torch", LIBRARY[model])}
    data = str(Path(source or default_shard()))
    return json.loads(json.dumps({"constants": constants, "data": data, "versions": versions}))


def _check_out(out: Path, p: Protocol, model: str, source) -> None:
    """Create `out` with its protocol and provenance, or refuse if either differs from the runs already there."""
    (out / "runs").mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        if read_protocol(out) != p:
            raise ValueError(f"{out} holds runs of a different protocol: {read_protocol(out)} != {p}")
    else:
        write_atomic(out / "protocol.json", json.dumps(asdict(p), indent=1))
    path = out / "provenance.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    now = provenance(model, source)
    if model in saved:
        if saved[model] != now:
            raise ValueError(f"{out} holds {model} runs of different provenance: {saved[model]} != {now}")
    else:
        write_atomic(path, json.dumps({**saved, model: now}, indent=1))


def write_engine_report(out: Path, model: str, p: Protocol) -> None:
    _, derivation, rules = engine(model, p)
    stated = "\n".join(f"- {item}" for item in derivation.stated)
    (out / f"engine_{model}.txt").write_text(f"Stated assumptions\n{stated}\n\nRules\n{format_table(rules)}\n")


def drive(pool, runs: Runs, wanted: Callable[[], list], execute: Callable, job: Callable, label: str,
          key: Callable) -> None:
    """Keep every currently wanted point submitted (`execute(job(point))` returns (point, record)) until none is wanted
    and nothing is in flight; `key(point)` is the point's entry in `runs`."""
    flying: dict = {}
    while True:
        for point in wanted():
            if point not in flying.values():
                flying[pool.submit(execute, job(point))] = point
        if not flying:
            return
        done, _ = concurrent.futures.wait(flying, return_when=concurrent.futures.FIRST_COMPLETED)
        for future in done:
            point, record = future.result()
            flying.pop(future)
            runs.setdefault(key(point), {})[(point.k, point.seed)] = record
            print(f"[{label}] {point} val={record['val']} test={record['test']} ({record['seconds']:.0f}s)", flush=True)


def run_key(point: Point) -> tuple:
    return (point.arm, point.width, point.depth)


def _job(p: Protocol, model: str, source, out: Path) -> Callable:
    return lambda point: (p, model, source, str(out), point)


def execute_sweep(pool, p: Protocol, model: str, sweep: str, out, source=None) -> None:
    """Run one sweep's schedule, then the transfer points, on `pool`; run files already in `out` are reused."""
    if sweep not in p.sweeps:
        raise ValueError(f"sweep {sweep} is not in the protocol's sweeps {p.sweeps}")
    out = Path(out)
    _check_out(out, p, model, source)
    write_engine_report(out, model, p)
    runs = load_runs(out, model)
    job = _job(p, model, source, out)
    drive(pool, runs, lambda: sweep_points(runs, p, sweep), _execute, job, f"{model} {sweep}", run_key)
    for arm in ARMS[sweep]:
        if dead := sorted(centres(runs, p, sweep, arm)[1]):
            print(f"{arm}: no finite seed-1 loss to centre {dead}: undetermined, not run", flush=True)
    skipped = [arm for arm, k in transfer_indices(sweep_fits(runs, p, sweep)).items() if k is None]
    if skipped:
        print(f"proxy optimum undetermined for {skipped}: no transfer runs for them", flush=True)
    drive(pool, runs, lambda: transfer_points(runs, p, sweep), _execute, job, f"{model} {sweep} transfer", run_key)


def diagnostic_points(runs: Runs) -> list[Point]:
    """Seeds of the registered diagnostic that have not run yet."""
    done = runs.get((DIAGNOSTIC, *DIAGNOSTIC_COND), {})
    return [Point(DIAGNOSTIC, *DIAGNOSTIC_COND, DIAGNOSTIC_K, s) for s in SEEDS if (DIAGNOSTIC_K, s) not in done]


def execute_diagnostic(pool, p: Protocol, out, source=None) -> None:
    """Run the diagnostic's three points on `pool`; run files already in `out` are reused."""
    out = Path(out)
    _check_out(out, p, DIAGNOSTIC_MODEL, source)
    write_engine_report(out, DIAGNOSTIC_MODEL, p)
    runs = load_runs(out, DIAGNOSTIC_MODEL)
    drive(pool, runs, lambda: diagnostic_points(runs), _execute, _job(p, DIAGNOSTIC_MODEL, source, out),
          "vit diagnostic", run_key)


def spawn_pool(workers: int) -> concurrent.futures.ProcessPoolExecutor:
    return concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                                  initializer=init_worker)


def run_sweep(p: Protocol, model: str, sweep: str, out, workers: int = 4, source=None) -> None:
    """`execute_sweep` on a spawn pool of single-threaded workers."""
    with spawn_pool(workers) as pool:
        execute_sweep(pool, p, model, sweep, out, source)


def run_diagnostic(p: Protocol, out, workers: int = 3, source=None) -> None:
    """`execute_diagnostic` on a spawn pool of single-threaded workers."""
    with spawn_pool(workers) as pool:
        execute_diagnostic(pool, p, out, source)


# ---------------------------------------------------------------- analysis

def loss_row(runs: Runs, arm: str, cond: tuple, k: int | None, seeds: tuple) -> dict | None:
    """Test loss of the given seeds at one point (the range is descriptive; hf_pergroup's registered rules read it);
    None if k is undetermined or a seed has not run."""
    rs = [runs.get((arm, *cond), {}).get((k, s)) for s in seeds]
    if k is None or None in rs:
        return None
    test = losses(runs, arm, cond, "test")
    values = [test[(k, s)] for s in seeds]
    return {"log2_lr": k * LOG2_STEP, "test": values, "seed_ids": list(seeds), "seeds": len(values),
            "mean": mean(values), "range": max(values) - min(values) if len(values) > 1 else None}


def clipped_row(runs: Runs, arm: str, cond: tuple, k: int | None, seeds: tuple) -> dict | None:
    """`loss_row` with each seed's clipped fraction (hf's runs record one)."""
    row = loss_row(runs, arm, cond, k, seeds)
    return row and {**row, "clipped": [runs[(arm, *cond)][(k, s)]["clipped_fraction"] for s in seeds]}


def optimum_shift(fits: list[Fit]) -> float | None:
    """Optimum at the target minus optimum at the proxy (octaves; the proxy is first, the target last)."""
    proxy, far = fits[0].optimum, fits[-1].optimum
    return None if proxy is None or far is None else far - proxy


def seed_shifts(fits: list[Fit]) -> dict:
    """Signed per-seed optimum shifts, target - proxy (octaves), by the per-seed optimum rule, with min / max."""
    values = [None if a is None or b is None else b - a for a, b in zip(fits[0].seed_optima, fits[-1].seed_optima)]
    found = [v for v in values if v is not None]
    return {"values": values, "min": min(found, default=None), "max": max(found, default=None)}


def tuned_row(runs: Runs, arm: str, cond: tuple, fit: Fit, seeds: tuple, row_of: Callable = loss_row) -> dict | None:
    """The arm's seed-averaged best grid point (`row_of` builds the row), with the fit's reason if that point is not a
    bracketed optimum."""
    row = row_of(runs, arm, cond, fit.best, seeds)
    return row and {**row, "why": fit.why}


def clipping_stats(runs: Runs) -> dict:
    """Median / min / max clipped fraction over every run of each clipped arm, all conditions and lrs pooled."""
    pooled: dict[str, list[float]] = {}
    for (arm, _, _), rs in runs.items():
        fractions = (r["clipped_fraction"] for r in rs.values())
        pooled.setdefault(arm, []).extend(f for f in fractions if f is not None)
    return {arm: {"runs": len(v), "median": float(np.median(v)), "min": min(v), "max": max(v)}
            for arm, v in pooled.items() if v}


# claim name -> its two points, each (table, arm)
CLAIMS = {"Engine vs tuned SP": (("transfer", "engine"), ("tuned", "sp")),
          "Engine vs muP transfer": (("transfer", "engine"), ("transfer", "mup")),
          "Tuned engine vs tuned muP": (("tuned", "engine"), ("tuned", "mup"))}


def transfer_summary(runs: Runs, p: Protocol, sweep: str, fits: dict[str, list[Fit]], delta: float | None) -> dict:
    """Test loss at the target per arm: transferred (proxy-optimal grid point) and tuned (own seed-averaged best
    grid point), the optimum shifts and the paired claims between arms at Δ."""
    cond = target(p, sweep)
    transfer = {arm: clipped_row(runs, arm, cond, k, transfer_seeds(p, arm))
                for arm, k in transfer_indices(fits).items()}
    tuned = {arm: tuned_row(runs, arm, cond, f[-1], arm_seeds(p, arm), clipped_row) for arm, f in fits.items()}
    shift = {arm: optimum_shift(f) for arm, f in fits.items()}
    seed_shift = {arm: seed_shifts(f) for arm, f in fits.items()}
    if sweep == "L":                           # muP is width-only: on the depth sweep it is SP
        for table in (transfer, tuned, shift, seed_shift):
            table["mup"] = table["sp"]
    tables = {"transfer": transfer, "tuned": tuned}
    claims = {name: claim(tables[a][x], tables[b][y], delta) for name, ((a, x), (b, y)) in CLAIMS.items()}
    return {"target": list(cond), "transfer": transfer, "tuned": tuned, "shift": shift, "seed_shift": seed_shift,
            "claims": claims}


def proxy_design(runs: Runs, p: Protocol) -> dict:
    """`paired_design` from the model's proxy runs."""
    return paired_design(losses(runs, "engine", p.proxy), losses(runs, "sp", p.proxy), grid_index(p.centre), p)


def analyze_model(runs: Runs, p: Protocol) -> dict:
    summary = {}
    design = proxy_design(runs, p)
    for sweep in p.sweeps:
        conds = conditions(p, sweep)
        axis = [math.log2(c[AXIS[sweep]]) for c in conds]
        tau = verdicts.drift_tolerance(doublings(p.proxy, target(p, sweep), (AXIS[sweep],)))
        fits = sweep_fits(runs, p, sweep)
        arms = {arm: arm_stats(axis, f, tau) for arm, f in fits.items()}
        summary[sweep] = {"conditions": [list(c) for c in conds], "arms": arms,
                          "gate": gate(sweep, arms) if len(conds) >= MIN_SLOPE_POINTS else None,   # else no slope
                          "complete": all(f.why != "incomplete" for arm_fits in fits.values() for f in arm_fits),
                          "design": design, **transfer_summary(runs, p, sweep, fits, design["delta"])}
        for stats in arms.values():
            stats["fits"] = [asdict(f) for f in stats["fits"]]
    return summary


def width_verdict(summary: dict) -> bool | None:
    """'Transfers along width': both models pass the W gate; None while a model or its W sweep is incomplete, or
    when the protocol's W sweep is too short for a gate."""
    sweeps = [summary[m].get("W") if m in summary else None for m in MODELS]
    if not all(w and w["complete"] and w["gate"] is not None for w in sweeps):
        return None
    return all(w["gate"]["pass"] for w in sweeps)


def json_safe(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    return x


def analyze(out) -> dict:
    """Write summary.json for every model with runs in `out` and return it."""
    out = Path(out)
    p = read_protocol(out)
    all_runs = {m: runs for m in MODELS if (runs := load_runs(out, m))}
    summary = {m: analyze_model(runs, p) for m, runs in all_runs.items()}
    summary["clipping"] = {m: clipping_stats(runs) for m, runs in all_runs.items()}
    summary["transfers_along_width"] = width_verdict(summary)
    safe = json_safe(summary)
    (out / "summary.json").write_text(json.dumps(safe, indent=1))
    return safe


def diagnostic_reading(vs_engine: dict, vs_sp: dict) -> str:
    """The registered reading: matches tuned SP and differs from the engine = accounts; the reverse = does not;
    anything else inconclusive; None while either claim is untested."""
    if None in (vs_engine["matches"], vs_sp["matches"]):
        return None
    if vs_sp["matches"] and not vs_engine["matches"]:
        return "accounts"
    if vs_engine["matches"] and not vs_sp["matches"]:
        return "does not account"
    return "inconclusive"


def analyze_diagnostic(out, compare) -> dict:
    """Write summary.json for the diagnostic runs in `out`, beside the follow-up in `compare`, and return it."""
    out, compare = Path(out), Path(compare)
    pc = read_protocol(compare)
    followup = load_runs(compare, DIAGNOSTIC_MODEL)
    design = proxy_design(followup, pc)
    base = transfer_summary(followup, pc, "W", sweep_fits(followup, pc, "W"), design["delta"])
    engine_row, sp_row = base["transfer"]["engine"], base["tuned"]["sp"]
    if base["target"] != list(DIAGNOSTIC_COND) or (engine_row and engine_row["log2_lr"] != DIAGNOSTIC_K * LOG2_STEP):
        raise ValueError(f"{compare} is not the follow-up the diagnostic registered: target {base['target']}, "
                         f"engine proxy lr {engine_row and engine_row['log2_lr']}")
    diag = clipped_row(load_runs(out, DIAGNOSTIC_MODEL), DIAGNOSTIC, DIAGNOSTIC_COND, DIAGNOSTIC_K, SEEDS)
    claims = {"Diagnostic vs engine transfer": claim(diag, engine_row, design["delta"]),
              "Diagnostic vs tuned SP": claim(diag, sp_row, design["delta"])}
    summary = {"target": base["target"], "transfer": {DIAGNOSTIC: diag, "engine": engine_row}, "tuned": {"sp": sp_row},
               "design": design, "claims": claims,
               "reading": None if None in claims.values() else diagnostic_reading(*claims.values())}
    safe = json_safe(summary)
    (out / "summary.json").write_text(json.dumps(safe, indent=1))
    return safe


def fmt(x, digits=2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def interval_text(bounds, digits=2) -> str:
    return "n/a" if bounds is None else f"[{fmt(bounds[0], digits)}, {fmt(bounds[1], digits)}]"


def yes(flag) -> str:
    return "n/a" if flag is None else "yes" if flag else "no"


DRIFT_COLUMNS = ["slope", "90% interval", "fixed within ±τ", "falls"]


def drift_cells(a: dict) -> list[str]:
    return [fmt(a["slope"]), interval_text(a["bounds"]), yes(a["fixed"]), yes(a["negative"])]


def _optimum_table(sweep: str, s: dict) -> list[str]:
    order = sorted(range(len(s["conditions"])), key=lambda i: s["conditions"][i][AXIS[sweep]])
    columns = [f"d{s['conditions'][i][0]} L{s['conditions'][i][1]}" for i in order] + DRIFT_COLUMNS
    lines = ["| arm | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for arm, a in s["arms"].items():
        cells = [fmt(a["fits"][i]["optimum"]) if a["fits"][i]["optimum"] is not None
                 else f"({a['fits'][i]['why']})" for i in order]
        lines.append(f"| {arm} | " + " | ".join(cells + drift_cells(a)) + " |")
    return lines


def tolerance_line(s: dict) -> str:
    tau = next(iter(s["arms"].values()))["tolerance"]
    return f"Drift tolerance τ = h/(2D) = {fmt(tau, 3)} octaves per doubling; bounds one-sided 95%, residual SE"


def design_line(d: dict) -> str:
    """Δ, the paired spread and the power rule's seed count from the proxy, or why they are undetermined."""
    found = f"Δ {fmt(d['delta'], 4)}, paired spread {fmt(d['spread'], 4)}, power-rule seeds {d['seeds'] or 'n/a'}"
    return f"Paired claims (from the proxy): {found}" + (f" ({d['why']})" if d["why"] else "")


def named_rows(s: dict) -> dict[str, dict | None]:
    return {**{f"{arm} at proxy lr": r for arm, r in s["transfer"].items()},
            **{f"{arm} tuned": r for arm, r in s["tuned"].items()}}


def transfer_table(s: dict) -> list[str]:
    lines = ["| point | log2 lr | seeds | mean |", "|---|---|---|---|"]
    for name, r in named_rows(s).items():
        cells = ["n/a"] * 3
        if r:
            lr = fmt(r["log2_lr"], 1) + (f" ({r['why']})" if r.get("why") else "")
            cells = [lr, str(r["seeds"]), fmt(r["mean"], 4)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def claim_line(name: str, c: dict | None) -> str:
    if c is None:
        return f"{name}: not available"
    verdict = f"untested ({c['why']})" if c["matches"] is None else "matches" if c["matches"] else "does not match"
    gap = "n/a" if c["gap"] is None else f"{c['gap']:+.4f}, 90% interval {interval_text(c['interval'], 4)}"
    dropped = f", reference diverged at seeds {c['dropped']}" if c["dropped"] else ""
    return (f"{name}: {verdict} (gap {gap}, Δ {fmt(c['delta'], 4)}, not worse by Δ: {yes(c['not_worse'])}, "
            f"seeds {c['seeds']}{dropped})")


def paired_line(name: str, c: dict | None) -> str | None:
    if c is None:
        return None
    if c["diffs"] is None:
        return f"{name}: {c['why']}"
    return f"{name}: " + ", ".join(f"seed {s} {d:+.4f}" for s, d in zip(c["seeds"], c["diffs"]))


def seed_shift_line(arm: str, c: dict) -> str:
    return f"{arm}: " + ", ".join(fmt(v) for v in c["values"]) + f" (min {fmt(c['min'])}, max {fmt(c['max'])})"


def _clipping_lines(s: dict) -> list[str]:
    lines = [f"{name} (log2 lr {fmt(r['log2_lr'], 1)}): " + ", ".join(fmt(c, 3) for c in r["clipped"])
             for name, r in named_rows(s).items() if r and any(c is not None for c in r["clipped"])]
    return ["Clipped fraction of steps per seed at the target:", *lines] if lines else []


def _diagnostic_lines(s: dict) -> list[str]:
    lines = ["", f"Diagnostic at d{s['target'][0]} L{s['target'][1]} (test loss):", "", *transfer_table(s), ""]
    lines += [design_line(s["design"]), *(claim_line(name, c) for name, c in s["claims"].items())]
    lines += [line for name, c in s["claims"].items() if (line := paired_line(f"Paired, {name}", c))]
    return [*lines, f"Reading: {s['reading'] or 'not available'}"]


def format_summary(summary: dict) -> str:
    lines = []
    for model in (m for m in MODELS if m in summary):
        for sweep, s in summary[model].items():
            g = s["gate"]
            lines += [f"\n### {model} {sweep} sweep (optimum log2 lr per condition)", "", *_optimum_table(sweep, s),
                      tolerance_line(s)]
            if g:
                lines.append(f"\nGate {sweep}: **{'pass' if g['pass'] else 'fail'}** {g['checks']}"
                             + (f"; reading: {g['reading']}" if g.get("reading") else "")
                             + ("" if s["complete"] else "; sweep incomplete"))
            elif not s["complete"]:
                lines.append("\nSweep incomplete")
            lines += ["", f"Transfer at target d{s['target'][0]} L{s['target'][1]} (test loss):", "",
                      *transfer_table(s), ""]
            lines += [design_line(s["design"]), *(claim_line(name, c) for name, c in s["claims"].items())]
            lines.append("Optimum shift, target - proxy (octaves): "
                         + ", ".join(f"{arm} {fmt(x)}" for arm, x in s["shift"].items()))
            lines += ["", "Paired test-loss differences, first minus second, seed against seed:"]
            lines += [line for name, c in s["claims"].items() if (line := paired_line(name, c))]
            lines += ["", "Signed per-seed optimum shift, target - proxy (octaves; seed order as run):"]
            lines += [seed_shift_line(arm, c) for arm, c in s["seed_shift"].items()]
            if clipped := _clipping_lines(s):
                lines += ["", *clipped]
        if pooled := summary["clipping"][model]:
            lines += ["", f"Clipped fraction of steps, every {model} run of the arm (median, min .. max):"]
            lines += [f"{arm}: {fmt(c['median'], 3)}, {fmt(c['min'], 3)} .. {fmt(c['max'], 3)} ({c['runs']} runs)"
                      for arm, c in pooled.items()]
    if any(s.get("W", {}).get("gate") for m, s in summary.items() if m in MODELS):
        lines.append(f"\nTransfers along width (both models): {summary['transfers_along_width']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- plots

COLORS = {"sp": "#2a78d6", "mup": "#eb6834", "engine": "#1baf7a"}
MARKERS = {"sp": "o", "mup": "s", "engine": "^"}


def _plot_sweep(p: Protocol, model: str, runs: Runs, sweep: str, loss_axes, opt_ax) -> None:
    """One sweep: a loss panel per condition (`loss_axes`) and the optimum curve (`opt_ax`)."""
    conds = sorted(conditions(p, sweep), key=lambda c: c[AXIS[sweep]])
    fits = sweep_fits(runs, p, sweep)
    axis = [math.log2(c[AXIS[sweep]]) for c in conds]
    shown = {}                                 # column -> finite plotted losses of every arm
    for arm in ARMS[sweep]:
        style = {"color": COLORS[arm], "marker": MARKERS[arm]}
        seeds = arm_seeds(p, arm)
        for col, cond in enumerate(conds):
            val = losses(runs, arm, cond)
            ks = sorted(k for k, s in val if s == 1)
            ax = loss_axes[col]
            ax.plot([k * LOG2_STEP for k in ks], [val[(k, 1)] for k in ks], ms=3, lw=0.8, alpha=0.6,
                    label=f"{arm} seed 1", **style)
            averaged = [k for k in sorted({k for k, _ in val}) if all((k, s) in val for s in seeds)]
            means = [mean(val[(k, s)] for s in seeds) for k in averaged] if len(seeds) > 1 else []
            if means:
                ax.plot([k * LOG2_STEP for k in averaged], means, ls="none", ms=7, mfc="none",
                        label=f"{arm} mean of {len(seeds)} seeds", **style)
            ax.set_title(f"{model} {sweep}: d{cond[0]} L{cond[1]}", fontsize=9)
            ax.set_xlabel("log2 lr")
            ax.set_ylabel("val loss")
            shown.setdefault(col, []).extend(v for v in [*(val[(k, 1)] for k in ks), *means] if np.isfinite(v))
        by_cond = dict(zip(conditions(p, sweep), fits[arm]))
        ordered = [by_cond[c] for c in conds]
        opt_ax.plot(axis, [np.nan if f.optimum is None else f.optimum for f in ordered], ms=5, label=arm, **style)
        for i in range(len(ordered[0].seed_optima)):
            per_seed = [np.nan if f.seed_optima[i] is None else f.seed_optima[i] for f in ordered]
            opt_ax.scatter(axis, per_seed, s=8, color=COLORS[arm], alpha=0.35)
    opt_ax.set_xticks(axis)
    opt_ax.set_xlabel("log2 width" if sweep == "W" else "log2 depth")
    opt_ax.set_ylabel("optimum log2 lr")
    for col, values in shown.items():          # the y range shows every arm's minimum
        if values:
            low = min(values)
            loss_axes[col].set_ylim(low * 0.98, min(max(values), low * 1.5))
    for ax in loss_axes[len(conds):]:
        ax.set_visible(False)


def plot(out) -> list[Path]:
    """Per model and protocol sweep: val loss vs log2 lr per condition and arm (seed 1 everywhere, the seed average
    where every seed ran), and the optimum vs width / depth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    p = read_protocol(out)
    saved = []
    columns = max(len(conditions(p, sweep)) for sweep in p.sweeps)
    for model in (m for m in MODELS if load_runs(out, m)):
        runs = load_runs(out, model)
        loss_fig, loss_axes = plt.subplots(len(p.sweeps), columns, figsize=(3.6 * columns, 3.25 * len(p.sweeps)),
                                           squeeze=False, constrained_layout=True)
        opt_fig, opt_axes = plt.subplots(1, len(p.sweeps), figsize=(4.5 * len(p.sweeps), 3.5), squeeze=False,
                                         constrained_layout=True)
        for row, sweep in enumerate(p.sweeps):
            _plot_sweep(p, model, runs, sweep, loss_axes[row], opt_axes[0][row])
        loss_axes[0][0].legend(fontsize=8)
        opt_axes[0][0].legend(fontsize=8)
        for fig, name in ((loss_fig, f"{model}_loss.png"), (opt_fig, f"{model}_optimum.png")):
            fig.savefig(out / name, dpi=130)
            plt.close(fig)
            saved.append(out / name)
    return saved


# ---------------------------------------------------------------- CLI

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    commands = {name: sub.add_parser(name) for name in ("run", "analyze", "plot")}
    for command in commands.values():
        command.add_argument("--out", default=None, help=f"results directory (default {DEFAULT_OUT}, "
                                                         f"{DIAGNOSTIC_OUT} with --diagnostic)")
    run, analysis = commands["run"], commands["analyze"]
    for command in (run, analysis):
        command.add_argument("--diagnostic", action="store_true", help="the registered diagnostic arm (own --out)")
    analysis.add_argument("--compare", default=MATCHED_OUT, help="the follow-up's results, read by --diagnostic")
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--sweep", choices=sorted(ARMS))
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--steps", type=int, default=Protocol.steps)
    run.add_argument("--followup", action="store_true", help="the matched-policy follow-up protocol (own --out)")
    run.add_argument("--data", default=None, help="TinyStories shard (llama) or CIFAR-10 batches folder (vit)")
    args = ap.parse_args(argv)
    out = args.out or (DIAGNOSTIC_OUT if getattr(args, "diagnostic", False) else DEFAULT_OUT)
    if args.command == "run" and args.model == "vit" and args.data is None:
        ap.error("--data (the CIFAR-10 python batches folder) is required for vit")
    if args.command == "run" and args.diagnostic and (args.sweep or args.followup or args.model != DIAGNOSTIC_MODEL):
        ap.error(f"--diagnostic runs the {DIAGNOSTIC_MODEL} diagnostic alone: no --sweep or --followup, --model "
                 f"{DIAGNOSTIC_MODEL}")
    if args.command == "run" and not args.diagnostic and args.sweep is None:
        ap.error("--sweep is required (or --diagnostic)")
    if args.command == "run" and args.followup and args.sweep not in FOLLOWUP["sweeps"]:
        ap.error(f"--followup runs only the sweeps {FOLLOWUP['sweeps']}, not {args.sweep}")
    if args.command == "run" and args.diagnostic:
        run_diagnostic(Protocol(steps=args.steps, **FOLLOWUP), out, args.workers, args.data)
    elif args.command == "run":
        p = Protocol(steps=args.steps, **(FOLLOWUP if args.followup else {}))
        run_sweep(p, args.model, args.sweep, out, args.workers, args.data)
    elif args.command == "analyze" and args.diagnostic:
        print("\n".join(_diagnostic_lines(analyze_diagnostic(out, args.compare))))
    elif args.command == "analyze":
        print(format_summary(analyze(out)))
    else:
        print("\n".join(map(str, plot(out))))


if __name__ == "__main__":
    main()
