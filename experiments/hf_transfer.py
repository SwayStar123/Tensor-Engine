"""CPU learning-rate transfer on Hugging Face / timm models, as pre-registered in hf_transfer_preregistration.md.

    python -m experiments.hf_transfer run --model llama --sweep W --out results/hf_transfer
    python -m experiments.hf_transfer analyze --out results/hf_transfer
    python -m experiments.hf_transfer plot --out results/hf_transfer
    python -m experiments.hf_transfer run --model llama --sweep W --followup --out results/hf_transfer_matched

The engine arm uses only the public API (`trace`, `derive`, `parameterize`, `Traced.init_`, `apply_multipliers`,
`param_groups`). Everything the schedule decides is a pure function of the run files, so a sweep resumes and the
analysis recomputes every grid centre.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import math
import multiprocessing
import os
import pickle
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from experiments.tinystories import path as default_shard
from experiments.tinystories import splits, windows
from tensor_engine import ADAM, Undetermined, derive, format_table, parameterize, trace

MODELS = ("llama", "vit")
ARMS = {"W": ("sp", "mup", "engine"), "L": ("sp", "engine")}
AXIS = {"W": 0, "L": 1}                       # index into a (width, depth) condition
SEEDS = (1, 2, 3)
VOCAB, TRACE_LEN, IMAGE, CLASSES = 256, 16, 32, 10
BETAS, EPS, WEIGHT_DECAY, CLIP = (0.9, 0.95), 1e-8, 0.1, 1.0
WARMUP, FLOOR = 0.02, 0.1                      # warmup fraction of steps; cosine floor as a fraction of peak
LOG2_STEP = 0.5                                # grid spacing in log2 lr
VAL_SEED, TEST_SEED, SPLIT_SEED = 1000, 1001, 2000
EVAL_CHUNK = 128
RULE_FIELDS = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
RANGE_MAX, SLOPE_MAX, MIN_SLOPE_POINTS = 0.75, 0.25, 3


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


def centres(runs: Runs, p: Protocol, sweep: str, arm: str) -> tuple[dict[tuple, int | None], set[tuple]]:
    """Grid centre (index) of each condition, None while the nearest earlier condition's seed-1 grid is unfinished,
    and the conditions that never get one: that grid has no finite seed-1 loss (or itself has no centre)."""
    conds = conditions(p, sweep)
    axis = AXIS[sweep]
    out: dict[tuple, int | None] = {}
    dead: set[tuple] = set()
    for i, cond in enumerate(conds):
        if cond == p.proxy:
            out[cond] = grid_index(p.centre)
            continue
        near = min(conds[:i], key=lambda c: abs(math.log2(c[axis] / cond[axis])))
        out[cond] = None
        if near in dead:
            dead.add(cond)
        elif out[near] is not None:
            val = losses(runs, arm, near)
            lo, hi, missing = seed1_grid(val, out[near], p)
            if not missing:
                optimum = seed1_optimum(val, lo, hi)
                if optimum is None:
                    dead.add(cond)
                else:
                    out[cond] = grid_index(optimum)
    return out, dead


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


def fit_condition(val, centre: int | None, p: Protocol, seeds: tuple = SEEDS) -> Fit:
    """The pre-registered optimum location of one arm at one condition."""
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
    xs = [k * LOG2_STEP for k in trio]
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


def _slope_range(axis, optima):
    pairs = [(a, o) for a, o in zip(axis, optima) if o is not None]
    xs, ys = [a for a, _ in pairs], [o for _, o in pairs]
    return ls_slope(xs, ys), (max(ys) - min(ys) if ys else None)


def _seed_slope_range(axis, optima):
    """A seed's slope and range; the range only if the seed has an optimum at every condition."""
    slope, spread = _slope_range(axis, optima)
    return slope, (spread if None not in optima else None)


def arm_stats(axis: list[float], fits: list[Fit]) -> dict:
    """Drift slope, range and per-seed slopes / ranges of one arm over a sweep (axis = log2 width or depth)."""
    slope, spread = _slope_range(axis, [f.optimum for f in fits])
    per_seed = [_seed_slope_range(axis, [f.seed_optima[i] for f in fits]) for i in range(len(fits[0].seed_optima))]
    return {
        "fits": fits,
        "determined": all(f.optimum is not None for f in fits),
        "slope": slope,
        "range": spread,
        "seed_slopes": [s for s, _ in per_seed if s is not None],
        "seed_ranges": [r for _, r in per_seed if r is not None],
    }


def _straddles(aggregate, per_seed, passes: Callable[[float], bool]) -> bool:
    """Whether the aggregate and per-seed values (those that exist) fall on both sides of a threshold."""
    flags = [passes(v) for v in (aggregate, *per_seed) if v is not None]
    return any(flags) and not all(flags)


def _engine_checks(stats: dict) -> dict[str, bool]:
    return {
        "determined": stats["determined"],
        "range": stats["range"] is not None and stats["range"] <= RANGE_MAX,
        "slope": stats["slope"] is not None and abs(stats["slope"]) <= SLOPE_MAX,
    }


def gate(sweep: str, arms: dict) -> dict:
    """Gate verdict of one model and sweep; W adds the SP-drift criterion and the finite-size / engine reading."""
    engine = arms["engine"]
    checks = _engine_checks(engine)
    noise = (_straddles(engine["range"], engine["seed_ranges"], lambda v: v <= RANGE_MAX)
             or _straddles(engine["slope"], engine["seed_slopes"], lambda v: abs(v) <= SLOPE_MAX))
    out: dict = {}
    if sweep == "W":
        sp = arms["sp"]
        checks["sp_drift"] = sp["slope"] is not None and sp["slope"] < 0
        noise = noise or _straddles(sp["slope"], sp["seed_slopes"], lambda v: v < 0)
        engine_ok = all(v for k, v in checks.items() if k != "sp_drift")
        mup = arms["mup"]
        mup_checks = _engine_checks(mup)
        mup_fails = (mup["range"] is not None and mup["range"] > RANGE_MAX) or (
            mup["slope"] is not None and abs(mup["slope"]) > SLOPE_MAX)
        out["reading"] = None if engine_ok else ("finite-size first" if mup_fails else (
            "engine finding" if all(mup_checks.values()) else None))
    passed = all(checks.values())
    out.update({"checks": checks, "pass": passed, "noise_limited": noise,
                "verdict": ("pass" if passed else "fail") + (" (noise-limited)" if noise else "")})
    return out


def transfer_claim(a_test, b_test) -> dict:
    """The protocol's claim rule on the test losses: matches iff the gap of means is within the larger seed range.

    A one-seed side has range 0, so the seed counts are returned with the verdict.
    """
    gap = mean(a_test) - mean(b_test)
    tolerance = max(max(a_test) - min(a_test), max(b_test) - min(b_test))
    return {"gap": gap, "tolerance": tolerance, "matches": abs(gap) <= tolerance,
            "seeds": [len(a_test), len(b_test)]}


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


def image_data(p: Protocol, root) -> Data:
    def load(names):
        batches = [pickle.loads((Path(root) / name).read_bytes(), encoding="bytes") for name in names]
        x = torch.tensor(np.concatenate([b[b"data"] for b in batches])).view(-1, 3, IMAGE, IMAGE)
        return x, torch.tensor(np.concatenate([b[b"labels"] for b in batches]), dtype=torch.long)
    def scale(x):
        return x.float() / 127.5 - 1

    x, y = load([f"data_batch_{i}" for i in range(1, 6)])
    if p.val_images >= len(x):
        raise ValueError(f"val_images {p.val_images} leaves no training images of {len(x)}")
    order = torch.as_tensor(np.random.default_rng(SPLIT_SEED).permutation(len(x)))
    train, val = order[:-p.val_images], order[-p.val_images:]
    test_x, test_y = load(["test_batch"])
    if p.test_images > len(test_x):
        raise ValueError(f"test_images {p.test_images} exceeds the {len(test_x)} test images")
    test = torch.as_tensor(np.random.default_rng(TEST_SEED).permutation(len(test_x))[:p.test_images])

    def batch(rng):
        idx = train[torch.as_tensor(rng.integers(0, len(train), p.vit_batch))]
        return scale(x[idx]), y[idx]
    return Data(batch, _chunks(scale(x[val]), y[val]), _chunks(scale(test_x[test]), test_y[test]))


@cache
def load_data(model: str, source, p: Protocol) -> Data:
    return (text_data if model == "llama" else image_data)(p, source)


# ---------------------------------------------------------------- arms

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
    derivation = derive(traced.graph)
    if derivation.issues:
        raise RuntimeError(f"engine derivation issues: {derivation.issues}")
    rules = parameterize(derivation, ADAM)
    undetermined = [f"{name}.{field}" for name, rule in rules.items() for field in RULE_FIELDS
                    if isinstance(getattr(rule, field), Undetermined)]
    if undetermined:
        raise RuntimeError(f"engine rules undetermined: {undetermined}")
    unsupported = [name for name, rule in rules.items()
                   if rule.lr is not None and not (rule.plain_step and not rule.gradient_coupled_l2)]
    if unsupported:
        raise RuntimeError(f"engine rules torch AdamW cannot execute (plain_step / gradient_coupled_l2): {unsupported}")
    return traced, derivation, rules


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
        ratios = [b / a for a, b in zip(parameter.shape[:2], wide[name].shape[:2])]
        if any(r not in (1, 2) for r in ratios):
            raise ValueError(f"{name}: unsupported width shape ratios {ratios}")
        if parameter.ndim < 2:
            role = "vector"
        elif ratios == [2, 2]:
            role = "hidden"
        elif ratios == [1, 2] and name not in tables:
            role = "output"
        else:
            role = "input"
        roles[name] = (role, tuple(parameter.shape))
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


def _engine_groups(p: Protocol, net: nn.Module, setup: tuple, scale: dict, lr: float) -> list[dict]:
    traced, derivation, rules = setup
    traced.init_(net, rules, scale)
    traced.apply_multipliers(net, rules, scale, factors=derivation.factors)
    groups = traced.param_groups(net, rules, scale, lr, base_eps=EPS, base_weight_decay=WEIGHT_DECAY,
                                 base_betas=BETAS)
    if p.matched_policies:                     # base weight decay 0 for these groups; every rule factor is untouched
        for group in groups:
            if group["params"][0].ndim < 2:
                group["weight_decay"] = 0.0
    return groups


def make_arm(p: Protocol, model: str, arm: str, width: int, depth: int, log2_lr: float, seed: int):
    """Seeded network and AdamW of one arm; the seed controls the init and nothing else.

    SP and muP groups decay only ndim >= 2 tensors already; `matched_policies` gives the engine's 1-D groups the same.
    """
    lr = 2.0 ** log2_lr
    setup = engine(model, p) if arm == "engine" else width_roles(model, depth, p) if arm == "mup" else None
    torch.manual_seed(seed)          # after the cached setup: tracing and probe builds draw random numbers
    net = BUILD[model](width, depth, p)
    if arm == "sp":
        groups = ordinary_groups(net, lr, {})
    elif arm == "mup":
        groups = _mup_groups(net, setup, lr)
    else:
        groups = _engine_groups(p, net, setup, {"width": width, "depth": depth}, lr)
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


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


def train(p: Protocol, model: str, point: Point, source) -> dict:
    """One run: p.steps of the arm's AdamW, then val and test loss (None if non-finite).

    `diverged`: the training or val loss went non-finite; a non-finite test loss alone does not void val.
    """
    data = load_data(model, source, p)
    start = time.time()
    net, optimizer = make_arm(p, model, point.arm, point.width, point.depth, point.k * LOG2_STEP, point.seed)
    peaks = [g["lr"] for g in optimizer.param_groups]
    rng = np.random.default_rng(point.seed)
    clips = point.arm != "engine" and not p.matched_policies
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
        val, test = _finite(evaluate(net, data.val)), _finite(evaluate(net, data.test))
    return {"model": model, "arm": point.arm, "width": point.width, "depth": point.depth,
            "log2_lr": point.k * LOG2_STEP, "seed": point.seed, "steps": p.steps, "val": val, "test": test,
            "diverged": blew_up or val is None, "seconds": time.time() - start,
            "clipped_fraction": clipped / p.steps if clips else None}


# ---------------------------------------------------------------- execution

def run_path(out: Path, model: str, point: Point) -> Path:
    return out / "runs" / f"{model}_w{point.width}_d{point.depth}_{point.arm}_k{point.k}_s{point.seed}.json"


def _init_worker():
    torch.set_num_threads(1)


def _write_atomic(path: Path, text: str) -> None:
    path.with_suffix(".tmp").write_text(text)
    os.replace(path.with_suffix(".tmp"), path)


def _execute(job) -> tuple:
    p, model, source, out, point = job
    record = train(p, model, point, source)
    _write_atomic(run_path(Path(out), model, point), json.dumps(record))
    return point, record


def load_runs(out: Path, model: str) -> Runs:
    runs: Runs = {}
    for path in sorted((out / "runs").glob(f"{model}_*.json")):
        r = json.loads(path.read_text())
        runs.setdefault((r["arm"], r["width"], r["depth"]), {})[(grid_index(r["log2_lr"]), r["seed"])] = r
    return runs


def read_protocol(out: Path) -> Protocol:
    raw = json.loads((out / "protocol.json").read_text())
    return Protocol(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def provenance(model: str, source) -> dict:
    """What a model's runs depend on beyond the protocol: module constants, data source path, library versions."""
    constants = {"BETAS": BETAS, "EPS": EPS, "WEIGHT_DECAY": WEIGHT_DECAY, "CLIP": CLIP, "WARMUP": WARMUP,
                 "FLOOR": FLOOR, "LOG2_STEP": LOG2_STEP, "VAL_SEED": VAL_SEED, "TEST_SEED": TEST_SEED,
                 "SPLIT_SEED": SPLIT_SEED, "EVAL_CHUNK": EVAL_CHUNK}
    versions = {name: importlib.metadata.version(name) for name in ("torch", LIBRARY[model])}
    data = str(Path(source or default_shard()))
    return json.loads(json.dumps({"constants": constants, "data": data, "versions": versions}))


def _check_out(out: Path, p: Protocol, model: str, source) -> None:
    """Create `out` with its protocol and provenance, or refuse if either differs from the runs already there."""
    (out / "runs").mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        if read_protocol(out) != p:
            raise ValueError(f"{out} holds runs of a different protocol: {read_protocol(out)} != {p}")
    else:
        _write_atomic(out / "protocol.json", json.dumps(asdict(p), indent=1))
    path = out / "provenance.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    now = provenance(model, source)
    if model in saved:
        if saved[model] != now:
            raise ValueError(f"{out} holds {model} runs of different provenance: {saved[model]} != {now}")
    else:
        _write_atomic(path, json.dumps({**saved, model: now}, indent=1))


def write_engine_report(out: Path, model: str, p: Protocol) -> None:
    _, derivation, rules = engine(model, p)
    stated = "\n".join(f"- {item}" for item in derivation.stated)
    (out / f"engine_{model}.txt").write_text(f"Stated assumptions\n{stated}\n\nRules\n{format_table(rules)}\n")


def _drive(pool, runs: Runs, wanted: Callable[[], list], job: Callable, label: str) -> None:
    """Keep every currently wanted point submitted until none is wanted and nothing is in flight."""
    flying: dict = {}
    while True:
        for point in wanted():
            if point not in flying.values():
                flying[pool.submit(_execute, job(point))] = point
        if not flying:
            return
        done, _ = concurrent.futures.wait(flying, return_when=concurrent.futures.FIRST_COMPLETED)
        for future in done:
            point, record = future.result()
            flying.pop(future)
            runs.setdefault((point.arm, point.width, point.depth), {})[(point.k, point.seed)] = record
            print(f"[{label}] {point} val={record['val']} test={record['test']} ({record['seconds']:.0f}s)", flush=True)


def execute_sweep(pool, p: Protocol, model: str, sweep: str, out, source=None) -> None:
    """Run one sweep's schedule, then the transfer points, on `pool`; run files already in `out` are reused."""
    if sweep not in p.sweeps:
        raise ValueError(f"sweep {sweep} is not in the protocol's sweeps {p.sweeps}")
    out = Path(out)
    _check_out(out, p, model, source)
    write_engine_report(out, model, p)
    runs = load_runs(out, model)

    def job(point):
        return p, model, source, str(out), point
    _drive(pool, runs, lambda: sweep_points(runs, p, sweep), job, f"{model} {sweep}")
    for arm in ARMS[sweep]:
        if dead := sorted(centres(runs, p, sweep, arm)[1]):
            print(f"{arm}: no finite seed-1 loss to centre {dead}: undetermined, not run", flush=True)
    skipped = [arm for arm, k in transfer_indices(sweep_fits(runs, p, sweep)).items() if k is None]
    if skipped:
        print(f"proxy optimum undetermined for {skipped}: no transfer runs for them", flush=True)
    _drive(pool, runs, lambda: transfer_points(runs, p, sweep), job, f"{model} {sweep} transfer")


def run_sweep(p: Protocol, model: str, sweep: str, out, workers: int = 4, source=None) -> None:
    """`execute_sweep` on a spawn pool of single-threaded workers."""
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker) as pool:
        execute_sweep(pool, p, model, sweep, out, source)


# ---------------------------------------------------------------- analysis

def _test_at(runs: Runs, arm: str, cond: tuple, k: int | None, seeds: tuple) -> dict | None:
    """Test loss of the given seeds at one point; None if k is undetermined or a seed has not run."""
    rs = [runs.get((arm, *cond), {}).get((k, s)) for s in seeds]
    if k is None or None in rs:
        return None
    test = losses(runs, arm, cond, "test")
    values = [test[(k, s)] for s in seeds]
    return {"log2_lr": k * LOG2_STEP, "test": values, "seeds": len(values), "mean": mean(values),
            "range": max(values) - min(values) if len(values) > 1 else None}


def _shift(fits: list[Fit]) -> float | None:
    """Optimum at the target minus optimum at the proxy (octaves; the proxy is first, the target last)."""
    proxy, far = fits[0].optimum, fits[-1].optimum
    return None if proxy is None or far is None else far - proxy


def _tuned_row(runs: Runs, arm: str, cond: tuple, fit: Fit, seeds: tuple) -> dict | None:
    """The arm's seed-averaged best grid point, with the fit's reason if that point is not a bracketed optimum."""
    row = _test_at(runs, arm, cond, fit.best, seeds)
    return row and {**row, "why": fit.why}


def _claim(a: dict | None, b: dict | None) -> dict | None:
    return transfer_claim(a["test"], b["test"]) if a and b else None


# claim name -> its two points, each (table, arm)
CLAIMS = {"Engine vs tuned SP": (("transfer", "engine"), ("tuned", "sp")),
          "Engine vs muP transfer": (("transfer", "engine"), ("transfer", "mup")),
          "Tuned engine vs tuned muP": (("tuned", "engine"), ("tuned", "mup"))}


def transfer_summary(runs: Runs, p: Protocol, sweep: str, fits: dict[str, list[Fit]]) -> dict:
    """Test loss at the target per arm: transferred (proxy-optimal grid point) and tuned (own seed-averaged best
    grid point), the optimum shifts and the claims between arms."""
    cond = target(p, sweep)
    transfer = {arm: _test_at(runs, arm, cond, k, transfer_seeds(p, arm)) for arm, k in transfer_indices(fits).items()}
    tuned = {arm: _tuned_row(runs, arm, cond, f[-1], arm_seeds(p, arm)) for arm, f in fits.items()}
    shift = {arm: _shift(f) for arm, f in fits.items()}
    if sweep == "L":                           # muP is width-only: on the depth sweep it is SP
        for table in (transfer, tuned, shift):
            table["mup"] = table["sp"]
    tables = {"transfer": transfer, "tuned": tuned}
    claims = {name: _claim(tables[a][x], tables[b][y]) for name, ((a, x), (b, y)) in CLAIMS.items()}
    return {"target": list(cond), "transfer": transfer, "tuned": tuned, "shift": shift, "claims": claims}


def analyze_model(runs: Runs, p: Protocol) -> dict:
    summary = {}
    for sweep in p.sweeps:
        conds = conditions(p, sweep)
        axis = [math.log2(c[AXIS[sweep]]) for c in conds]
        fits = sweep_fits(runs, p, sweep)
        arms = {arm: arm_stats(axis, f) for arm, f in fits.items()}
        summary[sweep] = {"conditions": [list(c) for c in conds], "arms": arms,
                          "gate": gate(sweep, arms) if len(conds) >= MIN_SLOPE_POINTS else None,   # else no slope
                          "complete": all(f.why != "incomplete" for arm_fits in fits.values() for f in arm_fits),
                          **transfer_summary(runs, p, sweep, fits)}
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


def _json_safe(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def analyze(out) -> dict:
    """Write summary.json for every model with runs in `out` and return it."""
    out = Path(out)
    p = read_protocol(out)
    summary = {m: analyze_model(runs, p) for m in MODELS if (runs := load_runs(out, m))}
    summary["transfers_along_width"] = width_verdict(summary)
    safe = _json_safe(summary)
    (out / "summary.json").write_text(json.dumps(safe, indent=1))
    return safe


def _fmt(x, digits=2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _span(values) -> str:
    return f"{_fmt(min(values))} .. {_fmt(max(values))}" if len(values) > 1 else "n/a"


def _optimum_table(sweep: str, s: dict) -> list[str]:
    order = sorted(range(len(s["conditions"])), key=lambda i: s["conditions"][i][AXIS[sweep]])
    lines = ["| arm | " + " | ".join(f"d{s['conditions'][i][0]} L{s['conditions'][i][1]}" for i in order)
             + " | range | slope | seed slopes | seed ranges |", "|---" * (len(s["conditions"]) + 5) + "|"]
    for arm, a in s["arms"].items():
        cells = [_fmt(a["fits"][i]["optimum"]) if a["fits"][i]["optimum"] is not None
                 else f"({a['fits'][i]['why']})" for i in order]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {_fmt(a['range'])} | {_fmt(a['slope'])} | "
                     f"{_span(a['seed_slopes'])} | {_span(a['seed_ranges'])} |")
    return lines


def _transfer_table(s: dict) -> list[str]:
    lines = ["| point | log2 lr | seeds | mean | range |", "|---|---|---|---|---|"]
    rows = {**{f"{arm} at proxy lr": r for arm, r in s["transfer"].items()},
            **{f"{arm} tuned": r for arm, r in s["tuned"].items()}}
    for name, r in rows.items():
        cells = ["n/a"] * 4
        if r:
            lr = _fmt(r["log2_lr"], 1) + (f" ({r['why']})" if r.get("why") else "")
            cells = [lr, str(r["seeds"]), _fmt(r["mean"], 4), _fmt(r["range"], 4)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def _claim_line(name: str, c: dict | None) -> str:
    if c is None:
        return f"{name}: not available"
    verdict = "matches" if c["matches"] else "does not match"
    ours, theirs = c["seeds"]
    return f"{name}: {verdict} (gap {c['gap']:+.4f}, tolerance {c['tolerance']:.4f}, seeds {ours} vs {theirs})"


def format_summary(summary: dict) -> str:
    lines = []
    for model in (m for m in MODELS if m in summary):
        for sweep, s in summary[model].items():
            g = s["gate"]
            lines += [f"\n### {model} {sweep} sweep (optimum log2 lr per condition)", "", *_optimum_table(sweep, s)]
            if g:
                lines.append(f"\nGate {sweep}: **{g['verdict']}** {g['checks']}"
                             + (f"; reading: {g['reading']}" if g.get("reading") else "")
                             + ("" if s["complete"] else "; sweep incomplete"))
            elif not s["complete"]:
                lines.append("\nSweep incomplete")
            lines += ["", f"Transfer at target d{s['target'][0]} L{s['target'][1]} (test loss):", "",
                      *_transfer_table(s), ""]
            lines += [_claim_line(name, c) for name, c in s["claims"].items()]
            lines.append("Optimum shift, target - proxy (octaves): "
                         + ", ".join(f"{arm} {_fmt(x)}" for arm, x in s["shift"].items()))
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
        command.add_argument("--out", default="results/hf_transfer")
    run = commands["run"]
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--sweep", choices=sorted(ARMS), required=True)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--steps", type=int, default=Protocol.steps)
    run.add_argument("--followup", action="store_true", help="the matched-policy follow-up protocol (own --out)")
    run.add_argument("--data", default=None, help="TinyStories shard (llama) or CIFAR-10 batches folder (vit)")
    args = ap.parse_args(argv)
    if args.command == "run" and args.model == "vit" and args.data is None:
        ap.error("--data (the CIFAR-10 python batches folder) is required for vit")
    if args.command == "run" and args.followup and args.sweep not in FOLLOWUP["sweeps"]:
        ap.error(f"--followup runs only the sweeps {FOLLOWUP['sweeps']}, not {args.sweep}")
    if args.command == "run":
        p = Protocol(steps=args.steps, **(FOLLOWUP if args.followup else {}))
        run_sweep(p, args.model, args.sweep, args.out, args.workers, args.data)
    elif args.command == "analyze":
        print(format_summary(analyze(args.out)))
    else:
        print("\n".join(map(str, plot(args.out))))


if __name__ == "__main__":
    main()
