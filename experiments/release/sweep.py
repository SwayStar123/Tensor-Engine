"""Generate the pre-registered release run matrix."""

from __future__ import annotations

import argparse
from functools import cache
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.models.llama import Llama
from . import analyze
from . import arms
from experiments import verdicts
from .arms import TUNED_ROLES

GPUS_PER_NODE = 4    # JUPITER booster node
MAX_NODES = 8    # 32 GPUs, the most any stage runs at once (the disk estimate and the compute table assume it)
MAX_ARRAY_SIZE = 1001    # Slurm's default MaxArraySize (indices 0..1000), assumed for JUPITER; the release preflight reads it
ARCHS = ("llama", "deepseek")
COMPUTE_STAGES = ("W", "L", "D", "P", "T")    # the Compute table's columns
DURATION_FACTORS = (0.25, 1.0, 4.0)    # D's durations, in units of the proxy's tokens
W_COMPARED_ARMS = ("engine", "sp")    # gate 2.1's arms: their W seeds run seed 1's finite grid

# Single source of truth for protocol dimensions, grids, and compute accounting.
PROTOCOL = {
    "variants": {
        "small": {
            "D_W": 1_050_000_000,
            "d_L": {"llama": 512, "deepseek": 512},
            "targets": {"llama": (1024, 16), "deepseek": (1024, 4)},
            "target_batch": 256,
            "parity": True,    # the pilot runs gate 2.2's GPT-2 parity run
        },
        "medium": {
            "D_W": 2_100_000_000,
            "d_L": {"llama": 1024, "deepseek": 512},
            "targets": {"llama": (2048, 24), "deepseek": (1536, 6)},
            "target_batch": 512,
            "parity": False,
        },
        "large": {
            "D_W": 4_200_000_000,
            "d_L": {"llama": 1024, "deepseek": 1024},
            "targets": {"llama": (2560, 32), "deepseek": (2048, 8)},
            "target_batch": 512,
            "parity": False,
        },
    },
    "widths": [256, 512, 1024, 2048],
    "depths": {"llama": [4, 8, 16, 32], "deepseek": [1, 2, 4, 8]},
    "proxy": {"llama": (512, 8), "deepseek": (512, 2)},
    "centres": {
        "llama": {"sp": -10, "mup": -10, "engine": -8},
        "deepseek": {"sp": -10, "mup": -10, "engine": -8},
    },
    "grid_points": {"W": 7, "L": 7, "D": 7, "P": 9},
    "seeds": [1, 2, 3],
    "peak_flops": 989e12,
    "contingency": 0.15,    # the Compute table's margin for grid extensions and failed or requeued jobs
    # Stage 1b.3: a 2-node job of `minutes` limit with SIGUSR1 `lead_minutes` before the end; the run is sized to `slices`
    # of the remaining time at the assumed MFU, so it must requeue at least once and must finish within three slices.
    "requeue": {"nodes": 2, "minutes": 20, "lead_minutes": 5, "slices": 2, "batch_seqs": 256},
}

DEEPSEEK_DIMS = {
    "head_dim": 64,
    "rotary_dim": 16,
    "index_dim": 32,
    "index_heads": 4,
    "window": 128,
    "topk_encoder": 64,
    "topk_decoder": 128,
    "groups": 2,
}

CALIBRATED_STAGES = ("W", "L", "D", "P", "T", "X", "XT")    # the validation phases keep their own micro-batch

SHAPE_FIELDS = (
    "arch", "width", "depth", "experts", "batch_seqs", "nodes", "act_ckpt"
)


def shape_key(config):
    return json.dumps([config[field] for field in SHAPE_FIELDS], separators=(",", ":"))


def array_chunks(elements, limit=MAX_ARRAY_SIZE):
    """Contiguous (offset, count) slices of an array of ``elements`` tasks: the fewest that fit ``limit`` (indices
    0..limit - 1), their counts within one."""
    parts = -(-elements // limit)
    bounds = [i * elements // parts for i in range(parts + 1)]
    return [(start, end - start) for start, end in zip(bounds, bounds[1:])]


def array_jobs(jobs, limit=MAX_ARRAY_SIZE):
    """The arrays that run (nodes, elements) lists at once, each list split by `array_chunks`: (list index, nodes,
    offset, count, throttle) per array, the throttles by `array_throttles` over all of them."""
    arrays = [(i, nodes, *chunk) for i, (nodes, elements) in enumerate(jobs) for chunk in array_chunks(elements, limit)]
    throttles = array_throttles([(nodes, count) for _, nodes, _, count in arrays])
    return [(*array, throttle) for array, throttle in zip(arrays, throttles)]


def array_throttles(jobs):
    """The ``--array`` throttles %K of (nodes, elements) array jobs that run at once: each K >= 1 and the sum of K * nodes
    within MAX_NODES, the spare nodes handed out one element at a time, round robin."""
    budget = MAX_NODES - sum(nodes for nodes, _ in jobs)
    if budget < 0:
        pairs = " ".join(f"{nodes}:{elements}" for nodes, elements in jobs)
        raise ValueError(f"jobs of {pairs} (nodes:elements) need more than MAX_NODES={MAX_NODES} nodes at once")
    throttles = [1] * len(jobs)
    grew = True
    while grew:
        grew = False
        for i, (nodes, elements) in enumerate(jobs):
            if throttles[i] < elements and nodes <= budget:
                throttles[i] += 1
                budget -= nodes
                grew = True
    return throttles


def calibration(root):
    """(Stage 1b's micro-batch calibration file under the release ``root``, its {shape: micro_seqs} or None)."""
    path = Path(root) / "calibration" / "micro.json"
    return path, json.loads(path.read_text()) if path.exists() else None


ROLE_OCTAVES = (-2, -1, 0, 1, 2)    # an exploratory role scan's multipliers, octaves from 1
XTRANSFER_POINTS = 7    # the exploratory retuned transfer's grid
TARGET_GRID_ARMS = {"tuned sp": "sp", "retuned engine": "engine"}    # the arm each tuned target grid trains
TARGET_GRID_POINTS = 5    # tuned SP's and the retuned Engine's target grids; gate 2.3 waits for every seed-1 point
RETUNED_VARIANTS = ("small", "medium")    # the variants whose target runs the retuned Engine (owner, 2026-11-24)
TARGET_TRANSFER_ARMS = ("sp", "mup")    # the arms that train once at the proxy's lr (seed 1)


P_SEEDS = range(1, 2 + verdicts.LOOKS[-1])    # every seed P can run: seed 1's grid, seeds 2 and 3, the κ looks'


def confirmation_seeds(count):
    """T's and XT's ``count`` confirmation seeds, disjoint from `P_SEEDS`: n, chosen from P's runs, is a fixed design for
    them."""
    return range(P_SEEDS.stop, P_SEEDS.stop + count)


def exploratory_seeds(count):
    """The exploratory arm's ``count`` compared seeds at P's shape (seed 1 chose its points)."""
    return range(2, count + 2)


def kappa_seeds(look):
    """The seeds the kappa-seeds phase runs for a look: its new seeds, bar those the seeds phase already ran."""
    return [seed for seed in verdicts.new_seeds(look) if seed not in PROTOCOL["seeds"]]


def w_look_seeds(walks, rows, arch, arm):
    """The seeds gate 2.1's due look adds: the Engine's (`analyze.regret_walk`, cached in ``walks``; none unless a later
    look is due); SP's slope lines read look 0 only."""
    if arm != "engine":
        return []
    if arch not in walks:
        walks[arch] = analyze.regret_walk(rows, arch)
    walk = walks[arch]
    if walk.status != "MISSING" or walk.look == 0:
        return []
    return verdicts.drift_seeds(walk.look)[verdicts.DRIFT_LOOKS[walk.look - 1]:]


def target_runs(count, variant):
    """The ``variant``'s T runs at ``count`` compared seeds (`confirmation_seeds`; phases target and target-seeds): tuned SP's
    grid and its seeds at the best point, in `RETUNED_VARIANTS` the retuned Engine's too (its seeds counted as if its
    best left P's lr), the Engine and its β control at every seed, one transfer per arm."""
    grids = 2 if variant in RETUNED_VARIANTS else 1
    return grids * (TARGET_GRID_POINTS + count) + 2 * count + len(TARGET_TRANSFER_ARMS)


def half_grid(center: float, points: int) -> list[float]:
    return [center + 0.5 * (i - points // 2) for i in range(points)]


def stage_grid(stage, arch, arm):
    """A W / L / D / P curve's registered seed-1 grid."""
    return half_grid(PROTOCOL["centres"][arch][arm], PROTOCOL["grid_points"][stage])


def extension_lrs(stage, arch, arm, curve):
    """The lrs of the one extension of a seed-1 ``curve``: two beyond the grid edge its grid-only best point sits on;
    ValueError when every grid point diverged. Read only once the grid is complete."""
    grid = stage_grid(stage, arch, arm)
    optimum = analyze.best_lr([r for r in curve if r["log2_lr"] in grid])
    if optimum == grid[0]:
        return [grid[0] - 1, grid[0] - 0.5]
    return [grid[-1] + 0.5, grid[-1] + 1] if optimum == grid[-1] else []


def registered_lrs(stage, arch, arm, curve):
    """A W / L / D / P curve's registered lrs: its grid, plus the extension once seed 1's grid is complete in ``curve``
    and not all diverged."""
    grid = stage_grid(stage, arch, arm)
    first = [r for r in curve if r["seed"] == 1 and analyze.terminal(r)]
    if not set(grid) <= {r["log2_lr"] for r in first}:
        return grid
    try:
        return [*grid, *extension_lrs(stage, arch, arm, first)]
    except ValueError:    # every grid point diverged: no extension
        return grid


def finite_block(lrs, losses):
    """The run of consecutive ``lrs`` (ascending, STEP apart) with finite ``losses`` around the best one: gate 2.1's grid
    (a diverged run ends it)."""
    best = analyze.finite_min(losses, "seed 1's grid")
    low = high = best
    while low > 0 and math.isfinite(losses[low - 1]) and lrs[low] - lrs[low - 1] == verdicts.STEP:
        low -= 1
    while high < len(lrs) - 1 and math.isfinite(losses[high + 1]) and lrs[high + 1] - lrs[high] == verdicts.STEP:
        high += 1
    return lrs[low : high + 1]


def _shape(stage, arch, variant):
    v = PROTOCOL["variants"][variant]
    if stage == "W":
        return [(w, 8 if arch == "llama" else 2) for w in PROTOCOL["widths"]]
    if stage == "L":
        return [(v["d_L"][arch], d) for d in PROTOCOL["depths"][arch]]
    if stage in ("P", "D"):
        return [PROTOCOL["proxy"][arch]]
    return [v["targets"][arch]]


@cache
def _estimate_params(arch, width, depth, vocab=50304, experts=8):
    with torch.device("meta"):
        if arch == "llama":
            model = Llama(width, depth, vocab, 1024)
        elif arch == "deepseek":
            model = DeepSeekV41(
                width, depth, experts, vocab=vocab, dims=Dims(**DEEPSEEK_DIMS)
            )
        else:
            raise ValueError(f"unknown architecture {arch!r}")
    return sum(parameter.numel() for parameter in model.parameters())


def _assumed_mfu(arch, width):
    mfu = 0.25 if width <= 512 else 0.35 if width <= 1024 else 0.40
    return mfu / 2 if arch == "deepseek" else mfu


@cache
def _flops_per_token(arch, width, depth, seq, vocab, experts, mixers=("attention",), head_dim=64):
    # Match arms.flops_per_token without allocating storage; QK-norm changes neither parameters nor FLOPs.
    with torch.device("meta"):
        if arch == "llama":
            model = Llama(width, depth, vocab, seq, head_dim, True, mixers)
        else:
            model = DeepSeekV41(
                width, depth, experts, vocab=vocab, dims=Dims(**DEEPSEEK_DIMS)
            )
    cfg = SimpleNamespace(
        arch=arch, depth=depth, seq=seq, width=width,
        vocab=vocab, experts=experts, mixers=mixers, head_dim=head_dim,
    )
    return arms.flops_per_token(cfg, model)


@cache
def _resources(arch, width, depth, params, tokens, batch_seqs, seq, vocab, experts, nodes=None):
    if nodes is None:
        work = _flops_per_token(arch, width, depth, seq, vocab, experts) * tokens
        capacity_10h = 10 * 3600 * GPUS_PER_NODE * PROTOCOL["peak_flops"] * _assumed_mfu(arch, width)
        nodes = min(MAX_NODES, max(1, math.ceil(work / capacity_10h)))
    parallel = "fsdp" if params > 1.5e9 else "ddp"
    state = 16 * params / (GPUS_PER_NODE * nodes if parallel == "fsdp" else 1)
    if arch == "llama":
        activation = seq * width * depth * 34 * 2
        act_ckpt = False
    else:
        heads = width // DEEPSEEK_DIMS["head_dim"]
        block_inputs = 4 * depth * seq * width * 4 * 2
        scores = heads * seq * (seq + seq / 2) * 12
        activation = block_inputs + scores
        act_ckpt = True
    per_sequence = activation + seq * vocab * 6
    capacity = batch_seqs // (GPUS_PER_NODE * nodes)
    micro = 1
    while (
        micro * 2 <= capacity
        and capacity % (micro * 2) == 0
        and state + micro * 2 * per_sequence <= 80 * 2**30
    ):
        micro *= 2
    if state + micro * per_sequence > 80 * 2**30:
        raise ValueError(
            f"{arch} d{width} L{depth}: one sequence exceeds the 80 GiB memory budget"
        )
    return nodes, parallel, micro, act_ckpt


def _requeue_tokens(seq):
    spec = PROTOCOL["requeue"]
    gpus = GPUS_PER_NODE * spec["nodes"]
    seconds = spec["slices"] * (spec["minutes"] - spec["lead_minutes"]) * 60
    rate = _assumed_mfu("llama", 1024) * PROTOCOL["peak_flops"] * gpus / _flops_per_token("llama", 1024, 8, seq, 50304, 0)
    step_tokens = spec["batch_seqs"] * seq
    return int(rate * seconds) // step_tokens * step_tokens


def base_config(variant, stage, arch, arm, width, depth, lr, seed, *, nodes=None, tokens=None):
    params = _estimate_params(arch, width, depth)
    if tokens is None:
        tokens = PROTOCOL["variants"][variant]["D_W"] if stage in ("W", "L") else 20 * params
    # PROTOCOL: W / L at B 256, the proxy (P, D's durations and X) at B 128, T and XT at the variant's target batch
    target_batch = PROTOCOL["variants"][variant]["target_batch"]
    batch = {
        "P": 128, "D": 128, "X": 128, "T": target_batch, "XT": target_batch,
        "requeue": PROTOCOL["requeue"]["batch_seqs"],
    }.get(stage, 256)
    nodes, parallel, micro, act_ckpt = _resources(
        arch, width, depth, params, tokens, batch, 1024, 50304,
        8 if arch == "deepseek" else 0, nodes,
    )
    reference = {"batch_seqs": batch, "tokens": tokens}
    proxy_w, proxy_d = PROTOCOL["proxy"][arch]
    if stage in ("T", "XT"):    # constants tuned at the proxy transfer in batch and duration
        pp = _estimate_params(arch, proxy_w, proxy_d)
        reference = {"batch_seqs": 128, "tokens": 20 * pp}
    dims = dict(DEEPSEEK_DIMS) if arch == "deepseek" else {}
    steps = max(1, tokens // (batch * 1024))
    return {
        "name": "",
        "stage": stage,
        "arch": arch,
        "arm": arm,
        "width": width,
        "depth": depth,
        "experts": 8 if arch == "deepseek" else 0,
        "dims": dims,
        "vocab": 50304,
        "seq": 1024,
        "head_dim": 64,
        "qk_norm": arch == "llama",
        "mixers": ("attention",),
        "log2_lr": lr,
        "seed": seed,
        "batch_seqs": batch,
        "tokens": tokens,
        "micro_seqs": micro,
        "warmup_frac": 0.02,
        "final_lr_frac": 0.1,
        "betas": [0.9, 0.95],
        "eps": 1e-8,
        "weight_decay": 0.1,
        "clip": None if arm == "engine" else 1.0,
        "sp_init_std": 0.02 if arch == "llama" else 0.006,
        "mup_base_width": min(PROTOCOL["widths"]) if stage == "W" else proxy_w,
        "trace_axes": {
            "width": [256, 512],
            "depth": [1, 2],
            **({"experts": [4, 8]} if arch == "deepseek" else {}),
        },
        "reference": reference,
        "eval_every": steps // 10,
        "eval_tokens": 2**21,
        "final_eval_tokens": 10 * 2**20,
        "data_dir": "data",
        "compile": True,
        "act_ckpt": act_ckpt,
        "parallel": parallel,
        "ckpt_minutes": 30,
        "deterministic": False,
        "engine_hold_betas": False,
        "role_lr": {},
        "transfer_source": "",
        "duration_factor": 1.0,
        "nodes": nodes,
    }


def run_name(c):
    suffix = "-beta" if c["engine_hold_betas"] else ""
    if c.get("duration_factor", 1) != 1:
        suffix += f"-Dx{c['duration_factor']:g}"
    if c.get("scan_role"):
        value = c["role_lr"][c["scan_role"]]
        suffix += f"-{c['scan_role']}x{value:g}"
    if c.get("transfer_source"):
        suffix += f"-{c['transfer_source']}"
    if c.get("bench"):
        suffix += (
            f"-e{c['experts']}-n{c['nodes']}"
            f"-ckpt{int(c['act_ckpt'])}-micro{c['micro_seqs']}"
        )
        if c.get("dense_moe_benchmark"):
            suffix += "-dense"
    # variants share the runs directory, and their W and L runs differ only in tokens
    return (
        f"{c['stage']}-{c['arch']}-{c['arm']}-d{c['width']}-L{c['depth']}-lr{c['log2_lr']:.1f}-s{c['seed']}"
        f"-B{c['batch_seqs']}-tok{c['tokens']}{suffix}"
    )


def in_variant(variant, row):
    """Whether a W/L/D/P/T/X/XT run is ``variant``'s: one of its shapes at its tokens (W and L differ between the
    variants only there). P, D and X are shared by every variant; other fields (micro-batch, compile, ...) may be edited
    between the submissions."""
    if row["stage"] not in CALIBRATED_STAGES:
        return False
    if (row["width"], row["depth"]) not in _shape("P" if row["stage"] == "X" else row["stage"], row["arch"], variant):
        return False
    base = base_config(
        variant, row["stage"], row["arch"], row["arm"], row["width"], row["depth"], row["log2_lr"], row["seed"]
    )
    return row["tokens"] == round(base["tokens"] * row["duration_factor"])


def _results(root):
    ans = []
    for path in Path(root).glob("*/final.json"):
        try:
            row = json.loads(path.read_text())
            saved = json.loads((path.parent / "config.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("config") != saved:
            raise ValueError(f"final config does not match saved config: {path}")
        mismatched = [key for key, value in saved.items() if row.get(key) != value]
        if mismatched:
            raise ValueError(
                f"final identity differs from saved config for {path}: {mismatched}"
            )
        ans.append(row)
    return ans


def nonembedding_params(config):
    """As train.py records them: ``arms.parameter_counts`` of the model ``config`` builds."""
    with torch.random.fork_rng(devices=[]), torch.device("meta"):    # construct seeds the global generator
        model = arms.construct(SimpleNamespace(**config))
    return arms.parameter_counts(model)[1]


def target_grid(rows, arch, label, variant):
    """The registered seed-1 lrs of ``variant``'s tuned target grid ``label`` (`analyze.TARGET_GRIDS`): tuned SP's around
    the W SP optima's extrapolation to the target's parameters, the retuned Engine's around P's lr."""
    w, d = _shape("T", arch, variant)[0]
    if label == "tuned sp":
        centre = target_sp_center(rows, arch, nonembedding_params(base_config(variant, "T", arch, "sp", w, d, 0.0, 1)))
    else:
        centre = proxy_lr(rows, arch)
    return half_grid(centre, TARGET_GRID_POINTS)


def target_sp_center(rows, arch, target_params):
    """The W SP optima's linear fit of log2 lr* vs log2 non-embedding params, at ``target_params``, on each width's
    registered points (grid and extension) only."""
    grouped = {}
    for r in rows:
        if r.get("stage") == "W" and r.get("arch") == arch and r.get("arm") == "sp":
            grouped.setdefault(r["width"], []).append(r)
    grouped = {width: [r for r in values if r["log2_lr"] in registered_lrs("W", arch, "sp", values)]
               for width, values in grouped.items()}
    points = []
    for width, values in grouped.items():
        by_lr = {}
        for row in values:
            by_lr.setdefault(row["log2_lr"], []).append(analyze.measured_loss(row))
        xs = sorted(by_lr)
        ys = [sum(by_lr[x]) / len(by_lr[x]) for x in xs]
        best = xs.index(analyze.best_lr(values))    # gate 2.5's anchor: the seed-1 best, where seeds 2 and 3 ran
        if (
            best in (0, len(xs) - 1)
            or not all(math.isfinite(ys[i]) for i in (best - 1, best, best + 1))
            or analyze.interior_minimum(ys) is None
        ):
            raise ValueError(f"{arch} W curve at width {width} lacks a finite interior optimum")
        lr = analyze.parabola_fit(xs, ys)[0]
        points.append((math.log2(values[0]["nonembedding_params"]), lr))
    if len(points) < 2:
        raise ValueError("target requires at least two W optima")
    import numpy as np

    slope, intercept = np.polyfit(*zip(*points), 1)
    return round(2 * (slope * math.log2(target_params) + intercept)) / 2


def role_scan(arch, role, lr, fixed):
    """The predicate of a registered point of ``arch``'s scan of ``role``: seed 1 at P's lr ``lr``, the earlier roles at
    their fitted multipliers ``fixed`` and no other, ``role`` at one of `ROLE_OCTAVES`."""
    multipliers = {2.0**octave for octave in ROLE_OCTAVES}

    def match(row):
        scanned = row.get("role_lr", {})
        return (row.get("stage") == "X" and row.get("arch") == arch and row.get("arm") == "engine"
                and row.get("scan_role") == role and row["seed"] == 1 and row["log2_lr"] == lr
                and scanned.get(role) in multipliers and scanned == {**fixed, role: scanned[role]})
    return match


def fitted_role_lrs(rows, arch):
    """Each role's fitted multiplier, in `TUNED_ROLES` order, up to the first scan without a terminal run at every
    registered point (`role_scan`)."""
    role_lrs, lr = {}, proxy_lr(rows, arch)
    for role in TUNED_ROLES:
        candidates = [row for row in rows if role_scan(arch, role, lr, role_lrs)(row) and analyze.terminal(row)]
        by_multiplier = {}
        for row in candidates:
            by_multiplier.setdefault(row["role_lr"][role], []).append(analyze.measured_loss(row))
        if len(by_multiplier) < len(ROLE_OCTAVES):
            break
        xs = sorted(math.log2(value) for value in by_multiplier)
        ys = [sum(by_multiplier[2**x]) / len(by_multiplier[2**x]) for x in xs]
        best = xs[analyze.finite_min(ys, f"{arch} {role} role scan")]
        role_lrs[role] = 2 ** (round(2 * best) / 2)
    return role_lrs


def proxy_lr(rows, arch, arm="engine"):
    """The best lr of P's seed-1 grid."""
    candidates = [
        row
        for row in rows
        if row.get("arch") == arch and row.get("arm") == arm and row.get("seed") == 1 and row.get("stage") == "P"
    ]
    optimum = analyze.best_lr(candidates)
    if optimum is None:
        raise ValueError(f"missing {arch} {arm} proxy results")
    return optimum


def qualifying_transfers(rows):
    """Exploratory step 5: the best-point runs of (b) and (c) that are not worse than (a) by DeepSeek's Δ
    in val loss (val selects every constant), paired by seed at DeepSeek's seed count."""
    if not any(row.get("stage") == "X" and row.get("arch") == "deepseek" for row in rows):
        return []    # Δ and n are asked of P once exploratory runs exist
    design = analyze.arch_design(rows, "deepseek")
    delta, count = design["delta"], design["seeds"]
    runs = [row for row in rows if row.get("stage") == "X" and row.get("arch") == "deepseek"]
    own = analyze.compared_seeds(analyze.seed_losses([row for row in runs if row.get("transfer_source") == "own"]),
                                 exploratory_seeds(count))
    if own is None:
        return []
    qualifying = []
    for source in ("llama-zero", "llama-retuned"):
        point = analyze.transfer_point([row for row in runs if row.get("transfer_source") == source], source)
        losses = analyze.compared_seeds(analyze.seed_losses(point), exploratory_seeds(count))
        if losses is not None and verdicts.non_inferior(losses, own, delta):
            qualifying.append(point)
    return qualifying


def compared_val_mean(point):
    """A transfer point's mean val loss over seeds 2.. (seed 1 chose a retuned point)."""
    losses = [analyze.measured_loss(row) for row in point if row["seed"] != 1]
    return sum(losses) / len(losses)


def seed_designs(variant, results):
    """`analyze.arch_design` per architecture, from the variant's P runs (ValueError when one is undetermined)."""
    rows = [row for row in _results(results) if in_variant(variant, row)]
    return {arch: analyze.arch_design(rows, arch) for arch in ("llama", "deepseek")}


def seed_counts(variant, results):
    """The power rule's paired seed count per architecture."""
    return {arch: design["seeds"] for arch, design in seed_designs(variant, results).items()}


def config_gpu_hours(config):
    """A run's GPU-hours at the assumed MFU (the PROTOCOL's Compute arithmetic, no contingency)."""
    flops = _flops_per_token(
        config["arch"], config["width"], config["depth"], config["seq"], config["vocab"], config["experts"],
        tuple(config["mixers"]), config["head_dim"],
    ) * config["tokens"]
    return flops / (PROTOCOL["peak_flops"] * _assumed_mfu(config["arch"], config["width"])) / 3600


def run_gpu_hours(variant, stage, arch):
    """`config_gpu_hours` of the stage's first shape; `base_config` raises when the run does not fit the memory budget."""
    return config_gpu_hours(base_config(variant, stage, arch, "engine", *_shape(stage, arch, variant)[0], 0.0, 1))


def stage_arms(stage):
    return ["sp", "engine"] if stage == "D" else ["sp", "mup", "engine"]


def parity_config(variant):
    """Gate 2.2's GPT-2 parity run (nanoGPT's 124M recipe)."""
    c = base_config(variant, "parity", "llama", "sp", 768, 12, math.log2(6e-4), 1)
    c.update(
        batch_seqs=512,
        tokens=10_000_000_000,
        warmup_frac=715 / (10_000_000_000 / (512 * 1024)),
        reference={"batch_seqs": 512, "tokens": 10_000_000_000},
    )
    return c


def planned_runs(variant, stage, arch):
    """(config, runs) per planned shape and duration of a stage and architecture: seed 1's grid and the seeds phase
    before extensions and divergences (the contingency covers them), so a W compared seed runs seed 1's whole grid; T
    the target set at the registered seeds, and the parity run where the variant has one."""
    seeds = len(PROTOCOL["seeds"]) - 1
    if stage == "T":
        target = base_config(variant, "T", arch, "engine", *_shape("T", arch, variant)[0], 0.0, 1)
        parity = [(parity_config(variant), 1)] if arch == "llama" and PROTOCOL["variants"][variant]["parity"] else []
        return [(target, target_runs(seeds, variant)), *parity]
    points = PROTOCOL["grid_points"][stage]
    compared = points * verdicts.DRIFT_LOOKS[0]    # gate 2.1's first look; its later looks are not planned
    runs = sum(
        points + (compared if stage == "W" and arm in W_COMPARED_ARMS else 3 * seeds)    # 3: best ± one grid step
        for arm in stage_arms(stage)
    )
    planned = []
    for shape in _shape(stage, arch, variant):
        for factor in DURATION_FACTORS if stage == "D" else (1.0,):
            config = base_config(variant, stage, arch, "engine", *shape, 0.0, 1)
            config["tokens"] = round(config["tokens"] * factor)
            planned.append((config, runs))
    return planned


def _count(value):
    return f"{value / 1e9:.3g}B" if value >= 1e9 else f"{value / 1e6:.3g}M"


def stage_gpu_hours(variant, stage):
    return sum(config_gpu_hours(config) * runs for arch in ARCHS for config, runs in planned_runs(variant, stage, arch))


def budget(variant):
    """The variant's planned GPU-hours with contingency, and its days on MAX_NODES nodes."""
    total = sum(stage_gpu_hours(variant, stage) for stage in COMPUTE_STAGES) * (1 + PROTOCOL["contingency"])
    return total, total / (GPUS_PER_NODE * MAX_NODES * 24)


def compute_table():
    """PROTOCOL.md's Compute table."""
    lines = [
        "| variant | D_W | d_L (Llama / DeepSeek) | T Llama | T DeepSeek | W | L | D | P | T (incl. β control) | "
        f"total (+{PROTOCOL['contingency']:.0%}) | days on {GPUS_PER_NODE * MAX_NODES} GPUs |",
        "|---" * 12 + "|",
    ]
    for variant, spec in PROTOCOL["variants"].items():
        targets = []
        for arch in ARCHS:
            width, depth = _shape("T", arch, variant)[0]
            config = base_config(variant, "T", arch, "engine", width, depth, 0.0, 1)
            targets.append(
                f"d{width} L{depth}, {_count(_estimate_params(arch, width, depth))}, {_count(config['tokens'])} tok "
                f"({config_gpu_hours(config):.1f} GPU-h/run)"
            )
        total, days = budget(variant)
        cells = [
            variant + (" (+ parity run)" if spec["parity"] else ""),
            _count(spec["D_W"]),
            " / ".join(str(spec["d_L"][arch]) for arch in ARCHS),
            *targets,
            *(f"{stage_gpu_hours(variant, stage):.0f}" for stage in COMPUTE_STAGES),
            f"**{total:.0f}**",
            f"{days:.1f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


PHASES = ("tiny", "gpuresume", "grid", "extend", "seeds", "w-seeds", "kappa-seeds", "target", "target-seeds", "parity",
          "requeue", "smoke", "bench", "xroles", "xfinal", "xtransfer", "xtransfer-seeds", "xtarget")    # `generate`'s


def generate(variant, stage, phase, results):
    arms = stage_arms(stage)
    rows = [row for row in _results(results) if in_variant(variant, row)]
    configs = []
    if phase == "tiny":
        for arch in ("llama", "deepseek"):
            depth = 4 if arch == "llama" else 2
            for arm in ("sp", "mup", "engine"):
                for width in (128, 256, 512):
                    for lr in half_grid(PROTOCOL["centres"][arch][arm], 7):
                        config = base_config(
                            variant, "smoke", arch, arm, width, depth, lr, 1
                        )
                        config.update(
                            batch_seqs=64,
                            tokens=2000 * 64 * 1024,
                            compile=False,
                            nodes=1,
                            reference={"batch_seqs": 64, "tokens": 2000 * 64 * 1024},
                            head_dim=32,
                            micro_seqs=4,
                            trace_axes={
                                "width": [128, 256],
                                "depth": [1, 2],
                                **({"experts": [4, 8]} if arch == "deepseek" else {}),
                            },
                        )
                        if arch == "deepseek":
                            config["dims"].update(
                                head_dim=32,
                                rotary_dim=8,
                                index_dim=16,
                                index_heads=2,
                                window=32,
                                topk_encoder=16,
                                topk_decoder=16,
                            )
                        configs.append(config)
    elif phase == "gpuresume":
        for arch in ("llama", "deepseek"):
            width, depth = PROTOCOL["proxy"][arch]
            for deterministic in (True, False):
                for stopped in (False, True):
                    config = base_config(
                        variant,
                        "smoke",
                        arch,
                        "engine",
                        width,
                        depth,
                        PROTOCOL["centres"][arch]["engine"],
                        1,
                    )
                    config.update(
                        tokens=60 * config["batch_seqs"] * 1024,
                        compile=False,
                        deterministic=deterministic,
                        stop_at_step=30 if stopped else None,
                        nodes=1,
                    )
                    configs.append(config)
    elif phase == "grid":
        for arch in ("llama", "deepseek"):
            for arm in arms:
                for width, depth in _shape(stage, arch, variant):
                    for factor in DURATION_FACTORS if stage == "D" else (1.0,):
                        for lr in half_grid(
                            PROTOCOL["centres"][arch][arm],
                            PROTOCOL["grid_points"][stage],
                        ):
                            config = base_config(
                                variant, stage, arch, arm, width, depth, lr, 1
                            )
                            if stage == "D":    # every duration keeps the 1x proxy as its reference
                                config["duration_factor"] = factor
                                config["tokens"] = round(config["tokens"] * factor)
                            configs.append(config)
    elif phase in ("extend", "seeds", "w-seeds"):    # w-seeds: gate 2.1's due looks (`w_look_seeds`)
        walks = {}
        keys = {
            (r["arch"], r["arm"], r["width"], r["depth"], r["tokens"], r.get("duration_factor", 1.0), json.dumps(r["reference"], sort_keys=True))
            for r in rows
            if r.get("stage") == stage
        }
        for key in keys:
            curve = [
                r
                for r in rows
                if (r.get("arch"), r.get("arm"), r.get("width"), r.get("depth"), r.get("tokens"), r.get("duration_factor", 1.0), json.dumps(r.get("reference"), sort_keys=True)) == key
                and r.get("stage") == stage
                and r.get("seed") == 1
            ]
            registered = registered_lrs(stage, key[0], key[1], curve)
            curve = [r for r in curve if r["log2_lr"] in registered]    # off-grid rows are no part of a curve
            if phase == "extend":    # decided by the grid alone: at most one extension, whatever it finds
                grid = stage_grid(stage, key[0], key[1])
                if not set(grid) <= {r["log2_lr"] for r in curve if analyze.terminal(r)}:
                    raise ValueError(f"{stage} {key[:4]}: seed 1's grid is incomplete")
                chosen = extension_lrs(stage, key[0], key[1], curve)
                run_seeds = [1]
            elif stage == "W" and key[1] in W_COMPARED_ARMS:    # gate 2.1's compared seeds: seed 1's finite grid
                curve.sort(key=analyze.log2_lr)
                chosen = finite_block([r["log2_lr"] for r in curve], [analyze.measured_loss(r) for r in curve])
                if key[1] == "engine" and key[2] in analyze.target_widths(key[0]):    # gate 2.1's carried lr
                    chosen = sorted({*chosen, analyze.carried_lr(rows, key[0])})
                run_seeds = verdicts.drift_seeds(0) if phase == "seeds" else w_look_seeds(walks, rows, *key[:2])
            elif phase == "w-seeds":
                continue
            else:
                optimum = analyze.best_lr(curve)
                chosen = [optimum - 0.5, optimum, optimum + 0.5]
                run_seeds = PROTOCOL["seeds"][1:]
            for lr in chosen:
                for seed in run_seeds:
                    config = base_config(variant, stage, *key[:2], key[2], key[3], lr, seed)
                    config.update(tokens=key[4], duration_factor=key[5], reference=json.loads(key[6]))
                    configs.append(config)
    elif phase == "kappa-seeds":    # P's Engine arm: the next look's seeds at the seed-1 anchor, while the walk is not done
        for arch in ("llama", "deepseek"):
            due = analyze.kappa_walk(rows, arch).due
            lrs = [] if due is None else analyze.anchor(rows, arch, "engine")[0]
            for lr in lrs:
                for seed in kappa_seeds(due):
                    configs.append(base_config(variant, "P", arch, "engine", *PROTOCOL["proxy"][arch], lr, seed))
    elif phase == "target":
        for arch in ("llama", "deepseek"):
            count = analyze.arch_seed_count(rows, arch)
            w, d = _shape("T", arch, variant)[0]
            engine_lr = proxy_lr(rows, arch)
            for label in analyze.tuned_grids(variant):
                for lr in target_grid(rows, arch, label, variant):
                    configs.append(base_config(variant, "T", arch, TARGET_GRID_ARMS[label], w, d, lr, 1))
            for seed in confirmation_seeds(count):
                configs.append(
                    base_config(variant, "T", arch, "engine", w, d, engine_lr, seed)
                )
                beta = base_config(variant, "T", arch, "engine", w, d, engine_lr, seed)
                beta["engine_hold_betas"] = True
                configs.append(beta)
            for arm in TARGET_TRANSFER_ARMS:
                transfer = base_config(
                    variant, "T", arch, arm, w, d, proxy_lr(rows, arch, arm), 1
                )
                transfer["transfer_source"] = "proxy"
                configs.append(transfer)
    elif phase == "target-seeds":
        for arch in ("llama", "deepseek"):
            best = {}
            for label in analyze.tuned_grids(variant):
                if (point := analyze.tuned_best(rows, arch, label, variant)) is None:    # an unreported point could win
                    raise ValueError(f"{arch} target {label} grid: not every registered seed-1 point has finished or "
                                     "diverged")
                best[label] = point[0]["log2_lr"] if point else None    # None: every seed-1 point diverged
            if best["tuned sp"] is None:
                raise ValueError(f"every run diverged: {arch} target SP grid")
            w, d = _shape("T", arch, variant)[0]
            for seed in confirmation_seeds(analyze.arch_seed_count(rows, arch)):
                configs.append(base_config(variant, "T", arch, "sp", w, d, best["tuned sp"], seed))
                if best.get("retuned engine") not in (None, proxy_lr(rows, arch)):    # else the Engine's own seeds
                    configs.append(base_config(variant, "T", arch, "engine", w, d, best["retuned engine"], seed))
    elif phase == "parity":
        configs.append(parity_config(variant))
    elif phase == "requeue":
        spec = PROTOCOL["requeue"]
        c = base_config(
            variant, "requeue", "llama", "engine", 1024, 8, -8, 1,
            nodes=spec["nodes"], tokens=_requeue_tokens(1024),
        )
        c.update(name="requeue-llama", ckpt_minutes=5)
        configs.append(c)
    elif phase in ("smoke", "bench"):
        for arch in ("llama", "deepseek"):
            for arm in ["sp", "mup", "engine"] if phase == "smoke" else ["engine"]:
                shapes = [(64, 2), (128, 2)] if phase == "smoke" else [
                    (stage_name, w, d)
                    for stage_name in ("W", "L", "P", "T")
                    for w, d in _shape(stage_name, arch, variant)
                ]
                seen = set()
                for shape in shapes:
                    stage_name, w, d = ("smoke", *shape) if phase == "smoke" else shape
                    c = base_config(
                        variant,
                        stage_name,
                        arch,
                        arm,
                        w,
                        d,
                        PROTOCOL["centres"][arch][arm],
                        1,
                    )
                    if phase == "smoke":
                        c.update(
                            seq=128,
                            vocab=320,
                            head_dim=16,
                            batch_seqs=8,
                            micro_seqs=4,
                            tokens=60 * 8 * 128,
                            compile=False,
                            deterministic=True,
                            ckpt_minutes=0.05,
                            eval_every=0,
                            final_eval_tokens=1024,
                            data_dir="data/bytes",
                            mup_base_width=64,
                            trace_axes={
                                "width": [64, 128],
                                "depth": [1, 2],
                                **({"experts": [4, 8]} if arch == "deepseek" else {}),
                            },
                            reference={"batch_seqs": 8, "tokens": 60 * 8 * 128},
                        )
                        if arch == "deepseek":
                            c["experts"] = 4
                            c["dims"] = {
                                "head_dim": 16,
                                "rotary_dim": 4,
                                "index_dim": 8,
                                "index_heads": 2,
                                "window": 16,
                                "topk_encoder": 8,
                                "topk_decoder": 8,
                                "groups": 2,
                            }
                    identity = shape_key(c)
                    if identity not in seen:
                        seen.add(identity)
                        if phase == "bench":
                            estimated = c["micro_seqs"]
                            capacity = c["batch_seqs"] // (GPUS_PER_NODE * c["nodes"])
                            for micro in (estimated, estimated // 2, estimated // 4):
                                if micro >= 1 and capacity % micro == 0:
                                    candidate = dict(c)
                                    candidate.update(
                                        bench=True,
                                        planned_stage=stage_name,
                                        stage="bench",
                                        micro_seqs=micro,
                                        tokens=60 * c["batch_seqs"] * c["seq"],
                                        eval_every=0,
                                        final_eval_tokens=c["batch_seqs"] * c["seq"],
                                    )
                                    configs.append(candidate)
                                    if c["arch"] == "deepseek":
                                        dense = dict(candidate)
                                        dense["dense_moe_benchmark"] = True
                                        configs.append(dense)
                        else:
                            configs.append(c)
    elif phase == "xroles":
        for arch in ("llama", "deepseek"):
            w, d = PROTOCOL["proxy"][arch]
            lr = proxy_lr(rows, arch)
            fixed = fitted_role_lrs(rows, arch)
            if len(fixed) == len(TUNED_ROLES):
                continue
            role = TUNED_ROLES[len(fixed)]
            for octave in ROLE_OCTAVES:
                c = base_config(variant, "X", arch, "engine", w, d, lr, 1)
                role_lr = {**fixed, role: 2**octave}
                c.update(role_lr=role_lr, scan_role=role)
                configs.append(c)
    elif phase == "xfinal":
        for arch in ("llama", "deepseek"):
            w, d = PROTOCOL["proxy"][arch]
            seeds = exploratory_seeds(analyze.arch_seed_count(rows, "deepseek")) if arch == "deepseek" else PROTOCOL["seeds"]
            for seed in seeds:
                c = base_config(
                    variant,
                    "X",
                    arch,
                    "engine",
                    w,
                    d,
                    proxy_lr(rows, arch),
                    seed,
                )
                role_lr = fitted_role_lrs(rows, arch)
                if len(role_lr) != 5:
                    raise ValueError(f"missing {arch} role scans")
                c.update(role_lr=role_lr, transfer_source="own")
                configs.append(c)
    elif phase == "xtransfer":
        w, d = PROTOCOL["proxy"]["deepseek"]
        count = analyze.arch_seed_count(rows, "deepseek")
        center = proxy_lr(rows, "llama")
        for source, lrs in (
            ("llama-zero", [center]),
            ("llama-retuned", half_grid(center, XTRANSFER_POINTS)),
        ):
            for lr in lrs:
                for seed in exploratory_seeds(count) if source == "llama-zero" else (1,):
                    c = base_config(
                        variant, "X", "deepseek", "engine", w, d, lr, seed
                    )
                    c.update(
                        role_lr={**fitted_role_lrs(rows, "llama"), "other": 1.0},
                        transfer_source=source,
                    )
                    configs.append(c)
    elif phase == "xtransfer-seeds":
        w, d = PROTOCOL["proxy"]["deepseek"]
        count = analyze.arch_seed_count(rows, "deepseek")
        candidates = [
            row
            for row in rows
            if row.get("stage") == "X"
            and row.get("arch") == "deepseek"
            and row.get("transfer_source") == "llama-retuned"
            and row.get("seed") == 1
        ]
        if not candidates:
            raise ValueError("missing retuned transfer grid")
        point = analyze.best_point(candidates)
        if not point:    # the source does not qualify, as in xtarget
            print("xtransfer-seeds: no runs, the retuned grid diverged at every point", file=sys.stderr)
        for seed in exploratory_seeds(count) if point else ():
            c = base_config(
                variant, "X", "deepseek", "engine", w, d, point[0]["log2_lr"], seed
            )
            c.update(
                role_lr={**fitted_role_lrs(rows, "llama"), "other": 1.0},
                transfer_source="llama-retuned",
            )
            configs.append(c)
    elif phase == "xtarget":
        qualifying = qualifying_transfers(rows)
        if not qualifying:
            raise ValueError("no transfer is within Δ of DeepSeek's own constants: xtarget is not due")
        chosen = min(qualifying, key=compared_val_mean)[0]    # val selects
        w, d = _shape("T", "deepseek", variant)[0]
        (seed,) = confirmation_seeds(1)
        c = base_config(variant, "XT", "deepseek", "engine", w, d, chosen["log2_lr"], seed)
        c.update(transfer_source=chosen["transfer_source"], role_lr=chosen["role_lr"])
        configs.append(c)
    else:
        raise ValueError(f"unsupported phase {phase}")
    calibration_path, shapes = calibration(Path(results).parent)    # the release root whose runs ``results`` holds
    for c in configs:
        if shapes is not None and c["stage"] in CALIBRATED_STAGES:
            key = shape_key(c)
            if key not in shapes:
                raise ValueError(
                    f"{calibration_path} lacks shape {key} required by {c['stage']} "
                    f"{c['arch']} d{c['width']} L{c['depth']}"
                )
            c["micro_seqs"] = shapes[key]
        c.setdefault("stop_at_step", None)
        c.setdefault("role_lr", {})
        if not c["name"]:
            c["name"] = run_name(c)
        if phase == "gpuresume":
            mode = "det" if c["deterministic"] else "bf16"
            kind = "stop" if c["stop_at_step"] else "full"
            c["name"] = f"gpuresume-{c['arch']}-{mode}-{kind}"
    names = [c["name"] for c in configs]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate run name in {phase}")
    return configs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--compute-table", action="store_true", help="print PROTOCOL.md's Compute table and exit")
    p.add_argument("--variant", choices=PROTOCOL["variants"])
    p.add_argument("--stage", nargs="+")
    p.add_argument("--phase", choices=PHASES)
    a = p.parse_args(argv)
    if a.compute_table:
        print(compute_table())
        return
    missing = [f"--{name}" for name in ("variant", "stage", "phase") if getattr(a, name) is None]
    if missing:
        p.error(f"the following arguments are required: {', '.join(missing)}")
    root = Path(
        os.environ.get("RELEASE_ROOT", Path(__file__).parents[2] / "results/release")
    ).resolve()
    from . import gates    # the gate table imports this module
    calibration_path, shapes = calibration(root)
    for stage in a.stage:
        configs = generate(a.variant, stage, a.phase, root / "runs")
        if refusal := next(filter(None, (gates.authorize(c, root) for c in configs)), None):
            sys.exit(f"no {stage} {a.phase} task list: {refusal}")
        for c in configs:
            calibrated = shapes is not None and c["stage"] in CALIBRATED_STAGES
            print(f"{c['name']}: micro_seqs={c['micro_seqs']} ({calibration_path if calibrated else 'estimate'})")
        out = root / "configs" / a.variant / stage
        out.mkdir(parents=True, exist_ok=True)
        groups = {}
        for c in configs:
            path = out / f"{c['name']}.json"
            content = json.dumps(c, indent=2) + "\n"
            if path.exists() and path.read_text() != content:
                raise RuntimeError(f"refusing to overwrite different config: {path}")
            path.write_text(content)
            groups.setdefault(c["nodes"], []).append(str(path.resolve()))
        for nodes, paths in groups.items():
            (out.parent / f"{stage}-{a.phase}-n{nodes}.list").write_text(
                "\n".join(paths) + "\n"
            )
        print(f"wrote {len(configs)} runs")


if __name__ == "__main__":
    main()
