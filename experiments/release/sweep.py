"""Generate the pre-registered release run matrix."""

from __future__ import annotations

import argparse
from dataclasses import MISSING, fields
from functools import cache
import hashlib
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
from .config import RunConfig
from .data import manifest_identity
from . import premises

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


BENCH_VARIANTS = ("small", "medium")    # Stage 1b calibrates the pilot's and MEDIUM's shapes in one submission


def bench_configs(root):
    """Stage 1b's registered benchmark runs under the release ``root`` (`stamped`: named by content)."""
    configs = {}
    for variant in BENCH_VARIANTS:
        for config in phase_configs(variant, "1b", "bench", []):
            config = stamped(config, root)
            configs[config["name"]] = config
    return list(configs.values())


DIAGNOSTIC_PHASES = {"smoke": ("tiny", "gpuresume", "smoke"), "bench": ("bench",), "requeue": ("requeue",)}
"""Stage 1's diagnostic stages and the phases that register their runs."""


def diagnostic_phase(root, phase):
    """The registered runs of a Stage 1 diagnostic ``phase`` (`DIAGNOSTIC_PHASES`) under the release ``root``, named by
    content (`stamped`)."""
    if phase == "bench":
        return bench_configs(root)
    return [stamped(c, root) for c in at_root(root, "small", phase, phase_configs("small", "smoke", phase, []))]


DRYRUN = ".dryrun-root"    # marks a dry-run root (`experiments.release.dryrun`): its Stage 1a runs are shrunk (`at_root`)
DRY_STEPS = 12    # DeepSeek takes ~1 s per smoke step on one CPU thread; the smoke phase plans 60
# tiny keeps no width: DeepSeek past the smoke trace's base is refused (an underived crossover), its own trace OOMs a CPU
DRY_KEEP = {"smoke": (), "tiny": ("depth", "log2_lr"), "gpuresume": ("deterministic", "stop_at_step")}
DRY_TIMER = 1e-9    # `ckpt_minutes` of a dry run's hard-kill twin: a timer checkpoint every step


def mark_dry(root) -> None:
    """Mark ``root`` a dry-run root: the marker holds the root's own resolved path (`is_dry`)."""
    (Path(root) / DRYRUN).write_text(str(Path(root).resolve()))


def is_dry(root) -> bool:
    """Whether ``root`` is a dry-run root (`mark_dry`); a marker naming another root (a copied directory) or none (a
    stray file) raises, never shrinking a real root's runs."""
    marker = Path(root) / DRYRUN
    if not marker.is_file():
        return False
    if marker.read_text() != str(Path(root).resolve()):
        raise ValueError(f"{marker} was not written by a dry run of {Path(root).resolve()}: remove it")
    return True


def at_root(root, variant, phase, configs):
    """``phase``'s ``configs`` as the release ``root`` registers them. At a dry-run root (`DRYRUN`) a Stage 1a phase's
    run is its arch and arm's smallest smoke shape for `DRY_STEPS` steps, keeping the fields the phase varies
    (`DRY_KEEP`; a stop at the same fraction of the run), and each smoke run has a twin with `DRY_TIMER`."""
    if phase not in DIAGNOSTIC_PHASES["smoke"] or not is_dry(root):
        return configs
    smoke = phase_configs(variant, "smoke", "smoke", [])
    shrunk = {}
    for config in configs:
        base = min((c for c in smoke if c["arch"] == config["arch"] and c["arm"] == config["arm"]),
                   key=lambda c: c["width"])
        run = {**base, **{key: config[key] for key in DRY_KEEP[phase]},
               "tokens": DRY_STEPS * base["batch_seqs"] * base["seq"]}
        if run.get("stop_at_step"):
            run["stop_at_step"] = run["stop_at_step"] * DRY_STEPS * config["batch_seqs"] * config["seq"] // config["tokens"]
        for twin in ([run, {**run, "ckpt_minutes": DRY_TIMER}] if phase == "smoke" else [run]):
            shrunk[json.dumps(twin, sort_keys=True)] = twin    # a phase's widths shrink to one run
    return list(shrunk.values())


def inputs_hash(root, names):
    """The SHA-256 of the runs ``names`` under the release ``root`` as recorded now (each final record and log)."""
    digest = hashlib.sha256()
    for name in sorted(names):
        for file in ("final.json", "log.jsonl"):
            path = Path(root) / "runs" / name / file
            digest.update(f"{name}/{file}:".encode() + (path.read_bytes() if path.exists() else b"-"))
    return digest.hexdigest()


def calibration(root):
    """(Stage 1b's calibration file under the release ``root``, its {shape: micro_seqs}), None for the shapes while the
    file is absent or stale: it holds the hash of the benchmark runs it was computed from (`inputs_hash`), recomputed
    here."""
    path = Path(root) / "calibration" / "micro.json"
    if not path.exists():
        return path, None
    found = json.loads(path.read_text())
    fresh = found.get("inputs") == inputs_hash(root, [c["name"] for c in bench_configs(root)])
    return path, found["shapes"] if fresh else None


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


def w_look_seeds(walks, rows, arch, look):
    """The seeds gate 2.1's later ``look`` adds to the Engine's W blocks, once its walk (`analyze.regret_walk`, cached in
    ``walks``) has reached that look (waiting for it or decided at or after it); SP's slope lines read look 0 only."""
    if arch not in walks:
        walks[arch] = analyze.regret_walk(rows, arch)
    if walks[arch].look < look:
        return []
    return verdicts.drift_seeds(look)[verdicts.DRIFT_LOOKS[look - 1]:]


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
    experts = 8 if arch == "deepseek" else 0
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
        experts, nodes,
    )
    # the base constants hold at the proxy's shape (P tunes them there) and the stage's batch and duration, but T and
    # XT's at the proxy's: they transfer in batch and duration too (`arms.tuned_scale`)
    proxy_w, proxy_d = PROTOCOL["proxy"][arch]
    reference = {"width": proxy_w, "depth": proxy_d, **({"experts": experts} if experts else {}),
                 "batch_seqs": batch, "tokens": tokens}
    if stage in ("T", "XT"):
        reference.update(batch_seqs=128, tokens=20 * _estimate_params(arch, proxy_w, proxy_d))
    dims = dict(DEEPSEEK_DIMS) if arch == "deepseek" else {}
    steps = max(1, tokens // (batch * 1024))
    return {
        "name": "",
        "stage": stage,
        "arch": arch,
        "arm": arm,
        "width": width,
        "depth": depth,
        "experts": experts,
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
        "ranks_per_node": GPUS_PER_NODE,
    }


def trace_base(config):
    """The trace's base build of ``config``'s traced axes: where smoke runs' constants (no build stated) hold."""
    return {axis: values[0] for axis, values in config["trace_axes"].items()}


PREMISE = "premise"     # a run read for its step-0 premise evidence at a build another engine run needs


def premise_runs(config):
    """The runs whose step-0 premise readings ``config``'s engine run needs besides its own (`premises.evidence`): at
    the trace's base build on ``config``'s batch, at the tuned reference's on the reference's batch (the windows each
    build's coefficients were set on) and at the base build on that batch too (off the base build a base value's
    premise needs it), where one is not its own. Each is ``config`` at that build, one step long, split into forwards
    as ``config`` reads that batch (`premises.split`); named by its evidence (`run_name`); an SP or μP run reads none."""
    if config["arm"] in ("sp", "mup"):
        return []
    axes = list(config["trace_axes"])
    base, tuned = trace_base(config), {axis: config["reference"][axis] for axis in axes}
    own, tuned_batch = ({axis: config[axis] for axis in axes}, config["batch_seqs"]), config["reference"]["batch_seqs"]
    reads = []
    for read in ((base, config["batch_seqs"]), (tuned, tuned_batch), (base, tuned_batch)):
        if read != own and read not in reads:
            reads.append(read)
    world = config["nodes"] * config["ranks_per_node"]
    runs = [{**config, **build, "stage": PREMISE, "batch_seqs": batch,
             "micro_seqs": premises.split(world, config["micro_seqs"], batch)["micro"]} for build, batch in reads]
    return [{**run, **premise_contract(run)} for run in runs]


def premise_contract(config) -> dict:
    """The controls a premise run fixes, outside its evidence (`_identity`): one step of its batch, no evaluation, no
    bench's controls."""
    return {"tokens": config["batch_seqs"] * config["seq"], "stop_at_step": None, "eval_every": 0, "bench": False,
            "planned_stage": None}


def premise_breaches(config) -> dict:
    """The controls premise run ``config`` sets otherwise than `premise_contract` (a default as `RunConfig` reads it)."""
    values = {**_DEFAULTS, **config}
    return {key: values[key] for key, value in premise_contract(values).items() if values[key] != value}


EXECUTION = ("name", "recipe", "micro_seqs", "compile", "act_ckpt", "ckpt_minutes")
"""Config fields that say how a run executes, not what it trains or evaluates: outside its evidence recipe (but a
premise run's, whose evidence is read as it executes: `_identity`)."""
VERIFIED = ("data_identity",)    # outside the evidence recipe too: every reader's loader drops a run of other data


_FIELDS = {field.name: field for field in fields(RunConfig)}
_DEFAULTS = {name: field.default for name, field in _FIELDS.items() if field.default is not MISSING}
_EMPTY_AS = {"role_lr": {}, "group_lr": {}}    # `RunConfig` reads an empty control as {}


def _content(config, dropped):
    """``config``'s fields as the trainer reads them (defaults filled; values exactly as JSON writes them) but
    ``dropped``, hashed. ValueError for what is no run config (a field missing or unknown)."""
    if not set(_FIELDS) - set(_DEFAULTS) <= config.keys() <= _FIELDS.keys():
        raise ValueError(f"not a release run config: fields {sorted(set(_FIELDS) ^ config.keys() - set(_DEFAULTS))}")
    values = {**_DEFAULTS, **config}
    values.update({key: values[key] or empty for key, empty in _EMPTY_AS.items()})
    kept = {key: value for key, value in values.items() if key not in dropped}
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()


def _identity(config, dropped):
    """`_content` of ``config`` but ``dropped``; a premise run's, what its reading is evidence about alone (as
    `premises.evidence` matches records: `premises.read_as` on the release's GPUs, its data, its traced sizes, batch
    and split, `premises.builds`), so the runs of a grid or a scan reading alike are one."""
    content = _content(config, dropped)
    if config["stage"] != PREMISE:
        return content
    cfg = RunConfig(**{**config, "name": PREMISE})    # named by this
    world = cfg.nodes * cfg.ranks_per_node
    read = {"read": premises.read_as(cfg, "cuda", world), "data_identity": config.get("data_identity", ""),
            "built": {axis: config[axis] for axis in config["trace_axes"]},
            "split": (cfg.batch_seqs, world, cfg.micro_seqs)}
    kept = {key: value for key, value in read.items() if key not in dropped}
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()


def run_name(config):
    """A run's name and directory: its stage and the hash of its whole content (all but its name and recipe stamp, the
    data's identity and the topology included; a premise run's evidence, `_identity`), so a completed run, its
    checkpoint and its resume are bound to exactly this config."""
    return f"{config['stage']}-{_identity(config, ('name', 'recipe'))}"


def recipe_id(config):
    """The canonical id of ``config``'s evidence: `_identity` but `EXECUTION` and `VERIFIED`; readers take runs by
    it."""
    return _identity(config, EXECUTION + VERIFIED)


POINT = ("log2_lr", "seed")    # a curve's points differ in these alone


def point_id(config):
    """``config``'s recipe as (its curve's recipe: `recipe_id` less `POINT`, its log2 lr, its seed): equal for two
    configs exactly when their recipes are, and a curve's points share the first part."""
    return _content(config, EXECUTION + VERIFIED + POINT), config["log2_lr"], config["seed"]


_ROW_RECIPES = {}    # id(row config) -> (the config, (its recipe id, its point id)): rows are read many times


def _row_ids(row):
    config = row.get("config") or {}
    held, found = _ROW_RECIPES.get(id(config), (None, None))
    if held is not config:
        if len(_ROW_RECIPES) > 100_000:
            _ROW_RECIPES.clear()
        try:
            valid = all(row.get(key) == config.get(key) for key in POINT)
            found = (recipe_id(config), point_id(config)) if valid else (object(), object())
        except ValueError:
            found = (object(), object())
        _ROW_RECIPES[id(config)] = (config, found)
    return found


def row_recipe(row):
    """`recipe_id` of a result row's embedded config; for a row that is no release run (no valid config, or a top-level
    lr or seed other than its config's) an id equal to no other."""
    return _row_ids(row)[0]


def registered(rows, configs):
    """The rows whose recipe is one of ``configs``' (the only way a reader takes evidence)."""
    ids = {recipe_id(config) for config in configs}
    return [row for row in rows if row_recipe(row) in ids]


def current(rows, root):
    """The rows of runs on the data under ``root`` as it is now (`data.manifest_identity`): a rebuilt shard set leaves
    the runs on the old one out of every decision."""
    identities = {}
    kept = []
    for row in rows:
        directory = (row.get("config") or {}).get("data_dir", "data")
        if directory not in identities:
            identities[directory] = manifest_identity(Path(root) / directory)
        if (row.get("config") or {}).get("data_identity", "") == identities[directory]:
            kept.append(row)
    return kept


@cache
def _grid_templates(stage, protocol):
    """Every variant's registered grid configs of ``stage``'s W / L / D / P curves (``protocol`` keys the cache)."""
    return [c for variant in PROTOCOL["variants"] for c in phase_configs(variant, stage, "grid", [])]


def curve_runs(rows, stage, arch, arm, points, **coordinates):
    """The rows of ``arch``'s ``arm``'s registered ``stage`` curve at ``coordinates`` (width, depth, duration_factor), in
    any variant, at the registered ``points`` {(log2 lr, seed)} only: each a grid config's recipe at that lr and seed
    (`point_id`)."""
    curves = {point_id(c)[0] for c in _grid_templates(stage, json.dumps(PROTOCOL, sort_keys=True, default=repr))
              if c["arch"] == arch and c["arm"] == arm and all(c[k] == v for k, v in coordinates.items())}
    wanted = {(curve, float(lr), seed) for curve in curves for lr, seed in points}
    index = _by_curve(rows)
    return [row for curve in curves for point, row in index.get(curve, ()) if point in wanted]


_INDEXES = {}    # id(run list) -> (the list, its length, {curve recipe: [(point, row)]}): readers query one list often


def _by_curve(rows):
    held = _INDEXES.get(id(rows))
    if held is None or held[0] is not rows or held[1] != len(rows):
        index = {}
        for row in rows:
            if isinstance(point := _point(row), tuple):
                index.setdefault(point[0], []).append((point, row))
        if len(_INDEXES) > 64:
            _INDEXES.clear()
        held = _INDEXES[id(rows)] = (rows, len(rows), index)
    return held[2]


def _point(row):
    """A row's `point_id`, its lr as a float (the points' lrs are numbers, not JSON spellings); no release run: unique."""
    found = _row_ids(row)[1]
    return (found[0], float(found[1]), found[2]) if isinstance(found, tuple) else found


def seed_one(rows, stage, arch, arm, **coordinates):
    """(the curve's registered seed-1 lrs, its terminal seed-1 runs there): the grid, and once every grid point is
    terminal (and not all diverged) its extension."""
    lrs = stage_grid(stage, arch, arm)
    first = [r for r in curve_runs(rows, stage, arch, arm, {(lr, 1) for lr in lrs}, **coordinates) if analyze.terminal(r)]
    if {r["log2_lr"] for r in first} == set(lrs):
        try:
            extension = extension_lrs(stage, arch, arm, first)
        except ValueError:    # every grid point diverged: no extension
            extension = []
        lrs = [*lrs, *extension]
        first += [r for r in curve_runs(rows, stage, arch, arm, {(lr, 1) for lr in extension}, **coordinates)
                  if analyze.terminal(r)]
    return lrs, first


def follow_points(rows, stage, arch, arm, **coordinates):
    """The (log2 lr, seed) points the seeds phase registers on a curve, from its seed-1 runs once every registered seed-1
    point (grid and extension) is terminal (ValueError before): gate 2.1's arms seed 1's finite block (and the carried
    lr at the Engine's target widths) at look 0's seeds, the others seed 1's best ± ½ at seeds 2 and 3."""
    lrs, first = seed_one(rows, stage, arch, arm, **coordinates)
    if {r["log2_lr"] for r in first} != set(lrs):
        raise ValueError(f"{stage} {arch} {arm} {coordinates}: seed 1's registered points are not all terminal")
    first.sort(key=analyze.log2_lr)
    if stage == "W" and arm in W_COMPARED_ARMS:
        chosen = finite_block([r["log2_lr"] for r in first], [analyze.measured_loss(r) for r in first])
        if arm == "engine" and coordinates["width"] in analyze.target_widths(arch):
            chosen = sorted({*chosen, analyze.carried_lr(rows, arch)})
        return {(lr, seed) for lr in chosen for seed in verdicts.drift_seeds(0)}
    optimum = analyze.best_lr(first)
    return {(lr, seed) for lr in (optimum - 0.5, optimum, optimum + 0.5) for seed in PROTOCOL["seeds"][1:]}


def look_points(walks, rows, stage, arch, arm, look, **coordinates):
    """The (log2 lr, seed) points a curve's ``look`` registers (ValueError while seed 1 cannot derive them): look 0 the
    seeds phase's (`follow_points`); a later one gate 2.1's new seeds on the Engine's W block once its walk (cached in
    ``walks``) reaches it, or κ's at P's Engine anchor once its walk does; none on any other curve."""
    if look == 0:
        return follow_points(rows, stage, arch, arm, **coordinates)
    if (stage, arm) == ("W", "engine"):
        block = {lr for lr, _ in follow_points(rows, stage, arch, arm, **coordinates)}
        return {(lr, seed) for lr in block for seed in w_look_seeds(walks, rows, arch, look)}
    if (stage, arm) == ("P", "engine"):
        walked = analyze.kappa_walk(rows, arch)
        lrs = analyze.anchor(rows, arch, "engine")[0] if max(walked.due or 0, walked.last) >= look else []
        return {(lr, seed) for lr in lrs for seed in kappa_seeds(look)}
    return set()


def registered_points(rows, stage, arch, arm, **coordinates):
    """Every follow-up point a curve registers at the looks reached so far (`look_points`; ValueError while look 0's
    are undetermined). A later look that cannot derive its points adds none (its own phase fails with the reason, e.g.
    κ without an anchor), so the curve is judged on the points it has."""
    walks = {}
    points = look_points(walks, rows, stage, arch, arm, 0, **coordinates)
    looks = {"W": len(verdicts.DRIFT_LOOKS), "P": len(verdicts.LOOKS) + 1}.get(stage, 1)    # gate 2.1's, κ's
    for look in range(1, looks):
        try:
            points |= look_points(walks, rows, stage, arch, arm, look, **coordinates)
        except ValueError:
            continue
    return points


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
    """The W SP optima's linear fit of log2 lr* vs log2 non-embedding params, at ``target_params``: every W width's
    registered SP curve at its registered points only (`seed_one`, `registered_points`), each with exactly one terminal
    run (ValueError otherwise)."""
    points = []
    for width in PROTOCOL["widths"]:
        try:
            follow = registered_points(rows, "W", arch, "sp", width=width)
        except ValueError as error:
            raise ValueError(f"{arch} W SP curve at width {width}: {error}") from error
        terminal = [r for r in curve_runs(rows, "W", arch, "sp", follow, width=width) if analyze.terminal(r)]
        if {(r["log2_lr"], r["seed"]) for r in terminal} != follow:
            raise ValueError(f"{arch} W SP curve at width {width}: a registered follow-up point has no terminal run")
        values = seed_one(rows, "W", arch, "sp", width=width)[1] + terminal
        held = [(r["log2_lr"], r["seed"]) for r in values]
        if len(held) != len(set(held)):
            raise ValueError(f"{arch} W SP curve at width {width}: a registered point has two terminal runs")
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
    import numpy as np

    slope, intercept = np.polyfit(*zip(*points), 1)
    return round(2 * (slope * math.log2(target_params) + intercept)) / 2


def shared(build):
    """``build(variant)``'s configs over every variant: a stage they share (P, D, X) registers the same recipes in each."""
    return [config for variant in PROTOCOL["variants"] for config in build(variant)]


def _fits(rows, arch):
    """``arch``'s fitted multiplier of every tuned role (ValueError while a scan is incomplete)."""
    fits = fitted_role_lrs(rows, arch)
    if len(fits) != len(TUNED_ROLES):
        raise ValueError(f"missing {arch} role scans")
    return fits


def role_scan_configs(variant, rows, arch, role, fixed):
    """The registered seed-1 runs of ``arch``'s scan of ``role``: at P's lr, the earlier roles at their fits ``fixed``,
    ``role`` at each of `ROLE_OCTAVES`."""
    base = base_config(variant, "X", arch, "engine", *PROTOCOL["proxy"][arch], proxy_lr(rows, arch), 1)
    return [{**base, "role_lr": {**fixed, role: 2**octave}, "scan_role": role} for octave in ROLE_OCTAVES]


def fitted_role_lrs(rows, arch):
    """Each role's fitted multiplier, in `TUNED_ROLES` order, up to the first scan without a terminal run at every
    registered point (`role_scan_configs` at the earlier fits)."""
    role_lrs = {}
    for role in TUNED_ROLES:
        scan = shared(lambda variant: role_scan_configs(variant, rows, arch, role, role_lrs))
        by_multiplier = {}
        for row in filter(analyze.terminal, registered(rows, scan)):
            by_multiplier.setdefault(row["role_lr"][role], []).append(analyze.measured_loss(row))
        if len(by_multiplier) < len(ROLE_OCTAVES):
            break
        xs = sorted(math.log2(value) for value in by_multiplier)
        ys = [sum(by_multiplier[2**x]) / len(by_multiplier[2**x]) for x in xs]
        best = xs[analyze.finite_min(ys, f"{arch} {role} role scan")]
        role_lrs[role] = 2 ** (round(2 * best) / 2)
    return role_lrs


def proxy_lr(rows, arch, arm="engine"):
    """The best lr of P's registered seed-1 curve (`seed_one`), once every registered seed-1 point is terminal."""
    lrs, first = seed_one(rows, "P", arch, arm)
    if {r["log2_lr"] for r in first} != set(lrs):
        raise ValueError(f"missing {arch} {arm} proxy results: P's registered seed-1 points are not all in")
    return analyze.best_lr(first)


def derivable(build):
    """``build()``'s configs, or [] while its upstream evidence leaves them undetermined."""
    try:
        return build()
    except ValueError:
        return []


def exploratory_points(rows):
    """DeepSeek's exploratory comparisons at P's lr and the current role fits, from registered runs only: {source:
    its terminal runs}, the retuned source's at its complete seed-1 grid's best point ([] when it all diverged); None
    for a source whose runs are not registered yet."""
    def phase(name):
        return [c for c in shared(lambda variant: derivable(lambda: phase_configs(variant, "X", name, rows)))
                if c["arch"] == "deepseek"]

    final, transfer = phase("xfinal"), phase("xtransfer")
    points = {"own": registered(rows, final) or None,
              "llama-zero": registered(rows, [c for c in transfer if c["transfer_source"] == "llama-zero"]) or None}
    grid = [c for c in transfer if c["transfer_source"] == "llama-retuned"]
    first = [row for row in registered(rows, grid) if analyze.terminal(row)]
    if not grid or {row["log2_lr"] for row in first} != {c["log2_lr"] for c in grid}:
        points["llama-retuned"] = None
    else:
        best = analyze.best_point(first)
        points["llama-retuned"] = best and [*best, *registered(rows, phase("xtransfer-seeds"))]
    return {source: runs and [row for row in runs if analyze.terminal(row)] for source, runs in points.items()}


def qualifying_transfers(rows):
    """Exploratory step 5: the best-point runs of (b) and (c) (`exploratory_points`) that are not worse than (a) by
    DeepSeek's Δ in val loss (val selects every constant), paired by seed at DeepSeek's seed count."""
    deepseek = [c for c in shared(lambda v: registered_configs(v, "X", rows)) if c["arch"] == "deepseek"]
    if not registered(rows, deepseek):
        return []    # Δ and n are asked of P once registered exploratory runs exist (undetermined: ValueError)
    design = analyze.arch_design(rows, "deepseek")
    points = exploratory_points(rows)
    if points["own"] is None:
        return []
    seeds = exploratory_seeds(design["seeds"])
    own = analyze.compared_seeds(analyze.seed_losses(points["own"]), seeds)
    if own is None:
        return []
    qualifying = []
    for source in ("llama-zero", "llama-retuned"):
        point = points[source] or []
        losses = analyze.compared_seeds(analyze.seed_losses([row for row in point if row["seed"] != 1]), seeds)
        if losses is not None and verdicts.non_inferior(losses, own, design["delta"]):
            qualifying.append(point)
    return qualifying


REGISTERED_PHASES = {"T": ("target", "target-seeds"), "XT": ("xtarget",), "X": ("xfinal", "xtransfer", "xtransfer-seeds")}


def registered_configs(variant, stage, rows):
    """The T / X / XT configs ``variant`` registers now from the upstream evidence in ``rows``: its phases' configs,
    each once derivable (T's per architecture), and X's role scans up to the due one at the current fits."""
    split = [(arch,) for arch in ARCHS] if stage == "T" else [ARCHS]    # T's architectures derive apart
    configs = [c for phase in REGISTERED_PHASES[stage] for archs in split
               for c in derivable(lambda: phase_configs(variant, stage, phase, rows, archs))]
    for arch in ARCHS if stage == "X" else ():
        try:
            fits = fitted_role_lrs(rows, arch)
        except ValueError:    # P's lr not known yet
            continue
        for index, role in enumerate(TUNED_ROLES[:len(fits) + 1]):
            configs += role_scan_configs(variant, rows, arch, role, dict(list(fits.items())[:index]))
    return configs


CURVE_PHASES = ("grid", "extend", "seeds", *(f"w-seeds-{look}" for look in range(1, len(verdicts.DRIFT_LOOKS))),
                *(f"kappa-seeds-{look}" for look in range(1, len(verdicts.LOOKS) + 1)))    # a W / L / D / P curve's


def registered_runs(rows, variant):
    """The rows of every run ``variant`` registers now: its W / L / D / P curves' phases, T, X, XT and the parity run
    (each once derivable); the diagnostic tables and plots read these only."""
    configs = [c for stage in ("W", "L", "D", "P") for phase in CURVE_PHASES
               for c in derivable(lambda: phase_configs(variant, stage, phase, rows))]
    configs += [c for stage in REGISTERED_PHASES for c in registered_configs(variant, stage, rows)]
    if PROTOCOL["variants"][variant]["parity"]:
        configs.append(parity_config(variant))
    return registered(rows, configs)


def compared_val_mean(point):
    """A transfer point's mean val loss over seeds 2.. (seed 1 chose a retuned point)."""
    losses = [analyze.measured_loss(row) for row in point if row["seed"] != 1]
    return sum(losses) / len(losses)


def seed_designs(variant, results):
    """`analyze.arch_design` per architecture, from the variant's P runs (ValueError when one is undetermined)."""
    rows = [row for row in current(_results(results), Path(results).parent) if in_variant(variant, row)]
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
        reference={**c["reference"], "batch_seqs": 512, "tokens": 10_000_000_000},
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


PHASES = ("tiny", "gpuresume", "grid", "extend", "seeds", *(f"w-seeds-{look}" for look in range(1, len(verdicts.DRIFT_LOOKS))),
          *(f"kappa-seeds-{look}" for look in range(1, len(verdicts.LOOKS) + 1)), "target", "target-seeds", "parity",
          "requeue", "smoke", "bench", "xroles", "xfinal", "xtransfer", "xtransfer-seeds", "xtarget",
          "premises")    # `generate`'s


def generate(variant, stage, phase, results):
    """The configs ``phase`` registers now (`phase_configs` of ``variant``'s current runs in ``results``, `at_root`),
    calibrated from the release root ``results`` lives in (`calibration`), stamped with their data's identity and recipe,
    and named by their content (`run_name`)."""
    root = Path(results).parent
    rows = [row for row in current(_results(results), root) if in_variant(variant, row)]
    configs = (premise_configs(root, variant, stage, rows) if phase == "premises"
               else calibrated(root, at_root(root, variant, phase, phase_configs(variant, stage, phase, rows))))
    if phase == "xtransfer-seeds" and not configs:    # the source does not qualify, as in xtarget
        print("xtransfer-seeds: no runs, the retuned grid diverged at every point", file=sys.stderr)
    configs = [stamped(c, root) for c in configs]
    if len({c["name"] for c in configs}) != len(configs):
        raise ValueError(f"duplicate run in {phase}")
    return configs


def calibrated(root, configs):
    """``configs`` at the micro-batches stage 1b calibrated under the release ``root`` (`calibration`; absent: the
    estimates, which no launch takes), a `CALIBRATED_STAGES` run's."""
    if not any(c["stage"] in CALIBRATED_STAGES for c in configs):
        return configs
    calibration_path, shapes = calibration(root)
    if shapes is None and calibration_path.exists():
        raise ValueError(f"{calibration_path} is stale (its benchmark runs changed): rerun collect --stage 1b")
    if shapes is None:
        return configs
    found = []
    for c in configs:
        if c["stage"] in CALIBRATED_STAGES:
            if (key := shape_key(c)) not in shapes:
                raise ValueError(f"{calibration_path} lacks shape {key} required by {c['stage']} "
                                 f"{c['arch']} d{c['width']} L{c['depth']}")
            c = {**c, "micro_seqs": shapes[key]}
        found.append(c)
    return found


def trained_configs(root, variant, stage, rows):
    """The runs ``stage`` registers now as they train under the release ``root``: a diagnostic stage's as its phases
    list them (`diagnostic_phase`: shrunk at a dry root), any other's calibrated (`calibrated`)."""
    if stage in DIAGNOSTIC_PHASES:
        return [c for phase in DIAGNOSTIC_PHASES[stage] for c in diagnostic_phase(root, phase)]
    return calibrated(root, stage_configs(variant, stage, rows))


def premise_configs(root, variant, stage, rows):
    """The premise runs (`premise_runs`) of the runs ``stage`` trains (`trained_configs`), one per evidence: the first
    run reading it."""
    named = {}
    for run in (run for config in trained_configs(root, variant, stage, rows) for run in premise_runs(config)):
        named.setdefault(run_name(run), run)
    return list(named.values())


def stamped(config, root):
    """``config`` as it is listed and trained: defaults the generator owns, its data's identity under ``root``, its
    recipe and its content name (`run_name`)."""
    config = {"stop_at_step": None, "role_lr": {}, **config}
    config["data_identity"] = manifest_identity(Path(root) / config["data_dir"])
    config["recipe"] = recipe_id(config)
    config["name"] = run_name(config)
    return config


def phase_configs(variant, stage, phase, rows, archs=ARCHS):
    """The raw configs ``phase`` of ``stage`` registers given the runs ``rows`` (``variant``'s): every reader's
    registered recipes come from here. The target phases derive ``archs``' only (each architecture's on its own)."""
    arms = stage_arms(stage)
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
                            ranks_per_node=1,    # stage1a.sh packs one single-process trainer per GPU
                            head_dim=32,
                            micro_seqs=4,
                            trace_axes={
                                "width": [128, 256],
                                "depth": [1, 2],
                                **({"experts": [4, 8]} if arch == "deepseek" else {}),
                            },
                        )
                        config["reference"] = {**trace_base(config), "batch_seqs": 64, "tokens": 2000 * 64 * 1024}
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
                        ranks_per_node=1,    # stage1a.sh packs one single-process trainer per GPU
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
    elif phase in ("extend", "seeds") or phase.startswith("w-seeds-"):    # w-seeds-k: gate 2.1's look k, once reached
        walks = {}
        for template in phase_configs(variant, stage, "grid", rows):
            if template["log2_lr"] != stage_grid(stage, template["arch"], template["arm"])[0]:
                continue    # one per curve
            arch, arm = template["arch"], template["arm"]
            coordinates = {key: template[key] for key in ("width", "depth", "duration_factor")}
            grid = stage_grid(stage, arch, arm)
            first = [r for r in seed_one(rows, stage, arch, arm, **coordinates)[1] if r["log2_lr"] in grid]
            if not first:    # nothing of this curve has run
                continue
            if phase == "extend":    # decided by the grid alone: at most one extension, whatever it finds
                if {r["log2_lr"] for r in first} != set(grid):
                    raise ValueError(f"{stage} {arch} {arm} {coordinates}: seed 1's grid is not all terminal")
                points = {(lr, 1) for lr in extension_lrs(stage, arch, arm, first)}    # every point diverged: raises
            elif phase == "seeds":
                points = look_points(walks, rows, stage, arch, arm, 0, **coordinates)
            elif stage == "W":    # a W look: no other stage's curve
                points = look_points(walks, rows, stage, arch, arm, int(phase.removeprefix("w-seeds-")), **coordinates)
            else:
                continue
            configs += [{**template, "log2_lr": lr, "seed": seed, "name": ""} for lr, seed in sorted(points)]
    elif phase.startswith("kappa-seeds-"):    # P's Engine arm: look k's seeds at the seed-1 anchor, once k is reached
        look = int(phase.removeprefix("kappa-seeds-"))
        for arch in ("llama", "deepseek") if stage == "P" else ():
            for lr, seed in sorted(look_points({}, rows, "P", arch, "engine", look)):
                configs.append(base_config(variant, "P", arch, "engine", *PROTOCOL["proxy"][arch], lr, seed))
    elif phase == "target":
        for arch in archs:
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
        for arch in archs:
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
        c.update(ckpt_minutes=5)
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
                            nodes=1,
                            ranks_per_node=1,    # one trainer process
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
                        )
                        c["reference"] = {**trace_base(c), "batch_seqs": 8, "tokens": 60 * 8 * 128}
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
                                        reference={**c["reference"], "batch_seqs": c["batch_seqs"],
                                                   "tokens": 60 * c["batch_seqs"] * c["seq"]},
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
            fixed = fitted_role_lrs(rows, arch)
            if len(fixed) < len(TUNED_ROLES):
                configs += role_scan_configs(variant, rows, arch, TUNED_ROLES[len(fixed)], fixed)
    elif phase == "xfinal":
        for arch in ("llama", "deepseek"):
            seeds = exploratory_seeds(analyze.arch_seed_count(rows, "deepseek")) if arch == "deepseek" else PROTOCOL["seeds"]
            base = base_config(variant, "X", arch, "engine", *PROTOCOL["proxy"][arch], proxy_lr(rows, arch), 1)
            configs += [{**base, "seed": seed, "role_lr": _fits(rows, arch), "transfer_source": "own"} for seed in seeds]
    elif phase == "xtransfer":
        count = analyze.arch_seed_count(rows, "deepseek")
        center = proxy_lr(rows, "llama")
        base = base_config(variant, "X", "deepseek", "engine", *PROTOCOL["proxy"]["deepseek"], center, 1)
        base.update(role_lr={**_fits(rows, "llama"), "other": 1.0})
        configs += [{**base, "seed": seed, "transfer_source": "llama-zero"} for seed in exploratory_seeds(count)]
        configs += [{**base, "log2_lr": lr, "transfer_source": "llama-retuned"}
                    for lr in half_grid(center, XTRANSFER_POINTS)]
    elif phase == "xtransfer-seeds":
        grid = [c for c in phase_configs(variant, "X", "xtransfer", rows) if c["transfer_source"] == "llama-retuned"]
        first = [row for row in registered(rows, grid) if analyze.terminal(row)]
        if {row["log2_lr"] for row in first} != {c["log2_lr"] for c in grid}:
            raise ValueError("the retuned transfer's registered seed-1 grid is incomplete")
        point = analyze.best_point(first)
        best = {**grid[0], "log2_lr": point[0]["log2_lr"]} if point else None
        configs += [{**best, "seed": seed} for seed in exploratory_seeds(analyze.arch_seed_count(rows, "deepseek"))
                    if point]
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
    return configs


def stage_configs(variant, stage, rows):
    """Every config ``stage`` registers now: a diagnostic stage's phases' (`diagnostic_phase`'s, unstamped), T / X /
    XT's (`registered_configs`), a W / L / D / P curve's phases' (each once derivable)."""
    if stage == "bench":
        return [c for v in BENCH_VARIANTS for c in phase_configs(v, "1b", "bench", [])]
    if stage in DIAGNOSTIC_PHASES:
        return [c for phase in DIAGNOSTIC_PHASES[stage] for c in phase_configs("small", "smoke", phase, [])]
    if stage in REGISTERED_PHASES:
        return registered_configs(variant, stage, rows)
    return [c for phase in CURVE_PHASES for c in derivable(lambda: phase_configs(variant, stage, phase, rows))]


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
    authorize = gates.authorizer(root)
    lists = []    # each stage's (directory, [(file, config, the config its file keeps)]), all checked before any write
    for stage in a.stage:
        configs = generate(a.variant, stage, a.phase, root / "runs")
        if refusal := next(filter(None, map(authorize, configs)), None):
            sys.exit(f"no {stage} {a.phase} task list: {refusal}")
        out = root / "configs" / a.variant / stage
        runs = []
        for c in configs:
            calibrated = shapes is not None and c["stage"] in CALIBRATED_STAGES
            print(f"{c['name']}: micro_seqs={c['micro_seqs']} ({calibration_path if calibrated else 'estimate'})")
            path = out / f"{c['name']}.json"
            try:    # a premise run's file: whichever run reading its evidence came first
                kept = json.loads(path.read_text()) if path.exists() else c
                same = kept == c or kept["name"] == run_name(kept) == c["name"] and kept["recipe"] == recipe_id(kept)
            except (ValueError, KeyError, TypeError):
                same = False
            if not same:
                raise RuntimeError(f"refusing to overwrite different config: {path}")
            if kept != c and (refusal := authorize(kept)):    # the file the task list runs, not ``c``
                sys.exit(f"no {stage} {a.phase} task list: {path}: {refusal}")
            runs.append((path, c, kept))
        lists.append((stage, out, runs))
    for stage, out, runs in lists:
        out.mkdir(parents=True, exist_ok=True)
        groups = {}
        for path, c, kept in runs:
            if not path.exists():
                path.write_text(json.dumps(c, indent=2) + "\n")
            groups.setdefault(kept["nodes"], []).append(str(path.resolve()))
        for nodes, paths in groups.items():
            (out.parent / f"{stage}-{a.phase}-n{nodes}.list").write_text(
                "\n".join(paths) + "\n"
            )
        print(f"wrote {len(runs)} runs")


if __name__ == "__main__":
    main()
