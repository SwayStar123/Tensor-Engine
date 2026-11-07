"""CPU lr transfer on HDiT along four independent axes, as pre-registered in hdit_transfer_preregistration.md.

    python -m experiments.hdit_transfer run --data <cifar-10-batches-py> --out results/hdit_transfer
    python -m experiments.hdit_transfer analyze --out results/hdit_transfer
    python -m experiments.hdit_transfer plot --out results/hdit_transfer
    python -m experiments.hdit_transfer engine --out results/hdit_transfer

The engine arm uses only the public API (`trace`, `derive`, `parameterize`, `Traced.init_`, `apply_multipliers`,
`param_groups`). The schedule is a pure function of the run files, so a sweep resumes and the analysis recomputes every
grid centre. The grid, fit, slope, gate and claim logic is `hf_transfer`'s; the verdicts are `verdicts`'s.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.hdit_diffusion import (BASES, CIFAR_FILES, Images, build_hdit, eval_batch, hdit_engine,
                                        load_cifar, loss_fn, step_batch, trace_hdit)
from experiments import verdicts
from experiments.hf_transfer import (BETAS, COLORS, DRIFT_COLUMNS, EPS, LOG2_STEP, MARKERS, SEEDS, TEST_SEED,
                                     VAL_SEED, WEIGHT_DECAY, Fit, arm_fits, arm_stats, check_adamw_executable, claim,
                                     claim_line, code_version, design_line, doublings, drift_cells, drive,
                                     engine_verdict, finite, fit_condition, fmt, gate, grid_centres, grid_index,
                                     interval_text, json_safe, losses, loss_row, lr_factor, mean, optimum_shift,
                                     ordinary_groups, paired_design, paired_line, plan, read_protocol, seed1_grid,
                                     seed_shift_line, seed_shifts, spawn_pool, transfer_indices, transfer_table,
                                     tree_hash, tuned_row, width_role, write_atomic)
from tensor_engine import format_table

AXES = tuple(BASES)                         # a condition is the tuple of these four values, in this order
WIDTH_AXES = (0, 1)                         # indices of the width axes in a condition
EVAL_CHUNK = 250
NOISY_PROXY_SD = 0.3                        # octaves: the engine's per-seed optimum SD at the proxy
REFERENCE_SECONDS = 53.0                    # the budget's proxy run (idle box, 300 steps, 5000 eval images)
MUP_DROP, TRANSFER_DROP = 1.10, 1.18        # load factors past which muP / baseline transfer points run seed 1 only
DEFAULT_OUT = "results/hdit_transfer"
RUN_GLOB = "o*_m*_do*_dm*_*.json"


class Sweep(NamedTuple):
    axes: tuple                             # axes grown together
    xs: tuple                               # coordinates: doublings of the grown axes from the proxy
    width: bool                             # width axes only: muP runs and gate 2.1 applies

    @property
    def arms(self) -> tuple:
        return ("sp", "mup", "engine") if self.width else ("sp", "engine")


WO, WM, LO, LM = AXES
SWEEPS = {
    "wo": Sweep((WO,), (-1, 0, 1, 2), True),
    "wm": Sweep((WM,), (-1, 0, 1, 2), True),
    "lo": Sweep((LO,), (0, 1, 2), False),
    "lm": Sweep((LM,), (0, 1, 2), False),
    "w": Sweep((WO, WM), (-1, 0, 1, 2), True),
    "l": Sweep((LO, LM), (0, 1, 2), False),
    "wo_lm": Sweep((WO, LM), (0, 1, 2), False),
    "wm_lo": Sweep((WM, LO), (0, 1, 2), False),
    "wm_lm": Sweep((WM, LM), (0, 1, 2), False),
}
# claim name -> its two points, each (table, arm)
CLAIMS = {"Engine vs tuned SP": (("transfer", "engine"), ("tuned", "sp")),
          "Engine vs SP transfer": (("transfer", "engine"), ("transfer", "sp")),   # reported only: no verdict reads it
          "Engine vs muP transfer": (("transfer", "engine"), ("transfer", "mup")),
          "Tuned engine vs tuned muP": (("tuned", "engine"), ("tuned", "mup"))}


@dataclass(frozen=True)
class Protocol:
    steps: int = 300
    batch: int = 32
    val_images: int = 2500
    test_images: int = 2500
    proxy: tuple = tuple(BASES.values())    # (width_outer, width_mid, depth_outer, depth_mid)
    centre: float = -9.0                    # log2 lr at the proxy
    radius: int = 3                         # grid points each side of the centre
    extend_by: int = 2
    max_extensions: int = 4
    max_shifts: int = 2
    sweeps: tuple = tuple(SWEEPS)
    device: str = "cpu"                     # data, model and optimizer state live here (batches are drawn on the CPU)
    matmul: str = "highest"                 # torch.set_float32_matmul_precision for the run ("high" = TF32 on GPU)
    # κ's sequential looks (`verdicts.walk`) and n seeds per claim point; else the fixed 3 seeds
    sequential: bool = False


@dataclass(frozen=True)
class Budget:
    load_factor: float | None               # median proxy seed-1 run seconds over REFERENCE_SECONDS; None: unused
    mup_seeds: tuple
    baseline_transfer_seeds: tuple          # seeds of SP and muP at the targets


class Point(NamedTuple):
    arm: str
    cond: tuple
    k: int                                  # log2 lr = k * LOG2_STEP
    seed: int


Runs = dict[tuple, dict]                    # (arm, *condition) -> {(k, seed): run record}


# ---------------------------------------------------------------- conditions, budget and schedule (pure)

def scaled(value: int, x: int) -> int:
    out = value * 2.0 ** x
    if out != int(out):
        raise ValueError(f"{value} doubled {x} times is not an integer")
    return int(out)


def coordinates(p: Protocol, sweep: str) -> dict[tuple, int]:
    """The sweep's conditions mapped to their coordinate x, outward from the proxy."""
    s = SWEEPS[sweep]
    conds = {tuple(scaled(v, x) if axis in s.axes else v for axis, v in zip(AXES, p.proxy)): x for x in s.xs}
    return dict(sorted(conds.items(), key=lambda cx: (abs(cx[1]), cx[0])))


def conditions(p: Protocol, sweep: str) -> list[tuple]:
    return list(coordinates(p, sweep))


def target(p: Protocol, sweep: str) -> tuple:
    """The sweep's farthest condition from the proxy."""
    return conditions(p, sweep)[-1]


def arm_seeds(b: Budget, arm: str) -> tuple:
    return b.mup_seeds if arm == "mup" else SEEDS


def transfer_seeds(b: Budget, arm: str) -> tuple:
    return SEEDS if arm == "engine" else b.baseline_transfer_seeds


def budget_for(load_factor: float) -> Budget:
    return Budget(load_factor, (1,) if load_factor > MUP_DROP else SEEDS,
                  (1,) if load_factor > TRANSFER_DROP else SEEDS)


def proxy_points(runs: Runs, p: Protocol) -> list[Point]:
    """Seed-1 points still missing from the proxy grids of SP and Engine (muP shares SP's), extensions included."""
    return [Point(arm, p.proxy, k, s) for arm in ("sp", "engine")
            for k, s in seed1_grid(losses(runs, arm, p.proxy), grid_index(p.centre), p)[2]]


def load_factor(runs: Runs, p: Protocol) -> float | None:
    """Median seconds of the non-diverged runs of the proxy's seed-1 grids over REFERENCE_SECONDS; None until
    those grids are complete."""
    seconds = []
    for arm in ("sp", "engine"):
        lo, hi, missing = seed1_grid(losses(runs, arm, p.proxy), grid_index(p.centre), p)
        if missing:
            return None
        records = (runs[(arm, *p.proxy)][(k, 1)] for k in range(lo, hi + 1))
        seconds += [r["seconds"] for r in records if not r["diverged"]]
    if not seconds:
        raise ValueError("every run of the proxy's seed-1 grids diverged: no load factor")
    return statistics.median(seconds) / REFERENCE_SECONDS


def centres(runs: Runs, p: Protocol, sweep: str, arm: str) -> tuple[dict[tuple, int | None], set[tuple]]:
    """`grid_centres` of one arm along a sweep; the condition's distance is |dx|."""
    xs = coordinates(p, sweep)
    return grid_centres(list(xs), lambda a, b: abs(xs[a] - xs[b]), p, lambda c: losses(runs, arm, c))


def sweep_points(runs: Runs, p: Protocol, b: Budget, sweep: str) -> list[Point]:
    """Points the schedule can run now, earlier conditions first; muP's proxy runs are SP's, never scheduled."""
    arms = SWEEPS[sweep].arms
    starts = {arm: centres(runs, p, sweep, arm)[0] for arm in arms}
    points = []
    for cond in conditions(p, sweep):
        for arm in arms:
            if starts[arm][cond] is not None and not (arm == "mup" and cond == p.proxy):
                missing, _ = plan(losses(runs, arm, cond), starts[arm][cond], p, arm_seeds(b, arm))
                points += [Point(arm, cond, k, s) for k, s in missing]
    return points


def sweep_fits(runs: Runs, p: Protocol, b: Budget, sweep: str) -> dict[str, list[Fit]]:
    """Each arm's fits, in `conditions` order; a condition with no centre (see `centres`) is undetermined."""
    out = {}
    for arm in SWEEPS[sweep].arms:
        starts, dead = centres(runs, p, sweep, arm)
        out[arm] = arm_fits(conditions(p, sweep), starts, dead, lambda c: losses(runs, arm, c), p, arm_seeds(b, arm))
    return out


def design(runs: Runs, p: Protocol) -> dict:
    """`hf_transfer.paired_design` from the shared proxy's Engine and SP runs."""
    return paired_design(losses(runs, "engine", p.proxy), losses(runs, "sp", p.proxy), grid_index(p.centre), p, p.sequential)


def look_points(runs: Runs, p: Protocol) -> list[Point]:
    """The Engine proxy points the next look of κ's bound needs (none unless sequential)."""
    return [Point("engine", p.proxy, k, s) for k, s in design(runs, p)["pending"]]


def claim_seeds(p: Protocol, b: Budget, d: dict, table: str, arm: str) -> tuple | None:
    """A claim point's seeds: sequential, 2..n+1 (the power rule; None while undetermined); else the budget's. A tuned
    point's best was chosen with seed 1's grid, so no claim point uses seed 1 there; sequentially none does at all, so
    the pairs are the same n seeds."""
    if p.sequential:
        return None if d["seeds"] is None else tuple(range(2, d["seeds"] + 2))
    return transfer_seeds(b, arm) if table == "transfer" else arm_seeds(b, arm)[1:]


def claim_indices(fits: dict[str, list[Fit]]) -> dict[str, dict[str, int | None]]:
    """Each claim table's grid index per arm at the target: the proxy's optimum and the target's seed-averaged best."""
    return {"transfer": transfer_indices(fits), "tuned": {arm: f[-1].best for arm, f in fits.items()}}


def transfer_points(runs: Runs, p: Protocol, b: Budget, sweep: str, d: dict) -> list[Point]:
    """Seeds of every claim's points at the sweep's target that have not run yet."""
    cond, arms = target(p, sweep), SWEEPS[sweep].arms
    ks = claim_indices(sweep_fits(runs, p, b, sweep))
    sides = dict.fromkeys(side for pair in CLAIMS.values() for side in pair if side[1] in arms)
    points = [Point(arm, cond, ks[table][arm], s) for table, arm in sides if ks[table][arm] is not None
              for s in claim_seeds(p, b, d, table, arm) or () if (ks[table][arm], s) not in runs.get((arm, *cond), {})]
    return list(dict.fromkeys(points))


# ---------------------------------------------------------------- engine

REPORT_SECTIONS = ("Traced axes (base values)", "Base init (the seeded trace's init std)", "Stated assumptions",
                   "Coupled entries", "Joint optimality unchecked", "Derived free factors", "Rules")


class Derived(NamedTuple):
    rules: dict
    factors: dict
    report: str                             # engine.txt: what the sweep rests on


class Setup(NamedTuple):
    traced: object                          # the seeded trace (identical in every process)
    factors: dict
    rules: dict


def engine_bases(p: Protocol) -> dict[str, int]:
    """Width axes trace at the proxy's widths, depth axes at 1 (the frontend traces one block per stack)."""
    return {axis: v if i in WIDTH_AXES else 1 for i, (axis, v) in enumerate(zip(AXES, p.proxy))}


@cache
def _trace(bases: tuple):
    return trace_hdit(dict(bases))


def trace_engine(p: Protocol):
    """The seeded trace, bit-identical across processes, so workers re-trace instead of unpickling one."""
    return _trace(tuple(engine_bases(p).items()))


def derive_engine(p: Protocol) -> Derived:
    """Derive once (about 90 s for four axes); refuses issues, undetermined rules and rules AdamW cannot execute."""
    traced, derivation, rules = hdit_engine(engine_bases(p))
    check_adamw_executable(rules)
    stated = "\n".join(f"- {item}" for item in derivation.stated)
    coupled = "\n".join(f"- {name}: {how}" for name, how in derivation.coupled.items()) or "-"
    unchecked = "\n".join(f"- {note}" for note in derivation.joint_optimality_unchecked) or "-"
    factors = "\n".join(f"- {name}: {factor}" for name, factor in derivation.factors.items()) or "-"
    init = "\n".join(f"- {name}: {kind} {value!r}" for name, (kind, value) in traced.base_init.items())
    axes = ", ".join(f"{axis} {value}" for axis, value in traced.bases.items())
    bodies = (axes, init, stated, coupled, unchecked, factors, format_table(rules))
    report = "\n\n".join(f"{header}\n{body}" for header, body in zip(REPORT_SECTIONS, bodies)) + "\n"
    return Derived(rules, derivation.factors, report)


def report_sections(report: str) -> dict[str, str]:
    """The sections of an engine.txt by the headers `derive_engine` writes."""
    sections: dict[str, list[str]] = {}
    for line in report.splitlines():
        if line in REPORT_SECTIONS:
            current = sections.setdefault(line, [])
        elif sections:
            current.append(line)
    return {header: "\n".join(lines).strip("\n") for header, lines in sections.items()}


def compare_reports(pinned: str, current: str) -> dict[str, str]:
    """Per section, "identical" or the unified diff from the pinned report to the current one."""
    old, new = report_sections(pinned), report_sections(current)
    result = {}
    for header in REPORT_SECTIONS:
        before, after = old.get(header, ""), new.get(header, "")
        diff = difflib.unified_diff(before.splitlines(), after.splitlines(), "pinned", "current", lineterm="")
        result[header] = "\n".join(diff) or "identical"
    return result


def engine_check(out) -> str:
    """Derive the engine at the current tree for the protocol in `out` and compare it with the directory's
    engine.txt section by section, with the tree hashes of the pinned runs and of this tree."""
    out = Path(out)
    p = read_protocol(out, Protocol)
    pinned_trees = sorted({r["code"]["tree"] for rs in load_runs(out, p).values() for r in rs.values()})
    lines = [f"pinned tensor_engine tree: {', '.join(pinned_trees) or 'no runs'}",
             f"current tensor_engine tree: {tree_hash()}"]
    for header, outcome in compare_reports((out / "engine.txt").read_text(), derive_engine(p).report).items():
        lines.append(f"\n{header}: {outcome}")
    return "\n".join(lines)


def engine_groups(p: Protocol, setup: Setup, net: nn.Module, cond: tuple, lr: float) -> list[dict]:
    """The rules' init and multipliers (on the CPU), then `net` moved to `p.device` and its AdamW groups at `cond`;
    1-D tensors do not decay (the matched policy)."""
    traced, factors, rules = setup
    scale = {axis: v for axis, v in zip(AXES, cond) if axis in traced.bases}
    untraced = [axis for axis, v, base in zip(AXES, cond, p.proxy) if axis not in traced.bases and v != base]
    if untraced:
        raise ValueError(f"the engine did not trace {untraced}, which differ from the proxy in {cond}")
    traced.init_(net, rules, scale)
    traced.apply_multipliers(net, rules, scale, factors=factors)
    net.to(p.device)
    groups = traced.param_groups(net, rules, scale, lr, base_eps=EPS, base_weight_decay=WEIGHT_DECAY, base_betas=BETAS)
    for group in groups:
        if group["params"][0].ndim < 2:
            group["weight_decay"] = 0.0
    return groups


# ---------------------------------------------------------------- SP and muP

def sp_init_(net: nn.Module) -> None:
    """Gaussian at `nn.Linear`'s default per-tensor std, sqrt(1/(3 fan_in)); zero inits and 1-D constants stay."""
    with torch.no_grad():
        for name, module in net.named_modules():
            for tensor_name, tensor in module.named_parameters(recurse=False):
                if tensor.ndim < 2 or not tensor.any():
                    continue
                if not isinstance(module, nn.Linear):
                    raise ValueError(f"{name}.{tensor_name}: SP init is defined for nn.Linear weights only")
                tensor.normal_(0.0, (3 * tensor.shape[1]) ** -0.5)


@cache
def width_roles(proxy: tuple, grown: tuple, depths: tuple) -> dict[str, tuple]:
    """Parameter name -> (role, base shape) from the (fan_out, fan_in) ratios between the proxy-width build and the
    build with the `grown` width axes doubled, at `depths` (never names), as `width_role` reads them (a tensor with no
    grown dim is input, held at SP)."""
    base = (*proxy[:2], *depths)
    wide = tuple(2 * v if i in grown else v for i, v in enumerate(base))
    wide_params = dict(build_hdit(*wide).named_parameters())
    return {name: (width_role(name, tuple(tensor.shape), tuple(wide_params[name].shape)), tuple(tensor.shape))
            for name, tensor in build_hdit(*base).named_parameters()}


def mup_groups(net: nn.Module, roles: dict, lr: float) -> list[dict]:
    """TP5 Table 3 in base-width form on top of SP's init: nonzero output tensors' std x n~^-1/2, Adam lr / n~ on
    hidden and output tensors, n~ = fan_in over its proxy value."""
    lr_scale = {}
    with torch.no_grad():
        for name, tensor in net.named_parameters():
            role, base_shape = roles[name]
            if role in ("hidden", "output"):
                ntilde = tensor.shape[1] / base_shape[1]
                if role == "output":
                    tensor.mul_(ntilde ** -0.5)
                lr_scale[name] = 1 / ntilde
    return ordinary_groups(net, lr, lr_scale)


def make_arm(p: Protocol, arm: str, cond: tuple, log2_lr: float, seed: int, setup: Setup | None):
    """Seeded network (on `p.device`) and AdamW of one arm; the seed controls the init, drawn on the CPU, and nothing
    else. The groups are built after the move, so they hold the device parameters."""
    lr = 2.0 ** log2_lr
    torch.manual_seed(seed)
    net = build_hdit(*cond)
    if arm == "engine":
        groups = engine_groups(p, setup, net, cond, lr)
    else:
        sp_init_(net)
        net.to(p.device)
        if arm == "sp":
            groups = ordinary_groups(net, lr, {})
        else:
            grown = tuple(i for i in WIDTH_AXES if cond[i] != p.proxy[i])
            groups = mup_groups(net, width_roles(p.proxy, grown, cond[2:]), lr)
    return net, torch.optim.AdamW(groups)


# ---------------------------------------------------------------- data, training

class Data(NamedTuple):
    images: Images
    val: list
    test: list


def eval_chunks(images: Images, split: str, seed: int, device: str) -> list:
    """Every image of the split with fixed noise, as ((noisy, c_noise), eps) chunks on `device`."""
    (noisy, c_noise), eps = eval_batch(images, split, len(getattr(images, split)), seed)
    return [((noisy[i:i + EVAL_CHUNK].to(device), c_noise[i:i + EVAL_CHUNK].to(device)),
             eps[i:i + EVAL_CHUNK].to(device)) for i in range(0, len(eps), EVAL_CHUNK)]


@cache
def load_data(root: str, val_images: int, test_images: int, device: str) -> Data:
    images = load_cifar(root, val_images, test_images)
    return Data(images, eval_chunks(images, "val", VAL_SEED, device), eval_chunks(images, "test", TEST_SEED, device))


@torch.no_grad()
def evaluate(net: nn.Module, chunks: list) -> float:
    return sum(float(loss_fn(net(*inputs), eps)) * len(eps) for inputs, eps in chunks) / sum(len(e) for _, e in chunks)


def train(p: Protocol, point: Point, root: str, rules: dict, factors: dict) -> dict:
    """One run: p.steps of the arm's AdamW, then val and test loss (None if non-finite).

    `diverged`: the training or val loss went non-finite; a non-finite test loss alone does not void val.
    """
    torch.set_float32_matmul_precision(p.matmul)
    data = load_data(root, p.val_images, p.test_images, p.device)
    start = time.time()
    setup = Setup(trace_engine(p), factors, rules) if point.arm == "engine" else None
    net, optimizer = make_arm(p, point.arm, point.cond, point.k * LOG2_STEP, point.seed, setup)
    peaks = [g["lr"] for g in optimizer.param_groups]
    val, test, blew_up = None, None, False
    for step in range(p.steps):
        for group, peak in zip(optimizer.param_groups, peaks):
            group["lr"] = peak * lr_factor(step, p.steps)
        (noisy, c_noise), eps = step_batch(data.images, point.seed, step, p.batch)
        loss = loss_fn(net(noisy.to(p.device), c_noise.to(p.device)), eps.to(p.device))
        if not torch.isfinite(loss):
            blew_up = True
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if not blew_up:
        val, test = finite(evaluate(net, data.val)), finite(evaluate(net, data.test))
    return {"arm": point.arm, "condition": list(point.cond), "log2_lr": point.k * LOG2_STEP, "seed": point.seed,
            "steps": p.steps, "val": val, "test": test, "diverged": blew_up or val is None,
            "seconds": time.time() - start, "code": {**code_version(), "tree": tree_hash()}}


# ---------------------------------------------------------------- execution

def run_path(out: Path, point: Point) -> Path:
    wo, wm, lo, lm = point.cond
    return out / "runs" / f"o{wo}_m{wm}_do{lo}_dm{lm}_{point.arm}_k{point.k}_s{point.seed}.json"


def run_key(point: Point) -> tuple:
    return (point.arm, *point.cond)


def execute_job(job) -> tuple:
    """One job on a worker; refuses to run if the worker's `tensor_engine` files are not the driver's (`tree`)."""
    p, root, rules, factors, out, point, tree = job
    if tree_hash() != tree:
        raise RuntimeError(f"worker's tensor_engine tree {tree_hash()} is not the driver's {tree}")
    record = train(p, point, root, rules, factors)
    write_atomic(run_path(Path(out), point), json.dumps(record))
    return point, record


def load_runs(out: Path, p: Protocol) -> Runs:
    """Every run file; muP's proxy entry is SP's (the same dict, so a point SP runs there is muP's too, and a muP
    with dropped seeds reads only its own seeds of it). A muP run file at the proxy is refused."""
    runs: Runs = {}
    for path in sorted((out / "runs").glob(RUN_GLOB)):
        r = json.loads(path.read_text())
        runs.setdefault((r["arm"], *r["condition"]), {})[(grid_index(r["log2_lr"]), r["seed"])] = r
    if ("mup", *p.proxy) in runs:
        raise ValueError(f"{out} holds muP runs at the proxy {p.proxy}, which are SP's")
    runs[("mup", *p.proxy)] = runs.setdefault(("sp", *p.proxy), {})
    return runs


def check_trees(runs: Runs, current: str | None = None) -> None:
    """Refuse runs of different `tensor_engine/` trees (and runs of a tree other than `current`)."""
    trees = {r["code"]["tree"] for rs in runs.values() for r in rs.values()} | ({current} if current else set())
    if len(trees) > 1:
        raise ValueError(f"runs of different tensor_engine trees: {sorted(trees)}")


def write_once(path: Path, text: str) -> None:
    """Write the file, or refuse if it exists with other content (an equal file is left alone: concurrent writers
    would race on the temporary)."""
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"{path} differs from this run's:\n{text}")
        return
    write_atomic(path, text)


def read_budget(out: Path) -> Budget:
    raw = json.loads((out / "budget.json").read_text())
    return Budget(raw["load_factor"], tuple(raw["mup_seeds"]), tuple(raw["baseline_transfer_seeds"]))


def write_budget(out: Path, runs: Runs, p: Protocol) -> Budget:
    """The budget rule's load factor and drops, written once before any non-proxy run."""
    factor = load_factor(runs, p)
    if factor is None:
        raise RuntimeError("the proxy's seed-1 grids are incomplete: no load factor")
    budget = budget_for(factor)
    write_once(out / "budget.json", json.dumps(asdict(budget), indent=1))
    return budget


PHASES = ("proxy", "sweeps", "looks", "transfer")


def phase_points(phase: str, runs: Runs, p: Protocol, b: Budget | None = None) -> list[Point]:
    """Points the schedule can run now in `phase` (after "proxy", `b` is the budget): the proxy's seed-1 grids, every
    sweep's schedule, κ's looks, then the claims' points; each phase is complete before the next."""
    if phase == "proxy":
        return proxy_points(runs, p)
    if phase == "looks":
        return look_points(runs, p)
    if phase == "sweeps":
        return list(dict.fromkeys(point for sweep in p.sweeps for point in sweep_points(runs, p, b, sweep)))
    d = design(runs, p)
    return list(dict.fromkeys(point for sweep in p.sweeps for point in transfer_points(runs, p, b, sweep, d)))


def execute(pool, p: Protocol, out, root, derived: Derived) -> None:
    """The proxy's seed-1 grids, the budget, every protocol sweep's schedule, κ's looks, then the claims' points, on
    `pool`; run files already in `out` are reused."""
    out = Path(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    write_once(out / "protocol.json", json.dumps(asdict(p), indent=1))
    write_once(out / "engine.txt", derived.report)
    runs = load_runs(out, p)
    tree = tree_hash()
    check_trees(runs, tree)
    job = lambda point: (p, str(root), derived.rules, derived.factors, str(out), point, tree)  # noqa: E731
    drive(pool, runs, lambda: phase_points("proxy", runs, p), execute_job, job, "proxy grid", run_key)
    budget = write_budget(out, runs, p)
    drive(pool, runs, lambda: phase_points("sweeps", runs, p, budget), execute_job, job, "sweeps", run_key)
    for sweep in p.sweeps:
        for arm in SWEEPS[sweep].arms:
            if dead := sorted(centres(runs, p, sweep, arm)[1]):
                print(f"{sweep} {arm}: no finite seed-1 loss to centre {dead}: undetermined, not run", flush=True)
        skipped = [arm for arm, k in transfer_indices(sweep_fits(runs, p, budget, sweep)).items() if k is None]
        if skipped:
            print(f"{sweep}: proxy optimum undetermined for {skipped}: no transfer runs for them", flush=True)
    drive(pool, runs, lambda: phase_points("looks", runs, p, budget), execute_job, job, "looks", run_key)
    if (why := design(runs, p)["why"]) is not None:
        print(f"paired claims: {why}", flush=True)
    drive(pool, runs, lambda: phase_points("transfer", runs, p, budget), execute_job, job, "transfer", run_key)


def run(p: Protocol, out, root, workers: int = 4) -> None:
    """Hash the engine files, derive the engine once, then `execute` on a spawn pool of single-threaded workers."""
    print(f"tensor_engine tree {tree_hash()}", flush=True)      # read once, before the derivation: the launch's hash
    derived = derive_engine(p)
    with spawn_pool(workers) as pool:
        execute(pool, p, out, root, derived)


# ---------------------------------------------------------------- analysis

def transfer_summary(runs: Runs, p: Protocol, b: Budget, sweep: str, fits: dict[str, list[Fit]], d: dict) -> dict:
    """Test loss at the target per arm: transferred (proxy-optimal grid point) and tuned (own seed-averaged best grid
    point) at the claims' seeds (`claim_seeds`), the optimum shifts and the paired claims at Δ between arms that ran."""
    cond = target(p, sweep)

    def row(table, arm, k, fit):
        seeds = claim_seeds(p, b, d, table, arm)
        return (loss_row(runs, arm, cond, k, seeds) if table == "transfer"
                else tuned_row(runs, arm, cond, fit, seeds)) if seeds else None

    transfer = {arm: row("transfer", arm, k, None) for arm, k in transfer_indices(fits).items()}
    tuned = {arm: row("tuned", arm, None, f[-1]) for arm, f in fits.items()}
    tables = {"transfer": transfer, "tuned": tuned}
    arms = SWEEPS[sweep].arms
    claims = {name: claim(tables[a][x], tables[c][y], d["delta"]) for name, ((a, x), (c, y)) in CLAIMS.items()
              if x in arms and y in arms}
    return {"target": list(cond), "transfer": transfer, "tuned": tuned,
            "shift": {arm: optimum_shift(f) for arm, f in fits.items()},
            "seed_shift": {arm: seed_shifts(f) for arm, f in fits.items()}, "claims": claims}


def proxy_spread(runs: Runs, p: Protocol, b: Budget) -> dict:
    """Per-arm optimum of each seed at the proxy and their sample SD (octaves); the proxy is noisy if the engine's
    SD exceeds NOISY_PROXY_SD, undetermined (None) if the engine has fewer than two seed optima."""
    arms = {arm: fit_condition(losses(runs, arm, p.proxy), grid_index(p.centre), p, arm_seeds(b, arm)).seed_optima
            for arm in dict.fromkeys(a for sweep in p.sweeps for a in SWEEPS[sweep].arms)}
    sd = {arm: float(np.std(found, ddof=1)) if len(found := [o for o in optima if o is not None]) > 1 else None
          for arm, optima in arms.items()}
    noisy = None if sd["engine"] is None else sd["engine"] > NOISY_PROXY_SD
    return {"seed_optima": arms, "sd": sd, "noisy_proxy": noisy}


def analyze_sweep(runs: Runs, p: Protocol, b: Budget, sweep: str, noisy_proxy: bool | None, d: dict) -> dict:
    xs = coordinates(p, sweep)
    axis = list(xs.values())
    s = SWEEPS[sweep]
    tau = verdicts.drift_tolerance(doublings(p.proxy, target(p, sweep), [AXES.index(axis) for axis in s.axes]))
    fits = sweep_fits(runs, p, b, sweep)
    arms = {arm: arm_stats(axis, f, tau) for arm, f in fits.items()}
    if s.width:                                # the slope without the below-proxy condition
        above = [i for i, x in enumerate(axis) if x >= 0]
        for arm, stats in arms.items():
            partial = arm_stats([axis[i] for i in above], [fits[arm][i] for i in above], tau)
            stats["above_proxy"] = {"slope": partial["slope"], "bounds": partial["bounds"]}
    informative = arms["sp"]["negative"]
    engine = engine_verdict(arms["engine"])
    label = (engine["failure"] or "pass") + (", uninformative" if engine["pass"] and not informative else "")
    out = {"conditions": [list(c) for c in xs], "x": axis, "arms": arms, "engine": engine, "informative": informative,
           "label": label, "noisy_proxy": noisy_proxy, "gate_2_1": gate("W", arms) if s.width else None,
           "complete": all(f.why != "incomplete" for arm_fits in fits.values() for f in arm_fits),
           **transfer_summary(runs, p, b, sweep, fits, d)}
    for stats in arms.values():
        stats["fits"] = [asdict(f) for f in stats["fits"]]
    return out


def overall(sweeps: dict) -> dict:
    """'Transfers along every axis and pair' iff all nine registered sweeps' engine verdicts pass; False as soon as a
    complete sweep fails, None while sweeps are open. A failure is shown drift or not shown fixed (``unshown``: the test
    lacked the power, not evidence of drift)."""
    complete = {name: s for name, s in sweeps.items() if s["complete"]}
    failing = [name for name, s in complete.items() if not s["engine"]["pass"]]
    transfers = False if failing else (True if len(complete) == len(SWEEPS) else None)
    return {"transfers_along_every_axis_and_pair": transfers, "failing": failing,
            "unshown": [name for name in failing if complete[name]["engine"]["failure"] == "unshown"],
            "uninformative_passes": [n for n, s in complete.items() if s["engine"]["pass"] and not s["informative"]],
            "incomplete": [name for name in SWEEPS if name not in complete]}


def analyze(out) -> dict:
    """Write summary.json from the run files in `out` and return it; refuses runs of different engine trees."""
    out = Path(out)
    p = read_protocol(out, Protocol)
    b = read_budget(out)
    runs = load_runs(out, p)
    check_trees(runs)
    spread = proxy_spread(runs, p, b)
    d = design(runs, p)
    sweeps = {sweep: analyze_sweep(runs, p, b, sweep, spread["noisy_proxy"], d) for sweep in p.sweeps}
    trees = sorted({r["code"]["tree"] for rs in runs.values() for r in rs.values()})
    summary = {"budget": asdict(b), "engine_tree": trees[0] if trees else None, "proxy": spread, "design": d,
               "sweeps": sweeps, "overall": overall(sweeps)}
    safe = json_safe(summary)
    write_atomic(out / "summary.json", json.dumps(safe, indent=1))
    return safe


def short(cond, grown: tuple) -> str:
    return "/".join(str(cond[AXES.index(axis)]) for axis in grown)


def optimum_table(sweep: str, s: dict) -> list[str]:
    grown = SWEEPS[sweep].axes
    order = sorted(range(len(s["x"])), key=lambda i: s["x"][i])
    width = SWEEPS[sweep].width
    columns = [f"{'/'.join(grown)} {short(s['conditions'][i], grown)}" for i in order] + DRIFT_COLUMNS
    columns += ["slope above proxy", "its 90% interval"] if width else []
    lines = ["| arm | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for arm, a in s["arms"].items():
        cells = [fmt(a["fits"][i]["optimum"]) if a["fits"][i]["optimum"] is not None
                 else f"({a['fits'][i]['why']})" for i in order]
        cells += drift_cells(a)
        if width:
            cells += [fmt(a["above_proxy"]["slope"]), interval_text(a["above_proxy"]["bounds"])]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return lines


def format_summary(summary: dict) -> str:
    b, spread = summary["budget"], summary["proxy"]
    lines = [f"Engine tree {summary['engine_tree']}; load factor {fmt(b['load_factor'], 3)}, "
             f"muP seeds {b['mup_seeds']}, SP / muP transfer seeds {b['baseline_transfer_seeds']}", "",
             "Per-seed optimum at the proxy (log2 lr), sample SD in octaves:"]
    lines += [f"{arm}: " + ", ".join(fmt(o) for o in optima) + f" (SD {fmt(spread['sd'][arm])})"
              for arm, optima in spread["seed_optima"].items()]
    noisy = {None: "undetermined (the engine has fewer than two seed optima), no sweep is labelled",
             True: "yes (engine SD > %.1f octaves), every sweep is labelled" % NOISY_PROXY_SD, False: "no"}
    lines += [f"Noisy proxy: {noisy[spread['noisy_proxy']]}", design_line(summary["design"])]
    for sweep, s in summary["sweeps"].items():
        g, e = s["gate_2_1"], s["engine"]
        tau = s["arms"]["engine"]["tolerance"]
        lines += [f"\n### {sweep} sweep (optimum log2 lr per condition)", "", *optimum_table(sweep, s),
                  f"Drift tolerance τ = {fmt(tau, 3)} octaves per doubling", ""]
        lines.append(f"Engine verdict: **{s['label']}**{' [noisy proxy]' if s['noisy_proxy'] else ''} {e['checks']}"
                     + f"; informative: {s['informative']}" + ("" if s["complete"] else "; sweep incomplete"))
        if g:
            reading = f"; reading: {g['reading']}" if g.get("reading") else ""
            lines.append(f"Gate 2.1: **{'pass' if g['pass'] else 'fail'}** {g['checks']}{reading}")
        lines += ["", f"Transfer at target {s['target']} (test loss):", "", *transfer_table(s), ""]
        lines += [claim_line(name, c) for name, c in s["claims"].items()]
        shifts = ", ".join(f"{arm} {fmt(x)}" for arm, x in s["shift"].items())
        lines.append(f"Optimum shift, target - proxy (octaves): {shifts}")
        lines += ["", "Paired test-loss differences, first minus second, seed against seed:"]
        lines += [line for name, c in s["claims"].items() if (line := paired_line(name, c))]
        lines += ["", "Signed per-seed optimum shift, target - proxy (octaves; seed order as run):"]
        lines += [seed_shift_line(arm, c) for arm, c in s["seed_shift"].items()]
    o = summary["overall"]
    lines += ["", f"Transfers along every axis and pair: {o['transfers_along_every_axis_and_pair']}",
              f"Failing: {o['failing']} (of which unshown, i.e. not shown fixed, not shown drifting: {o['unshown']})",
              f"Uninformative passes: {o['uninformative_passes']}", f"Incomplete: {o['incomplete']}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- plots

def plot_sweep(p: Protocol, b: Budget, runs: Runs, sweep: str, loss_axes, opt_ax) -> None:
    """One sweep: a val-loss panel per condition and the optimum curve."""
    xs = coordinates(p, sweep)
    ordered = sorted(xs, key=xs.get)
    grown = SWEEPS[sweep].axes
    fits = sweep_fits(runs, p, b, sweep)
    for arm in SWEEPS[sweep].arms:
        style = {"color": COLORS[arm], "marker": MARKERS[arm]}
        seeds = arm_seeds(b, arm)
        for col, cond in enumerate(ordered):
            val = losses(runs, arm, cond)
            ks = sorted(k for k, s in val if s == 1)
            ax = loss_axes[col]
            ax.plot([k * LOG2_STEP for k in ks], [val[(k, 1)] for k in ks], ms=3, lw=0.8, alpha=0.6,
                    label=f"{arm} seed 1", **style)
            averaged = [k for k in sorted({k for k, _ in val}) if all((k, s) in val for s in seeds)]
            if len(seeds) > 1 and averaged:
                ax.plot([k * LOG2_STEP for k in averaged], [mean(val[(k, s)] for s in seeds) for k in averaged],
                        ls="none", ms=7, mfc="none", label=f"{arm} mean of {len(seeds)} seeds", **style)
            ax.set_title(f"{sweep}: {short(cond, grown)}", fontsize=9)
            ax.set_xlabel("log2 lr")
            ax.set_ylabel("val loss")
            kept = [v for k in ks if math.isfinite(v := val[(k, 1)])]
            if kept:
                ax.set_ylim(min(kept) * 0.98, min(max(kept), min(kept) * 1.5))
        by_cond = dict(zip(conditions(p, sweep), fits[arm]))
        found = [by_cond[c] for c in ordered]
        opt_ax.plot([xs[c] for c in ordered], [np.nan if f.optimum is None else f.optimum for f in found], ms=5,
                    label=arm, **style)
        for i in range(len(found[0].seed_optima)):
            opt_ax.scatter([xs[c] for c in ordered],
                           [np.nan if f.seed_optima[i] is None else f.seed_optima[i] for f in found], s=8,
                           color=COLORS[arm], alpha=0.35)
    opt_ax.set_xticks(list(xs.values()))
    opt_ax.set_xlabel(f"doublings of {'+'.join(grown)}")
    opt_ax.set_ylabel("optimum log2 lr")
    opt_ax.set_title(sweep, fontsize=9)
    for ax in loss_axes[len(ordered):]:
        ax.set_visible(False)


def plot(out) -> list[Path]:
    """`hdit_loss.png` (val loss vs log2 lr per sweep, condition and arm) and `hdit_optimum.png` (optimum vs x)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    p = read_protocol(out, Protocol)
    b = read_budget(out)
    runs = load_runs(out, p)
    check_trees(runs)
    columns = max(len(conditions(p, sweep)) for sweep in p.sweeps)
    loss_fig, loss_axes = plt.subplots(len(p.sweeps), columns, figsize=(3.4 * columns, 3.0 * len(p.sweeps)),
                                       squeeze=False, constrained_layout=True)
    side = math.ceil(math.sqrt(len(p.sweeps)))
    opt_fig, opt_axes = plt.subplots(math.ceil(len(p.sweeps) / side), side, figsize=(4.2 * side, 3.4 * side),
                                     squeeze=False, constrained_layout=True)
    flat = [ax for row in opt_axes for ax in row]
    for row, sweep in enumerate(p.sweeps):
        plot_sweep(p, b, runs, sweep, loss_axes[row], flat[row])
    for ax in flat[len(p.sweeps):]:
        ax.set_visible(False)
    loss_axes[0][0].legend(fontsize=7)
    flat[0].legend(fontsize=8)
    saved = []
    for fig, name in ((loss_fig, "hdit_loss.png"), (opt_fig, "hdit_optimum.png")):
        fig.savefig(out / name, dpi=110)
        plt.close(fig)
        saved.append(out / name)
    return saved


# ---------------------------------------------------------------- CLI

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    commands = {name: sub.add_parser(name) for name in ("run", "analyze", "plot", "engine")}
    for command in commands.values():
        command.add_argument("--out", default=DEFAULT_OUT, help=f"results directory (default {DEFAULT_OUT})")
    run_args = commands["run"]
    run_args.add_argument("--data", required=True, help="the CIFAR-10 python batches folder")
    run_args.add_argument("--workers", type=int, default=4)
    run_args.add_argument("--steps", type=int, default=Protocol.steps)
    run_args.add_argument("--sweeps", nargs="+", choices=list(SWEEPS), default=list(SWEEPS))
    args = ap.parse_args(argv)
    if args.command == "run":
        if missing := [name for name in CIFAR_FILES if not (Path(args.data) / name).is_file()]:
            ap.error(f"--data {args.data} lacks {missing}")
        run(Protocol(steps=args.steps, sweeps=tuple(args.sweeps)), args.out, args.data, args.workers)
    elif args.command == "analyze":
        print(format_summary(analyze(args.out)))
    elif args.command == "plot":
        print("\n".join(map(str, plot(args.out))))
    else:
        print(engine_check(args.out))


if __name__ == "__main__":
    main()
