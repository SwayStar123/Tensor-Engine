"""Release trainer.  Invoke as ``python -m experiments.release.train CONFIG``."""

from __future__ import annotations

from contextlib import nullcontext
import importlib
from dataclasses import asdict
from fractions import Fraction
from datetime import timedelta
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from tensor_engine.errors import DerivationError
from tensor_engine.observed import observed

from . import arms, premises, sweep
from .config import RunConfig
from .data import Order, Shards


LOG_EVERY = 10
# Each rank traces the engine and imports before the first collective: the slowest node sets the wait. torch has no
# public way to shorten the timeout of an initialised group, so a hung rank also holds the nodes this long.
INIT_TIMEOUT_MINUTES = 60


def is_logged(step, steps):
    """Whether the 0-based ``step`` writes a train record; the last step always does."""
    return step % LOG_EVERY == 0 or step + 1 == steps


def next_logged(done, steps):
    """The 1-based step of the first train record after ``done`` steps."""
    return min((done - 1) // LOG_EVERY * LOG_EVERY + LOG_EVERY + 1, steps)


class Throughput:
    """Tokens per second counted from the end of step ``warmup``, so compile and warm-up are excluded."""

    def __init__(self, tokens_per_step, warmup=10):
        self.tokens_per_step = tokens_per_step
        self.warmup = warmup
        self.origin = None

    def update(self, steps_done, now):
        """The rate after ``steps_done`` steps of this process at time ``now``; None until a step follows the warm-up."""
        if steps_done == self.warmup:
            self.origin = (steps_done, now)
        if self.origin is None or steps_done == self.origin[0]:
            return None
        return (steps_done - self.origin[0]) * self.tokens_per_step / (now - self.origin[1])


def _root():
    return Path(
        os.environ.get(
            "RELEASE_ROOT", Path(__file__).parents[2] / "results" / "release"
        )
    )


def _sync(path):
    """Force a file or directory to stable storage: GPFS can lose dirty data after a node crash, even once closed."""
    if os.name == "nt" and path.is_dir():    # directories cannot be opened on Windows
        return
    descriptor = os.open(path, os.O_RDONLY if path.is_dir() else os.O_RDWR)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_durable(path, text):
    with path.open("w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def git_commit():
    """The checkout's HEAD commit, None where git cannot tell."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


NO_EDITS = hashlib.sha256(b"").hexdigest()    # `git_edits` of a checkout without uncommitted edits


def git_edits():
    """A hash of the checkout's uncommitted edits to tracked files (`git diff HEAD`; NO_EDITS where there are none),
    None where git cannot tell."""
    try:
        return hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD", "--binary"])).hexdigest()
    except (OSError, subprocess.CalledProcessError):
        return None


def _log(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def _rewind(log, size):
    """Drop what a killed job logged after the checkpoint it resumes from, so no step is logged twice."""
    found = log.stat().st_size if log.exists() else 0
    if found < size:
        raise RuntimeError(f"{log} has {found} bytes but its checkpoint covers {size}")
    if found > size:
        os.truncate(log, size)


def _distributed(device):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=INIT_TIMEOUT_MINUTES)
        )
    return rank, world, local


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def _side_terms(model, attribute):
    return [term for module in model.modules() if (term := getattr(module, attribute, None)) is not None]


def training_loss(model, logits, targets):
    """(next-token cross entropy, the indexer KL of every attention that computed one this forward, the balance loss
    of every balancing MoE): every arm trains on their sum."""
    return (F.cross_entropy(logits.flatten(0, 1), targets.flatten()), _side_terms(model, "indexer_kl"),
            _side_terms(model, "balance_loss"))


def rebalance(model, world):
    """After an optimizer step: every balancing MoE's bias update from the step's expert loads, summed over the
    micro-batches and ranks. Returns the exposure spread over those MoEs (the largest max / mean load, the smallest
    expert's load / mean), None without one."""
    shares = []
    for module in model.modules():
        if getattr(module, "balancer", False):
            if world > 1:
                dist.all_reduce(module.load)
            shares.append(module.load / module.load.sum() * module.load.numel())
            module.rebalance()
    return (float(max(s.max() for s in shares)), float(min(s.min() for s in shares))) if shares else None


def _batch(shards, order, indices, seq, device):
    values = np.stack([shards.window(int(index), seq) for index in indices])
    tensor = torch.from_numpy(values).to(device)
    return tensor[:, :-1], tensor[:, 1:]


def _eval_windows(available, requested_tokens, seq, rank, world):
    """This rank's evaluation windows; every rank gets the same count, so DDP forwards stay in step."""
    count = min(available, math.ceil(requested_tokens / seq)) // world * world
    if count == 0:
        raise ValueError(f"evaluation needs at least {world} windows, found {available}")
    return list(range(rank, count, world))


@torch.no_grad()
def _evaluate(model, shards, seq, requested_tokens, micro_seqs, device, world, should_stop=lambda: False):
    """Mean loss and token count; None once ``should_stop`` (called by every rank before each micro-batch) is true."""
    indices = _eval_windows(
        shards.windows(seq), requested_tokens, seq, dist.get_rank() if world > 1 else 0, world
    )
    total = torch.zeros(2, dtype=torch.float64, device=device)
    model.eval()
    try:
        for start in range(0, len(indices), micro_seqs):
            if should_stop():
                return None
            values = np.stack(
                [shards.window(index, seq) for index in indices[start : start + micro_seqs]]
            )
            values = torch.from_numpy(values).to(device)
            with arms.autocast(device):
                logits = model(values[:, :-1])
                loss = F.cross_entropy(
                    logits.flatten(0, 1), values[:, 1:].flatten(), reduction="sum"
                )
            total += torch.tensor(
                (float(loss), values.shape[0] * seq), dtype=torch.float64, device=device
            )
    finally:
        model.train()
    if world > 1:
        dist.all_reduce(total)
    return float(total[0] / total[1]), int(total[1])


def _schedule(step, steps, warmup, final):
    warmup_steps = max(1, round(steps * warmup))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step + 1 - warmup_steps) / max(1, steps - warmup_steps)
    return final + (1 - final) * (1 + math.cos(math.pi * progress)) / 2


def _manifest(path):
    """The checkpoint names in ``path``, newest first; empty before the first checkpoint."""
    manifest = path / "manifest.json"
    if not manifest.exists():
        return []
    try:
        return json.loads(manifest.read_text())["checkpoints"]
    except (json.JSONDecodeError, KeyError) as error:
        raise RuntimeError(f"{manifest} is unreadable ({error!r}); repair or delete it to resume") from error


def _keep(path, names):
    """Publish ``names`` (newest first) as the manifest, durably, then delete every checkpoint it does not list."""
    partial = path / "manifest.json.tmp"
    _write_durable(partial, json.dumps({"checkpoints": names}) + "\n")
    os.replace(partial, path / "manifest.json")
    _sync(path)
    for old in path.glob("step_*"):
        if old.name not in names:
            shutil.rmtree(old)


def _save(path, model, optimizer, step, gpu_seconds, log_bytes, rank, world, ema=None, evidence=None):
    """Write ``step_N`` atomically: every rank writes into ``step_N.tmp``, which rank 0 renames once all files exist.

    ``log_bytes`` is the length of ``log.jsonl`` that belongs to this checkpoint; a resume truncates the log to it.
    ``ema`` is the weight EMA ({name: fp32 tensor}), replicated like the DDP model, or None. ``evidence``: the run's
    premise evidence from its own init read, with its provenance (`premises`), or None.
    """
    target = path / f"step_{step}"
    partial = path / f"{target.name}.tmp"
    if rank == 0:
        if partial.exists():    # left by a killed save
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
    if world > 1:
        dist.barrier()
    rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    torch.save(rng, partial / f"rng_{rank}.pt")
    _sync(partial / f"rng_{rank}.pt")
    model_state, optimizer_state = get_state_dict(model, optimizer)
    stateless = sorted(    # parameters that never had a gradient: the resume must drop exactly these
        name for group in optimizer_state["param_groups"] for name in group["params"] if name not in optimizer_state["state"]
    )
    # collective: returns only after every rank's files (rng included) and the global metadata are written
    dcp.save({"model": model_state, "optimizer": optimizer_state, **({"ema": ema} if ema else {})}, checkpoint_id=partial)
    if rank == 0:
        _write_durable(
            partial / "meta.json",
            json.dumps({
                "step": step, "gpu_seconds": gpu_seconds, "world": world, "log_bytes": log_bytes, "stateless": stateless,
                "premises": evidence,
            }),
        )
        _sync(partial)
        if target.exists():    # only an unusable one: a step is saved once, and the final save skips a step the timer saved
            shutil.rmtree(target)
        os.replace(partial, target)
        _sync(path)
        # the newest older usable checkpoint: a newer entry is an abandoned timeline whose log offset no longer fits
        previous = next(
            (name for name in _manifest(path) if int(name.removeprefix("step_")) < step and _unusable(path / name) is None),
            None,
        )
        _keep(path, [target.name] + ([previous] if previous else []))
    if world > 1:
        dist.barrier()


def _ema_update(ema, params, decay):
    """``ema = decay * ema + (1 - decay) * param``, in fp32."""
    with torch.no_grad():
        for name, value in ema.items():
            value.mul_(decay).add_(params[name].detach().float(), alpha=1 - decay)


def _swap(params, ema):
    """Exchange every parameter's values with its EMA entry; its own inverse."""
    with torch.no_grad():
        for name, value in ema.items():
            held = params[name].detach().clone()
            params[name].copy_(value)
            value.copy_(held)


def _prune(run, final):
    """A finished run keeps no checkpoint; a diverged one keeps its newest, enough to diagnose."""
    ckpt = run / "ckpt"
    if not ckpt.exists():
        return
    if final.get("diverged") is None:
        shutil.rmtree(ckpt)
        return
    _keep(ckpt, _manifest(ckpt)[:1])


def _finish(run, final):
    """Publish ``final.json`` atomically, then prune the checkpoints: only a run without it resumes from them."""
    _sync(run / "log.jsonl")
    partial = run / "final.json.tmp"
    _write_durable(partial, json.dumps(final, indent=2, sort_keys=True) + "\n")
    os.replace(partial, run / "final.json")
    _sync(run)
    _prune(run, final)


def _unusable(candidate):
    """Why ``candidate`` cannot be resumed from, or None if it can."""
    try:
        meta = json.loads((candidate / "meta.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        return f"meta.json unreadable ({error!r})"
    missing = [item.name for item in [candidate / ".metadata"] + [candidate / f"rng_{rank}.pt" for rank in range(meta["world"])] if not item.exists()]
    return f"missing {', '.join(missing)}" if missing else None


def _load(path, model, optimizer, rank, world, ema=None):
    """Restore the newest usable checkpoint; returns its step, GPU seconds, log length and premise evidence (zeros and
    None without one).

    ``ema`` is filled in place from the checkpoint; without a checkpoint it keeps its step-0 value.
    """
    names = _manifest(path)
    if not names:
        return 0, 0.0, 0, None
    target = None
    for name in names:
        reason = _unusable(path / name)
        if reason is None:
            target = path / name
            break
        print(f"skipping checkpoint {path / name}: {reason}", file=sys.stderr)
    if target is None:
        raise RuntimeError(f"no complete checkpoint in {path}")
    meta = json.loads((target / "meta.json").read_text())
    if meta["world"] != world:
        raise RuntimeError(
            f"{target} was written by {meta['world']} processes but this job has {world}; "
            "per-rank RNG state and the per-rank batch split resume only on the same world size"
        )
    model_state, optimizer_state = get_state_dict(model, optimizer)
    saved = dcp.FileSystemReader(target).read_metadata().state_dict_metadata
    # strict=False below because a parameter that never had a gradient has no saved optimizer state and keeps none
    kept = {
        name: value
        for name, value in optimizer_state["state"].items()
        if any(key.startswith(f"optimizer.state.{name}.") for key in saved)
    }
    dropped = sorted(set(optimizer_state["state"]) - set(kept))
    if dropped != meta["stateless"]:
        raise RuntimeError(f"{target} has no optimizer state for {dropped}, but its parameters without a gradient were {meta['stateless']}")
    if dropped and rank == 0:
        print(f"no optimizer state restored for parameters that never had a gradient: {dropped}", file=sys.stderr)
    optimizer_state["state"] = kept
    state = {"model": model_state, "optimizer": optimizer_state, **({"ema": ema} if ema else {})}
    dcp.load(state, checkpoint_id=target)
    set_model_state_dict(model, state["model"])
    set_optimizer_state_dict(model, optimizer, state["optimizer"], options=StateDictOptions(strict=False))
    rng = torch.load(target / f"rng_{rank}.pt", map_location="cpu", weights_only=False)
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    return meta["step"], meta["gpu_seconds"], meta["log_bytes"], meta.get("premises")    # older: none carried


def _final_config(cfg):
    return {"config": cfg.__dict__, **cfg.__dict__}


AUTHORIZE = {"release": "experiments.release.gates", "demos": "experiments.demos.plan",
             "coupled": "experiments.coupled_optimum"}    # each experiment's registry (its `authorize`)


def authorize(config, root):
    """Why ``config`` may not train under ``root``, or None: its experiment's registry decides (`AUTHORIZE`)."""
    if config["experiment"] not in AUTHORIZE:
        return f"no registry for experiment {config['experiment']!r}"
    return importlib.import_module(AUTHORIZE[config["experiment"]]).authorize(config, root)


def topology(cfg, world):
    """Why the running job is not the topology ``cfg`` names (its nodes and ranks per node), or None."""
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", cfg.nodes))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if (nodes, local, world) != (cfg.nodes, cfg.ranks_per_node, cfg.nodes * cfg.ranks_per_node):
        return (f"{cfg.name} names {cfg.nodes} nodes of {cfg.ranks_per_node} ranks; the job has {nodes} nodes, "
                f"{local} ranks per node and {world} in all")
    return None


def _require(cfg, info, evidence, missing=""):
    """Refuse the run where its coefficients rest on a premise ``evidence`` does not hold (None: none, ``missing``
    says why)."""
    found = ({}, {}) if evidence is None else (evidence["confirmed"], evidence["reference_confirmed"])
    try:
        premises.require_premises(cfg, info, frozenset(found[0]), frozenset(found[1]))
    except DerivationError as error:
        raise DerivationError(f"{error}{f' ({missing})' if evidence is None else ''}") from error


def _read_only(run, cfg, rank, commit, edits):
    """End a premise run (`sweep.PREMISE`) once its step-0 reading is recorded (none where it has no premise to read):
    it is evidence for other runs, so it takes no step; its final record names its code (`premises.pending`)."""
    if rank == 0:
        _finish(run, {**_final_config(cfg), "steps": 0, "finished": True, "git_commit": commit, "git_edits": edits})
    return 0


def _compile(cfg, stacks):
    """``stacks`` compiled where ``cfg`` says."""
    if cfg.compile:
        for block in stacks:
            block.compile()


def main(path):
    cfg = RunConfig.load(path)
    root = _root()
    if refusal := authorize(asdict(cfg), root):    # the config this run executes, before any side effect
        raise SystemExit(f"no training: {refusal}")
    run = root / "runs" / cfg.name
    if (run / "final.json").exists():    # killed while pruning: prune before topology or collectives
        if int(os.environ.get("RANK", "0")) == 0:
            _prune(run, json.loads((run / "final.json").read_text()))
        return 0
    # no TF32: fp32 matmuls round as on the CPU checks
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if cfg.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    rank, world, local = _distributed(device)
    if refusal := topology(cfg, world):    # the recipe's topology (its eval windows' world) is the job's
        raise SystemExit(f"no training: {refusal}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if cfg.batch_seqs % (world * cfg.micro_seqs):
        raise ValueError(
            f"batch_seqs {cfg.batch_seqs} must divide exactly by world*micro_seqs {world * cfg.micro_seqs}"
        )
    run.mkdir(parents=True, exist_ok=True)
    stop = run / "STOP"
    signal_stop = False

    def request_stop(_signum, _frame):
        nonlocal signal_stop
        signal_stop = True

    if hasattr(signal, "SIGUSR1"):    # Slurm's pre-limit signal; Windows (local CPU checks) has none
        signal.signal(signal.SIGUSR1, request_stop)

    def stop_requested():
        """Whether any rank sees the STOP file or got the signal; a collective."""
        requested = torch.tensor(int(stop.exists() or signal_stop), device=device)
        if world > 1:
            dist.all_reduce(requested, op=dist.ReduceOp.MAX)
        return bool(requested)

    if rank == 0:
        stop.unlink(missing_ok=True)
        cfg.dump(run / "config.json")
    data_dir = Path(cfg.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    train, val, test = (Shards(data_dir, split) for split in ("train", "val", "test"))
    steps = arms.EXECUTED(Fraction(cfg.tokens, cfg.batch_seqs * cfg.seq))
    if steps * cfg.batch_seqs > train.windows(cfg.seq):
        raise ValueError(
            f"run needs {steps * cfg.batch_seqs} windows but only {train.windows(cfg.seq)} exist"
        )
    order = Order(train.windows(cfg.seq), cfg.seed)
    model = arms.run_model(cfg)
    info = arms.initialize(cfg, model)
    engine_arm = cfg.arm not in {"sp", "mup"}
    drawn = premises.init_digest(model) if engine_arm else None     # the draw, before any forward
    if not cfg.dense_moe_benchmark:
        arms.assert_fast_matches_reference(model)
    model.to(device)
    # an engine arm's premises are read on its own first forwards (`premises`), before any wrapper shards the model
    reader = None
    if engine_arm:
        first = Order.rank_slice(order.global_batch(0, cfg.batch_seqs), rank, world)[:cfg.micro_seqs]
        reader = premises.reader(cfg, model, device, _batch(train, order, first, cfg.seq, device)[0])
    commit, edits = git_commit(), git_edits()
    source = premises.source(cfg, commit, edits, train.identity, device, world) if engine_arm else None
    # the groups before the wrappers below add hooks (setup checks the traced forward), kept by parameter name
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = [{**group, "params": [names[id(parameter)] for parameter in group["params"]]}
              for group in arms.make_groups(cfg, model, info)]
    if engine_arm and premises.init_digest(model) != drawn:     # the setup's forwards left the draw as it was
        raise RuntimeError("the init state changed between the draw and the run's first forward")
    stacks = model.blocks if cfg.arch == "llama" else list(model.enc) + list(model.dec)
    if cfg.act_ckpt:
        from torch.distributed._composable import checkpoint   # composable: keeps parameter names

        for block in stacks:
            checkpoint(block)
    if world > 1:
        if cfg.parallel == "fsdp":
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

            # bf16 compute on GPU; CPU/gloo runs keep fp32, matching their fp32 single-process reference
            dtype = arms.param_dtype(cfg, world, device)
            policy = (
                MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)
                if dtype is not None else MixedPrecisionPolicy()
            )
            for block in stacks:
                fully_shard(block, mp_policy=policy)
            fully_shard(model, mp_policy=policy)
        else:
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local] if device.type == "cuda" else None
            )
    group_model = (
        model.module
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model
    )
    wrapped = dict(group_model.named_parameters())
    groups = [{**group, "params": [wrapped[name] for name in group["params"]]} for group in groups]
    optimizer = torch.optim.AdamW(groups, fused=device.type == "cuda")
    initial_lrs = [group["lr"] for group in optimizer.param_groups]
    params = {name: p for name, p in group_model.named_parameters() if p.requires_grad}
    ema = {name: p.detach().float().clone() for name, p in params.items()} if cfg.ema_halflife else {}
    decay = 2 ** (-1 / cfg.ema_halflife) if cfg.ema_halflife else None
    start_step, elapsed, log_bytes, carried = _load(run / "ckpt", model, optimizer, rank, world, ema)
    evidence = None
    if reader is not None and start_step:     # resumed: the evidence is this draw's own init read, carried
        evidence = premises.carried(cfg, carried, source, drawn)
        _require(cfg, info, evidence, "the checkpoint carries no premise evidence of this run's draw (seed, code, "
                 "init digest) at its builds")
        reader = None
    if reader is None:     # compiled after the wrappers; a read forward runs eager, its observers seeing each call
        _compile(cfg, stacks)
    log_path = run / "log.jsonl"
    if rank == 0:
        _rewind(log_path, log_bytes)
    hosts = [None] * world
    if world > 1:
        dist.all_gather_object(hosts, socket.gethostname())
    else:
        hosts = [socket.gethostname()]
    started = time.monotonic()
    last_saved = start_step

    def save_checkpoint(step, reason, gpu_seconds):
        nonlocal last_saved
        if rank == 0:    # logged first, so the log length stored with the checkpoint includes this record
            _log(log_path, {"kind": "ckpt", "step": step, "reason": reason})
            _sync(log_path)
        log_length = log_path.stat().st_size if rank == 0 else None
        _save(run / "ckpt", model, optimizer, step, gpu_seconds, log_length, rank, world, ema, evidence)
        last_saved = step

    total_params, nonembedding = arms.parameter_counts(model)
    if rank == 0:
        _log(
            log_path,
            {
                "kind": "start",
                "config": cfg.__dict__,
                "flops_per_token": arms.flops_per_token(cfg, model),
                "params": total_params,
                "nonembedding_params": nonembedding,
                "git_commit": commit,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "device": str(device),
                "world": world,
                "parallel_runtime": cfg.parallel if world > 1 else "single",
                "engine": {
                    key: info[key] for key in ("stated", "groups") if key in info
                },
                "resumed_from": start_step or None,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                "slurm_restart_count": int(os.environ.get("SLURM_RESTART_COUNT", "0")),
                "hosts": sorted(set(hosts)),
                "order_windows": train.windows(cfg.seq),
            },
        )
    if cfg.stage == sweep.PREMISE and reader is None:
        return _read_only(run, cfg, rank, commit, edits)
    accumulation = cfg.batch_seqs // (world * cfg.micro_seqs)
    diverged = None
    latest_tokens_per_s = None
    meter = Throughput(cfg.batch_seqs * cfg.seq)
    max_mem = None
    last_ckpt = time.monotonic()
    try:
        for step in range(start_step, steps):
            scale = _schedule(step, steps, cfg.warmup_frac, cfg.final_lr_frac)
            for group, initial in zip(optimizer.param_groups, initial_lrs):
                group["lr"] = initial * scale
            optimizer.zero_grad(set_to_none=True)
            indices = order.global_batch(step, cfg.batch_seqs)
            local_indices = Order.rank_slice(indices, rank, world)
            losses = []
            indexer_losses = []
            balance_losses = []
            read = reader is not None and step == 0
            for micro in range(accumulation):
                part = local_indices[micro * cfg.micro_seqs : (micro + 1) * cfg.micro_seqs]
                inputs, targets = _batch(train, order, part, cfg.seq, device)
                sync = (
                    model.no_sync()
                    if isinstance(model, torch.nn.parallel.DistributedDataParallel)
                    and micro + 1 < accumulation
                    else nullcontext()
                )
                with (
                    sync,
                    arms.autocast(device),
                ):
                    with observed(reader.found) if read else nullcontext() as forward:    # the loss's reads too
                        logits = model(inputs)
                        loss, indexer_terms, balance_terms = training_loss(model, logits, targets)
                        indexer_loss = sum(indexer_terms, logits.new_zeros(()))
                        balance_loss = sum(balance_terms, logits.new_zeros(()))
                ((loss + indexer_loss + balance_loss) / accumulation).backward()
                losses.append(loss.detach())
                indexer_losses.append(indexer_loss.detach())
                balance_losses.append(balance_loss.detach())
                if read:
                    reader.read(forward)
            if read:    # the gate, before the first optimizer step
                windows = (f"step 0's {accumulation} micro-batches of {cfg.micro_seqs} windows on each of {world} "
                           f"ranks, {device.type}{' under BF16 autocast' if device.type == 'cuda' else ''}, "
                           f"{cfg.parallel if world > 1 else 'unwrapped'}, as trained")
                evidence = premises.gate(cfg, root, run, source, drawn, reader, windows, rank, world,
                                         functools.partial(_log, log_path))
                if cfg.stage == sweep.PREMISE:     # evidence for other runs: a site it cannot read fails it loudly
                    if evidence["unread"]:
                        raise DerivationError(f"the premise run read no value at {evidence['unread']}")
                    return _read_only(run, cfg, rank, commit, edits)
                _require(cfg, info, evidence)
                reader = None
                _compile(cfg, stacks)     # no forward is read any more
            mean_loss = torch.stack(losses).mean()
            mean_indexer_loss = torch.stack(indexer_losses).mean()
            mean_balance_loss = torch.stack(balance_losses).mean()
            if world > 1:
                dist.all_reduce(mean_loss)
                dist.all_reduce(mean_indexer_loss)
                dist.all_reduce(mean_balance_loss)
                mean_loss /= world
                mean_indexer_loss /= world
                mean_balance_loss /= world
            if not torch.isfinite(mean_loss):
                diverged = step
                break
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.clip if cfg.clip is not None else float("inf")
            )
            optimizer.step()
            exposure = rebalance(model, world)
            if ema:
                _ema_update(ema, params, decay)
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.monotonic()
            rate = meter.update(step + 1 - start_step, now)
            if cfg.eval_every and (step + 1) % cfg.eval_every == 0:
                val_loss, val_tokens = _evaluate(
                    model, val, cfg.seq, cfg.eval_tokens, cfg.micro_seqs, device, world
                )
                if rank == 0:
                    _log(
                        log_path,
                        {
                            "kind": "eval",
                            "step": step + 1,
                            "split": "val",
                            "loss": val_loss,
                            "tokens": val_tokens,
                        },
                    )
            if is_logged(step, steps):
                max_mem = None
                if device.type == "cuda":
                    peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
                    if world > 1:
                        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                    max_mem = float(peak) / 2**30
                latest_tokens_per_s = rate if rate is not None else latest_tokens_per_s
            if rank == 0 and is_logged(step, steps):
                seconds = now - started
                _log(
                    log_path,
                    {
                        "kind": "train",
                        "step": step + 1,
                        "tokens": (step + 1) * cfg.batch_seqs * cfg.seq,
                        "loss": float(mean_loss),
                        "indexer_loss": float(mean_indexer_loss),
                        "balance_loss": float(mean_balance_loss),
                        "exposure_max_over_mean": None if exposure is None else exposure[0],
                        "exposure_worst_share": None if exposure is None else exposure[1],
                        "lr_scale": scale,
                        "grad_norm": float(grad_norm),
                        "clipped": cfg.clip is not None and float(grad_norm) > cfg.clip,
                        "seconds": seconds,
                        "tokens_per_s": latest_tokens_per_s,
                        "max_mem_gb": max_mem,
                    },
                )
            if rank == 0 and step < 3:
                expected = [
                    digest(Order.rank_slice(indices, r, world)) for r in range(world)
                ]
                gathered = [None] * world
                if world > 1:
                    dist.gather_object(digest(local_indices), gathered, dst=0)
                else:
                    gathered = [digest(local_indices)]
                if gathered != expected:
                    raise RuntimeError(
                        f"data order mismatch at step {step}: {gathered} != {expected}"
                    )
                _log(
                    log_path,
                    {
                        "kind": "data",
                        "step": step,
                        "ranks": gathered,
                        "indices": indices.tolist(),
                    },
                )
            elif world > 1 and step < 3:
                dist.gather_object(digest(local_indices), None, dst=0)
            requested = (
                (stop.exists() or signal_stop or cfg.stop_at_step == step + 1)
                if rank == 0
                else False
            )
            timed = (
                cfg.ckpt_minutes > 0 and (now - last_ckpt) >= cfg.ckpt_minutes * 60
                if rank == 0
                else False
            )
            decision = 2 if requested else 1 if timed else 0
            should_stop = torch.tensor(decision, device=device)
            if world > 1:
                dist.all_reduce(should_stop, op=dist.ReduceOp.MAX)
            decision = int(should_stop)
            if decision:
                save_checkpoint(step + 1, "stop" if decision == 2 else "timer", elapsed + (now - started) * world)
                if decision == 2:
                    (run / "REQUEUE").touch()    # every rank (idempotent): torchrun turns exit 3 into 1, run.sbatch reads this
                    return 3
                last_ckpt = now
    except torch.OutOfMemoryError:
        if cfg.stage != "bench":
            raise
        if rank == 0:
            final = _final_config(cfg)
            final.update(finished=False, oom=True, steps=0)
            _finish(run, final)
        return 0
    gpu_seconds = elapsed + (time.monotonic() - started) * world
    if diverged is None:
        if last_saved < steps:    # already saved by a job resumed at the last step (killed in the final evaluation) or by the timer
            save_checkpoint(steps, "final", gpu_seconds)
        evaluations = {}
        for split, shards in (("val", val), ("test", test)):
            evaluations[split] = _evaluate(
                model, shards, cfg.seq, cfg.final_eval_tokens, cfg.micro_seqs, device, world,
                should_stop=stop_requested,
            )
            if evaluations[split] is None:    # the resumed job starts at the last step, skips the loop and evaluates
                (run / "REQUEUE").touch()
                return 3
        if rank == 0:
            for split, (loss, tokens) in evaluations.items():
                _log(log_path, {"kind": "eval", "step": steps, "split": split, "loss": loss, "tokens": tokens,
                                "data": {"val": val, "test": test}[split].identity})
        val_loss, test_loss = evaluations["val"][0], evaluations["test"][0]
        ema_val_loss = ema_test_loss = None
        if ema:
            ema_evaluations = {}
            _swap(params, ema)
            try:
                for split, shards in (("val", val), ("test", test)):
                    ema_evaluations[split] = _evaluate(
                        model, shards, cfg.seq, cfg.final_eval_tokens, cfg.micro_seqs, device, world,
                        should_stop=stop_requested,
                    )
                    if ema_evaluations[split] is None:
                        (run / "REQUEUE").touch()
                        return 3
            finally:
                _swap(params, ema)
            if rank == 0:
                for split, (loss, tokens) in ema_evaluations.items():
                    _log(log_path, {"kind": "eval", "step": steps, "split": split, "weights": "ema", "loss": loss, "tokens": tokens})
            ema_val_loss, ema_test_loss = ema_evaluations["val"][0], ema_evaluations["test"][0]
    else:
        val_loss = test_loss = ema_val_loss = ema_test_loss = None
    if rank == 0:
        final = _final_config(cfg)
        final.update(
            steps=steps,
            params=total_params,
            nonembedding_params=nonembedding,
            val_loss=val_loss,
            test_loss=test_loss,
            ema_val_loss=ema_val_loss,
            ema_test_loss=ema_test_loss,
            diverged=diverged,
            gpu_seconds=gpu_seconds,
            finished=diverged is None,
            tokens_per_s=latest_tokens_per_s,
            mfu=(
                latest_tokens_per_s * arms.flops_per_token(cfg, model)
                / (world * sweep.PROTOCOL["peak_flops"])
                if latest_tokens_per_s is not None else None
            ),
            max_mem_gb=max_mem,
        )
        _finish(run, final)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m experiments.release.train CONFIG.json")
    raise SystemExit(main(sys.argv[1]))
