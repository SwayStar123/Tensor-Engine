"""Release trainer.  Invoke as ``python -m experiments.release.train CONFIG``."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict
import torch.nn.functional as F

from . import arms
from .config import RunConfig
from .data import Order, Shards


LOG_EVERY = 10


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


def _log(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def _distributed(device):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return rank, world, local


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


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
def _evaluate(model, shards, seq, requested_tokens, micro_seqs, device, world):
    model.eval()
    total = torch.zeros(2, dtype=torch.float64, device=device)
    indices = _eval_windows(
        shards.windows(seq), requested_tokens, seq, dist.get_rank() if world > 1 else 0, world
    )
    for start in range(0, len(indices), micro_seqs):
        values = np.stack(
            [shards.window(index, seq) for index in indices[start : start + micro_seqs]]
        )
        values = torch.from_numpy(values).to(device)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = model(values[:, :-1])
            loss = F.cross_entropy(
                logits.flatten(0, 1), values[:, 1:].flatten(), reduction="sum"
            )
        total += torch.tensor(
            (float(loss), values.shape[0] * seq), dtype=torch.float64, device=device
        )
    if world > 1:
        dist.all_reduce(total)
    model.train()
    return float(total[0] / total[1]), int(total[1])


def _schedule(step, steps, warmup, final):
    warmup_steps = max(1, round(steps * warmup))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step + 1 - warmup_steps) / max(1, steps - warmup_steps)
    return final + (1 - final) * (1 + math.cos(math.pi * progress)) / 2


def _save(path, model, optimizer, step, gpu_seconds, rank, world):
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"step_{step}"
    target.mkdir(exist_ok=True)
    dcp.save({"model": get_model_state_dict(model)}, checkpoint_id=target)
    torch.save(optimizer.state_dict(), target / f"optimizer_{rank}.pt")
    rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    torch.save(rng, target / f"rng_{rank}.pt")
    if world > 1:
        dist.barrier()
    if rank == 0:
        (target / "meta.json").write_text(
            json.dumps({"step": step, "gpu_seconds": gpu_seconds, "world": world})
        )
        (target / "complete").write_text("complete\n")
        previous = None
        if (path / "manifest.json").exists():
            previous = json.loads((path / "manifest.json").read_text())["checkpoints"][0]
        manifest = [target.name]
        if previous and previous != target.name:
            manifest.append(previous)
        manifest_tmp = path / "manifest.json.tmp"
        manifest_tmp.write_text(json.dumps({"checkpoints": manifest}) + "\n")
        os.replace(manifest_tmp, path / "manifest.json")
        import shutil

        for old in path.glob("step_*"):
            if old != target and old.name != previous:
                shutil.rmtree(old)
    if world > 1:
        dist.barrier()


def _load(path, model, optimizer, rank):
    manifest = path / "manifest.json"
    if not manifest.exists():
        return 0, 0.0
    names = json.loads(manifest.read_text()).get("checkpoints", [])
    target = None
    for name in names:
        candidate = path / name
        meta_path = candidate / "meta.json"
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        required = [candidate / "complete"]
        for checkpoint_rank in range(meta.get("world", 0)):
            required.extend(
                (candidate / f"optimizer_{checkpoint_rank}.pt", candidate / f"rng_{checkpoint_rank}.pt")
            )
        if meta.get("world", 0) > 0 and all(item.exists() for item in required):
            target = candidate
            break
    if target is None:
        raise RuntimeError(f"no complete checkpoint in {path}")
    state = {"model": get_model_state_dict(model)}
    dcp.load(state, checkpoint_id=target)
    set_model_state_dict(model, state["model"])
    optimizer.load_state_dict(
        torch.load(target / f"optimizer_{rank}.pt", map_location="cpu", weights_only=False)
    )
    rng = torch.load(target / f"rng_{rank}.pt", map_location="cpu", weights_only=False)
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    meta = json.loads((target / "meta.json").read_text())
    return meta["step"], meta["gpu_seconds"]


def _final_config(cfg):
    return {"config": cfg.__dict__, **cfg.__dict__}


def main(path):
    cfg = RunConfig.load(path)
    if cfg.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    rank, world, local = _distributed(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if cfg.batch_seqs % (world * cfg.micro_seqs):
        raise ValueError(
            f"batch_seqs {cfg.batch_seqs} must divide exactly by world*micro_seqs {world * cfg.micro_seqs}"
        )
    root = _root()
    run = root / "runs" / cfg.name
    if (run / "final.json").exists():
        return 0
    run.mkdir(parents=True, exist_ok=True)
    stop = run / "STOP"
    signal_stop = False

    def request_stop(_signum, _frame):
        nonlocal signal_stop
        signal_stop = True

    if hasattr(signal, "SIGUSR1"):    # Slurm's pre-limit signal; Windows (local CPU checks) has none
        signal.signal(signal.SIGUSR1, request_stop)
    if rank == 0:
        stop.unlink(missing_ok=True)
        cfg.dump(run / "config.json")
    data_dir = Path(cfg.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    train, val, test = (Shards(data_dir, split) for split in ("train", "val", "test"))
    steps = cfg.tokens // (cfg.batch_seqs * cfg.seq)
    if steps * cfg.batch_seqs > train.windows(cfg.seq):
        raise ValueError(
            f"run needs {steps * cfg.batch_seqs} windows but only {train.windows(cfg.seq)} exist"
        )
    order = Order(train.windows(cfg.seq), cfg.seed)
    model = arms.construct(
        cfg,
        sparse_moe=not cfg.dense_moe_benchmark,
        indexer_loss=cfg.arch == "deepseek",
    )
    info = arms.initialize(cfg, model)
    if cfg.arch == "deepseek" and not cfg.dense_moe_benchmark:
        arms.assert_sparse_matches_dense(model)
    model.to(device)
    stacks = model.blocks if cfg.arch == "llama" else list(model.enc) + list(model.dec)
    if cfg.act_ckpt:
        from torch.distributed._composable import checkpoint   # composable: keeps parameter names

        for block in stacks:
            checkpoint(block)
    if cfg.compile:
        for block in stacks:
            block.compile()
    if world > 1:
        if cfg.parallel == "fsdp" and device.type == "cuda":
            from torch.distributed._composable.fsdp import (
                MixedPrecisionPolicy,
                fully_shard,
            )

            stacks = (
                model.blocks
                if cfg.arch == "llama"
                else list(model.enc) + list(model.dec)
            )
            policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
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
    groups = arms.make_groups(cfg, group_model, info)
    optimizer = torch.optim.AdamW(groups, fused=device.type == "cuda")
    initial_lrs = [group["lr"] for group in optimizer.param_groups]
    start_step, elapsed = _load(run / "ckpt", model, optimizer, rank)
    hosts = [None] * world
    if world > 1:
        dist.all_gather_object(hosts, socket.gethostname())
    else:
        hosts = [socket.gethostname()]
    started = time.monotonic()
    log_path = run / "log.jsonl"
    total_params, nonembedding = arms.parameter_counts(model)
    if rank == 0:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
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
                "parallel_runtime": (
                    "fsdp" if cfg.parallel == "fsdp" and device.type == "cuda"
                    else "ddp" if world > 1 else "single"
                ),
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
                    torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ),
                ):
                    logits = model(inputs)
                    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
                    indexer_loss = logits.new_zeros(())
                    for module in model.modules():
                        if hasattr(module, "indexer_kl") and module.indexer_kl is not None:
                            indexer_loss = indexer_loss + module.indexer_kl
                ((loss + indexer_loss) / accumulation).backward()
                losses.append(loss.detach())
                indexer_losses.append(indexer_loss.detach())
            mean_loss = torch.stack(losses).mean()
            mean_indexer_loss = torch.stack(indexer_losses).mean()
            if world > 1:
                dist.all_reduce(mean_loss)
                dist.all_reduce(mean_indexer_loss)
                mean_loss /= world
                mean_indexer_loss /= world
            if not torch.isfinite(mean_loss):
                diverged = step
                break
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.clip if cfg.clip is not None else float("inf")
            )
            optimizer.step()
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
                gpu_seconds = elapsed + (now - started) * world
                _save(run / "ckpt", model, optimizer, step + 1, gpu_seconds, rank, world)
                if rank == 0:
                    _log(
                        log_path,
                        {
                            "kind": "ckpt",
                            "step": step + 1,
                            "reason": "stop" if decision == 2 else "timer",
                        },
                    )
                if decision == 2:
                    if rank == 0:
                        (run / "REQUEUE").touch()    # torchrun turns this exit 3 into 1; run.sbatch reads the marker
                    return 3
                last_ckpt = now
    except torch.OutOfMemoryError:
        if cfg.stage != "bench":
            raise
        if rank == 0:
            final = _final_config(cfg)
            final.update(finished=False, oom=True, steps=0)
            (run / "final.json").write_text(json.dumps(final, indent=2) + "\n")
        return 0
    gpu_seconds = elapsed + (time.monotonic() - started) * world
    if diverged is None:
        _save(run / "ckpt", model, optimizer, steps, gpu_seconds, rank, world)
        val_loss, val_tokens = _evaluate(
            model, val, cfg.seq, cfg.final_eval_tokens, cfg.micro_seqs, device, world
        )
        test_loss, test_tokens = _evaluate(
            model, test, cfg.seq, cfg.final_eval_tokens, cfg.micro_seqs, device, world
        )
        if rank == 0:
            _log(log_path, {"kind": "ckpt", "step": steps, "reason": "final"})
            _log(
                log_path,
                {
                    "kind": "eval",
                    "step": steps,
                    "split": "val",
                    "loss": val_loss,
                    "tokens": val_tokens,
                },
            )
            _log(
                log_path,
                {
                    "kind": "eval",
                    "step": steps,
                    "split": "test",
                    "loss": test_loss,
                    "tokens": test_tokens,
                },
            )
    else:
        val_loss = test_loss = None
    if rank == 0:
        final = _final_config(cfg)
        final.update(
            steps=steps,
            params=total_params,
            nonembedding_params=nonembedding,
            val_loss=val_loss,
            test_loss=test_loss,
            diverged=diverged,
            gpu_seconds=gpu_seconds,
            finished=diverged is None,
            tokens_per_s=latest_tokens_per_s,
            mfu=(
                latest_tokens_per_s * arms.flops_per_token(cfg, model)
                / (world * 989e12)
                if latest_tokens_per_s is not None else None
            ),
            max_mem_gb=max_mem,
        )
        (run / "final.json").write_text(
            json.dumps(final, indent=2, sort_keys=True) + "\n"
        )
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m experiments.release.train CONFIG.json")
    raise SystemExit(main(sys.argv[1]))
