"""Release trainer.  Invoke as ``python -m experiments.release.train CONFIG``."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import arms
from .config import RunConfig
from .data import Order, Shards


def _root():
    return Path(os.environ.get("RELEASE_ROOT", Path(__file__).parents[2] / "results" / "release"))


def _log(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def _distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    return rank, world, local


def _batch(shards, order, indices, seq, device):
    values = np.stack([shards.window(int(index), seq) for index in indices])
    tensor = torch.from_numpy(values).to(device)
    return tensor[:, :-1], tensor[:, 1:]


@torch.no_grad()
def _evaluate(model, shards, seq, requested_tokens, device, world):
    model.eval()
    count = min(shards.windows(seq), math.ceil(requested_tokens / seq))
    total = torch.zeros(2, dtype=torch.float64, device=device)
    for index in range(dist.get_rank() if world > 1 else 0, count, world):
        values = torch.from_numpy(shards.window(index, seq)).to(device)[None]
        logits = model(values[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), values[:, 1:].flatten(), reduction="sum")
        total += torch.tensor((float(loss), seq), dtype=torch.float64, device=device)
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


def _save(path, model, optimizer, step, gpu_seconds):
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"step_{step}"
    target.mkdir(exist_ok=True)
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
             "gpu_seconds": gpu_seconds, "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
             "python_rng": random.getstate()}
    torch.save(state, target / "state.pt")
    temporary = path / "latest.tmp"
    temporary.write_text(target.name)
    os.replace(temporary, path / "latest")
    for old in path.glob("step_*"):
        if old != target:
            for child in old.iterdir():
                child.unlink()
            old.rmdir()


def _load(path, model, optimizer):
    latest = path / "latest"
    if not latest.exists():
        return 0, 0.0
    state = torch.load(path / latest.read_text().strip() / "state.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    return state["step"], state["gpu_seconds"]


def main(path):
    cfg = RunConfig.load(path)
    if cfg.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    rank, world, local = _distributed()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if cfg.batch_seqs % (world * cfg.micro_seqs):
        raise ValueError(f"batch_seqs {cfg.batch_seqs} must divide exactly by world*micro_seqs {world * cfg.micro_seqs}")
    root = _root()
    run = root / "runs" / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    stop = run / "STOP"
    if rank == 0:
        stop.unlink(missing_ok=True)
        cfg.dump(run / "config.json")
    data_dir = Path(cfg.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    train, val, test = (Shards(data_dir, split) for split in ("train", "val", "test"))
    steps = cfg.tokens // (cfg.batch_seqs * cfg.seq)
    if steps * cfg.batch_seqs > train.windows(cfg.seq):
        raise ValueError(f"run needs {steps * cfg.batch_seqs} windows but only {train.windows(cfg.seq)} exist")
    order = Order(train.windows(cfg.seq), cfg.seed)
    model = arms.construct(cfg)
    info = arms.initialize(cfg, model)
    if cfg.arch == "deepseek":
        arms.assert_sparse_matches_dense(model)
    model.to(device)
    if cfg.compile:
        stacks = model.blocks if cfg.arch == "llama" else list(model.enc) + list(model.dec)
        for index, block in enumerate(stacks):
            stacks[index] = torch.compile(block)
    if world > 1:
        if cfg.parallel == "fsdp":
            from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
            stacks = model.blocks if cfg.arch == "llama" else list(model.enc) + list(model.dec)
            policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            for block in stacks:
                fully_shard(block, mp_policy=policy)
            fully_shard(model, mp_policy=policy)
        else:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if device.type == "cuda" else None)
    groups = arms.make_groups(cfg, model, info)
    optimizer = torch.optim.AdamW(groups, fused=device.type == "cuda")
    initial_lrs = [group["lr"] for group in optimizer.param_groups]
    start_step, elapsed = _load(run / "ckpt", model, optimizer)
    started = time.monotonic()
    log_path = run / "log.jsonl"
    total_params, nonembedding = arms.parameter_counts(model)
    if rank == 0:
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
        _log(log_path, {"kind": "start", "config": cfg.__dict__, "flops_per_token": arms.flops_per_token(cfg, model),
                        "params": total_params, "nonembedding_params": nonembedding, "git_commit": commit,
                        "torch": torch.__version__, "cuda": torch.version.cuda, "world": world,
                        "engine": {key: info[key] for key in ("stated", "groups") if key in info},
                        "resumed_from": start_step or None})
    accumulation = cfg.batch_seqs // (world * cfg.micro_seqs)
    diverged = None
    last_ckpt = time.monotonic()
    for step in range(start_step, steps):
        scale = _schedule(step, steps, cfg.warmup_frac, cfg.final_lr_frac)
        for group, initial in zip(optimizer.param_groups, initial_lrs):
            group["lr"] = initial * scale
        optimizer.zero_grad(set_to_none=True)
        indices = order.global_batch(step, cfg.batch_seqs)
        local_indices = Order.rank_slice(indices, rank, world)
        digest = lambda values: hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()  # noqa: E731
        losses = []
        for micro in range(accumulation):
            part = local_indices[micro * cfg.micro_seqs:(micro + 1) * cfg.micro_seqs]
            inputs, targets = _batch(train, order, part, cfg.seq, device)
            sync = model.no_sync() if world > 1 and cfg.parallel == "ddp" and micro + 1 < accumulation else nullcontext()
            with sync, torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(inputs)
                loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            (loss / accumulation).backward()
            losses.append(loss.detach())
        mean_loss = torch.stack(losses).mean()
        if world > 1:
            dist.all_reduce(mean_loss)
            mean_loss /= world
        if not torch.isfinite(mean_loss):
            diverged = step
            break
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip if cfg.clip is not None else float("inf"))
        optimizer.step()
        now = time.monotonic()
        if cfg.eval_every and (step + 1) % cfg.eval_every == 0:
            val_loss, val_tokens = _evaluate(model, val, cfg.seq, cfg.eval_tokens, device, world)
            if rank == 0:
                _log(log_path, {"kind": "eval", "step": step + 1, "split": "val",
                                "loss": val_loss, "tokens": val_tokens})
        if rank == 0 and (step % 10 == 0 or step + 1 == steps):
            seconds = now - started
            _log(log_path, {"kind": "train", "step": step + 1, "tokens": (step + 1) * cfg.batch_seqs * cfg.seq,
                            "loss": float(mean_loss), "lr_scale": scale, "grad_norm": float(grad_norm),
                            "clipped": cfg.clip is not None and float(grad_norm) > cfg.clip, "seconds": seconds,
                            "tokens_per_s": (step + 1 - start_step) * cfg.batch_seqs * cfg.seq / seconds})
        if rank == 0 and step < 3:
            expected = [digest(Order.rank_slice(indices, r, world)) for r in range(world)]
            gathered = [None] * world
            if world > 1:
                dist.gather_object(digest(local_indices), gathered, dst=0)
            else:
                gathered = [digest(local_indices)]
            if gathered != expected:
                raise RuntimeError(f"data order mismatch at step {step}: {gathered} != {expected}")
            _log(log_path, {"kind": "data", "step": step, "ranks": gathered, "expected": expected})
        elif world > 1 and step < 3:
            dist.gather_object(digest(local_indices), None, dst=0)
        should_stop = torch.tensor(stop.exists() if rank == 0 else False, device=device)
        if world > 1:
            dist.all_reduce(should_stop, op=dist.ReduceOp.MAX)
        timed = cfg.ckpt_minutes > 0 and (now - last_ckpt) >= cfg.ckpt_minutes * 60
        if should_stop or timed:
            gpu_seconds = elapsed + (now - started) * world
            _save(run / "ckpt", model, optimizer, step + 1, gpu_seconds)
            if rank == 0:
                _log(log_path, {"kind": "ckpt", "step": step + 1, "reason": "stop" if should_stop else "timer"})
            if should_stop:
                return 3
            last_ckpt = now
    gpu_seconds = elapsed + (time.monotonic() - started) * world
    if diverged is None:
        _save(run / "ckpt", model, optimizer, steps, gpu_seconds)
        val_loss, val_tokens = _evaluate(model, val, cfg.seq, cfg.final_eval_tokens, device, world)
        test_loss, test_tokens = _evaluate(model, test, cfg.seq, cfg.final_eval_tokens, device, world)
        if rank == 0:
            _log(log_path, {"kind": "ckpt", "step": steps, "reason": "final"})
            _log(log_path, {"kind": "eval", "step": steps, "split": "val", "loss": val_loss, "tokens": val_tokens})
            _log(log_path, {"kind": "eval", "step": steps, "split": "test", "loss": test_loss, "tokens": test_tokens})
    else:
        val_loss = test_loss = None
    if rank == 0:
        final = {key: getattr(cfg, key) for key in
                 ("name", "stage", "arch", "arm", "width", "depth", "experts", "log2_lr", "seed", "batch_seqs", "tokens")}
        final.update(steps=steps, params=total_params, nonembedding_params=nonembedding, val_loss=val_loss,
                     test_loss=test_loss, diverged=diverged, gpu_seconds=gpu_seconds, finished=True)
        (run / "final.json").write_text(json.dumps(final, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m experiments.release.train CONFIG.json")
    raise SystemExit(main(sys.argv[1]))
