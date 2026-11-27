"""Seconds per training step and peak memory of the configs' points, for the smoke stage; no run files.

    python -m experiments.hdit_jupiter.probe CONFIG [CONFIG ...] [--threads N]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments import hdit_transfer as ht
from experiments.hdit_jupiter.config import RunConfig
from experiments.hdit_jupiter.run import log, open_slot

PROBES = "probes.jsonl"
WARMUP, TIMED = 2, 10          # steps


def probe(config: RunConfig, slot) -> dict:
    """Median step time over TIMED steps of the arm's own AdamW at the point's lr (constant), as `ht.train` steps."""
    p, point = slot.protocol, config.point
    torch.set_float32_matmul_precision(p.matmul)
    data = ht.load_data(config.data, p.val_images, p.test_images, p.device)
    setup = ht.Setup(ht.trace_engine(p), slot.derived.factors, slot.derived.branches, slot.derived.rules) if point.arm == "engine" else None
    net, optimizer = ht.make_arm(p, point.arm, point.cond, point.k * ht.LOG2_STEP, point.seed, setup)
    cuda = p.device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    seconds = []
    for step in range(WARMUP + TIMED):
        start = time.time()
        (noisy, c_noise), eps = ht.step_batch(data.images, point.seed, step, p.batch)
        loss = ht.loss_fn(net(noisy.to(p.device), c_noise.to(p.device)), eps.to(p.device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        float(loss.detach())                              # waits for the device
        seconds.append(time.time() - start)
    return {"name": config.name, "cond": list(point.cond), "step_seconds": statistics.median(seconds[WARMUP:]),
            "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    configs = [RunConfig.load(path) for path in args.configs]
    slot = open_slot(configs)
    for config in configs:
        entry = probe(config, slot)
        log(slot.out, PROBES, entry)
        print(entry, flush=True)


if __name__ == "__main__":
    main()
