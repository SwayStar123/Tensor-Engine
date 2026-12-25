"""Warmup-clock runs. `python run.py pilot|main OUT.json`: one JSON record per (cell, role, W, seed); lr_p = 0 skips role P."""
import itertools
import json
import math
import multiprocessing as mp
import sys
import time

import torch
import torch.nn.functional as F

from model import SEQ, VOCAB, Setup

K0, B0, W0 = 200, 4, 16
BETA1 = 0.9
CAP = math.log(VOCAB)
GRID = {K0: (0, 5, 10, 20, 40, 80), 4 * K0: (0, 5, 10, 20, 40, 80, 160, 320)}
SETUP = None


def source():
    return torch.randn(VOCAB, 4, VOCAB, generator=torch.Generator().manual_seed(12345)) * 2.0


def sample(table, count, generator):
    ids = torch.randint(0, VOCAB, (count, 2), generator=generator)
    for _ in range(SEQ + 1):
        logits = table[ids[:, -1], ids[:, -2] % 4]
        ids = torch.cat([ids, torch.multinomial(logits.softmax(-1), 1, generator=generator)], 1)
    return ids[:, 2:]


def factor(role, step, warmup, steps):
    """The lr factor at 0-based `step`."""
    if role == "ent":
        return math.sqrt(math.tanh((1 - BETA1) * (step + 1) / 2))
    ramp = min(1.0, (step + 1) / warmup) if warmup else 1.0
    if role == "S":
        return ramp
    progress = max(0.0, (step + 1 - warmup) / max(1, steps - warmup))
    return ramp * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def run(job):
    global SETUP
    torch.set_num_threads(1)
    if SETUP is None:
        SETUP = Setup()
    start = time.time()
    table = source()
    held_out = sample(table, 1024, torch.Generator().manual_seed(999))
    model, optimizer = SETUP.build(job["width"], job["seed"], job["lr"], betas=(BETA1, 0.99))
    peaks = [group["lr"] for group in optimizer.param_groups]
    data = sample(table, job["steps"] * job["batch"], torch.Generator().manual_seed(1000 + job["seed"]))
    worst = 0.0
    for step in range(job["steps"]):
        scale = factor(job["role"], step, job["warmup"], job["steps"])
        for group, peak in zip(optimizer.param_groups, peaks):
            group["lr"] = peak * scale
        tokens = data[step * job["batch"]:(step + 1) * job["batch"]]
        optimizer.zero_grad()
        loss = F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
        if not torch.isfinite(loss):
            break
        worst = max(worst, loss.item())
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final = F.cross_entropy(model(held_out[:, :-1]).flatten(0, 1), held_out[:, 1:].flatten()).item()
    raw = final
    if not math.isfinite(final) or final > CAP:
        final = CAP
    return {**job, "loss": final, "raw_loss": repr(raw), "max_train_loss": worst, "seconds": time.time() - start,
            "engine_warnings": SETUP.warnings}


def pilot_jobs():
    jobs = []
    for k, seed in itertools.product(range(8), (100, 101, 102)):
        base = {"batch": B0, "width": W0, "steps": K0, "seed": seed, "lr": 1e-3 * 2 ** k}
        jobs += [{**base, "role": "P", "warmup": 0}, {**base, "role": "S", "warmup": 0},
                 {**base, "role": "S", "warmup": 40}]
    return jobs


def main_jobs(lr_p, lr_s):
    jobs = []
    for bm, wm, km, seed in itertools.product((1, 4, 16), (1, 2, 8), (1, 4), (0, 1, 2)):
        base = {"batch": B0 * bm, "width": W0 * wm, "steps": K0 * km, "seed": seed}
        for warmup in GRID[K0 * km]:
            jobs += [{**base, "role": "P", "warmup": warmup, "lr": lr_p}] if lr_p else []
            jobs.append({**base, "role": "S", "warmup": warmup, "lr": lr_s})
        jobs.append({**base, "role": "ent", "warmup": 0, "lr": lr_s})
    return sorted(jobs, key=lambda job: -job["batch"] * job["width"] ** 1.5 * job["steps"])


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    jobs = pilot_jobs() if mode == "pilot" else main_jobs(float(sys.argv[3]), float(sys.argv[4]))
    records = []
    with mp.Pool(4) as pool:
        for record in pool.imap_unordered(run, jobs):
            records.append(record)
            if len(records) % 50 == 0:
                print(len(records), len(jobs), flush=True)
                json.dump(records, open(out, "w"))
    json.dump(sorted(records, key=lambda r: (r["batch"], r["width"], r["steps"], r["role"], r["warmup"], r["lr"], r["seed"])),
              open(out, "w"), indent=0)
