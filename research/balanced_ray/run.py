"""Training, probes and the run cache for the P136 balanced-ray experiment (`PREREG.md`).

A configuration is (cell, emb multiplier m, shared base D, seed, batch seed, planted scale s). Every non-embedding
parameter trains at lr D and the embedding at m * D (P132's uniform ray times an embedding multiplier); at the
testbed's own width every engine rule factor is 1, so m = 1 is the engine's shared base constant. ``planted`` s stores
the embedding as W / s and multiplies it by s in the forward pass: the function is unchanged and the embedding's
function-space step is s times its lr, so the optimum in m moves by exactly 1 / s. ``lam`` = True replaces the
per-group lrs by B's full balanced ray (per tensor, `LAMBDA_RAY`).

    CORPUS_ROOT=<checkout of b984aea> python run.py <jobs.json>      # one job list, run sequentially
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

import tiny

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
STEPS = 300


def lambda_factor(name, p):
    """B's local coherent gain relative to a 64-fan-in matrix behind RMSNorm (P136 fable, sec. 4.3, alpha = 1):
    embedding and per-head bias / scalar tensors 51, short convs 16, mlp_out 0.33, every other matrix 1."""
    if name.startswith("emb"):
        return 51.1
    if name.endswith("_conv"):
        return 16.0
    if name.endswith(("a_bias", "f_bias", ".A")):
        return 51.1
    if ".mlp.down" in name:
        return 0.33
    return 1.0


def train(arch, data, D, m=1.0, seed=0, batch_seed=None, planted=1.0, lam=False, steps=STEPS):
    tr, val = data
    model = tiny.build(arch, seed)
    if planted != 1.0:
        with torch.no_grad():
            model.emb.weight.div_(planted)
        inner = model.emb.forward
        model.emb.forward = lambda x: planted * inner(x)
    if lam:
        lrs = {n: D * lambda_factor(n, p) for n, p in model.named_parameters()}
    else:
        lrs = {n: D * (m if tiny.group_of(n) == "emb" else 1.0) for n, _ in model.named_parameters()}
    params = dict(model.named_parameters())
    opt = torch.optim.Adam([{"params": [params[n]], "lr": lrs[n], "base": lrs[n]} for n in params],
                           betas=(0.9, 0.95), eps=1e-8)
    bseed = 1000 + seed if batch_seed is None else batch_seed
    for t, (x, y) in enumerate(tiny.batches(tr, steps, tiny.BATCH, bseed)):
        s = tiny.schedule(t, steps)
        for pg in opt.param_groups:
            pg["lr"] = pg["base"] * s
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return tiny.evaluate(model, val)


def secant_movement(model, data, lr_by_group, dtype, nprobe=4, seed=777):
    """P132's finite-step probe in ``dtype``: RMS logit change of group g's first bias-corrected Adam step (the sign
    of the minibatch gradient) at lr ``lr_by_group[g]``, other groups frozen. Norms keep their default eps, which is
    ``torch.finfo(dtype).eps``: float32 is the training map."""
    import copy
    m = copy.deepcopy(model).to(dtype)
    params = dict(m.named_parameters())
    probes = list(tiny.batches(data[0], nprobe, tiny.BATCH, seed))
    dirs = []
    for x, y in probes:
        m.zero_grad()
        F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward()
        dirs.append({n: -params[n].grad.sign() for n in params})
    out = {}
    with torch.no_grad():
        for g, lr in lr_by_group.items():
            sel = [n for n in params if tiny.group_of(n) == g]
            acc = 0.0
            for (x, _), d in zip(probes, dirs):
                base = m(x)
                for n in sel:
                    params[n].add_(lr * d[n])
                acc += (m(x) - base).pow(2).mean().item()
                for n in sel:
                    params[n].sub_(lr * d[n])
            out[g] = math.sqrt(acc / len(probes))
    return out


def equal_movement_multiplier(arch, data, D, dtype):
    """The equal-movement account on the embedding axis: the m whose first embedding step at m * D moves the logits as
    much as the median non-embedding group's first step at D (log-bisection), at init (seed 0)."""
    model = tiny.build(arch, 0)
    groups = sorted({tiny.group_of(n) for n, _ in model.named_parameters()} - {"emb"})
    mv = secant_movement(model, data, {g: D for g in groups}, dtype)
    target = sorted(mv.values())[len(mv) // 2]
    lo, hi = 1e-3, 1e3
    for _ in range(30):
        mid = math.sqrt(lo * hi)
        if secant_movement(model, data, {"emb": mid * D}, dtype)["emb"] > target:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi), target, mv


def key(job):
    return json.dumps({k: job[k] for k in sorted(job) if k != "tag"})


def done_keys():
    out = set()
    if os.path.isdir(RAW):
        for f in os.listdir(RAW):
            if f.endswith(".jsonl"):
                out |= {key(json.loads(line)["job"]) for line in open(os.path.join(RAW, f))}
    return out


def main(path):
    jobs = json.load(open(path))
    os.makedirs(RAW, exist_ok=True)
    out = os.path.join(RAW, os.path.basename(path).replace(".json", ".jsonl"))
    done = done_keys()
    data = {}
    for job in jobs:
        if key(job) in done:
            continue
        arch, ds = job["cell"].split("_")
        if ds not in data:
            data[ds] = tiny.corpus(ds)
        loss = train(arch, data[ds], job["D"], job.get("m", 1.0), job["seed"], job.get("batch_seed"),
                     job.get("planted", 1.0), job.get("lam", False))
        with open(out, "a") as f:
            f.write(json.dumps({"job": job, "loss": loss}) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
