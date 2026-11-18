"""kappa_model: the whole-model first-step output rate per unit base constant, measured at init (REPORT of
research/rules_model_kappa, section 1). Nothing here trains: one AdamW step from init, read on a fixed probe.

  kappa(c) = E_b rms_{probe positions, classes}( centre(z(theta_1^b(c)) - z(theta_0)) ) / c

theta_0: the arm's init (seed s); theta_1^b(c): one AdamW step (the run's optimizer, betas, eps, weight decay, per-group
lr = c x rule_g, at the peak base c, not the run's warmup fraction of it) on training minibatch b; z: logits on the 64-window validation probe, centred over classes per
position (softmax-invariant shift removed); E_b over K = 8 independent minibatches. Also the loss rate
(L(theta_0) - L(theta_1^b)) / c on the probe. float64 throughout. Arms: "global" (default init, one lr: the true arm),
"engine" (engine init and per-group rules: the ER arm).

Usage: python kappa.py WORKERS ARM:VARIANT:SEED ...  -> results/kappa.jsonl, one line per (arm, variant, seed, c)
"""
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

from common import BATCH, BETAS, EPS, WD, batch, make_model, val_set

K_BATCHES = 8
PROBE = 64
LOG2_C = [-24, -20, -16, -14, -12, *(x / 2 for x in range(-22, -9))]   # tangent check, then half octaves 2^-11..2^-5


def arm_model(arm, variant, seed):
    """(model, AdamW groups at base lr 1) in float64."""
    if arm == "global":
        model = make_model(variant, seed)
        groups = [{"params": list(model.parameters()), "lr": 1.0, "betas": BETAS, "eps": EPS, "weight_decay": WD}]
    else:
        from engine_arm import build
        model, groups = build(variant, seed, 1.0, "rules")
    model.double()
    return model, groups


def centred_logits(model, x):
    z = model(x)
    return z - z.mean(-1, keepdim=True)


def run(arm, variant, seed):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, groups = arm_model(arm, variant, seed)
    theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    xv, yv = (t[:PROBE] for t in val_set())
    gen = torch.Generator().manual_seed(20_000 + seed)
    batches = [batch(gen, BATCH) for _ in range(K_BATCHES)]
    with torch.no_grad():
        z0 = centred_logits(model, xv)
        loss0 = F.cross_entropy(z0.flatten(0, 1), yv.flatten()).item()
    out = []
    for log2c in LOG2_C:
        c = 2.0 ** log2c
        logit, loss = [], []
        for x, y in batches:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.copy_(theta0[n])
            opt = torch.optim.AdamW([{**g, "lr": c * g["lr"]} for g in groups])
            model.zero_grad()
            F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
            opt.step()
            with torch.no_grad():
                z1 = centred_logits(model, xv)
                logit.append((z1 - z0).pow(2).mean().sqrt().item() / c)
                loss.append((loss0 - F.cross_entropy(z1.flatten(0, 1), yv.flatten()).item()) / c)
        mean = sum(logit) / len(logit)
        sd = math.sqrt(sum((v - mean) ** 2 for v in logit) / (len(logit) - 1))
        out.append(dict(arm=arm, arch=variant, seed=seed, log2c=log2c, kappa=mean, kappa_sd=sd,
                        kappa_loss=sum(loss) / len(loss), loss0=loss0))
    return out


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "kappa.jsonl")


def done():
    rows = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    return {(r["arm"], r["arch"], r["seed"]) for r in rows}


def key(job):
    arm, variant, seed = job.split(":")
    return arm, variant, int(seed)


def one(job):
    p = subprocess.run([sys.executable, __file__, "--one", *job.split(":")], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{job}: {p.stderr[-500:]}")
    with open(OUT, "a") as f:
        f.write(p.stdout)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        for row in run(sys.argv[2], sys.argv[3], int(sys.argv[4])):
            print(json.dumps(row))
    else:
        have = done()
        jobs = [j for j in sys.argv[2:] if key(j) not in have]
        with ThreadPoolExecutor(int(sys.argv[1])) as ex:
            list(ex.map(one, jobs))
        print("done kappa", len(jobs))
