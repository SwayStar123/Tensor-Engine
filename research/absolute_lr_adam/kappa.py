"""kappa_model: the whole-model first-step output rate per unit base constant, measured at init (REPORT of
research/rules_model_kappa, section 1). Nothing here trains: one AdamW step from init, read on a fixed probe.

  kappa(c) = E_b rms_{probe positions, classes}( centre(z(theta_1^b(c)) - z(theta_0)) ) / c

theta_0: the arm's init (seed s); theta_1^b(c): one AdamW step (the run's optimizer, betas, eps, weight decay, per-group
lr = c x rule_g, at the peak base c, not the run's warmup fraction of it) on training minibatch b; z: logits on the 64-window validation probe, centred over classes per
position (softmax-invariant shift removed); E_b over K = 8 independent minibatches. Also the loss rate
(L(theta_0) - L(theta_1^b)) / c on the probe. float64 throughout. Arms: "global" (default init, one lr: the true arm),
"engine" (engine init and per-group rules: the ER arm). The minibatches have the variant's training batch size and the
step is the variant's optimizer (`common.optimizer`) at lr c x the group's lr (which carries the spec's lr_unit).

--curvature (research/model_kappa_replication): per minibatch, the step per unit c u = (theta_1(1) - theta_0) (exactly
linear in c), its tangent loss rate -<grad L, u>, the total curvature u^T H u of the probe loss (double backward) and its
Gauss-Newton part (J u)^T H_z (J u) (forward-mode J u); results/curvature.jsonl, one line per (arm, variant, seed).
--grid replication: half octaves 2^-11..2^-5 only.

Usage: python kappa.py WORKERS [--grid replication] [--curvature] ARM:VARIANT:SEED ...  -> $RESULTS_DIR (default
results/)/kappa.jsonl, one line per (arm, variant, seed, c)
"""
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

from torch.func import functional_call, jvp

import common
from common import BETAS, EPS, WD, batch, make_model, spec, val_set

K_BATCHES = 8
PROBE = 64
LOG2_C = [-24, -20, -16, -14, -12, *(x / 2 for x in range(-22, -9))]   # tangent check, then half octaves 2^-11..2^-5
GRIDS = {"first": LOG2_C, "replication": [x / 2 for x in range(-22, -9)]}


def arm_model(arm, variant, seed):
    """(model, AdamW groups at base lr 1) in float64."""
    if arm == "global":
        model = make_model(variant, seed)
        groups = [{"params": list(model.parameters()), "lr": spec(variant)["lr_unit"], "betas": BETAS, "eps": EPS,
                   "weight_decay": WD}]
    else:
        from engine_arm import build
        model, groups = build(variant, seed, 1.0, "rules")
    model.double()
    return model, groups


def centred_logits(model, x):
    z = model(x)
    return z - z.mean(-1, keepdim=True)


def setup(arm, variant, seed):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, groups = arm_model(arm, variant, seed)
    theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    gen = torch.Generator().manual_seed(20_000 + seed)
    batches = [batch(gen, spec(variant)["batch"]) for _ in range(K_BATCHES)]
    return model, groups, theta0, batches


def first_step(model, groups, theta0, variant, c, x, y):
    """theta_0 -> one step of the variant's optimizer at base c on minibatch (x, y), in place."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(theta0[n])
    opt = common.optimizer(variant, [{**g, "lr": c * g["lr"]} for g in groups])
    model.zero_grad()
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    opt.step()


def run(arm, variant, seed, grid):
    model, groups, theta0, batches = setup(arm, variant, seed)
    xv, yv = (t[:PROBE] for t in val_set())
    with torch.no_grad():
        z0 = centred_logits(model, xv)
        loss0 = F.cross_entropy(z0.flatten(0, 1), yv.flatten()).item()
    out = []
    for log2c in grid:
        c = 2.0 ** log2c
        logit, loss = [], []
        for x, y in batches:
            first_step(model, groups, theta0, variant, c, x, y)
            with torch.no_grad():
                z1 = centred_logits(model, xv)
                logit.append((z1 - z0).pow(2).mean().sqrt().item() / c)
                loss.append((loss0 - F.cross_entropy(z1.flatten(0, 1), yv.flatten()).item()) / c)
        mean = sum(logit) / len(logit)
        sd = math.sqrt(sum((v - mean) ** 2 for v in logit) / (len(logit) - 1))
        out.append(dict(arm=arm, arch=variant, seed=seed, log2c=log2c, kappa=mean, kappa_sd=sd,
                        kappa_loss=sum(loss) / len(loss), loss0=loss0))
    return out


def curvature(arm, variant, seed):
    """Per-batch means of the tangent loss rate, u^T H u and (J u)^T H_z (J u) on the probe (module docstring)."""
    model, groups, theta0, batches = setup(arm, variant, seed)
    xv, yv = (t[:PROBE] for t in val_set())
    names = list(theta0)

    def loss_of(params):
        z = functional_call(model, params, (xv,))
        return F.cross_entropy(z.flatten(0, 1), yv.flatten())

    rate, total, gn = [], [], []
    for x, y in batches:
        first_step(model, groups, theta0, variant, 1.0, x, y)
        u = {n: p.detach() - theta0[n] for n, p in model.named_parameters()}
        params = {n: theta0[n].clone().requires_grad_(True) for n in names}
        g = torch.autograd.grad(loss_of(params), [params[n] for n in names], create_graph=True)
        gu = sum((gi * u[n]).sum() for gi, n in zip(g, names))
        hu = torch.autograd.grad(gu, [params[n] for n in names])
        rate.append(-gu.item())
        total.append(sum((h * u[n]).sum() for h, n in zip(hu, names)).item())
        with torch.no_grad():
            z0, a = jvp(lambda p: functional_call(model, p, (xv,)), (theta0,), (u,))
            prob = z0.softmax(-1)
            gn.append(((prob * a * a).sum(-1) - (prob * a).sum(-1) ** 2).mean().item())
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    return [dict(arm=arm, arch=variant, seed=seed, rate=mean(rate), curvature=mean(total), gauss_newton=mean(gn),
                 per_batch=dict(rate=rate, curvature=total, gauss_newton=gn))]


RESULTS = os.environ.get("RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
OUT = os.path.join(RESULTS, "curvature.jsonl" if "--curvature" in sys.argv else "kappa.jsonl")


def done():
    rows = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    return {(r["arm"], r["arch"], r["seed"]) for r in rows}


def key(job):
    arm, variant, seed = job.split(":")
    return arm, variant, int(seed)


def one(job, flags):
    p = subprocess.run([sys.executable, __file__, *flags, "--one", *job.split(":")], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{job}: {p.stderr[-500:]}")
    with open(OUT, "a") as f:
        f.write(p.stdout)


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = []
    if "--curvature" in args:
        args.remove("--curvature")
        flags.append("--curvature")
    grid = "first"
    if "--grid" in args:
        i = args.index("--grid")
        grid = args[i + 1]
        flags += args[i:i + 2]
        del args[i:i + 2]
    if args[0] == "--one":
        arm, variant, seed = args[1], args[2], int(args[3])
        rows = curvature(arm, variant, seed) if "--curvature" in flags else run(arm, variant, seed, GRIDS[grid])
        for row in rows:
            print(json.dumps(row))
    else:
        have = done()
        jobs = [j for j in args[1:] if key(j) not in have]
        with ThreadPoolExecutor(int(args[0])) as ex:
            list(ex.map(lambda j: one(j, flags), jobs))
        print("done", OUT, len(jobs))
