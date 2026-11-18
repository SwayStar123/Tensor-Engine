"""Batch / duration regime test of the engine's SDE lr rule (PREREGISTRATION.md). The engine arm (`ER`: engine init and
per-group rules at the run's batch and tokens, one base c) of `research/absolute_lr_adam` on dense, with the batch,
steps and schedule as data, plus the gradient noise scale along a run.

Variant names: b<batch>_s<steps>_<schedule>, schedule cw (2% warmup, cosine to 10%: the replication's), cn (cosine, no
warmup), kw (2% warmup, then constant). b16_s400_cw trains bit-identically to `dense`.

    PYTHONPATH=<cl-131-demos> P131_DATA=<tinyshakespeare> python regime.py train VARIANT LOG2C SEED
    ... python regime.py probe VARIANT LOG2C SEED       # noise scale at 0, 1/4, 1/2, 1 of the run
    ... python regime.py rules VARIANT [VARIANT ...]    # the engine's coefficients there
"""
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "absolute_lr_adam"))
import common  # noqa: E402
import engine_arm  # noqa: E402

SCHEDULES = ("cw", "cn", "kw")
PROBE_FRACS = (0.0, 0.25, 0.5, 1.0)
PROBE_MB, PROBE_N = 8, 128          # noise-scale estimate: 128 minibatches of 8 sequences (1024 sequences)
engine_arm.TRAINING_KEYS = (*engine_arm.TRAINING_KEYS, "schedule")
common.DEFAULTS["schedule"] = "cw"


def name(batch, steps, schedule="cw"):
    return f"b{batch}_s{steps}_{schedule}"


def register(variant):
    b, s, sched = variant.split("_")
    if sched not in SCHEDULES:
        raise ValueError(f"schedule {sched!r} not in {SCHEDULES}")
    common.VARIANTS[variant] = {"batch": int(b[1:]), "steps": int(s[1:]), "schedule": sched}
    return variant


def lr_factor(step, steps, schedule):
    """Per-step lr over the base: cw is `common.lr_at` itself (bit-identical to the replication)."""
    if schedule == "cw":
        return common.lr_at(step, 1.0, steps)
    w = max(1, int(common.dc.WARMUP_FRAC * steps))
    if schedule == "kw":
        return (step + 1) / w if step < w else 1.0
    t = step / max(1, steps - 1)
    return common.dc.FINAL_FRAC + (1 - common.dc.FINAL_FRAC) * 0.5 * (1 + math.cos(math.pi * t))


def noise_scale(model, seed, at):
    """B_simple = tr(Sigma) / |G|^2 per sequence (McCandlish et al. 2018), from PROBE_N minibatches of PROBE_MB
    sequences on a generator independent of training; also |G|^2 and tr(Sigma) (unbiased)."""
    gen = torch.Generator().manual_seed(30_000 + 1000 * seed + at)
    params = [p for p in model.parameters() if p.requires_grad]
    total = [torch.zeros_like(p) for p in params]
    sq = 0.0
    for _ in range(PROBE_N):
        x, y = common.batch(gen, PROBE_MB)
        grads = torch.autograd.grad(common.ce(model(x), y), params)
        sq += sum(float((g.double() ** 2).sum()) for g in grads)
        for t, g in zip(total, grads):
            t.add_(g)
    mean_sq = sum(float(((t.double() / PROBE_N) ** 2).sum()) for t in total)
    # E|g_b|^2 = |G|^2 + tr(S)/b over minibatches of b; the mean over n of them: |G|^2 + tr(S)/(n b)
    tr = (sq / PROBE_N - mean_sq) * PROBE_N / (PROBE_N - 1) * PROBE_MB
    g2 = mean_sq - tr / (PROBE_N * PROBE_MB)
    return {"G2": g2, "trS": tr, "B_simple": tr / g2 if g2 > 0 else float("inf")}


def val_loss(model, xv, yv):
    with torch.no_grad():
        return sum(common.ce(model(xv[i:i + 64]), yv[i:i + 64]).item() for i in range(0, len(xv), 64)) / (len(xv) // 64)


def train(variant, log2c, seed, probe=False):
    """`run.run("ER", ...)` with the variant's schedule; with ``probe`` the noise scale at PROBE_FRACS of the run."""
    torch.set_num_threads(1)
    sp = common.spec(variant)
    lr = 2.0 ** log2c
    model, groups = engine_arm.build(variant, seed, lr, "rules")
    gen = torch.Generator().manual_seed(seed)
    xv, yv = common.val_set()
    t0 = time.time()
    out = dict(kind="ER", arch=variant, lr=lr, seed=seed)
    opt = common.optimizer(variant, groups)
    base = [gp["lr"] for gp in opt.param_groups]
    at = {round(f * sp["steps"]): f for f in PROBE_FRACS} if probe else {}
    probes = []
    for s in range(sp["steps"] + 1):
        if s in at:
            probes.append(dict(frac=at[s], step=s, train_tokens=s * sp["batch"] * common.dc.SEQ,
                               val=val_loss(model, xv, yv), **noise_scale(model, seed, s)))
        if s == sp["steps"]:
            break
        for gp, b in zip(opt.param_groups, base):
            gp["lr"] = b * (lr_factor(s, sp["steps"], sp["schedule"]) / sp["lr_unit"])
        x, y = common.batch(gen, sp["batch"])
        opt.zero_grad()
        loss = common.ce(model(x), y)
        if not torch.isfinite(loss):
            return dict(out, val=float("inf"), diverged=True)
        loss.backward()
        opt.step()
    out.update(val=val_loss(model, xv, yv), secs=time.time() - t0)
    if probe:
        out["probes"] = probes
    return out


def rules(variant):
    """The engine arm's per-group lr, eps, weight decay and betas at the variant's batch and tokens (base c = 1)."""
    a = engine_arm.arm(variant)
    model = common.make_model(variant, 1)
    groups = a.groups(model, dict.fromkeys(a.stepped(), 1.0))
    return {g["engine"]: {k: g[k] for k in ("lr", "eps", "weight_decay", "betas")} for g in groups}


def stated(variant):
    """The assumptions the engine arm's rules rest on (names and statements)."""
    a = engine_arm.arm(variant)
    seen = {}
    for rule in a.rules.values():
        for s in getattr(rule, "assumes", ()) or ():
            seen.setdefault(s.name, s.statement)
    return seen


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd in ("train", "probe"):
        print(json.dumps(train(register(rest[0]), float(rest[1]), int(rest[2]), probe=cmd == "probe")), flush=True)
    elif cmd == "rules":
        for v in rest:
            print(v, json.dumps(rules(register(v))))
    elif cmd == "stated":
        for k, v in stated(register(rest[0])).items():
            print(f"- {k}: {v}")
    else:
        raise SystemExit(f"unknown command {cmd}")
