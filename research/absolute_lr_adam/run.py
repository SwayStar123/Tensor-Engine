"""One training run; prints one JSON line. Same data order, schedule, AdamW betas / eps / wd as the referee's ladder
(`pro_answers/verify/p131_checks/demo_run.py`), on any variant of `common.VARIANTS`.

kinds:
  true  the network, AdamW (one global lr)
  F1    frozen features (linearised at init), true CE, real AdamW
  F2    F1 with P0 = 1/sqrt(v0) frozen at init (the referee's F2)
  F2B   F1 with Adam's bounded mean-field response u = m_hat / sqrt(m_hat^2 + s0^2): v tracks the current mean
        gradient (state-carrying through m_hat), the minibatch-noise variance s0^2 is frozen at init (README.md, (R))
  PD<m> the deterministic (noise-free) frozen-feature dynamics on a fixed pilot of m sequences, full-batch, with the
        same response (s0 from training-batch noise): the mean-field ODE of F2B, discretised by the same schedule
  F3B   F2B with the CE replaced by its GGN quadratic at init (the referee's F3 with the bounded response); read out
        on the quadratic (val_quad, the referee's F3 metric) and on the true CE (val)
  EK    the network in the engine arm (engine init, per-group rules, `engine_arm.py`), group constants c_g = D/kappa_g,
        D = lr * KAPPA_UNIT (so that lr is the dense reference's tok.weight lr): predictor (b)
  ER    the engine arm with every c_g = lr (the engine's per-group rules at one shared base): (b)'s fallback
  PG<m> PD<m> with the response saturated per tensor instead of per coordinate (`group_response`): the response the
        logit-space construction (`logit_ode.py`) can carry, run in parameter space as its check
"""
import argparse
import json
import math
import time

import torch

from common import BATCH, BETAS, EPS, STEPS, WD, Frozen, batch, ce, lr_at, make_model, pilot_set, spec, val_set
import common
from demo_run import quad_loss  # noqa: E402  (on the path through common)

KAPPA_UNIT = 43.7548   # the dense reference's tok.weight kappa (results/engine_table.json): EK's lr unit
NOISE_BATCHES = 128   # init minibatches estimating the per-coordinate gradient mean and noise variance


def init_moments(model, seed, k):
    """Per coordinate (E g, E g^2) over k training minibatches at init (generator 10_000 + seed, as the referee's)."""
    gen = torch.Generator().manual_seed(10_000 + seed)
    m1 = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    m2 = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    for _ in range(k):
        x, y = batch(gen, BATCH)
        model.zero_grad()
        ce(model(x), y).backward()
        for n, p in model.named_parameters():
            m1[n] += p.grad / k
            m2[n] += p.grad ** 2 / k
    return m1, m2


def frozen_precond(model, seed):
    """The referee's F2 preconditioner, verbatim: P0 = 1/(sqrt(v0)+eps) from 32 batches; unhit coordinates get the
    tensor's largest finite P."""
    _, v = init_moments(model, seed, 32)
    out = {}
    for n, v0 in v.items():
        P = 1.0 / (v0.sqrt() + EPS)
        hit = v0 > 0
        out[n] = torch.where(hit, P, P[hit].max()) if hit.any() and not hit.all() else P
    return out


def noise_var(model, seed):
    """s0^2: the per-coordinate minibatch-noise variance at init (unbiased over NOISE_BATCHES). Coordinates with zero
    variance (input-embedding rows of characters never sampled) get their tensor's median nonzero variance."""
    m1, m2 = init_moments(model, seed, NOISE_BATCHES)
    out, unhit = {}, 0
    for n in m1:
        s2 = (m2[n] - m1[n] ** 2).clamp_min(0) * NOISE_BATCHES / (NOISE_BATCHES - 1)
        zero = s2 <= 0
        if zero.any() and not zero.all():
            s2 = torch.where(zero, s2[~zero].median(), s2)
            unhit += int(zero.sum())
        out[n] = s2
    return out, unhit


def response(mh, s2):
    """Adam's stationary normalised update E[m/sqrt v] for a mean mh under noise variance s2: v ~ mh^2 + s2."""
    return mh / ((mh * mh + s2).sqrt() + EPS)


def group_response(mh, s2):
    """Per-tensor bounded response: the linear response mh/s0 scaled by 1/sqrt(1 + mean((mh/s0)^2)) over the tensor."""
    z = mh / s2.sqrt()
    return z / (1 + z.pow(2).mean()).sqrt()


def kind_label(name):
    return ".".join(name.split(".")[2:]) if name.startswith("blocks.") else name


def run(kind, variant, lr, seed):
    torch.set_num_threads(1)
    model = make_model(variant, seed)
    gen = torch.Generator().manual_seed(seed)
    xv, yv = val_set()
    t0 = time.time()
    out = dict(kind=kind, arch=variant, lr=lr, seed=seed)
    if kind in ("true", "EK", "ER"):
        sp = spec(variant)
        if kind == "true":
            groups = [{"params": list(model.parameters()), "lr": lr * sp["lr_unit"], "betas": BETAS, "eps": EPS,
                       "weight_decay": WD}]
        else:
            from engine_arm import build
            model, groups = build(variant, seed, lr * KAPPA_UNIT if kind == "EK" else lr,
                                  "kappa" if kind == "EK" else "rules")
        opt = common.optimizer(variant, groups)
        base = [gp["lr"] for gp in opt.param_groups]
        for s in range(sp["steps"]):
            for gp, b in zip(opt.param_groups, base):
                gp["lr"] = b * (common.lr_at(s, 1.0, sp["steps"]) / sp["lr_unit"])
            x, y = batch(gen, sp["batch"])
            opt.zero_grad()
            loss = ce(model(x), y)
            if not torch.isfinite(loss):
                return dict(out, val=float("inf"), diverged=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = sum(ce(model(xv[i:i + 64]), yv[i:i + 64]).item() for i in range(0, len(xv), 64)) / (len(xv) // 64)
        return dict(out, val=val, secs=time.time() - t0)

    fz = Frozen(model)
    d = {n: torch.zeros_like(p, requires_grad=True) for n, p in fz.p0.items()}
    P = frozen_precond(model, seed) if kind == "F2" else None
    S2 = None
    if kind in ("F2B", "F3B") or kind[:2] in ("PD", "PG"):
        S2, out["unhit"] = noise_var(model, seed)
    pilot = pilot_set(int(kind[2:])) if kind[:2] in ("PD", "PG") else None
    t_setup = time.time() - t0
    m = {n: torch.zeros_like(p) for n, p in d.items()}
    v = {n: torch.zeros_like(p) for n, p in d.items()}
    sat = {}
    for s in range(STEPS):
        x, y = pilot if pilot is not None else batch(gen, BATCH)
        f0, t = fz.logits(d, x)
        loss = quad_loss(f0, t, y) if kind == "F3B" else ce(f0 + t, y)
        if not torch.isfinite(loss):
            return dict(out, val=float("inf"), diverged=True, step=s)
        grads = torch.autograd.grad(loss, list(d.values()))
        eta = lr_at(s, lr)
        with torch.no_grad():
            for (n, p), g in zip(d.items(), grads):
                m[n].mul_(BETAS[0]).add_(g, alpha=1 - BETAS[0])
                mh = m[n] / (1 - BETAS[0] ** (s + 1))
                if kind == "F1":
                    v[n].mul_(BETAS[1]).addcmul_(g, g, value=1 - BETAS[1])
                    upd = mh / ((v[n] / (1 - BETAS[1] ** (s + 1))).sqrt() + EPS)
                elif kind == "F2":
                    upd = mh * P[n]
                elif kind.startswith("PG"):
                    upd = group_response(mh, S2[n])
                else:
                    upd = response(mh, S2[n])
                    if s == STEPS - 1:
                        k = kind_label(n)
                        a, b = sat.get(k, (0, 0))
                        sat[k] = (a + int((upd.abs() > 0.5).sum()), b + upd.numel())
                p.sub_(eta * WD * (fz.p0[n] + p))
                p.sub_(eta * upd)
    with torch.no_grad():
        vals, quads = [], []
        for i in range(0, len(xv), 64):
            f0, t = fz.logits({n: p.detach() for n, p in d.items()}, xv[i:i + 64])
            vals.append(ce(f0 + t, yv[i:i + 64]).item())
            quads.append(quad_loss(f0, t, yv[i:i + 64]).item())
    out.update(val=sum(vals) / len(vals), secs=time.time() - t0, setup_secs=t_setup)
    if kind == "F3B":
        out["val_quad"] = sum(quads) / len(quads)
    if sat:
        out["saturated"] = {k: round(a / b, 5) for k, (a, b) in sorted(sat.items())}
    if not math.isfinite(out["val"]):
        out["diverged"] = True
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("arch")
    ap.add_argument("lr", type=float)
    ap.add_argument("seed", type=int)
    a = ap.parse_args()
    print(json.dumps(run(a.kind, a.arch, a.lr, a.seed)), flush=True)
