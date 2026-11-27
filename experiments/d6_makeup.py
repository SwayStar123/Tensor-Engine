"""Is d6's trained stream makeup depth-free on a pre-norm Adam GPT? (P142 §4, powered; `d6_makeup_preregistration.md`)

The shipped user-module path: `model_zoo.torch_models.GPT` traced through `frontend.trace` (blocks stacked along depth),
`Traced.init_` and `Traced.param_groups` with the engine's Adam rules (default coherence: the rho = 1 end) at base depth
L0 = 4, torch Adam. The branch factor knob is the gauge of P134c: every branch-output parameter (c_proj, c_out: weight
and bias) has its init, lr and eps multiplied by 2^k. Byte-level Python source: train on the files whose path crc32 % 20
>= 2, validate on the others. Probes on a fixed validation batch at the horizon, in the stream metric before ln_f:
the embedding E (wte + wpe), each block's whole write W_l (block output - input, both sublayers), and
s = ||sum W|| / ||E||, rho_T = (Q / D - 1) / (L - 1) (Q = ||sum W||^2, D = sum ||W||^2), dt = sqrt(D / L) / ||E||,
also after step one (keys step1_).

    python -m experiments.d6_makeup run OUT.jsonl --depths 4,32 --ks=-1,0 --seeds 0:16 --steps 300 --log2-lr=-6
    python -m experiments.d6_makeup analyze OUT.jsonl --pair 4:1.5:2,32:0:0.5
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, depth_factors, derive_for, parameterize  # noqa: E402
from tensor_engine.frontend import trace  # noqa: E402
from tensor_engine.model_zoo.torch_models import GPT  # noqa: E402

WIDTH, HEAD, SEQ, BATCH, PROBE = 64, 16, 64, 16, 32  # WIDTH: the base the lr is tuned at
L0, EPS, BETAS, WARMUP = 4, 1e-8, (0.9, 0.99), 0.05
FLOOR_QUANTILES = ("0.001", "0.01", "0.1")    # of the held-out tokens' ln_f input RMS, over its median
VAL_BATCHES = 16                    # validation: VAL_BATCHES x BATCH fixed windows of the held-out files
BRANCH = ("c_proj", "c_out")        # the branch-output modules of each block


class CodeBytes:
    """Byte windows of the Python library directory, split by file: train (crc32 % 20 >= 2) or val (the others). It
    holds the installed third-party packages (dist-packages), so the data depend on the environment: `corpus`."""

    def __init__(self, split: str):
        lib = Path(os.__file__).parent
        parts = [p.read_bytes() + b"\n\n" for p in sorted(lib.rglob("*.py"))
                 if not p.relative_to(lib).as_posix().startswith("site-packages")
                 and (zlib.crc32(p.relative_to(lib).as_posix().encode()) % 20 >= 2) == (split == "train")]
        self.data = torch.from_numpy(np.frombuffer(b"".join(parts), dtype=np.uint8).copy())

    def batch(self, gen: torch.Generator, n: int):
        starts = torch.randint(0, len(self.data) - SEQ - 1, (n,), generator=gen)
        s = self.data[starts[:, None] + torch.arange(SEQ + 1)].long()
        return s[:, :-1], s[:, 1:]


@functools.cache
def corpus() -> str:
    """The digest of the train and val bytes, recorded in each row: rows are comparable only at one digest."""
    return hashlib.sha256(b"".join(CodeBytes(split).data.numpy().tobytes() for split in ("train", "val"))).hexdigest()[:16]


def build(width: int, depth: int) -> GPT:
    return GPT(width, n_layer=depth, vocab=256, block_size=SEQ, head_dim=HEAD)


@functools.cache
def engine():
    traced = trace(lambda w: build(w, 1), lambda m: (torch.randint(0, 256, (2, SEQ)),), (64, 128), {"idx": "BT"},
                   stacks={"h": "depth"})
    derivation = derive_for(traced.graph, ADAM)
    assert not derivation.unresolved, derivation.unresolved
    return traced, derivation, parameterize(derivation, ADAM)


def is_branch(name: str) -> bool:
    return name.split(".")[-2] in BRANCH


def model_and_optimizer(depth: int, k: float, seed: int, log2_lr: float, width: int = WIDTH):
    """The engine-built GPT at ``depth`` with the branch factor 2^k on top of the engine's, and its Adam."""
    traced, _, rules = engine()
    scale = {"width": width, "depth": depth}
    torch.manual_seed(seed)
    model = build(width, depth)
    traced.init_(model, rules, scale)
    groups = traced.param_groups(model, rules, scale, 2.0 ** log2_lr, EPS, base_betas=BETAS,
                                 reference={"width": WIDTH, "depth": L0})
    names = {id(p): n for n, p in model.named_parameters()}
    with torch.no_grad():
        for g in groups:
            if any(is_branch(names[id(p)]) for p in g["params"]):
                assert all(is_branch(names[id(p)]) for p in g["params"])
                g["lr"] *= 2.0 ** k
                g["eps"] *= 2.0 ** k
                for p in g["params"]:
                    p.mul_(2.0 ** k)
    for g in groups:
        g["base_lr"] = g["lr"]
    return model, torch.optim.Adam(groups)


def schedule(t: int, steps: int) -> float:
    warm = max(1, round(WARMUP * steps))
    return (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / (steps - warm)))


def centred(x: torch.Tensor) -> torch.Tensor:
    """x with each token's feature mean removed: the part of the stream a LayerNorm reads."""
    return x - x.mean(-1, keepdim=True)


def parts(e: torch.Tensor, W: torch.Tensor) -> dict:
    """s, rho_T, dt of embedding ``e`` and writes ``W`` (rows), flattened; ``lag``: per lag t the mean of
    <W_l, W_(l+t)> over the mean diagonal D / L, so rho_T = sum_t 2 (L - t) lag_t / (L (L - 1))."""
    G = W @ W.T
    D, Q, L = float(G.trace()), float(G.sum()), W.shape[0]
    return {"s": math.sqrt(Q) / float(e.norm()), "rho": (Q / D - 1) / (L - 1) if L > 1 else math.nan,
            "dt": math.sqrt(D / L) / float(e.norm()), "e": float(e.norm()),
            "lag": [float(torch.diagonal(G, t).mean()) * L / D for t in range(1, L)]}


@torch.no_grad()
def makeup(model: GPT, idx: torch.Tensor) -> dict:
    """`parts` on the probe batch before ln_f, in the centred metric ln_f reads, and raw (keys prefixed raw_)."""
    flows = []
    hooks = [b.register_forward_hook(lambda m, a, out: flows.append((out - a[0]).double()))
             for b in model.h]
    model(idx)
    for h in hooks:
        h.remove()
    e = (model.wte(idx) + model.wpe(torch.arange(idx.shape[1]))).double()
    W = torch.stack(flows)
    raw = parts(e.flatten(), W.flatten(1))
    return parts(centred(e).flatten(), centred(W).flatten(1)) | {"raw_" + key: v for key, v in raw.items()}


def run(depth: int, k: float, seed: int, steps: int, log2_lr: float, width: int = WIDTH) -> dict:
    torch.set_num_threads(1)
    train, val = CodeBytes("train"), CodeBytes("val")
    model, opt = model_and_optimizer(depth, k, seed, log2_lr, width)
    gen = torch.Generator().manual_seed(10_000 + seed)        # the batches: one stream per seed, shared across (L, k)
    start, status, first = time.time(), "complete", {}
    for t in range(steps):
        lam = schedule(t, steps)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lam
        x, y = train.batch(gen, BATCH)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            status = "diverged"
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t == 0:
            first = makeup(model, val.batch(torch.Generator().manual_seed(4242), PROBE)[0])
    vgen = torch.Generator().manual_seed(999)
    floors = []                         # (H): the RMS of each held-out token's centred input to ln_f
    hook = model.ln_f.register_forward_pre_hook(lambda m, a: floors.append(centred(a[0]).pow(2).mean(-1).sqrt()))
    with torch.no_grad():
        losses = [F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                  for x, y in (val.batch(vgen, BATCH) for _ in range(VAL_BATCHES))]
    hook.remove()
    floor = torch.cat([f.flatten() for f in floors]).double()
    median = float(floor.median())
    floor = floor / median
    probe, _ = val.batch(torch.Generator().manual_seed(4242), PROBE)
    return {"depth": depth, "k": k, "seed": seed, "steps": steps, "log2_lr": log2_lr, "width": width, "corpus": corpus(),
            "status": status,
            "val": float(np.mean(losses)) if status == "complete" else None,
            "floor": {q: float(floor.quantile(float(q))) for q in FLOOR_QUANTILES} | {"min": float(floor.min()), "median": median},
            "secs": round(time.time() - start, 1), **makeup(model, probe),
            **{"step1_" + key: v for key, v in first.items()}}


UNIFORM = math.log(256)          # a diverged run's val: the uniform prediction's loss


def cells(rows: list[dict]) -> tuple[list[int], dict]:
    """The seeds every cell has, and (depth, k) -> key -> per-seed array over them; a diverged run's val is `UNIFORM`
    and its makeup statistics nan. Refuses two rows of one (depth, k, seed)."""
    by = {}
    for r in rows:
        if r["status"] != "complete":
            r = {**r, **{k: math.nan for k, v in r.items() if isinstance(v, float)}, "val": UNIFORM}
        if r["seed"] in by.setdefault((r["depth"], r["k"]), {}):
            raise ValueError(f"two runs at depth {r['depth']}, k {r['k']}, seed {r['seed']}")
        by[r["depth"], r["k"]][r["seed"]] = r
    seeds = sorted(set.intersection(*(set(c) for c in by.values())))
    return seeds, {cell: {key: np.array([float(c[s][key]) for s in seeds]) for key in c[seeds[0]]
                          if isinstance(c[seeds[0]][key], (int, float))} for cell, c in by.items()}


def vertex(ks: np.ndarray, losses: np.ndarray) -> tuple[float, str]:
    """The vertex of the quadratic through the three grid points around the minimum of ``losses``, clamped to them,
    and how it was found: "interior", "clamped" (past those points), "edge" (the minimum on the grid's edge) or
    "concave" (no vertex: the minimum's grid point)."""
    m = int(np.argmin(losses))
    i = int(np.clip(m, 1, len(ks) - 2))
    a, b, _ = np.polyfit(ks[i - 1:i + 2], losses[i - 1:i + 2], 2)
    if a <= 0:
        return float(ks[m]), "concave"
    k = -b / (2 * a)
    return (float(np.clip(k, ks[i - 1], ks[i + 1])),
            "edge" if m != i else "clamped" if not ks[i - 1] <= k <= ks[i + 1] else "interior")


@functools.cache
def branch_exponents() -> tuple[Fraction, Fraction]:
    """(e_ind, e_coh): the engine's depth exponents of the branch outputs' init and lr, one pair for all of them."""
    _, derivation, _ = engine()
    law = depth_factors(derivation, ADAM, L0, 2 * L0)
    pairs = {(f.independent, f.coherent) for (name, field), f in law.factors.items()
             if is_branch(name) and name.endswith("weight") and field in ("init_std", "lr")}
    assert len(pairs) == 1, pairs
    return pairs.pop()


def log2_m(depth: int, k: float, s: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """log2 m = log2 (s / d), d = dt / c, c = 2^k (L / L0)^e_coh: the makeup ratio m = c H^1/2 (up to a constant)."""
    return np.log2(s / dt) + k + float(branch_exponents()[1]) * math.log2(depth / L0)


def predicted_shift(depth: int, rho: float, rho0: float) -> dict:
    """k*(L) - k*(L0) under d6 at the measured rho_T (rho0 at L0) and at its ends (k counts over the coherent end)."""
    e_ind, e_coh = map(float, branch_exponents())
    r = math.log2(depth / L0)
    d6 = (e_ind * r + (e_coh - e_ind) * math.log2((1 + (depth - 1) * rho) / (1 + (L0 - 1) * rho0)))
    return {"d6": d6 - e_coh * r, "rho=0 end": (e_ind - e_coh) * r, "rho=1 end": 0.0}


def analyze(rows: list[dict], pair: tuple[tuple[int, float, float], tuple[int, float, float]], draws: int = 2000,
            alpha: float = 0.05) -> dict:
    """Per depth the seed-mean val curve's vertex k*, and there (linear in k) log2 m, log2 s, rho_T; the slope of
    log2 m* on log2 L (G1: 0) and k*(L) - k*(L0) against d6 at the measured rho_T and its ends; P142 §4's three signs
    for ``pair`` = ((L_a, u, u + h), (L_b, v - h, v)): F_a(u + h) < F_a(u), F_b(v - h) < F_b(v), log s_a(u) >
    log s_b(v), each at a one-sided alpha / 3 bound (simultaneous). Uncertainty: whole seeds resampled."""
    seeds, c = cells(rows)
    boots = np.random.default_rng(0).integers(0, len(seeds), (draws, len(seeds)))
    depths = sorted({d for d, _ in c})
    grid = {d: np.array(sorted(k for e, k in c if e == d)) for d in depths}
    for (d, k), cell in c.items():
        cell["log2 m"], cell["log2 s"] = log2_m(d, k, cell["s"], cell["dt"]), np.log2(cell["s"])

    def at_vertex(idx):
        out = {}
        for d in depths:
            ks = grid[d]
            k, how = vertex(ks, np.array([c[d, x]["val"][idx].mean() for x in ks]))
            out[d] = {"k*": k, "how": how, **{key: float(np.interp(k, ks, [np.nanmean(c[d, x][key][idx]) for x in ks]))
                                  for key in ("log2 m", "log2 s", "rho")}}
        return out
    point, sampled = at_vertex(np.arange(len(seeds))), [at_vertex(b) for b in boots]
    x = np.log2(depths)

    def summary(values):
        return {"point": values[0], "se": float(np.std(values[1:])),
                "ci95": [float(np.quantile(values[1:], 0.025)), float(np.quantile(values[1:], 0.975))]}
    out = {"seeds": len(seeds), "per_depth": {}}
    for d in depths:
        out["per_depth"][d] = {key: summary([f[d][key] for f in [point] + sampled])
                               for key in ("k*", "log2 m", "log2 s", "rho")}
        out["per_depth"][d]["cells"] = {f"{k:+g}": {key: float(np.nanmean(c[d, k][key])) for key in
                                                    ("val", "s", "rho", "dt", "step1_rho", "log2 m") if key in c[d, k]}
                                        for k in grid[d]}
        shifts = summary([f[d]["k*"] - f[L0]["k*"] for f in [point] + sampled])
        predicted = predicted_shift(d, point[d]["rho"], point[L0]["rho"])
        out["per_depth"][d]["vertex"] = {"point": point[d]["how"], **{
            how: float(np.mean([f[d]["how"] == how for f in sampled])) for how in ("clamped", "edge", "concave")}}
        out["per_depth"][d]["k* - k*(L0)"] = shifts
        out["per_depth"][d]["predicted k* - k*(L0) (deviation in SE)"] = {
            name: [value, (shifts["point"] - value) / shifts["se"] if shifts["se"] else None]
            for name, value in predicted.items()}
    floors = {}
    for d in depths:                    # at the grid point nearest k*: the lag-resolved Gram and (H)'s floor
        near = float(grid[d][np.argmin(abs(grid[d] - point[d]["k*"]))])
        at = {r["seed"]: r for r in rows if (r["depth"], r["k"]) == (d, near) and r["seed"] in seeds}
        if all("lag" in r for r in at.values()):
            lags = np.array([at[s]["lag"] for s in seeds]).mean(0)
            out["per_depth"][d][f"lag Gram at k={near:+g}"] = [round(float(x), 4) for x in lags]
        if all("floor" in r for r in at.values()):
            floors[d] = np.log2([at[s]["floor"]["0.001"] for s in seeds])
            out["per_depth"][d]["(H) at k*"] = {q: float(np.mean([at[s]["floor"][q] for s in seeds]))
                                                for q in (*FLOOR_QUANTILES, "min", "median")}
    if len(floors) == len(depths):
        out["slope log2 floor(0.001) on log2 L"] = summary(
            [float(np.polyfit(x, [floors[d][idx].mean() for d in depths], 1)[0])
             for idx in [np.arange(len(seeds)), *boots]])
    out["coherence models"] = coherence_models(depths, [point[d]["rho"] for d in depths], (64, 128))
    for key in ("log2 m", "log2 s", "k*"):
        out[f"slope {key} on log2 L"] = summary([float(np.polyfit(x, [f[d][key] for d in depths], 1)[0])
                                                 for f in [point] + sampled])
    # G1: log2 m* - k* is the same known function of L and rho_T* under every hypothesis, so each one's m*-slope is its
    # k*-shift slope plus that of k* - log2 m* ... equivalently d6's m*-slope is 0 and an end's is its k*-slope minus d6's
    predicted = {name: float(np.polyfit(x, [predicted_shift(d, point[d]["rho"], point[L0]["rho"])[name] for d in depths],
                                        1)[0]) for name in ("d6", "rho=0 end", "rho=1 end")}
    delta = min(abs(predicted[end] - predicted["d6"]) for end in ("rho=0 end", "rho=1 end")) / 2
    lo, hi = out["slope log2 m on log2 L"]["ci95"]
    out["G1"] = {"predicted m*-slopes": {name: value - predicted["d6"] for name, value in predicted.items()},
                 "delta": delta, "verdict": "rejected" if lo > 0 or hi < 0 else
                 "supported" if -delta < lo and hi < delta else "inconclusive"}
    (la, u, uh), (lb, vh, v) = pair
    signs = {"F_a(u+h) < F_a(u)": c[la, u]["val"] - c[la, uh]["val"],
             "F_b(v-h) < F_b(v)": c[lb, v]["val"] - c[lb, vh]["val"],
             "s_a(u) > s_b(v)": c[la, u]["log2 s"] - c[lb, v]["log2 s"]}
    out["three signs"] = {name: {"mean": float(np.nanmean(y)), "lower": float(np.quantile(
        np.nanmean(y[boots], 1), alpha / len(signs)))} for name, y in signs.items()}
    out["three signs reject flat makeup"] = all(v["lower"] > 0 for v in out["three signs"].values())
    out["makeup change"] = {f"L={la} log2 s(u+h) - log2 s(u)": float(np.nanmean(c[la, uh]["log2 s"] - c[la, u]["log2 s"])),
                            f"L={lb} log2 s(v) - log2 s(v-h)": float(np.nanmean(c[lb, v]["log2 s"] - c[lb, vh]["log2 s"]))}
    return out


COHERENCE_MODELS = {                # rho_T(L) (P151's regular regimes and the shipped drift): the model, its p0
    "plateau": (lambda L, a, b: a + b / L, (0.1, 0.0)),
    "power g": (lambda L, a, g: a * (L / L0) ** -g, (0.1, 0.1)),
    "alpha=1/2 (1/L)": (lambda L, a: a / L, (1.0,)),
}


def coherence_models(depths: list[int], rhos: list[float], at: tuple[int, ...]) -> dict:
    """Each `COHERENCE_MODELS` member fitted to rho_T(depths) by least squares, and its rho_T at ``at``."""
    from scipy.optimize import curve_fit
    out = {}
    for name, (f, p0) in COHERENCE_MODELS.items():
        fit, _ = curve_fit(f, np.array(depths, float), np.array(rhos), p0=p0)
        out[name] = {"fit": [float(x) for x in fit], **{f"rho_T({L})": float(f(L, *fit)) for L in at}}
    return out


def hypergradient(rows: list[dict]) -> dict:
    """Per depth with two factors k - delta, k + delta: the seed-paired through-training validation hypergradient
    (F(k + delta) - F(k - delta)) / (2 delta) per unit log2 factor, its t 95 % interval over seeds, and rho_T."""
    from scipy.stats import t as student
    seeds, c = cells(rows)
    out = {}
    for d in sorted({d for d, _ in c}):
        lo, hi = sorted(k for e, k in c if e == d)
        g = (c[d, hi]["val"] - c[d, lo]["val"]) / (hi - lo)
        half = student.ppf(0.975, len(g) - 1) * g.std(ddof=1) / len(g) ** 0.5
        out[d] = {"k": (lo + hi) / 2, "R'": float(g.mean()), "ci95": [float(g.mean() - half), float(g.mean() + half)],
                  "rho_T": float(np.mean([c[d, k]["rho"].mean() for k in (lo, hi)]))}
    return out


def width_test(rows: list[dict], draws: int = 2000, by: str = "width") -> dict:
    """The width check of G1's L = 32 rejection (``by`` = "steps": the horizon check): per group, k*(L) at L = 4 and
    32 (as `analyze`'s vertex), the shift k*(32) - k*(4) against d6's at that group's rho_T*, and the shift's slope on
    log2 of the group's value; seeds resampled whole, paired across groups."""
    by_width = {}
    for r in rows:
        by_width.setdefault(r.get(by, WIDTH), []).append(r)
    widths = sorted(by_width)
    data = {n: cells(by_width[n]) for n in widths}
    seeds = sorted(set.intersection(*(set(s) for s, _ in data.values())))
    boots = np.random.default_rng(0).integers(0, len(seeds), (draws, len(seeds)))

    def at(n, idx):
        own, c = data[n]
        pick = np.array([own.index(s) for s in seeds])[idx]
        out = {}
        for d in (L0, 32):
            ks = np.array(sorted(k for e, k in c if e == d))
            k, how = vertex(ks, np.array([c[d, x]["val"][pick].mean() for x in ks]))
            out[d] = (k, how, float(np.interp(k, ks, [c[d, x]["rho"][pick].mean() for x in ks])))
        return out
    point = {n: at(n, np.arange(len(seeds))) for n in widths}
    sampled = [{n: at(n, b) for n in widths} for b in boots]
    shift = {n: [f[n][32][0] - f[n][L0][0] for f in [point] + sampled] for n in widths}
    x = np.log2(widths)
    slopes = [float(np.polyfit(x, [shift[n][i] for n in widths], 1)[0]) for i in range(len(sampled) + 1)]
    out = {"seeds": len(seeds), f"per {by}": {}}
    for n in widths:
        d6 = predicted_shift(32, point[n][32][2], point[n][L0][2])["d6"]
        se = float(np.std(shift[n][1:]))
        out[f"per {by}"][n] = {"k*(4)": point[n][L0][0], "k*(32)": point[n][32][0],
                               "vertices": [point[n][L0][1], point[n][32][1]], "shift": shift[n][0], "shift se": se,
                               "shift ci95": [float(np.quantile(shift[n][1:], q)) for q in (0.025, 0.975)],
                               "d6 shift": d6, "deviation in SE": (shift[n][0] - d6) / se if se else None}
    out[f"slope of shift on log2 {by}"] = {"point": slopes[0], "ci95": [float(np.quantile(slopes[1:], 0.025)),
                                                                        float(np.quantile(slopes[1:], 0.975))]}
    top = out[f"per {by}"][widths[-1]]
    lo = out[f"slope of shift on log2 {by}"]["ci95"][0]
    out["verdict"] = (f"{by} explains it" if lo > 0 and abs(top["deviation in SE"]) <= 2 else
                      f"{by} explains part of it" if lo > 0 else f"{by} does not explain it")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "analyze", "hypergradient", "width", "corpus"))
    ap.add_argument("out")
    ap.add_argument("--depths")
    ap.add_argument("--ks")
    ap.add_argument("--seeds")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--log2-lr", type=float)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--width", type=int, default=WIDTH)
    ap.add_argument("--by", choices=("width", "steps"), default="width", help="the width command's grouping")
    ap.add_argument("--pair", help="L_a:u:u+h,L_b:v-h:v")
    a = ap.parse_args()
    if a.cmd == "corpus":
        print(corpus())
        return
    if a.cmd == "width":
        rows = [r for path in a.out.split(",") for r in map(json.loads, Path(path).read_text().splitlines())
                if r["depth"] in (L0, 32) and r["seed"] < 8]
        print(json.dumps(width_test(rows, by=a.by), indent=1))
        return
    if a.cmd == "hypergradient":
        print(json.dumps(hypergradient([json.loads(line) for line in Path(a.out).read_text().splitlines()]),
                         indent=1))
        return
    if a.cmd == "analyze":
        pair = tuple((int(d), float(x), float(y)) for d, x, y in (p.split(":") for p in a.pair.split(",")))
        rows = [r for r in map(json.loads, Path(a.out).read_text().splitlines()) if r.get("width", WIDTH) == a.width]
        print(json.dumps(analyze(rows, pair), indent=1, default=str))
        return
    seeds = [int(s) for r in a.seeds.split(",") for s in (range(*map(int, r.split(":"))) if ":" in r else [r])]
    jobs = [(int(d), float(k), s) for d in a.depths.split(",") for k in a.ks.split(",") for s in seeds]
    out = Path(a.out)
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    done = {(r["depth"], r["k"], r["seed"], r["steps"], r["log2_lr"], r.get("width", WIDTH)) for r in rows}
    todo = sorted((j for j in jobs if j + (a.steps, a.log2_lr, a.width) not in done), key=lambda j: -j[0])
    engine()
    with ProcessPoolExecutor(a.workers) as pool, out.open("a") as f:
        for row in pool.map(run, *zip(*todo), [a.steps] * len(todo), [a.log2_lr] * len(todo), [a.width] * len(todo)) if todo else ():
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(json.dumps({"rows": len(rows) + len(todo)}))


if __name__ == "__main__":
    main()
