"""Finite-width bias of the second-step attention score: finite-n correction or model mismatch?

experiments/attn_step2.py compares the closed form of the step-2 score (tests/test_claims_attention_limit.py,
formal/TensorEngine/Proofs/AttentionLimit/Step2.lean) with a handful of finite-width runs and finds 9-15% less
(-0.76..-0.83 against -0.8925 at eta = 1). This script measures the bias of the MEAN over many seeds against the width.

The network is exactly `Programs.AttnNet` (Net.lean): S = 2, W_Q, W_K, W_V, W_O iid N(0, 1), readout v iid N(0, 1),
Q = H W_Q^T / sqrt n (K, V alike), scores Q K^T / n, causal softmax, A = P V, Y = A W_O^T / sqrt n, f = Y v / n,
loss sum_p (f_p - y_p)^2 / 2, SGD with learning rate eta n on all weights. Forward and backward are written by hand
(the updates have rank S, so the weight matrices are never modified: W_t = W_0 + U V^T) and checked against torch
autograd (`selfcheck`). float64.

Token representations (frozen embeddings), `--tokens`:
  gauss   H_p iid N(0, I_n): the choice of attn_step2.py. <H_p, H_p'> / n = delta only up to O(n^-1/2) fluctuations.
  ortho   H_p = sqrt(n) times exactly orthonormal vectors: <H_p, H_p'> / n = delta exactly (the closed form's assumption).

Recorded per seed: f_0, f_1, the three contributions to f_1 (each update alone), c_1, dP_1 = dloss/dP at step 1,
dS_1 = dloss/dS at step 1, the scores at steps 0, 1, 2, the Gram of the tokens.

    python -m experiments.attn_step2_gap --widths 256 512 1024 2048 4096 --seeds 40 --out results.json
    python -m experiments.attn_step2_gap --analyse results.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

D = torch.float64
S = 2
Y_TARGET = (0.7, -0.4)


class LowRank:
    """W = W_0 + U V^T with U, V of shape (n, k); k grows by S per SGD step."""

    def __init__(self, w0: torch.Tensor):
        n = w0.shape[0]
        self.w0 = w0
        self.u = torch.zeros(n, 0, dtype=D)
        self.v = torch.zeros(n, 0, dtype=D)

    def copy(self) -> "LowRank":
        c = LowRank(self.w0)
        c.u, c.v = self.u, self.v
        return c

    def add(self, u: torch.Tensor, v: torch.Tensor) -> "LowRank":
        c = self.copy()
        c.u = torch.cat([self.u, u], dim=1)
        c.v = torch.cat([self.v, v], dim=1)
        return c

    def right(self, x: torch.Tensor) -> torch.Tensor:
        """x W^T for x of shape (m, n): out_ki = sum_j W_ij x_kj."""
        return x @ self.w0.T + (x @ self.v) @ self.u.T

    def left(self, x: torch.Tensor) -> torch.Tensor:
        """x W for x of shape (m, n): out_kj = sum_i x_ki W_ij."""
        return x @ self.w0 + (x @ self.u) @ self.v.T


def causal_softmax(sc: torch.Tensor) -> torch.Tensor:
    mask = torch.tril(torch.ones(S, S, dtype=torch.bool))
    return torch.softmax(sc.masked_fill(~mask, -float("inf")), dim=1)


def forward(w: dict, h: torch.Tensor, n: int) -> dict:
    r = 1.0 / math.sqrt(n)
    q, k, v = (w[name].right(h) * r for name in ("Q", "K", "V"))
    sc = q @ k.T / n
    p = causal_softmax(sc)
    a = p @ v
    y = w["O"].right(a) * r
    f = y @ w["v"] / n
    return dict(q=q, k=k, v=v, sc=sc, P=p, A=a, Y=y, f=f)


def backward(w: dict, h: torch.Tensor, fw: dict, yt: torch.Tensor, n: int, c0_is_minus_y: bool = False) -> dict:
    """Hand-written backward; `c0_is_minus_y` replaces the loss derivative f - y by -y (diagnostic: drops the step-0 output f_0)."""
    r = 1.0 / math.sqrt(n)
    dl = -yt if c0_is_minus_y else fw["f"] - yt
    bY = dl[:, None] / n * w["v"][None, :]
    bA = w["O"].left(bY) * r
    bV = fw["P"].T @ bA
    bP = bA @ fw["v"].T
    inner = (bP * fw["P"]).sum(dim=1, keepdim=True)
    bS = fw["P"] * (bP - inner)
    bQ = (bS / n) @ fw["k"]
    bK = (bS.T / n) @ fw["q"]
    return dict(dl=dl, bY=bY, bA=bA, bV=bV, bP=bP, bS=bS, bQ=bQ, bK=bK)


def sgd_step(w: dict, h, fw, bw, eta: float, n: int, which=("Q", "K", "V", "O", "v")) -> dict:
    """One SGD step (lr eta n) on the weights in `which`; the others are carried over unchanged."""
    r = 1.0 / math.sqrt(n)
    lr = eta * n
    new = dict(w)
    if "Q" in which:
        new["Q"] = w["Q"].add(-lr * r * bw["bQ"].T, h.T)
    if "K" in which:
        new["K"] = w["K"].add(-lr * r * bw["bK"].T, h.T)
    if "V" in which:
        new["V"] = w["V"].add(-lr * r * bw["bV"].T, h.T)
    if "O" in which:
        new["O"] = w["O"].add(-lr * r * bw["bY"].T, fw["A"].T)
    if "v" in which:
        new["v"] = w["v"] - lr * (bw["dl"][:, None] * fw["Y"]).sum(dim=0) / n
    return new


def make_inputs(n: int, seed: int, tokens: str):
    gen = torch.Generator().manual_seed(seed)
    if tokens == "gauss":
        h = torch.randn(S, n, generator=gen, dtype=D)
    elif tokens == "ortho":
        qm, _ = torch.linalg.qr(torch.randn(n, S, generator=gen, dtype=D))
        h = math.sqrt(n) * qm.T.contiguous()
    else:
        raise ValueError(tokens)
    ws = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(4)]
    v = torch.randn(n, generator=gen, dtype=D)
    return h, ws, v


def run_seed(n: int, seed: int, eta: float, tokens: str, ys=Y_TARGET, interactions: bool = False,
             c0y: bool = False) -> dict:
    h, ws, v0 = make_inputs(n, seed, tokens)
    yt = torch.tensor(ys, dtype=D)
    w0 = dict(Q=LowRank(ws[0]), K=LowRank(ws[1]), V=LowRank(ws[2]), O=LowRank(ws[3]), v=v0)
    fw0 = forward(w0, h, n)
    bw0 = backward(w0, h, fw0, yt, n, c0_is_minus_y=c0y)
    # the three contributions to f_1: each update alone applied to the init
    contrib = {}
    for name in ("v", "O", "V", "Q"):
        which = ("Q", "K") if name == "Q" else (name,)
        contrib[name] = (forward(sgd_step(w0, h, fw0, bw0, eta, n, which), h, n)["f"] - fw0["f"]).tolist()
    # f_1 with every subset of the updates {v, O, V, QK} applied at once (for the interaction decomposition)
    groups = (("v",), ("O",), ("V",), ("Q", "K"))
    subsets = {}
    for mask in range(16 if interactions else 0):
        which = tuple(x for i in range(4) if mask >> i & 1 for x in groups[i])
        subsets[str(mask)] = (forward(sgd_step(w0, h, fw0, bw0, eta, n, which), h, n)["f"] - fw0["f"]).tolist()
    w1 = sgd_step(w0, h, fw0, bw0, eta, n)
    fw1 = forward(w1, h, n)
    bw1 = backward(w1, h, fw1, yt, n)
    w2 = sgd_step(w1, h, fw1, bw1, eta, n)
    fw2 = forward(w2, h, n)
    return dict(
        n=n, seed=seed, eta=eta,
        gram=(h @ h.T / n).tolist(),
        f0=fw0["f"].tolist(), f1=fw1["f"].tolist(), f2=fw2["f"].tolist(),
        contrib=contrib, subsets=subsets,
        dP0=bw0["bP"].tolist(), dP1=bw1["bP"].tolist(), dS1=bw1["bS"].tolist(),
        sc0=fw0["sc"].tolist(), sc1=fw1["sc"].tolist(), sc2=fw2["sc"].tolist(),
        P0=fw0["P"].tolist(), P1=fw1["P"].tolist(),
        score2=float(fw2["sc"][1, 0]))


def step2_score(n: int, seed: int, eta: float, tokens: str = "gauss", ys=Y_TARGET) -> float:
    """score_2(1, 0) of one finite-width network (two SGD steps, nothing else recorded): the cheap path used by the test."""
    h, ws, v0 = make_inputs(n, seed, tokens)
    yt = torch.tensor(ys, dtype=D)
    w = dict(Q=LowRank(ws[0]), K=LowRank(ws[1]), V=LowRank(ws[2]), O=LowRank(ws[3]), v=v0)
    for _ in range(2):
        fw = forward(w, h, n)
        w = sgd_step(w, h, fw, backward(w, h, fw, yt, n), eta, n)
    return float(forward(w, h, n)["sc"][1, 0])


def closed_form(eta: float, ys=Y_TARGET) -> dict:
    y = np.array(ys)
    c0 = -y
    P = np.array([[1.0, 0.0], [0.5, 0.5]])
    M = P @ P.T
    f1 = -3 * eta * (M @ c0)
    c1 = f1 - y
    g = P.T @ c0
    dP1 = -3 * eta * np.outer(c1, g)
    dS1 = np.zeros((2, 2))
    for p in range(2):
        dS1[p] = P[p] * (dP1[p] - (dP1[p] * P[p]).sum())
    return dict(f1=f1, c1=c1, dP1=dP1, dS1=dS1, score2=(-2 * eta * dS1)[1, 0], M=M, c0=c0, g=g)


def selfcheck(n: int = 48, eta: float = 0.7) -> float:
    """The hand-written network equals the autograd network of the tests (outputs, scores, dP over two steps)."""
    from tests.test_claims_attention_limit import _torch_reference
    worst = 0.0
    for tokens in ("gauss", "ortho"):
        h, ws, v0 = make_inputs(n, 5, tokens)
        yt = torch.tensor(Y_TARGET, dtype=D)
        ref = _torch_reference(h, ws, v0, yt, eta, 2)
        w = dict(Q=LowRank(ws[0]), K=LowRank(ws[1]), V=LowRank(ws[2]), O=LowRank(ws[3]), v=v0)
        for t in range(3):
            fw = forward(w, h, n)
            bw = backward(w, h, fw, yt, n)
            f, sc, _, dP = ref[t]
            for a, b in ((fw["f"], f), (fw["sc"], sc), (bw["bP"], dP)):
                worst = max(worst, float((a - b).abs().max()))
            w = sgd_step(w, h, fw, bw, eta, n)
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs="*", default=[256, 512, 1024, 2048, 4096])
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--etas", type=float, nargs="*", default=[1.0, 0.5])
    ap.add_argument("--tokens", default="gauss")
    ap.add_argument("--out", default=None)
    ap.add_argument("--interactions", action="store_true", help="also record f_1 for every subset of the updates")
    ap.add_argument("--c0y", action="store_true", help="diagnostic: step-0 loss derivative -y instead of f_0 - y")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--analyse", default=None)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.analyse:
        analyse(args.analyse)
        return
    if args.selfcheck:
        print("max abs difference to autograd:", selfcheck())
        return
    rows = []
    for n in args.widths:
        t0 = time.time()
        for s in range(args.seeds):
            for eta in args.etas:
                rows.append(run_seed(n, args.seed0 + s, eta, args.tokens, interactions=args.interactions, c0y=args.c0y))
        print(f"n={n} {args.seeds} seeds x {len(args.etas)} etas {time.time() - t0:.1f}s", flush=True)
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(dict(tokens=args.tokens, ys=Y_TARGET, rows=rows), fh)


def wls(x, y, se):
    """Weighted least squares y = X b with the weights 1/se^2: (b, covariance, chi2)."""
    w = 1.0 / np.asarray(se) ** 2
    xtwx = x.T @ (x * w[:, None])
    cov = np.linalg.inv(xtwx)
    b = cov @ (x.T @ (w * y))
    chi2 = float((w * (y - x @ b) ** 2).sum())
    return b, cov, chi2


def interactions(rows, eta, widths):
    """Moebius decomposition of f_1(p) - f_0(p) over the update subsets {v, O, V, QK}: the interaction of a set T of updates
    is sum_{S subset T} (-1)^{|T| - |S|} f(S). Limit: the singletons are eta*c-weighted -eta*(M c_0)(p), all interactions 0."""
    names = ["v", "O", "V", "QK"]
    print("  update interactions of f_1(1) (mean +- s.e.; n * mean in brackets):")
    for n in widths:
        sel = [r for r in rows if r["eta"] == eta and r["n"] == n and r.get("subsets")]
        if not sel:
            continue
        line = []
        for mask in range(1, 16):
            inter = np.zeros(len(sel))
            for sub in range(16):
                if sub & ~mask:
                    continue
                sign = (-1) ** (bin(mask).count("1") - bin(sub).count("1"))
                inter += sign * np.array([r["subsets"][str(sub)][1] for r in sel])
            m, s = inter.mean(), inter.std(ddof=1) / math.sqrt(len(inter))
            label = "".join(names[i] for i in range(4) if mask >> i & 1)
            if bin(mask).count("1") >= 2 and (abs(m) > 3 * s or bin(mask).count("1") == 2):
                line.append(f"{label}: {m:+.4f}+-{s:.4f} [{n * m:+.2f}]")
        print(f"    n={n:5d}  " + "  ".join(line))


def analyse(path: str):
    data = json.load(open(path))
    rows = data["rows"]
    print(f"tokens = {data['tokens']}")
    for eta in sorted({r["eta"] for r in rows}, reverse=True):
        cf = closed_form(eta)
        widths = sorted({r["n"] for r in rows if r["eta"] == eta})
        print(f"\n=== eta = {eta}: closed form score_2(1,0) = {cf['score2']:.5f}")
        ns, bias, se = [], [], []
        print("    n  seeds     mean      s.e.    sd/seed   bias    bias/closed  bias/se  sd*sqrt(n)")
        for n in widths:
            v = np.array([r["score2"] for r in rows if r["eta"] == eta and r["n"] == n])
            m, sd = v.mean(), v.std(ddof=1)
            s = sd / math.sqrt(len(v))
            ns.append(n)
            bias.append(m - cf["score2"])
            se.append(s)
            print(f"{n:6d} {len(v):5d} {m:9.5f} {s:9.5f} {sd:9.5f} {m - cf['score2']:8.5f} {(m - cf['score2']) / cf['score2']:9.4f} "
                  f"{(m - cf['score2']) / s:8.2f} {sd * math.sqrt(n):9.3f}")
        ns, bias, se = np.array(ns, float), np.array(bias), np.array(se)
        sds = [np.std([r["score2"] for r in rows if r["eta"] == eta and r["n"] == n], ddof=1) for n in widths]
        slope = np.polyfit(np.log(ns), np.log(sds), 1)[0]
        print(f"  per-seed sd ~ n^{slope:.3f}")
        if len(ns) >= 3:
            # log|bias| against log n, weights from the delta method (se / |bias|)
            ok = np.abs(bias) > 2 * se
            if ok.sum() >= 3:
                x = np.stack([np.ones(ok.sum()), np.log(ns[ok])], 1)
                b, cov, chi2 = wls(x, np.log(np.abs(bias[ok])), se[ok] / np.abs(bias[ok]))
                print(f"  log|bias| = a + b log n on {ok.sum()} widths with |bias| > 2 se: b = {b[1]:.3f} +- {math.sqrt(cov[1, 1]):.3f}"
                      f"  (chi2 {chi2:.2f}, {ok.sum() - 2} dof)")
            for name, cols in (("bias = c / n", [1 / ns]), ("bias = c / sqrt(n)", [ns ** -0.5]), ("bias = c (plateau)", [np.ones_like(ns)]),
                               ("bias = c0 + c1/n", [np.ones_like(ns), 1 / ns]), ("bias = a n^-1 + b n^-2", [1 / ns, ns ** -2.0])):
                x = np.stack(cols, 1)
                b, cov, chi2 = wls(x, bias, se)
                err = np.sqrt(np.diag(cov))
                print(f"  {name:24s}: coef = {np.round(b, 4).tolist()} +- {np.round(err, 4).tolist()}  chi2 = {chi2:.2f} on {len(ns) - x.shape[1]} dof")
        interactions(rows, eta, widths)
        # intermediates (mean +- s.e.) vs closed form:")

        def show(label, key, idx, cfv):
            for n in widths:
                v = np.array([np.array(r[key])[idx] if not isinstance(idx, tuple) else np.array(r[key])[idx]
                              for r in rows if r["eta"] == eta and r["n"] == n])
                m, s = v.mean(), v.std(ddof=1) / math.sqrt(len(v))
                print(f"    {label:14s} n={n:5d}: {m:9.5f} +- {s:8.5f}   (closed {cfv:9.5f}, diff/se {(m - cfv) / s:6.2f}, sd {v.std(ddof=1):.4f})")

        show("f1(0)", "f1", 0, cf["f1"][0])
        show("f1(1)", "f1", 1, cf["f1"][1])
        show("dP1(1,0)", "dP1", (1, 0), cf["dP1"][1, 0])
        show("dP1(1,1)", "dP1", (1, 1), cf["dP1"][1, 1])
        show("dS1(1,0)", "dS1", (1, 0), cf["dS1"][1, 0])
        show("f0(1)", "f0", 1, 0.0)
        show("sc1(1,0)", "sc1", (1, 0), 0.0)
        show("dP0(1,0)", "dP0", (1, 0), 0.0)
        for name in ("v", "O", "V", "Q"):
            for p in (0, 1):
                for n in widths:
                    vals = np.array([r["contrib"][name][p] for r in rows if r["eta"] == eta and r["n"] == n])
                    cfv = cf["f1"][p] / 3 if name != "Q" else 0.0
                    m, s = vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))
                    print(f"    contrib {name} f1({p}) n={n:5d}: {m:9.5f} +- {s:8.5f}  (closed {cfv:9.5f}, diff/se {(m - cfv) / s:6.2f})")


if __name__ == "__main__":
    main()
