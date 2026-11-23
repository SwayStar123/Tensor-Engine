"""P_eff, h and the 256 -> 2048 secant per matrix kind from a declared token law.

    python table.py zipf S_EXPONENT OUT.json                # Zipf(s, 50304), targets drawn independently from it
    python table.py file UNIGRAM.npy OUT.json [BETA.npy [HEAD_A.npy HEAD_B.npy]]     # a real table (NEEDS.md)
Shapes (B, S): (1,128), (1,1024), (4,1024), (256,1024). Init parts: the model as constructed (torch default gains 1/3),
proxy fan 256, depth 4.
"""
import json
import sys

import numpy as np

import peff

SHAPES = ((1, 128), (1, 1024), (4, 1024), (256, 1024))
DEPTH, FAN = 4, 256


def row(reading):
    return dict(p_eff=reading.p_eff, h=reading.h, secant=reading.secant, transfer=reading.transfer)


def kinds(p, B, S, beta=None, A=None, Bq=None):
    """Every kind's reading. ``beta`` None: targets independent draws from the unigram (beta_v = pi2)."""
    p = np.asarray(p, dtype=np.float64)
    pi2 = float((p ** 2).sum())
    beta_v = pi2 if beta is None else np.where(np.isfinite(beta), beta, pi2)
    b1 = float((p * beta_v).sum()) if beta is not None else None
    mu2, tau2, sig2 = peff.target_shares(p, b1)
    out = {}
    out["collision, independent cotangents (exact)"] = row(peff.collision(p, B, S))
    out["collision, independent cotangents (roe: 1/(1/P + pi2))"] = row(peff.collision(p, B, S, exact=False))
    out["collision, declared targets, Gaussian rows [w2] (exact)"] = row(peff.collision(p, B, S, beta=beta_v))
    out["collision, declared targets, Gaussian rows (roe)"] = row(peff.collision(p, B, S, beta=beta_v, exact=False))
    out["collision, declared targets, w1-modulated rows [w1, w3; Q, K declared] (exact)"] = row(
        peff.collision(p, B, S, beta=beta_v, f2=peff.modulation("w1")))
    out["collision, fully shared cotangent (limit)"] = row(peff.shared_limit(p, B, S))
    for blk in (0, DEPTH - 1):
        parts = peff.stream_parts(p, S, blk, n=FAN)
        out[f"wv block {blk}, uniform targets (roe)"] = row(peff.value(p, B, S, *parts))
        out[f"wv block {blk}, declared targets (roe)"] = row(peff.value(p, B, S, *parts, mu2=mu2, sig2=tau2 + sig2))
    out["wo, uniform targets (exact)"] = row(peff.wo(p, B, S))
    out["wo, declared targets (exact)"] = row(peff.wo(p, B, S, mu2=mu2, sig2=tau2 + sig2))
    uni, tgt, absent, frac = peff.head(p, B, S, A=A, Bq=Bq)
    out["head, collision Gram, uniform softmax: uniform rows"] = row(uni)
    out["head, collision Gram, uniform softmax: target-weighted rows"] = row(tgt)
    out["head, collision Gram, uniform softmax: absent rows"] = row(absent)
    a, r, c, K = peff.stream_parts(p, S, DEPTH, n=FAN)
    shared = peff.mixed_moments(p, B, S, a, r, c, K)["mean"]
    uni, tgt, absent, frac = peff.head(p, B, S, A=A, Bq=Bq, logit_var=1 / 3, n=FAN, shared=shared)
    out["head, as constructed (final stream, logit variance 1/3, fan 256): uniform rows"] = row(uni)
    out["head, as constructed: target-weighted rows"] = row(tgt)
    out["head, as constructed: absent rows"] = row(absent)
    out["head: fraction of rows absent"] = frac
    out["embedding (no crossover)"] = peff.embedding(p, B, S, beta=None if beta is None else beta_v)
    out["constants"] = dict(pi2=pi2, pi3=float((p ** 3).sum()), pi4=float((p ** 4).sum()), P=B * S,
                            shares=dict(mu2=mu2, tau2=tau2, sig2=sig2),
                            final_stream=dict(alpha=a, rho=r, chi=c))
    return out


def main():
    mode, arg, out = sys.argv[1:4]
    beta = A = Bq = None
    if mode == "zipf":
        p, label = peff.zipf(float(arg), 50304), f"zipf {arg}"
    else:
        p, label = np.load(arg), arg
        p = p / p.sum()
        if len(sys.argv) > 4:
            beta = np.load(sys.argv[4])
        if len(sys.argv) > 6:
            A, Bq = np.load(sys.argv[5]), np.load(sys.argv[6])
    result = {}
    for B, S in SHAPES:
        result[f"{B}x{S}"] = kinds(p, B, S, beta, A, Bq)
        print(f"== {label}  B={B} S={S}", flush=True)
        for name, value in result[f"{B}x{S}"].items():
            if isinstance(value, dict) and "p_eff" in value:
                print(f"  {name:86s} P_eff {value['p_eff']:10.1f}  h {value['h']:10.1f}  secant {value['secant']:+.3f}"
                      f"  2048/256 {value['transfer']:.3f}", flush=True)
            else:
                print(f"  {name}: {value}", flush=True)
        json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
