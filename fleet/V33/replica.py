"""F200-V33 mechanism probe, NOT the shipped path: a hand-written joint_router (one-hot embed -> LN -> W_logits ->
softmax p (N=32) -> unembed) under one sign step (Adam's first step at eps -> 0), CE vs value objective. The step of
each part is taken separately, so ds splits into own (W_logits) and propagated (embed) parts; F = N rms(J_p ds)/rms(ds)
per part. Logit RMS falls as (32/n)^(1/2) as in the shipped rules (findings 2026-11-28).

    python fleet/V33/replica.py
"""
import numpy as np
import torch

N, V, B = 32, 64, 32
WIDTHS = (64, 128, 256, 512, 1024, 2048)


def run(n, seed, objective):
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(V, n, generator=g, requires_grad=True)
    W = (torch.randn(N, n, generator=g) * (32 ** 0.5 / n)).requires_grad_()
    R = torch.randn(V, N, generator=g)
    tok, tgt = torch.randint(0, V, (B,), generator=g), torch.randint(0, V, (B,), generator=g)

    def fwd(E, W):
        x = torch.nn.functional.layer_norm(E[tok], (n,))
        s = x @ W.T
        return s, s.softmax(-1)

    s, p = fwd(E, W)
    y = p @ R.T
    loss = torch.nn.functional.cross_entropy(y, tgt, reduction="sum") if objective == "ce" else y.sum()
    loss.backward()
    lr = 1e-4
    with torch.no_grad():
        s_own, _ = fwd(E, W - lr / n * W.grad.sign())       # lr ~ 1/fan_in for the hidden matrix
        s_prop, _ = fwd(E - lr * E.grad.sign(), W)
        s_whole, _ = fwd(E - lr * E.grad.sign(), W - lr / n * W.grad.sign())
    p = p.detach().double()
    out = {}
    for name, s1 in (("own", s_own), ("prop", s_prop), ("whole", s_whole)):
        ds = (s1 - s.detach()).double()
        jds = p * (ds - (p * ds).sum(-1, keepdim=True))
        out[name] = N * jds.norm().item() / ds.norm().item()
    out["prop_share"] = (s_prop - s.detach()).norm().item() / (s_whole - s.detach()).norm().item()
    return out


def main():
    for obj in ("ce", "value"):
        res = {n: [run(n, k, obj) for k in range(8)] for n in WIDTHS}
        for part in ("own", "prop", "whole"):
            slopes = [np.polyfit(np.log(WIDTHS[:3]), np.log([res[n][k][part] for n in WIDTHS[:3]]), 1)[0]
                      for k in range(8)]
            full = [np.polyfit(np.log(WIDTHS), np.log([res[n][k][part] for n in WIDTHS]), 1)[0] for k in range(8)]
            print(f"{obj:5s} {part:5s} slope 64-256 {np.mean(slopes):+.3f} +- {np.std(slopes) / np.sqrt(8):.3f}"
                  f"   64-2048 {np.mean(full):+.3f}")
        print(f"{obj:5s} prop share of |ds_whole|:", [round(np.mean([r['prop_share'] for r in res[n]]), 2) for n in WIDTHS])


if __name__ == "__main__":
    main()
