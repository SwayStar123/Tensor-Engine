"""Is the direction residual blocks' updates share diluted by independent positions? (validation)

The engine models the L blocks' contributions to the stream as c u + e_l: a shared direction u of
relative size c, c^2 = 1/P_eff, plus independent parts (`rules.sum_gains`, "positions"). Then

    coherence = |sum_l D_l| / sqrt(sum_l |D_l|^2) = sqrt(1 + L c^2) = sqrt(1 + L / P_eff),

so the implied c^2 = (coherence^2 - 1) / L should be ~ 1/P, i.e. c^2 * P roughly constant, across
depths and position counts. Positions are independent random tokens from a large vocabulary (few
repeats), each with its own random target, so P_eff ~ P.

    python -m experiments.depth_dilution
"""
from __future__ import annotations

import torch

from tensor_engine import Adam, derive, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tests.models import deep_transformer

VOCAB = 8192
BASE = {"vocab": VOCAB, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 256}
BASE_DEPTH = {"stream": 2}


def coherence(depth: float, batch: int, seq: int, width: float = 4.0, steps: int = 5, lr: float = 3e-3,
              seed: int = 0) -> tuple[int, float]:
    graph = deep_transformer()
    d = derive(graph, init_independent_of=("depth",))
    rules = parameterize(d, Adam())
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    gen = torch.Generator(device="cuda").manual_seed(1234 + seed)
    tokens = torch.randint(0, VOCAB, (batch, seq), device="cuda", generator=gen)
    targets = torch.randint(0, VOCAB, (batch, seq), device="cuda", generator=gen)
    opt = torch.optim.Adam(param_groups(model, lr, 1e-12))
    with torch.no_grad():
        _, before = model(tokens, record=True)
    for _ in range(steps):
        logits, _ = model(tokens)
        opt.zero_grad()
        loss_fn(logits, targets).backward()
        opt.step()
    with torch.no_grad():
        _, after = model(tokens, record=True)
    s = d.factors["res_mlp"].value({"depth": depth})
    D = torch.stack([s * (a - b).flatten() for k in ("W_down", "W_o") for a, b in zip(after[k], before[k])])
    return len(D), (D.sum(0).norm() / D.norm(dim=1).pow(2).sum().sqrt()).item()


def main():
    positions = [(1, 8), (1, 32), (4, 32), (16, 32), (64, 32)]
    print("implied c^2 * P = (coherence^2 - 1) / L * P   (model: roughly constant, ~1)")
    print("P \\ blocks " + "".join(f"{2 * 2 * d:>22d}" for d in (1, 4, 16)))
    for batch, seq in positions:
        P = batch * seq
        cells = []
        for depth in (1, 4, 16):
            vals = [coherence(depth, batch, seq, seed=s) for s in range(3)]
            L = vals[0][0]
            coh = sum(v[1] for v in vals) / len(vals)
            c2 = (coh ** 2 - 1) / L
            cells.append(f"coh {coh:4.2f} c2P {c2 * P:6.2f}")
        print(f"{P:<11d}" + "".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
