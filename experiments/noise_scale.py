"""Gradient noise scale B_noise = tr(Sigma) / |G|^2 (McCandlish et al. 2018), in sequences.

Unbiased two-batch estimator: with |G_B|^2 = |G|^2 + tr(Sigma)/B measured at a small batch
B_s and a big batch B_b,
    |G|^2     ~ (B_b |G_Bb|^2 - B_s |G_Bs|^2) / (B_b - B_s)
    tr(Sigma) ~ (|G_Bs|^2 - |G_Bb|^2) / (1/B_s - 1/B_b)
Batches below B_noise are noise-dominated (engine regime "noise": lr ~ sqrt(B)); batches well
above it are signal-dominated (regime "signal": no batch scaling). Measured on the same small
engine-parameterised transformer and TinyStories bytes as experiments/batch_transfer.py.

    python -m experiments.noise_scale
"""
import numpy as np
import torch

from tensor_engine import Adam, derive, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tests.models import deep_transformer
from experiments.batch_transfer import BASE, BASE_DEPTH, SEQ
from experiments.position_correlation import DATA, windows


def grad_sq_norm(model, data, batch, rng):
    seq = windows(data, batch, SEQ, rng)
    logits, _ = model(seq[:, :-1])
    model.zero_grad()
    loss_fn(logits, seq[:, 1:]).backward()
    return sum(p.grad.double().pow(2).sum().item() for p in model.params.values())


def noise_scale(model, data, rng, small=4, big=64, repeats=16):
    gs = np.mean([grad_sq_norm(model, data, small, rng) for _ in range(repeats)])
    gb = np.mean([grad_sq_norm(model, data, big, rng) for _ in range(repeats // 4)])
    signal = (big * gb - small * gs) / (big - small)
    trace = (gs - gb) / (1 / small - 1 / big)
    return trace / signal


def main():
    raw = np.frombuffer(open(DATA, "rb").read(), dtype=np.uint8)
    data = raw[: int(len(raw) * 0.9)]
    graph = deep_transformer()
    d = derive(graph, init_independent_of=("depth",))
    rules = parameterize(d, Adam())
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": 2.0, "depth": 2.0}, BASE_DEPTH)).cuda()
    opt = torch.optim.Adam(param_groups(model, 0.008, 1e-12))
    rng = np.random.default_rng(0)
    trained = 0
    for step in (0, 50, 200, 800):
        while trained < step:
            seq = windows(data, 16, SEQ, rng)
            logits, _ = model(seq[:, :-1])
            opt.zero_grad()
            loss = loss_fn(logits, seq[:, 1:])
            loss.backward()
            opt.step()
            trained += 1
        estimates = [noise_scale(model, data, rng) for _ in range(3)]
        note = "init" if step == 0 else f"loss {loss.item():.2f}"
        print(f"step {step:4d} ({note:9s})  B_noise ~ {np.median(estimates):7.1f} sequences "
              f"(= {np.median(estimates) * SEQ:,.0f} tokens)   estimates {[round(e, 1) for e in estimates]}")


if __name__ == "__main__":
    main()
