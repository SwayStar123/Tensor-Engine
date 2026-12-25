"""Which steps turn a normed fixed head on a trained stream, and does the projection's init remove it (P416, P417):

    python -m experiments.saturated_head_turn --widths 64,256,1024,2048 --seeds 6

Path: x -> embed E (16 -> n) -> stream s; s += W2 relu(W1 rms(s)) (one block, hidden n); u = wkv rms(s) (n -> 16);
y = rms(u) (eps 0); loss <out y, t>. One Adam sign step at muP lrs (embed and readout Theta(1), hidden and wkv 1/n),
the projection's init n^-1 (the engine's readout rule) or n^-1/2: a hand-built proxy, its exponents written as the
engine derives them. Measured: R = |du| / |u| per sample, by which parameters step (wkv alone, the stream's alone,
all that reach u), and its endpoint slope over widths.
"""
from __future__ import annotations

import argparse
import math

import torch

STREAM = ("E", "W1", "W2")


def _rms(v: torch.Tensor) -> torch.Tensor:
    return v / v.pow(2).mean(-1, keepdim=True).sqrt()


def _turn(n: int, init: float, stepped: tuple[str, ...], seed: int, base_lr: float) -> float:
    """The mean relative change R of the head's input after one sign step of ``stepped``."""
    g = torch.Generator().manual_seed(seed)
    params = {"E": torch.randn(n, 16, generator=g) / 4, "W1": torch.randn(n, n, generator=g) / math.sqrt(n),
              "W2": torch.randn(n, n, generator=g) / n, "wkv": torch.randn(16, n, generator=g) * n ** -init,
              "out": torch.randn(8, 16, generator=g) / 4}
    x, target = torch.randn(8, 16, generator=g), torch.randn(8, 8, generator=g)
    for p in params.values():
        p.requires_grad_()

    def head(p: dict) -> torch.Tensor:
        s = x @ p["E"].T
        s = s + torch.relu(_rms(s) @ p["W1"].T) @ p["W2"].T
        return _rms(s) @ p["wkv"].T
    u = head(params)
    ((_rms(u) @ params["out"].T) * target).sum().backward()
    lr = {"E": base_lr, "W1": base_lr * 16 / n, "W2": base_lr * 16 / n, "wkv": base_lr * 16 / n, "out": base_lr}
    with torch.no_grad():
        moved = {k: p - lr[k] * p.grad.sign() if k in stepped else p for k, p in params.items()}
        return ((head(moved) - u).norm(dim=-1) / u.norm(dim=-1)).mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--widths", default="64,256,1024,2048")
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-2)
    args = parser.parse_args()
    widths = [int(w) for w in args.widths.split(",")]
    for init in (1.0, 0.5):
        for stepped in (("wkv",), STREAM, STREAM + ("wkv",)):
            r = [sum(_turn(n, init, stepped, s, args.lr) for s in range(args.seeds)) / args.seeds for n in widths]
            slope = math.log(r[-1] / r[0]) / math.log(widths[-1] / widths[0])
            print(f"init n^-{init:g}  steps {'+'.join(stepped):14s} R " + " ".join(f"{v:.3g}" for v in r)
                  + f"  endpoint slope {slope:+.2f}")


if __name__ == "__main__":
    main()
