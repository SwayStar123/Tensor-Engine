"""`tensor_engine.rounding_bound`'s kill test: validity, tightness and power on random residual programs.

Each draw is a float32 program (depth 2 to 32, width 4 to 16, five activations, three normalisers, a cancelling
readout) recorded once and compared with its float64 evaluation at nine scalars: per value (the output, the first and
the last weight's gradient) two random entries and the one farthest from float64.

    python -m experiments.rounding_bound_kill_test [--draws 1000]

Per kind and depth it prints the scalars, the violations (a difference above its bound), the largest difference over
its bound, the bound over the difference at the farthest entries, and how often a planted difference of three bounds
is refused and the unplanted one accepted.
"""
from __future__ import annotations

import argparse
import math
import statistics

import torch
import torch.nn.functional as F

from tensor_engine import rounding_bound

ACTIVATIONS = (torch.tanh, F.silu, F.gelu, torch.sigmoid, F.relu)
DEPTHS, WIDTHS, SCALARS = (2, 4, 8, 16, 32), (4, 8, 16), 16


def _normalised(z, norm: int):
    if norm == 0:
        return F.layer_norm(z, z.shape[-1:])
    return F.rms_norm(z, z.shape[-1:], eps=1e-6) if norm == 1 else z / (1 + z.abs().mean(-1, keepdim=True))


def _program(x, weights, activation, norm: int):
    h = x
    for weight in weights:
        z = _normalised(F.linear(h, weight), norm)
        h = h + activation(z) * F.softmax(z, -1)
    return (h * h).sum(-1) - h.mean(-1) * h.sum(-1)


def _rows(draw: int) -> list[dict]:
    generator = torch.Generator().manual_seed(draw)
    depth, width = DEPTHS[draw % 5], WIDTHS[(draw // 3) % 3]
    activation, norm = ACTIVATIONS[(draw // 5) % len(ACTIVATIONS)], (draw // 15) % 3
    x = torch.randn(3, width, generator=generator)
    weights = [(torch.randn(width, width, generator=generator) / math.sqrt(width)).requires_grad_()
               for _ in range(depth)]
    exact_weights = [weight.detach().double().requires_grad_() for weight in weights]
    exact = _program(x.double(), exact_weights, activation, norm)
    exact_gradients = torch.autograd.grad(exact.sum(), exact_weights)
    with rounding_bound.Recording() as recording:
        value = _program(x, weights, activation, norm)
        gradients = torch.autograd.grad(value.sum(), weights)
    compared = [("value", value, exact)] + [("gradient", gradients[index], exact_gradients[index])
                                           for index in (0, depth - 1)]
    rows = []
    for kind, single, double in compared:
        side, difference = rounding_bound.Values(recording, single), (single.detach().double() - double.detach()).reshape(-1)
        farthest = int(difference.abs().argmax())
        for entry in [*torch.randperm(difference.numel(), generator=generator)[:2].tolist(), farthest]:
            tau, _ = rounding_bound.tolerance(*side.bound(entry), SCALARS)
            rows.append({"kind": kind, "depth": depth, "difference": abs(float(difference[entry])), "tau": tau})
        planted = difference.clone()
        planted[farthest] = 3 * tau
        refused = not bool(rounding_bound.decide([(planted, [side])], SCALARS)[0].within[farthest])
        rows[-1].update(farthest=True, planted_refused=refused, clean_accepted=float(difference.abs().max()) <= tau)
    recording.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--draws", type=int, default=1000)
    rows = [row for draw in range(parser.parse_args().draws) for row in _rows(draw)]
    violations = sum(row["difference"] > row["tau"] for row in rows)
    print(f"scalars {len(rows)}  violations {violations}")
    for kind in ("value", "gradient"):
        for depth in DEPTHS:
            chosen = [row for row in rows if row["kind"] == kind and row["depth"] == depth]
            farthest = [row for row in chosen if "farthest" in row]
            slack = sorted(row["tau"] / row["difference"] for row in farthest if row["difference"])
            print(f"{kind:8} depth {depth:2}  scalars {len(chosen):4}  "
                  f"violations {sum(row['difference'] > row['tau'] for row in chosen)}  "
                  f"largest difference / bound {max(row['difference'] / row['tau'] for row in chosen if row['tau']):.3f}  "
                  f"bound / difference at the farthest entry: min {slack[0]:.1f} median "
                  f"{statistics.median(slack):.1f} max {slack[-1]:.0f}  "
                  f"planted refused {sum(row['planted_refused'] for row in farthest)}/{len(farthest)}  "
                  f"unplanted accepted {sum(row['clean_accepted'] for row in farthest)}/{len(farthest)}")


if __name__ == "__main__":
    main()
