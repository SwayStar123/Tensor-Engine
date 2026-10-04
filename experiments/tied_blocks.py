"""Depth-tied blocks: do the layers' propagated changes add coherently? (todo P0.7.1, engine finding 8.)

A change upstream of a residual stream is carried through every layer's block Jacobian J_l: the final stream's response is
v + sum_l (the part block l adds). With independent weights per layer the contributions are uncorrelated and add like a random
sum (sqrt(L) of one); with the SAME weights at every layer (`Graph.tie_depth`) the Jacobians coincide and they add coherently
(L). At branch multiplier L^-1 both give an O(1) response; at L^-1/2 the independent stack's response stays O(1) while the
tied stack's grows like L^1/2. This measures it at init on the executor: perturb the embedding table, and fit the log-log
slope along depth of |change of the final stream| / |change of the stream's input|.

    python -m experiments.tied_blocks [--seeds 3] [--base-depth 2]

`Assumptions.prop_depth_alignment` is then derived (`roles.depth_tied_streams`): aligned for the tied graph, independent for
the untied one.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize, roles
from tensor_engine.solve import DerivationError
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _inputs, _ratios
from tests import models as M

BASE = {"vocab": 64, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 128}
DEPTHS = (2, 4, 8, 16, 32)


def derived(alpha: str, tied: bool):
    """The prop depth alignment the engine derives for the graph, and whether a stable parameterization exists with it."""
    graph = M.deep_transformer(branch_scale=Mono.of(depth=alpha), tied_depth=tied)
    try:
        d = derive_for(graph, ADAM, init_independent_of=("depth",))
        return d.assumptions.prop_depth_alignment, "stable parameterization exists"
    except DerivationError as e:
        return roles.depth_tied_streams(graph) and "aligned", f"none: {str(e).split(': ')[-1]}"


def response(alpha: str, tied: bool, seeds: int, eps: float = 1e-3):
    """Per depth: |change of the final stream| / |change of the embedding output| (mean over seeds). Both graphs run the
    parameterization derived for the independent-blocks reading (the tied one may have none under its own)."""
    graph = M.deep_transformer(branch_scale=Mono.of(depth=alpha), tied_depth=tied)
    d = derive_for(M.deep_transformer(branch_scale=Mono.of(depth=alpha)), ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    gains = []
    for depth in DEPTHS:
        acc = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            shape = Shape(BASE, _ratios("depth", depth / DEPTHS[0]), {"stream": DEPTHS[0]})
            model = GraphModel(graph, d, rules, shape)
            inputs = _inputs(graph, shape, 2, 8)
            with torch.no_grad():
                _, before = model(None, record=True, inputs=inputs)
                embed = model.params["embed__0"]
                embed += eps * torch.randn_like(embed)
                _, after = model(None, record=True, inputs=inputs)
            din = (after["embed"][0] - before["embed"][0]).pow(2).mean().sqrt()
            dout = (after["res_mlp"][-1] - before["res_mlp"][-1]).pow(2).mean().sqrt()
            acc.append((dout / din).item())
        gains.append(float(np.mean(acc)))
    return gains


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    x = np.log(DEPTHS)
    for alpha in ("-1", "-1/2"):
        for tied in (False, True):
            reading, status = derived(alpha, tied)
            gains = response(alpha, tied, args.seeds)
            slope = float(np.polyfit(x, np.log(gains), 1)[0])
            print(f"branch L^{alpha:5s} {'tied  ' if tied else 'untied'} derived {str(reading):11s} ({status}); measured "
                  f"response {[round(g, 2) for g in gains]} slope along depth {slope:+.2f}")


if __name__ == "__main__":
    main()
