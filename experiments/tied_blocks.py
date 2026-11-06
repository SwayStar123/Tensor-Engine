"""Depth-tied blocks: do the layers' propagated changes add coherently? (todo P0.7.1, engine finding 8.)

A change upstream of a residual stream is carried through every layer's block Jacobian J_l: the final stream's response is
v + sum_l (the part block l adds). With independent weights per layer the contributions are uncorrelated and add like a random
sum (sqrt(L) of one); with the SAME weights at every layer (`Graph.tie_depth`) the Jacobians coincide and they add coherently
(L). At branch multiplier L^-1 both give an O(1) response; at L^-1/2 the independent stack's response stays O(1) while the
tied stack's grows like L^1/2. This measures it at init on the executor: perturb the embedding table, and fit the log-log
slope along depth of |change of the final stream| / |change of the stream's input|.

    python -m experiments.tied_blocks [--seeds 3] [--base-depth 2]

The prop channel's depth coherence is then derived (`rules.depth_coherence`, `roles.depth_tied_streams`): aligned for the tied
graph, independent for the untied one.

The other two sums over depth that a tie makes coherent, measured the same way (L = 2 .. 32, executor, init):
  (a) the forward sum of the branches: RMS of (final stream - stream input) at branch multiplier L^-alpha,
  (b) the tied weight's gradient accumulation: the RMS gradient of the one shared W_q divided by the RMS gradient of one layer's
      independent W_q (the same graph untied): L for a coherent sum over layers, L^1/2 for a CLT sum.
`solve._tied_gradient_gains` and `residual._tied` render the coherent readings, stated (`Derivation.stated`: the layers'
inputs are taken as near-identical); these are the measurements that read how near that is.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize, roles
from tensor_engine.assumptions import Coherence
from tensor_engine.rules import Channel, aligned_gain, depth_coherence
from tensor_engine.solve import DerivationError
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _inputs, _ratios
from tensor_engine.model_zoo import models as M

BASE = {"vocab": 64, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 128}
DEPTHS = (2, 4, 8, 16, 32)


def derived(alpha: str, tied: bool):
    """The residuals the engine derives as depth-tied (their prop channel coherent), and whether a stable
    parameterization exists."""
    graph = M.deep_transformer(branch_scale=Mono.of(depth=alpha), tied_depth=tied)
    try:
        d = derive_for(graph, ADAM, init_independent_of=("depth",))
        return d.assumptions.depth_tied, "stable parameterization exists"
    except DerivationError as e:
        return tuple(roles.depth_tied_residuals(graph)), f"none: {str(e).split(': ')[-1]}"


def graph_sum_exponent(graph: Graph, residual: str, scale: Mono, channel: Channel | None = None) -> float:
    """The depth exponent of the sum over the L blocks of ``residual``'s writes (branch multiplier ``scale``) the engine reads:
    the multiplier's plus the sum's gain, coherent when it derives the stream as tied (`roles.depth_tied_residuals`), a
    random sum otherwise. ``channel``: the propagated change's (`rules.depth_coherence`), None: the forward writes'."""
    tied = residual in roles.depth_tied_residuals(graph)
    how = Coherence.ALIGNED if tied and channel is None else Coherence.INDEPENDENT if channel is None else \
        depth_coherence(channel, tied)
    return float(scale.get("depth") + aligned_gain(Mono.of(depth=1), how).get("depth"))


def sum_exponent(alpha: str, tied: bool, channel: Channel | None = None) -> float:
    """`graph_sum_exponent` of the zoo transformer's last residual at branch L^alpha."""
    graph = M.deep_transformer(branch_scale=Mono.of(depth=alpha), tied_depth=tied)
    return graph_sum_exponent(graph, "res_mlp", Mono.of(depth=alpha), channel)


def response_exponent(alpha: str, tied: bool) -> float:
    """The response of the final stream to an upstream change: the change itself, Theta(1), plus the blocks' propagated sum."""
    return max(0.0, sum_exponent(alpha, tied, Channel.PROP))


def response(alpha: str, tied: bool, seeds: int, eps: float = 1e-3, first_seed: int = 0):
    """Per depth: |change of the final stream| / |change of the embedding output| (mean over seeds). Both graphs run the
    parameterization derived for the independent-blocks reading (the tied one may have none under its own)."""
    graph = M.deep_transformer(branch_scale=Mono.of(depth=alpha), tied_depth=tied)
    d = derive_for(M.deep_transformer(branch_scale=Mono.of(depth=alpha)), ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    gains = []
    for depth in DEPTHS:
        acc = []
        for seed in range(first_seed, first_seed + seeds):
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


def _setup(alpha: str, tied: bool, depth: int, seed: int, rules_d):
    graph = M.deep_transformer(branch_scale=Mono.of(depth=alpha), tied_depth=tied)
    torch.manual_seed(seed)
    shape = Shape(BASE, _ratios("depth", depth / DEPTHS[0]), {"stream": DEPTHS[0]})
    model = GraphModel(graph, rules_d[0], rules_d[1], shape)
    return graph, shape, model


def forward_sum(alpha: str, tied: bool, seeds: int, first_seed: int = 0):
    """Per depth: RMS of (final stream - embedding output) at init, the sum of the L branches' writes (mean over seeds)."""
    d = derive_for(M.deep_transformer(branch_scale=Mono.of(depth=alpha)), ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    out = []
    for depth in DEPTHS:
        acc = []
        for seed in range(first_seed, first_seed + seeds):
            graph, shape, model = _setup(alpha, tied, depth, seed, (d, rules))
            with torch.no_grad():
                _, rec = model(None, record=True, inputs=_inputs(graph, shape, 2, 8))
            acc.append((rec["res_mlp"][-1] - rec["embed"][0]).pow(2).mean().sqrt().item())
        out.append(float(np.mean(acc)))
    return out


def gradient_accumulation(alpha: str, seeds: int, weight: str = "W_q", first_seed: int = 0):
    """Per depth: RMS gradient of the shared ``weight`` of the tied stack / RMS gradient of one layer's independent copy in the
    untied stack (mean over that stack's layers and over seeds), at init on one batch."""
    from tensor_engine.validate import _mean_loss
    d = derive_for(M.deep_transformer(branch_scale=Mono.of(depth=alpha)), ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    out = []
    for depth in DEPTHS:
        ratios = []
        for seed in range(first_seed, first_seed + seeds):
            rms = {}
            for tied in (True, False):
                graph, shape, model = _setup(alpha, tied, depth, seed, (d, rules))
                targets = torch.randint(0, BASE["vocab"], (2, 8))
                logits, _ = model(None, inputs=_inputs(graph, shape, 2, 8))
                _mean_loss(graph, logits, targets, 2).backward()
                grads = [p.grad.pow(2).mean().sqrt().item() for k, p in model.params.items() if k.startswith(weight + "__")]
                rms[tied] = float(np.mean(grads))
            ratios.append(rms[True] / rms[False])
        out.append(float(np.mean(ratios)))
    return out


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
    for alpha in ("-1", "-1/2"):
        for tied in (False, True):
            sums = forward_sum(alpha, tied, args.seeds)
            print(f"(a) branch L^{alpha:5s} {'tied  ' if tied else 'untied'} forward sum of the branches "
                  f"{[round(v, 2) for v in sums]} slope along depth {np.polyfit(x, np.log(sums), 1)[0]:+.2f}")
    for alpha in ("-1", "-1/2"):
        ratios = gradient_accumulation(alpha, args.seeds)
        print(f"(b) branch L^{alpha:5s} tied / one untied layer's gradient of W_q {[round(v, 2) for v in ratios]} "
              f"slope along depth {np.polyfit(x, np.log(ratios), 1)[0]:+.2f} (coherent 1, CLT 1/2)")


if __name__ == "__main__":
    main()
