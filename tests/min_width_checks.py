"""Helpers of the minimum-width tests: the residual MLP, its executed draws and the binomial detector."""
import functools
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from tensor_engine import SGD, derive_for, min_width, parameterize
from tensor_engine.claims.rates import RESIDUAL_INIT_WINDOW
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.torch_model import GraphModel, Shape

ROOT = Path(__file__).resolve().parent.parent
ALPHA = 1e-3                                                  # level of every binomial test below
TOKENS = {1: torch.tensor([[3]]), 3: torch.tensor([[1, 4, 6]])}


def residual_mlp(depth, act, alpha=Fraction(1, 2), dense=False, biases=False):
    """The residual MLP of `residual_init_window`, unrolled: an embedding (lookup or dense), then per block act, one
    matrix, the multiplier depth^-alpha and the add to the stream, and a head."""
    g = Graph()
    d = g.dim("hidden", width=1)
    source = g.input("x", g.dim("in"), encoding="dense") if dense else g.input("tokens", g.dim("vocab"))
    h = g.linear(source, d, "embed")
    for l in range(depth):
        branch = g.linear(g.act(h, act, name=f"a{l}"), d, f"W{l}")
        if biases:
            branch = g.bias(branch, f"b{l}", zero_init=True)
        a = alpha[l] if isinstance(alpha, (list, tuple)) else alpha
        h = g.add(h, g.scale(branch, Mono.of(depth=-Fraction(a)), name=f"s{l}"), f"h{l + 1}")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


def residual_model(depth, act, alpha=Fraction(1, 2), width=64, dense=False, base_std=None, **kwargs):
    graph = residual_mlp(depth, act, alpha, dense, **kwargs)
    d = derive_for(graph, SGD)
    shape = Shape({"in": 8, "hidden": width, "out": 4, "vocab": 50}, {"width": 1.0, "depth": float(depth)}, {})
    return GraphModel(graph, d, parameterize(d, SGD), shape, base_std=base_std).double()


def not_rejected(fails, seeds, delta):
    """One-sided binomial test of H0: failure probability <= delta, not rejected at ALPHA (the detector the tests
    use)."""
    return stats.binomtest(fails, seeds, delta, alternative="greater").pvalue >= ALPHA


@functools.lru_cache(maxsize=None)
def residual_zoo(depth, act, alpha):
    graph = residual_mlp(depth, act, alpha)
    d = derive_for(graph, SGD)
    return graph, d, parameterize(d, SGD)


def executed_residual_rms(name, depth, act, width, seed, alpha=Fraction(1, 2)):
    """The RMS over the width of the output of parameter `name` of the residual MLP at `width` (the engine's init), one
    token."""
    graph, d, rules = residual_zoo(depth, act, alpha)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape({"in": 8, "hidden": width, "out": 4, "vocab": 50},
                                              {"width": 1.0, "depth": float(depth)}, {})).double()
    return float(model(TOKENS[1], record=True)[1][name][0].pow(2).mean().sqrt())


def executed_in_child(name, depth, act, widths, seeds):
    """`executed_residual_rms` of seeds 0..seeds-1 at each width, run in a child process whose glibc heap serves the
    freed 9-36 M entry matrices again instead of faulting fresh pages in (half the run time; the settings are the
    child's alone, and other allocators ignore them)."""
    env = {**os.environ, "MALLOC_MMAP_MAX_": "0", "MALLOC_TRIM_THRESHOLD_": str(2**31 - 1), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-m", "tests.min_width_checks", name, str(depth), act, str(seeds),
                           *map(str, widths)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    assert done.returncode == 0, done.stderr
    return {int(width): np.array(values) for width, values in json.loads(done.stdout).items()}


def rms_failures(rms, scale, factor):
    return int(np.sum((rms < scale / factor) | (rms > scale * factor)))


def reported_width_holds(act, name, factor, delta):
    """The residual MLP (three blocks, alpha = 1/2) at the reported width and at twice it (100 seeds): the failure rate
    of the output's RMS leaving [scale / F, scale F] is consistent with <= delta (one-sided binomial; the bound is
    sufficient, so this rejects a width too small, not one too large). The embedding is a lookup, so its RMS is the
    draw's."""
    cert = min_width.min_widths(residual_model(3, act), factor, delta)[name]["init"]
    assert cert.claim == RESIDUAL_INIT_WINDOW.name
    widths = (cert.width, 2 * cert.width)
    rms = executed_in_child(name, 3, act, widths, 100)
    for width in widths:
        fails = rms_failures(rms[width], cert.scale, factor)
        assert not_rejected(fails, 100, delta), (act, name, width, fails)


if __name__ == "__main__":       # the child of `executed_in_child`
    name, depth, act, seeds, *widths = sys.argv[1:]
    print(json.dumps({width: [executed_residual_rms(name, int(depth), act, int(width), seed)
                              for seed in range(int(seeds))] for width in widths}))
