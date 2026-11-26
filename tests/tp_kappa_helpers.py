"""Graphs and first-step probes shared by the kappa tests."""
import math

import numpy as np

from tensor_engine import Graph, Mono, architecture_part, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.param_geometry import param_geometry
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.validate import _ratios_of

BATCH, SEQ = 8, 4
PROBE = {"betas": DEFAULT_BETAS, "batch": BATCH, "seq_len": SEQ, "data": DataLaw.zipf(8), "run": kappa.Run()}
Z = 3.0         # every band: z standard errors (two-sided 0.27% under the null)
REPLICAS = 64   # the held-out a's scatter needs them for a bound below kappa
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def readout(g: Graph, x, out, name: str):
    """Keep the readout input on a sphere so every upstream group's b_perp is zero."""
    return g.linear(g.norm(x, f"{name}_sphere", gain=False, eps=0.0), out, name)


def mlp(sphere: bool = True) -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h = g.act(g.linear(h, n, "W_h"), "tanh", name="h1")
    g.loss(readout(g, h, d_out, "W_out") if sphere else g.linear(h, d_out, "W_out"))
    return g


def _model(graph, optimizer, base, width=1.0, rules=None, ratios=None) -> GraphModel:
    derivation = derive_for(graph, optimizer)
    return GraphModel(graph, derivation, rules or parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": width, **(ratios or {})}), {}))


def finite_kappa(graph, optimizer, base, width: float, group: str, seeds, probe=PROBE) -> tuple[float, float]:
    found = executed(_model(graph, optimizer, base, width), optimizer, group, **probe, seeds=seeds)
    return found.kappa, found.se


def limit(graph, optimizer, base, group: str, replicas: int, rules=None, ratios=None, probe=PROBE) -> FirstStep:
    (found,) = first_steps(_model(graph, optimizer, base, rules=rules, ratios=ratios), optimizer, **probe,
                           replicas=replicas, groups={group}).values()
    assert isinstance(found, FirstStep), found
    return found


def _zero_branch(factor: float | None) -> Graph:
    """The zero-initialized Z branch contributes zero at init for any fixed factor."""
    g = Graph()
    x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    z = g.linear(h, n, "Z", zero_init=True)
    s = g.add(g.linear(h, n, "W"), z if factor is None else g.scale(z, Mono.of(), base_factor=factor), "sum")
    g.loss(readout(g, s, g.dim("out"), "R"))
    return g


def assert_jacobian_rescale(optimizer):
    """On shared draws, the paired ratio is s**-(1+d) for Z and 1 elsewhere, but for W_in, which reaches the readout's
    sphere through W and Z (dense) and so is refused (`kappa._mixed`).

    Here s scales Z's Jacobian and d is the update's gradient degree.
    """
    base, s = {"in": 8, "hidden": 16, "out": 8}, 2.0
    target = _zero_branch(s)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    part = architecture_part(_model(_zero_branch(None), optimizer, base), _model(target, optimizer, base), optimizer,
                             **SIGN_PROBE, replicas=REPLICAS)
    (refused,) = part.groups["W_in"].matches
    assert "mixes its input's coordinates" in str(refused.ratio), refused
    for name, scale in (("Z", s), ("W", 1.0), ("R", 1.0)):
        (match,) = part.groups[name].matches
        expected = scale ** -(1 + d)
        assert math.isclose(match.ratio, expected, rel_tol=1e-9), name
        assert match.ratio_bounds[0] <= expected <= match.ratio_bounds[1], name


def _constant_layer_norm(control: float | None, level: float = 1.0) -> Graph:
    """The nonzero constant input has zero centred mean square at init.

    Adding control * h gives a control**2 * Theta(1) statistic and the spherical readout sets b_perp to zero.
    """
    g = Graph()
    x, n, one = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("one")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    e = g.reshape(g.expand(g.linear(x, one, "S"), (n, one), "copies", new=(0,)), (n,), "e")
    e = e if level == 1 else g.scale(e, Mono.of(), base_factor=level)
    inner = g.add(e, g.linear(h, n, "Z", zero_init=True), "ez")
    if control is not None:
        inner = g.add(inner, h if control == 1 else g.scale(h, Mono.of(), base_factor=control), "ezh")
    ln = g.norm(inner, "ln", gain=False, kind="layer", eps=1e-12)
    g.loss(g.linear(ln, g.dim("out"), "W") if control is None else readout(g, ln, g.dim("out"), "W"))
    return g


CONSTANT_BASE = {**MLP_BASE, "one": 1}
CONSTANT_PROBE = {**PROBE, "batch": 32}
SIGN_PROBE = {**PROBE, "run": kappa.Run(eps=0.0)}     # the pure sign step: where the fixed-sphere b_perp is derived


def refused(found) -> str:
    """Return the stepped-logit refusal text, if any."""
    return found.reason.partition(kappa.REFUSES)[2] if isinstance(found, Undetermined) else ""


def zipf_stream(vocab: int = 50304, length: int = 1 << 18) -> DataLaw:
    """An i.i.d. Zipf stream (p_i ~ 1 / i), arm (d)'s real-text stand-in."""
    p = 1 / np.arange(1, vocab + 1)
    return DataLaw(stream=np.random.default_rng(0).choice(vocab, length, p=p / p.sum()), vocab=vocab)
