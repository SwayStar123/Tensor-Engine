"""Graphs and first-step probes shared by the kappa tests."""
from tensor_engine.objectives import CROSS_ENTROPY

from tensor_engine import Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import FirstStep, first_steps
from tensor_engine.validate import _ratios_of

BATCH, SEQ = 8, 4
PROBE = {"betas": DEFAULT_BETAS, "batch": BATCH, "seq_len": SEQ, "data": DataLaw.zipf(8)}
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def readout(g: Graph, x, out, name: str):
    """Keep the readout input on a sphere so every upstream group's b_perp is zero."""
    return g.linear(g.norm(x, f"{name}_sphere", gain=False, eps=0.0), out, name)


def mlp(sphere: bool = True) -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h = g.act(g.linear(h, n, "W_h"), "tanh", name="h1")
    g.loss(readout(g, h, d_out, "W_out") if sphere else g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def _model(graph, optimizer, base, width=1.0, rules=None, ratios=None) -> GraphModel:
    derivation = derive_for(graph, optimizer)
    return GraphModel(graph, derivation, rules or parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": width, **(ratios or {})}), {}))


def limit(graph, optimizer, base, group: str, replicas: int, rules=None, ratios=None) -> FirstStep:
    (found,) = first_steps(_model(graph, optimizer, base, rules=rules, ratios=ratios), optimizer, **PROBE,
                           replicas=replicas, groups={group}).values()
    assert isinstance(found, FirstStep), found
    return found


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
    g.loss(g.linear(ln, g.dim("out"), "W") if control is None else readout(g, ln, g.dim("out"), "W"), CROSS_ENTROPY)
    return g


CONSTANT_BASE = {**MLP_BASE, "one": 1}
CONSTANT_PROBE = {**PROBE, "batch": 32}


def refused(found) -> str:
    """Return the stepped-logit refusal text, if any."""
    return found.reason.partition(kappa.REFUSES)[2] if isinstance(found, Undetermined) else ""


REPLICAS = 64   # the held-out a's scatter needs them for a bound below kappa
