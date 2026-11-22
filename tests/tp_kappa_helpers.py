"""Graphs and first-step probes shared by the kappa tests."""
import math
import pickle

from tensor_engine import SGD, Graph, Mono, architecture_part, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.param_geometry import param_geometry
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.validate import _ratios_of

from .disk_cache import payload

BATCH, SEQ = 8, 4
PROBE = {"betas": DEFAULT_BETAS, "batch": BATCH, "seq_len": SEQ, "data": DataLaw.zipf(8)}
Z = 3.0         # every band: z standard errors (two-sided 0.27% under the null)
REPLICAS = 64   # the held-out a's scatter needs them for a bound below kappa
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def readout(g: Graph, x, out, name: str):
    """A plain readout ``name`` of ``x`` behind an eps-free norm of constant gain: z on its sphere, so every upstream
    group's b_perp is exactly 0 (`kappa._radial`)."""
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


def finite_kappa(graph, optimizer, base, width: float, group: str, seeds) -> tuple[float, float]:
    """`tp.kappa.executed`'s kappa and standard error at width ratio ``width``."""
    found = executed(_model(graph, optimizer, base, width), optimizer, group, **PROBE, seeds=seeds)
    return found.kappa, found.se


def _only_first_step(estimates) -> FirstStep:
    (found,) = estimates.values()
    assert isinstance(found, FirstStep), found
    return found


def limit(graph, optimizer, base, group: str, replicas: int, rules=None, ratios=None) -> FirstStep:
    return _only_first_step(first_steps(_model(graph, optimizer, base, rules=rules, ratios=ratios),
                                        optimizer, **PROBE, replicas=replicas, groups={group}))


def build_mlp_sgd_hidden_steps() -> bytes:
    """Compute the unplanted SGD hidden-layer limit and finite-width estimates."""
    graph = mlp()
    found = first_steps(_model(graph, SGD, MLP_BASE), SGD, **PROBE, replicas=REPLICAS, groups={"W_h"})
    measured = finite_kappa(graph, SGD, MLP_BASE, 16.0, "W_h", range(64))
    return pickle.dumps((found, measured))


def mlp_sgd_hidden_steps() -> tuple[FirstStep, tuple[float, float]]:
    """Read a private copy of both estimates and check that the limit is determined."""
    found, measured = pickle.loads(payload("kappa-mlp-sgd-hidden", "tests.tp_kappa_helpers:build_mlp_sgd_hidden_steps"))
    return _only_first_step(found), measured


def _zero_branch(factor: float | None) -> Graph:
    """A hidden layer read by a map W and a zero-initialised map Z, Z's output times a fixed ``factor``, summed into
    the readout R's input."""
    g = Graph()
    x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    z = g.linear(h, n, "Z", zero_init=True)
    s = g.add(g.linear(h, n, "W"), z if factor is None else g.scale(z, Mono.of(), base_factor=factor), "sum")
    g.loss(readout(g, s, g.dim("out"), "R"))
    return g


def assert_jacobian_rescale(optimizer):
    """A fixed factor s on a tensor zero at init changes no value at init and scales Z's Jacobian by s: Z's step moves
    the logits s^(1+d) times as far per unit constant (d its update's gradient degree), so kappa_Z scales by s^(1+d)
    and every other group's by 1. Paired on shared draws (`tp.kappa.ratio`), the models differ only by s: each ratio
    is its power to rounding, inside its interval."""
    base, s = {"in": 8, "hidden": 16, "out": 8}, 2.0
    target = _zero_branch(s)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    part = architecture_part(_model(_zero_branch(None), optimizer, base), _model(target, optimizer, base), optimizer,
                             **PROBE, replicas=REPLICAS)
    for name, scale in (("Z", s), ("W", 1.0), ("W_in", 1.0), ("R", 1.0)):
        (match,) = part.groups[name].matches
        expected = scale ** -(1 + d)
        assert math.isclose(match.ratio, expected, rel_tol=1e-9), name
        assert match.ratio_bounds[0] <= expected <= match.ratio_bounds[1], name


def _constant_layer_norm(control: float | None, level: float = 1.0) -> Graph:
    """LayerNorm (eps 1e-12) of e + Z h, e one value ``level`` S x copied into every hidden entry and Z
    zero-initialised: its input is nonzero at init, its centred mean square zero; ``control`` adds that multiple of h,
    making the statistic control^2 Theta(1), and the readout then reads the LayerNorm through an eps-free norm (b_perp
    exactly 0); without it the LayerNorm's own refusal comes first, and a norm of its eps-dominated output would not
    be neutral."""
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


def refused(found) -> str:
    """The refusals a group's stepped logits read (`kappa.REFUSES`), or "" where it is not refused for them."""
    return found.reason.partition(kappa.REFUSES)[2] if isinstance(found, Undetermined) else ""
