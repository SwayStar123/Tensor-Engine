"""Every public reader of a derivation on graphs where some parameters get no loss gradient (`onset.gradientless`):
such a parameter keeps a frozen `ParamResult` (its init, no step, no gradient), so each reader runs and returns what it
returns on the same graph with those parameters frozen explicitly."""
import json

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, MultiplierFree, derive_for, export_rules, lint, parameterize
from tensor_engine.bounds import bounds
from tensor_engine.claims.coefficient_certificates import certify_derivation
from tensor_engine.formats import BF16
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.compare import compare

from tests.test_frozen import detached_branch, hourglass_with_cut


def _dense(g: Graph, d, name: str = "W_e"):
    return g.linear(g.input("x", g.dim("in"), encoding="dense"), d, name)


def detached_weight(g: Graph):
    """W_d's use is detached: its input W_e still gets the gradient through it."""
    d = g.dim("d", width=1)
    y = g.linear(_dense(g, d), d, "W_d")
    y.producer.attrs["parameter_detached"] = True
    g.loss(g.linear(g.act(y, "relu", name="act"), g.dim("out"), "W_out"))
    return ("W_d",)


def detached_bias(g: Graph):
    d = g.dim("d", width=1)
    y = g.bias(_dense(g, d), "b_cut", zero_init=False)
    y.producer.attrs["parameter_detached"] = True
    g.loss(g.linear(g.act(y, "relu", name="act"), g.dim("out"), "W_out"))
    return ("b_cut",)


def one_hot_bias(g: Graph):
    """A random bias nothing reads, on a one-hot embedding."""
    d = g.dim("d", width=1)
    h = g.linear(g.input("tok", g.dim("vocab")), d, "W_emb")
    g.bias(h, "b_dead", zero_init=False)
    g.loss(g.linear(g.act(h, "tanh", name="act"), g.dim("out"), "W_out"))
    return ("b_dead",)


def per_copy_bias(g: Graph):
    """A random per-copy bias nothing reads, on an expand's copies."""
    n, d = g.dim("n"), g.dim("d", width=1)
    copies = g.expand(_dense(g, d), (n, d), "copies")
    g.bias(copies, "dead", dims=(n, d), zero_init=False)
    g.loss(g.linear(g.feature_reduce(g.act(copies, "tanh", name="act"), n, d, "mean", "mean", (2,), False),
                    g.dim("out"), "W_out"))
    return ("dead",)


def pooled(g: Graph):
    """A pool with a random positional bias behind a stop_gradient."""
    d = g.dim("d", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    p = g.pool(g.linear(x, d, "W_v"), g.linear(x, d, "W_z"), g.dim("block"), "pooled", zero_init=False)
    g.loss(g.linear(g.stop_gradient(p, "sg"), g.dim("out"), "W_out"))
    return ("W_v", "W_z", "pooled_bias")


def detached_normalised_residual(g: Graph):
    """A whole normalised residual (its step size `step` included) behind a stop_gradient."""
    d, f = g.dim("d_model", width=1), g.dim("d_ff", width=1)
    h = g.stream(g.norm(_dense(g, d), "en", gain=False), "stream", depth=Mono.of(depth=1))
    b = g.norm(g.linear(g.act(g.linear(h, f, "W_a"), "relu", name="act"), d, "W_b"), "bn", gain=False, eps=1e-6)
    r = g.stop_gradient(g.residual(h, b, "res", normalized="step"), "sg")
    g.loss(g.linear(r, g.dim("out"), "W_out"))
    return ("W_e", "W_a", "W_b", "step")


def built(build, frozen: bool) -> tuple[Graph, tuple[str, ...]]:
    g = Graph()
    cut = build(g)
    if frozen:
        g.freeze(*cut)
    return g, cut


CASES = {
    "detached_weight": lambda frozen: built(detached_weight, frozen),
    "detached_bias": lambda frozen: built(detached_bias, frozen),
    "one_hot_bias": lambda frozen: built(one_hot_bias, frozen),
    "per_copy_bias": lambda frozen: built(per_copy_bias, frozen),
    "normalised_branch": lambda frozen: (detached_branch("norm_step", ("W_a", "W_b") if frozen else ()),
                                           ("W_a", "W_b")),
    "detached_normalised_residual": lambda frozen: built(detached_normalised_residual, frozen),
    "hourglass_cut": lambda frozen: (hourglass_with_cut(frozen), ("W_cut",)),
    "pooled": lambda frozen: built(pooled, frozen),
}


# readers that refuse a graph outside their reach, frozen or not: (case, reader) -> the refusal
REFUSED = {("detached_weight", "tp"): "detached use of grown parameter 'W_d'",
           ("detached_normalised_residual", "certificates"):
               "the engine's solution is infeasible for its own LP (unbounded)"}


def _refusal(read, error):
    """``read()``, or the message of its ``error`` refusal."""
    try:
        return read()
    except error as refused:
        return str(refused)


def _readings(g: Graph, cut: tuple[str, ...]) -> dict:
    """Every public reader's output on ``g`` (its derivation's parameters, by value)."""
    d = derive_for(g, ADAM)          # runs the capture-law propagation
    rules = parameterize(d, ADAM)
    sizes = {name: 2 if name == "block" else 8 for name in g.dims}
    model = GraphModel(g, d, rules, Shape(sizes, dict.fromkeys(g.scaling_axes, 1.0), {"stream": 2}))
    inputs = {t.name: torch.randn(4, 2, *(sizes[x.name] for x in t.dims), generator=torch.Generator().manual_seed(0))
              for t in g.tensors.values() if t.encoding == "dense"}

    def certificates():
        _, targets, certificate = certify_derivation(lambda: derive_for(g, ADAM), ADAM, MultiplierFree())
        return [(t.target, t.certified, t.reason) for t in targets], certificate.coefs

    def tp():
        return [str(row) for row in compare(g, d, rules, ADAM, sizes, torch.zeros(4, 2, dtype=torch.long),
                                            torch.ones(4, 2, dtype=torch.long), virtual=64, sample=256,
                                            inputs=inputs or None, base_depth={"stream": 2}, ratios={"depth": 1.0})]
    return {
        "params": {name: (r.sigma, r.mu, r.grad, r.grad_init) for name, r in d.params.items()},
        "cut": {name: (d.params[name].sigma == d.scales[name].sigma, d.params[name].mu, d.params[name].grad,
                       rules[name].init_std == d.scales[name].sigma, rules[name].lr) for name in cut},
        "rules": rules,
        "init": {key: tuple(p.shape) for key, p in model.params.items()},
        "bounds": [bounds(d, d, axis, first) for axis in sorted(g.scaling_axes) for first in (True, False)],
        "accumulation": accumulation_errors(d, BF16, "nearest"),
        "certificates": _refusal(certificates, ValueError),
        "tp": _refusal(tp, NotImplementedError),
        "lint": lint(g, derivation=d),
        "export": json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes=dict.fromkeys(g.scaling_axes, 32)),
                             sort_keys=True),
    }


@pytest.mark.parametrize("case", CASES)
def test_every_reader_sees_a_gradientless_parameter_as_frozen(case):
    graph, cut = CASES[case](False)
    found, frozen = _readings(graph, cut), _readings(*CASES[case](True))
    assert set(found["params"]) == set(graph.params)
    assert found["cut"] == dict.fromkeys(cut, (True, None, None, True, None))
    assert found == frozen
    assert {reader: found[reader] for reader in ("certificates", "tp") if isinstance(found[reader], str)} == {
        reader: why for (refused, reader), why in REFUSED.items() if refused == case}
