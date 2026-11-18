"""Adversarial probes of the readings `measurable` discharges for a contraction's rotated operand
(`UNCORRELATED_COORDINATES`), run after the discharge widened. Each graph is a q . k contraction whose operands are
built by one chain; the engine's verdict (`derive_for(...).stated`) is held against the executed operand's correlation
over HEADS independent heads (`_off_diagonal`: at most the chain's calibrated null quantile, `OWN_OFF`; at least 10
for a correlation).

Stated and measured correlated: a nonzero mean or a shared random vector before the rotation, unequal moments in a
pair. Discharged and measured at the null: odd per-entry maps, a tied projection, a repeat of whole heads, the order
of a norm and a rotation."""
import functools

import pytest
import torch

from tensor_engine import Graph, measurable
from tests.test_measurable import Experiment, build
from tests.test_measurable_controls import (CALIBRATION_SEEDS, HEADS, VALIDATION_SEEDS, _off_diagonal,
                                            _states_uncorrelated, check_threshold)

SIZES = {"vocab": 8, "d_model": 16, "heads": HEADS, "head_dim": 8, "half": 4, "kv": HEADS // 2}


def _attention(operand) -> Graph:
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim")
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k = (operand(g, h, heads, head_dim, c) for c in "qk")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    v = g.linear(h, (heads, head_dim), "W_v")
    g.loss(g.linear(g.attend(g.softmax(scores, "probs"), v, "attn"), vocab, "unembed"))
    return g


def _normed(g, h, heads, head_dim, c, **norm):
    return g.norm(g.linear(h, (heads, head_dim), f"W_{c}"), f"{c}_norm", over=(head_dim,), gain_dims=(head_dim,), **norm)


def _rotated(g, x, head_dim, c):
    return g.rope(x, f"{c}_out", over=head_dim)


def _bias(g, h, heads, head_dim, c):
    x = g.bias(g.linear(h, (heads, head_dim), f"W_{c}"), f"b_{c}", dims=(head_dim,), zero_init=False)
    return _rotated(g, g.norm(x, f"{c}_norm", over=(head_dim,), gain_dims=(head_dim,)), head_dim, c)


def _offset(g, h, heads, head_dim, c):
    return _rotated(g, g.offset(_normed(g, h, heads, head_dim, c), f"{c}_shift", value=1.0), head_dim, c)


def _relu(g, h, heads, head_dim, c):
    x = g.act(g.linear(h, (heads, head_dim), f"W_{c}"), "relu", f"{c}_act")
    return _rotated(g, g.norm(x, f"{c}_norm", over=(head_dim,), gain_dims=(head_dim,)), head_dim, c)


def _halves(g, h, heads, head_dim, c, tied: bool, weight: float):
    """The features: the half of a projection of h and the half of a projection of tanh(h), concatenated and rotated
    (tied: the same matrix reads both; weight: the second half's factor)."""
    half = g.dims["half"] if "half" in g.dims else g.dim("half")
    first = g.linear(h, (heads, half), f"W_{c}a")
    other = g.act(h, "tanh", f"{c}_h2") if tied else h
    second = g.linear(other, (heads, half), f"W_{c}b", **({"shared": f"W_{c}a"} if tied else {}))
    second = g.scale(second, name=f"{c}_second", base_factor=weight)
    return _rotated(g, g.concat([first, second], (heads, head_dim), f"{c}_cat"), head_dim, c)


def _tied_projection(g, h, heads, head_dim, c):
    x = g.linear(h, (heads, head_dim), f"W_{c}", **({"shared": "W_q"} if c == "k" else {}))
    return _rotated(g, g.norm(x, f"{c}_norm", over=(head_dim,), gain_dims=(head_dim,)), head_dim, c)


def _tanh_before_norm(g, h, heads, head_dim, c):
    x = g.act(g.linear(h, (heads, head_dim), f"W_{c}"), "tanh", f"{c}_act")
    return _rotated(g, g.norm(x, f"{c}_norm", over=(head_dim,), gain_dims=(head_dim,)), head_dim, c)


def _l2_scaled_detached(g, h, heads, head_dim, c):
    x = g.stop_gradient(g.scale(_normed(g, h, heads, head_dim, c, kind="l2"), name=f"{c}_flip", base_factor=-1.0),
                        f"{c}_sg")
    return _rotated(g, x, head_dim, c)


def _repeated_heads(g, h, heads, head_dim, c):
    kv = g.dims["kv"] if "kv" in g.dims else g.dim("kv")
    x = g.norm(g.linear(h, (kv, head_dim), f"W_{c}"), f"{c}_norm", over=(head_dim,), gain_dims=(head_dim,))
    return g.expand(_rotated(g, x, head_dim, c), (heads, head_dim), f"{c}_rep", new=())


def _model(graph: Graph) -> Experiment:
    return Experiment(*build(graph, {d.name: SIZES[d.name] for d in graph.dims.values()}, batch=2, seq=3))


def _query(graph: Graph, recorded: dict) -> torch.Tensor:
    """The executed query operand, over its distinct heads (a repeat of every head twice: every other one)."""
    return recorded["q_rep"][0][:, :, ::2] if "q_rep" in graph.tensors else recorded["q_out"][0]


STATED = {
    "random bias shared by every head": _bias,
    "constant shift before the rotation": _offset,
    "relu before the norm": _relu,
    "halves of unequal scale joined": lambda g, h, he, hd, c: _halves(g, h, he, hd, c, False, 0.2),
    "halves of one tied matrix joined": lambda g, h, he, hd, c: _halves(g, h, he, hd, c, True, 1.0),
}
DISCHARGED = {
    "tanh before the norm": _tanh_before_norm,
    "W_k tied to W_q": _tied_projection,
    "negated, detached l2 norm": _l2_scaled_detached,
    "kv heads repeated after the rotation": _repeated_heads,
}
# Each discharged chain's own (1 - ALPHA) quantile of `_off_diagonal` of its query at its operating point, recorded to 3
# figures (`test_own_null_calibration`): the controls' certified null (`OFF`) is a normed Gaussian's (uniform on the
# sphere) at their data, and these differ in the entries' law (tanh), the data drawn, or the distinct heads (N / 2).
OWN_OFF = {"tanh before the norm": 1.18, "W_k tied to W_q": 1.13, "negated, detached l2 norm": 1.07,
           "kv heads repeated after the rotation": 1.13}


@functools.cache
def _null_draws(name: str) -> list[float]:
    """`_off_diagonal` of the query per init draw (seeds 1 .. CALIBRATION_SEEDS + VALIDATION_SEEDS, none the check's
    seed 0) of the shipped chain, the data fixed."""
    graph = _attention(DISCHARGED[name])
    exp = _model(graph)
    return [_off_diagonal(_query(graph, exp.draw(seed)))
            for seed in range(1, CALIBRATION_SEEDS + VALIDATION_SEEDS + 1)]


@pytest.mark.slow
@pytest.mark.parametrize("name", DISCHARGED)
def test_own_null_calibration(name):
    """Each chain's `OWN_OFF` against CALIBRATION_SEEDS = 2000 draws and VALIDATION_SEEDS = 2000 disjoint ones, as
    `test_null_calibration` checks the controls' (`check_threshold`), and the correlated chains' 10 at least twice
    beyond it."""
    draws = _null_draws(name)
    check_threshold(name, draws[:CALIBRATION_SEEDS], draws[CALIBRATION_SEEDS:], OWN_OFF[name])
    assert 10 >= 2 * OWN_OFF[name]


@pytest.mark.parametrize("name", STATED)
def test_a_correlated_operand_is_stated_and_measured_correlated(name):
    """A shared mean (bias, shift, relu) or unequal moments of a rotated pair: correlated entries, and the engine
    states the reading."""
    graph = _attention(STATED[name])
    assert _states_uncorrelated(graph), name
    assert _off_diagonal(_query(graph, _model(graph).base)) >= 10, name


@pytest.mark.parametrize("name", DISCHARGED)
def test_an_uncorrelated_operand_is_discharged_and_measured_at_the_null(name):
    """An odd per-entry map, a tied projection (each operand alone), a repeat of whole heads: the entries stay
    uncorrelated, certified at the contraction, and measured inside the chain's own calibrated null threshold
    (`OWN_OFF`, level 1e-2; a repeat of every head twice: over the distinct heads)."""
    graph = _attention(DISCHARGED[name])
    facts = measurable.analyse(graph)
    operand = graph.tensors["q_rep" if "q_rep" in graph.tensors else "q_out"]
    assert measurable.uncorrelated_along(facts, operand, operand.dims.index(graph.dims["head_dim"])), name
    assert not _states_uncorrelated(graph), name
    assert _off_diagonal(_query(graph, _model(graph).base)) <= OWN_OFF[name], name
