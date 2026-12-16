"""The nondegenerate row's check: an open read (`Read.change_open`) is met by its change, the same read without it is
not."""
from dataclasses import replace
from functools import cache

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.desiderata import unwitnessed
from tensor_engine.objectives import CROSS_ENTROPY
from tests.plants import Plant


def open_scores() -> Graph:
    """Attention whose head_dim grows: a norm bias shifts the keys alike, which the softmax may absorb, so its scores
    read is open; muP's 1/d score multiplier leaves its init n^-1/2, its change Theta(1)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    a = g.bias(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln"), "ln_b")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.linear(g.reshape(o, (d,), "merge"), vocab, "head"), CROSS_ENTROPY)
    return g


@cache
def _scores_read():
    d = derive_for(open_scores(), ADAM)
    return d, next(r for r in d.reads if r.tensor == "scores")


def _unwitnessed(open_change: bool):
    d, read = _scores_read()
    return unwitnessed(read if open_change else replace(read, change_open=False), d, {"width": 1})


PLANTS = {"tensor_engine.desiderata:unwitnessed": Plant(lambda: _unwitnessed(False), lambda: _unwitnessed(True))}
