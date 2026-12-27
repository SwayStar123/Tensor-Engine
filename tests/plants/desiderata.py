"""The nondegenerate row's check: an open read (`Read.change_open`) is met by its change, the same read without it is
not. The non-lazy comparison (`Derivation._lazy_change`): an attained-compared tensor whose attained own change falls
below its init scale while its whole own change does not fails, in `unmet` and the decided premises alike; so does one
whose whole change falls below it while its attained own change does not."""
from dataclasses import replace
from functools import cache

from tensor_engine import ADAM, Graph, Mono, derive_for, solve
from tensor_engine.assumptions import Decision, non_lazy_tensor
from tensor_engine.desiderata import unwitnessed
from tensor_engine.model_zoo import models as M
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


@cache
def _mlp():
    """The MLP, whose W_h1 compares its attained change alone (its change reads an unattained claim term)."""
    d = derive_for(M.mlp(), ADAM)
    assert "W_h1" in d.attained_compared
    return d


def _attained_short(short: str | None):
    """W_h1's attained own (``short="attained"``) or whole (``"whole"``) change lowered to n^-1, the other kept (its
    init scale is Theta(1)): `unmet`, the failed members and the stated premises all read both comparisons."""
    d = _mlp()
    if short == "attained":
        d = replace(d, attained_own={**d.attained_own, "W_h1": Mono.of(width=-1)})
        assert not replace(d, attained_compared=())._lazy_change("W_h1")       # the whole change alone meets it
    if short == "whole":
        d = replace(d, delta={**d.delta, "W_h1": Mono.of(width=-1)})
    decided = replace(d, stated=(), decided=(), param_stated={})
    solve._decide_desiderata(decided.graph, decided)
    member = non_lazy_tensor("W_h1").name
    failed = {item.name for item in decided.decided if item.outcome is Decision.FAILED}
    assert ("W_h1" in d.unmet().get("non_lazy", {})) == (member in failed) == bool(short)
    assert (member in {s.name for s in decided.stated}) == (not short)
    return d._lazy_change("W_h1")


PLANTS = {"tensor_engine.desiderata:unwitnessed": Plant(lambda: _unwitnessed(False), lambda: _unwitnessed(True)),
          "tensor_engine.solve:Derivation._lazy_change": tuple(
              Plant(lambda short=short: _attained_short(short), lambda: _attained_short(None),
                    fired=lambda found: found != (), silent=lambda found: found == ()) for short in ("attained", "whole"))}
