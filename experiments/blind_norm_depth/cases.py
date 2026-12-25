"""Blind check, normalisation and depth: the case family as engine graphs (`graph`) and the engine's reading of one
case at one shape (`engine`): rules, first-step constants (`step_constants`) and the numbers a plain-torch replica
needs (each parameter's init std, multiplier and lr factor)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from tensor_engine import ADAM, CROSS_ENTROPY, MSE, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.graph import DENSE

OPTIMIZERS = {"sgd": SGD, "adam": ADAM}


@dataclass(frozen=True)
class Case:
    norm: str | None = "rms"        # "rms", "layer" or None
    gain: bool = False
    bias: bool = False              # a zero-init bias after each norm
    # "pre": h + s f(norm(h)); "post": norm(h + s f(h)); "final": h + s f(h), one norm after the stream; "plain": no stream
    order: str = "pre"
    branch: str = "one"             # "one": W act(.); "two": W_b act(W_a .)
    act: str = "tanh"
    alpha: str | None = "1"         # the residual multiplier L^-alpha (None: derived)
    loss: str = "ce"
    data: str = "tokens"            # "tokens": a one-hot lookup; "dense": Gaussian features

    @property
    def label(self) -> str:
        norm = (self.norm or "none") + ("+g" if self.gain else "") + ("+b" if self.bias else "")
        return f"{self.order}/{norm}/{self.branch}/{self.act}/a={self.alpha}/{self.loss}"


def _norm(g: Graph, case: Case, x, name: str):
    if case.norm is None:
        return x
    y = g.norm(x, name, gain=case.gain, kind=case.norm)
    return g.bias(y, name + "_b") if case.bias else y


def _branch(g: Graph, case: Case, x, d):
    if case.branch == "one":
        return g.linear(g.act(x, case.act, name="a"), d, "W")
    return g.linear(g.act(g.linear(x, d, "W_a"), case.act, name="a"), d, "W_b")


def graph(case: Case) -> Graph:
    g = Graph()
    d_in, d, d_out = g.dim("in"), g.dim("n", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding=DENSE) if case.data == "dense" else g.input("x", d_in), d, "U")
    scale = None if case.alpha is None else Mono.of(depth=-Fraction(case.alpha))
    if case.order == "plain":
        h = _branch(g, case, _norm(g, case, h, "ln"), d)
    else:
        h = g.stream(h, "stream", depth=Mono.of(depth=1))
        if case.order == "pre":
            h = g.residual(h, _branch(g, case, _norm(g, case, h, "ln"), d), "res", scale=scale)
        elif case.order == "post":
            head = g.residual(h, _branch(g, case, h, d), "res", scale=scale)
            h = g.stream_map(head, _norm(g, case, head, "ln"), "post") if case.norm else head
        else:
            h = g.residual(h, _branch(g, case, h, d), "res", scale=scale)
    final = _norm(g, case, h, "ln_f") if case.order != "post" else h
    g.loss(g.linear(final, d_out, "v"), CROSS_ENTROPY if case.loss == "ce" else MSE)
    return g
