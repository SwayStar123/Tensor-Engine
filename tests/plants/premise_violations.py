"""Structural refutations: the same primitives on fault and clean graphs."""
from unittest.mock import patch

from tensor_engine import ADAM, Graph, core, derive_for
from tensor_engine.affine_lineage import Term, identically_zero, smaller_ray, terms
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono, ONE, mono_max, nonnegative_ray
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.defn import normalise, fold
from tensor_engine.primitives import of
from tests.plants import Plant, guards


def model(*, written=False, fault=True, shrink=Mono.of(width=-1), eps=0.0, residue=True, wrapper=None):
    g = Graph()
    d_in = g.dim("in", base_size=8)
    d = g.dim("hidden", width=1, base_size=64)
    d_out = g.dim("classes", base_size=8)
    x = g.linear(g.input("data", d_in, encoding="dense"), d, "W_in")
    if written:
        x = g.stream(g.norm(x, "start", gain=False), "stream", depth=ONE)
        branch = g.linear(g.input("noise", d_in, encoding="dense"), d, "W_write") if residue or not fault else None
        if wrapper == "opaque":
            branch = g.act(branch, "relu", name="opaque")
        if fault:
            echo = g.scale(g.stop_gradient(x, "detached"), shrink if wrapper == "scale" else ONE, "echo", base_factor=-1.0)
            branch = g.add(g.scale(branch, shrink, "small"), echo, "write") if residue else echo
            if wrapper == "bias":
                branch = g.bias(branch, "zero_bias")
            if wrapper == "zero":
                branch = g.add(branch, g.zero(x, "zero"), "zero_write")
            if wrapper == "reshape":
                alias = g.dim("alias", width=1, base_size=64)
                branch = g.reshape(g.reshape(branch, (alias,), "rename"), (d,), "restore")
        y = g.residual(x, branch, "y", normalized="step")
    else:
        if fault:
            if wrapper == "constant":
                x = g.zero(x, "zeroed")
            x = g.offset(g.scale(x, shrink, "small"), "translated", value=1.0)
            x = g.scale(x, shrink if wrapper == "scale" else ONE, "reflected", base_factor=-2.0)
            if wrapper == "bias":
                x = g.bias(x, "zero_bias")
            if wrapper == "zero":
                x = g.add(x, g.zero(x, "zero"), "zero_plus_shift")
            if wrapper == "reshape":
                x = g.reshape(x, (g.dim("alias", width=1, base_size=64),), "regroup")
        y = g.norm(x, "y", gain=True, kind="layer", eps=eps)
    g.loss(g.linear(y, d_out, "W_out"), CROSS_ENTROPY)
    return g


def _plant(written, reading, why, clean, **fault):
    """``reading`` of `model` (``fault``) finds what ends in ``why``; of its ``clean`` twin, nothing."""
    def run(**kwargs):
        d = derive_for(model(written=written, **kwargs), ADAM)
        op = d.graph.tensors["y"].producer
        out = of(op).defn(op).out
        return reading(fold.projected_write(op, out), d) if written else reading(op, d, normalise.parts(out))
    return Plant(lambda: run(**fault), lambda: run(**clean), fired=lambda found: found is not None and found[0].endswith(why),
                 silent=lambda found: found is None)


def tiled(mixed: bool):
    """A layer norm over ``r`` of ``h`` features copied along ``r`` (``mixed``: beside as many fresh ones)."""
    g = Graph()
    i, h, r, k = (g.dim(name, **size) for name, size in (("in", {"base_size": 8}), ("h", {"width": 1, "base_size": 64}),
                                                         ("r", {"width": 1, "base_size": 64}), ("k", {"base_size": 8})))
    data = g.input("x", i, encoding="dense")
    x, over = g.expand(g.linear(data, h, "W_in"), (h, r), "copied", new=(1,)), r
    if mixed:
        over = g.dim("joined", width=1, base_size=128)
        x = g.concat([x, g.linear(data, (h, r), "W_varying")], (h, over), "mixed")
    x.layout = ("batch", g.counts.seq, h, over)
    y = g.norm(x, "y", kind="layer", over=(over,), eps=1e-6)
    g.loss(g.linear(g.reshape(y, (g.dim("flat", width=2, base_size=64 * over.base_size),), "flat"), k, "W_out"),
           CROSS_ENTROPY)
    return g


def _centred(graph):
    d = derive_for(graph, ADAM)
    op = d.graph.tensors["y"].producer
    return normalise.centred_share_failure(op, d, normalise.parts(of(op).defn(op).out))


def _ray(shrink):
    d = derive_for(model(shrink=shrink), ADAM)
    return smaller_ray((Term(d.graph.tensors["small"]),), d.forward, ONE)

def _equality_ray(separate):
    skew = Mono.of(width=2, heads=-1)
    upper = mono_max((skew, -skew))
    return nonnegative_ray(-upper - separate, upper.axes)


def cancelled(factor=-1.0, power=ONE):
    """norm(h + factor * power * h): identically zero where the coefficients cancel (`affine_lineage.identically_zero`)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "wte"), "ln0", gain=False), d, "W")
    y = g.add(h, g.scale(h, power, "negh", base_factor=factor), "diff")
    g.loss(g.linear(g.norm(y, "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _identically_zero(**kwargs):
    return identically_zero(cancelled(**kwargs).tensors["diff"])


def _echo(available):
    graph = model(written=True, residue=False)
    with patch.object(core, "_LIB", core._LIB if available else None):
        return terms(graph.tensors["echo"], lambda t: False)


OPEN = {"wrapper": "opaque", "shrink": ONE}

PLANTS = {
    "tensor_engine.affine_lineage:terms": guards(_echo, (True,), [(False,)], DerivationError),
    "tensor_engine.affine_lineage:identically_zero": (Plant(_identically_zero, lambda: _identically_zero(factor=-0.5)),
                                                      Plant(_identically_zero,
                                                            lambda: _identically_zero(power=Mono.of(width=-1)))),
    "tensor_engine.affine_lineage:smaller_ray": Plant(lambda: _ray(Mono.of(width=-1)), lambda: _ray(ONE)),
    "tensor_engine.exponents:nonnegative_ray": Plant(
        lambda: _equality_ray(ONE), lambda: _equality_ray(Mono.of(width=1, heads=1)),
        fired=bool, silent=lambda ray: ray is None),
    "tensor_engine.defn.normalise:centred_share_failure": (
        _plant(False, normalise.centred_share_failure, "leaves only a smaller RMS", {"shrink": ONE}),
        _plant(False, normalise.centred_share_failure, "removes its nonzero constant at init", {"shrink": ONE},
               wrapper="constant"),
        Plant(lambda: _centred(tiled(False)), lambda: _centred(tiled(True)), silent=lambda found: found is None,
              fired=lambda found: found is not None and "every entry in each statistic is an exact copy" in found[0])),
    "tensor_engine.defn.fold:write_correlation_failure": (
        # a rectified (not fresh) remainder of the copy's size may correlate with the stream either way: unproved
        _plant(True, fold.write_correlation_failure, "the centred remainder does not dominate it", OPEN),
        _plant(True, fold.write_correlation_failure, "the remainder is smaller", OPEN, wrapper="opaque"),
        # the write is the echo alone; the fresh branch alone holds no copy
        _plant(True, fold.write_correlation_failure, "there is no remainder", {"fault": False}, residue=False)),
}
