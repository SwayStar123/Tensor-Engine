"""Structural refutations: the same primitives on fault and clean graphs."""
from unittest.mock import patch

from tensor_engine import ADAM, Graph, core, derive_for
from tensor_engine.affine_lineage import Term, smaller_ray, terms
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


def _plant(written, reading, **clean):
    def run(**kwargs):
        d = derive_for(model(written=written, **kwargs), ADAM)
        op = d.graph.tensors["y"].producer
        out = of(op).defn(op).out
        return reading(fold.projected_write(op, out), d) if written else reading(op, d, normalise.parts(out))
    return Plant(run, lambda: run(**clean), fired=bool, silent=lambda reason: not reason)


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


def _identically_zero(factor=-1., power=ONE):
    # A possible unit gain blocks an unconditional signed cut. Exercise the
    # shipped fixed-affine refusal on the nominal unscaled relation.
    from tensor_engine import provenance
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    a = g.act(h, "identity", "normalized")
    b = g.scale(h, power, base_factor=factor)
    g.loss(g.add(a, b, "diff"), CROSS_ENTROPY)
    record, = (c for c in provenance.correlated_operands(g)[0] if c.op == "diff")
    assert not record.cancels  # no unconditional failure across the unit-gain boundary
    return record.incomplete


def _echo(available):
    graph = model(written=True, residue=False)
    with patch.object(core, "_LIB", core._LIB if available else None):
        return terms(graph.tensors["echo"], lambda t: False)


PLANTS = {
    "tensor_engine.affine_lineage:terms": guards(_echo, (True,), [(False,)], DerivationError),
    "tensor_engine.affine_lineage:identically_zero": (Plant(_identically_zero, lambda: _identically_zero(factor=-0.5)),
                                                      Plant(_identically_zero,
                                                            lambda: _identically_zero(power=Mono.of(width=-1)))),
    "tensor_engine.affine_lineage:smaller_ray": Plant(lambda: _ray(Mono.of(width=-1)), lambda: _ray(ONE)),
    "tensor_engine.exponents:nonnegative_ray": Plant(
        lambda: _equality_ray(ONE), lambda: _equality_ray(Mono.of(width=1, heads=1)),
        fired=bool, silent=lambda ray: ray is None),
    "tensor_engine.defn.normalise:centred_share_failure": (_plant(False, normalise.centred_share_failure, fault=False),
                                                       _plant(False, normalise.centred_share_failure, shrink=ONE)),
    "tensor_engine.defn.fold:write_correlation_failure": _plant(True, fold.write_correlation_failure, fault=False),
}
