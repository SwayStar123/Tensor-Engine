"""Structural refutations: the same primitives on fault and clean graphs."""
from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.affine_lineage import identically_zero
from tensor_engine.exponents import Mono, ONE
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.errors import FirstStepRefused
from tensor_engine.primitives.norm import _layer_failures, _require_mean_law
from tensor_engine.primitives.residual import _write_correlation_failure
from tests.plants import Plant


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


def _copy(copied):
    g = Graph()
    i, h = g.dim("in", base_size=8), g.dim("h", width=1, base_size=64)
    r = g.dim("r", width=1, base_size=64)
    x = g.linear(g.input("x", i, encoding="dense"), h if copied else (h, r), "W_in")
    if copied:
        x = g.expand(x, (h, r), "copied", new=(1,))
    y = g.norm(x, "y", kind="layer", over=(r,), eps=1e-6)
    flat = g.dim("flat", width=2, base_size=4096)
    g.loss(g.linear(g.reshape(y, (flat,), "merge"), i, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    return _layer_failures(d.graph.tensors["y"].producer, d)


def _failure(fault, *, written=False, constant=False):
    from types import SimpleNamespace
    d = derive_for(model(written=written, fault=fault, shrink=ONE), ADAM)
    op = d.graph.tensors["y"].producer
    if written:
        return _write_correlation_failure(op, d)
    if constant:
        ctx = SimpleNamespace(refuted=lambda op, name: (op.output.name, name) in d.refuted_premises)
        return _require_mean_law(op, ctx)
    return _layer_failures(op, d)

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


PLANTS = {
    "tensor_engine.affine_lineage:identically_zero": (Plant(_identically_zero, lambda: _identically_zero(factor=-0.5)),
                                                      Plant(_identically_zero,
                                                            lambda: _identically_zero(power=Mono.of(width=-1)))),
    "tensor_engine.primitives.norm:_layer_failures": (
        Plant(lambda: _copy(True), lambda: _copy(False), fired=bool),
        Plant(lambda: _failure(True), lambda: _failure(False), fired=bool, core=True)),
    "tensor_engine.primitives.residual:_write_correlation_failure": Plant(
        lambda: _failure(True, written=True), lambda: _failure(False, written=True), fired=bool, core=True),
    "tensor_engine.primitives.norm:_require_mean_law": Plant(
        lambda: _failure(True, constant=True), lambda: _failure(False, constant=True), raises=FirstStepRefused, core=True),
}
