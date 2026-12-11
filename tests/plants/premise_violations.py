"""Structural refutations: the same primitives on fault and clean graphs."""
from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.exponents import Mono, ONE
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.norm import _centred_share_failure
from tensor_engine.primitives.residual import _write_correlation_failure
from tests.plants import Plant


def model(*, written=False, fault=True, shrink=Mono.of(width=-1), eps=0.0, residue=True):
    g = Graph()
    d_in = g.dim("in", base_size=8)
    d = g.dim("hidden", width=1, base_size=64)
    d_out = g.dim("classes", base_size=8)
    x = g.linear(g.input("data", d_in, encoding="dense"), d, "W_in")
    if written:
        x = g.stream(g.norm(x, "start", gain=False), "stream", depth=ONE)
        branch = g.linear(g.input("noise", d_in, encoding="dense"), d, "W_write") if residue or not fault else None
        if fault:
            echo = g.scale(g.stop_gradient(x, "detached"), ONE, "echo", base_factor=-1.0)
            branch = g.add(g.scale(branch, shrink, "small"), echo, "write") if residue else echo
        y = g.residual(x, branch, "y", normalized="step")
    else:
        if fault:
            x = g.offset(g.scale(x, shrink, "small"), "translated", value=1.0)
            x = g.scale(x, ONE, "reflected", base_factor=-2.0)
        y = g.norm(x, "y", gain=True, kind="layer", eps=eps)
    g.loss(g.linear(y, d_out, "W_out"), CROSS_ENTROPY)
    return g


def _plant(written, reading):
    def run(fault):
        d = derive_for(model(written=written, fault=fault), ADAM)
        return reading(d.graph.tensors["y"].producer, d)
    return Plant(lambda: run(True), lambda: run(False), fired=bool, silent=lambda reason: not reason)


PLANTS = {
    "tensor_engine.primitives.norm:_centred_share_failure": _plant(False, _centred_share_failure),
    "tensor_engine.primitives.residual:_write_correlation_failure": _plant(True, _write_correlation_failure),
}
