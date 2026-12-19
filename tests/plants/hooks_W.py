"""A broken norm reply is a protocol error, never a partial bound."""
from types import SimpleNamespace
from unittest.mock import patch

from tensor_engine import Graph, core, lipschitz as L
from tensor_engine.defn import norm_bounds
from tensor_engine.primitives import of
from tests.plants import Plant


def _reply(reply):
    graph = Graph()
    d = graph.dim("d", base_size=3)
    x = graph.input("x", d, encoding="dense")
    op = graph.add(x, x).producer
    xs = [L.Measured("max", L.UNIT_BOUND, L.const(3))] * 2
    with patch.object(core, "available", return_value=True):
        return norm_bounds.read(of(op), op, xs, None, SimpleNamespace(size=lambda d: d.base_size), lambda _: reply)


def _clean():
    return _reply("i 0 1;i 1 1;+ 0 1")


PLANTS = {
    "tensor_engine.defn.norm_bounds:_line": Plant(lambda: _reply("i 0 1;i 1 1;!"), _clean, raises=core.CoreError),
    "tensor_engine.defn.norm_bounds:_render": Plant(lambda: _reply("i 0 1"), _clean, raises=core.CoreError),
}
