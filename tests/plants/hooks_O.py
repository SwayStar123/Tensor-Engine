"""Guard the unswitched init wire, not the proved sign computation."""
from unittest.mock import patch

from tensor_engine import Graph, core, provenance
from tensor_engine.defn import init_actions
from tensor_engine.errors import DerivationError
from tensor_engine.primitives import of
from tests.plants import Plant


def _probe(reply="oo|-", *, absent=False, missing=False, rows=()):
    g = Graph()
    op = g.expand(g.input("x", g.dim("d"), encoding="dense"), (g.dim("e"), g.dims["d"]), "y", new=(0,)).producer
    real = of(op).defn
    with patch.object(core, "available", return_value=not absent), patch.object(
            of(op), "defn", side_effect=(lambda _: None) if missing else real):
        return init_actions.read(op, [provenance.source("x")], provenance.Sweep(provenance.InitProvenance()),
                                 lambda _: reply, rows)


KEY = "tensor_engine.defn.init_actions:"
PLANTS = {
    KEY + "read": (Plant(lambda: _probe(absent=True), _probe, raises=DerivationError),
                   Plant(lambda: _probe(rows=((),)), _probe, raises=core.CoreError),
                   Plant(lambda: _probe(missing=True), _probe, raises=DerivationError)),
    KEY + "_decode": (Plant(lambda: _probe("?"), _probe, raises=DerivationError),
                      Plant(lambda: _probe("oo|-|-1"), _probe, raises=core.CoreError),
                      Plant(lambda: _probe("!!|-"), _probe, raises=core.CoreError),
                      Plant(lambda: _probe("|-"), _probe, raises=core.CoreError)),
}
