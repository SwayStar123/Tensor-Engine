"""A missing finite-value proof must not become positive activity at onset."""
from types import SimpleNamespace
from unittest.mock import patch

from tensor_engine import core
from tensor_engine.defn import value_order
from tensor_engine.errors import DerivationError
from tests.plants import Plant


def _guard(disabled):
    op = SimpleNamespace(output=SimpleNamespace(name="y"))
    with patch.object(core, "_LIB", None):
        result = value_order.read(None, op)
    return (result if disabled else value_order.Reply(zero=True)).required(op)


PLANTS = {"tensor_engine.defn.value_order:Reply.required":
          Plant(lambda: _guard(True), lambda: _guard(False), raises=DerivationError)}
