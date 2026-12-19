"""Refuse an unknown binding at the reply boundary; never trust a warm reply without a core."""
from unittest.mock import patch

from tensor_engine import core
from tensor_engine.defn import surface_bindings
from tensor_engine.errors import FrontendError
from tests.plants import Plant


def _reply(reply):
    with patch.object(core, "available", return_value=True), patch.object(core, "ask", return_value=reply):
        surface_bindings._submit("fx", [], "", "", [])


PLANTS = {
    "tensor_engine.defn.surface_bindings:_require": Plant(
        lambda: _reply("unknown"), lambda: _reply("bound"), raises=FrontendError),
}
