"""The FX boundary must refuse unknown, and distinguish a corrupt reply."""
from unittest.mock import patch

from tensor_engine import core
from tensor_engine.errors import FrontendError
from tests.plants import Plant


def _reply(reply):
    from tests.test_hooks_E import call, run
    p, b, n = call("objective")
    ask = core.ask
    with patch.object(core, "available", return_value=True), patch.object(
            core, "ask", side_effect=lambda text: reply if text.startswith("surface.match ") else ask(text)):
        return run(p, b, n)


PLANTS = {
    "tensor_engine.defn.surface_bindings:_require": Plant(
        lambda: _reply("unknown"), lambda: _reply("bound"), raises=FrontendError),
    "tensor_engine.defn.surface_bindings:_submit": Plant(
        lambda: _reply("damaged"), lambda: _reply("bound"), raises=core.CoreError),
}
