"""Shape, mask and series refusals."""
from types import SimpleNamespace

from tensor_engine.defn import limit, term
from tensor_engine.errors import LimitRefusal

from . import Plant
from .refusals_3 import _validate_shape
from .refusals_4 import _softmax_limit
from .refusals_5 import _concat_shape
from .refusals_9 import _group_limit


def _expression(t):
    return limit._expression(t, SimpleNamespace(kind="expression"), SimpleNamespace(tape=None), [1], 0)


PLANTS = {
    "tensor_engine.defn.movement:validate": (
        Plant(lambda: _concat_shape(both=10), _concat_shape, raises=ValueError),
        Plant(lambda: _validate_shape(1), lambda: _validate_shape(2), raises=ValueError)),
    "tensor_engine.defn.limit:_softmax": (
        Plant(lambda: _softmax_limit(True), lambda: _softmax_limit(False), raises=LimitRefusal),
        Plant(lambda: _group_limit(2), lambda: _group_limit(1), raises=LimitRefusal)),
    "tensor_engine.defn.limit:_expression": Plant(
        lambda: _expression(term.co("div", term.Input((), 0), term.Input((), 0))),
        lambda: _expression(term.Input((), 0)), raises=LimitRefusal),
}
