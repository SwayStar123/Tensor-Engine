"""Refusals before a softmax moment request."""
from tensor_engine.errors import DerivationError
from tensor_engine.softmax_moments import KEY, _class_entry, class_moments, coefficients, row_moments
from tests.plants import refusals

CASES = {
    "tensor_engine.softmax_moments:row_moments": refusals(
        row_moments.__wrapped__, [(3, 1, float("nan"), 2), (3, 1, 1.0, 2, float("inf"))], DerivationError),
    "tensor_engine.softmax_moments:coefficients": refusals(coefficients, [(KEY ** 2, (3,), 1)]),
    "tensor_engine.softmax_moments:class_moments": refusals(class_moments, [(((2, 1.0), (2, 1.0)), 0, 2)]),
    "tensor_engine.softmax_moments:_class_entry": refusals(
        _class_entry.__wrapped__,
        [(((2, 7.0), (2, 1.0)), 0, None, 0.0, ((1,), ()), 0, 0), (((300, 0.5), (2, 1.0)), 0, None, 0.0, ((1,), ()), 0,
                                                                  0)],
        DerivationError),
}
