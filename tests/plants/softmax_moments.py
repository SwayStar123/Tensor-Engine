"""Refusals before a softmax moment request."""
from dataclasses import replace

from tensor_engine.errors import DerivationError
from tensor_engine.softmax_moments import KEY, _class_entry, class_moments, coefficients, row_moments
from tests.plants import guards

PLANTS = {
    "tensor_engine.softmax_moments:row_moments": (
        *guards(row_moments.__wrapped__, (3, 1, 128.0, 2), [(3, 1, float("nan"), 2), (3, 1, 129.0, 2)], DerivationError),
        *guards(row_moments.__wrapped__, (3, 1, 1.0, 2, 1024.0),
                [(3, 1, 1.0, 2, float("inf")), (3, 1, 1.0, 2, 1025.0)], DerivationError)),
    "tensor_engine.softmax_moments:coefficients": guards(coefficients, ((KEY ** 2).sum(), (3,), 1), [(KEY ** 2, (3,), 1)]),
    "tensor_engine.softmax_moments:class_moments": guards(
        class_moments, (((2, 0.5), (2, 1.0)), 0, 2), [(((2, 1.0), (2, 1.0)), 0, 2)]),
    "tensor_engine.softmax_moments:_class_entry": tuple(replace(plant, core=True) for plant in guards(
        _class_entry.__wrapped__, (((2, 0.5), (2, 1.0)), 0, None, 0.0, ((1,), ()), 0, 0),
        [(((2, 7.0), (2, 1.0)), 0, None, 0.0, ((1,), ()), 0, 0), (((300, 0.5), (2, 1.0)), 0, None, 0.0, ((1,), ()), 0, 0)],
        DerivationError)),
}
