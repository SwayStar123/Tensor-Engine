"""Refusals before a softmax moment request."""
from tensor_engine.errors import DerivationError
from tensor_engine.softmax_moments import KEY, coefficients, row_moments
from tests.plants import guards

PLANTS = {
    "tensor_engine.softmax_moments:row_moments": guards(
        row_moments, (3, 1, 1.0, 2), [(3, 1, float("nan"), 2), (3, 1, 1.0, 2, float("inf"))], DerivationError),
    "tensor_engine.softmax_moments:coefficients": guards(coefficients, ((KEY ** 2).sum(), 3, 1), [(KEY ** 2, 3, 1)]),
}
