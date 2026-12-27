"""Attention moments (split from `tests/test_coefficient_certificates.py`: its own unit)."""
import pytest
from tensor_engine.parameterization import parameterize
from tests.test_coefficient_certificates import (
    _attention_graph,
)


def test_attention_moments_read_values_of_the_queries_tokens():
    """The switch `_attention_graph` makes: values of the queries' and keys' tokens meet them across the keys through
    the tokens' Gram, which attend's init moment carries through the values' position correlation
    (`Dependence.across_moment`): under the score rows' law (`softmax.SCORE_ROWS`) it predicts as for tokens of their
    own."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.torch_model import GraphModel, Shape

    def model(own_values):
        graph = _attention_graph(lambda g, scores: g.softmax(scores, "probs"), own_values)
        d = derive_for(graph, ADAM)
        base = {"vocab": 11, "d_model": 16, "heads": 2, "head_dim": 8}
        return GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))

    # two positions: the second query already meets both keys; the softmax row quadrature grows with the positions
    assert model(False).predicted_rms(2)["attn"] == pytest.approx(model(True).predicted_rms(2)["attn"])
