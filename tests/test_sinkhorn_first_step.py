"""Sinkhorn's first step (`Sinkhorn.first_step`, `sinkhorn_moments`): predicted against float64 execution, and its
refusals end to end."""
import pytest

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.errors import FirstStepRefused
from tensor_engine.exponents import ONE
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests.first_step_mhc_cases import BASE, BATCH, SEQ, _misses, _predict, _sinkhorn_mix

# the parameters whose gains read the Sinkhorn's rule: W_res (E[J^T S J] and its root moments), E_r (that gradient
# through the norm), embed (the mix's backward through B's covariance). Adam's head (an entrywise read of the mixed
# streams, not of the Sinkhorn) misses at 1.16, and at 1.10 with no Sinkhorn (the head reading the streams directly).
READ = ("W_res", "E_r", "embed")


@pytest.mark.parametrize("case, name, params", [("sinkhorn_mix_edge", "adam", READ), ("sinkhorn_mix", "sgd", None)])
def test_the_first_step_matches_execution(case, name, params):
    assert _misses(case, name, _predict(case, name), params) == []


def _model(build, base):
    graph = build()
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(base, _ratios_of({"width": 1}), {}))


def _copied_streams():
    """The mix of `_sinkhorn_mix` over copies of one embedding: the logits' gradient sees one cotangent per column,
    which the Jacobian at zero logits annihilates (column sums held by the last normalisation): E[J^T S J] is enclosed
    only about 0."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    tokens = g.input("tokens", vocab)
    x = g.expand(g.linear(tokens, d, "embed"), (n, d), "copies", new=(0,))
    logits = g.scale(g.linear(g.norm(g.linear(tokens, d, "E_r"), "xh", gain=False), (n, n), "W_res"), ONE, "alpha",
                     base_factor=0.03)
    g.loss(g.linear(g.mix(g.sinkhorn(logits, n, n, "B", iters=20, eps=1e-6), x, n, "mixed"), vocab, "head"),
           CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("build, base, error, match", [
    (lambda: _sinkhorn_mix(0.25), BASE, FirstStepRefused, "logit RMS 0.25 outside"),
    (_sinkhorn_mix, {**BASE, "n": 3}, UnsupportedFirstStepError, "3 x 3 logits"),
    (_copied_streams, BASE, FirstStepRefused, "E\\[J\\^T S J\\] is only enclosed in .* \\(whole 0\\)")])
def test_the_first_step_is_refused_outside_the_certificate(build, base, error, match):
    with pytest.raises(error, match=match):
        step_constants(_model(build, base), ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
