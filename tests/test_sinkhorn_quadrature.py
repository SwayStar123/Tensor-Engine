"""The Sinkhorn quadrature at the largest matrix sizes it admits (`QUADRATURE_COST`): the first step's
(`sinkhorn.ExecutedLaw`) and its refusal one size above, the init moments' (`sinkhorn.ExecutedMoments`) and their stated
uniform reading one size above."""
from tensor_engine.objectives import CROSS_ENTROPY
import numpy as np
import pytest

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.sinkhorn import (QUADRATURE_COST, SAMPLES, SINKHORN_QUADRATURE, UNIFORM_SINKHORN,
                                               ExecutedLaw)
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of

LARGEST = max(n for n in range(2, 64) if SAMPLES * n ** 8 <= QUADRATURE_COST)
LARGEST_AT_INIT = max(n for n in range(2, 64) if SAMPLES * n ** 4 <= QUADRATURE_COST)


def _model(n):
    g = Graph()
    vocab, d, dim = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    g.loss(g.linear(g.sinkhorn(g.linear(x, (dim, dim), "W"), dim, dim, "B", eps=0), vocab, "head"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    return GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape({"vocab": 16, "d": 16, "n": n}, _ratios_of({"width": 1}), {}))


def _first_step(n):
    return step_constants(_model(n), ADAM, batch=2, seq_len=2, betas=DEFAULT_BETAS)


def test_the_quadrature_at_the_largest_admitted_size_is_a_doubly_stochastic_map_with_the_shift_invariance():
    """At eps = 0 and enough iterations every draw's output has unit row and column sums (mean 1 / n per entry) and
    its Jacobian annihilates a constant added to one row or one column of the logits (Sinkhorn's invariance)."""
    n = LARGEST
    law = ExecutedLaw(n, 60, 0.0, 0.9)
    out = law._out.reshape(SAMPLES, n, n)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(out.sum(axis=2), 1.0, atol=1e-6)
    assert law.mean == pytest.approx(1.0 / n, rel=1e-12)
    jacobian = law._jacobian.reshape(SAMPLES, n * n, n, n)
    scale = np.abs(jacobian).max()
    assert np.abs(jacobian.sum(axis=3)).max() < 1e-6 * scale
    assert np.abs(jacobian.sum(axis=2)).max() < 1e-6 * scale


def test_the_first_step_runs_at_the_largest_admitted_size_and_refuses_the_next():
    assert SAMPLES * LARGEST ** 8 <= QUADRATURE_COST < SAMPLES * (LARGEST + 1) ** 8
    assert "sinkhorn first-step quadrature" in {s.name for s in _first_step(LARGEST).rules_stated}
    with pytest.raises(UnsupportedFirstStepError, match="cost SAMPLES"):
        _first_step(LARGEST + 1)


def test_the_init_moments_are_read_at_their_largest_admitted_size_and_stated_uniform_at_the_next():
    """Past the Jacobian's size the output's moments alone are still read (SAMPLES n^4): an RMS above the uniform
    matrix's 1 / n. One size above, the 1 / n reading is stated."""
    assert LARGEST < LARGEST_AT_INIT
    read, uniform = _model(LARGEST_AT_INIT), _model(LARGEST_AT_INIT + 1)
    assert read.predicted_rms(2)["B"][0] > 1 / LARGEST_AT_INIT
    assert SINKHORN_QUADRATURE in read.init_stated and UNIFORM_SINKHORN not in read.init_stated
    assert uniform.predicted_rms(2)["B"][0] == 1 / (LARGEST_AT_INIT + 1)
    assert UNIFORM_SINKHORN in uniform.init_stated and SINKHORN_QUADRATURE not in uniform.init_stated
