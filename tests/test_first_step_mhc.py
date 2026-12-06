"""First-step coefficients for mHC stream mixing, including Sinkhorn and hyper-residual graphs."""
from tensor_engine.objectives import CROSS_ENTROPY
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, Graph, derive_for, parameterize
from tensor_engine import latent as latent_module
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.latent import LATENT_QUADRATURE, TOLERANCE
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives import mix as mix_module
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import SAMPLES, ExecutedLaw
from tensor_engine.step_constants import Stat, StepContext, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests.first_step_mhc_cases import (BASE, BATCH, CASES, SEQ, _assert_listed_misses, _copies, _mixed_biased_written,
                                        _mixed_copies, _model, _predict, directed)


@pytest.mark.parametrize(("case", "kind"), [("multi_stream", "mix"), ("multi_stream_3", "mix"),
                                            ("hyper", "hyper_residual")])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_mhc_stacks_refuse_a_directed_read_of_a_normalised_read_of_streams(case, kind, name):
    """A normalised read y = sum_o w_o x_o of several streams hands each stream w_o g, g orthogonal to y: dx loses
    W y^, not x's own direction, so a read of dx along V (the next block's Sinkhorn weights, a gate's copies) loses
    (2a - a^2) cos^2(y^, V) of its mean square, which no share bounds (`mix.mixed_stream`: radial None). mHC's stacks
    read their streams so (they derived within budget at 48 seeds, an omission the break-it round inflated 400x on
    near copies): refused where a directed read meets it, the next block's stream mix's weights. A read whose dx meets
    no directed read derives (`bias_before_norm`, `DERIVED_GATED`)."""
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind '{kind}'.*{STREAM_UNDERIVED}"):
        _predict(case, name)


# `mix.mixed_stream`'s backward refusals, each by its own text
STREAM_ALONG = r"output gradient's correlation along fixed axes is not derived"
STREAM_UNDERIVED = r"orthogonality to the weighted sum \(.*\) is not derived"
STREAM_OBLIQUE = r"orthogonality was lost along another direction than the weighted sum"


@pytest.mark.parametrize(("case", "refusal"), [("gated_mix_reshaped", STREAM_ALONG),
                                               ("gated_mix_normalised", STREAM_OBLIQUE)])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_mix_of_streams_refuses_an_output_gradient_it_does_not_read(case, refusal, name):
    """A gate through a reshape hands the stream mix a gradient of no along; a norm after the gate a share lost along
    the product (`Stat.oblique`): both are refused at the mix."""
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind 'mix'.*{refusal}"):
        _predict(case, name)


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_gated_mix_of_streams_derives_its_mix_weights(name):
    """The refusals' control, the gate alone: derived, every gain within budget of the executed step but the listed
    misses."""
    _assert_listed_misses("gated_mix", name, _predict("gated_mix", name))


def test_an_unbounded_mixing_of_streams_is_refused():
    graph = _mixed_copies(sinkhorn=False)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1}), {}))
    with pytest.raises(UnsupportedFirstStepError, match="mix.*sums over the sources are not bounded"):
        step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_a_step_that_is_not_entrywise_refuses_copied_inputs():
    model = _model("mixed_copies", MUON)
    with pytest.raises(UnsupportedFirstStepError, match="correlated along fixed axes.*not entrywise"):
        step_constants(model, MUON, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_hyper_residual_rms_keeps_the_cross_term_of_nonzero_means():
    """Constant streams and writes add coherently: RMS(2 + 3 * 5) = 17, including the means' cross term."""
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    ctx = SimpleNamespace(size=lambda dim: BASE[dim.name],
                          numel=lambda dims: math.prod(BASE[dim.name] for dim in dims), factor=lambda op: 1.0)
    xs = [Stat(rms, rho=1.0, along=Along(1.0)) for rms in (2.0, 1 / BASE["n"], 3.0, 5.0)]
    primitive = PRIMITIVES["hyper_residual"]
    rule = primitive.first_step(op, xs, None, StepContext(ctx, batch=1, seq_len=1, tracked=frozenset()))
    values = [torch.full((1, 1, *(BASE[d.name] for d in tensor.dims)), stat.rms, dtype=torch.float64)
              for tensor, stat in zip(op.inputs, xs)]
    actual = primitive.run(op, values, None, ctx)
    assert rule.rms == pytest.approx(float(actual.square().mean().sqrt()), rel=1e-12)
    assert rule.rms == pytest.approx(17.0, rel=1e-12)
    assert rule.along.mean * rule.rms == pytest.approx(float(actual.mean()), rel=1e-12)


def test_executed_law_reads_the_executed_sinkhorn():
    """Its Jacobian is autograd's of `torch_ops.sinkhorn` per draw; the shift-averaged moments have one mean square per
    entry; a cotangent constant along the rows has (at eps = 0) the projection the rule applies."""
    law = ExecutedLaw(4, 20, 1e-6, 0.9)
    z = law._z[:3].clone()
    jacobian = torch.autograd.functional.jacobian(lambda v: sinkhorn(v, 20, 1e-6).reshape(3, -1), z)
    per_draw = torch.stack([jacobian.reshape(3, 16, 3, 16)[i, :, i] for i in range(3)]).numpy()
    np.testing.assert_allclose(law._jacobian[:3], per_draw, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.diag(law.second), law.ms, rtol=1e-12)
    covariance, _, _ = law.backward(np.eye(16))
    np.testing.assert_allclose(np.diag(covariance), np.mean(np.diag(covariance)), rtol=1e-12)
    assert law.output_correlation(1.0) == pytest.approx(1.0, rel=1e-12)
    exact = ExecutedLaw(4, 20, 0.0, 0.9)
    rows = np.kron(np.ones((4, 4)), np.eye(4))     # constant along the rows (sources), any along the columns
    assert np.abs(exact.backward(rows)[0]).max() < 1e-12 * np.abs(exact.backward(np.eye(16))[0]).max()
    assert SAMPLES == law._out.shape[0]


def test_a_profiled_gradient_reaching_a_read_of_copies_is_refused():
    """A feature slice after the read pads its gradient (`Stat.profile`): the mix declares no map of it."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    read = g.mix(gate, x, n, "read")
    kept = g.slice(read, (g.dim("half", width=1),), "kept", select={0: (Fraction(0), Fraction(1, 2))})
    g.loss(g.linear(kept, vocab, "head"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1}), {}))
    with pytest.raises(UnsupportedFirstStepError, match="mix.*declares no map of a gradient's per-coordinate scale"):
        step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def _undeclared_copies(g, through):
    """Copies through a feature slice or concat, which derive no along."""
    vocab, d, n, x = _copies(g)
    if through == "slice":
        return vocab, d, n, g.slice(x, (n, g.dim("half", width=1)), "kept", select={1: (Fraction(0), Fraction(1, 2))})
    other = g.expand(g.linear(g.tensors["tokens"], d, "embed2"), (n, d), "copies2", new=(0,))
    return vocab, d, n, g.concat([x, other], (n, g.dim("joined", width=1)), "kept")


@pytest.mark.parametrize("through", ["slice", "concat"])
def test_copies_through_an_undeclared_op_are_refused_at_a_read_of_the_streams(through):
    g = Graph()
    vocab, d, n, kept = _undeclared_copies(g, through)
    gate = g.act(g.linear(g.norm(kept, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.mix(gate, kept, n, "read"), "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    with pytest.raises(FirstStepRefused, match="reads the entries of kept along n.*correlated operands"):
        _step(g, ADAM)


def test_copies_through_a_concat_are_refused_under_a_step_that_is_not_entrywise():
    """Its output's along is not derived after a correlated input: Muon on a weight reading it refuses."""
    g = Graph()
    vocab, d, n, kept = _undeclared_copies(g, "concat")
    g.loss(g.linear(g.norm(g.linear(g.norm(kept, "xh", gain=False), d, "W_read"), "ln", gain=False), vocab, "head"),
           CROSS_ENTROPY)
    with pytest.raises(
        UnsupportedFirstStepError, match="input entries may be correlated along fixed axes.*not entrywise"
    ):
        _step(g, MUON)


def _step(graph, optimizer):
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, optimizer),
                       Shape(BASE, _ratios_of({"width": 1}), {}))
    return step_constants(model, optimizer, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_heads_repeated_along_a_fixed_axis_refuse_a_step_that_is_not_entrywise():
    """Copies along fixed heads are correlated entries, on which Muon's step is not read (a deliberate tightening: the
    independent reading measured W_o 1.03, W_v 0.83)."""
    with pytest.raises(UnsupportedFirstStepError, match="may be correlated along fixed axes.*not entrywise"):
        _predict("gqa_fixed", "muon")


def test_a_cotangent_the_executed_jacobian_annihilates_has_exactly_no_energy():
    """A cotangent constant along a Sinkhorn's sources (copies' readout) through its executed Jacobian leaves a
    rounding of order eps^2 of its terms' energy: exactly 0 (`latent._vanishing`), as a cotangent off that null space is
    kept down to energies far below its terms'."""
    jacobian = _sinkhorn_jacobian(20, 1e-6)
    constant = np.kron(np.eye(4), np.ones((4, 4)))      # each row's cotangent alike along its sources
    g = Stat(1.0, along=Along(0.0, constant))

    def through(cotangent):
        zero = latent_module._vanishing(SINKHORN_OP, cotangent, jacobian, _sinkhorn_jacobian(20, 0.0))
        return latent_module._through(g, cotangent, jacobian, zero)
    assert through(constant).rms == 0.0
    noise = np.random.default_rng(1).standard_normal((16, 16))
    perturbed = constant * (1.0 + 3.0 * np.finfo(float).eps * (noise + noise.T) / 2)     # its own rounding
    assert through(perturbed).rms == 0.0
    near = constant + 1e-6 * np.eye(16)
    assert through(near).rms > 0.0


SINKHORN_OP = SimpleNamespace(kind="sinkhorn", attrs={})


def _sinkhorn_jacobian(iters, eps):
    logits = torch.tensor(np.random.default_rng(0).standard_normal((4, 4)))
    jacobian = torch.autograd.functional.jacobian(lambda z: sinkhorn(z, iters, eps).reshape(-1), logits)
    return jacobian.reshape(16, 16).numpy()


@pytest.mark.parametrize(("iters", "eps", "carried"), [(1, 1e-3, True), (1, 1e-6, True), (1, 1e-7, True),
                                                       (1, 1e-8, False), (1, 1e-9, False), (20, 1e-3, False),
                                                       (20, 5e-2, False)])
def test_a_gradient_carried_by_eps_alone_is_refused_wherever_it_exceeds_rounding(iters, eps, carried):
    """One Sinkhorn iteration's last (column) normalisation annihilates a cotangent constant along each column's rows
    exactly at eps = 0 and up to an O(eps) gradient at eps (~2 eps^2 of its terms' energy at this draw): a gradient of
    eps alone, refused wherever it exceeds the rounding bound gamma_n, at every eps above ~6e-8, not only where it
    straddles it; below, a rounding (exactly 0); so is the reverse. Twenty iterations annihilate it to rounding at any
    of these eps."""
    constant = np.kron(np.ones((4, 4)), np.eye(4))
    run = lambda: latent_module._vanishing(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, eps),
                                           _sinkhorn_jacobian(iters, 0.0))
    if carried:
        with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
            run()
    else:
        assert run().all()
    if carried:     # the reverse: annihilated with eps only
        with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
            latent_module._vanishing(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, 0.0),
                                     _sinkhorn_jacobian(iters, eps))
    with pytest.raises(UnsupportedFirstStepError, match="not finite"):       # eps = 0 undefined: undecided
        latent_module._vanishing(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, eps), np.full((16, 16), np.nan))
    off = constant + np.eye(16)         # a cotangent off the null space: read whatever its size, no rounding test
    assert not latent_module._vanishing(SINKHORN_OP, off, _sinkhorn_jacobian(iters, eps),
                                        _sinkhorn_jacobian(iters, 0.0)).any()


@pytest.mark.parametrize("eps", [1e-3, 1e-6])
def test_a_sinkhorn_gradient_carried_by_eps_alone_is_refused_in_a_stack(monkeypatch, eps):
    """A one-iteration Sinkhorn mixing copies beside a gated write, normalised whole: its cotangent, constant along the
    copies, is annihilated at eps = 0 and kept only by its eps (W_res0 2.38x / S_res0 2.65x of executed at eps 1e-3
    in `multi_stream` when read; at eps 1e-6 it straddled the rounding bound): refused at every eps above rounding."""
    case = f"mixed_biased_written_iters1_{eps:g}"
    monkeypatch.setitem(CASES, case, (lambda: _mixed_biased_written(iters=1, eps=eps), BASE, {}))
    with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
        _predict(case, "adam")


def test_the_mixed_streams_fluctuation_correlations_are_correlations(monkeypatch):
    """`mix.mixed_stream` mixes the fluctuations' use correlations of its weights and values (`along.fluctuation`). On
    `multi_stream` a gate value conditioned on the latent (`latent.valued`) carries its source's use correlation (1/64,
    token collisions) beside its entries' mean ratio (~0.9997, sigmoid values near 0.5), so (u - m^2) / (1 - m^2)
    reached -1500; at vocab 2 the mix exceeded 1 by 0.30, which `_correlation` refuses (`FirstStepRefused`). Each
    fluctuation correlation the mix reads, before the stack's refusal, is now within [-1, 1]."""
    seen, original = [], mix_module.fluctuation

    def recorded(u, mean):
        out = original(u, mean)
        seen.append(float(np.max(np.abs(out))))
        return out
    monkeypatch.setattr(mix_module, "fluctuation", recorded)
    with pytest.raises(UnsupportedFirstStepError, match=directed("mix")):     # after the forward reads
        _predict("multi_stream", "adam")
    assert seen and max(seen) <= 1.0 + 1e-12


def test_a_vocabulary_of_two_no_longer_crashes_the_latent_reading():
    """Token collisions make every use share half its embedding: the latent reading of `multi_stream` raised
    `ValueError` (a mixed use correlation of 1.30, from the rounding guard). It now reaches its backward's refusal; a
    Sinkhorn stack read whole derives within the quadrature's tolerance, its gains against the listed misses."""
    with pytest.raises(UnsupportedFirstStepError, match=directed("mix")):
        _predict("multi_stream_vocab2", "adam")
    predicted = _predict("mixed_biased_written_vocab2", "adam")
    assert LATENT_QUADRATURE in predicted.stated
    assert 0 < max(predicted.quadrature_error.values()) <= TOLERANCE
    _assert_listed_misses("mixed_biased_written_vocab2", "adam", predicted)
