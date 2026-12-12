"""First-step coefficients for mHC stream mixing, including Sinkhorn and hyper-residual graphs."""
from tensor_engine.objectives import CROSS_ENTROPY
import dataclasses
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, Graph, derive_for, parameterize
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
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
from tests import bands
from tests.first_step_mhc_cases import (BASE, BATCH, PREDICTED_ZERO, SEED_BLOCK, SEQ, _assert_listed_misses,
                                        _copies, _measured, _misses, _mixed_copies, _model, _predict)
from tests.step_constants_cases import hashed_seeds


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_sinkhorn_mixing_of_copies_matches_the_executed_step(name):
    """The Sinkhorn logits' cotangent is constant along the sources of copied streams: their gradient is zero in both
    (eps = 1e-6: up to its defect), the other gains within budget."""
    predicted = _predict("mixed_copies", name)
    measured = _measured("mixed_copies", name)
    assert _misses("mixed_copies", name, predicted, measured=measured) == []
    assert {"sinkhorn first-step quadrature", "stream second moments"} <= {s.name for s in predicted.stated}
    total = sum(gains.mean() for gains in measured.values())
    assert all(predicted.params[key].gain <= PREDICTED_ZERO * total for key in (("W_res", 0), ("S_res", 0)))


def test_the_comparison_catches_a_sinkhorn_reading_independent_cotangents(monkeypatch):
    """Mutant: a Sinkhorn backward that reads its cotangent as independent entries (no annihilation of copies)."""
    backward = ExecutedLaw.backward
    monkeypatch.setattr(ExecutedLaw, "backward", lambda self, cotangent: backward(self, np.eye(len(cotangent))))
    assert _misses("mixed_copies", "adam", _predict("mixed_copies", "adam"))


# `mix.mixed_stream`'s backward refusal text
STREAM_ALONG = r"output gradient's correlation along fixed axes is not derived"


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_mix_of_streams_refuses_an_output_gradient_it_does_not_read(name):
    """A gate through a reshape hands the stream mix a gradient of no along: refused at the mix."""
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind 'mix'.*{STREAM_ALONG}"):
        _predict("gated_mix_reshaped", name)


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_gated_mix_of_streams_derives_its_mix_weights(name):
    """The refusals' control, the gate alone: derived, every gain within budget of the executed step but the listed
    misses."""
    _assert_listed_misses("gated_mix", name, _predict("gated_mix", name))


def _executed_share(a, cov, mean, draws=4096, rest=256):
    """(R E (dx . x^)^2 / E |dx|^2, its standard error) of the executed `mix.mix_values` over one source into
    len(cov) targets, y_t = w_t x with w_t independent of unit mean square and mean ``mean``, under
    g = h - a (h . y^) y^ with h of covariance ``cov`` over the targets."""
    gen = torch.Generator().manual_seed(0)
    w = mean + math.sqrt(1 - mean ** 2) * torch.randn(draws, 1, 1, len(cov), generator=gen, dtype=torch.float64)
    x = torch.randn(draws, 1, 1, rest, generator=gen, dtype=torch.float64, requires_grad=True)
    y = mix_module.mix_values(w, x, 1, n_targets=1)
    root = torch.from_numpy(np.linalg.cholesky(cov))
    h = torch.einsum("ts,bpsr->bptr", root, torch.randn(y.shape, generator=gen, dtype=torch.float64))
    unit = (y / y.norm(dim=(-2, -1), keepdim=True)).detach()
    (dx,) = torch.autograd.grad(y, x, h - a * (h * unit).sum(dim=(-2, -1), keepdim=True) * unit)
    along = ((dx * x / x.norm(dim=-1, keepdim=True)).sum(-1) ** 2).flatten().detach().numpy()
    energy = dx.square().sum(-1).flatten().numpy()
    share = rest * along.mean() / energy.mean()
    return share, rest * (along - share / rest * energy).std(ddof=1) / (math.sqrt(draws) * energy.mean())


@pytest.mark.parametrize("a", [0.0, 0.5, 0.9])
def test_a_one_source_mix_hands_its_values_the_executed_share(a):
    """`mix.mixed_stream`'s backward over one source into four targets (`hyper_residual`'s write) gives dx the share
    the executed `mix.mix_values` reaches (autograd, 4096 draws, R = 256, the same weight law) up to O(1 / R), within
    its derived band; a mutant share sqrt(q) = 1 - a misses."""
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    ctx = SimpleNamespace(size=lambda dim: BASE[dim.name],
                          numel=lambda dims: math.prod(BASE[dim.name] for dim in dims), factor=lambda op: 1.0)
    sc = StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())
    root = np.tril(np.full((4, 4), 0.5)) + np.diag([0.5, 0.3, 0.2, 0.1])
    cov = root @ root.T / np.outer(np.linalg.norm(root, axis=1), np.linalg.norm(root, axis=1))
    rest, mean = 256, 0.5
    _, backward = mix_module.mixed_stream(sc, op, Stat(1.0, along=Along(mean)), Stat(1.0, along=Along(0.0)), 1, 4,
                                          rest, 1.0)
    _, dx = backward(Stat(1.0, along=Along(0.0, cov), radial=(1 - a) ** 2, projected=True))
    share, se = _executed_share(a, cov, mean, rest=rest)
    band = bands.z(2) * se
    assert share == pytest.approx(dx.radial, abs=band)
    if a:
        assert share != pytest.approx(1 - a, abs=band)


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


def _gated_read(offset=0.5):
    """Copies read by a gate (sigmoid(.) + offset) times a learned gain: the read's mean square is the gate's second
    moment along the streams, n ms + n (n - 1) mean^2, so it reads the mean the offset and the gain carry."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    z = g.bias(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "S_pre")
    gate = g.gain(g.offset(g.act(z, "sigmoid", name="sig"), "shift", value=offset), "alpha", (n,))
    g.loss(g.linear(g.mix(gate, x, n, "read"), vocab, "head"), CROSS_ENTROPY)
    return g


def _gated_model(graph):
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 4}), {}))


def _read_rms(graph, seeds=8):
    rms = []
    for seed in hashed_seeds(seeds, SEED_BLOCK):
        torch.manual_seed(seed)
        _, recorded = _gated_model(graph).double()(torch.randint(0, BASE["vocab"], (BATCH, SEQ)), record=True)
        rms.append(float(recorded["read"][0].pow(2).mean().sqrt()))
    return rms


def _predicted_read(graph):
    return step_constants(_gated_model(graph), ADAM, batch=BATCH, seq_len=SEQ,
                          betas=DEFAULT_BETAS).forward["read"][0].rms


def test_offset_and_gain_carry_the_gate_mean_into_a_read_of_copies(monkeypatch):
    """Predicted against executed read RMS (width 4x, 8 seeds, within the seeds' band). Mutants: an offset whose
    output's mean is read at half misses; a gain that derives no along is refused."""
    graph = _gated_read()
    rms = _read_rms(graph)
    measured, rel = float(np.mean(rms)), bands.mean_rel(rms, np.mean(rms), tests=2)      # agreement and the offset mutant's miss
    assert _predicted_read(graph) == pytest.approx(measured, rel=rel)
    offset = type(PRIMITIVES["offset"])
    rule = offset.first_step

    def halved(self, op, xs, y, sc):
        out = rule(self, op, xs, y, sc)
        return dataclasses.replace(out, along=dataclasses.replace(out.along, mean=out.along.mean / 2))
    monkeypatch.setattr(offset, "first_step", halved)
    assert _predicted_read(graph) != pytest.approx(measured, rel=rel)
    monkeypatch.undo()
    gain = type(PRIMITIVES["gain"])
    gain_rule = gain.first_step
    monkeypatch.setattr(gain, "first_step", lambda self, op, xs, y, sc: dataclasses.replace(
        gain_rule(self, op, xs, y, sc), structured=False))
    with pytest.raises(FirstStepRefused, match="read.*correlated operands"):
        _predicted_read(graph)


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


def _shifted_logits():
    """Sinkhorn logits with a mean every entry shares: a shifted linear regrouped into the matrix."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    flat = g.offset(g.linear(g.norm(x, "xh", gain=False), (g.dim("nn"),), "W_res"), "shift", value=3.0)
    mixing = g.sinkhorn(g.reshape(flat, (n, n), "square"), n, n, "B")
    g.loss(g.linear(g.mix(mixing, x, n, "mixed"), vocab, "head"), CROSS_ENTROPY)
    return g


def test_sinkhorn_reads_its_logits_fluctuation_about_their_mean():
    """The shared mean cancels in the row normalisation: the quadrature reads the fluctuation RMS (predicted against
    executed B RMS, 8 seeds, within the seeds' band); a mean not derived is refused, not read as zero."""
    graph, base = _shifted_logits(), {**BASE, "nn": 16}
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    shape = Shape(base, _ratios_of({"width": 1}), {})
    measured = []
    for seed in hashed_seeds(8, SEED_BLOCK):
        torch.manual_seed(seed)
        model = GraphModel(graph, derivation, rules, shape)
        _, recorded = model.double()(torch.randint(0, BASE["vocab"], (BATCH, SEQ)), record=True)
        measured.append(float(recorded["B"][0].pow(2).mean()))
    predicted = step_constants(GraphModel(graph, derivation, rules, shape), ADAM, batch=BATCH, seq_len=SEQ,
                               betas=DEFAULT_BETAS)
    # an RMS's relative band is half its mean square's
    mean = np.mean(measured)
    assert predicted.forward["B"][0].rms == pytest.approx(np.sqrt(mean), rel=bands.mean_rel(measured, mean) / 2)
    op = graph.tensors["B"].producer
    with pytest.raises(UnsupportedFirstStepError, match="sinkhorn.*mean not derived"):
        PRIMITIVES["sinkhorn"].first_step(op, [Stat(1.0, along=Along())], None, None)


def test_a_normalisation_of_gated_streams_is_refused_as_an_expectation_over_the_per_use_latent():
    """Gates weighing a fixed number of streams make the normalisation's statistic vary per use: the step is an
    expectation over the gates' latent, with no closed form or certified enclosure derived (todo O17(f))."""
    with pytest.raises(UnsupportedFirstStepError, match=r"expectation over the per-use latent"):
        _predict("mixed_biased_written", "adam")
