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
from tensor_engine import latent as latent_module
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.latent import LATENT_QUADRATURE, TOLERANCE
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives import mix as mix_module
from tensor_engine.primitives.base import Moments, UnsupportedFirstStepError
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import SAMPLES, ExecutedLaw
from tensor_engine.step_constants import Stat, StepContext, init_moments, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests import bands
from tests.first_step_mhc_cases import (BASE, BATCH, CASES, PREDICTED_ZERO, SEED_BLOCK, SEQ, _assert_listed_misses,
                                        _copies, _measured, _misses, _mixed_biased_written, _mixed_copies, _model,
                                        _predict, directed)
from tests.step_constants_cases import hashed_seeds


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_sinkhorn_mixing_of_copies_matches_the_executed_step(name):
    """The Sinkhorn logits' cotangent is constant along the sources of copied streams: their gradient is zero in both
    (eps = 1e-6: up to its defect), the other gains within budget."""
    predicted = _predict("mixed_copies", name)
    measured = _measured("mixed_copies", name)
    assert _misses("mixed_copies", name, predicted, measured=measured) == []
    assert {"sinkhorn first-step quadrature", "stream second moments"} <= {s.name for s in predicted.stated}
    assert all(step.quadrature_error is None for step in predicted.params.values())     # no latent
    total = sum(gains.mean() for gains in measured.values())
    assert all(predicted.params[key].gain <= PREDICTED_ZERO * total for key in (("W_res", 0), ("S_res", 0)))


def test_the_comparison_catches_a_sinkhorn_reading_independent_cotangents(monkeypatch):
    """Mutant: a Sinkhorn backward that reads its cotangent as independent entries (no annihilation of copies)."""
    backward = ExecutedLaw.backward
    monkeypatch.setattr(ExecutedLaw, "backward", lambda self, cotangent: backward(self, np.eye(len(cotangent))))
    assert _misses("mixed_copies", "adam", _predict("mixed_copies", "adam"))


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


def _over_one(monkeypatch, mutant=False):
    """Records g's share at every `mix.mixed_stream` backward over one source; ``mutant``: dx's share not derived
    instead (the rule over several sources)."""
    rule, seen = mix_module.mixed_stream, []

    def recorded(sc, op, w, x, over, targets, rest, scale):
        out, backward = rule(sc, op, w, x, over, targets, rest, scale)

        def back(g):
            dw, dx = backward(g)
            if over == 1:
                seen.append(g.radial)
                if mutant and g.projected:
                    dx = dataclasses.replace(dx, radial=None)
            return dw, dx
        return out, back
    monkeypatch.setattr(mix_module, "mixed_stream", recorded)
    return seen


@pytest.mark.parametrize("case", ["multi_stream_1", "hyper_1"])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_one_stream_hands_its_values_the_output_gradient_s_share(monkeypatch, case, name):
    """mHC over one stream (n of extent 1; unrolled, and as `hyper_residual`) reaches a one-source stream mix under a
    share strictly between 0 and 1 and derives within budget of the executed step; a mutant that does not derive dx's
    share is refused at the previous block's stream mix."""
    seen = _over_one(monkeypatch)
    predicted = _predict(case, name)
    assert any(0.0 < q < 1.0 for q in seen)
    assert _misses(case, name, predicted) == []
    monkeypatch.undo()
    _over_one(monkeypatch, mutant=True)
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind '(mix|hyper_residual)'.*{STREAM_UNDERIVED}"):
        _predict(case, name)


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
    ctx = SimpleNamespace(size=lambda dim: BASE[dim.name], state=lambda assumption: None,
                          numel=lambda dims: math.prod(BASE[dim.name] for dim in dims), factor=lambda op: 1.0,
                          disjoint=lambda stream, branch: True)       # constants: no draw to share
    xs = [Stat(rms, rho=1.0, along=Along(1.0)) for rms in (2.0, 1 / BASE["n"], 3.0, 5.0)]
    primitive = PRIMITIVES["hyper_residual"]
    predicted = init_moments(op, xs, ctx)
    values = [torch.full((1, 1, *(BASE[d.name] for d in tensor.dims)), stat.rms, dtype=torch.float64)
              for tensor, stat in zip(op.inputs, xs)]
    actual = primitive.run(op, values, None, ctx)
    assert predicted[0] == pytest.approx(float(actual.square().mean().sqrt()), rel=1e-12)
    assert predicted[0] == pytest.approx(17.0, rel=1e-12)
    assert predicted.along.mean * predicted[0] == pytest.approx(float(actual.mean()), rel=1e-12)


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
    rule = offset.predict

    def halved(self, op, xs, ctx):
        out = rule(self, op, xs, ctx)
        return Moments(*out, dataclasses.replace(out.along, mean=out.along.mean / 2))
    monkeypatch.setattr(offset, "predict", halved)
    assert _predicted_read(graph) != pytest.approx(measured, rel=rel)
    monkeypatch.undo()
    gain = type(PRIMITIVES["gain"])
    gain_rule = gain.predict
    monkeypatch.setattr(gain, "predict", lambda self, op, xs, ctx: tuple(gain_rule(self, op, xs, ctx)))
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


def test_a_random_bias_shared_along_a_fixed_axis_refuses_a_step_that_is_not_entrywise():
    """A bias drawn once over d and shared along the fixed n, on entries whose along `predict` leaves underived (two
    sigmoids of a linear onto (n, d)): its output's along is not derived, so Muon on a weight reading it refuses
    rather than reading independent entries."""
    g = Graph()
    vocab, d, n, f = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    s = g.act(g.act(g.linear(x, (n, d), "W_z"), "sigmoid", name="s1"), "sigmoid", name="s2")
    h = g.linear(g.bias(s, "b", dims=(d,), zero_init=False), f, "W_out")
    g.loss(g.linear(g.norm(h, "ln_h", gain=False), vocab, "head"), CROSS_ENTROPY)
    with pytest.raises(UnsupportedFirstStepError, match="op kind 'linear'.*input entries may be correlated along"):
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
        PRIMITIVES["sinkhorn"].first_step(op, [Stat(1.0, along=Along())], None, SimpleNamespace(ctx=None))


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
