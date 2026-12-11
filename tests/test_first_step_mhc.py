"""First-step coefficients for mHC stream mixing, including Sinkhorn and hyper-residual graphs."""
import dataclasses
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.special import expit, hyp2f1

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, draws, parameterize, provenance
from tensor_engine import latent as latent_module
from tensor_engine.along import Along, of_second, summand_projections
from tensor_engine.errors import FirstStepRefused
from tensor_engine.exponents import ONE
from tensor_engine.init_law import InitLaw
from tensor_engine.latent import LATENT_QUADRATURE, valued
from tensor_engine.lost import Lost, Projection, directed, mapped
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives import mix as mix_module
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import SAMPLES, ExecutedLaw
from tensor_engine.step_constants import (GAUSSIAN_ROWS, LOSS_HIT_UNIFORM, LOST_DIRECTIONS_DROPPED,
                                          UNKNOWN_DIRECTION_DROPPED, Stat, StepContext,
                                          _total, step_constants)
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests import bands
from tests.first_step_mhc_cases import (BASE, BATCH, CASES, LOST_DIRECTIONS, SEED_BLOCK, SEQ, STREAM_UNDERIVED,
                                        _assert_listed_misses,
                                        _back, _copies, _drop_mix_moments, _fixed_model, _latent_rule, _local, _misses,
                                        _mixed_biased_written, _mixed_copies, _model, _predict)
from tests.step_constants_cases import hashed_seeds, predict, refused


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_sinkhorn_mixing_of_copies_matches_the_executed_step(name):
    """The Sinkhorn logits' cotangent is constant along the sources of copied streams: their gradient is zero in both
    (eps = 1e-6: up to its defect), the other gains within budget."""
    predicted = _predict("mixed_copies", name)
    assert _misses("mixed_copies", name, predicted, cancellations=(("W_res", 0), ("S_res", 0))) == []
    assert {"sinkhorn first-step quadrature", "stream second moments"} <= {s.name for s in predicted.stated}
    assert all(step.quadrature_error is None for step in predicted.params.values())     # no latent


def test_the_comparison_catches_a_sinkhorn_reading_independent_cotangents(monkeypatch):
    """Mutant: a Sinkhorn backward that reads its cotangent as independent entries (no annihilation of copies)."""
    backward = ExecutedLaw.backward
    monkeypatch.setattr(ExecutedLaw, "backward", lambda self, cotangent: backward(self, np.eye(len(cotangent))))
    assert _misses("mixed_copies", "adam", _predict("mixed_copies", "adam"))


# `mix.mixed_stream`'s backward refusals, each by its own text
@pytest.mark.parametrize(("case", "missing", "refusal", "uses"), [
    ("gated_mix_reshaped", "along", r"output gradient's correlation along fixed axes is not derived",
     {"S_res", "W_res", "embed"}),
    ("gated_mix_normalised", "lost", LOST_DIRECTIONS, None),
])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_mix_of_streams_refuses_an_output_gradient_it_does_not_read(monkeypatch, case, missing, refusal, uses, name):
    """A missing along refuses the ``uses`` whose gradients pass the mix (the gate's and the head's are derived);
    missing lost directions, met under the latent quadrature (whose refusals are not confined), refuse all (None)."""
    _drop_mix_moments(monkeypatch, missing, lambda op: op.kind == "mix")
    if uses is None:
        with pytest.raises(UnsupportedFirstStepError, match=rf"op kind 'mix'.*{refusal}"):
            _predict(case, name)
        return
    constants = _predict(case, name)
    assert refused(constants, rf"op kind 'mix'.*{refusal}") == uses == {key[0] for key in constants.refused}
    assert set(constants.params) == {("head", 0), ("E_gate", 0)}


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_gated_mix_of_streams_derives_its_mix_weights(name):
    """Every parameter matches the executed step: the mix weights, both embeddings (copy sums keep their common scale)
    and the readout (under Adam, its two-point loss signal)."""
    predicted = _predict("gated_mix", name)
    if name == "adam":
        law = dataclasses.replace(predicted.params[("head", 0)].law, corr=0.0, coherence=None)
        assert law.loss_hits == (BASE["vocab"], None)
        assert LOSS_HIT_UNIFORM in predicted.stated
        n = BATCH * SEQ
        p = 1 / BASE["vocab"]
        hit, miss = (1 - p) ** 2, p ** 2
        chi = math.sqrt(2) * math.exp(math.lgamma((n + 1) / 2) - math.lgamma(n / 2))
        # Given h hits the variance is hit*chi²_h + miss*chi²_(n-h); the miss fraction is Beta((n-h)/2, h/2).
        root = chi * math.sqrt(hit) * sum(
            math.comb(n, h) * p ** h * (1 - p) ** (n - h)
            * hyp2f1(-0.5, (n - h) / 2, n / 2, 1 - miss / hit) for h in range(n + 1))
        expected = math.sqrt(2 / math.pi) * root / math.sqrt(n * p * (1 - p))
        ratio = law.grad_l1() / math.sqrt(law.numel * law.grad_f2())
        assert ratio == pytest.approx(expected, abs=1e-8)
    assert _misses("gated_mix", name, predicted) == []


def _over_one(monkeypatch, mutant=False):
    """Record the incoming one-stream moment, or drop its value adjoint's moments."""
    rule, seen = mix_module.mixed_stream, []

    def recorded(sc, op, operands, w, x, over, targets, rest, scale):
        out, backward = rule(sc, op, operands, w, x, over, targets, rest, scale)

        def back(g):
            dw, dx = backward(g)
            if sc.ctx.numel(over) == sc.ctx.numel(targets) == 1 and g.lost is not None:
                one = np.ones((1, 1))
                seen.append(directed(g.lost, one, one).item())
                if mutant and not g.lost.empty:
                    dx = dataclasses.replace(dx, lost=None)
            return dw, dx
        return out, back

    monkeypatch.setattr(mix_module, "mixed_stream", recorded)
    return seen


@pytest.mark.parametrize("case", ["multi_stream_1", "hyper_1"])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_one_stream_hands_its_values_the_output_gradient_s_share(monkeypatch, case, name):
    seen = _over_one(monkeypatch)
    predicted = _predict(case, name)
    assert any(0.0 < q < 1.0 for q in seen)
    assert _misses(case, name, predicted) == []
    monkeypatch.undo()
    _over_one(monkeypatch, mutant=True)
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind '(expand|mix|hyper_residual)'.*{LOST_DIRECTIONS}"):
        _predict(case, name)


def _executed_share(a, cov, weights, draws=4096, rest=256):
    """The input's directed share and standard error under a projected cotangent."""
    gen = torch.Generator().manual_seed(0)
    if np.isscalar(weights):
        mean = weights
        w = mean + math.sqrt(1 - mean ** 2) * torch.randn(draws, 1, 1, len(cov), generator=gen, dtype=torch.float64)
    else:
        w = torch.from_numpy(weights.reshape(1, 1, 1, -1))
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
@pytest.mark.parametrize("targets", [1, 4])
def test_a_one_source_mix_hands_its_values_the_executed_share(a, targets):
    """Compare the directed variance in actual gradient units with autograd."""
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    base = {**BASE, "n": targets}
    ctx = SimpleNamespace(size=lambda dim: base[dim.name], numel=lambda dims: math.prod(base[d.name] for d in dims))
    sc = StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())
    root = (np.tril(np.full((4, 4), 0.5)) + np.diag([0.5, 0.3, 0.2, 0.1]))[:targets, :targets]
    cov = root @ root.T / np.outer(np.linalg.norm(root, axis=1), np.linalg.norm(root, axis=1))
    rest = 256
    weights = np.array([0.2, 0.5, 0.6, 0.9])[:targets]
    w = latent_module.valued(weights, Stat(1.0), sc, ())
    values = Stat(1.0, along=Along(0.0))
    _, backward = mix_module.mixed_stream(sc, op, op.inputs[2:], w, values, (), op.inputs[2].dims, rest, 1.0)
    removed = Projection(Lost(), cov, w.along.second(targets), np.ones((targets, 1))).normalised(a, rest, ("norm", 0))
    g = Stat(math.sqrt(1 - removed.removed_ms), along=Along(0.0, cov), lost=removed)
    dw, dx = backward(g)
    one = np.ones((1, 1))
    predicted = directed(dx.lost, dx.base_ms * one, one).item() / dx.rms ** 2
    assert predicted == pytest.approx((1 - a) ** 2 / (1 - a * (2 - a) / rest), rel=1e-13)
    if targets == 1:
        assert dw.rms ** 2 == pytest.approx(rest * (1 - a) ** 2, rel=1e-13)
    # The single source's share is independent of the realised weights.
    for weight_law in (weights, 0.5) if targets > 1 else (weights,):
        share, se = _executed_share(a, cov, weight_law, rest=rest)
        assert share == pytest.approx(predicted, abs=bands.z(tests=2) * se)
        if a:
            assert share != pytest.approx(1 - a, abs=bands.z(tests=2) * se)
    if targets > 1 and a:
        _, unconditioned = mix_module.mixed_stream(sc, op, op.inputs[2:], Stat(1.0, along=Along(0.5)), values,
                                                   (), op.inputs[2].dims, rest, 1.0)
        with pytest.raises(UnsupportedFirstStepError, match="per-use weights are unconditioned"):
            unconditioned(g)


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
    # two tests: the agreement and the offset mutant's miss
    measured, rel = float(np.mean(rms)), bands.mean_rel(rms, np.mean(rms), tests=2)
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
    """A feature slice after the read pads its gradient (`Stat.profile`): the mix declares no map of it, refusing the
    uses before it; the head after it is derived."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    read = g.mix(gate, x, n, "read")
    kept = g.slice(read, (g.dim("half", width=1),), "kept", select={0: (Fraction(0), Fraction(1, 2))})
    g.loss(g.linear(kept, vocab, "head"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1}), {}))
    constants = step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
    assert refused(constants, "mix.*declares no map of a gradient's per-coordinate scale") == {"W_pre", "embed"}
    assert set(constants.refused) == {("W_pre", 0), ("embed", 0)} and set(constants.params) == {("head", 0)}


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


def test_a_cotangent_the_executed_jacobian_annihilates_has_exactly_no_energy():
    """The executed Jacobian zeros a cotangent constant along Sinkhorn's sources and retains energy off its null
    space."""
    jacobian = _sinkhorn_jacobian(20, 1e-6)
    constant = np.kron(np.eye(4), np.ones((4, 4)))      # each row's cotangent alike along its sources
    g = Stat(1.0, along=Along(0.0, constant))

    def through(cotangent):
        projected = latent_module._project_cotangent(SINKHORN_OP, cotangent, jacobian, _sinkhorn_jacobian(20, 0.0))
        return latent_module._through(g, cotangent, jacobian, *projected)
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
    run = lambda: latent_module._project_cotangent(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, eps),
                                                   _sinkhorn_jacobian(iters, 0.0))[1]
    if carried:
        with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
            run()
    else:
        assert run().all()
    if carried:     # the reverse: annihilated with eps only
        with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
            latent_module._project_cotangent(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, 0.0),
                                             _sinkhorn_jacobian(iters, eps))
    with pytest.raises(UnsupportedFirstStepError, match="not finite"):       # eps = 0 undefined: undecided
        latent_module._project_cotangent(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, eps),
                                         np.full((16, 16), np.nan))
    off = constant + np.eye(16)         # a cotangent off the null space: read whatever its size, no rounding test
    _, zero = latent_module._project_cotangent(SINKHORN_OP, off, _sinkhorn_jacobian(iters, eps),
                                               _sinkhorn_jacobian(iters, 0.0))
    assert not zero.any()


@pytest.mark.parametrize("eps", [1e-3, 1e-6])
def test_a_sinkhorn_gradient_carried_by_eps_alone_is_refused_in_a_stack(monkeypatch, eps):
    """A one-iteration Sinkhorn mixing copies beside a gated write, normalised whole: its cotangent, constant along the
    copies, is annihilated at eps = 0 and kept only by its eps (W_res0 2.38x / S_res0 2.65x of executed at eps 1e-3
    in `multi_stream` when read; at eps 1e-6 it straddled the rounding bound): refused at every eps above rounding."""
    case = f"mixed_biased_written_iters1_{eps:g}"
    monkeypatch.setitem(CASES, case, (lambda: _mixed_biased_written(iters=1, eps=eps), BASE, {}))
    with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
        _predict(case, "adam")


STREAM_REFUSED = rf"op kind 'mix'.*{STREAM_UNDERIVED}"


def test_the_mixed_streams_fluctuation_correlations_are_correlations(monkeypatch):
    """The conditioned forward uses valid fluctuation correlations."""
    seen, original = [], mix_module.fluctuation

    def recorded(u, mean):
        out = original(u, mean)
        seen.append(float(np.max(np.abs(out))))
        return out
    monkeypatch.setattr(mix_module, "fluctuation", recorded)
    with pytest.raises(UnsupportedFirstStepError, match=STREAM_REFUSED):     # after the forward reads
        _predict("multi_stream", "adam")
    assert seen and max(seen) <= 1.0 + 1e-12


def test_a_vocabulary_of_two_no_longer_crashes_the_latent_reading():
    """Token collisions leave the biased write within the quadrature's half-width; `multi_stream` reaches its
    backward's refusal."""
    with pytest.raises(UnsupportedFirstStepError, match=STREAM_REFUSED):
        _predict("multi_stream_vocab2", "adam")
    predicted = _predict("mixed_biased_written_vocab2", "adam")
    assert LATENT_QUADRATURE in predicted.stated
    assert max(predicted.quadrature_error.values()) > 0
    _assert_listed_misses("mixed_biased_written_vocab2", "adam", predicted)


@pytest.mark.parametrize(("case", "kind"), [("multi_stream", "mix"), ("multi_stream_3", "mix"),
                                            ("hyper", "hyper_residual")])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_mhc_stacks_refuse_a_directed_read_of_a_normalised_read_of_streams(case, kind, name):
    """A normalised read y = sum_o w_o x_o of several streams hands each stream w_o g, g orthogonal to y: dx loses
    W y^, not x's own direction, which no rule derives (`lost.Unknown`). Maps carry it; refused where a directed read
    meets it, the next block's stream mix's weights. A read whose dx meets no directed read derives
    (`bias_before_norm`, `gated_experts`)."""
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind '{kind}'.*{STREAM_UNDERIVED}"):
        _predict(case, name)


@pytest.mark.parametrize("attenuation", [0.5, 1.0])
def test_growing_mix_adjoints_share_the_output_radial_probe(attenuation):
    graph = Graph()
    n, d = graph.dim("n", width=1), graph.dim("d", width=1)
    w = graph.input("weights", n, encoding="dense")
    x = graph.linear(graph.input("input", d, encoding="dense"), (n, d), "values")
    y = graph.mix(w, x, n, "mix")
    count, width = 4, 8
    sc = _local({n: count, d: width}, graph=graph)
    one = np.ones((1, 1))
    moments = Projection(Lost(), one, one, one).normalised(attenuation, width, ("norm", 0))
    incoming = Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)
    normal = Stat(1.0, along=Along(0.0))
    dw, dx = _back(y, [normal, normal], incoming, sc)
    radial = (1 - attenuation) ** 2
    assert dw.rms ** 2 == pytest.approx(width * ((1 - 1 / count) * incoming.rms ** 2 + radial / count))

    def share(g):
        return Projection(g.lost, g.base_ms * one, one, one).shares().item()

    assert share(dw) == pytest.approx(width * radial, abs=0.0)
    assert share(dx) == pytest.approx(radial, abs=0.0)
    joined = _total([dw, dx], normal, width)
    assert share(joined) == pytest.approx((math.sqrt(width) + 1) ** 2 * radial, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_random_linear_map_drops_an_unknown_direction_stated(name):
    """`gated_experts` reads a several-source mix's values through private random weights: the unknown direction is
    dropped there, stated (`UNKNOWN_DIRECTION_DROPPED`), and every gain is derived."""
    predicted = _predict("gated_experts", name)
    assert UNKNOWN_DIRECTION_DROPPED in predicted.stated
    assert not predicted.refused


def test_a_negative_mix_scale_preserves_the_sign_of_stored_lost_directions():
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    ctx = SimpleNamespace(size=lambda dim: 1, numel=lambda dims: 1)
    sc = StepContext(ctx, 1, 1, frozenset())
    one = np.ones((1, 1))
    values = Stat(1.0, along=Along(0.0))
    weights = Stat(1.0, along=Along(1.0), value=np.ones(1))
    attenuation, width, scale = 0.5, 16, -2.0
    moments = Projection(Lost(), one, one, one).normalised(attenuation, width, ("norm", 0))
    g = Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)
    _, backward = mix_module.mixed_stream(sc, op, op.inputs[2:], weights, values, (), op.inputs[2].dims, width, scale)
    dw, _ = backward(g)
    assert dw.lost.stored
    assert dw.lost.psi.item() == pytest.approx(scale * math.sqrt(width))
    assert dw.lost.chi.item() == pytest.approx(scale * math.sqrt(width) * attenuation)
    assert dw.lost.s.item() == pytest.approx(attenuation ** 2)
    assert dw.rms == pytest.approx(abs(scale) * math.sqrt(width) * (1 - attenuation))


@pytest.mark.parametrize("case", ["gated_mix_reshaped", "gated_mix_normalised"])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_gated_mix_derives_its_mix_weights_through_a_reshape_or_norm(case, name):
    """Every parameter's gain within budget of the executed step, the mix weights' (W_res, S_res) included."""
    assert _misses(case, name, _predict(case, name)) == []


def test_directed_moments_match_two_explicit_projections():
    """A second norm with unequal gains preserves the covariance between every pair of probes."""
    rng = np.random.default_rng(23)
    draws, r = 40_000, 5
    x = np.array([0.5, 1.0, 2.0])[:, None] * rng.normal(size=(3, r))
    eps = 0.25
    ms = np.mean(x ** 2, axis=1)
    gain = 1 / np.sqrt(ms + eps)
    y = x * gain[:, None]
    x_probes, y_probes = (a / np.sqrt(np.mean(a ** 2) * r) for a in (x, y))
    weights = np.array([[0.6], [-0.2], [0.7]])
    variance = float(np.mean(weights ** 2))
    sigma = weights @ weights.T / variance
    mix = weights.T @ y_probes
    read_fraction = 0.75
    one = np.ones((1, 1))
    read = Projection(Lost(), one, one, one).normalised(read_fraction, r, ("read", 0))
    streams = mapped(read, weights, weights / np.linalg.norm(mix))

    graph = Graph()
    n, d = graph.dim("rows", base_size=3), graph.dim("features", width=1)
    op = graph.norm(graph.input("x", (n, d)), "ny", gain=False, over=(d,), eps=eps).producer
    size = {n: 3, d: r}.__getitem__
    sc = StepContext(SimpleNamespace(size=size, numel=lambda dims: math.prod(map(size, dims))), 1, 1, frozenset())
    gram = x_probes @ x_probes.T
    x_stat = Stat(math.sqrt(ms.mean()), along=Along(0.0, gram), row=frozenset({d}))
    incoming = Stat(math.sqrt(variance - streams.removed_ms), along=Along(0.0, sigma), lost=streams)
    (result,) = PRIMITIVES["norm"].first_step(op, [x_stat], None, sc).backward(incoming)
    expected = directed(result.lost, result.base_ms * result.along.second(3), gram)

    unit = mix / np.linalg.norm(mix)
    read_projector = np.eye(r) - read_fraction * unit.T @ unit
    projector = np.eye(r) - np.einsum("fi,fj->fij", y, y) / r
    jacobian = (weights[:, 0] * gain)[:, None, None] * (read_projector @ projector)
    probe_map = jacobian @ x_probes.T
    np.testing.assert_allclose(expected, np.einsum("fiq,sip->fqsp", probe_map, probe_map), rtol=1e-12, atol=0.0)
    assert result.rms ** 2 == pytest.approx(np.square(jacobian).sum() / (3 * r), rel=1e-12, abs=0.0)

    h = rng.normal(size=(draws, r))
    g_rows = np.einsum("di,fij->dfj", h, jacobian)
    probes = g_rows @ x_probes.T
    samples = np.einsum("dfq,dsp->dfqsp", probes, probes)
    se, z = samples.std(axis=0, ddof=1) / math.sqrt(draws), bands.z(tests=expected.size + 1)
    np.testing.assert_allclose((samples.mean(axis=0) - expected) / se, 0.0, atol=z, rtol=0.0)
    energy = np.mean(g_rows ** 2, axis=(1, 2))
    assert result.rms ** 2 == pytest.approx(energy.mean(), abs=z * energy.std(ddof=1) / math.sqrt(draws))


def test_a_keyed_merge_matches_a_shared_projection_in_numpy():
    """The two maps read independent base rows and transport the same coefficient."""
    rng = np.random.default_rng(31)
    draws, attenuation = 40_000, 0.65
    rows = np.array([[1.0, 0.0, 0.5], [0.5, 1.0, -0.2]])
    gram, sigma = rows @ rows.T, np.diag([1.7, 0.4])
    maps = (np.array([[1.3, 0.0], [0.2, 0.0]]), np.array([[0.0, -0.4], [0.0, 1.1]]))
    moments = Projection(Lost(), sigma, gram, np.ones((2, 1))).normalised(attenuation, rows.shape[1], ("norm", 0))
    parts = []
    for left in maps:
        carried = mapped(moments, left, None)
        ms, along = of_second(left @ sigma @ left.T, 0.0)
        parts.append(Stat(math.sqrt(ms - carried.removed_ms), along=along, lost=carried))
    value = Stat(1.0, along=Along(0.0, gram))
    merged = _total(parts, value, rows.size)
    unknown = _total(parts, Stat(1.0, along=None), rows.size)
    assert unknown.lost is None and "probe Gram" in unknown.lost_reason
    rounded = dataclasses.replace(parts[1], lost=dataclasses.replace(parts[1].lost, s=np.nextafter(moments.s, np.inf)))
    np.testing.assert_array_equal(_total([parts[0], rounded], value, rows.size).lost.s, moments.s)
    disagrees = dataclasses.replace(rounded, lost=dataclasses.replace(rounded.lost, s=2 * moments.s))
    with pytest.raises(FirstStepRefused, match="disagree on the second moments"):
        _total([parts[0], disagrees], value, rows.size)
    expected = directed(merged.lost, merged.base_ms * merged.along.second(2), gram)

    bases = rng.standard_normal((draws, *rows.shape)) * np.sqrt(sigma.diagonal())[:, None]
    unit = rows / np.linalg.norm(rows)
    coefficient = attenuation * np.einsum("dfq,fq->d", bases, unit)
    gradients = (maps[0] + maps[1]) @ (bases - coefficient[:, None, None] * unit)
    probes = gradients @ rows.T
    samples = np.einsum("dfq,dsp->dfqsp", probes, probes)
    # Each second moment and the energy within a Bonferroni band of their standard errors over independent draws.
    se, z = samples.std(axis=0, ddof=1) / math.sqrt(draws), bands.z(tests=expected.size + 1)
    np.testing.assert_allclose((samples.mean(axis=0) - expected) / se, 0.0, atol=z, rtol=0.0)
    energy = np.mean(gradients ** 2, axis=(1, 2))
    assert merged.rms ** 2 == pytest.approx(energy.mean(), abs=z * energy.std(ddof=1) / math.sqrt(draws))


def test_a_fixed_jacobian_carries_the_coefficients_of_a_projected_cotangent():
    unit = np.array([0.6, 0.8])
    one = np.ones((1, 1))
    attenuation = 0.75
    moments = Projection(Lost(), one, one, one).normalised(attenuation, len(unit), ("norm", 0))
    g = Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)
    jacobian = np.array([[1.0, 0.5], [-0.5, 2.0]])
    op = SimpleNamespace(kind="test")
    g = latent_module.fixed_lost(op, g, unit, _local({}))
    cotangent = latent_module._cotangent(op, g, len(unit))
    projected = latent_module._project_cotangent(op, cotangent, jacobian, None)
    out = latent_module._through(g, cotangent, jacobian, *projected)
    radial = np.eye(len(unit)) - attenuation * np.outer(unit, unit)
    np.testing.assert_allclose(out.rms ** 2 * out.stored_second(2), jacobian.T @ radial @ radial @ jacobian)
    assert out.lost.keys == moments.keys
    np.testing.assert_array_equal(out.lost.s, moments.s)
    np.testing.assert_allclose(out.lost.psi[0, :, 0], jacobian.T @ unit)
    np.testing.assert_allclose(out.lost.chi[0, :, 0], attenuation * jacobian.T @ unit)


def test_a_sum_without_freshness_refuses_uncorrelated_summands_that_share_sources():
    graph = Graph()
    d = graph.dim("features", width=1)
    u, v = (graph.input(name, d, encoding="dense") for name in ("u", "v"))
    p = graph.scale(graph.add(u, v, "sum"), ONE, name="p", base_factor=math.sqrt(0.5))
    q = graph.scale(graph.add(u, graph.scale(v, ONE, name="minus_v", base_factor=-1.0), "difference"),
                    ONE, name="q", base_factor=math.sqrt(0.5))
    shared = graph.add(p, q, "shared").producer
    draw = graph.bias(graph.linear(u, d, "weight"), "zero_bias")
    fresh = graph.add(u, draw, "fresh").producer
    prov = provenance.init_provenance(graph)
    assert not draws.fresh(((p,), (q,)), prov, InitLaw.GAUSSIAN)
    assert not draws.fresh(((u,), (fresh.output,)), prov, InitLaw.GAUSSIAN)
    sc = StepContext(SimpleNamespace(numel=lambda dims: 8 if dims else 1, init_law=InitLaw.GAUSSIAN),
                     1, 1, frozenset(), provenance=prov)
    one = np.ones((1, 1))
    moments = Projection(Lost(), one, one, one).normalised(1.0, 8, ("norm", 0))
    base = Stat(1.0, along=Along(0.0))
    g = dataclasses.replace(base, rms=math.sqrt(1 - moments.removed_ms), lost=moments)

    def split(op):
        return PRIMITIVES["add"].first_step(op, [base, base], None, sc).backward(g)

    # The shared sum is sqrt(2) u. Projecting twice onto summands would report 3/4 instead of zero along u.
    with pytest.raises(UnsupportedFirstStepError, match="shared summands.*freshness"):
        split(shared)
    for branch in split(fresh):
        assert directed(branch.lost, one, one).item() == pytest.approx(0.5)


def test_an_affine_offset_does_not_supply_summand_freshness():
    g = Graph()
    d = g.dim("d", width=1)
    scalar = g.dim("scalar", base_size=1)
    x = g.input("x", d, encoding="dense")
    draw = g.linear(x, d, "draw")
    a = g.offset(draw, "shifted", value=1.0)
    shifted_sum = g.add(draw, g.offset(g.zero(x), "one", value=1.0), "shifted_sum")
    zero_shift = g.offset(draw, "zero_shift", value=0.0)
    seed = g.zero(g.input("seed", scalar, encoding="dense"))
    b = g.expand(g.bias(seed, "bias", zero_init=False), (d,), "broadcast", new=())
    y = g.add(a, b, "sum")
    prov = provenance.init_provenance(g)
    assert draws.fresh(((draw,), (b,)), prov, InitLaw.GAUSSIAN)
    assert draws.fresh(((zero_shift,), (b,)), prov, InitLaw.GAUSSIAN)
    assert not draws.fresh(((a,), (b,)), prov, InitLaw.GAUSSIAN)
    assert not draws.fresh(((shifted_sum,), (b,)), prov, InitLaw.GAUSSIAN)
    delta = 0.01
    parts = [(Along(1 / math.sqrt(2)), math.sqrt(2)), (Along(0.0), delta)]
    assert summand_projections(parts)[1] == pytest.approx(delta ** 2 / (2 + delta ** 2))
    row = np.tile([-1.0, 1.0], 32) + 1.0 + delta  # condition on S = 1
    exact = row.mean() ** 2 / np.square(row).mean()
    assert exact == pytest.approx((1 + delta) ** 2 / (1 + (1 + delta) ** 2))
    assert exact > 0.5

    sc = _local({d: len(row)})
    sc.provenance = prov
    one = np.ones((1, 1))
    radial = Projection(Lost(), one, one, one).normalised(1.0, len(row), ("norm", 0))
    g_out = Stat(math.sqrt(1 - radial.removed_ms), along=Along(0.0), lost=radial)
    da, db = _back(y, [Stat(rms, along=along) for along, rms in parts], g_out, sc)
    assert da.lost.empty and db.lost.empty
    assert da.rms == db.rms == g_out.rms
    assert LOST_DIRECTIONS_DROPPED in sc.stated
    assert any(("add", "sum") in sites for reason, sites in sc.lost_drops.items()
               if reason.startswith("summand freshness"))


def test_flattened_rms_norm_carries_the_directed_moments_of_copies_plus_a_write():
    rng = np.random.default_rng(43)
    rows, width, eps = 3, 8, 0.25
    row, branch = rng.standard_normal((2, width))
    write = np.array([0.25, 0.75, 1.25])[:, None] * branch
    values = row + write
    ms = np.mean(values ** 2)
    probes = values / math.sqrt(width * ms)
    gram = probes @ probes.T

    g = Graph()
    n, d, flat = g.dim("n", base_size=rows), g.dim("d", width=1), g.dim("flat", width=1)
    copies = g.expand(g.input("row", d, encoding="dense"), (n, d), "copies", new=(0,))
    x = g.add(copies, g.input("write", (n, d), encoding="dense"), "X")
    y = g.reshape(x, (flat,), "flatten")
    z = g.norm(y, "norm", gain=False, eps=eps)
    split = g.reshape(y, (n, d), "split")
    sc = _local({n: rows, d: width, flat: rows * width})
    x_stat = Stat(math.sqrt(ms), along=Along(0.0, gram))
    fold = PRIMITIVES["reshape"].first_step(y.producer, [x_stat], None, sc)
    assert fold.along is None     # The copies correlate entries along the newly growing axis.
    y_stat = Stat(x_stat.rms, along=fold.along, row=fold.row)
    (dy,) = _back(z, [y_stat], Stat(1.0, along=Along(0.0)), sc)
    (dx,) = fold.backward(dy)
    assert dx.lost.keys == dy.lost.keys == (("norm", 0, 0),)
    np.testing.assert_array_equal(dx.lost.s, dy.lost.s)
    expected = directed(dx.lost, dx.base_ms * dx.along.second(rows), gram)

    draws = 20_000
    base = rng.standard_normal((draws, rows, width))
    radial = np.einsum("dfi,fi->d", base, values) / (values.size * (ms + eps))
    grad = (base - radial[:, None, None] * values) / math.sqrt(ms + eps)
    read = grad @ probes.T
    products = np.einsum("dfq,dsp->dfqsp", read, read)
    # Each directed second moment and covariance entry within a Bonferroni band of its Monte Carlo standard error.
    cov = dx.lost.covariance(dx.base_ms * dx.along.second(rows))
    z = bands.z(tests=expected.size + cov.size)
    se = products.std(axis=0, ddof=1) / math.sqrt(draws)
    np.testing.assert_allclose((products.mean(axis=0) - expected) / se, 0.0, atol=z, rtol=0.0)
    actual_cov = np.einsum("dfi,dsi->dfs", grad, grad) / width
    cov_se = actual_cov.std(axis=0, ddof=1) / math.sqrt(draws)
    np.testing.assert_allclose((actual_cov.mean(axis=0) - cov) / cov_se, 0.0, atol=z, rtol=0.0)

    (roundtrip,) = _back(split, [y_stat], dx, sc)
    assert roundtrip.lost.keys == dy.lost.keys
    for field in ("psi", "chi", "s", "deficit"):
        np.testing.assert_allclose(getattr(roundtrip.lost, field), getattr(dy.lost, field), rtol=1e-14, atol=0.0)
    per_row = Projection(Lost(), np.eye(rows), gram, np.eye(rows)).normalised(0.5, width, ("per_row", 0))
    incoming = dataclasses.replace(dx, lost=per_row)
    (unmapped,) = _back(split, [y_stat], incoming, sc)
    assert unmapped.lost is None and "does not map the fixed rows" in unmapped.lost_reason


@pytest.mark.parametrize("suffix", [False, True])
def test_folding_whole_rows_maps_along_in_both_directions(suffix):
    g = Graph()
    m, n, d, wide = g.dim("m"), g.dim("n"), g.dim("d", width=1), g.dim("wide", width=1)
    x = g.input("x", (n, d, m) if suffix else (m, n, d), encoding="dense")
    y = g.reshape(x, (wide, m) if suffix else (m, wide), "fold")
    sc = _local({m: 2, n: 3, d: 4, wide: 12})
    coarse = np.array([[1.0, -0.4], [-0.4, 1.0]])
    fine = np.eye(6)
    first, second = ([0, 2, 4], [1, 3, 5]) if suffix else ([0, 1, 2], [3, 4, 5])
    fine[first, second] = fine[second, first] = coarse[0, 1]
    fold = PRIMITIVES["reshape"].first_step(y.producer, [Stat(1.0, along=Along(0.0, fine))], None, sc)
    np.testing.assert_array_equal(fold.along.cov, coarse)
    (dx,) = fold.backward(Stat(1.0, along=Along(0.0, coarse)))
    np.testing.assert_array_equal(dx.along.cov, fine)


def test_an_interleaving_regroup_states_that_its_unmapped_probe_is_dropped():
    g = Graph()
    ids, vocab = g.dim("ids"), g.dim("vocab")
    heads, channels = g.dim("heads", width=1), g.dim("channels")
    width = g.dim("width", width=1)
    x = g.linear(g.input("ids", ids), (heads, channels), "map")
    y = g.reshape(x, (width,), "regroup")
    g.loss(g.linear(g.norm(y, "norm", gain=False, eps=0.25), vocab, "head"), CROSS_ENTROPY)
    model = _fixed_model(g, {"ids": 8, "vocab": 8, "heads": 8, "channels": 2, "width": 16}, SGD)
    result = step_constants(model, SGD, betas=DEFAULT_BETAS)
    assert LOST_DIRECTIONS_DROPPED in result.stated
    assert ("reshape", "regroup") in result.lost_drops["the reshape does not map the fixed rows of lost directions"]
    assert result.backward[x.name][0] == result.backward[y.name][0] > 0.0


def test_silu_adjoint_uses_the_gaussian_own_row_variance():
    graph = Graph()
    n, d = graph.dim("n"), graph.dim("d", width=1)
    weights = graph.input("weights", n, encoding="dense")
    values = graph.input("values", (n, d), encoding="dense")
    read = graph.mix(weights, values, n, "read")
    x = graph.linear(read, d, "x")
    y = graph.act(x, "silu", name="silu")
    norm = graph.norm(y, "norm", gain=False, eps=0.0)
    width = 64
    sc = _local({n: 2, d: width}, graph=graph)
    r = 0.05

    def mean(f):
        return quad(lambda z: f(z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -12, 12)[0]

    def derivative(z):
        p = expit(r * z)
        return p + r * z * p * (1 - p)

    y_ms = mean(lambda z: (r * z * expit(r * z)) ** 2)
    overlap = mean(lambda z: z * r * z * expit(r * z) * derivative(z)) / math.sqrt(y_ms)
    own_ms = mean(lambda z: (z * derivative(z)) ** 2)
    expected = own_ms - overlap ** 2
    derivative_ms = mean(lambda z: derivative(z) ** 2)
    assert derivative_ms - overlap ** 2 < 0 < expected
    (dy,) = _back(norm, [Stat(math.sqrt(y_ms))], Stat(1.0, along=Along(0.0)), sc)
    (dx,) = _back(y, [Stat(r, row=GAUSSIAN_ROWS, along=Along(0.0))], dy, sc)
    one = np.ones((1, 1))
    key = dx.lost.keys.index((y.name, sc.layer, 0))
    assert dx.lost.chi[key].item() == 0.0
    assert y_ms * dx.lost.s[key, key] == pytest.approx(own_ms - derivative_ms)
    assert (y_ms * directed(dx.lost, dx.base_ms * one, one)).item() == pytest.approx(expected)

    (dread,) = _back(x, [Stat(r, along=Along(0.0))], dx, sc)
    p = np.array([0.75, 0.25])
    value_rms = r / np.linalg.norm(p)
    dw, dv = _back(read, [valued(p, Stat(1.0), sc, (n,)), Stat(value_rms, along=Along(0.0))], dread, sc)
    gram = np.eye(2)
    cov = derivative_ms * gram + (expected - derivative_ms) * np.outer(p, p) / (p @ p)
    np.testing.assert_allclose(y_ms * dw.rms ** 2 * dw.stored_second(2) / (width * value_rms ** 2), cov, rtol=1e-8)
    assert dv.lost.unknown          # a read of several sources: its values' lost direction is not derived


def test_conditioned_mix_uses_the_base_shape_softmax_weights_for_the_probe():
    g = Graph()
    n, d = g.dim("n"), g.dim("d", width=1)
    logits = g.input("logits", n, encoding="dense")
    weights = g.feature_softmax(logits, n, "weights")
    y = g.mix(weights, g.input("values", (n, d), encoding="dense"), n, "mix")
    width = 64
    sc = _local({n: 2, d: width})
    normal = Stat(1.0, along=Along(0.0))
    p = np.array([0.75, 0.25])
    one = np.ones((1, 1))
    radial = Projection(Lost(), one, one, one).normalised(1.0, width, ("norm", 0))
    incoming = dataclasses.replace(normal, rms=math.sqrt(1 - radial.removed_ms), lost=radial)
    dp, _ = _back(y, [valued(p, normal, sc, (n,)), normal], incoming, sc)
    (dl,) = _latent_rule(weights, [np.log(p)], sc).backward(dp)
    probe = 3 * np.array([1.0, -1.0]) / (8 * math.sqrt(10))
    np.testing.assert_allclose(dl.lost.deficit / width, np.outer(probe, probe))


def test_a_conditioned_activation_maps_stored_lost_directions_entrywise():
    g = Graph()
    n = g.dim("n")
    gates = g.act(g.input("logits", n, encoding="dense"), "sigmoid", "gates")
    p = np.array([0.75, 0.5])
    unit = np.array([0.6, -0.8])
    excess = 0.5 * np.outer(unit, unit)
    moments = Lost((("excess", 0, 0),), unit[None, :, None], np.zeros((1, 2, 1)), np.array([[0.5]]),
                   -excess, stored=True)
    incoming = Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)
    (dlogits,) = _latent_rule(gates, [np.log(p / (1 - p))], _local({n: 2})).backward(incoming)
    derivative = p * (1 - p)
    assert dlogits.lost.stored
    np.testing.assert_allclose(dlogits.rms ** 2 * dlogits.stored_second(2),
                               np.outer(derivative, derivative) * (np.eye(2) + excess))


def test_relu_preserves_the_own_row_read_and_refuses_reexpression():
    graph = Graph()
    d = graph.dim("features", width=1)
    x = graph.input("x", d, encoding="dense")
    norm = graph.norm(x, "norm", gain=False, eps=1.0)
    relu = graph.act(norm, "relu", name="relu")
    fixed = graph.input("fixed", (), encoding="dense")
    copies = graph.expand(fixed, (d,), "copies", new=(0,))
    sc = StepContext(SimpleNamespace(size=lambda d: 8, numel=lambda dims: 8 if dims else 1), 1, 1, frozenset())
    one = np.ones((1, 1))
    moments = Projection(Lost(), one, one, one).normalised(0.6, 8, ("downstream_norm", 0))
    stat = Stat(1.0, along=Along(0.0))
    (through_relu,) = PRIMITIVES["act"].first_step(relu.producer, [stat], None, sc).backward(
        dataclasses.replace(stat, rms=math.sqrt(1 - moments.removed_ms), lost=moments))
    assert through_relu.lost.own_only
    assert directed(through_relu.lost, through_relu.base_ms * one, one).item() == pytest.approx(0.4 ** 2 / 2)
    (through_norm,) = PRIMITIVES["norm"].first_step(norm.producer, [stat], None, sc).backward(through_relu)
    assert directed(through_norm.lost, through_norm.base_ms * one, one).item() == pytest.approx((0.5 * 0.4) ** 2 / 4)
    fixed_stat = Stat(1.0, along=Along(1.0))
    with pytest.raises(UnsupportedFirstStepError, match=LOST_DIRECTIONS):
        PRIMITIVES["expand"].first_step(copies.producer, [fixed_stat], None, sc).backward(through_relu)


def test_the_copy_sum_reads_a_per_use_projector_with_a_zero_row():
    graph = Graph()
    n, d = graph.dim("rows", base_size=3), graph.dim("features", width=1)
    copies = graph.expand(graph.input("c", n), (n, d), "copies", new=(1,))
    width = 5
    sc = _local({n: 3, d: width})
    c = np.array([0.0, 2.0, 1.0])
    ms = float(np.mean(c ** 2))
    eps = ms / 3
    norm = graph.norm(copies, "norm", gain=False, eps=eps)
    sigma = np.full((3, 3), 0.25) + 0.75 * np.eye(3)
    stat = Stat(1.0, along=Along(0.0))
    entries = valued(c, stat, sc, (n,))
    rows = dataclasses.replace(entries, row=frozenset(copies.dims))
    (g,) = _back(norm, [rows], Stat(1.0, along=Along(0.0, sigma)), sc)
    (read,) = _back(copies, [entries], g, sc)
    projector = np.eye(3) - 0.75 * np.outer(c, c) / (c @ c)
    np.testing.assert_allclose(read.rms ** 2 * read.stored_second(3),
                               width / (ms + eps) * projector @ sigma @ projector)
    with pytest.raises(UnsupportedFirstStepError, match="per-use copied values are unconditioned"):
        _back(copies, [stat], g, sc)


def _concat_read(normed: bool, downstream_norm: bool) -> Graph:
    g = Graph()
    vocab, d, n, kept = _undeclared_copies(g, "concat")
    read = g.linear(g.norm(kept, "xh", gain=False) if normed else kept, d, "W_read")
    if downstream_norm:
        read = g.norm(read, "ln", gain=False)
    g.loss(g.linear(read, vocab, "head"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("downstream_norm", [False, True])
def test_copies_through_a_concat_refuse_a_non_entrywise_step(downstream_norm):
    """The copies read straight by W_read: Muon refuses them, Adam (entrywise) derives."""
    refusal = "input entries may be correlated along fixed axes.*not entrywise"
    with pytest.raises(UnsupportedFirstStepError, match=refusal):
        _step(_concat_read(False, downstream_norm), MUON)
    _step(_concat_read(False, downstream_norm), ADAM)


def test_a_norm_of_copies_through_a_concat_refuses_its_underived_directions():
    """A norm of the concat's copies, whose rows' Gram is underived, keeps its lost directions opaque: every parameter
    behind it, which reads them, refuses; those after it derive."""
    constants = _step(_concat_read(True, False), ADAM)
    assert refused(constants, r"op kind 'concat'.*not derived \(the normalisation's row Gram is underived\)") == {
        "embed", "embed2"} == {key[0] for key in constants.refused}
    assert {key[0] for key in constants.params} == {"W_read", "head"}


def test_feature_concat_preserves_empty_lost_moments_and_explains_unsupported_ones():
    _, d, n, kept = _undeclared_copies(Graph(), "concat")
    sc = _local({n: 4, d: 8, kept.dims[-1]: 16})
    signal = Stat(1.0, along=Along(0.0))
    backward = PRIMITIVES["concat"].first_step(kept.producer, [signal, signal], None, sc).backward
    assert all(part.lost.empty for part in backward(signal))
    lost = Projection(Lost(), np.eye(4), np.ones((4, 4)), np.ones((4, 1))).normalised(0.5, 16, ("norm", 0))
    for part in backward(dataclasses.replace(signal, lost=lost)):
        assert part.lost is None
        assert part.lost_reason == "feature concat does not transport lost directions onto its parts"


@pytest.mark.parametrize("centred", [False, True])
def test_a_norm_whose_probes_are_no_derived_rows_keeps_only_their_removed_mean_square(centred):
    """LayerNorm's centred rows of a nonzero mean, or rows of an underived Gram along a fixed axis, are no probe of the
    input's rows: an isotropic gradient's lost directions are kept opaque (underived past the norm), their
    removed share of its mean square (radial t(2 - t) / n, LayerNorm's constant 1 / n beside it) exact."""
    g = Graph()
    d = g.dim("d", width=1)
    dims = (d,) if centred else (g.dim("n"), d)
    z = g.norm(g.input("row", dims, encoding="dense"), "z", gain=False, kind="layer" if centred else "rms",
               over=(d,))
    sc = _local({d: 16, **({} if centred else {dims[0]: 4})}, graph=g)
    x = Stat(1.0, along=Along(0.5) if centred else None)
    (dx,) = _back(z, [x], Stat(1.0, along=Along(0.0), lost=Lost()), sc)
    assert dx.lost.opaque and not dx.lost.empty
    assert dx.lost.removed_ms / dx.base_ms == pytest.approx((2.0 if centred else 1.0) / 16, rel=1e-9)
    assert dx.lost_reason == ("LayerNorm centres rows with nonzero or underived means" if centred
                              else "the normalisation's row Gram is underived")
    assert LOST_DIRECTIONS_DROPPED not in sc.stated


@pytest.mark.parametrize("behind_a_map", [False, True])
def test_a_later_read_of_a_norm_s_underived_directions_refuses_even_behind_a_map(behind_a_map):
    """A per-row gain before a LayerNorm of nonzero-mean rows reads the centred directions the norm removed (its
    executed gain is exactly 0 right before the norm, the norm being scale-invariant per row): it and the embedding
    behind it refuse, and so behind a sigmoid, which does not carry them (read as the isotropic share, alpha's SGD gain
    was 6 times the executed and the embedding's a seventh)."""
    g = Graph()
    vocab, n, d = g.dim("vocab"), g.dim("n"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), (n, d), "embed")
    h = g.act(g.gain(h, "alpha", dims=(n,)), "sigmoid", name="r") if behind_a_map else g.gain(
        g.act(h, "sigmoid", name="r"), "alpha", dims=(n,))
    g.loss(g.linear(g.norm(h, "ln", kind="layer", eps=0.0, gain=False, over=(d,)), vocab, "head"), CROSS_ENTROPY)
    constants = predict(g, SGD, {"vocab": 16, "d": 32, "n": 4}, {"width": 1.0}, 2, 4)
    found = refused(constants, r"not derived \(LayerNorm centres rows with nonzero or underived means\)")
    assert found == {"alpha", "embed"} == {key[0] for key in constants.refused}
    assert {key[0] for key in constants.params} == {"head"}


@pytest.mark.parametrize("eps", [0.0, 1 / 1023])
def test_a_mix_weight_probe_keeps_a_resolved_radial_gradient(eps):
    """A representable nonzero epsilon share survives the contraction's rounding bound."""
    g = Graph()
    n, d = g.dim("n", base_size=16), g.dim("d", width=1)
    sc = _local({n: 16, d: 64})
    w = g.sinkhorn(g.input("scores", (n, n), encoding="dense"), n, n, "w", eps=0.0)
    x = g.expand(g.input("row", d, encoding="dense"), (n, d), "x", new=(0,))
    y = g.mix(w, x, n, "y")
    z = g.norm(y, "z", gain=False, over=(d,), eps=eps)
    rows = Stat(1.0, along=Along(0.0, np.ones((16, 16))), row=frozenset({d}))
    normal = Stat(1.0, along=Along(0.0))
    weights = valued(np.full((16, 16), 1 / 16), normal, sc, (n, n))
    (dy,) = _back(z, [rows], normal, sc)
    dw, _ = _back(y, [weights, rows], dy, sc)
    expected = 64 * eps ** 2 / (1 + eps) ** 3
    assert dw.rms ** 2 == pytest.approx(expected, rel=1e-9, abs=1e-12 if eps else 0.0)
