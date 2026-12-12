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
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives import mix as mix_module
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.step_constants import Stat, StepContext, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests import bands
from tests.first_step_mhc_cases import (BASE, BATCH, SEED_BLOCK, SEQ, _copies, _mixed_copies, _predict)
from tests.step_constants_cases import hashed_seeds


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
    graph = _mixed_copies()
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1}), {}))
    with pytest.raises(UnsupportedFirstStepError, match="mix.*sums over the sources are not bounded"):
        step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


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
