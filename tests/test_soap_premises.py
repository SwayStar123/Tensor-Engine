"""SOAP's flat reading and its premises on the executed optimizer at the engine's eps and betas: U V^T for any spectrum
(`SPECTRUM_SIZED_EPS`), above a roundoff floor growing with the rank (`DAMPING_ABOVE_ROUNDOFF`), while the gradient
stays diagonal in the statistics' eigenbases (`EIGENBASIS_DIAGONAL_GRADIENT`). Gradients are scaled to a stated
eps / s_typ, s_typ = ||G||_F / sqrt(n)."""
import math
import statistics
from unittest import mock

import pytest
import torch

from tensor_engine import Graph, Mono, derive_for
from tensor_engine.calculus import SOAP, DAMPING_ABOVE_ROUNDOFF, EIGENBASIS_DIAGONAL_GRADIENT, Chain, Kronecker, Rotated
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer

ROUNDOFF = 2.0 ** -53       # float64's unit roundoff, the eigenbasis's working dtype for float64 parameters


def _gradient(size, kind, eps_over_typical, seed, dtype=torch.float64):
    """An n x n gradient, Gaussian or a B = n product Delta^T X (a hard spectral edge), at eps = ``eps_over_typical``
    s_typ."""
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(size, size, generator=gen, dtype=torch.float64)
    if kind == "product":
        g = g.T @ torch.randn(size, size, generator=gen, dtype=torch.float64)
    return (g * (DEFAULT_EPS / eps_over_typical) * math.sqrt(size) / g.norm()).to(dtype)


def _soap_steps(grads):
    """The executed SOAP's steps at lr 1 and the engine's eps and betas, in the gradients' dtype; and its state."""
    p = torch.nn.Parameter(torch.zeros(grads[0].shape, dtype=grads[0].dtype))
    optimizer = EngineOptimizer([{"optimizer": SOAP, "params": [p], "transform": Rotated(), "lr": 1.0, "betas": DEFAULT_BETAS,
                                  "eps": DEFAULT_EPS, "step": "raw"}])
    steps = []
    for g in grads:
        before = p.detach().clone()
        p.grad = g.clone()
        optimizer.step()
        steps.append(before - p.detach())
    return steps, optimizer.state[p]


def _svd_basis_step(g):
    """Control: the same executed step one with eigh's bases replaced by G's SVD bases (L's, then R's)."""
    u, _, vh = torch.linalg.svd(g)
    bases = iter((u, vh.T))
    with mock.patch.object(torch.linalg, "eigh", lambda stat: (None, next(bases).to(stat.dtype))):
        return _soap_steps([g])[0][0]


def _op(m):
    return torch.linalg.matrix_norm(m.double(), 2).item()


def _excess(g):
    return _op(_soap_steps([g])[0][0]) - 1


def test_step_one_is_flat_for_any_spectrum_up_to_roundoff():
    """Check #5 (S1): at eps = 1e-8 s_typ in float64 step one is U diag(s / (s + eps)) V^T, ||.||_op <= 1, for a
    Gaussian and for a B = n product spectrum alike, n = 128 to 2048, up to the decomposition's roundoff (within the
    `DAMPING_ABOVE_ROUNDOFF` floor C u n s_max / eps at C = 2.5). Negative control: at eps = 1e-12
    s_typ the same product gradient at n = 2048 exceeds it by over 0.3."""
    for kind in ("gaussian", "product"):
        for size in (128, 512, 2048):
            g = _gradient(size, kind, 1e-8, 0)
            assert _excess(g) <= 2.5 * ROUNDOFF * size * _op(g) / DEFAULT_EPS, (kind, size)
    assert _excess(_gradient(2048, "product", 1e-12, 0)) > 0.3


@pytest.mark.slow
def test_step_one_roundoff_excess_grows_with_the_rank():
    """Check #6 (S2, `DAMPING_ABOVE_ROUNDOFF`), medians over 8 seeds of a B = n product gradient at eps = 1e-12 s_typ:
    the excess ||step||_op - 1 is C u n s_max / eps with C in [1, 2.5] (no Gaussian C: its gaps differ), halves when
    eps doubles (~ 1 / eps), and grows from n = 256 to 1024. Control: in G's SVD bases the excess is below 0.02. The
    float32 arm (eigh in float32 for float32 parameters) saturates: > 2 at n = 512 even at eps = 1e-8 s_typ."""
    medians = {}
    for size in (256, 1024):
        for ratio in (1e-12, 2e-12):
            grads = [_gradient(size, "product", ratio, seed) for seed in range(8)]
            excesses = [_excess(g) for g in grads]
            medians[size, ratio] = statistics.median(excesses)
            if ratio == 1e-12:
                constant = statistics.median(e * DEFAULT_EPS / (ROUNDOFF * size * _op(g)) for e, g in zip(excesses, grads))
                assert 1 <= constant <= 2.5, (size, constant)
                assert max(_op(_svd_basis_step(g)) - 1 for g in grads[:4]) < 0.02
        assert 1.5 <= medians[size, 1e-12] / medians[size, 2e-12] <= 2.5, size
    assert medians[256, 1e-12] < medians[1024, 1e-12]
    assert _op(_soap_steps([_gradient(512, "product", 1e-8, 0, torch.float32)])[0][0]) > 2


def test_shampoo_step_one_at_half_power_is_unit_operator_for_any_spectrum():
    """`SPECTRUM_SIZED_EPS` for Shampoo at e_left + e_right = 1/2: the executed step one is U diag(s / sqrt(s^2 + eps))
    V^T, ||.||_op <= 1, on Gaussian and product spectra alike. Control: at e_left = e_right = 1/2 (s -> s^-1) it reads
    the spectrum, ||.||_op = 1 / s_min far above 1."""
    for kind in ("gaussian", "product"):
        g = _gradient(256, kind, 1e-8, 0)
        for (e_left, e_right), bounded in ((("1/4", "1/4"), True), (("1/2", "1/2"), False)):
            p = torch.nn.Parameter(torch.zeros(g.shape, dtype=g.dtype))
            optimizer = EngineOptimizer([{"optimizer": Chain(Kronecker(e_left, e_right)), "params": [p], "transform": Kronecker(e_left, e_right), "lr": 1.0,
                                          "betas": DEFAULT_BETAS, "eps": DEFAULT_EPS, "step": "raw"}])
            p.grad = g.clone()
            optimizer.step()
            assert (_op(p.detach()) <= 1 + 1e-6) == bounded, (kind, e_left)


def test_a_stale_eigenbasis_makes_step_two_dense():
    """Check #7 (S3, `EIGENBASIS_DIAGONAL_GRADIENT`): step two reuses step one's bases (`Rotated.every`). With G_2 = G_1
    it is U V^T (||.||_op = 1); with an independent G_2 every off-diagonal rotated entry is sgn(r_2) sqrt(1 + beta2) /
    (1 + beta1) (r_1 = 0 there; median exact), so ||step||_F >= 0.74 sqrt(n (n - 1)) and ||step||_op >= 0.74
    sqrt(n - 1), against U V^T's sqrt(n) and 1."""
    beta1, beta2 = DEFAULT_BETAS
    entry = math.sqrt(1 + beta2) / (1 + beta1)
    for size in (128, 512):
        first, second = (_gradient(size, "product", 1e-8, seed) for seed in (0, 1))
        assert abs(_op(_soap_steps([first, first])[0][1]) - 1) <= 1e-5
        (_, step), state = _soap_steps([first, second])
        rotated = state["QL"].T @ step @ state["QR"]
        off = rotated[~torch.eye(size, dtype=torch.bool)].abs()
        assert off.median().item() == pytest.approx(entry, abs=1e-4)
        assert step.norm().item() >= 0.74 * math.sqrt(size * (size - 1))
        assert _op(step) >= 0.74 * math.sqrt(size - 1)


def test_ten_percent_gradient_noise_breaks_the_flat_reading():
    """Negative control for `EIGENBASIS_DIAGONAL_GRADIENT`: a fixed product signal stays U V^T at every step (||.||_op
    = 1), but signal plus 10% fresh Gaussian noise per step makes steps 2-5 dense, ||.||_op > 0.6 * 2 sqrt(n) (a dense
    +-0.74 matrix's ~0.74 * 2 sqrt(n)), at n = 256 and four seeds."""
    size = 256
    signal = _gradient(size, "product", 1e-8, 0)
    assert all(abs(_op(step) - 1) <= 1e-5 for step in _soap_steps([signal] * 5)[0])
    for seed in range(4):
        noise = [_gradient(size, "gaussian", 1e-8, 10 * seed + t) for t in range(5)]
        steps, _ = _soap_steps([signal + 0.1 * draw * signal.norm() / draw.norm() for draw in noise])
        assert min(_op(step) for step in steps[1:]) > 0.6 * 2 * math.sqrt(size), seed


def test_the_engine_reports_the_flat_readings_premises_and_roundoff_crossover():
    """Where SOAP's flat reading rests on its premises the derivation states them per parameter, and its change rows
    carry `DAMPING_ABOVE_ROUNDOFF`'s width crossover, undetermined (holds below an unknown ratio) wherever the counted
    rank grows; a fixed counted rank (a fixed fan, rank one) has none. Shampoo states the eigenbasis premise, not the roundoff
    one (its inverse roots normalise no rotated coordinate)."""
    graph = mlp()
    d = derive_for(graph, Chain(Rotated()))
    roundoff = {key: [c for c in found if c.claim == DAMPING_ABOVE_ROUNDOFF.name] for key, found in d.crossovers.items()}
    assert {EIGENBASIS_DIAGONAL_GRADIENT, DAMPING_ABOVE_ROUNDOFF} <= set(d.param_stated["W_h1"])
    (crossing,) = roundoff["delta", "W_h1"]
    assert (crossing.axis, crossing.holds, crossing.crossover, crossing.max_ratio()) == ("width", "below", None, None)
    assert crossing.crossed_by(1.0, 2.0)
    assert not roundoff.get(("delta", "W_in"))      # its fixed input fan fixes the counted rank
    rank_one = derive_for(graph, Chain(Rotated(rank="one")))      # one rotated coordinate: a fixed floor
    assert DAMPING_ABOVE_ROUNDOFF in rank_one.param_stated["W_h1"]
    assert not any(c.claim == DAMPING_ABOVE_ROUNDOFF.name for found in rank_one.crossovers.values() for c in found)
    shampoo = derive_for(graph, Chain(Kronecker()))
    assert EIGENBASIS_DIAGONAL_GRADIENT in shampoo.param_stated["W_h1"]
    assert DAMPING_ABOVE_ROUNDOFF not in shampoo.stated
    assert not any(c.claim == DAMPING_ABOVE_ROUNDOFF.name for found in shampoo.crossovers.values() for c in found)


def test_a_lookups_roundoff_crossover_reads_its_gradients_rank():
    """A lookup use reads one column (fan-in 0), but the gradient SOAP eigendecomposes has the rank of the rows a step
    reads: here min(vocab, uses) = width rows over a width fan-out, so the lookup's change row carries
    `DAMPING_ABOVE_ROUNDOFF`'s width crossover like the dense layer's (master read the use's fan-in: rank exponent 0)."""
    g = Graph(uses=Mono.of(width=1))
    n = g.dim("hidden", width=1)
    x = g.linear(g.input("tokens", g.dim("vocab", width=1)), n, "embed")
    g.loss(g.linear(g.act(g.linear(x, n, "W_h"), "relu", name="h"), g.dim("out"), "W_out"))
    d = derive_for(g, Chain(Rotated()))
    for use in ("embed", "W_h"):
        (crossing,) = [c for c in d.crossovers.get(("delta", use), ())
                       if c.claim == DAMPING_ABOVE_ROUNDOFF.name and c.tensor == use]     # its own, not upstream's
        assert (crossing.axis, crossing.holds, crossing.crossover) == ("width", "below", None), use
