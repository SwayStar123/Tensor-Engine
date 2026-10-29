"""The Adam family's second-moment estimators (`calculus.Elementwise.moment`): Adafactor's factored V and Adam-mini's
blocks, their exact steps on rank-one gradients, their scaling against the executed torch computation, and their
derive-and-execute path through `EngineOptimizer` on zoo models."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAFACTOR, ADAM, ADAM_MINI, Mono, derive_for, parameterize
from tensor_engine.calculus import (BLOCK_SECOND_MOMENT, FACTORED_SECOND_MOMENT, UPDATE_CLIPPING, Elementwise,
                                    SecondMoment)
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

BETAS = (0.9, 0.99)
FACTORED = Elementwise(power=2, moment="factored")


def _rank_one(rows, cols, seed=0):
    gen = torch.Generator().manual_seed(seed)
    delta, x = torch.randn(rows, generator=gen, dtype=torch.double), torch.randn(cols, generator=gen, dtype=torch.double)
    return delta, x, torch.outer(delta, x)


@pytest.mark.parametrize("rows,cols", [(3, 5), (16, 64), (64, 16), (128, 128)])
def test_rank_one_steps_are_exact(rows, cols):
    """G = delta x^T: G o G is rank one, so the factored V is G o G and the step is Adam's sign(delta) sign(x)^T; a row
    block gives sign(delta) x^T / RMS(x) (the input itself: aligned), a column block delta x^T sign / RMS(delta). Every
    entry is O(1) at every size (the factored ones exactly 1)."""
    delta, x, g = _rank_one(rows, cols)
    rms = lambda v: v.pow(2).mean().sqrt()  # noqa: E731
    factored = FACTORED.execute(g, {}, 1, BETAS, 1e-300)
    torch.testing.assert_close(factored, torch.outer(delta.sign(), x.sign()), rtol=0, atol=1e-12)
    torch.testing.assert_close(Elementwise().execute(g, {}, 1, BETAS, 0.0), factored, rtol=0, atol=1e-12)
    torch.testing.assert_close(Elementwise(moment="rows").execute(g, {}, 1, BETAS, 0.0),
                               torch.outer(delta.sign(), x / rms(x)), rtol=0, atol=1e-12)
    torch.testing.assert_close(Elementwise(moment="columns").execute(g, {}, 1, BETAS, 0.0),
                               torch.outer(delta / rms(delta), x.sign()), rtol=0, atol=1e-12)


def test_factored_dense_step_is_a_two_sided_diagonal_rescaling():
    """On a rank-3 gradient the factored step is D_r G D_c (D from the row and column sums of G o G + eps1): its rank is
    G's, while Adam's entrywise division fills the matrix."""
    gen = torch.Generator().manual_seed(1)
    g = torch.randn(12, 3, generator=gen, dtype=torch.double) @ torch.randn(3, 20, generator=gen, dtype=torch.double)
    eps1 = 1e-6
    square = g * g + eps1
    rows, cols = square.sum(1), square.sum(0)
    expected = g * rows.sum().sqrt() / torch.outer(rows.sqrt(), cols.sqrt())
    step = FACTORED.execute(g, {}, 1, (0.0, 0.99), eps1)
    torch.testing.assert_close(step, expected, rtol=1e-12, atol=0)
    assert torch.linalg.matrix_rank(step) == 3
    assert torch.linalg.matrix_rank(Elementwise().execute(g, {}, 1, (0.0, 0.99), 0.0)) > 3


def test_factored_vector_is_the_unfactored_estimator():
    """A vector runs as one (1, n) row, on which R C^T / sum R = C: Adafactor's vector algorithm, eps1 on g^2."""
    gen = torch.Generator().manual_seed(2)
    factored, entry = {}, {}
    for t in range(1, 6):
        g = torch.randn(1, 9, generator=gen, dtype=torch.double)
        a = FACTORED.execute(g, factored, t, BETAS, 1e-3)
        b = Elementwise(power=2).execute(g, entry, t, BETAS, 1e-3)
        torch.testing.assert_close(a, b, rtol=1e-12, atol=0)


@pytest.mark.parametrize("transform", [FACTORED, Elementwise(power=2)])
def test_eps1_tracks_the_squared_gradient(transform):
    """eps1 is added to g^2: scaling the gradients by c and eps1 by c^2 leaves every step unchanged, scaling eps1 by c
    (the damping of sqrt(V)) does not."""
    gen = torch.Generator().manual_seed(3)
    grads = [torch.randn(6, 7, generator=gen, dtype=torch.double) for _ in range(4)]
    c, eps1 = 1e3, 0.5

    def steps(scale, eps):
        state = {}
        return [transform.execute(scale * g, state, t, BETAS, eps) for t, g in enumerate(grads, 1)]

    base = steps(1.0, eps1)
    for a, b in zip(base, steps(c, eps1 * c ** 2)):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=0)
    assert max((a - b).abs().max().item() for a, b in zip(base, steps(c, eps1 * c))) > 0.1
    assert transform.eps(Mono.of(width=-1), Mono(), Mono()) == Mono.of(width=-2)


def test_update_clipping_caps_the_step_rms():
    """U / max(1, RMS(U) / d): a step above d is scaled to RMS d, one below is untouched; a rank-one factored step has
    RMS 1, so the published d = 1 leaves it as it is."""
    gen = torch.Generator().manual_seed(4)
    g = torch.randn(8, 8, generator=gen, dtype=torch.double)
    big = Elementwise(power=2, moment="factored", clip=0.5).execute(g, {}, 1, BETAS, 1e-30)
    assert big.pow(2).mean().sqrt().item() == pytest.approx(0.5, rel=1e-12)
    unclipped = FACTORED.execute(g, {}, 1, BETAS, 1e-30)
    torch.testing.assert_close(Elementwise(power=2, moment="factored", clip=10.0).execute(g, {}, 1, BETAS, 1e-30),
                               unclipped)
    _, _, one = _rank_one(8, 8)
    torch.testing.assert_close(ADAFACTOR.transform.execute(one, {}, 1, BETAS, 1e-30),
                               FACTORED.execute(one, {}, 1, BETAS, 1e-30))
    assert UPDATE_CLIPPING in ADAFACTOR.transform.assumes and UPDATE_CLIPPING not in FACTORED.assumes


@pytest.mark.parametrize("transform", [FACTORED, Elementwise(moment="rows"), Elementwise()], ids=lambda t: t.moment)
def test_normalised_sum_over_uses_is_diluted_like_a_sign_step(transform):
    """The "sign" structure's gain law max(n - P/2, n/2) (exponents) for each estimator, measured on the executed first
    step: G = sum over P independent uses of delta_u x_u^T with n = 2048 inputs, so n^2 / P >> n and the RMS gain of the
    step on a use's own input falls like P^-1/2."""
    n, rows = 2048, 32
    gen = torch.Generator().manual_seed(5)
    uses = (2, 8, 32)
    gains = []
    for p in uses:
        delta = torch.randn(p, rows, generator=gen, dtype=torch.double)
        x = torch.randn(p, n, generator=gen, dtype=torch.double)
        step = transform.execute(delta.T @ x, {}, 1, (0.0, 0.99), 1e-300)
        gains.append(((step @ x.T).pow(2).mean() / x.pow(2).mean()).sqrt().item())
    slope = np.polyfit(np.log(uses), np.log(gains), 1)[0]
    assert slope == pytest.approx(-0.5, abs=0.06), (gains, slope)


@pytest.mark.parametrize("vocab", [64, 256, 1024])
def test_lookup_blocks_are_columns(vocab):
    """A lookup's gradient is delta e_t^T: its rows are sparse, so a row block's mean is diluted by the vocabulary and the
    step's entries grow like sqrt(vocab); the derived column blocks keep them O(1) (unit RMS on the read column)."""
    gen = torch.Generator().manual_seed(6)
    d, token = 16, 3
    g = torch.zeros(d, vocab, dtype=torch.double)
    g[:, token] = torch.randn(d, generator=gen, dtype=torch.double)
    rows = Elementwise(moment="rows").execute(g, {}, 1, BETAS, 0.0)
    columns = Elementwise(moment="columns").execute(g, {}, 1, BETAS, 0.0)
    assert rows[:, token].pow(2).mean().item() == pytest.approx(vocab, rel=1e-12)
    assert columns[:, token].pow(2).mean().item() == pytest.approx(1.0, rel=1e-12)


def test_adam_mini_blocks_follow_the_parameter_structure():
    """Blocks per output coordinate, per one-hot index where a use reads the input by lookup (an embedding, a tied
    embedding-head), the whole vector for a gain; a table stored transposed swaps the side. Not by name."""
    for graph in (deep_transformer(modern=True), deep_transformer(tied=True)):
        geometry = param_geometry(graph)
        for name, param in graph.params.items():
            moment = ADAM_MINI.transform_for(param, geometry[name]).moment
            lookup = geometry[name].input_norm == "ℓ1" and param.is_matrix
            assert moment is (SecondMoment.COLUMNS if lookup else SecondMoment.ROWS), (name, moment)
        assert any(geometry[name].input_norm == "ℓ1" for name in graph.params)
    assert Elementwise(moment="columns").transposed() == Elementwise(moment="rows")
    assert FACTORED.transposed() == FACTORED
    assert BLOCK_SECOND_MOMENT in ADAM_MINI.transform.assumes and FACTORED_SECOND_MOMENT in FACTORED.assumes


def test_rules_keep_adams_exponents():
    """lr, eps (Adam-mini: eps on the block's root mean square, Adam's; Adafactor: eps1 on g^2, twice) and the update
    structure on two zoo models."""
    for graph in (mlp(), deep_transformer(modern=True)):
        adam = parameterize(derive_for(graph, ADAM), ADAM)
        for opt, eps_power in ((ADAM_MINI, 1), (ADAFACTOR, 2)):
            rules = parameterize(derive_for(graph, opt), opt)
            for name, rule in rules.items():
                assert rule.lr == adam[name].lr, (opt.name, name)
                assert rule.eps == adam[name].eps * eps_power, (opt.name, name)
                assert not rule.plain_step, (opt.name, name)


def _model(graph, optimizer, base):
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    torch.manual_seed(0)
    return GraphModel(graph, d, parameterize(d, optimizer), Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}))


MODELS = {"mlp": (mlp, {"in": 32, "hidden": 16, "out": 8}),
          "deep_modern": (lambda: deep_transformer(modern=True),
                          {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32})}


def _views(group, p, tensor):
    """``tensor`` (shaped like p) as the (out, in) matrix of its engine parameter: (1, n) for a vector."""
    return tensor.reshape(p.shape[:group["out_ndim"]].numel(), -1) if p.dim() > 1 else tensor.reshape(1, -1)


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("optimizer", [ADAM_MINI, ADAFACTOR], ids=lambda o: o.name)
def test_derive_and_execute_on_zoo_models(model, optimizer):
    """Derive, parameterize, build the engine groups and step through `EngineOptimizer`: the first step of every
    parameter is the estimator's closed form on its gradient (Adam-mini: every block of the derived partition has unit
    RMS; Adafactor: g / sqrt(R C^T / sum R) with eps1 on g^2, clipped at d = 1), and training then lowers the loss."""
    build, base = MODELS[model]
    graph = build()
    m = _model(graph, optimizer, base).double()        # the step is read back from the weights' change
    geometry = param_geometry(graph)
    groups = param_groups(m, 1e-3, 1e-12, optimizer=optimizer, base_betas=(0.0, 0.99))
    opt = EngineOptimizer(groups)
    vocab = 32
    gen = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, vocab, (4, 16), generator=gen)

    def loss():
        logits = m(tokens)[0]
        return loss_fn(logits, tokens % logits[0].shape[-1])

    before = {k: p.detach().clone() for k, p in m.params.items()}
    opt.zero_grad()
    first = loss()
    first.backward()
    grads = {k: p.grad.detach().clone() for k, p in m.params.items()}
    opt.step()
    for group in groups:
        (p,) = group["params"]
        name = group["name"]
        step = _views(group, p, (before[name] - p.detach()) / group["lr"])
        g = _views(group, p, grads[name])
        if optimizer is ADAM_MINI:
            lookup = geometry[name.rsplit("__", 1)[0]].input_norm == "ℓ1" and p.dim() > 1
            axis = 0 if lookup else 1
            touched = g.abs().amax(axis) > 0
            rms = step.pow(2).mean(axis).sqrt()[touched]
            assert torch.allclose(rms, torch.ones_like(rms), atol=1e-8), (name, rms)
        else:
            square = g * g + group["eps"]
            v = torch.outer(square.sum(1), square.sum(0)) / square.sum()
            u = g / v.sqrt()
            u = u / (u.pow(2).mean().sqrt()).clamp_min(1.0)
            torch.testing.assert_close(step, u, rtol=1e-8, atol=1e-10)
    for _ in range(20):
        opt.zero_grad()
        current = loss()
        current.backward()
        opt.step()
    assert math.isfinite(current.item()) and current.item() < first.item()
