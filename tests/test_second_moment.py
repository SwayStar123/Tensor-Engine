"""The Adam family's second-moment estimators (`calculus.Elementwise.moment`): Adafactor's factored V and Adam-mini's
blocks, their exact steps on rank-one gradients, their scaling against the executed torch computation, and their
derive-and-execute path through `EngineOptimizer` on zoo models."""
import functools
import math

import pytest
import torch

from tensor_engine import ADAFACTOR, ADAM, ADAM_MINI, Assignment, Chain, Mono, derive_for, parameterize
from tensor_engine.assumptions import Structure
from tensor_engine.exponents import ONE
from tensor_engine.rules import update_gains
from tensor_engine.errors import FirstStepRefused, LimitRefusal
from tensor_engine.calculus import (BLOCK_SECOND_MOMENT, FACTORED_SECOND_MOMENT, Elementwise, SecondMoment,
                                    executed_transforms)
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.param_geometry import is_matrix, is_vector, param_geometry
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine import use_limit
from tensor_engine.step_constants import GradientLaw, Stat, dense_columns, step_constants, use_step
from tensor_engine.torch_bridge import _stored_update_config
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.relative import Relative, started_matrices
from tensor_engine.update_norms import UPDATE_CLIPPING, Clipped
from tests.known_misses import listed
from tests.slope_null import SEEDS_PER_SET, SETS, bounded, misses, windows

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
    big = Clipped(FACTORED, 0.5).execute(g, {}, 1, BETAS, 1e-30)
    assert big.pow(2).mean().sqrt().item() == pytest.approx(0.5, rel=1e-12)
    unclipped = FACTORED.execute(g, {}, 1, BETAS, 1e-30)
    torch.testing.assert_close(Clipped(FACTORED, 10.0).execute(g, {}, 1, BETAS, 1e-30), unclipped)
    _, _, one = _rank_one(8, 8)
    torch.testing.assert_close(ADAFACTOR.transform.execute(one, {}, 1, BETAS, 1e-30),
                               FACTORED.execute(one, {}, 1, BETAS, 1e-30))
    assert ADAFACTOR.transform == Clipped(FACTORED, 1.0) and UPDATE_CLIPPING in ADAFACTOR.transform.assumes


def test_only_adam_and_lion_are_plain_torch_steps():
    """Per-entry statistics with eps on g^2, a clip (an RMS over the matrix), factored and block estimators are not a
    torch Adam step (`Transform.plain_step`), so no rule of theirs is one (codegen would emit AdamW for it)."""
    plain = (Elementwise(), Elementwise(damped=False))
    engine_only = (Elementwise(power=2), Clipped(Elementwise()), FACTORED, Elementwise(moment="rows"),
                   Elementwise(moment="columns"), Elementwise(moment="block"))
    assert all(t.plain_step for t in plain) and not any(t.plain_step for t in engine_only)
    for transform in plain + engine_only:
        opt = Chain(transform)
        rules = parameterize(derive_for(mlp(), opt), opt)
        assert all(rule.stock == transform.stock for rule in rules.values()), transform
    with pytest.raises(LimitRefusal):
        Elementwise(power=2).limit_rule()
    names = [t.name for t in executed_transforms()]
    assert len(names) == len(set(names)) and Elementwise(power=2).name == "adam_power2"
    with pytest.raises(ValueError, match="undamped"):
        Elementwise(damped=False, power=2)


def test_unresolved_blocks_do_not_execute():
    """Adam-mini's "block" is read off a parameter: unresolved, it neither executes nor transposes."""
    block = Elementwise(moment="block")
    assert not block.executable
    with pytest.raises(ValueError, match="resolve"):
        block.execute(torch.ones(2, 3), {}, 1, BETAS, 1e-8)
    with pytest.raises(ValueError, match="resolve"):
        block.transposed()


USES = (2, 4, 8, 16, 32, 64)        # P, along the ray n = 16 P^2
ROWS = 128
ROW_NORMALISED = Elementwise(moment="rows")


def _gains(transform, first: int) -> list[float]:
    """One seed set's RMS gain of the executed first step on the uses' inputs at each P: G = sum over P independent
    uses of delta_u x_u^T (n = 16 P^2 inputs, ROWS outputs), SEEDS_PER_SET draws."""
    gen = torch.Generator().manual_seed(first)
    out = []
    for p in USES:
        n, squares = 16 * p * p, []
        for _ in range(SEEDS_PER_SET):
            delta = torch.randn(p, ROWS, generator=gen, dtype=torch.double)
            x = torch.randn(p, n, generator=gen, dtype=torch.double)
            step = transform.execute(delta.T @ x, {}, 1, (0.0, 0.99), 1e-300)
            squares.append(((step @ x.T).pow(2).mean() / x.pow(2).mean()).item())
        out.append(math.sqrt(sum(squares) / SEEDS_PER_SET))
    return out


@functools.cache
def _curves(transform, first=5):
    return [_gains(transform, first + k) for k in range(SETS)]


def _exponents(transform) -> tuple[float, float]:
    """The gain law's exponent along the ray for the estimator's structure (`rules.update_gains`,
    claims.SIGN_UPDATE_COHERENCE: max(n - P/2, n/2) with n = 2, P = 1 in exponents; the output fan is fixed) and the
    aligned structure's, the competing reading."""
    ray = {"t": 1}
    return tuple(max(float(g.at(ray)) for g in update_gains(Mono.of(t=2), ONE, how, positions=Mono.of(t=1)))
                 for how in (transform.structure, Structure.ALIGNED))


def _sign_law_terms(p: int) -> tuple[float, float]:
    """claims.SIGN_UPDATE_COHERENCE's exact expectation for a sign step, E gain^2 = n^2 mu^2 + n (1 - mu^2), as its
    coherent term n^2 mu^2 (a power of P) and its fluctuation term; mu^2 = (2/pi) / P (c^2 / (c^2 + v) of one use among
    P exchangeable ones has mean 1 / P), n = 16 P^2."""
    n, mu2 = 16 * p * p, 2 / math.pi / p
    return n * n * mu2, n * (1 - mu2)


def test_a_sign_step_follows_the_claims_finite_size_law():
    """The sign estimator (Adam's first step, eps -> 0) has the claim's exact finite-P gain: each local slope along P,
    over independent seed sets, conforms to the claim's (1.491 .. 1.4989, below 3/2 by the fluctuation term n (1 -
    mu^2)), and the claim's gain is the law's exponent within the fluctuation term's derived remainder (half the log of
    1 + fluctuation / coherent term; `slope_null.bounded`), away from the aligned one."""
    transform = Elementwise()
    law = [math.sqrt(sum(_sign_law_terms(p))) for p in USES]
    expected = [math.log(b / a) / math.log(q / p) for a, b, p, q in zip(law, law[1:], USES, USES[1:])]
    measured = windows(_curves(transform), USES)
    assert not misses(dict(enumerate(measured)), dict(enumerate(expected)))
    deviations = [abs(math.log1p(rest / coherent)) / 2 for coherent, rest in map(_sign_law_terms, USES)]
    exponent, aligned = _exponents(transform)
    bounded(USES, law, exponent, deviations, aligned)


ROWS_OFFSET = listed("second moment rows offsets")


def test_a_row_normalised_step_is_diluted_like_a_sign_step():
    """The row-normalised estimator's last slope along P (32 .. 64), over independent seed sets, is the sign law's
    exponent at its recorded offset (`ROWS_OFFSET`) and rejects the aligned structure's with power."""
    exponent, aligned = _exponents(ROW_NORMALISED)
    last = windows(_curves(ROW_NORMALISED), USES)[-1]
    assert last.rejects(aligned, at=exponent), (last, exponent, aligned)
    assert not misses({"rows": last}, {"rows": exponent}, ROWS_OFFSET)


@pytest.mark.slow
def test_a_factored_step_is_diluted_like_a_sign_step():
    """The factored estimator's last slope along P (32 .. 64), over independent seed sets, rejects the aligned
    structure's exponent with power. Its local slopes fall onto the sign law's (offset +0.08 at P = 2 .. 4, +0.004 at
    32 .. 64), but their limit is unverified: no bound on the factored estimator's subleading terms is derived."""
    exponent, aligned = _exponents(FACTORED)
    last = windows(_curves(FACTORED), USES)[-1]
    assert last.rejects(aligned, at=exponent), (last, exponent, aligned)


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
    """The paper's partition (adam_mini_complete_form.tex:41-69) on the zoo transformers, from structure: per token
    for the embedding (a lookup: columns of its (d_model, vocab) view) and the tied embedding-head, per output neuron
    (rows) for value, attn.proj, the MLP and the untied head (per token too: its rows are the vocabulary), one block for
    a gain (a (1, n) row); stored transposed, (vocab, d_model), the embedding's tokens are the rows."""
    rows, columns = SecondMoment.ROWS, SecondMoment.COLUMNS
    expected = {"modern": {"embed": columns, "W_v": rows, "W_o": rows, "W_up": rows, "W_down": rows, "unembed": rows,
                           "ln_f": rows, "q_norm": rows},
                "tied": {"embed": columns, "W_v": rows, "W_o": rows, "ln_f": rows}}
    for kind, graph in (("modern", deep_transformer(modern=True)), ("tied", deep_transformer(tied=True))):
        geometry = param_geometry(graph)
        for name, moment in expected[kind].items():
            assert ADAM_MINI.transform_for(graph.params[name], geometry[name]).moment is moment, (kind, name)
    graph = deep_transformer(modern=True)
    embed = graph.params["embed"]
    stored = _stored_update_config(ADAM_MINI, embed, param_geometry(graph)["embed"], "in", True)
    assert stored["transform"].moment is rows and stored["out_ndim"] == len(embed.in_dims)
    table = torch.randn(5, 3, dtype=torch.double)          # (d_model, vocab) gradient; its transpose as stored
    torch.testing.assert_close(stored["transform"].execute(table.T, {}, 1, BETAS, 0.0),
                               Elementwise(moment="columns").execute(table, {}, 1, BETAS, 0.0).T)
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
                assert rule.stock is None, (opt.name, name)


def test_first_step_of_a_vector_block_and_the_loud_matrix_case():
    """A gain vector in one block steps by g / RMS(g), whose gain sqrt(numel) ||g|| and size sqrt(numel) are closed form
    (batch 2 x 4 positions); Adam-mini's matrix blocks and Adafactor on several uses have none, so each is read in the
    uses' width limit (`use_limit`, through `step_constants.use_step`; against the executed step: tests/test_use_limit.py),
    Adafactor's clipped at RMS d: on a Gaussian law, and refused by name on the MLP's non-Gaussian signals."""
    graph = deep_transformer(modern=True)
    mixed = Assignment([(is_vector, ADAM_MINI, None), (is_matrix, ADAM, None)], "adam_mini vectors")
    steps = step_constants(_model(graph, mixed, MODELS["deep_modern"][1]), mixed, batch=2, seq_len=4, betas=DEFAULT_BETAS).params
    gains = [step for step in steps.values() if not step.law.matrix]
    assert gains and all(step.transform == "adam_mini_rows" for step in gains)
    for step in gains:
        numel = step.law.numel
        assert step.response.fro == pytest.approx(math.sqrt(numel), rel=1e-12)
        assert step.response.gain == pytest.approx(math.sqrt(numel * step.law.grad_f2()), rel=1e-12)
    build, base = MODELS["mlp"]
    variants = {t.name: t for t in executed_transforms()}
    for optimizer in (ADAM_MINI, ADAFACTOR):
        with pytest.raises(FirstStepRefused, match="Gaussian premise not established"):
            step_constants(_model(build(), optimizer, base), optimizer, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    x = Stat(1.0)
    law = GradientLaw(16, dense_columns(16, 8, x), 1.0, Stat(0.1), 8.0, True, x)
    for name in ("adam_mini_rows", "adam_mini_columns", "adam_factored_clipped"):
        transform = variants[name]
        clip = transform.d if isinstance(transform, Clipped) else math.inf      # Adafactor clips at RMS d
        moment = (transform.inner if clip < math.inf else transform).moment
        read = use_limit.factored_step if moment is SecondMoment.FACTORED else (
            lambda *ensemble, moment=moment: use_limit.normalised_step(*ensemble, moment.value))
        inner, step = use_step(law, read), transform.first_step(law, DEFAULT_BETAS)
        factor = min(1.0, clip / (inner.fro / math.sqrt(law.numel)))
        assert (step.gain, step.fro) == pytest.approx((factor * inner.gain, factor * inner.fro), rel=1e-12)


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


# Adafactor's relative step size (Alg. 4) where it can start; zero-initialised biases run the absolute step
ADAFACTOR_RELATIVE = started_matrices(Chain(Relative(ADAFACTOR.transform, normalised=False), "adafactor_relative"))


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("optimizer", [ADAM_MINI, ADAFACTOR, ADAFACTOR_RELATIVE], ids=lambda o: o.name)
def test_derive_and_execute_on_zoo_models(model, optimizer):
    """Derive, parameterize, build the engine groups and step through `EngineOptimizer`: the first step of every
    parameter is the estimator's closed form on its gradient (Adam-mini: every block of the derived partition has unit
    RMS; Adafactor: g / sqrt(R C^T / sum R) with eps1 on g^2, clipped at d = 1, times RMS(W) for a relative step), and
    training then lowers the loss."""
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
    assert {g["transform"].weight_relative for g in groups} == ({True, False} if optimizer is ADAFACTOR_RELATIVE
                                                                else {False})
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
            if group["transform"].weight_relative:
                u = u * before[name].pow(2).mean().sqrt()
            torch.testing.assert_close(step, u, rtol=1e-8, atol=1e-10)
    for _ in range(20):
        opt.zero_grad()
        current = loss()
        current.backward()
        opt.step()
    assert math.isfinite(current.item()) and current.item() < first.item()


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("moment", ["factored", "rows", "columns", "entry"])
def test_zero_gradient_gives_a_zero_finite_step(moment, power):
    """A zero-init readout gives hidden weights exactly zero gradient: eps on sqrt(V) (power 1) meets V = 0, and the
    step is m / (0 + eps) = 0 (Adam's), not 0 / 0 (the factored V = R C^T / sum R is then 0 by `SecondMoment.update`'s
    guard); eps on g^2 (power 2) keeps V = eps > 0."""
    step = Elementwise(power=power, moment=moment).execute(torch.zeros(4, 6), {}, 1, BETAS, 1e-8)
    assert torch.isfinite(step).all()
    assert step.abs().max() == 0
