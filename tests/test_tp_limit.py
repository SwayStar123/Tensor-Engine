"""The Tensor Programs limit calculator (`tensor_engine.tp`): its machinery against explicit finite
computations, its limit against finite-width training, and its verdicts on the engine's exponents."""
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import CLAMP_BRANCH_PARTICLES, FIXED_EPS_PARTICLES
import copy
from collections import Counter
import functools
import inspect
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, parameterize, torch_ops
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.step_damping import damping
from tensor_engine.errors import DerivationError, LimitRefusal
from tensor_engine.graph import Count, Reduction
from tensor_engine.linear_filter import Filter
from tensor_engine.newton_schulz import Orthogonaliser, newton_schulz_polynomial, polar
from tensor_engine.torch_optim import orthogonalise
from tensor_engine.tp import BASE_EPS, finite
from tensor_engine.tp.compare import compare, width_exp
from tensor_engine.tp.limits import ORTHOGONAL
from tensor_engine.tp.nulltest import Resolution
from tensor_engine.tp.finite import finite_trace, rms
from tensor_engine.tp.gaussian import GaussianMatrix
from tensor_engine.tp.program import LimitModel, LogitsGrow, LookupInput
from tensor_engine.tp.series import Scalar, Series
from tensor_engine.tp.series import WINDOW
from tensor_engine.tp.tape import Node
from tensor_engine.tp.updates import (REACH, adam_direction, muon_core, newton_schulz_core, polar_core, sum_power,
                                      take_unreached)

from tensor_engine.model_zoo.models import deep_transformer, mlp
from . import bands
from .tp_checks import (GAIN, HI, LO, Family, Sizing, assert_muon_spectra, flat_failures, growing_rank,
                        limit_vs_finite, linear_cubic, log_slope, norm_on_tape, participation, record_muon, series_at)
from .tp_models import (attention_graph, attention_growing_heads_and_dim, dense_tanh_mlp, executor_features,
                        mlp_unequal_sides, mlp_zero_readout, unit)

MLP_BASE = {"in": 8, "hidden": 16, "out": 8}
SEEDS = 8       # independent seeds of each of the limit and the finite network, the replicates of their RMS ratio


def _rms_ratio_band(finite_squares, limit_squares, tests: int) -> float:
    """Half-width for an RMS ratio sqrt(mean(finite) / mean(limit)) about 1, from the per-seed mean squares of the two
    independent runs (equal counts): half the band of the ratio of their means against 1."""
    return bands.ratio(finite_squares, limit_squares, 1.0, tests) / 2
TOKENS, TARGETS = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
TF_BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}


def _init_draws(monkeypatch, patches=()):
    """The (parameter name, sign symmetric by its declared law) of every init draw of a `deep_transformer` limit, and
    the model; ``patches`` are (primitive class, replacement init) pairs."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import sign_symmetric_draw
    g = deep_transformer()
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    calls = []
    draw = LimitModel._draw

    def recorded(self, op, shape, scale, seed):
        calls.append((op.param.name, sign_symmetric_draw(op), type(of(op))))
        return draw(self, op, shape, scale, seed)
    monkeypatch.setattr(LimitModel, "_draw", recorded)
    for cls, init in patches:
        monkeypatch.setattr(cls, "init", init)
    model = LimitModel(g, d, parameterize(d, ADAM), ADAM, TF_BASE, {"stream": 1}, virtual=8)
    return calls, model


def test_each_init_is_drawn_once_and_is_a_parity_source_exactly_where_its_declared_law_is_random(monkeypatch):
    """`LimitModel._init` draws each parameter once (a vocabulary-sized table is not held twice); it is a parity source
    exactly where its declared law is a sign symmetric draw (`sign_symmetric_draw`), else deterministic."""
    calls, model = _init_draws(monkeypatch)
    counts = Counter(name for name, _, _ in calls)
    assert sorted(counts) == sorted(k.rsplit("__", 1)[0] for k, p in model.params.items() if isinstance(p, Node))
    assert set(counts.values()) == {1}
    assert {random for _, random, _ in calls} == {True, False}
    assert all((f"{name}__0" in model.layout.sources) == random for name, random, _ in calls), calls


def test_an_init_that_consumes_rng_but_declares_a_constant_start_is_not_a_parity_source(monkeypatch):
    """A constant-param primitive whose initializer consumes the seeded stream and returns ones stays deterministic: the
    start is decided by the declared law, not by RNG consumption."""
    from tensor_engine.primitives import of
    cls = next(type(of(op)) for op in deep_transformer().ops if op.param is not None and of(op).constant_param)
    calls, model = _init_draws(monkeypatch, [(cls, lambda self, op, shape, scale, ctx: (torch.randn(shape), torch.ones(shape))[1] * scale)])
    constant = {name for name, _, c in calls if c is cls}
    assert constant and all(not random for name, random, _ in calls if name in constant)
    assert Counter(name for name, _, _ in calls)[next(iter(constant))] == 1
    assert not any(f"{name}__0" in model.layout.sources for name in constant)


def test_an_init_on_another_generator_is_drawn_once_and_is_random_by_its_declared_law(monkeypatch):
    """A random initializer that draws from its own generator (leaving the seeded stream alone) is a parity source,
    drawn once."""
    from tensor_engine.primitives import of
    cls = next(type(of(op)) for op in deep_transformer().ops if op.param is not None and not of(op).constant_param)
    other = torch.Generator().manual_seed(7)
    calls, model = _init_draws(monkeypatch, [(cls, lambda self, op, shape, scale, ctx: torch.randn(shape, generator=other) * scale)])
    own = [name for name, _, c in calls if c is cls]
    counts = Counter(name for name, _, _ in calls)
    assert own and all(counts[name] == 1 for name in own)
    assert all(f"{name}__0" in model.layout.sources for name in own)


@pytest.mark.parametrize("transpose", [False, True])
def test_a_lookup_gathers_the_one_hot_products_rows(transpose):
    """`torch_ops.lookup` is `torch_ops.linear` of the one-hot ids, bit for bit (each row sums one product); its weight
    gradient equals the one-hot product's up to summation order."""
    ids = torch.randint(0, 7, (3, 5), generator=torch.Generator().manual_seed(0))
    w = torch.randn((7, 2, 3) if transpose else (2, 3, 7), dtype=torch.float64, requires_grad=True)
    one_hot = torch.nn.functional.one_hot(ids, 7).double()
    dense = torch_ops.linear(one_hot, w, 1 if transpose else 2, 2 if transpose else 1, 0.5, transpose=transpose)
    gathered = torch_ops.lookup(ids, w, 1 if transpose else 2, 0.5, transpose=transpose)
    assert torch.equal(gathered, dense)
    g = torch.randn(dense.shape, dtype=torch.float64)
    torch.testing.assert_close(torch.autograd.grad(gathered, w, g)[0], torch.autograd.grad(dense, w, g)[0],
                               rtol=1e-14, atol=0)


def test_the_limit_holds_a_lookup_input_as_ids_and_runs_as_on_its_one_hot(monkeypatch):
    """A one-hot input read only by linear lookups is held as its ids (`LookupInput`, no vocabulary-wide array): every
    value and tensor gradient equals the run on its dense one-hot bit for bit, each update to summation order. The
    dense run alone records the input's own gradient (data: never compared)."""
    g = deep_transformer()
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    tokens, targets = (torch.randint(0, 16, (2, 6), generator=torch.Generator().manual_seed(s)) for s in (0, 1))

    def run():
        model = LimitModel(g, d, parameterize(d, ADAM), ADAM, TF_BASE, {"stream": 1}, virtual=8)
        return model, model.train(tokens, targets, 2)
    gathered_model, gathered = run()
    assert isinstance(gathered_model.values[("tokens", 0)], LookupInput)
    monkeypatch.setattr(LimitModel, "_gathered", lambda self, t: False)
    dense_model, dense = run()
    assert not isinstance(dense_model.values[("tokens", 0)], LookupInput)
    for a, b, dense_only in [*((a, b, set()) for a, b in zip(gathered.values, dense.values)),
                             *((a, b, {("tokens", 0)}) for a, b in zip(gathered.grads, dense.grads))]:
        assert a.keys() == b.keys() - dense_only
        for key, series in a.items():
            assert series.terms.keys() == b[key].terms.keys(), key
            assert all(torch.equal(t.coef, b[key].terms[e].coef) for e, t in series.terms.items()), key
    for a, b in zip(gathered.updates, dense.updates):
        assert a.keys() == b.keys()
        assert all(a[k][0] == b[k][0] and a[k][1] == pytest.approx(b[k][1], rel=1e-12) for k in a)


def test_fast_zero_tangents_keeps_values_shapes_and_the_reference_kernel():
    """`series._fast_zero_tangents`: nested JVPs (zero tangents of constants and scalars) are bit-identical with it, its
    Meta add / mul give the reference kernel's shape and dtype, and leaving it restores torch's dispatch table."""
    from tensor_engine.tp.series import _fast_zero_tangents

    def nested(x, ts):
        fn = lambda y: y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * 2.0       # noqa: E731
        for t in ts:
            fn = lambda *a, f=fn, t=t: torch.func.jvp(f, a, (t,))[1]                           # noqa: E731
        return fn(x)
    gen = torch.Generator().manual_seed(0)
    x, *ts = (torch.randn(5, 7, dtype=torch.float64, generator=gen) for _ in range(5))
    tables = [torch._C._dispatch_dump(f"aten::{op}.Tensor") for op in ("add", "mul")]
    reference = nested(x, ts)
    meta = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in
            [((5, 7), torch.float64), ((7,), torch.float64), ((5, 1), torch.float64), ((), torch.float32),
             ((1, 7), torch.float32)]]
    pairs = [(a, b) for a in meta for b in meta]
    expected = [[(op(a, b).shape, op(a, b).dtype) for a, b in pairs] for op in (torch.add, torch.mul)]
    with _fast_zero_tangents():
        assert torch.equal(nested(x, ts), reference)
        assert [[(op(a, b).shape, op(a, b).dtype) for a, b in pairs] for op in (torch.add, torch.mul)] == expected
        with pytest.raises(RuntimeError):
            torch.add(meta[0], torch.empty(3, dtype=torch.float64, device="meta"))
    assert [torch._C._dispatch_dump(f"aten::{op}.Tensor") for op in ("add", "mul")] == tables


def _meta_outcome(op, a, b, **kwargs):
    try:
        out = op(a, b, **kwargs)
    except (RuntimeError, ValueError) as error:
        return "error", type(error), str(error).splitlines()[0]
    return out.device, tuple(out.shape), out.stride(), out.dtype


def _meta_cases():
    f32, i64 = torch.float32, torch.int64
    meta = lambda *shape, dtype=f32: torch.empty(*shape, dtype=dtype, device="meta")     # noqa: E731
    transposed = meta(4, 3).t()
    cpu_scalar = torch.tensor(2.0)
    return {
        "cpu scalar + meta": (cpu_scalar, meta(3, 4), {}),
        "meta + cpu scalar": (meta(3, 4), cpu_scalar, {}),
        "transposed": (transposed, transposed, {}),
        "transposed + contiguous": (transposed, meta(3, 4), {}),
        "alpha 2": (meta(3), meta(3), {"alpha": 2}),
        "alpha 2.5 on ints": (meta(3, dtype=i64), meta(3, dtype=i64), {"alpha": 2.5}),
        "int alpha on ints": (meta(3, dtype=i64), meta(3, dtype=i64), {"alpha": 2}),
        "int alpha on floats": (meta(3), meta(3), {"alpha": 2}),
        "float alpha on floats": (meta(3), meta(3), {"alpha": 0.5}),
        "float alpha 1.0 on ints": (meta(3, dtype=i64), meta(3, dtype=i64), {"alpha": 1.0}),
        "broadcast": (meta(5, 1), meta(1, 7), {}),
        "broadcast scalar": (meta(5, 7), meta(()), {}),
    }


@pytest.mark.parametrize("op, name", [(op, name) for op in (torch.add, torch.mul) for name, (*_, kwargs) in
                                      _meta_cases().items() if op is torch.add or not kwargs])
def test_fast_zero_tangents_meta_kernels_match_the_reference_in_device_stride_and_errors(op, name):
    """`series._fast_zero_tangents`: the shape-only Meta kernel is taken only where it equals the reference kernel."""
    from tensor_engine.tp.series import _fast_zero_tangents
    a, b, kwargs = _meta_cases()[name]
    expected = _meta_outcome(op, a, b, **kwargs)
    with _fast_zero_tangents():
        assert _meta_outcome(op, a, b, **kwargs) == expected


def test_fast_zero_tangents_mul_by_a_python_scalar_matches_the_reference():
    from tensor_engine.tp.series import _fast_zero_tangents
    a = torch.empty(4, 3, device="meta").t()
    ref = [(out.device, out.stride(), out.dtype) for out in (a * 2.0, 2.0 * a, a + 1.5)]
    with _fast_zero_tangents():
        assert [(out.device, out.stride(), out.dtype) for out in (a * 2.0, 2.0 * a, a + 1.5)] == ref


def test_nested_fast_zero_tangents_keep_the_outer_registration_until_it_exits():
    from tensor_engine.tp.series import _fast_zero_tangents

    def dump():
        return [torch._C._dispatch_dump(f"aten::{op}.Tensor") for op in ("add", "mul")]
    plain = dump()
    with _fast_zero_tangents():
        active = dump()
        assert active != plain
        with _fast_zero_tangents():
            assert dump() == active
        assert dump() == active                 # the inner exit left the outer registration in place
    assert dump() == plain
    with pytest.raises(ZeroDivisionError), _fast_zero_tangents():
        raise ZeroDivisionError
    assert dump() == plain
    with _fast_zero_tangents():
        assert dump() == active                 # usable again after an exception


def test_adam_direction_keeps_the_eps_dominated_limit_with_a_distant_crossover():
    """A coefficient changes where the asymptotic regime starts, not its width order."""
    g = torch.tensor([2.0, -1.0])
    step = adam_direction([g], [Fraction(-1)], (0.9, 0.99), Scalar(1e-12))[0]
    assert max(step) == Fraction(-1)
    assert torch.equal(step[Fraction(-1)], g / 1e-12)


@pytest.mark.parametrize("crossover, reported", [(REACH / 2, False), (2 * REACH, True)])
def test_adam_reports_an_eps_dominated_crossover_beyond_reach(crossover, reported):
    """Adam's damped series holds once sqrt(v) r^-1/2 falls below eps r^0, beyond r = (sqrt(v) / eps)^2."""
    take_unreached()
    g = torch.tensor([crossover ** 0.5, -1.0], dtype=torch.float64)
    adam_direction([g], [Fraction(-1, 2)], (0.9, 0.99), Scalar(1.0))
    assert take_unreached() == (pytest.approx([crossover]) if reported else [])


def test_muon_keeps_damping_that_wins_beyond_reach():
    """A remote crossover is diagnostic: the retained series still has Muon's epsilon-dominated leading order."""
    take_unreached()
    d = x = torch.ones(2, 1, dtype=torch.float64)
    norm = 2.0
    eps = Scalar(norm / (REACH + 1), Fraction(1))
    cores = muon_core(d, x, Fraction(0), Fraction(0), torch.ones(1, dtype=torch.float64), 1, 1, 0, 0, eps)
    assert cores[0][0] == -eps.exp
    assert cores[0][1].abs().item() > 0
    assert take_unreached() == pytest.approx([REACH + 1])


def _damped_error(cores, true_at, ratios):
    """Relative error of the retained series sum_s r^s K_s against the true-scale Newton-Schulz core at each ratio."""
    errors = []
    for r in ratios:
        truth = true_at(r)
        approx = sum(r ** float(shift) * k for shift, k in cores)
        errors.append(float((truth - approx).norm() / truth.norm()))
    return errors


def _assert_series_converges(errors, ratios, gap):
    """The window keeps terms to r^-WINDOW below the leading one, so the truncation error falls like r^-(WINDOW + gap)
    (a dropped cubic term, or a Gram matrix without its scale, falls only like r^-2 gap)."""
    slope = math.log(errors[1] / errors[0]) / math.log(ratios[1] / ratios[0])
    assert slope < -0.9 * float(WINDOW + gap), (errors, slope)


@pytest.mark.parametrize("grow, gap", [((1, 1), Fraction(1, 4)), ((1, 1), Fraction(1, 2)), ((0, 0), Fraction(1, 2)),
                                       ((1, 0), Fraction(1, 2))],
                         ids=["both-quarter", "both-half", "fixed-half", "input-half"])
def test_damped_muon_series_is_newton_schulz_at_true_scale(grow, gap):
    """With epsilon's width exponent above the gradient norm's, the retained series is the Newton-Schulz core at the
    scale of the Gram matrices (each carries r^e_norm, the norm's exponent), not at unit scale."""
    torch.manual_seed(0)
    dt = torch.float64
    d, x = torch.randn(5, 2, dtype=dt), torch.randn(7, 2, dtype=dt)
    coefs = torch.tensor([1.0, 0.5], dtype=dt)
    e_norm = sum_power(sum(grow), zero_mean=False) / 2
    eps = Scalar(20.0, e_norm + gap)
    cores = muon_core(d, x, Fraction(0), Fraction(0), coefs, 3.0, 2.0, grow[0], grow[1], eps)
    a = d.T @ d * (2.0 / 5 if grow[1] else 1.0)
    b = x.T @ x * (3.0 / 7 if grow[0] else 1.0)

    def true_at(r):
        scale = r ** float(e_norm)
        return newton_schulz_core(torch.diag(coefs), a * scale, b * scale, eps.coef * r ** float(eps.exp))

    ratios = (1e4, 1e8)
    _assert_series_converges(_damped_error(cores, true_at, ratios), ratios, gap)


def _damped_hyper(eps, orthogonaliser=Orthogonaliser.NEWTON_SCHULZ):
    transform = SimpleNamespace(momentum_filter=lambda betas: Filter((1.0,)), orthogonaliser=orthogonaliser)
    return SimpleNamespace(transform=transform, betas=(0.0, 0.0), eps=eps, lr=Scalar(0.1, Fraction(0)),
                           mult=Scalar(1.0, Fraction(0)))


def _evaluate(series, r):
    return sum(term.coef * r ** float(e) for e, term in series.terms.items())


@pytest.mark.parametrize("growing", ["out", "in"])
def test_damped_muon_explicit_step_is_orthogonalise_at_true_scale(growing):
    """A weight with one growing side: the epsilon-dominated explicit step, tiled to r times the base particles, is
    ``orthogonalise`` of the true gradient (epsilon at its own width exponent) up to the window's truncation."""
    torch.manual_seed(0)
    dt = torch.float64
    mat = torch.randn(3, 2, dtype=dt) if growing == "out" else torch.randn(2, 3, dtype=dt)
    e = Fraction(1)
    gap = Fraction(1, 2)
    eps = Scalar(2000.0, e + sum_power(1, zero_mean=False) / 2 + gap)
    hyper = _damped_hyper(eps)
    size = {"o": mat.shape[0], "i": mat.shape[1]}
    model = SimpleNamespace(
        graph=SimpleNamespace(params={"weight": SimpleNamespace(out_dims=("o",), in_dims=("i",), group_dims=())}),
        layout=SimpleNamespace(vsize=size.get, grows=lambda dim: dim == ("o" if growing == "out" else "i"),
                               space=lambda dims: (None, float(size[dims[0]]), None)))
    step = ORTHOGONAL.explicit_step(model, "weight", None, Series.of(mat, e), 1, hyper, ORTHOGONAL.new_state())

    errors = []
    ratios = (1000, 8000)
    for r in ratios:
        big = (mat.repeat(r, 1) if growing == "out" else mat.repeat(1, r)) * float(r) ** float(e)
        truth = -0.1 * orthogonalise(big, eps=eps.coef * float(r) ** float(eps.exp))
        truth = truth[:3] if growing == "out" else truth[:, :3]
        errors.append(float((truth - _evaluate(step, r)).norm() / truth.norm()))
    _assert_series_converges(errors, ratios, gap)


@pytest.mark.parametrize("grow", [(1, 1), (0, 0), (1, 0)])
def test_exact_polar_core_is_the_polar_factor_at_true_scale(grow):
    """The exact polar factor's limit core (`polar_core`) at base sizes 3 and 2: one term at -e_norm whatever eps's
    exponent (eps is inert), equal to the polar core of the Gram matrices at their true scale r^e_norm."""
    torch.manual_seed(0)
    dt = torch.float64
    d, x = torch.randn(5, 2, dtype=dt), torch.randn(7, 2, dtype=dt)
    coefs = torch.tensor([1.0, 0.5], dtype=dt)
    e_norm = sum_power(sum(grow), zero_mean=False) / 2
    a = d.T @ d * (2.0 / 5 if grow[1] else 1.0)
    b = x.T @ x * (3.0 / 7 if grow[0] else 1.0)
    for eps in (None, Scalar(20.0, e_norm + Fraction(1, 2))):
        ((shift, core),) = muon_core(d, x, Fraction(0), Fraction(0), coefs, 3.0, 2.0, grow[0], grow[1], eps,
                                     Orthogonaliser.EXACT_POLAR)
        assert shift == -e_norm
        for r in (1e4, 1e8):
            scale = r ** float(e_norm)
            truth = polar_core(torch.diag(coefs), a * scale, b * scale)
            assert torch.allclose(core * r ** float(shift), truth, rtol=1e-9, atol=0), r


@pytest.mark.parametrize("growing", ["out", "in"])
def test_exact_polar_explicit_step_is_polar_at_true_scale(growing):
    """A weight with one growing side (base 3 or 2 particles): the exact polar factor's explicit step, tiled to r times
    the base particles, is -lr P of the true gradient, eps dominating or not."""
    torch.manual_seed(0)
    dt = torch.float64
    mat = torch.randn(3, 2, dtype=dt) if growing == "out" else torch.randn(2, 3, dtype=dt)
    e = Fraction(1)
    eps = Scalar(2000.0, e + sum_power(1, zero_mean=False) / 2 + Fraction(1, 2))
    size = {"o": mat.shape[0], "i": mat.shape[1]}
    model = SimpleNamespace(
        graph=SimpleNamespace(params={"weight": SimpleNamespace(out_dims=("o",), in_dims=("i",), group_dims=())}),
        layout=SimpleNamespace(vsize=size.get, grows=lambda dim: dim == ("o" if growing == "out" else "i"),
                               space=lambda dims: (None, float(size[dims[0]]), None)))
    hyper = _damped_hyper(eps, Orthogonaliser.EXACT_POLAR)
    step = ORTHOGONAL.explicit_step(model, "weight", None, Series.of(mat, e), 1, hyper, ORTHOGONAL.new_state())
    for r in (1000, 8000):
        big = (mat.repeat(r, 1) if growing == "out" else mat.repeat(1, r)) * float(r) ** float(e)
        truth = -0.1 * polar(big)
        truth = truth[:3] if growing == "out" else truth[:, :3]
        assert torch.allclose(_evaluate(step, r), truth, rtol=1e-9, atol=0), r


def test_exact_polar_per_member_is_polar_at_true_scale():
    """Per-member Muon with the exact polar factor on a stack with a growing input: each member's update is P of that
    member's own true gradient."""
    torch.manual_seed(0)
    dt = torch.float64
    members, rows, k, cols = 2, 3, 2, 4
    ds, xs = torch.randn(members * rows, k, dtype=dt), torch.randn(cols, k, dtype=dt)
    coefs = torch.tensor([1.0, 0.5], dtype=dt)
    hyper = _damped_hyper(Scalar(2000.0, sum_power(1, zero_mean=False) / 2 + Fraction(1, 2)),
                          Orthogonaliser.EXACT_POLAR)
    m = SimpleNamespace(members=members, key="w", base_in=float(cols), base_out=1.0, resolution=None, along=None,
                        grow_in=1, grow_out=1)
    updates = ORTHOGONAL.per_member(m, hyper, ds, xs, coefs, Fraction(0), Fraction(0), None, None, frozenset(),
                                    frozenset(), None, None)
    for r in (1000, 8000):
        approx = sum(float(r) ** float(u.exp) * u.d.terms[u.d.lead].coef @ u.k @ u.x.terms[u.x.lead].coef.T
                     for u in updates)
        truth = torch.cat([-0.1 * polar(block @ torch.diag(coefs) @ xs.repeat(r, 1).T)[:, :cols]
                           for block in ds.reshape(members, rows, k)], 0)
        assert torch.allclose(approx, truth, rtol=1e-9, atol=1e-12), r


def test_damped_muon_per_member_is_orthogonalise_at_true_scale():
    """Per-member Muon on a stack with a growing input: each member's damped series is ``orthogonalise`` of that member's
    own true gradient."""
    torch.manual_seed(0)
    dt = torch.float64
    members, rows, k, cols = 2, 3, 2, 4
    ds, xs = torch.randn(members * rows, k, dtype=dt), torch.randn(cols, k, dtype=dt)
    coefs = torch.tensor([1.0, 0.5], dtype=dt)
    gap = Fraction(1, 2)
    eps = Scalar(2000.0, sum_power(1, zero_mean=False) / 2 + gap)
    hyper = _damped_hyper(eps)
    m = SimpleNamespace(members=members, key="w", base_in=float(cols), base_out=1.0, resolution=None, along=None,
                        grow_in=1, grow_out=1)
    updates = ORTHOGONAL.per_member(m, hyper, ds, xs, coefs, Fraction(0), Fraction(0), None, None, frozenset(), frozenset(),
                                     None, None)

    errors = []
    ratios = (1000, 8000)
    for r in ratios:
        approx = sum(float(r) ** float(u.exp) * u.d.terms[u.d.lead].coef @ u.k @ u.x.terms[u.x.lead].coef.T
                     for u in updates)
        damping = eps.coef * float(r) ** float(eps.exp)
        truth = torch.cat([-0.1 * orthogonalise(block @ torch.diag(coefs) @ xs.repeat(r, 1).T, eps=damping)[:, :cols]
                           for block in ds.reshape(members, rows, k)], 0)
        errors.append(float((truth - approx).norm() / truth.norm()))
    _assert_series_converges(errors, ratios, gap)


def _moments(d):
    return {"vv": (d["v"] ** 2).mean().item(), "vx": (d["v"] * d["x"]).mean().item(),
            "zh": (d["z"] * d["h"]).mean().item(), "zu": (d["z"] * d["u"]).mean().item()}


@pytest.mark.slow
def test_unit_scores_retained_gradient_changes_adam_damping_regime():
    """The retained init gradients are below the trained ones: eps sized at them (`solve.size_eps`) damps no step and
    each lowered parameter's first update agrees with the limit, whatever eps's coefficient. Negative control: eps
    re-sized at the trained gradient eps-dominates that step, short by the gap, independently of the coefficient."""
    g = unit(lambda: attention_graph(scale_heads=False), "scores")()
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    trained = {n: replace(rule, eps=ADAM.eps(replace(d.params[n], eps_gradient=None), rule.multiplier))
               for n, rule in rules.items() if rule.eps is not None}
    lowered = [n for n, r in d.params.items() if r.eps_gradient is not None and r.eps_gradient != r.grad]
    assert lowered
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 16, (2, 4), generator=gen)
    targets = torch.randint(0, 16, (2, 4), generator=gen)

    def rows(eps, with_rules):
        result = compare(g, d, with_rules, ADAM, TF_BASE, tokens, targets, 2, base_lr=0.02, base_eps=eps,
                         virtual=16, sample=64)
        return {(r.quantity, r.name, r.step): r for r in result}

    for eps in (1e-12, 1.0):
        own, sized_at_training = rows(eps, rules), rows(eps, rules | trained)
        for name in lowered:
            r = d.params[name]
            key, gap = ("update", name, 1), width_exp(r.grad - r.eps_gradient)
            assert own[key].engine == own[key].tp, key
            degree = ADAM.below_damping_degree(r.param, r.geometry)
            assert sized_at_training[key].tp == sized_at_training[key].engine - degree * gap, key


def test_tp_paths_share_engine_scale_epsilon(monkeypatch):
    from experiments import tp_convergence

    assert inspect.signature(LimitModel).parameters["base_eps"].default == BASE_EPS == 1.0
    assert inspect.signature(finite_trace).parameters["base_eps"].default == BASE_EPS
    seen = []

    class Limit:
        def __init__(self, *args, **kwargs):
            seen.append(("limit", kwargs["base_eps"]))

        def train(self, *args):
            return None

    def finite(*args, **kwargs):
        seen.append(("finite", kwargs["base_eps"]))

    monkeypatch.setattr(tp_convergence, "BASE_EPS", 0.37)
    monkeypatch.setattr(tp_convergence, "LimitModel", Limit)
    monkeypatch.setattr(tp_convergence, "finite_trace", finite)
    monkeypatch.setattr(tp_convergence, "stats_limit", lambda *args: {})
    monkeypatch.setattr(tp_convergence, "stats_finite", lambda *args: {})
    tp_convergence.run("mlp", "adam", [4], 1, 1, 1, 16, 64)
    assert seen == [("limit", 0.37), ("finite", 0.37)]


def test_gaussian_matrix_matches_random_matrices():
    """W and W^T reused in a nonlinear program (Z-hat + Z-dot), non-square: moments match explicit matrices."""
    def finite(seed, n_in=800, n_out=1600):
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(n_out, n_in, generator=g, dtype=torch.float64) / math.sqrt(n_in)
        x = torch.randn(n_in, 1, generator=g, dtype=torch.float64)
        h = w @ x
        u = torch.tanh(h)
        v = w.T @ u
        z = w @ (torch.relu(v) + x)
        return {"x": x, "h": h, "u": u, "v": v, "z": z}

    def limit(seed, c=40000):
        g = torch.Generator().manual_seed(seed)
        m = GaussianMatrix("W", c, 2 * c, 2.0, g)
        x = torch.randn(c, 1, generator=g, dtype=torch.float64)
        h, _ = m.apply(x, {})
        u = torch.tanh(h)
        mixed = {"W": 0, "W~": 0}             # depends on W (both of its flips, provenance.source): mixed parity
        v, _ = m.apply_t(u, mixed)
        z, _ = m.apply(torch.relu(v) + x, mixed)
        return {"x": x, "h": h, "u": u, "v": v, "z": z}

    fin = [_moments(finite(s)) for s in range(48)]
    lim = [_moments(limit(s)) for s in range(48)]
    for k in lim[0]:
        f, l = [m[k] for m in fin], [m[k] for m in lim]      # independent seeds of each side
        band = math.hypot(bands.mean(f, len(lim[0])), bands.mean(l, len(lim[0])))
        assert abs(sum(f) / len(f) - sum(l) / len(l)) < band, (k, sum(f) / len(f), sum(l) / len(l))


def test_gaussian_fill_is_the_basis_span_over_the_particles():
    """Each side's conditioning basis and Z-dot regression basis count against that side's particles; here the
    forward regression (4 controls + 20 transpose leaves over 40 particles) is the fullest."""
    g = torch.Generator().manual_seed(0)
    m = GaussianMatrix("W", 40, 400, 10.0, g)
    m.apply(torch.randn(40, 4, generator=g, dtype=torch.float64), {})
    assert m.fill == 4 / 40
    m.apply_t(torch.randn(400, 20, generator=g, dtype=torch.float64), {})
    assert m.fill == 4 / 40                         # the transpose basis: 20 of 400
    m.apply(torch.randn(40, 1, generator=g, dtype=torch.float64), {})
    assert m.fill == 24 / 40
    t = GaussianMatrix("V", 400, 40, 0.1, g)
    t.apply_t(torch.randn(40, 6, generator=g, dtype=torch.float64), {})
    assert t.fill == 6 / 40                         # the transpose side: 6 of its 40 particles


@pytest.mark.slow
def test_four_adam_steps_of_a_deep_transformer_match_the_executed_network():
    """At a small fill the limit's step-4 residual changes are the executed network's (within the seeds' band). The q / k norm gains' steps are undamped (eps at their r^-1/2 init gradient): that gradient's unknown part,
    read through an LLN sum, climbs r^1/2 a step, so step 4 is decided only with orders kept 3/2 below each lead."""
    g = deep_transformer()
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    tokens, targets = _tf_data()
    ratios = {"depth": 4.0}
    names = ("res_attn", "res_mlp")

    def limit_sq(seed):                                             # its own scope: the run is freed on return
        tr = LimitModel(g, d, rules, ADAM, TF_BASE, {"stream": 1}, ratios, base_lr=0.02, virtual=128, sample=32,
                        seed=seed, window=Fraction(3, 2)).train(tokens, targets, 4)
        assert 0 < tr.fill < 0.1
        return {name: [(tr.values[4][(name, layer)] - tr.values[3][(name, layer)]).value_rms(16) ** 2
                       for layer in range(4)] for name in names}

    def finite_sq(seed):
        f = finite_trace(g, d, rules, ADAM, TF_BASE, {"width": 16.0, **ratios}, tokens, targets, 4,
                         base_depth={"stream": 1}, base_lr=0.02, seed=seed)
        return {name: [rms(f["values"][4][(name, layer)] - f["values"][3][(name, layer)]) ** 2 for layer in range(4)]
                for name in names}
    lims, fins = [limit_sq(s) for s in range(SEEDS)], [finite_sq(s) for s in range(SEEDS)]
    for name in names:
        lim_sq, fin_sq = ([sum(r[name]) for r in runs] for runs in (lims, fins))        # per seed, over the 4 layers
        lim, fin = math.sqrt(sum(lim_sq) / len(lim_sq)), math.sqrt(sum(fin_sq) / len(fin_sq))
        assert abs(fin / lim - 1) < _rms_ratio_band(fin_sq, lim_sq, len(names)), (name, fin, lim)


def test_muon_core_is_newton_schulz_on_the_span():
    torch.manual_seed(0)
    d = torch.randn(2000, 4, dtype=torch.float64) @ torch.randn(4, 4, dtype=torch.float64)
    x = torch.randn(2000, 4, dtype=torch.float64)
    full = orthogonalise((d @ x.T).float(), eps=0.0).double()
    core = d @ newton_schulz_core(torch.eye(4, dtype=torch.float64), d.T @ d, x.T @ x) @ x.T
    assert (full - core).norm() / full.norm() < 5e-3


@pytest.mark.parametrize("opt, lr", [(SGD, 0.5), (ADAM, 0.02)], ids=["sgd", "adam"])
def test_finite_width_converges_to_the_limit(opt, lr):
    """Feature and logit changes after 2 steps at width ratio 64 are the limit's, within the seeds' band."""
    g = mlp(depth=2)
    d = derive_for(g, opt)
    rules = parameterize(d, opt)
    eps = 1e-12
    traces = [LimitModel(g, d, rules, opt, MLP_BASE, base_lr=lr, base_eps=eps, virtual=256, sample=1024, seed=s)
              .train(TOKENS, TARGETS, 2) for s in range(SEEDS)]
    fins = [finite_trace(g, d, rules, opt, MLP_BASE, {"width": 64.0}, TOKENS, TARGETS, 2, base_lr=lr,
                         base_eps=eps, seed=s)
            for s in range(SEEDS)]
    keys = [("h0", 0), ("h1", 0), ("W_out", 0)]
    for key in keys:
        lim_sq = [(t.values[2][key] - t.values[0][key]).value_rms(64) ** 2 for t in traces]
        fin_sq = [rms(f["values"][2][key] - f["values"][0][key]) ** 2 for f in fins]
        lim, fin = math.sqrt(sum(lim_sq) / SEEDS), math.sqrt(sum(fin_sq) / SEEDS)
        assert abs(fin / lim - 1) < _rms_ratio_band(fin_sq, lim_sq, len(keys)), (key, fin, lim)


def _sgd_limit(**kwargs):
    g = mlp(depth=2)
    d = derive_for(g, SGD)
    return g, LimitModel(g, d, parameterize(d, SGD), SGD, MLP_BASE, base_lr=0.5, virtual=32, **kwargs)


def test_default_cotangent_is_the_cross_entropy_gradient_over_the_logits_series():
    """The default seed is the cross-entropy gradient expanded over the logits' series: uniform minus one-hot at order 0
    (the logits vanish there), the softmax JVP along the logits' r^-1/2 fluctuation below it."""
    g, model = _sgd_limit(seed=3)
    name = g.loss_inputs[0].name
    default = model.train(TOKENS, TARGETS, 1)
    logits = default.values[0][(name, 0)]
    assert logits.coef(0) is None and logits.lead == Fraction(-1, 2)
    fluctuation = logits.coef(Fraction(-1, 2))
    zeros = torch.zeros_like(fluctuation)
    seed = (torch.softmax(zeros, -1) - torch.nn.functional.one_hot(TARGETS, 8).to(zeros.dtype)) / TARGETS.numel()
    response = torch.func.jvp(lambda x: torch.softmax(x, -1), (zeros,), (fluctuation,))[1] / TARGETS.numel()
    cotangent = default.grads[0][(name, 0)]
    assert torch.allclose(cotangent.coef(0), seed, rtol=1e-12, atol=0)
    assert torch.allclose(cotangent.coef(Fraction(-1, 2)), response, rtol=1e-12, atol=1e-15)
    key = ("h1", 0)
    explicit = _sgd_limit(seed=3)[1].train(TOKENS, TARGETS, 1, loss_grads={name: seed})
    other = _sgd_limit(seed=3)[1].train(TOKENS, TARGETS, 1, loss_grads={name: torch.ones_like(seed)})
    assert other.movement_rms(key, 0, 1, 8) != pytest.approx(explicit.movement_rms(key, 0, 1, 8), rel=1e-3)


def test_explicit_cotangent_must_match_the_loss_inputs():
    g, model = _sgd_limit()
    name = g.loss_inputs[0].name
    with pytest.raises(ValueError, match="loss gradients name"):
        model.train(TOKENS, TARGETS, 1, loss_grads={})
    with pytest.raises(ValueError, match="has shape"):
        model.train(TOKENS, TARGETS, 1, loss_grads={name: torch.ones(1, dtype=torch.float64)})


def test_movement_rms_validates_its_endpoints():
    g, model = _sgd_limit()
    trace = model.train(TOKENS, TARGETS, 1)
    with pytest.raises(ValueError, match="movement needs"):
        trace.movement_rms(("h1", 0), 1, 0)
    with pytest.raises(ValueError, match="movement needs"):
        trace.movement_rms(("h1", 0), 0, 2)
    with pytest.raises(KeyError, match="not recorded"):
        trace.movement_rms(("missing", 0), 0, 1)


def test_limit_runs_the_executors_network():
    """The limit takes blocks, encodings, masks and inits from the executor: a stream repeated along its own
    depth axis, a position-index input, an unmasked softmax and a random bias all match finite width."""
    g = executor_features(mask="none")
    d = derive_for(g, SGD)
    rules = parameterize(d, SGD)
    tokens, targets = _tf_data()
    base, ratios = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "ctx": 4}, {"depth_outer": 2.0}
    lims = [LimitModel(g, d, rules, SGD, base, {"stream": 1}, ratios, base_lr=0.5, virtual=128, seed=s)
            .train(tokens, targets, 1) for s in range(SEEDS)]
    fins = [finite_trace(g, d, rules, SGD, base, {"width": 64.0, **ratios}, tokens, targets, 1,
                         base_depth={"stream": 1}, base_lr=0.5, seed=s) for s in range(SEEDS)]
    inputs = {t.name for t in g.tensors.values() if t.producer is None}
    assert {k for k in lims[0].values[0] if k[0] not in inputs} == set(fins[0]["values"][0])
    assert ("attn", 1) in fins[0]["values"][0]                         # two blocks: depth_outer = 2
    compared = []
    for t in (0, 1):
        for key in fins[0]["values"][t]:
            lim_sq = [tr.values[t][key].value_rms(64) ** 2 for tr in lims]
            if math.sqrt(sum(lim_sq) / SEEDS) > 0.1:
                compared.append((t, key, [rms(f["values"][t][key]) ** 2 for f in fins], lim_sq))
    for t, key, fin_sq, lim_sq in compared:
        lim, fin = math.sqrt(sum(lim_sq) / SEEDS), math.sqrt(sum(fin_sq) / SEEDS)
        assert abs(fin / lim - 1) < _rms_ratio_band(fin_sq, lim_sq, len(compared)), (t, key, fin, lim)


def test_logits_at_init_are_a_fluctuation():
    """A muP head's logits have LLN limit exactly zero (parity); their CLT fluctuation, a fixed-dimension Gaussian, is
    r^-1/2. By default it is a term of the series; ``fluctuations=False`` is the LLN-only limit, which reports it
    in `Trace.fluctuations` instead."""
    g = mlp(depth=2)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    lln = LimitModel(g, d, rules, ADAM, MLP_BASE, virtual=256, fluctuations=False).train(TOKENS, TARGETS, 0)
    assert lln.values[0][("W_out", 0)].is_zero
    e, c = lln.fluctuations["W_out@0"]
    assert e == Fraction(-1, 2) and 0.3 < c < 0.8
    # a sampled Gaussian: its mean square over seeds is the analytic one; the squares are skewed (~0.9), so the band is
    # the bootstrap-t's at its least 64 seeds
    squares = []
    for seed in range(64):
        series = LimitModel(g, d, rules, ADAM, MLP_BASE, virtual=256, seed=seed).train(TOKENS, TARGETS, 0).values[0][("W_out", 0)]
        assert series.lead == Fraction(-1, 2)
        squares.append(series.rms()[series.lead] ** 2)
    mean = sum(squares) / len(squares)
    low, high = bands.ratio_bootstrap(squares, [1.0] * len(squares), c ** 2)
    assert low <= mean <= high, (mean, c ** 2)


def test_a_dropped_fluctuation_refuses_its_tensor_and_readers_only():
    """A zero-limit output whose input fluctuates at init, through an op with no rule for it (stop_gradient; an add
    whose fluctuating input is not input 0), is refused with its readers; an independent branch is not."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", "h")
    logits = g.linear(h, d_out, "W_out")                     # LLN limit exactly zero, an r^-1/2 fluctuation
    held = g.stop_gradient(logits, "held")
    summed = g.add(g.zero(logits, "nothing"), logits, "summed")
    g.loss(g.add(held, summed, "both"))
    g.loss(g.linear(h, d_out, "W_side"))
    d = derive_for(g, ADAM)
    model = LimitModel(g, d, parameterize(d, ADAM), ADAM, MLP_BASE, virtual=64, fluctuations=False)
    trace = model.train(TOKENS, TARGETS, 0)
    refused = {key[2][0] for key, reads in trace.refused.items() if key[:2] == ("value", 0) and reads}
    assert {"held", "summed", "both"} <= refused
    assert not refused & {"W_out", "W_side", "h"}
    assert "W_out@0" in trace.fluctuations and "held@0" not in trace.fluctuations


def _verdicts(graph, opt, base, base_depth=None, tokens=TOKENS, targets=TARGETS, steps=2, lr=0.02, virtual=64,
              seed=0):
    d = derive_for(graph, opt, init_independent_of=("depth",))
    return compare(graph, d, parameterize(d, opt), opt, base, tokens, targets, steps, base_depth=base_depth,
                   base_lr=lr, virtual=virtual, sample=256, seed=seed)


def _bad(rows):
    return [r for r in rows if r.verdict != "agree" and r.name not in ("x", "tokens")]


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=["sgd", "adam"])
def test_engine_agrees_with_the_limit_on_mlps(opt):
    assert [str(r) for r in _bad(_verdicts(mlp(depth=3, act="tanh"), opt, MLP_BASE))] == []


def test_zero_init_readout_learns_features_from_step_two():
    bad = _bad(_verdicts(mlp_zero_readout(), SGD, MLP_BASE, lr=0.5))
    assert {(r.quantity, r.name, r.step) for r in bad} == {
        ("delta", "W_h1", 1), ("delta", "W_in", 1), ("delta", "h0", 1), ("delta", "h1", 1),
        ("update", "W_h1", 1), ("update", "W_in", 1),
        ("grad", "W_h1", 0), ("grad", "W_in", 0), ("grad", "h0", 0), ("grad", "h1", 0),
    }
    assert all("from step 2" in r.verdict for r in bad if r.step == 1)
    assert all("from step 1" in r.verdict for r in bad if r.step == 0)


def test_rows_read_from_the_transient_orders_name_their_assumption():
    """A "TP smaller" row annotated with the engine's order (`onset.orders`) names what that order states
    (`Orders.stated`, `TRANSIENT_PROPAGATION` first, `TRAINED_ALIGNMENT` cited apart); a run whose rows read none of
    them names nothing."""
    from tensor_engine.onset import TRAINED_ALIGNMENT, TRANSIENT_PROPAGATION, orders

    graph = mlp_zero_readout()
    stated = orders(derive_for(graph, SGD, init_independent_of=("depth",)), SGD).stated
    assert stated[0] == TRANSIENT_PROPAGATION
    rows = _verdicts(graph, SGD, MLP_BASE, lr=0.5)
    annotated = [r for r in rows if r.verdict.startswith("TP smaller") and "engine" in r.verdict]
    note = "; ".join(s.name for s in stated if s.name != TRAINED_ALIGNMENT.name)
    assert annotated and all(r.note == note for r in annotated)
    assert all(TRANSIENT_PROPAGATION.name not in r.note for r in rows if r not in annotated)
    assert all(TRANSIENT_PROPAGATION.name not in r.note for r in _verdicts(mlp(depth=3, act="tanh"), SGD, MLP_BASE))


def _tf_data():
    gen = torch.Generator().manual_seed(0)
    return torch.randint(0, 16, (2, 4), generator=gen), torch.randint(0, 16, (2, 4), generator=gen)


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("opt", [SGD, ADAM], ids=["sgd", "adam"])
def test_step_one_changes_are_never_below_the_limit(opt, layers):
    """`onset.orders` bounds every step-1 change of a transformer from above (it may over-predict a transient deficit,
    e.g. layer 0's scores, docs/research/fuzz_report.md V4; never under-predict it)."""
    from tensor_engine.model_zoo.models import transformer
    from tensor_engine.onset import orders
    from tensor_engine.tp.compare import scalar_exp

    g = transformer(n_layers=layers)
    d = derive_for(g, opt, init_independent_of=("depth",))
    tokens, targets = _tf_data()
    rows = compare(g, d, parameterize(d, opt), opt, {**TF_BASE, "ctx": 4}, tokens, targets, 1,
                   base_lr=0.5 if opt is SGD else 0.02, base_eps=BASE_EPS, virtual=32, sample=128)
    ahead = orders(d, opt)
    step_one = [r for r in rows if r.quantity == "delta" and r.step == 1 and r.tp is not None]
    assert step_one
    assert [r.name for r in step_one if scalar_exp(ahead.at("delta", r.name, 1)) < r.tp] == []


@functools.cache
def _tied_damping():
    return damping(derive_for(deep_transformer(tied=True), ADAM, init_independent_of=("depth",)), ADAM, 1)


def _null_statistics(monkeypatch) -> dict:
    """Spy on the limit's null tests: per (tested sum name, the order its law of large numbers carries), |T| / z of each
    entry (`nulltest.Resolution.resolved`; z read off a copy, so the run's own epoch spending is untouched)."""
    stats = {}
    resolved = Resolution.resolved

    def spy_resolved(self, kind, name, total, second, terms, order=None):
        z = copy.copy(self).level(total.numel())
        stats.setdefault((name, order), []).append(total.abs() / second.sqrt() / z)
        return resolved(self, kind, name, total, second, terms, order)

    monkeypatch.setattr(Resolution, "resolved", spy_resolved)
    return stats


def test_tied_head_logits_are_order_one_at_init(monkeypatch):
    """The transposed embedding acts on a stream holding its own column: a coherent sum, derived from the graph
    (provenance.init_coherence, claims.LINEAR_INIT_COHERENT), so the engine's O(1) init logits agree with the limit
    (before round 2 the engine said n^-1/2, the CLT reading). The qk-norm gains' init gradient has an r^0 per-head Stein
    term through ln_f (findings 2026-10-25); the limit keeps it only in the entries its null test resolves
    (`Tape._split_null`), and a gain's update row has the r^0 order when any of them is. At virtual 128 (256 heads)
    the entries' |T| / z spans 0.51-1.79 over seeds 0-7 (all rows agree at each); the mean over the 8 entries of a
    gain's stronger layer is 1.13-1.44 (seed 0: 1.32 k_norm, 1.30 q_norm), so detection needs no lucky entry: asserted
    as that mean >= 1. `compare` checks the steady update order only: the engine's first step (`damping`, eps sized
    at the gains' smallest reading, `solve.size_eps`) is full in both, as the limit has it, asserted here
    (test_damping's `test_qk_norm_gains_take_the_full_first_step`). The Stein term's tests are the order-0 ones: the
    loss seed expands over the logits' series (`LimitModel.backward`), and an untied vocabulary row's logit E_v . h (v
    not the token, E_v its own source, `LimitModel._slices`) is an r^-1/2 fluctuation, so the gains' gradient also has
    r^-1/2 and r^-1 orders, tested apart."""
    stats = _null_statistics(monkeypatch)
    tokens, targets = _tf_data()
    rows = _verdicts(deep_transformer(tied=True), ADAM, TF_BASE, {"stream": 2}, tokens, targets, steps=1, virtual=128)
    assert _bad(rows) == []
    damped = _tied_damping()
    for gain in ("q_norm", "k_norm"):
        layers = [t for (name, order), ts in stats.items() if name.rsplit("__", 1)[0] == gain and order == 0
                  for t in ts]
        assert len(layers) == 2 and max(float(t.mean()) for t in layers) >= 1, (gain, layers)
        (row,) = [r for r in rows if (r.quantity, r.name, r.step) == ("update", gain, 1)]
        assert row.tp == row.engine == width_exp(damped.update(gain, 1).value) == 0, (row, damped)


def test_unit_scaled_tied_head_is_stable():
    """With unit logits required, the coherent sum gives the head multiplier 1/n (the CLT reading gave n^-1/2 and the
    logits grew like n^1/2). Virtual 128 for the qk-norm gains' Stein term (test above); one seed."""
    tokens, targets = _tf_data()
    assert _bad(_verdicts(unit(lambda: deep_transformer(tied=True), "unembed")(), ADAM, TF_BASE, {"stream": 2}, tokens,
                          targets, steps=1, virtual=128)) == []


def test_shared_qk_scores_are_order_one_at_init():
    tokens, targets = _tf_data()
    base = {**TF_BASE, "ctx": 4}
    bad = _bad(_verdicts(attention_graph(shared_qk=True, scale_heads=False), SGD, base, None, tokens, targets,
                         steps=1, lr=0.5))
    # coherent (shared W_q = W_k): CONTRACT_SELF_DIAGONAL. The scores' gradient at init is a different matter: it sums g . v
    # over the growing value coordinates, independent mean-zero terms at init (a CLT sum, r^-1/2 against the engine's
    # training-scale reading, which aligns them: `gradient_scale`), the engine's init-scale order at step 0
    assert not [r for r in bad if r.name == "scores" and r.quantity != "grad"]
    assert {(r.quantity, r.step, r.verdict) for r in bad if r.name == "scores"} <= {
        ("grad", 0, "TP smaller; engine's order from step 1")}


@pytest.mark.parametrize("rank", ["full", Mono(), "one"], ids=["full", "fixed", "one"])
def test_limit_muon_spectrum_against_the_declared_structure(rank, monkeypatch):
    """At a fixed batch (B P = 4 outer products per step) the hidden matrix orthogonalises its whole momentum history,
    t B P terms (its algebraic rank bound), at every width. Each option's counted rank min(R, fan_in, fan_out) is fixed
    except "full"'s n for the hidden matrix: there `Structure.FLAT` fails (`flat_failures`: the finite gradient's
    participation does not grow with r), and `compare` refuses the derivation (`rank_regime_mismatches`: another rank
    regime than the limit's); the fixed ones compare with no disagreement."""
    opt = MUON if rank == "full" else Chain(Orthogonal(rank=rank), "muon")
    record = record_muon(monkeypatch)
    graph = mlp(depth=2)
    d = derive_for(graph, opt, init_independent_of=("depth",))
    rules = parameterize(d, opt)
    LimitModel(graph, d, rules, opt, MLP_BASE, base_lr=0.02, virtual=64, sample=256).train(TOKENS, TARGETS, 2)
    assert assert_muon_spectra(record, 2)[1] == set()
    hidden = [c for c in record.calls if c.kind == "grown"]
    assert hidden and all(c.terms == c.step * TOKENS.numel() for c in hidden)
    for r in (8, 32):
        for seed in range(3):
            finite.finite_trace(graph, d, rules, opt, MLP_BASE, {"width": float(r)}, TOKENS, TARGETS, 2, base_lr=0.02,
                                seed=seed)
    growing = growing_rank(graph, opt)
    assert bool(growing) == (rank == "full")
    assert set(flat_failures(record, graph, opt)) == {(name, t) for name in growing for t in (1, 2)}
    if growing:
        with pytest.raises(LimitRefusal, match="rank regime mismatch") as refused:
            _verdicts(graph, opt, MLP_BASE)
        assert all(f"{name}: counted rank r^{e};" in str(refused.value) for name, e in growing.items())
    else:
        assert _bad(_verdicts(graph, opt, MLP_BASE)) == []


@pytest.mark.parametrize("seed", range(3))
def test_participation_slope_reads_the_flat_null(seed):
    """`flat_failures`' statistic on flat spectra at its MLP operating shapes (n = 16 r at r = 8, 32): an n x n
    Gaussian (participation ~ n/2, exponent 1), a rank-8 product (t B P at step 2) and an 8 x n Gaussian (exponent 0)
    each read their exponent within 0.1, far inside the 1/2 the check allows."""
    gen = torch.Generator().manual_seed(seed)
    nulls = [(1, lambda n: torch.randn(n, n, generator=gen)),
             (0, lambda n: torch.randn(n, 8, generator=gen) @ torch.randn(8, n, generator=gen)),
             (0, lambda n: torch.randn(8, n, generator=gen))]
    for exponent, draw in nulls:
        slope = log_slope([participation(draw(16 * 8))], [participation(draw(16 * 32))], (8, 32))
        assert abs(slope - exponent) < 0.1, (exponent, slope)


def test_momentum_history_breaks_the_per_direction_polar_premise_from_step_two(monkeypatch):
    """Every first-step Muon gradient of the MLP's limit is polar (`spectrum_status`); from step 2 the momentum history
    over the same batch adds directions below a^-K (findings 2026-10-25), so `orthogonal_saturated_branch`'s
    per-direction premise fails for the hidden (grown) and the one-growing-side (explicit) matrices. Pinned."""
    record = record_muon(monkeypatch)
    graph = mlp(depth=2)
    d = derive_for(graph, MUON, init_independent_of=("depth",))
    LimitModel(graph, d, parameterize(d, MUON), MUON, MLP_BASE, base_lr=0.02, virtual=64, sample=256).train(
        TOKENS, TARGETS, 2)
    assert assert_muon_spectra(record, 2) == {1: set(), 2: {"grown", "explicit"}}


def test_linear_branch_needs_a_diffuse_law_and_overshoots_the_finite_rank_limit():
    """The linear branch is refused where the input law is a frame (one-hot tokens cap the gradient's rank). On a
    derived diffuse law it derives, at a growing counted rank, which the limit's finite-rank (polar) update does not
    realise: `compare` refuses it (`rank_regime_mismatches`). Run anyway, its lr, larger by r^1/2, makes the next
    layer's input grow like r^1/2 at the first step."""
    linear = Chain(Orthogonal(branch="linear"), "muon")
    with pytest.raises(DerivationError, match="'W_h1'.*needs a derived diffuse input law, the graph gives frame"):
        derive_for(mlp(depth=2), linear)
    graph = dense_tanh_mlp()
    d = derive_for(graph, linear, init_independent_of=("depth",))
    x = torch.randn(4, 1, 8, generator=torch.Generator().manual_seed(0))
    tokens, rules = torch.zeros(4, 1, dtype=torch.long), parameterize(d, linear)
    with pytest.raises(LimitRefusal, match="rank regime mismatch") as refused:
        compare(graph, d, rules, linear, MLP_BASE, tokens, TARGETS, 2, base_lr=0.02, virtual=64, sample=256,
                inputs={"x": x})
    growing = growing_rank(graph, linear)
    assert growing and all(f"{name}: counted rank r^{e};" in str(refused.value) for name, e in growing.items())
    trace = LimitModel(graph, d, rules, linear, MLP_BASE, base_lr=0.02, virtual=64, sample=256,
                       training=False).train(tokens, TARGETS, 2, {"x": x})
    assert trace.saturation == "step 1: act h1 (layer 0): input grows like r^1/2"


def test_newton_schulz_core_runs_both_branches_of_a_flat_spectrum():
    """The limit's core iteration (`newton_schulz_core`, the TP code path) maps a flat rank-r spectrum's values r^-1/2
    by the shipped quintic: polar at r << a^(2K) (dense flat cores), and, since it acts per singular direction, a^K
    r^-1/2 (1 + c / r) for a direction of normalised value r^-1/2 up to r = 1e9 (a probe beside a bulk direction)."""
    for r in (16, 256, 1024):
        eye = torch.eye(r, dtype=torch.float64)
        out = newton_schulz_core(eye, eye, eye)
        assert torch.allclose(out, eye * newton_schulz_polynomial(r ** -0.5), atol=1e-12)
        assert LO <= out[0, 0].item() <= HI
    eye = torch.eye(2, dtype=torch.float64)
    for r in (1e7, 1e8, 1e9):
        s = r ** -0.5
        out = newton_schulz_core(torch.diag(torch.tensor([s, math.sqrt(1 - s * s)], dtype=torch.float64)), eye, eye)
        assert out[0, 0].item() == pytest.approx(newton_schulz_polynomial(s), rel=1e-12)
        assert out[0, 0].item() / (GAIN * s) - 1 == pytest.approx(linear_cubic() / r, rel=10 * GAIN ** 2 / r)


def test_standard_parameterization_blows_up():
    """SP with Adam (fan-in init, width-independent lr): after one step the hidden features change like r^1
    and the logits grow, which the limit detects (TP4's instability of SP at a fixed lr)."""
    from tensor_engine import Mono
    g = mlp(depth=2)
    d = derive_for(g, ADAM)
    rules = {k: replace(r, lr=Mono()) for k, r in parameterize(d, ADAM).items()}
    model = LimitModel(g, d, rules, ADAM, MLP_BASE, virtual=64, sample=256)
    model.forward(TOKENS)
    model.backward(TARGETS)
    model.step(1)
    values = model.forward(TOKENS, step=1)
    assert values[("h1", 0)].value.lead == 1                 # features: r^1 instead of O(1)
    with pytest.raises(LogitsGrow, match="grow like r"):
        model.backward(TARGETS)



def test_tied_head_through_a_projection_is_clt_at_init():
    """A tied head reading its embedding only through a square projection and gelu: the init logits are a CLT sum,
    n^-1/2. Both the engine (provenance) and the limit (tp.gaussian) reset x's own-values parity at a Gaussian
    product W x, so the limit's moment is an exact zero and its r^-1/2 fluctuation (a series term) is what is
    compared; the head's free multiplier is applied to it once."""
    from tensor_engine import Mono
    from .tp_models import tied_through_projection
    tokens, targets = _tf_data()
    g = tied_through_projection()
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    assert d.assumptions.init_coherent == () and d.forward["unembed"] == Mono.of(width=Fraction(-1, 2))
    rows = compare(g, d, parameterize(d, ADAM), ADAM, {"vocab": 16, "d_model": 16}, tokens, targets, 2,
                   base_lr=0.02, virtual=64, sample=256)
    assert [str(r) for r in rows if r.verdict != "agree" and r.kind != "convention"] == []
    (logits,) = [r for r in rows if r.name == "unembed" and r.quantity.startswith("forward")]
    assert logits.tp == Fraction(-1, 2)
    lln = compare(g, d, parameterize(d, ADAM), ADAM, {"vocab": 16, "d_model": 16}, tokens, targets, 2,
                  base_lr=0.02, virtual=64, sample=256, fluctuations=False)
    assert [str(r) for r in lln if r.verdict != "agree" and r.kind != "convention"] == []
    (logits,) = [r for r in lln if r.name == "unembed" and r.quantity.startswith("forward")]
    assert logits.quantity == "forward*" and logits.tp == Fraction(-1, 2)      # from `Trace.fluctuations`


def test_a_run_that_leaves_the_bounded_regime_is_reported_not_raised():
    """Standard parameterization with a bounded activation: after one step the features grow like r and the limit
    cannot expand tanh around a growing input. `compare` reports the rows up to that step and one saturation row."""
    from dataclasses import replace

    from tensor_engine import Mono
    g = mlp(depth=2, act="tanh")
    d = derive_for(g, ADAM)
    rules = {k: replace(r, lr=Mono()) for k, r in parameterize(d, ADAM).items()}
    rows = compare(g, d, rules, ADAM, MLP_BASE, TOKENS, TARGETS, 2, base_lr=0.02, virtual=64, sample=256)
    (saturated,) = [r for r in rows if r.quantity == "limit" and r.name == "saturation"]
    assert saturated.step == 1 and saturated.verdict.startswith("LIMIT SATURATES: step 1: act")
    assert all(r.step <= 1 for r in rows if r.quantity != "update")


def test_compare_reports_the_runs_fill():
    """One row carries the compared run's `Trace.fill`, which every step raises."""
    g = mlp(depth=2)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    fills = []
    for steps in (1, 2):
        rows = compare(g, d, rules, ADAM, MLP_BASE, TOKENS, TARGETS, steps, base_lr=0.02, virtual=16, sample=64)
        (row,) = [r for r in rows if r.quantity == "limit" and r.name == "fill"]
        trace = LimitModel(g, d, rules, ADAM, MLP_BASE, base_lr=0.02, virtual=16, sample=64).train(TOKENS, TARGETS, steps)
        assert row.coef == trace.fill
        fills.append(row.coef)
    assert 0 < fills[0] < fills[1]


def test_compare_reports_a_measured_zero_fill():
    """A run without growing matrices still emits its measured zero fill."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    g.loss(g.linear(g.input("x", d_in), d_out, "W"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    rows = compare(g, d, parameterize(d, ADAM), ADAM, {"in": 4, "out": 4}, TOKENS[:2], TARGETS[:2], 0,
                   virtual=8, sample=16, inputs={"x": torch.ones(2, 1, 4)})
    (row,) = [r for r in rows if r.quantity == "limit" and r.name == "fill"]
    assert (row.step, row.coef, row.verdict) == (0, 0.0, "agree")


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=["sgd", "adam"])
def test_update_null_tests_run_on_the_update_sums(opt):
    """``test_updates=True`` tests the update rules' sums (SGD's finite-rank moments, Adam's incremental totals,
    `updates.moment`) like the tape's: more entries are tested, and on an MLP, whose update sums are strong means, the
    engine's verdicts are unchanged."""
    g = mlp(depth=3, act="tanh")
    d = derive_for(g, opt, init_independent_of=("depth",))
    rules = parameterize(d, opt)
    tested = {}
    for flag in (False, True):
        model = LimitModel(g, d, rules, opt, MLP_BASE, base_lr=0.02, virtual=64, sample=256, test_updates=flag)
        model.train(TOKENS, TARGETS, 2)
        tested[flag] = model.resolution.tested
    assert tested[True] > tested[False]
    rows = compare(g, d, rules, opt, MLP_BASE, TOKENS, TARGETS, 2, base_lr=0.02, virtual=64, sample=256,
                   test_updates=True)
    assert [str(r) for r in _bad(rows)] == []


def test_growing_output_fluctuation_matches_finite_width_at_init():
    """Per-head scores over growing heads are each a CLT fluctuation (r^-1/2): the LLN-only reading made them zero (the
    finite scores' RMS is 0.36 at r = 8). W_o's Gaussian part sums over both growing input dims (r^-1 without it).
    Premise: at 32 particles per base unit the particle noise in attn's lower orders leaves it converged (`converged`)
    at r = 8 in every draw (asserted: it is matched there)."""
    tokens = torch.randint(0, 16, (2, 4), generator=torch.Generator().manual_seed(0))
    cmp = limit_vs_finite(attention_growing_heads_and_dim(), SGD,
                          {"vocab": 16, "d_model": 4, "heads": 2, "head_dim": 2}, tokens, tokens.roll(1, 1), 0,
                          ratios=(8, 32), virtual=32, seeds=Sizing(8, 0.16, 20))
    with Family() as family:
        for r in (8, 32):
            assert {"scores", "probs", "attn"} <= {name for _, (name, _) in family.match(cmp, r)}
        assert "W_o" in {name for _, (name, _) in cmp.compared(32)}


def test_unequal_growing_sides_match_finite_width_at_step_one():
    """W_down reads two growing dims and writes one, W_up the reverse (`GrownMatrix.act`'s shifts): the init gradients
    check W^T's Gaussian part; step 1 checks W_down's forward Z-dot, r^((p_in - p_out) / 2) above its Gaussian's
    scale. Without that shift it is a lower order: W_down and h2 then do not converge (W_down 0.37 against the finite
    0.72 at r = 32). lr 5 makes the update part (r^0) dominate the init part (r^-1/2). The transposed Z-dot vanishes
    at init here (W_out is independent of h2) and its later rows do not converge at these widths."""
    cmp = limit_vs_finite(mlp_unequal_sides(), SGD, {"in": 8, "hidden": 8, "a": 2, "b": 2, "out": 8}, TOKENS, TARGETS,
                          1, ratios=(8, 32), virtual=8, lr=5.0, seeds=Sizing(8, 0.39, 36), gradients=True)
    with Family() as family:
        checked = {r: {(step, name) for step, (name, _) in family.match(cmp, r)} for r in (8, 32)}
    assert {(0, "grad h0"), (0, "grad h1")} <= checked[8] and {(1, "W_down"), (1, "h2")} <= checked[32], checked


def _clamped_l2_graph(over_width: bool, clamp: bool = True, zero_init: bool = False) -> Graph:
    """x -> W_in (width) -> l2 clamped at eps = 100 (above its base-width norm) over the width dim (or, competing, over
    the fixed output dim) -> W_out; unclamped: eps = 0."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_in", zero_init=zero_init)
    if over_width:
        h = g.norm(h, "nrm", gain=False, kind="l2", eps=100.0 if clamp else 0.0, clamp=clamp)
    y = g.linear(h, d_out, "W_out")
    if not over_width:
        y = g.norm(y, "nrm", gain=False, kind="l2", eps=100.0 if clamp else 0.0, clamp=clamp)
    g.loss(y, CROSS_ENTROPY)
    return g


def test_clamped_l2_limit_follows_the_unclamped_map_where_its_norm_grows():
    """The norm of the width-dim entries grows like r^1/2, so the clamp at the fixed eps never binds in the limit: it is
    the eps = 0 normaliser's (`F.normalize` over a feature axis), although the clamp binds at the base width."""
    traces = []
    for clamp in (True, False):
        g = _clamped_l2_graph(over_width=True, clamp=clamp)
        d = derive_for(g, SGD)
        model = LimitModel(g, d, parameterize(d, SGD), SGD, MLP_BASE, base_lr=0.5, virtual=32, seed=0)
        traces.append(model.train(TOKENS, TARGETS, 1))
    clamped, plain = traces
    for key in (("nrm", 0), ("W_in", 0), ("W_out", 0)):
        assert plain.movement_rms(key, 0, 1, 8) > 0
        assert clamped.movement_rms(key, 0, 1, 8) == pytest.approx(plain.movement_rms(key, 0, 1, 8), rel=1e-9)
        assert clamped.values[0][key].value_rms(8) == pytest.approx(plain.values[0][key].value_rms(8), rel=1e-9)


@pytest.mark.parametrize(("over_width", "zero_init"), [(False, False), (True, True)])
def test_clamped_l2_limit_matches_the_executed_clamp_where_it_binds(over_width, zero_init):
    """Over the fixed output dim the norm is Theta(1) < eps at both steps. Over the width dim of a zero-initialised
    input the zero input ties the clamp at step 0 (norm and output zero); the step-1 norm grows past eps."""
    g = _clamped_l2_graph(over_width=over_width, zero_init=zero_init)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, MLP_BASE, base_lr=0.5, virtual=32, seed=0)
    trace = model.train(TOKENS, TARGETS, 1)
    assert not trace.grads[0][("W_in", 0)].is_zero
    assert trace.movement_rms(("W_in", 0), 0, 1, 8) > 0
    source = "W_in" if over_width else "W_out"
    ratio = 1e8 if over_width else 8
    bound = []
    for step in (0, 1):
        expected = series_at(trace.values[step][(source, 0)], ratio)
        actual = series_at(trace.values[step][("nrm", 0)], ratio)
        if expected is None:
            assert actual is None
            bound.append(True)
            continue
        factor = ratio / model.layout.virtual if over_width else 1
        norm = (factor * expected.square().sum(-1, keepdim=True)).sqrt()
        bound.append(bool((norm < 100.0).all()))
        torch.testing.assert_close(actual, expected / norm.clamp_min(100.0))
    assert bound == ([True, False] if over_width else [True, True])


def test_trained_clamp_decision_is_refused_where_its_input_samples_means():
    """After a step W_in carries sampled coefficients (`Unknown` noise): the branch decision reading them is refused,
    for the value, the gradient and everything downstream, not at the exact first step."""
    g = _clamped_l2_graph(over_width=True, zero_init=True)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, MLP_BASE, base_lr=0.5, virtual=32, seed=0)
    trace = model.train(TOKENS, TARGETS, 2)
    assert trace.refusals and all("nrm" in message for message in trace.refusals)
    for kind in ("value", "grad"):
        assert trace.refused[(kind, 1, ("nrm", 0))] == frozenset(trace.refusals)
        assert (kind, 0, ("nrm", 0)) not in trace.refused
    assert ("value", 1, ("W_out", 0)) in trace.refused and ("grad", 1, ("W_in", 0)) in trace.refused


@pytest.mark.parametrize("entries", [[1.0, 0.0, 0.0], [3 ** -0.5] * 3], ids=["exact", "rounding"])
def test_clamp_threshold_tie_is_refused_even_off_by_rounding(entries):
    """||x|| == eps (here 1): which branch the executed clamp takes (value continuous, VJP g/eps against the projected
    g/||x||) is decided by rounding of the norm, so the limit refuses it."""
    from tensor_engine.tp.select import TIED
    from tensor_engine.tp.series import l2_clamp_branches

    a = torch.tensor([[entries]], dtype=torch.float64)
    _, _, ties, _ = l2_clamp_branches(Series.of(a), lambda t: t.sum(-1, keepdim=True), 1.0, Scalar(1.0, 0), a)
    assert ties == 1
    graph = Graph()
    graph.norm(graph.input("x", graph.dim("d"), encoding="dense"), "norm", gain=False, kind="l2", eps=1.0, clamp=True)
    _, out, _, tape = norm_on_tape(graph, {"d": 3}, Series.of(a), a.shape)
    assert [m for m in tape.refusals if TIED in m] and out.refused == frozenset(tape.refusals)
    _, _, ties, _ = l2_clamp_branches(Series.of(a * 1.001), lambda t: t.sum(-1, keepdim=True), 1.0, Scalar(1.0, 0), a)
    assert ties == 0


def test_clamped_l2_limit_refuses_a_zero_divisor_and_rejects_a_negative_epsilon():
    from tensor_engine.tp.series import l2_clamp_branches

    zero = torch.zeros(1, 1, 2, dtype=torch.float64)
    graph = Graph()
    graph.norm(graph.input("x", graph.dim("d"), encoding="dense"), "norm", gain=False, kind="l2", eps=0.0, clamp=True)
    _, out, _, tape = norm_on_tape(graph, {"d": 2}, Series.of(zero), zero.shape)
    assert [m for m in tape.refusals if "zero input" in m] and out.refused == frozenset(tape.refusals)
    with pytest.raises(ValueError, match="negative epsilon"):
        l2_clamp_branches(Series.of(zero + 1), lambda a: a.sum(-1, keepdim=True), -1.0, Scalar(1.0, 0), zero)


def test_grouped_radial_sum_counts_the_particles_of_one_group():
    """A grouped norm's statistic sums its group's share of the width: the null tests see V / groups particles."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.norm import radial_share
    from tensor_engine.tp.nulltest import Resolution
    from tensor_engine.tp.tape import Layout, Tape

    graph = Graph()
    width = graph.dim("width", width=1)
    graph.norm(graph.input("x", width, encoding="dense"), "norm", gain=False, kind="rms", eps=1e-3,
               over=Reduction.of(graph, (width,), "norm", ((2,), 3), groups=2))
    op, axes = graph.ops[-1], ("B", "P", width)
    seen = []

    class Spy(Resolution):
        def resolved(self, kind, name, total, second, terms, order=None):
            seen.append(terms)
            return super().resolved(kind, name, total, second, terms, order)
    a = torch.randn(1, 1, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    tape = Tape(Layout(graph, {"width": 4}, 8), resolution=Spy())
    v = Node.leaf(Series.of(a), axes, a.shape, "values")
    gate = Node.leaf(Series.of(torch.tensor(1.3, dtype=torch.float64)), (), (), "gate")
    x = tape.bilinear(torch.mul, v, gate, axes, weighted=1)
    out = tape.smooth(lambda z: of(op).run(op, [z], None, None), [x], [0], axes, odd=True,
                      radial=(lambda z: radial_share(op, z, 1e-3), (2,), (2, 2)))
    tape.backward([(out, Series.of(torch.ones_like(a)))])
    assert seen and set(seen) == {tape.layout.vsize(width) // 2}, seen


def test_grouped_norm_limit_refuses_groups_that_do_not_divide_the_particle_width():
    graph = Graph()
    width = graph.dim("width", width=1)
    graph.norm(graph.input("x", width, encoding="dense"), "norm", gain=False, kind="rms",
               over=Reduction.of(graph, (width, Count(graph.seq)), "norm", ((2, 1), 3), groups=3))
    value = Series.of(torch.zeros(1, 1, 8, dtype=torch.float64))
    with pytest.raises(LimitRefusal, match="3 groups of width.*particle width 8"):
        norm_on_tape(graph, {"width": 4}, value, (1, 1, 8), virtual=2)


@pytest.mark.parametrize("kind", ["l2", "rms", "layer"])
def test_tp_limit_trains_a_norm_over_executed_axes(kind):
    """A norm over the batch and positions (BatchNorm's statistics, or an l2 over them)."""
    g = Graph()
    d_in, n = g.dim("in"), g.dim("hidden", width=1)
    h = g.linear(g.input("x", d_in), n, "W_in")
    over = Reduction.of(g, (Count(Mono.of(batch=1), "batch"), Count(g.seq)), "nrm", ((0, 1), 3))
    g.loss(g.linear(g.norm(h, "nrm", gain=False, kind=kind, over=over), g.dim("out"), "W_out"), CROSS_ENTROPY)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, MLP_BASE, base_lr=0.5, virtual=32, seed=0)
    trace = model.train(TOKENS, TARGETS, 1)

    def error(step, r):
        source, actual = (series_at(trace.values[step][(name, 0)], r) for name in ("W_in", "nrm"))
        return (actual - torch_ops.norm(source, (0, 1), kind=kind)).abs().max().item()
    assert error(0, 32) < 1e-12
    # step 1's input carries r^-1/2: the norm's series is exact down to its window, off by its first dropped order
    lead = trace.values[1][("nrm", 0)].lead
    slopes = [math.log(error(1, 4 * r) / error(1, r), 4) for r in (32, 128, 512)]
    assert all(abs(slope - float(lead - WINDOW - Fraction(1, 2))) < 0.05 for slope in slopes), slopes
    assert trace.movement_rms(("W_in", 0), 0, 1, 32) > 0


@pytest.mark.parametrize("kind", ["l2", "rms", "layer", "clamped"])
@pytest.mark.parametrize("variant", ["batch_positions", "nontrailing", "grouped", "channels_first"])
@pytest.mark.parametrize("zero", [False, True], ids=["dense", "zero_slice"])
def test_norm_limit_executed_axes_and_groups_match_torch_values_and_vjps(kind, variant, zero):
    graph = Graph()
    channel, tail = graph.dim("channel"), graph.dim("tail")
    dims = (channel, tail) if variant == "nontrailing" else (channel,)
    source = graph.input("x", dims, encoding="dense")
    if variant == "batch_positions":
        extents, axes, shape, groups = (Count(Mono.of(batch=1), "batch"), Count(graph.seq)), (0, 1), (3, 4, 6), 1
    elif variant == "nontrailing":
        extents, axes, shape, groups = (channel,), (2,), (2, 3, 6, 2), 1
    else:
        extents, axes, shape, groups = (channel, Count(graph.seq)), (2, 1), (2, 3, 6), 2
        if variant == "channels_first":
            source.layout = ("batch", channel, graph.seq)
            axes, shape = (1, 2), (2, 6, 3)
    over = Reduction.of(graph, extents, "norm", (axes, len(shape)), groups=groups)
    norm_kind, clamp = ("l2", True) if kind == "clamped" else (kind, False)
    gen = torch.Generator().manual_seed(37)
    a = torch.randn(shape, generator=gen, dtype=torch.float64)
    a = a + a.mean(1, keepdim=True)                       # correlated positions
    if zero:        # one whole statistic's slice is zero (a zero input: the norm and its gradient stay finite)
        a[{"batch_positions": (..., 0), "nontrailing": (0, 0, slice(None), 0), "grouped": (0, slice(None), slice(3)),
           "channels_first": (0, slice(3))}[variant]] = 0
    eps = 0.3
    if clamp:       # the median executed norm: some statistics clamp, some do not
        stats = torch_ops.per_group(a, axes, over.split(len(shape)),
                                    lambda g, ds: torch.linalg.vector_norm(g, dim=ds, keepdim=True)).flatten()
        eps = float(stats.quantile(0.5))
        assert bool((stats < eps).any()) and bool((stats > eps).any()) and not bool((stats == eps).any())
    output = graph.norm(source, "norm", over=over, kind=norm_kind, eps=eps, clamp=clamp, constant_gain=1.7)
    if variant == "channels_first":
        output.producer.attrs["channel_axis"] = 1
    elif variant == "batch_positions" and norm_kind == "layer":
        output.producer.attrs["channel_axis"] = 2         # the executed BatchNorm kernel
    weight_shape = (6, 2) if variant == "nontrailing" else (6,)
    weight = torch.randn(weight_shape, generator=gen, dtype=torch.float64)
    x, out, gain, tape = norm_on_tape(graph, {"channel": 6, "tail": 2}, Series.of(a), shape, weight=weight)
    seed = torch.randn(shape, generator=gen, dtype=torch.float64)

    def execute(a, w):
        return 1.7 * torch_ops.norm(a, axes, w, eps=eps, kind=norm_kind, clamp=clamp,
                                    channel_axis=output.producer.attrs.get("channel_axis"),
                                    split=over.split(len(shape)))
    expected, back = torch.func.vjp(execute, a, weight)
    gx, gw = back(seed)
    tape.backward([(out, Series.of(seed))])
    torch.testing.assert_close(series_at(out.value, 16), expected)
    torch.testing.assert_close(series_at(x.cotangent(), 16), gx)
    torch.testing.assert_close(series_at(gain.cotangent(), 16), gw)


@pytest.mark.parametrize("kind", ["rms", "layer", "l2"])
def test_grouped_norm_retained_series_match_executed_values_and_vjps(kind):
    graph = Graph()
    channel = graph.dim("channel", width=1 if kind == "l2" else 0)
    source = graph.input("x", channel, encoding="dense")
    over = Reduction.of(graph, (channel, Count(graph.seq)), "norm", ((2, 1), 3), groups=2)
    eps = 0.0 if kind == "l2" else 0.3
    graph.norm(source, "norm", gain=False, over=over, kind=kind, eps=eps)
    gen = torch.Generator().manual_seed(9)
    a, b, seed = [torch.randn(2, 3, 6, generator=gen, dtype=torch.float64) for _ in range(3)]
    value = Series.of(a) + Series.of(b, Fraction(-1, 3))
    x, out, _, tape = norm_on_tape(graph, {"channel": 6}, value, a.shape)
    tape.backward([(out, Series.of(seed))])
    errors = []
    for ratio in (4096, 32768):
        actual_input = series_at(value, ratio)
        scale = ratio ** -0.5 if kind == "l2" else 1
        expected, back = torch.func.vjp(lambda z: scale * torch_ops.norm(z, (2, 1), eps=eps, kind=kind, split=(2, 2)),
                                        actual_input)
        errors.append(max(float((series_at(out.value, ratio) - expected).abs().max()),
                          float((series_at(x.cotangent(), ratio) - back(seed)[0]).abs().max())) / scale)
    assert errors[1] < errors[0] / 12


def test_batch_position_layer_norm_joint_covariance():
    graph = Graph()
    width = graph.dim("width", width=1)
    source = graph.input("x", width, encoding="dense")
    over = Reduction.of(graph, (Count(Mono.of(batch=1), "batch"), Count(graph.seq)), "norm", ((0, 1), 3))
    graph.norm(source, "norm", gain=False, kind="layer", eps=0.0, over=over)
    gen = torch.Generator().manual_seed(5)
    samples, slots = 4096, 6
    a = torch.randn(2, 3, samples, generator=gen, dtype=torch.float64)
    a += 3 * torch.randn(1, 1, samples, generator=gen, dtype=torch.float64)  # correlated slots, a common mean
    _, out, _, _ = norm_on_tape(graph, {"width": 8}, Series.of(a), a.shape, virtual=512)
    y = series_at(out.value, 16).reshape(slots, samples)
    projection = torch.eye(slots, dtype=torch.float64) - 1 / slots
    expected = slots / (slots - 1) * projection
    # The centred Gaussian direction is uniform on the sphere in the (slots - 1)-dimensional mean-zero subspace.
    fourth = slots ** 2 / ((slots - 1) * (slots + 1)) * (
        projection.diag()[:, None] * projection.diag()[None, :] + 2 * projection.square())
    standard_error = ((fourth - expected.square()) / samples).sqrt()
    assert bool(((y @ y.T / samples - expected).abs() < 5 * standard_error).all())


def test_clamped_l2_slices_with_different_leading_orders_match_f_normalize():
    graph = Graph()
    d = graph.dim("d")
    graph.norm(graph.input("x", d, encoding="dense"), "norm", gain=False, kind="l2", eps=1.0, clamp=True)
    high = torch.zeros(1, 6, 2, dtype=torch.float64)
    high[0, 0, 0] = 2
    base = torch.tensor([[[0., 0.], [0., 0.], [0.25, 0.], [2., 0.], [1., 0.], [0., 0.]]], dtype=torch.float64)
    low = torch.zeros_like(base)
    low[0, 5, 0] = 0.5
    value = Series.of(high, Fraction(1, 2)) + Series.of(base) + Series.of(low, Fraction(-1, 2))
    x, out, _, tape = norm_on_tape(graph, {"d": 2}, value, base.shape)
    seed = torch.tensor([[[0.7, -0.4]]], dtype=torch.float64).expand_as(base)
    tape.backward([(out, Series.of(seed))])
    for ratio in (16, 64):
        expected, back = torch.func.vjp(lambda a: torch.nn.functional.normalize(a, dim=-1, eps=1.0),
                                        series_at(value, ratio))
        torch.testing.assert_close(series_at(out.value, ratio), expected)
        torch.testing.assert_close(series_at(x.cotangent(), ratio), back(seed)[0])


def test_clamped_l2_uses_the_true_growing_sum_for_values_and_vjps():
    graph = Graph()
    d = graph.dim("d", width=1)
    graph.norm(graph.input("x", d, encoding="dense"), "norm", gain=False, kind="l2", eps=1.0, clamp=True)
    a = torch.tensor([[[0.] * 8, [0.5] * 8, [1.] * 8, [1.] * 4 + [0.] * 4]], dtype=torch.float64)
    value = Series.of(a, Fraction(-1, 2))
    x, out, _, tape = norm_on_tape(graph, {"d": 2}, value, a.shape, virtual=4)
    seed = torch.linspace(-0.8, 1.3, a.numel(), dtype=torch.float64).reshape_as(a)
    tape.backward([(out, Series.of(seed))])
    for ratio in (16, 64):
        repeats = ratio // 4
        finite_input = series_at(value, ratio).repeat_interleave(repeats, -1)
        expected, back = torch.func.vjp(lambda z: torch.nn.functional.normalize(z, dim=-1, eps=1.0), finite_input)
        torch.testing.assert_close(series_at(out.value, ratio).repeat_interleave(repeats, -1), expected)
        torch.testing.assert_close(series_at(x.cotangent(), ratio).repeat_interleave(repeats, -1),
                                   back(seed.repeat_interleave(repeats, -1))[0])


@pytest.mark.slow
@pytest.mark.parametrize("opt", [SGD, ADAM, Chain(Orthogonal(rank=Mono()), "muon")], ids=["sgd", "adam", "muon"])
@pytest.mark.parametrize("variant", ["batch_positions", "grouped", "binding"])
def test_executed_and_clamped_norm_training_matches_finite_width(variant, opt):
    graph = Graph()
    width = graph.dim("width", width=1)
    h = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), width, "W_in")
    if variant == "batch_positions":
        over = Reduction.of(graph, (Count(Mono.of(batch=1), "batch"), Count(graph.seq)), "norm", ((0, 1), 3))
    else:
        over = Reduction.of(graph, (width, Count(graph.seq)), "norm", ((2, 1), 3), groups=2)
    if variant != "binding":
        h = graph.norm(h, "norm", kind="layer", eps=1e-5, over=over)
    y = graph.linear(h, graph.dim("out"), "W_out")
    if variant == "binding":
        y = graph.norm(y, "norm", gain=False, kind="l2", eps=10.0, clamp=True)
    graph.loss(y, CROSS_ENTROPY)
    gen = torch.Generator().manual_seed(8)
    inputs = {"x": torch.randn(3, 4, 4, generator=gen)}
    tokens = torch.zeros(3, 4, dtype=torch.long)
    targets = torch.randint(0, 3, (3, 4), generator=gen)
    cmp = limit_vs_finite(graph, opt, {"in": 4, "width": 8, "out": 3}, tokens, targets, 1, inputs=inputs,
                          ratios=(16, 64), virtual=32, gradients=True,
                          seeds=Sizing(16, *{"batch_positions": (0.32, 12), "binding": (0.54, 10), "grouped": (0.11, 12)}[variant]))
    names = {"norm", "W_in", "grad norm", "grad W_in"}
    # its eps bounds a particle statistic's derivatives; the clamp's branch reads untracked particle noise, and its norm
    # is eps-dominated at init (order r^-1)
    stated = {"batch_positions": (FIXED_EPS_PARTICLES,), "grouped": (), "binding": (CLAMP_BRANCH_PARTICLES,)}[variant]
    refusals = ("eps-dominated at init",) if variant == "binding" else ()
    # a statistic over batch and position slots has no vanishing order derived, but the limit keeps its eps, which
    # bounds every derivative (`norm._tail_guard`, `FIXED_EPS_PARTICLES`): the gradient through it is never refused
    assert not [r for r in cmp.refusals if "the gradient through it" in r], cmp.refusals
    with Family() as family:
        for ratio in cmp.ratios:
            checked = {(step, key[0]) for step, key in family.match(cmp, ratio, names, floor=0, stated=stated,
                                                                     refusals=refusals)}
            assert {(0, "norm"), (0, "grad W_in"), (1, "W_in")} <= checked
            # every other row the comparison holds is one the limit left unresolved: its leading term is nonzero but a
            # lower order is not yet small at this ratio (Adam and Muon steps leave the clamped readout below its
            # leading order within the window), not a row missing or exactly zero
            for (step, key), row in cmp.rows.items():
                if key[0] in names and (step, key[0]) not in checked:
                    assert row["lim"][ratio] > 0 and row["fin"][ratio] is not None and not row["ok"][ratio], (step, key)


@pytest.mark.slow
@pytest.mark.parametrize("opt", [ADAM, Chain(Orthogonal(rank=Mono()), "muon")], ids=["adam", "muon"])
def test_a_grouped_norm_gain_tied_across_depth_blocks_matches_finite_width(opt):
    """One learned gain shared by every block's grouped norm, trained by Adam or Muon. Its gradient sums the three
    blocks' (`tie_depth` sums every tied use, with no block count to get wrong). One fault is planted, on grad ln only:
    a tie reading one block's share alone (a third for equal shares), which the band must exclude."""
    graph = Graph()
    d_in, d, d_ff, d_out = graph.dim("in"), graph.dim("d_model", width=1), graph.dim("d_ff", width=1), graph.dim("out")
    h = graph.stream(graph.linear(graph.input("x", d_in, encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    over = Reduction.of(graph, (d, Count(graph.seq)), "ln", ((2, 1), 3), groups=2)
    a = graph.norm(h, "ln", kind="layer", eps=1e-5, over=over)
    h = graph.residual(h, graph.linear(graph.act(graph.linear(a, d_ff, "W_a"), "relu", name="act"), d, "W_b"), "res")
    graph.loss(graph.linear(graph.norm(h, "ln_f", gain=False), d_out, "W_out"), CROSS_ENTROPY)
    graph.tie_depth("ln")
    gen = torch.Generator().manual_seed(8)
    targets = torch.randint(0, 3, (2, 4), generator=gen)
    # ratios (256, 512): the finite-width bias of the tied gain falls like 1/r (Muon's grad ln block 2: 0.098 at 128, 0.048 at 256)
    cmp = limit_vs_finite(graph, opt, {"in": 4, "d_model": 4, "d_ff": 8, "out": 3}, torch.zeros(2, 4, dtype=torch.long),
                          targets, 1, inputs={"x": torch.randn(2, 4, 4, generator=gen)},
                          ratios=(256, 512), virtual=32, seeds=Sizing(256, 0.19, 10, faults=(1 / 3,)), gradients=True,
                          base_depth={"stream": 1}, other={"depth": 3.0})
    with Family() as family:
        for ratio in cmp.ratios:
            checked = {(step, *key) for step, key in family.match(cmp, ratio, {"grad ln"}, floor=0, faults=(1 / 3,))
                       + family.match(cmp, ratio, {"stream"}, floor=0)}
            assert {(1, "stream", 0), (0, "grad ln", 0), (0, "grad ln", 1), (0, "grad ln", 2)} <= checked


def test_a_checkpoints_replay_reads_no_unread_id():
    """The replay allocates fresh nodes, which may take a released node's id: it runs with no unread ids."""
    from tensor_engine.tp.series import Scalar
    from tensor_engine.tp.tape import Layout, Node, Tape
    tape = Tape(Layout(Graph(), {}, 1))
    x = Node.leaf(Series.of(torch.ones(3, dtype=torch.float64)), ("F",), (3,), "x")
    seen = []

    def fn(a):
        if tape.recording:
            seen.append(tape.unread)
        return tape.scale(a, Scalar(2.0))
    y = tape.checkpoint(fn, [x])
    tape.backward([(y, Series.of(torch.ones(3, dtype=torch.float64)))], unread=frozenset({id(x)}))
    assert seen == [frozenset()]



def test_a_keyed_stream_draws_a_shared_parameter_alike_whatever_precedes_it():
    """Common random numbers: a parameter's init is drawn from its own stream at the run's seed, so a model with an
    extra parameter traced before it draws it identically; another seed does not."""
    def graph(extra: bool) -> Graph:
        g = Graph()
        x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
        h = g.act(g.linear(x, n, "W_in"), "tanh")
        if extra:
            h = g.add(h, g.linear(x, n, "E"), "plus")
        g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
        return g

    def draws(extra: bool, seed: int) -> dict:
        g = graph(extra)
        d = derive_for(g, ADAM)
        limit = LimitModel(g, d, parameterize(d, ADAM), ADAM, {"in": 8, "hidden": 16, "out": 8}, seed=seed)
        return {k: v.coef(v.lead) for k, v in limit.param_init.items() if k.startswith(("W_in", "W_out"))}
    plain, extra, other = draws(False, 0), draws(True, 0), draws(False, 1)
    assert plain.keys() == extra.keys() and plain
    assert all(torch.equal(plain[k], extra[k]) for k in plain)
    assert not any(torch.equal(plain[k], other[k]) for k in plain)


def _frozen_embedding(mixer: str) -> tuple[Graph, dict]:
    """A token embedding read by an MLP layer or by a delta-rule mixer (its scan a `Tape.checkpoint`), and its base."""
    g = Graph()
    vocab, classes, d_model = g.dim("vocab"), g.dim("classes"), g.dim("d_model", width=1)
    h = g.act(g.linear(g.input("tokens", vocab), d_model, "embed"), "tanh", name="h")
    if mixer == "mlp":
        g.loss(g.linear(g.linear(h, d_model, "W"), classes, "unembed"), CROSS_ENTROPY)
        return g, {"vocab": 32, "classes": 8, "d_model": 8}
    heads, dk, dv, hv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("hv", width=1)
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads,), "a_proj"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), decay, beta, "o")
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), classes, "unembed"), CROSS_ENTROPY)
    return g, {"vocab": 32, "classes": 8, "d_model": 8, "heads": 2, "dk": 8, "dv": 8, "hv": 16}


@pytest.mark.parametrize("mixer", ["mlp", "delta_rule"])
def test_a_backward_skips_what_only_frozen_parameters_feed_and_changes_nothing(monkeypatch, mixer):
    """A frozen embedding (lr None), with or without a checkpoint (the delta
    rule's scan): the backward does not pull its lookup into the table (`Tape.backward`'s ``unread``: pure maps of
    frozen parameters alone). Against a run where nothing is pure (never skipped): the other pulls, the update, the
    stepped forward, the refusals, the statements and the null tests' accounting (`nulltest.Resolution`) are equal."""
    from tensor_engine.tp.tape import Tape
    g, base = _frozen_embedding(mixer)
    d = derive_for(g, ADAM)
    rules = {name: replace(rule, lr=None) if name == "embed" else rule for name, rule in parameterize(d, ADAM).items()}
    tokens, targets = torch.tensor([[3, 7, 1], [7, 20, 5]]), torch.tensor([[1, 5, 2], [0, 2, 7]])
    pulled, pull, record = [], Tape._pull, Tape.record

    def tracked(self, entry, g):
        pulled.append(entry.out.name)
        return pull(self, entry, g)

    def run():
        pulled.clear()
        limit = LimitModel(g, d, rules, ADAM, base, virtual=16, test_updates=True)     # the step's sums are tested
        limit.forward(tokens)
        limit.backward(targets)
        table = limit.params["embed__0"].cotangent()
        update = limit.step(1)
        stepped = {k: v.value for k, v in limit.forward(tokens, step=1).items()}
        tests = {k: v for k, v in vars(limit.resolution).items() if k != "step"}
        return Counter(pulled), table, update, stepped, list(limit.refusals), list(limit.stated), tests
    monkeypatch.setattr(Tape, "_pull", tracked)
    with monkeypatch.context() as unpruned:      # nothing is pure: no entry is ever skipped
        unpruned.setattr(Tape, "record", lambda self, *args, pure=False, **kwargs: record(self, *args, **kwargs))
        full = run()
    pruned = run()
    assert full[1] is not None and pruned[1] is None
    assert full[0] - pruned[0] == Counter({"embed@0": 2}) and not pruned[0] - full[0]   # the lookup, its multiplier
    assert pruned[2] == full[2] and pruned[4:] == full[4:]
    assert full[6]["tested"] > 0 and pruned[3].keys() == full[3].keys()
    for key, series in pruned[3].items():
        assert series.terms.keys() == full[3][key].terms.keys(), key
        assert all(torch.equal(t.coef, full[3][key].terms[e].coef) for e, t in series.terms.items()), key
