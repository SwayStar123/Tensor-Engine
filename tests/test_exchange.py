"""Exchange certificates (`exchange.certify`): where an exchange midpoint provably trains as every order's maximal
point, its statement is dropped and the coefficients stay; where a step is not declared covariant
(`calculus.Transform.homogeneity`), it stays stated. Executed (validation, not an input): each certified step's weight
trajectory under the order points' rules is the midpoint's moved by the exchange, bit for bit at power-of-two shifts;
the exchanged points' rules trained through `GraphModel` and `EngineOptimizer` give one loss trajectory where the
certificate fires, and part where it is refused (a clip that binds, one eps damping quantities of two grades)."""
import inspect
import itertools
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tensor_engine import Assumptions, Mono, derive_for, parameterize
from tensor_engine import exchange, solve, torch_bridge
from tensor_engine.assumptions import EXCHANGE_EXECUTION_ARITHMETIC, NORM_EPS_DOMINANCE, Decision
from tensor_engine.calculus import (ADAM, MUON, SGD, Chain, Elementwise, Grafted, Identity, Kronecker, MemoryClass,
                                    Orthogonal, executed_transforms)
from tensor_engine.dual import Dual
from tensor_engine.exponents import ONE, Envelope
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.graph import Graph
from tensor_engine.relative import Relative
from tensor_engine.rescaling import Rescalings
from tensor_engine.solve import EXCHANGE_MIDPOINT
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.update_norms import NORMUON_STEP, Balanced, Clipped, PostSecondMoment, SignOrthogonal, UnitRMS
from tensor_engine.validate import _classes, _inputs, _mean_loss, _ratios
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.test_op_order import pair

GRID = ("deep_alpha_half", "deep_normalized_alpha_half")    # the grid's models whose q / k norm gains trade
BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
NORMUON = Chain(NORMUON_STEP)   # one eps added to ||M||_F (gradient grade 1) and to a row moment of O (grade 0)
REFUSED = "U's step is not covariant with its weight by its declared homogeneity"


def qk():
    """One attention block whose W_q and W_k trade along width (head_dim grows)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qk")
    o = g.reshape(g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores"), "probs"),
                           g.linear(a, (heads, head_dim), "W_v"), "attn"), (d,), "merge")
    g.loss(g.linear(g.norm(g.add(h, g.linear(o, d, "W_o"), "res"), "ln_f"), vocab, "unembed"))
    return g


def points(graph, optimizer):
    """The derivation, and its exchange at each order's maximal point."""
    d = derive_for(graph, optimizer)
    (traded,) = d.exchanges
    return d, [exchange.order_point(d, optimizer, Assumptions(), (), None, traded, k) for k in range(traded.orders)]


def losses(d, rules, optimizer, shape, steps=6, scale=1.0, degree=1):
    """The loss before each of ``steps`` steps (lr 0.1 / ``scale`` ** ``degree`` on the loss times ``scale``: for a
    step of that gradient degree, the same unclipped dynamics on gradients ``scale`` times larger; eps 1e-3, decoupled
    weight decay 0.1), in float64."""
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, rules, shape)
        opt = EngineOptimizer(param_groups(model, 0.1 / scale ** degree, optimizer=based(optimizer),
                                           base_weight_decay=0.1))
        out = []
        for step in range(steps):
            torch.manual_seed(100 + step)
            inputs = _inputs(d.graph, shape, 2, 4)
            targets = torch.randint(0, _classes(d.graph, shape), (2, 4))
            opt.zero_grad()
            loss = _mean_loss(d.graph, model(None, inputs=inputs)[0], targets, 2)
            (loss * scale).backward()
            opt.step()
            out.append(loss.item())
        return out
    finally:
        torch.set_default_dtype(dtype)


def gap(a, b) -> float:
    return max(abs(x - y) / abs(x) for x, y in zip(a, b))


# Power-of-two shifts: multiplying by one commutes with every float64 rounding (no under- or overflow here), so where
# every quantity of a covariant step moves by a power of two (s = 4: a Gram's 1/4 root by 16^(1/4) = 2) the moved run
# is the base run times s bit for bit. Even powers of two make the inverse Gram roots' shifts binary too.
SHIFTS = (4.0, 16.0)
GRADIENT_SIZES = tuple(10.0 ** k for k in range(-4, 5, 2))
CONSTANTS = {"lr": 1e-2, "eps": 1e-3, "weight_decay": 0.1, "betas": (0.9, 0.99)}


def based(optimizer):
    """``optimizer`` at the base betas and eps these trajectories run (the rules record them)."""
    return optimizer.with_base(CONSTANTS["betas"], CONSTANTS["eps"])


def trajectory(graph, rules, name, optimizer, ratios, scale):
    """``name``'s weight, and after each step its group takes alone, rendered from ``rules`` at ``ratios`` and
    `CONSTANTS` in float64, on random gradients of each of the `GRADIENT_SIZES` over ``scale``."""
    rule = rules[name]
    generator = torch.Generator().manual_seed(0)
    shape = [3 + i for i in range(len(graph.params[name].shape))]
    init = 0.0 if rule.init_std is None else rule.init_std.value(ratios)
    weight = torch.nn.Parameter(torch.randn(shape, generator=generator, dtype=torch.float64) * init)
    step = EngineOptimizer(torch_bridge.param_groups(
        {name: weight}, rules, ratios, CONSTANTS["lr"], optimizer=based(optimizer), graph=graph,
        base_weight_decay=CONSTANTS["weight_decay"]))
    path = [weight.detach().clone()]
    for size in GRADIENT_SIZES:
        magnitudes = 10.0 ** (6 * torch.rand(shape, generator=generator, dtype=torch.float64) - 3)
        signs = torch.randint(0, 2, shape, generator=generator).to(torch.float64) * 2 - 1
        weight.grad = size * signs * magnitudes / scale
        step.step()
        path.append(weight.detach().clone())
    return path


def executed_pairs(graph, optimizer):
    """Paired trajectories at each order point and shift s (m = s along each moved axis alone)."""
    d, others = points(graph, optimizer)
    rules = parameterize(d, based(optimizer))
    for other in others:
        moved = parameterize(other, based(optimizer))
        for name, m in exchange._moved_scales(d, other).items():
            axes = {a for rule in (rules[name], moved[name]) for f in exchange.COEFFICIENTS
                    if isinstance(v := getattr(rule, f), Mono | Envelope) for a in v.axes}
            for axis, s in itertools.product(m.axes, SHIFTS):
                ratios = {**dict.fromkeys(axes | set(m.axes), 1.0), axis: s ** (1 / float(m.get(axis)))}
                assert m.value(ratios) == s
                base = trajectory(d.graph, rules, name, optimizer, ratios, 1.0)
                scaled = trajectory(d.graph, moved, name, optimizer, ratios, s)
                yield name, s, base, scaled


def executed_gaps(graph, optimizer) -> dict[tuple[str, float], float]:
    """Relative trajectory distances for the negative controls."""
    gaps = {}
    for name, s, base, scaled in executed_pairs(graph, optimizer):
        distance = max(float((s * b - c).norm() / (s * b).norm().clamp_min(torch.finfo(b.dtype).tiny))
                       for b, c in zip(base, scaled))
        gaps[name, s] = max(distance, gaps.get((name, s), 0.0))
    return gaps


def assert_covariant_when_executed(graph, optimizer):
    pairs = list(executed_pairs(graph, optimizer))
    assert pairs
    for name, s, base, scaled in pairs:
        assert all(torch.equal(s * b, c) for b, c in zip(base, scaled)), (name, s)


FIXED = MemoryClass.FIXED
CERTIFIED = {   # graft, relative, unit-RMS and preconditioner compositions the symbolic check certifies
    "graft_sgd_shampoo": Chain(Grafted(Identity(), Kronecker())),
    "graft_shampoo_sgd": Chain(Grafted(Kronecker(), Identity())),
    "graft_sgd_sign_muon": Chain(Grafted(Identity(), SignOrthogonal())),
    "graft_polar_adam": Chain(Grafted(Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR), Elementwise())),
    "graft_adam_lion": Chain(Grafted(Elementwise(), Elementwise(damped=False))),
    "graft_adam_dual": Chain(Grafted(Elementwise(), Dual())),
    "graft_balanced_adam": Chain(Grafted(Balanced(), Elementwise())),
    "graft_relative_adam_muon": Chain(Grafted(Relative(Elementwise(), normalised=False), Orthogonal())),
    "shampoo_every_7": Chain(Kronecker(every=7)),
    "mars_shampoo": Chain(Corrected(Kronecker())),
    "unit_rms_shampoo": Chain(UnitRMS(Kronecker(memory_class=FIXED), by="actual")),
    "unit_rms_sign_muon": Chain(UnitRMS(SignOrthogonal())),
    "trust_shampoo": Chain(Relative(Kronecker(memory_class=FIXED))),
    "relative_shampoo_clamped": Chain(Relative(Kronecker(), normalised=False, floor=0.5, ceiling=1.5)),
    "relative_adam": Chain(Relative(Elementwise(), normalised=False)),
    "relative_muon": Chain(Relative(Orthogonal(), normalised=False)),
    "post_moment_sign_muon": Chain(PostSecondMoment(SignOrthogonal())),
    "dual_solve": Chain(Dual(solve=True)),
    "ademamix_eps_on_squares": Chain(AdEMAMix(Elementwise(power=2))),
}


DECLARED_TRANSFORMS = tuple(t for t in (
    *executed_transforms(), *(o.transform for o in CERTIFIED.values()),
    Dual(kind="rows"), Dual(kind="sign"), UnitRMS(Identity(memory_class=FIXED), by="actual"),
    Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR),
) if t.homogeneity is not None)


@pytest.mark.parametrize("transform", DECLARED_TRANSFORMS, ids=str)
@pytest.mark.parametrize("gradient_scale, weight_scale", [(4.0, 1.0), (1.0, 4.0)])
def test_each_declared_covariance_matches_execution(transform, gradient_scale, weight_scale):
    """Validate each declared transform and composition, scaling gradients/eps and weights independently. Powers of
    two make the scaling bitwise (including the Gram fourth root); eight steps cross cached preconditioner refreshes."""
    h = transform.homogeneity
    generator = torch.Generator().manual_seed(8)
    base_state, scaled_state = {}, {}
    eps = 0.3
    for t in range(1, 9):
        g = torch.randn(4, 6, generator=generator, dtype=torch.float64)
        weight = torch.randn(4, 6, generator=generator, dtype=torch.float64)
        base = transform.execute(g.clone(), base_state, t, (0.8, 0.95), eps, weight=weight.clone())
        scaled = transform.execute(gradient_scale * g, scaled_state, t, (0.8, 0.95),
                                   eps * gradient_scale ** float(h.damped or 0), weight=weight_scale * weight)
        factor = gradient_scale ** float(h.gradient) * weight_scale ** float(h.weight)
        assert torch.equal(scaled, factor * base), (transform, t, gradient_scale, weight_scale)


@pytest.mark.parametrize("side", ["in", "out"])
@pytest.mark.parametrize("iterations", [1, 11])
def test_a_certified_balanced_step_survives_fp16_row_norm_overflow(side, iterations):
    """Finite 40000 entries have fp16 line norm inf; halving them must keep the same unit-RMS step."""
    optimizer = Chain(Balanced(momentum=0, side=side, iterations=iterations))
    assert derive_for(pair("contract"), optimizer).exchange_certificates
    g = torch.full((4, 4), 40000, dtype=torch.float16)
    assert torch.isinf(torch.linalg.vector_norm(g, dim=1)).all()
    step = optimizer.transform.execute(g, {}, 1, (0, 0), 0)
    half = optimizer.transform.execute(g / 2, {}, 1, (0, 0), 0)
    assert step.dtype == g.dtype
    assert torch.equal(step, torch.ones_like(g))
    assert torch.equal(step, half)


def test_balanced_keeps_tiny_nonzero_rows_when_the_threshold_is_zero():
    """A common input scale would erase the tiny row; line norms and their mean also overflow without scaling."""
    g = torch.tensor([[1e308] * 4, [1e308] * 4, [1e-300] * 4], dtype=torch.float64)
    step = Balanced(momentum=0, tau=0, iterations=1).execute(g, {}, 1, (0, 0), 0)
    assert torch.equal(step, torch.ones_like(g))


def test_a_certified_muon_step_survives_fp16_frobenius_norm_overflow():
    """Scaling finite 10000 entries and eps by four must not turn a nonzero degree-zero step into zero."""
    optimizer = Chain(Orthogonal(momentum=0))
    d = derive_for(pair("contract"), optimizer)
    assert d.exchange_certificates
    g = torch.full((4, 4), 10000, dtype=torch.float16)
    assert torch.isfinite(g.norm()) and torch.isinf((4 * g).norm())
    base = optimizer.transform.execute(g, {}, 1, (0, 0), 1)
    scaled = optimizer.transform.execute(4 * g, {}, 1, (0, 0), 4)
    assert base.dtype == scaled.dtype == g.dtype
    assert torch.isfinite(base).all() and base.count_nonzero() == base.numel()
    assert torch.equal(base, scaled)


@pytest.mark.parametrize("norm_is_gradient", [True, False])
def test_a_certified_graft_survives_fp16_frobenius_norm_overflow(norm_is_gradient):
    """Either component's norm can exceed fp16's range while every required output entry remains finite."""
    gradient, sign = Identity(), Elementwise(damped=False)
    optimizer = Chain(Grafted(gradient, sign) if norm_is_gradient else Grafted(sign, gradient))
    d = derive_for(pair("contract"), optimizer)
    assert d.exchange_certificates
    g = torch.full((4, 4), 10000, dtype=torch.float16)
    assert torch.isinf((4 * g).norm())
    base = optimizer.transform.execute(g, {}, 1, (0, 0), 1)
    scaled = optimizer.transform.execute(4 * g, {}, 1, (0, 0), 4)
    assert base.dtype == scaled.dtype == g.dtype
    assert torch.equal(base, g if norm_is_gradient else torch.ones_like(g))
    assert torch.equal(scaled, 4 * base if norm_is_gradient else base)


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON, Chain(Grafted(Identity(), Elementwise(damped=False)))])
def test_exchange_certificates_keep_the_execution_arithmetic_premise(optimizer):
    """Symbolic homogeneity alone establishes no unconditional equality of floating-point trajectories."""
    d = derive_for(pair("contract"), optimizer)
    assert d.exchange_certificates
    assert d.stated.count(EXCHANGE_EXECUTION_ARITHMETIC) == 1
    assert not [s for s in d.stated if s.name == EXCHANGE_MIDPOINT]
    assert [(o.name, o.outcome) for o in d.decided if o.name == EXCHANGE_MIDPOINT] == [(EXCHANGE_MIDPOINT,
                                                                                       Decision.DERIVED)]
    rules = parameterize(d, optimizer)
    for name in ("U", "W"):
        assert rules[name].assumes.count(EXCHANGE_EXECUTION_ARITHMETIC) == 1
    assert EXCHANGE_EXECUTION_ARITHMETIC not in rules["A"].assumes


@pytest.mark.parametrize("normalised", [False, True])
@pytest.mark.parametrize("floor, ceiling", [(0.0, float("inf")), (0.5, 1.5)])
def test_a_certified_relative_step_rescales_weights_across_fp16_square_underflow(normalised, floor, ceiling):
    """RMS(W) stays nonzero and degree one when W^2 underflows, including both initial-relative clamp bounds."""
    inner = Elementwise(memory_class=FIXED if normalised else MemoryClass.SLOW)
    optimizer = Chain(Relative(inner, normalised=normalised, floor=floor, ceiling=ceiling))
    assert derive_for(pair("contract"), optimizer).exchange_certificates
    weight = torch.full((4, 4), 1e-4, dtype=torch.float16)
    assert not weight.square().any() and (4 * weight).square().all()
    base_state, scaled_state = {}, {}
    g = torch.ones_like(weight)
    for t, factor in enumerate((1.0, 0.25, 4.0), 1):
        current = factor * weight
        base = optimizer.transform.execute(g, base_state, t, (0, 0), 0, weight=current)
        scaled = optimizer.transform.execute(g, scaled_state, t, (0, 0), 0, weight=4 * current)
        expected = current.clamp(min=floor * weight, max=ceiling * weight)
        assert base.dtype == weight.dtype and torch.equal(base, expected)
        assert torch.equal(scaled, 4 * base)
        assert torch.equal(scaled_state["weight_rms"], 4 * base_state["weight_rms"])


@pytest.mark.parametrize("graph, optimizer",
                         [(GRAPHS[g], OPTIMIZERS[o]) for g in GRID for o in OPTIMIZERS]
                         + [(qk, o) for o in (ADAM, SGD, MUON)] + [(lambda: pair("contract"), o) for o in CERTIFIED.values()],
                         ids=[f"{g}-{o}" for g in GRID for o in OPTIMIZERS] + [f"qk-{o}" for o in ("adam", "sgd", "muon")]
                         + [f"pair-{o}" for o in CERTIFIED])
def test_a_certified_step_is_covariant_when_executed(graph, optimizer):
    """Validation of the symbolic certificate: the moved parameters' executed steps, alone through `EngineOptimizer`
    with their state, decay and every wrapper, move with their weights as the order points' rules say."""
    assert derive_for(graph(), optimizer).exchange_certificates
    assert_covariant_when_executed(graph(), optimizer)


def test_the_derivation_imports_no_torch():
    """The certificate is symbolic: with torch unimportable, deriving the contraction pair under Adam certifies its
    exchange (it executed trajectories through torch before)."""
    code = "\n".join(["import sys", "sys.modules['torch'] = None", "from tensor_engine import ADAM, derive_for",
                      "from tensor_engine.graph import Graph", inspect.getsource(pair),
                      "d = derive_for(pair('contract'), ADAM)",
                      "print([c.params for c in d.exchange_certificates], 'torch' in sys.modules and sys.modules['torch'])"])
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True,
                         text=True, check=True)
    assert out.stdout.split() == ["[('U',", "'W')]", "None"]


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("graph", GRID)
def test_the_certificate_drops_the_grid_models_statement_and_keeps_their_rules(graph, optimizer, monkeypatch):
    """The q and k norm gains trade exactly and their vector steps are covariant: certified, so not stated; each
    order's maximal point is the midpoint moved by an exact rescaling; the rules are those of the uncertified
    derivation, which states it."""
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer])
    assert not [s for s in d.stated if s.name == EXCHANGE_MIDPOINT]
    (certificate,), (traded,) = d.exchange_certificates, d.exchanges
    assert certificate.params == traded.params and not d.uncertified_exchanges
    for order in range(traded.orders):
        other = exchange.order_point(d, OPTIMIZERS[optimizer], Assumptions(), (), None, traded, order)
        moved = {name: other.params[name].sigma - d.params[name].sigma for name in traded.params}
        assert ONE not in moved.values() and Rescalings.of(d.graph).exact(moved)
    monkeypatch.setattr(exchange, "certify", lambda *args: None)
    uncertified = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer])
    assert [s.name for s in uncertified.stated].count(EXCHANGE_MIDPOINT) == 1
    before, after = parameterize(uncertified, OPTIMIZERS[optimizer]), parameterize(d, OPTIMIZERS[optimizer])
    for name, rule in after.items():
        assert replace(rule, assumes=tuple(s for s in rule.assumes if s != EXCHANGE_EXECUTION_ARITHMETIC)) == before[name]
        expected = (EXCHANGE_EXECUTION_ARITHMETIC,) if name in traded.params else ()
        assert tuple(s for s in rule.assumes if s == EXCHANGE_EXECUTION_ARITHMETIC) == expected


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
def test_certified_points_train_identically_at_two_depths(optimizer):
    """Fourth-power depth ratios make the quarter-power gain shifts binary: identical loss trajectories.
    The check can fire: the order's point with one coefficient of a moved gain left at the
    midpoint's departs."""
    d, others = points(GRAPHS["deep_alpha_half"](), optimizer)
    assert d.exchange_certificates
    rules = parameterize(d, based(optimizer))
    for ratio in (1 / 16, 16):
        shape = Shape(BASE, _ratios("depth", ratio), {"stream": 2})
        mid = losses(d, rules, optimizer, shape)
        for other in others:
            assert mid == losses(other, parameterize(other, based(optimizer)), optimizer, shape)
    other = parameterize(others[0], based(optimizer))
    broken = {**other, "q_norm": replace(other["q_norm"], lr=rules["q_norm"].lr)}
    assert gap(mid, losses(others[0], broken, optimizer, shape)) > 1e-6


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_width_exchange_of_matrices_trains_identically_at_two_widths(optimizer):
    d, others = points(qk(), optimizer)
    assert [c.params for c in d.exchange_certificates] == [("W_k", "W_q")]
    for ratio in (1 / 16, 16):
        shape = Shape({**BASE, "d_model": 32, "head_dim": 16}, _ratios("width", ratio), {})
        mid = losses(d, parameterize(d, based(optimizer)), optimizer, shape)
        for other in others:
            assert mid == losses(other, parameterize(other, based(optimizer)), optimizer, shape)


def test_a_step_whose_eps_damps_two_grades_keeps_the_statement_and_trains_apart():
    """Negative control: NorMuon's one eps damps ||M||_F (grade 1) and its rows' second moment (grade 0), so no eps
    moves with the exchange: the certificate does not fire, the statement stays, and the exchanged points' trajectories
    differ far above roundoff (they agree under Muon, `test_certified_points_train_identically_at_two_depths`)."""
    d, others = points(qk(), NORMUON)
    assert not d.exchange_certificates
    (why,) = d.uncertified_exchanges.values()
    assert list(d.uncertified_exchanges) == [("W_k", "W_q")]
    assert why.endswith("'s step is not covariant with its weight by its declared homogeneity")
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["W_k, W_q"]
    for ratio in (2, 3):
        shape = Shape(BASE, _ratios("width", ratio), {})
        mid = losses(d, parameterize(d, based(NORMUON)), NORMUON, shape)
        assert min(gap(mid, losses(other, parameterize(other, based(NORMUON)), NORMUON, shape)) for other in others) > 1e-6


def test_the_executed_check_can_fire():
    """The executed validation's sensitivity: a clipped step's size stops following its gradient past the threshold,
    while Adam's moves with its weight bit for bit."""
    assert_covariant_when_executed(pair("contract"), ADAM)
    gaps = executed_gaps(pair("contract"), Chain(Clipped(Identity(), d=1)))
    assert {name for name, _ in gaps} == {"U", "W"} and min(gaps.values()) > 1e-2


def test_clipping_inside_a_graft_keeps_the_statement_and_trains_apart():
    """The graft's norm part clips: not declared covariant, and not covariant when executed; the statement stays, and
    the exchanged points train apart."""
    optimizer = Chain(Grafted(Clipped(Identity(), d=1), Elementwise()))
    assert min(executed_gaps(pair("contract"), optimizer).values()) > 1e-2
    d, others = points(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): REFUSED}
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["U, W"]
    shape = Shape({"in": 8, "k": 4, "d": 16}, _ratios("width", 2), {})
    mid = losses(d, parameterize(d, based(optimizer)), optimizer, shape)
    assert min(gap(mid, losses(o, parameterize(o, based(optimizer)), optimizer, shape)) for o in others) > 1e-6


def test_a_clip_beyond_the_sampled_gradients_keeps_the_statement_by_its_declaration():
    """A clip at 1e30 never fires on the sampled gradients, so a sampled execution passes it; its declaration still
    refuses (the step stops following its gradient past it): the statement stays."""
    optimizer = Chain(Clipped(Identity(), d=1e30))
    assert_covariant_when_executed(pair("contract"), optimizer)
    d = derive_for(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): REFUSED}
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["U, W"]


def far_clip():
    return Clipped(Identity(), d=1e8)


POST_MOMENT_CLIP = PostSecondMoment(Clipped(Identity(memory_class=FIXED), d=1e8))   # V holds the clipped steps
NESTED_CLIPS = {    # a clip at 1e8 under a wrapper: beyond the executed check's sampled gradients
    "graft_muon": Chain(Grafted(far_clip(), Orthogonal())),
    "post_moment": Chain(POST_MOMENT_CLIP),
    "graft_post_moment": Chain(Grafted(POST_MOMENT_CLIP, Orthogonal())),
    "graft_adam": Chain(Grafted(far_clip(), Elementwise())),
    "graft_of_graft": Chain(Grafted(Grafted(far_clip(), Elementwise()), Orthogonal())),
    "graft_relative": Chain(Grafted(Relative(Clipped(Identity(memory_class=FIXED), d=1e8), normalised=False),
                                    Elementwise(memory_class=FIXED))),
}


@pytest.mark.parametrize("optimizer", NESTED_CLIPS.values(), ids=NESTED_CLIPS)
def test_a_far_clip_nested_in_a_wrapper_keeps_the_statement_by_its_declaration(optimizer):
    """Regression: a clip anywhere in the step's transform is not covariant through any wrapper over it, where a sampled
    execution never reaches it (a graft's norm part; a post second moment, whose V averages the clipped steps)."""
    assert optimizer.transform.homogeneity is None
    d = derive_for(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): REFUSED}
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["U, W"]


def test_a_far_clip_in_a_grafts_norm_trains_apart_once_it_binds():
    """Executed: with gradients 1e7 times larger (lr 1e7 times smaller) the 1e8 clip binds and the exchanged points
    train apart at width ratio 4, where the move s = 2 keeps float arithmetic exactly covariant; uncertified."""
    optimizer = NESTED_CLIPS["graft_muon"]
    d, others = points(pair("contract"), optimizer)
    assert not d.exchange_certificates
    shape = Shape({"in": 8, "k": 4, "d": 16}, _ratios("width", 4), {})
    mid = losses(d, parameterize(d, based(optimizer)), optimizer, shape, scale=1e7)
    assert max(gap(mid, losses(o, parameterize(o, based(optimizer)), optimizer, shape, scale=1e7)) for o in others) > 1e-3


def test_a_far_clip_under_a_post_second_moment_trains_apart_once_it_binds():
    """Executed: the post second moment's step is of gradient degree 0, so on gradients 1e9 times larger (lr kept) the
    unclipped dynamics are unchanged while the 1e8 clip binds, and the exchanged points train apart (s = 2: exactly
    together at the base); uncertified."""
    optimizer = NESTED_CLIPS["post_moment"]
    d, others = points(pair("contract"), optimizer)
    assert not d.exchange_certificates
    shape = Shape({"in": 8, "k": 4, "d": 16}, _ratios("width", 4), {})
    for scale, apart in ((1.0, False), (1e9, True)):
        mid = losses(d, parameterize(d, based(optimizer)), optimizer, shape, steps=8, scale=scale, degree=0)
        moved = [losses(o, parameterize(o, based(optimizer)), optimizer, shape, steps=8, scale=scale, degree=0)
                 for o in others]
        if apart:
            assert max(gap(mid, path) for path in moved) > 1e-3
        else:
            assert all(mid == path for path in moved)


def test_a_clip_two_levels_under_renormalising_wrappers_is_refused():
    """Not covariant propagates up: a clip under two wrappers that each divide the step's RMS out (so neither forwards
    its clip premise) still refuses."""
    optimizer = Chain(UnitRMS(Relative(Clipped(Identity(memory_class=FIXED), d=1e8)), by="actual"))
    assert optimizer.transform.clip_premise is None and optimizer.transform.inner.clip_premise is None
    d = derive_for(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): REFUSED}


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("wrap", [lambda inner: inner, Corrected,
                                 lambda inner: Grafted(inner, Elementwise()),
                                 lambda inner: Grafted(Elementwise(), inner)],
                         ids=["bare", "corrected", "graft_norm", "graft_direction"])
def test_a_factored_absolute_floor_keeps_the_exchange_statement(wrap, power):
    optimizer = Chain(wrap(Elementwise(moment="factored", power=power)))
    d = derive_for(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): REFUSED}
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["U, W"]
    assert not [o for o in d.decided if o.name == EXCHANGE_MIDPOINT]


def test_a_rescaling_through_a_norm_rests_on_its_eps():
    """`Rescalings.rests_on`: moving the embedding rescales the norms' inputs (exact only while their moment dominates
    eps); the W_q / W_k exchange rescales no norm input."""
    rescalings = Rescalings.of(qk())
    assert NORM_EPS_DOMINANCE in rescalings.rests_on({"embed": Mono.of(width=1)})
    assert rescalings.rests_on({"W_q": Mono.of(width=1), "W_k": Mono.of(width=-1)}) == ()


def test_order_point_fixes_the_named_order():
    """`exchange.order_point` k = 0 is the operand walk's maximal point: the derivation with no exchange fixed."""
    d, (walk, _) = points(qk(), ADAM)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(solve, "_order_choices", lambda *args, **kwargs: solve._Choices())
        unfixed = derive_for(qk(), ADAM)
    assert parameterize(walk, ADAM) == parameterize(unfixed, ADAM)


def test_a_certificate_holds_for_its_optimizer_only():
    """Rendered under another optimizer the certified exchange is stated again: the Adam-certified order points train
    apart under NorMuon (`test_a_step_whose_eps_damps_two_grades_keeps_the_statement_and_trains_apart`)."""
    d, others = points(qk(), ADAM)
    assert d.exchange_certificates
    own, foreign = parameterize(d, based(ADAM)), parameterize(d, based(NORMUON))
    traded = d.exchange_certificates[0]
    assert all(traded.stated not in own[name].assumes for name in traded.params)
    assert all(traded.stated in foreign[name].assumes for name in traded.params)
    shape = Shape(BASE, _ratios("width", 2), {})
    mid = losses(d, foreign, NORMUON, shape)
    assert max(gap(mid, losses(o, parameterize(o, based(NORMUON)), NORMUON, shape)) for o in others) > 1e-6


def test_a_certificate_holds_for_any_optimizer_with_its_update_data():
    """The certificate records the updates it read, not an optimizer object: a separately built descriptor with equal
    update data (another name) does not state the exchange again, and the order points train as the midpoint under it;
    one whose data differ (an undamped step) does."""
    d, others = points(qk(), ADAM)
    traded = d.exchange_certificates[0]
    same = Chain(Elementwise(), "adam_rebuilt")
    assert same is not ADAM and same.name != ADAM.name
    rules = parameterize(d, based(same))
    assert rules == parameterize(d, based(ADAM))
    assert all(traded.stated not in rules[name].assumes for name in traded.params)
    shape = Shape(BASE, _ratios("width", 16), {})
    mid = losses(d, rules, same, shape)
    assert all(mid == losses(o, parameterize(o, based(same)), same, shape) for o in others)
    differing = Chain(Elementwise(damped=False), "undamped")
    assert all(traded.stated in parameterize(d, differing)[name].assumes for name in traded.params)
