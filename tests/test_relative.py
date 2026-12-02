"""Weight-relative steps (`relative.Relative`: LAMB, LARS, Adafactor-style relative step sizes): the executed step is a
multiple of the weight's RMS, and its lr is the stored update's scale over the weight's."""
import dataclasses
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import LAMB, LARS, MultiplierFree, UnitInit, Undetermined, derive_for, parameterize
from tensor_engine.calculus import Chain, Elementwise, Grafted, Identity, Orthogonal, Wrapper, _weight_scale
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.exponents import Mono
from tensor_engine.relative import RELATIVE_WEIGHT_SCALE, Relative, started_matrices
from tensor_engine.update_norms import Clipped, PostSecondMoment, UnitRMS

BETAS = (0.9, 0.99)
ADAM_RELATIVE = Chain(Relative(Elementwise(), normalised=False), "adam_relative")
SGD_RELATIVE = Chain(Relative(Identity(), normalised=False), "sgd_relative")
MUON_RELATIVE = Chain(Relative(Orthogonal(), normalised=False), "muon_relative")


def _rms(x):
    return x.double().pow(2).mean().sqrt().item()


@pytest.mark.parametrize("shape", [(8, 8), (32, 16), (128, 64)])
@pytest.mark.parametrize("transform", [LAMB.transform, LARS.transform], ids=str)
def test_trust_ratio_step_rms_is_the_weight_rms_whatever_the_gradient(transform, shape):
    """||u ||W||_F / ||u||_F||_F = ||W||_F: per unit lr the step's RMS is RMS(W) at every gradient scale, shape and step."""
    gen = torch.Generator().manual_seed(0)
    weight = torch.randn(*shape, generator=gen, dtype=torch.double) * 0.3
    for scale in (1e-4, 1.0, 1e4):
        state = {}
        for t in range(1, 4):
            g = scale * torch.randn(*shape, generator=gen, dtype=torch.double)
            u = transform.execute(g, state, t, BETAS, 1e-12 * scale, weight=weight)
            assert _rms(u) == pytest.approx(_rms(weight), rel=1e-12)


def test_relative_step_size_is_the_inner_step_times_the_weight_rms():
    """Adam with an Adafactor-style relative step size (1804.04235 Algorithm 4, alpha_t = RMS(X) rho_t): Adam's update
    times RMS(W)."""
    gen = torch.Generator().manual_seed(1)
    weight = torch.randn(16, 8, generator=gen, dtype=torch.double) * 0.05
    a, b = {}, {}
    for t in range(1, 4):
        g = torch.randn(16, 8, generator=gen, dtype=torch.double)
        u = ADAM_RELATIVE.transform.execute(g, a, t, BETAS, 1e-8, weight=weight)
        torch.testing.assert_close(u, _rms(weight) * Elementwise().execute(g, b, t, BETAS, 1e-8))


def test_clamp_is_in_units_of_the_first_steps_weight_rms():
    weight = torch.full((4, 6), 2.0, dtype=torch.double)
    transform = Relative(Identity(memory_class="fixed"), floor=0.5, ceiling=3.0)
    state = {}
    g = torch.randn(4, 6, dtype=torch.double)
    assert _rms(transform.execute(g, state, 1, BETAS, 0.0, weight=weight)) == pytest.approx(2.0)
    assert _rms(transform.execute(g, state, 2, BETAS, 0.0, weight=weight / 100)) == pytest.approx(1.0)   # floor 0.5 x 2
    assert _rms(transform.execute(g, state, 3, BETAS, 0.0, weight=weight * 100)) == pytest.approx(6.0)   # ceiling 3 x 2


def test_execution_needs_a_nonzero_weight():
    g = torch.randn(3, 3)
    with pytest.raises(ValueError, match="needs the weight"):
        LAMB.transform.execute(g, {}, 1, BETAS, 1e-8)
    with pytest.raises(UnsupportedMeasurementError, match="zero weight"):
        LAMB.transform.execute(g, {}, 1, BETAS, 1e-8, weight=torch.zeros(3, 3))
    with pytest.raises(ValueError, match="incompatible memory classes"):
        Relative(Elementwise())         # a trust ratio normalises after Adam's filter: its memory must be declared fixed


@pytest.mark.parametrize("optimizer", [LAMB, LARS, ADAM_RELATIVE], ids=lambda o: o.name)
def test_lr_is_the_stored_update_over_the_stored_weight_scale(optimizer):
    """lr = (mu - alpha) - (sigma - alpha) - entry: a degree-0 inner step (trust ratio, Adam) leaves mu - sigma in
    every gauge, whatever the multiplier; decay takes the init reading of claim `weight_decay_equilibrium` whatever the
    radius asked (lr wd = lr^2 at entry 1)."""
    d = derive_for(mlp(zero_bias=False), optimizer)
    assert RELATIVE_WEIGHT_SCALE in d.stated        # the decay override below is stated, not silent
    for gauge in (MultiplierFree(), UnitInit()):
        rules = parameterize(d, optimizer, gauge)
        for name, r in d.params.items():
            assert rules[name].lr == r.mu - r.sigma, (gauge.name, name)
            assert rules[name].weight_decay == rules[name].lr
            assert parameterize(d, optimizer, gauge, decay_radius="init")[name].weight_decay == rules[name].lr
            # the inner damping still tracks the stored gradient it is added to
            assert rules[name].eps == optimizer.transform.inner.eps(gauge.multiplier(r) + r.grad, None, None)
    assert rules["W_h1"].lr == Mono.of(width=Fraction(-1, 2))


def test_a_relative_sgd_step_keeps_sgds_gradient_degree():
    """Unnormalised over SGD the step is lr RMS(W) G: lr = mu - sigma - (alpha + grad), so the multiplier enters."""
    d = derive_for(mlp(zero_bias=False), SGD_RELATIVE)
    r = d.params["W_h1"]
    for gauge in (MultiplierFree(), UnitInit()):
        alpha = gauge.multiplier(r)
        assert parameterize(d, SGD_RELATIVE, gauge)["W_h1"].lr == r.mu - r.sigma - (alpha + r.grad_peak)


@pytest.mark.parametrize("optimizer", [LAMB, LARS, ADAM_RELATIVE, SGD_RELATIVE, MUON_RELATIVE], ids=lambda o: o.name)
def test_relative_decay_is_the_squared_step_to_init_ratio(optimizer):
    """`RELATIVE_WEIGHT_SCALE`: on the graph's axes lr wd = (lr q)^2, q the shipped step entry per unit RMS(W) at its
    sizing gradient, whatever decay_radius asks; the inner step alone follows the radius asked."""
    d = derive_for(mlp(zero_bias=False), optimizer)
    inner = Chain(optimizer.transform.inner, "inner")
    plain = derive_for(mlp(zero_bias=False), inner)
    for gauge in (MultiplierFree(), UnitInit()):
        for radius in ("update", "init"):
            rules = parameterize(d, optimizer, gauge, decay_radius=radius)
            for name, r in d.params.items():
                alpha = gauge.multiplier(r)
                q = optimizer.step_entry(r, alpha, optimizer.step_gradient(r)) - _weight_scale(r, alpha)
                assert rules[name].lr + rules[name].weight_decay == (rules[name].lr + q) * 2, (gauge.name, radius, name)
        held, asked = (parameterize(plain, inner, gauge, decay_radius=radius) for radius in ("update", "init"))
        for name, r in plain.params.items():        # its decay moves with the radius wherever the update is below init
            assert (held[name].weight_decay != asked[name].weight_decay) == (r.mu != r.sigma), (gauge.name, name)


@pytest.mark.parametrize("optimizer", [LAMB, LARS, ADAM_RELATIVE], ids=lambda o: o.name)
def test_a_zero_init_or_a_weight_outgrowing_its_init_is_undetermined(optimizer):
    from tensor_engine.torch_bridge import param_groups

    d = derive_for(mlp(), optimizer)
    rules = parameterize(d, optimizer)
    for name in ("b_in", "b_h1", "b_out"):
        assert isinstance(rules[name].lr, Undetermined) and rules[name].weight_decay == rules[name].lr
        assert "zero init" in rules[name].lr.reason
    assert rules["W_h1"].lr == Mono.of(width=Fraction(-1, 2))
    params = {name: torch.nn.Parameter(torch.zeros(2)) for name in ("b_in",)}
    with pytest.raises(DerivationError, match="b_in: lr is undetermined"):
        param_groups(params, rules, {"width": 1.0}, 1e-2, base_betas=(0.9, 0.99), optimizer=optimizer,
                     graph=d.graph)
    r = d.params["W_h1"]
    assert isinstance(_weight_scale(dataclasses.replace(r, mu=r.sigma + Mono.of(width=Fraction(1, 4))), Mono()),
                      Undetermined)


def _relative_changes(model, opt, inputs, loss):
    """Per stepped (rows, cols) member of a weight-relative group: RMS of its step over lr x RMS of the weight it stepped
    from."""
    ratios = []
    for _ in range(3):
        opt.zero_grad()
        loss(model, inputs).backward()
        before = [[p.detach().clone() for p in group["params"]] for group in opt.param_groups]
        opt.step()
        for group, params0 in zip(opt.param_groups, before):
            for p, p0 in zip(group["params"], params0 if group["transform"].weight_relative else ()):
                members, rows = opt._members(group, p)
                for w0, w1 in zip(p0.reshape(members, rows, -1), p.detach().reshape(members, rows, -1)):
                    ratios.append((_rms(w1 - w0) / (group["lr"] * _rms(w0)), group["name"]))
    return ratios


@pytest.mark.parametrize("case", ["mlp", "transformer"])
def test_derived_trust_ratio_groups_step_by_their_lr_relative_to_each_weight(case):
    """Derive, parameterize, build `EngineOptimizer` groups and train: every member of every group (matrices and vectors)
    moves by exactly lr x RMS(W) per step, at the lr the rule derives (mu - sigma, scaled to this width)."""
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    from tensor_engine.torch_optim import EngineOptimizer

    torch.manual_seed(0)
    if case == "mlp":
        graph = mlp(zero_bias=False)
        d = derive_for(graph, LAMB)
        model = GraphModel(graph, d, parameterize(d, LAMB), Shape({"in": 8, "hidden": 16, "out": 4}, {"width": 2.0}, {}))
        inputs = torch.randint(0, 8, (5,))

        def loss(m, x):
            return m(x)[0][0].square().mean()
    else:
        graph = deep_transformer(modern=True)
        d = derive_for(graph, LAMB, init_independent_of=("depth",))
        base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
        model = GraphModel(graph, d, parameterize(d, LAMB), Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}))
        inputs = torch.randint(0, 32, (4, 16))

        def loss(m, tokens):
            return loss_fn(m(tokens)[0], tokens)
    groups = param_groups(model, 1e-2, 1e-8, optimizer=LAMB, base_betas=(0.9, 0.99))
    for group in groups:
        r = d.params[group["name"].rsplit("__", 1)[0]]
        assert group["lr"] == pytest.approx(1e-2 * (r.mu - r.sigma).value(model.shape.ratios))
    ratios = _relative_changes(model, EngineOptimizer(groups), inputs, loss)
    assert len(ratios) >= 3 * len(groups)
    for ratio, name in ratios:
        assert ratio == pytest.approx(1.0, rel=1e-4), name


@pytest.mark.parametrize("graph", [mlp(), deep_transformer(modern=True)], ids=["mlp", "transformer"])
def test_lamb_on_started_matrices_derives_on_standard_models(graph):
    """`started_matrices`: the trust ratio on matrices with a nonzero init (lr = mu - sigma), the inner Adam on the
    rest, so zero-initialised biases have an lr; the executed groups follow (the ratio's step is lr x RMS(W))."""
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    from tensor_engine.torch_optim import EngineOptimizer

    lamb, inner = started_matrices(LAMB), Chain(LAMB.transform.inner)
    d = derive_for(graph, lamb, init_independent_of=("depth",))
    rules, plain = parameterize(d, lamb), parameterize(derive_for(graph, inner, init_independent_of=("depth",)), inner)
    started = {name for name, p in graph.params.items() if p.is_matrix and not p.zero_init}
    assert started and set(graph.params) - started
    for name, r in d.params.items():
        assert rules[name].lr == (r.mu - r.sigma if name in started else plain[name].lr), name
    if "vocab" in graph.dims:
        base, inputs = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}, torch.randint(0, 32, (4, 16))
        ratios = {"width": 2.0, "depth": 1.0}

        def loss(m, tokens):
            return loss_fn(m(tokens)[0], tokens)
    else:
        base, inputs, ratios = {"in": 8, "hidden": 16, "out": 4}, torch.randint(0, 8, (5,)), {"width": 2.0}

        def loss(m, x):
            return m(x)[0][0].square().mean()
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(base, ratios, {"stream": 2} if "vocab" in graph.dims else {}))
    groups = param_groups(model, 1e-2, 1e-8, optimizer=lamb, base_betas=(0.9, 0.99))
    assert {g["name"].rsplit("__", 1)[0] for g in groups if g["transform"].weight_relative} == started
    ratios = _relative_changes(model, EngineOptimizer(groups), inputs, loss)
    assert {name.rsplit("__", 1)[0] for _, name in ratios} == started
    for ratio, name in ratios:
        assert ratio == pytest.approx(1.0, rel=1e-4), name


ADAM_FIXED = Elementwise(memory_class="fixed")
TRUST = Relative(ADAM_FIXED)
# every `Wrapper` class, each setting that decides what it does to a weight-relative inner, and whether that inner's
# scale survives it over a trust ratio (None: the wrapper refuses the inner)
WRAPPERS = {
    Corrected: ((Corrected, True),),                               # a prefilter of the gradient keeps the step's scale
    AdEMAMix: ((AdEMAMix, None),),                                 # a slow EMA added to an Adam numerator only
    Clipped: ((Clipped, None),),                                   # an absolute threshold on a weight-sized step
    UnitRMS: ((lambda inner: UnitRMS(inner, by="shape"), True),    # a shape constant keeps the scale
              (lambda inner: UnitRMS(inner, by="actual"), False)),  # the measured RMS divides it out
    PostSecondMoment: ((PostSecondMoment, False),),                # its own root second moment divides it out
    Relative: ((Relative, True),                                   # normalised: the inner's scale is replaced by RMS(W)
               (lambda inner: Relative(inner, normalised=False), None)),   # RMS(W) twice
}
CASES = [pytest.param(make, relative, id=f"{cls.__name__}-{k}") for cls, cases in WRAPPERS.items()
         for k, (make, relative) in enumerate(cases)]


def _subclasses(cls):
    return {sub for direct in cls.__subclasses__() for sub in {direct, *_subclasses(direct)}}


def test_every_wrapper_is_covered():
    assert _subclasses(Wrapper) == set(WRAPPERS)


def _rules(transform):
    optimizer = Chain(transform)
    d = derive_for(mlp(zero_bias=False), optimizer)
    return d, parameterize(d, optimizer)


@pytest.mark.parametrize(("make", "relative"), CASES + [
    pytest.param(lambda inner: Grafted(inner, ADAM_FIXED), True, id="Grafted-norm"),     # the norm's scale survives
    pytest.param(lambda inner: Grafted(ADAM_FIXED, inner), False, id="Grafted-direction"),     # replaced by Adam's
])
def test_wrappers_keep_a_weight_relative_step_only_where_its_scale_survives(make, relative):
    """The lr rule of every wrapper around a trust ratio: mu - sigma where the step stays a multiple of RMS(W), Adam's
    mu where the wrapper replaces its scale; the executed step's RMS says the same."""
    if relative is None:
        with pytest.raises(ValueError):
            make(TRUST)
        return
    wrapped = make(TRUST)
    d, rules = _rules(wrapped)
    r = d.params["W_h1"]
    assert wrapped.weight_relative is relative
    assert rules["W_h1"].lr == (r.mu - r.sigma if relative else r.mu)
    gen = torch.Generator().manual_seed(2)
    g = torch.randn(16, 8, generator=gen, dtype=torch.double)
    rms = [_rms(wrapped.execute(g, {}, 1, BETAS, 1e-12, weight=scale * torch.ones(16, 8, dtype=torch.double)))
           for scale in (1.0, 100.0)]
    assert rms[1] / rms[0] == pytest.approx(100.0 if relative else 1.0, rel=1e-9)


@pytest.mark.parametrize(("make", "relative"), CASES)
def test_wrapping_adam_keeps_its_lr_eps_and_structure(make, relative):
    """Over Adam every wrapper keeps every parameter's lr (but a weight-relative one, mu - sigma), eps and update
    structure: what it forwards is the inner's."""
    wrapped = make(ADAM_FIXED)
    d, rules = _rules(wrapped)
    d_adam, adam = _rules(ADAM_FIXED)
    for name, rule in rules.items():
        r = d.params[name]
        assert rule.lr == (r.mu - r.sigma if wrapped.weight_relative else adam[name].lr), name
        assert rule.eps == adam[name].eps and r.structure == d_adam.params[name].structure, name
    assert wrapped.structure == ADAM_FIXED.structure and wrapped.cap == ADAM_FIXED.cap


def test_only_a_gradient_sized_step_reads_the_peak():
    """LARS's normalised step and Shampoo2's (degree -1: largest at the smallest gradient) never read
    `ParamResult.grad_peak`; SGD's linear step does."""
    from tensor_engine.calculus import SGD, SHAMPOO2
    assert all(r.grad_peak is not None for r in derive_for(mlp(), SGD).params.values())
    assert SHAMPOO2.noise_powers(mlp().params["W_h1"], param_geometry(mlp())["W_h1"])[0] < 0
    for optimizer in (LARS, SHAMPOO2):
        assert all(r.grad_peak is None for r in derive_for(mlp(), optimizer).params.values())


@pytest.mark.parametrize("degree, power", [(-1, 1), (-1, 2), (-2, 2), (-1, 3), (-3, 2)])
def test_the_falling_step_cap_is_the_peak_of_a_damped_step_below_the_training_scale(degree, power):
    """`falling_step_cap` against a numerical maximum of x (x^p + k)^((d - 1) / p) over x <= 1 at powers other than the
    executed Shampoo's p = 2, below, at and above k = -d (where the peak sits at the training scale or above it: 1)."""
    from scipy.optimize import minimize_scalar

    from tensor_engine.calculus import falling_step_cap
    for k in (0.01, 0.2, -degree / 2, -degree, 3 * -degree):
        step = lambda t: (10.0 ** t) * ((10.0 ** t) ** power + k) ** ((degree - 1) / power)
        peak = -minimize_scalar(lambda t: -step(t), bounds=(-4.0, 0.0), method="bounded", options={"xatol": 1e-10}).fun
        assert peak / step(0.0) == pytest.approx(falling_step_cap(degree, power, k), rel=1e-6), (k, degree, power)
    with pytest.raises(ValueError, match="falling step cap"):
        falling_step_cap(0, power, 0.1)


@pytest.mark.parametrize("e_left, e_right, rank", [("1/2", "1/2", 1), ("1/2", "1/2", 4), ("1/2", "1/2", 16),
                                                   ("1", "1/2", 1), ("1", "1/2", 4)])
def test_a_step_falling_with_the_gradient_states_its_damping_cap(monkeypatch, e_left, e_right, rank):
    """Shampoo2's matrices (degree -1) and Kronecker(1, 0.5)'s (degree -2) state `step falling with the gradient`, their
    vectors (Adam, degree 0) and SGD (degree 1) do not. On a flat rank-r gradient with eps = c ||G||_F^2 the executed
    first step's peak over the gradient's scale, over its training-scale size, is the stated cap at k = c r ((1 + c r) /
    (2 sqrt(c r)) at degree -1); an undamped negative degree is refused."""
    from scipy.optimize import minimize_scalar

    from tensor_engine.calculus import FALLING_STEP, SGD, Kronecker, falling_step_cap
    graph = mlp()
    optimizer = Chain(Kronecker(e_left, e_right))
    degree, power = optimizer.noise_powers(graph.params["W_h1"], param_geometry(graph)["W_h1"])
    assert (degree, power) == (round(1 - 2 * (Fraction(e_left) + Fraction(e_right))), 2)
    stated = derive_for(graph, optimizer).param_stated
    matrices = {name for name, p in graph.params.items() if p.is_matrix}
    assert {name for name, s in stated.items() if FALLING_STEP in s} == matrices
    assert FALLING_STEP not in derive_for(graph, SGD).stated
    gen = torch.Generator().manual_seed(0)
    left, right = (torch.linalg.qr(torch.randn(n, rank, generator=gen, dtype=torch.float64))[0] for n in (24, 20))
    g, c = left @ right.T / rank ** 0.5, 0.01                                   # ||G||_F = 1, eps = c
    size = lambda x: float(optimizer.transform.execute(x * g, {}, 1, BETAS, c).norm())
    peak = -minimize_scalar(lambda t: -size(10.0 ** t), bounds=(-3.0, 1.0), method="bounded",
                            options={"xatol": 1e-8}).fun
    assert peak / size(1.0) == pytest.approx(falling_step_cap(degree, power, c * rank), rel=1e-6)
    monkeypatch.setattr(Kronecker, "eps", lambda self, g, fi, fo: None)
    with pytest.raises(DerivationError, match="without bound"):
        optimizer.assumptions_for(graph.params["W_h1"], param_geometry(graph)["W_h1"])


@pytest.mark.parametrize("dtype, entry", [(torch.float32, 1e-30), (torch.float32, 1e-40), (torch.float32, 1e30),
                                          (torch.float16, 1e-7), (torch.bfloat16, 1e-30)])
def test_normalised_relative_step_hits_the_weights_rms_at_any_gradient_magnitude(dtype, entry):
    transform = Relative(Identity(memory_class="fixed"))
    weight = torch.full((8, 6), 0.5, dtype=dtype)
    g = torch.full((8, 6), entry, dtype=dtype) * torch.linspace(1, 2, 6).to(dtype)
    step = transform.execute(g, {}, 1, BETAS, 0.0, weight=weight)
    assert step.pow(2).double().mean().sqrt().item() == pytest.approx(0.5, rel=1e-3)
    assert torch.equal(step, transform.execute(g * 2, {}, 1, BETAS, 0.0, weight=weight))
    assert not transform.execute(torch.zeros_like(g), {}, 1, BETAS, 0.0, weight=weight).any()
