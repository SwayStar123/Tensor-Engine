"""What floating point does to the engine's exact-arithmetic results (`onset.cancelled`, `copies.exact_copies`), on the
executed path.

(a) A zero that is a product with an exact zero (the zero-init deadlock) is exact in IEEE arithmetic under every
rounding, summation order and stochastic rounding, while no eps vanishes where it is formed (0/0 = NaN): no
assumption. (b) A zero by cancellation (`onset.cancelled`) is a rounding residue ~u, which a non-gradient-linear update
makes a full-size step (`EXACT_CANCELLATION`). (c) Copies computed from copies stay bitwise identical under copy-alike
arithmetic; a shuffled reduction order, stochastic rounding or (on some CPU kernels) a tile remainder breaks them at ~u
(`EXACT_COPIES`). Stochastic rounding to bf16 and nondeterministic reduction order are emulated on CPU.
"""
import numpy as np
import pytest
import torch

from experiments.precision_emulation import FORMAT_OF
from experiments.exact_arithmetic import (SIZES, U, derived, first_block_step, kernel_case, key_bias_step,
                                          shuffled_matmul, stochastic_round)
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import ADAFACTOR, ADAM, ADAM_MINI, ADEMAMIX, LION, SGD, AdEMAMix, Graph, derive_for, lint, torch_ops
from tensor_engine.compounding import vanishes
from tensor_engine.assumptions import (EXACT_CANCELLATION, EXACT_COPIES, GRADIENT_CUT_PARAMETER, LOSS_INVARIANT_PARAMETER,
                                       NORM_EPS_DOMINANCE, ZERO_PRODUCTS, Decision)
from tensor_engine.calculus import Elementwise, Grafted, Identity, ManifoldStep, Orthogonal, Sphere, transform_named
from tensor_engine.model_zoo.models import gpt, mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.onset import (DegenerateInit, cancelled, block_null, invariant_layers, null_blocks, onset, orders,
                                 untrained)
from tensor_engine.parameterization import Status, parameterize
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.calculus import executed_transforms
from tensor_engine.working_precision import working_dtype
from tensor_engine.dual import Dual
from tensor_engine.grades import Formed
from tensor_engine.unit_ball import UnitBall
from tools.desiderata_scan import MODEL_ZOO
from tests.cached import cache
from tests.test_liveness import FUSED, fused_attention_graph

KINDS = tuple(t.name for t in executed_transforms())
RELATIVE = tuple(k for k in KINDS if transform_named(k).weight_relative)     # no scale to step relative to at 0
SEEDS = (0, 1, 2)
BETAS = (0.9, 0.99)    # each group carries its own (`EngineOptimizer`)


# ----- (a) products with an exact zero ------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_products_with_an_exact_zero_are_exact_under_every_rounding(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(17, 129, generator=g) * 1e30
    zero = torch.zeros(129, 33)
    for dtype in (torch.float32, torch.bfloat16):
        assert ((x.to(dtype) @ zero.to(dtype)) == 0).all()
        assert (shuffled_matmul(x.to(dtype), zero.to(dtype), g) == 0).all()
    assert (stochastic_round(x, 8, g) @ stochastic_round(zero, 8, g) == 0).all()
    assert (stochastic_round(-zero, 8, g) == 0).all()
    assert torch.isnan(torch.tensor(float("inf")) * 0)        # the one way out: a non-finite value


@pytest.mark.parametrize("kind, mode", [(kind, mode) for kind in KINDS for mode in ("fp32", "bf16", "sr")
                                        if kind not in RELATIVE])
def test_zero_init_deadlock_is_not_seeded_by_rounding(kind, mode):
    """`zero_gradient_fixed_point` executed in low precision: y = W2 relu(W1 x), W1 = W2 = 0, weight decay on, the
    shipped `EngineOptimizer`; native fp32 / bf16, or fp32 with gradients and weights stochastically rounded to bf16."""
    dtype = torch.bfloat16 if mode == "bf16" else torch.float32
    g = torch.Generator().manual_seed(7)
    W1 = torch.zeros(6, 5, dtype=dtype, requires_grad=True)
    W2 = torch.zeros(3, 6, dtype=dtype, requires_grad=True)
    optimizer = EngineOptimizer([{"params": [W], "lr": 0.1, "direction": kind, "step": "raw", "weight_decay": 0.01, "betas": BETAS, "eps": 1e-30}
                                 for W in (W1, W2)])
    for _ in range(4):
        x = torch.randn(8, 5, generator=g).to(dtype)
        y = torch_ops.linear(torch.relu(torch_ops.linear(x, W1, 1, 1, factor=0.5)), W2, 1, 1, factor=2.0)
        ((y - 1) ** 2).sum().backward()
        if mode == "sr":
            for W in (W1, W2):
                W.grad = stochastic_round(W.grad, 8, g)
        optimizer.step()
        optimizer.zero_grad()
        if mode == "sr":
            with torch.no_grad():
                for W in (W1, W2):
                    W.copy_(stochastic_round(W, 8, g))
        assert (W1 == 0).all() and (W2 == 0).all()


@pytest.mark.parametrize("kind", RELATIVE)
def test_a_weight_relative_step_refuses_a_zero_init(kind):
    """A step sized by the weight's own scale has none at a zero init: it raises, so there is no deadlock to keep."""
    W = torch.zeros(6, 5, requires_grad=True)
    W.grad = torch.zeros_like(W)
    with pytest.raises(UnsupportedMeasurementError, match="zero weight at its first step has no scale to step relative to"):
        EngineOptimizer([{"params": [W], "lr": 0.1, "direction": kind, "step": "raw", "betas": BETAS,
                         "eps": DEFAULT_EPS}]).step()


def eps_vanishes(transform, dtype, eps) -> bool:
    """Whether ``eps`` rounds away where it is added to some damped quantity of ``transform`` (0 at a zero gradient),
    in the dtype its declaration names for state ``dtype`` (`Transform.damped_quantities`): the step is then 0/0."""
    return any(vanishes(eps, FORMAT_OF[working_dtype(formed, dtype)].min_subnormal)
               for _, formed in transform.damped_quantities or ())


ZERO_INIT_KINDS = [kind for kind in KINDS if kind not in RELATIVE]


@pytest.mark.parametrize("kind", ZERO_INIT_KINDS)
def test_a_vanishing_eps_turns_the_zero_init_deadlock_into_nan(kind):
    """The deadlock's exact zero needs eps > 0 where it is added (`compounding.vanishes`): fp16 states with eps = 1e-8
    <= tiny / 2 give 0/0 = NaN for every direction that adds it to a quantity formed in fp16, not a silent escape; one
    formed in at least float32 (Newton-Schulz's ||M||_F + eps, Shampoo's damped Grams) keeps it, and in bf16, fp32 and
    fp64 states it survives everywhere: the zero stays."""
    assert vanishes(1e-8, FORMAT_OF[torch.float16].min_subnormal) and not vanishes(1e-8, FORMAT_OF[torch.float32].min_subnormal)
    for dtype in FORMAT_OF:
        W = torch.zeros(6, 5, dtype=dtype, requires_grad=True)
        W.grad = torch.zeros_like(W)
        EngineOptimizer([{"params": [W], "lr": 0.1, "direction": kind, "step": "raw", "weight_decay": 0.01, "betas": BETAS, "eps": 1e-8}]).step()
        nan = eps_vanishes(transform_named(kind), dtype, 1e-8)
        assert torch.isnan(W).any().item() == nan, (kind, dtype)
        assert nan or (W == 0).all()


def test_the_vanishing_eps_cases_cover_both_precisions():
    """Some tested direction forms a damped quantity in fp16 (NaN) and some divides only in float32 (zero stays)."""
    damped = [kind for kind in ZERO_INIT_KINDS if transform_named(kind).damping is not None]
    outcomes = {eps_vanishes(transform_named(kind), torch.float16, 1e-8) for kind in damped}
    assert outcomes == {True, False}


@pytest.mark.parametrize("transform", [Dual(kind="spectral"), Grafted(Identity(), Orthogonal()),
                                       Grafted(Orthogonal(), Elementwise())], ids=str)
def test_a_dual_and_a_graft_keep_or_lose_the_deadlock_where_their_damping_is_formed(transform):
    """Beyond the optimizer kinds: a spectral dual step (Newton-Schulz's float32 normalisation) keeps the zero; a graft
    keeps it unless one of its parts damps an fp16 quantity (Adam's sqrt(v)), whose vanished eps gives 0/0."""
    for dtype in FORMAT_OF:
        step = transform.execute(torch.zeros(6, 5, dtype=dtype), {}, 1, BETAS, 1e-8)
        nan = eps_vanishes(transform, dtype, 1e-8)
        assert torch.isnan(step).any().item() == nan, (transform, dtype)
        assert nan or (step == 0).all()


@pytest.mark.parametrize("kind", ["rows", "columns"])
def test_a_dual_line_step_adds_its_eps_in_the_state_dtype(kind):
    """Each line's norm + eps is formed where `Dual.damped_quantities` says (the state's dtype): the fp16 step is the
    fp16-formed one exactly, which differs from the float32-formed one (the check can fire)."""
    transform = Dual(kind=kind)
    assert [formed for _, formed in transform.damped_quantities] == [Formed.STATE]
    g = torch.randn(6, 5, generator=torch.Generator().manual_seed(0)).to(torch.float16) * 1e-2
    ball = UnitBall.of(kind, False)

    def formed_in(dtype):
        x = g.to(dtype)
        return (x * (ball.r(*g.shape) / (x.norm(dim=ball.axis, keepdim=True) + 1e-3))).to(g.dtype)

    step = transform.direction(g, 1e-3)
    assert torch.equal(step, formed_in(torch.float16)) and not torch.equal(step, formed_in(torch.float32))


def test_the_zero_product_condition_is_stated_where_the_deadlock_claim_is_made():
    """Parameters whose first gradient is an exact zero product (the steps before a zero-init's dependents move) state
    `ZERO_PRODUCTS`, and the exact saddle's `DegenerateInit` carries the condition: no attention or live-readout
    parameter does (zoo-wide below). The zero-init parameter itself moves at step 1 and claims nothing."""
    readout = Graph()
    hidden = readout.act(readout.linear(readout.input("x", readout.dim("in")), readout.dim("hidden", width=1), "first"),
                         "relu")
    readout.loss(readout.linear(hidden, readout.dim("out"), "last", zero_init=True))
    assert onset(readout).update == {"first": 2, "last": 1}
    d = derive_for(readout, ADAM)
    assert ZERO_PRODUCTS in d.stated
    assert ZERO_PRODUCTS in d.param_stated["first"] and ZERO_PRODUCTS not in d.param_stated["last"]
    for graph in (_attention(rotated=False), _attention(rotated=True)):
        d = derive_for(graph, ADAM)
        assert ZERO_PRODUCTS not in d.stated and not any(ZERO_PRODUCTS in s for s in d.param_stated.values())
    saddle = Graph()
    hidden = saddle.act(saddle.linear(saddle.input("x", saddle.dim("in")), saddle.dim("hidden", width=1), "W1",
                                      zero_init=True), "relu")
    saddle.loss(saddle.linear(hidden, saddle.dim("out"), "W2", zero_init=True))
    with pytest.raises(DegenerateInit, match=r"only while values are finite and eps does not vanish in the state dtype "
                                             r"\(exact zero products\)"):
        derive_for(saddle, ADAM)


def _shifted(act: str, offsets: tuple[float, ...], zero_init: bool = True) -> Graph:
    """phi(first(embed(x)) + c_1 + c_2 ...) read by ``last``, ``first`` zero at init."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("hidden", width=1)
    x = g.linear(g.linear(g.input("x", vocab), n, "embed"), n, "first", zero_init=zero_init)
    for i, c in enumerate(offsets):
        x = g.offset(x, f"off{i}", value=c)
    g.loss(g.linear(g.act(x, act, "h"), vocab, "last"))
    return g


# phi'(c) = 0: a flat piece, a breakpoint torch differentiates as 0 (hardsigmoid's +-3, relu6's 6, hardswish's -3,
# relu's 0), offsets summing to exactly 0 (or adding 0, -0), a numpy scalar, a plain zero matrix (no offset)
FLAT = [("relu", (-1.0,)), ("hardsigmoid", (5.0,)), ("hardsigmoid", (-5.0,)), ("relu6", (7.0,)), ("hardswish", (-4.0,)),
        ("hardsigmoid", (3.0,)), ("hardsigmoid", (-3.0,)), ("relu6", (6.0,)), ("hardswish", (-3.0,)),
        ("relu", (-2.0, 1.0)), ("relu", (-1.0, 1.0)), ("relu", (0.0,)), ("relu", (-0.0,)),
        ("hardsigmoid", (np.float32(4.0),)), ("relu6", ())]
# phi'(c) != 0: a live piece, a breakpoint torch differentiates as nonzero, a smooth activation
LIVE = [("relu", (1.0,)), ("relu", (-1.0, 2.0)), ("hardsigmoid", (2.0,)), ("hardsigmoid", (-2.0,)),
        ("hardswish", (3.0,)), ("relu6", (5.0,)), *((fn, (c,)) for fn in ("gelu", "silu") for c in (-1.0, 0.5, 40.0))]
# phi'(c) != 0 exactly, 0 as executed in some dtype: c rounding onto relu's kink, a smooth derivative underflowing
FLOAT_ZERO = [("relu", (1e-50,)), ("gelu", (-40.0,)), ("silu", (-40.0,))]


@pytest.mark.parametrize("act,offsets", FLAT)
def test_a_constant_in_an_activations_flat_piece_is_an_exact_saddle(act, offsets):
    """A zero matrix plus c into phi with phi'(c) = 0 leaves every gradient upstream exactly 0 at every step."""
    g = _shifted(act, offsets)
    assert {"embed", "first"} <= set(onset(g, strict=False).never)
    with pytest.raises(DegenerateInit):
        derive_for(g, ADAM)


@pytest.mark.parametrize("act,offsets", LIVE + FLOAT_ZERO)
def test_a_constant_on_an_activations_live_piece_keeps_the_path_live(act, offsets):
    """Negative control: phi'(c) != 0 exactly leaves first moving from step 1, embed from step 2."""
    g = _shifted(act, offsets)
    assert onset(g).update == {"embed": 2, "first": 1, "last": 1}
    derive_for(g, ADAM)


def _executed_moving(act: str, offsets, dtype, steps: int = 2) -> list[set[str]]:
    """Per step, the parameters with a nonzero gradient through `GraphModel` in ``dtype`` (``first`` zeroed in its
    nonzero-init twin, which derives; plain SGD steps between)."""
    twin = _shifted(act, offsets, zero_init=False)
    d = derive_for(twin, ADAM)
    torch.manual_seed(0)
    model = GraphModel(twin, d, parameterize(d, ADAM), Shape({"vocab": 16, "hidden": 32}, {"width": 1}, {})).to(dtype)
    params = {name.split(".")[-1].split("__")[0]: p for name, p in model.named_parameters()}
    with torch.no_grad():
        params["first"].zero_()
    tokens, targets = torch.randint(0, 16, (4, 8)), torch.randint(0, 16, (4, 8))
    out = []
    for _ in range(steps):
        model.zero_grad()
        torch.nn.functional.cross_entropy(model(tokens)[0][0].float().reshape(-1, 16), targets.reshape(-1)).backward()
        out.append({name for name, p in params.items() if bool((p.grad != 0).any())})
        with torch.no_grad():
            for p in params.values():
                p -= 0.1 * p.grad
    return out


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize("act,offsets", FLAT + LIVE)
def test_executed_gradients_vanish_exactly_where_onset_reads_a_flat_piece(act, offsets, dtype):
    """The shipped path: at steps 1 and 2 a parameter's executed gradient is nonzero iff onset moves it by then."""
    update = onset(_shifted(act, offsets), strict=False).update
    assert _executed_moving(act, offsets, dtype) == [{p for p, k in update.items() if k is not None and k <= step}
                                                     for step in (1, 2)]


def test_an_unknown_input_value_is_not_a_saddle():
    """Negative control: with ``first`` random its output, so relu's input, has no known value; flat_at claims nothing
    and every parameter moves at step 1."""
    from tensor_engine.primitives import of
    g = _shifted("relu", (-1.0,), zero_init=False)
    (act,) = [op for op in g.ops if op.kind == "act"]
    assert of(act).flat_at(act, [None]) == [False]
    assert onset(g).update == {"embed": 1, "first": 1, "last": 1}


@pytest.mark.parametrize("act,offsets", FLOAT_ZERO)
def test_a_float_only_zero_derivative_is_not_claimed(act, offsets):
    """Where phi'(c) vanishes only by rounding (onto a kink, or by underflow) some dtype's executed gradient is 0, but
    onset reads the path live: no saddle in exact arithmetic."""
    assert onset(_shifted(act, offsets)).update["first"] == 1
    dtypes = (torch.float64, torch.float32, torch.bfloat16, torch.float16)
    assert any("first" not in _executed_moving(act, offsets, dtype, 1)[0] for dtype in dtypes)


@pytest.mark.parametrize("written", [False, True])
def test_a_stream_carries_a_known_value_only_while_every_block_writes_zero(written):
    """A zero stream start with zero writes stays zero at every layer (relu(-1) cuts every gradient); a block writing
    a nonzero branch makes the typical layer's stream vary, so the path is live."""
    from tensor_engine import Mono
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("hidden", width=1)
    x = g.input("x", vocab)
    s = g.stream(g.linear(x, n, "embed", zero_init=True), "stream", depth=Mono.of(depth=1))
    s = g.residual(s, g.linear(g.linear(x, n, "side") if written else s, n, "W", zero_init=not written), "res")
    g.loss(g.linear(g.act(g.offset(s, "off", value=-1.0), "relu", "h"), vocab, "last"))
    assert onset(g, strict=False).never == ([] if written else ["W", "embed", "last"])


def _zero_readout(prefix: str) -> Graph:
    g = Graph()
    hidden = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), prefix + "first"), "relu")
    g.loss(g.linear(hidden, g.dim("out"), prefix + "last", zero_init=True))
    return g


@pytest.mark.parametrize("optimizer", [ADAM, ADAM_MINI, ADAFACTOR, ADEMAMIX], ids=lambda o: o.name)
def test_a_damped_step_before_its_onset_rests_on_zero_products_whatever_the_names(optimizer):
    """Before a zero-init's dependents move, a damped step reads an exact zero gradient: 0 / (0 + eps) = 0, the
    `ZERO_PRODUCTS` condition, stated on exactly those parameters (from the structural onset, not from names)."""
    for prefix in ("ordinary_", "completely_renamed_"):
        graph = _zero_readout(prefix)
        d, geometry = derive_for(graph, optimizer), param_geometry(graph)
        delayed = {name for name, u in onset(graph).update.items() if u is not None and u > 1}
        damped = {name for name in delayed if optimizer.records_for(graph.params[name], geometry[name])[1] is not None}
        assert damped == {prefix + "first"}
        assert {name for name, s in d.param_stated.items() if ZERO_PRODUCTS in s} == delayed


def _readout_optimizer(coupled: bool, weight_decay: float | None):
    from tensor_engine.calculus import Assignment, Chain

    adam = Chain(Elementwise(), "adam")
    l2 = Chain(Elementwise(), "adam", gradient_coupled_l2=coupled, coupled_decay=weight_decay if coupled else None)
    return Assignment([(lambda p, g: p.zero_init, adam, None), (lambda p, g: True, l2, None)], "l2")


@cache
def _coupled_readout(coupled: bool, weight_decay: float | None = 0.1):
    """`_zero_readout`'s graph under Adam, with L2 coupled into the gradient (``coupled``, its lambda declared as
    ``weight_decay``) of every nonzero-init parameter; the zero-init one (no derived scale to couple to) steps
    plainly."""
    from tensor_engine import Mono
    from tests.test_batch_duration import ranged
    graph, optimizer = _zero_readout(""), _readout_optimizer(coupled, weight_decay)
    d = derive_for(graph, optimizer)
    return graph, optimizer, d, parameterize(d, optimizer, training=ranged(Mono.of(tokens="-1/2")))


def _first_step(coupled: bool, width: int, weight_decay: float, dtype=torch.float32):
    """(first's gradient, its init, its group's lr and weight decay, its value after one step) through `GraphModel` and
    `EngineOptimizer`, parameters and states in ``dtype``."""
    graph, optimizer, d, rules = _coupled_readout(coupled, weight_decay)
    torch.manual_seed(width)
    model = GraphModel(graph, d, rules, Shape({"in": 16, "hidden": 32, "out": 8},
                                              {"width": width, "tokens": 4096, "batch": 16}, {})).to(dtype)
    groups = param_groups(model, 1e-2, 1e-8, optimizer=optimizer, base_weight_decay=weight_decay, base_betas=BETAS)
    (W,) = [p for name, p in model.named_parameters() if name.split(".")[-1].split("__")[0] == "first"]
    (group,) = [g for g in groups if g["params"][0] is W]
    before = W.detach().clone()
    tokens, targets = torch.randint(0, 16, (4, 8)), torch.randint(0, 8, (4, 8))
    torch.nn.functional.cross_entropy(model(tokens)[0][0].float().reshape(-1, 8), targets.reshape(-1)).backward()
    grad = W.grad.clone()
    EngineOptimizer(groups).step()
    return grad, before, group["lr"], group["weight_decay"], W.detach()


@cache
def _coupled_fp32_step(width):
    return _first_step(True, width, 0.1)


@pytest.mark.parametrize("width", [1, 4, 16])
def test_coupled_l2_moves_a_zero_gradient_parameter_by_a_full_step(width):
    """Before the zero-init readout moves, ``first``'s gradient is exactly 0. With L2 coupled into Adam's gradient,
    lambda W alone feeds the normaliser: a full sign step, RMS = lr at every width. With lambda > 0 declared the
    descriptor says so (`steps_at_zero_gradient`): onset moves it from step 1 and its step-1 update order is the full
    step mu. The gradient is still an exact zero product a normaliser reads, so `ZERO_PRODUCTS` stays stated (eps must
    not vanish there). An undeclared or zero lambda decides nothing. Control: decoupled decay leaves Adam's part
    0 / (0 + eps) = 0 (the step is the decay alone), and the claim is stated."""
    grad, before, lr, _, after = _coupled_fp32_step(width)
    assert not grad.any()
    assert (after - before).pow(2).mean().sqrt().item() == pytest.approx(lr, rel=1e-3)
    graph, optimizer, d, _ = _coupled_readout(True)
    assert orders(d, optimizer).at("update", "first", 1) == d.params["first"].mu
    assert ZERO_PRODUCTS in d.param_stated["first"]
    geometry = param_geometry(graph)
    stepping = [n for n, p in graph.params.items() if optimizer.steps_at_zero_gradient(p, geometry[n])]
    assert stepping == ["first"]
    on = onset(graph, stepping=stepping)
    assert (on.update["first"], on.moved["first"]) == (2, 1)
    for weight_decay in (None, 0.0):
        silent = _readout_optimizer(True, weight_decay)
        assert not silent.steps_at_zero_gradient(graph.params["first"], geometry["first"])
    assert ZERO_PRODUCTS in _coupled_readout(False)[2].param_stated["first"]
    grad, before, lr, decay, after = _first_step(False, width, 0.1)
    assert not grad.any() and decay > 0
    assert torch.equal(after, before * (1 - lr * decay))


@pytest.mark.parametrize("width", [1, 4, 16])
def test_a_coupled_l2_step_at_an_exact_zero_product_still_needs_a_nonvanishing_eps(width):
    """``first``'s gradient is exactly 0 (zero-init readout). Under coupled L2 the normaliser sees lambda W alone, whose
    square underflows an fp16 state; with eps = 1e-8 vanishing there (`compounding.vanishes`) the step is non-finite,
    the `ZERO_PRODUCTS` failure mode, yet the statement is not made. fp32: the same step is finite (RMS = lr)."""
    grad, _, _, decay, after = _first_step(True, width, 0.1, torch.float16)
    assert not grad.any() and decay > 0 and not torch.isfinite(after).all()
    assert torch.isfinite(_coupled_fp32_step(width)[-1]).all()
    assert ZERO_PRODUCTS in _coupled_readout(True)[2].param_stated["first"]


@pytest.mark.parametrize("width", [1, 4, 16])
def test_a_decoupled_step_at_an_exact_zero_product_in_fp16_is_nan_where_zero_products_is_stated(width):
    """Negative control just outside `steps_at_zero_gradient` (decay decoupled): Adam's part at the exact zero is
    0 / (0 + eps) with eps vanishing in fp16, so NaN, and `ZERO_PRODUCTS` is stated on ``first``."""
    grad, _, _, decay, after = _first_step(False, width, 0.1, torch.float16)
    assert not grad.any() and decay > 0 and torch.isnan(after).any()
    assert ZERO_PRODUCTS in _coupled_readout(False)[2].param_stated["first"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_an_adam_step_on_an_exactly_zero_gradient_leaves_the_parameter_bit_identical(dtype):
    """The damped step `ZERO_PRODUCTS` covers: torch's Adam and the engine's on a zero gradient (decay 0) move a
    nonzero parameter by exactly 0 / (sqrt(0) + eps) = 0, at every step."""
    g = torch.Generator().manual_seed(3)
    for make in (lambda W: torch.optim.Adam([W], lr=0.1, betas=BETAS, eps=1e-8, weight_decay=0.0),
                 lambda W: EngineOptimizer([{"params": [W], "lr": 0.1, "direction": "adam", "step": "raw",
                                             "weight_decay": 0.0, "betas": BETAS, "eps": 1e-8}])):
        W = torch.randn(6, 5, generator=g).to(dtype).requires_grad_()
        before = W.detach().clone()
        optimizer = make(W)
        for _ in range(3):
            W.grad = torch.zeros_like(W)
            optimizer.step()
        assert torch.equal(W.detach(), before)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
@pytest.mark.parametrize("model", MODEL_ZOO)
def test_zero_products_are_stated_on_no_zoo_parameter_without_a_delayed_first_update(model, optimizer):
    """`ZERO_PRODUCTS` is stated exactly on the parameters whose first update waits for a zero-init's dependents
    (`onset`'s update > 1), and globally only if on one of them."""
    graph = MODEL_ZOO[model]()
    d = derive_for(graph, optimizer)
    zero = {name for name, p in graph.params.items() if p.zero_init and not p.pretrained}
    delayed = {name for name, u in onset(graph, zero).update.items() if u is not None and u > 1}
    stated = {name for name, s in d.param_stated.items() if ZERO_PRODUCTS in s}
    assert stated == delayed & set(d.param_stated)
    assert (ZERO_PRODUCTS in d.stated) == bool(stated)


# ----- (b) cancellations --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_a_cancelled_gradient_is_a_rounding_residue_that_adam_makes_a_full_step(seed):
    """mHC's first-block gates (`block_null`, a cancellation at identical copies, yet stepped): zero there in
    exact arithmetic, their executed gradients are nonzero residues, at most ~u of a live gate's in fp32 (in fp64 orders
    of magnitude smaller, down to the part the norm's eps leaves: the invariance is exact only up to it), and Adam with
    eps below the residue, or Lion, moves them by a step the size of the live gate's; eps above the residue keeps them
    still."""
    graph = derived("mhc", ADAM)[0]
    assert {"W_pre", "W_res"} <= block_null(graph) and not {"W_pre", "W_res"} & untrained(graph)
    grad32, step32 = first_block_step(torch.float32, seed, 1e-30, ADAM)
    grad64, _ = first_block_step(torch.float64, seed, 1e-30, ADAM)
    assert all(0 < r < 2 ** 8 * U[torch.float32] for r in grad32.values())
    assert all(grad64[name] < 2 ** -10 * grad32[name] for name in grad32)
    assert all(r > 0.5 for r in step32.values())
    assert first_block_step(torch.float32, seed, 1e-30, LION)[1] == pytest.approx({"W_pre": 1, "W_res": 1}, rel=1e-3)
    assert all(r < 1e-3 for r in first_block_step(torch.float32, seed, 1e-3, ADAM)[1].values())


MHC_MEASURE = dict(ratios=(1, 2, 4), base={"vocab": 64, "d": 32, "n": 4, "d_ff": 64}, base_depth={"stream": 2}, batch=2,
                   seq=4, seeds=2, init_independent_of=())


def test_a_block_null_gradient_is_null_in_the_first_block_only():
    """mHC's gates: null where the streams start as copies (block 0), live in every later block."""
    graph = conformance_graph(eps=0.0)
    assert null_blocks(graph) == dict.fromkeys(block_null(graph), (True, False)) and block_null(graph)
    assert null_blocks(mlp()) == {}


def test_a_parameter_gradient_is_averaged_over_the_blocks_the_derivation_reads_live(monkeypatch):
    """mHC along depth: each gate's measured mean square is its live blocks' mean, so the mean over all L blocks (the
    null claim withheld) is (L - 1) / L of it per seed, up to the null block's residue; a live gate's is the same."""
    from tensor_engine import validate
    graph, depths = conformance_graph(eps=0.0), [2 * ratio for ratio in MHC_MEASURE["ratios"]]
    _, _, live, _ = validate.measure(graph, ADAM, "depth", **MHC_MEASURE)
    monkeypatch.setattr(validate, "null_blocks", lambda graph: {})
    _, _, every, _ = validate.measure(graph, ADAM, "depth", **MHC_MEASURE)
    for name in graph.params:
        share = [np.array(every[r]["param", name]) / np.array(live[r]["param", name]) for r in MHC_MEASURE["ratios"]]
        expected = [(depth - 1) / depth if name in block_null(graph) else 1 for depth in depths]
        np.testing.assert_allclose(share, np.repeat(expected, MHC_MEASURE["seeds"]).reshape(len(depths), -1),
                                   rtol=1e-5, err_msg=name)


def test_a_wrong_null_claim_fails_the_measurement(monkeypatch):
    """A block the derivation reads null must measure null (`validate._require_null`): the write gate claimed null in
    the first block, where it is live, raises; so does a one-block stack, where a null gate has no live block."""
    from tensor_engine import validate
    graph = conformance_graph(eps=0.0)
    assert "W_post" not in block_null(graph)
    with pytest.raises(UnsupportedMeasurementError, match="param ._pre: .* identically zero at init in every executed"):
        validate.measure(graph, ADAM, "width", **{**MHC_MEASURE, "base_depth": {"stream": 1}})
    monkeypatch.setattr(validate, "null_blocks", lambda graph: {"W_post": (True, False)})
    with pytest.raises(ValueError, match="param W_post: .* in block 0 .* no rounding residue"):
        validate.measure(graph, ADAM, "depth", **MHC_MEASURE)


def test_a_null_block_is_a_residue_that_shrinks_with_the_format():
    """`validate._require_null` on shares of the live blocks' RMS: a residue at float32's roundoff that falls with
    float64's passes, an exact zero passes, one that stays (a live gradient) raises."""
    from tensor_engine.validate import NULL_SHRINK, _require_null
    null, live = {"p": (True, False)}, [1.0, 1.0]
    _require_null(null, {"p": [U[torch.float32] ** 2, *live]}, {"p": [U[torch.float64] ** 2, *live]})
    _require_null(null, {"p": [0.0, *live]}, {"p": [0.0, *live]})
    with pytest.raises(ValueError, match="no rounding residue"):
        _require_null(null, {"p": [1e-6, *live]}, {"p": [1e-6 * NULL_SHRINK ** 2, *live]})


@pytest.mark.parametrize("seed", SEEDS)
def test_a_cancelled_key_bias_gradient_is_a_rounding_residue_that_adam_makes_a_full_step(seed):
    """The key bias of gpt (softmax shift invariance): onset says it never moves, but its executed gradient is a rounding
    residue (relative to a live bias's, ~u in fp32 and in fp64: it scales with the format), and stepped like the live
    bias, Adam with eps below the residue, or Lion, moves it by a step the size of the live bias's; eps above the residue
    keeps it still. Hence the engine does not step it (`test_the_engine_gives_a_cancelled_parameter_no_group`)."""
    assert {"b_k0", "b_k1"} <= cancelled(gpt(2)) and onset(gpt(2)).update["b_k0"] is None
    grad32, step32 = key_bias_step(torch.float32, seed, 1e-30, ADAM)
    grad64, _ = key_bias_step(torch.float64, seed, 1e-30, ADAM)
    assert 0 < grad32 < 2 ** 8 * U[torch.float32] and 0 < grad64 < 2 ** 8 * U[torch.float64]
    assert step32 > 0.5
    assert key_bias_step(torch.float32, seed, 1e-30, LION)[1] == pytest.approx(1, rel=1e-3)
    assert key_bias_step(torch.float32, seed, 1e-3, ADAM)[1] < 1e-3


@pytest.mark.parametrize("optimizer", [ADAM, LION], ids=["adam", "lion"])
def test_the_engine_gives_a_cancelled_parameter_no_group(optimizer):
    """gpt's key biases are not stepped by the derivation (`Derivation.unstepped`), so no optimizer group holds them."""
    graph, d = derived("gpt", optimizer)
    assert set(d.unstepped) == {"b_k0", "b_k1"} and not set(d.unstepped) & set(d.params)
    model = GraphModel(graph, d, parameterize(d, optimizer), Shape(
        {"vocab": 16, "ctx": 8, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}, {"width": 1.0}, {}))
    names = [group["name"] for group in param_groups(model, 1e-2, 1e-8, optimizer=optimizer, base_betas=BETAS)]
    assert "b_q0__0" in names and not {"b_k0__0", "b_k1__0"} & set(names)


def _mhc_streams(gained: bool = False, chained: bool = False) -> Graph:
    """mHC's conformance block as one stream (``gained``: a ones gain per copy before it), or two, the second's start
    copies of the first's output (``chained``)."""
    from tensor_engine import Mono
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    y = g.linear(g.input("tokens", vocab), d, "embed")
    for tag in ("", "2")[:1 + chained]:
        copies = g.expand(y, (n, d), "copies" + tag, new=(0,))
        X = g.stream(g.gain(copies, "G", (n,)) if gained else copies, "stream" + tag, depth=Mono.of(depth=1))
        xh = g.norm(X, "xh" + tag, gain=False)
        gate = lambda dims, name: g.bias(g.linear(xh, dims, f"W_{name}{tag}"), f"S_{name}{tag}", zero_init=True)
        A = g.act(gate((n,), "pre"), "sigmoid", name="A" + tag)
        C = g.act(gate((n,), "post"), "sigmoid", name="C" + tag)
        B = g.sinkhorn(gate((n, n), "res"), n, n, "B" + tag)
        h = g.norm(g.mix(A, X, n, "read" + tag), "ln" + tag)
        branch = g.linear(g.act(g.linear(h, d_ff, "W_up" + tag), "relu", name="act" + tag), d, "W_down" + tag)
        X = g.hyper_residual(X, B, C, branch, "res" + tag)
        pre = g.act(gate((n,), "head_pre"), "sigmoid", name="head_pre" + tag)
        y = g.norm(g.mix(pre, X, n, "collapse" + tag), "ln_f" + tag)
    g.loss(g.linear(y, vocab, "head"))
    return g


def test_invariant_layers_hold_at_every_step_and_only_where_lockstep_blocks_are_layers():
    """The first block's read gate is ignored at every step (per layer); a ones gain per copy keeps the copies at init
    only (`block_null` sees them, `invariant_layers` does not); a depth-tied gate sums over layers; a stream reading
    another's output is listed only where ignored at every layer; gpt's key biases, by the softmax's shift, at all."""
    assert all(invariant_layers(gpt(2))["b_k0"].layers)
    plain = invariant_layers(_mhc_streams())
    assert plain["W_pre"].layers == (True, False) and NORM_EPS_DOMINANCE in plain["W_pre"].reliance
    gained = _mhc_streams(gained=True)
    assert "W_pre" in block_null(gained) and "W_pre" not in invariant_layers(gained)
    tied = _mhc_streams()
    tied.tie_depth("W_pre")
    assert "W_pre" not in invariant_layers(tied) and invariant_layers(tied)["S_pre"].layers == (True, False)
    chained = _mhc_streams(chained=True)
    assert {"W_pre", "W_pre2"} <= block_null(chained)
    assert "W_pre" in invariant_layers(chained) and "W_pre2" not in invariant_layers(chained)


# ----- (c) copies ---------------------------------------------------------------------------------------------------

def test_computed_copies_stay_bitwise_identical_at_the_tested_shapes():
    """mHC's stream copies and their norm (`copies.computed`), executed on CPU in fp32 and bf16 and after Adam steps at
    these shapes: every copy along the stream axis is bitwise the first (not a guarantee at every shape, see the next
    test)."""
    graph, d = derived("mhc", ADAM)
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(0)
        model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"vocab": 8, "d": 16, "n": 4, "d_ff": 32},
                                                                  {"width": 1.0, "depth": 1}, {"stream": 1})).to(dtype)
        optimizer = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99)))
        for _ in range(3):
            (logits,), recorded = model(None, record=True, inputs={"tokens": torch.eye(8, dtype=dtype)})
            for name in ("stream", "xh"):
                (value,) = recorded[name]
                axis = value.dim() - len(graph.tensors[name].dims) + [x.name for x in graph.tensors[name].dims].index("n")
                assert torch.equal(value, value.narrow(axis, 0, 1).expand_as(value)), (dtype, name)
            torch.nn.functional.cross_entropy(logits.float(), torch.arange(8)).backward()
            optimizer.step()
            optimizer.zero_grad()


def test_kernels_that_break_copies_differ_within_the_summation_bound():
    """Determinism is not permutation-equivariance (`EXACT_COPIES`), and whether a CPU kernel keeps identical rows,
    columns or neurons bitwise identical depends on its instruction set (MKL AVX512: only the weight gradient breaks, at
    tile remainders; AVX2 / SSE4_2: some forward products too), so no break is asserted. Wherever the probe's shapes
    do break on this platform, the copies differ by at most 2 (reduction length) u sum|terms|: each is within the
    summation bound of the exact value; skipped where none does."""
    broken = 0
    for mode in ("rows", "cols", "grad"):
        for m, k, n in SIZES:
            differs, rel, length = kernel_case(torch.float32, m, k, n, mode)
            assert not differs or 0 < rel <= 2 * length, (mode, m, k, n, rel)
            broken += differs
    if not broken:
        pytest.skip("no probed kernel breaks the copies on this platform, so there is no spread to bound")


@pytest.mark.parametrize("seed", SEEDS)
def test_shuffled_reduction_and_stochastic_rounding_break_copies_at_unit_roundoff(seed):
    """Copies x_i = x through one linear map: the engine's executed linear keeps them bitwise identical (the null);
    a per-copy random summation order breaks them within the summation bound 2 k u sum |x w|, and stochastic rounding
    to bf16 within one bf16 spacing (2 u |y|), most entries."""
    g = torch.Generator().manual_seed(seed)
    m, k, n = 64, 256, 48
    x = torch.randn(1, k, generator=g).expand(m, k)
    w = torch.randn(n, k, generator=g)
    y = torch_ops.linear(x, w, 1, 1)
    assert torch.equal(y, y[:1].expand_as(y))
    shuffled = shuffled_matmul(x, w.T, g)
    spread = (shuffled - shuffled[:1]).abs()
    bound = 2 * k * U[torch.float32] * (x[:1].abs() @ w.T.abs())
    assert (spread > 0).float().mean() > 0.5 and (spread <= bound).all()
    rounded = stochastic_round(y, 8, g)
    spread = (rounded - rounded[:1]).abs()
    assert (spread > 0).float().mean() > 0.3 and (spread <= 2 * U[torch.bfloat16] * y.abs()).all()


# ----- the stated assumptions ---------------------------------------------------------------------------------------

def _attention(rotated: bool, norm_after: bool = False) -> Graph:
    """One attention layer with a key bias, optionally rotated (rope) after it, which removes the shift invariance."""
    g = Graph()
    vocab, d, heads, hd = g.dim("vocab"), g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q = g.linear(h, (heads, hd), "W_q")
    k = g.bias(g.linear(h, (heads, hd), "W_k"), "b_k")
    k = g.rope(k, "rope", over=k.dims[-1]) if rotated else k
    o = g.attend(g.softmax(g.contract(q, k, over=hd, name="scores", scale=None, free_axes=("width",)), "probs"),
                 g.linear(h, (heads, hd), "W_v"), "att")
    merged = g.reshape(o, (d,), "merge")
    g.loss(g.linear(g.norm(merged, "post_norm") if norm_after else merged, vocab, "unembed"))
    return g


def test_a_key_bias_relies_on_its_own_invariance_not_on_a_norm_after_the_softmax():
    """The key bias is invariant through the softmax's key shift; a norm downstream of the attention (whose own eps
    dominance a gain before it would rest on) is not part of the path that produced that invariance."""
    from tensor_engine.onset import invariant_reliance
    assert invariant_reliance(_attention(rotated=False, norm_after=True)) == {"b_k": ()}
    d = derive_for(_attention(rotated=False, norm_after=True), ADAM)
    assert parameterize(d, ADAM)["b_k"].assumes == (LOSS_INVARIANT_PARAMETER,)


@pytest.mark.parametrize("key, value, reason", [(True, False, LOSS_INVARIANT_PARAMETER),
                                                (True, True, GRADIENT_CUT_PARAMETER), (False, True, None)])
def test_a_parameter_zero_by_a_cancellation_is_not_stepped_with_why_and_one_cut_by_structure_states_nothing(
        key, value, reason):
    """b_k as the key bias (an invariant use), as a detached value bias (a cut use) or both. Before, both left it
    stepped on a gradient zero only by the key shift's cancellation: a ~u residue a scale-invariant step makes
    full-size. Every path through an invariant use or a cut one: not stepped, stated as the gradient-cut case; every
    path cut by structure: not stepped, nothing stated (zero in any arithmetic)."""
    g = Graph()
    vocab, d, heads, hd = g.dim("vocab"), g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    k = g.linear(h, (heads, hd), "W_k")
    k = g.bias(k, "b_k") if key else k
    v = g.linear(h, (heads, hd), "W_v")
    if value:
        v = g.bias(v, "b_v", param_name="b_k" if key else None)
        v.producer.attrs["parameter_detached"] = True
    scores = g.contract(g.linear(h, (heads, hd), "W_q"), k, over=hd, name="scores", scale=None, free_axes=("width",))
    g.loss(g.linear(g.reshape(g.attend(g.softmax(scores, "probs"), v, "att"), (d,), "merge"), vocab, "unembed"))
    name = "b_k" if key else "b_v"
    d = derive_for(g, ADAM)
    rule = parameterize(d, ADAM)[name]
    assert (rule.status, rule.lr) == (Status.UNSTEPPED, None)
    assert d.unstepped[name] == ((reason,) if reason else ())
    derived = [o for o in d.decided if o.name == GRADIENT_CUT_PARAMETER.name]
    assert [(o.outcome, o.reason.split(":")[0]) for o in derived] == ([] if reason else [(Decision.DERIVED, name)])


def test_exact_arithmetic_is_stated_exactly_where_a_result_rests_on_it():
    """Cancellation at the first block's copies: the graph and the cancelled parameters' rules state it; copies computed
    from copies: the graph. A key bias the loss ignores at every step (`untrained`) is not stepped, so it states
    neither (its rule says why); nor do a rotated key bias, an MLP and a zero-init deadlock-free readout (class (a): no
    assumption). Without copies a cancelled parameter is invariant at every block, so untrained: a stated cancellation
    comes with copies."""
    unrotated = _attention(rotated=False)
    assert untrained(unrotated) == {"b_k"}
    d = derive_for(unrotated, ADAM)
    assert EXACT_CANCELLATION not in d.stated and EXACT_COPIES not in d.stated
    assert parameterize(d, ADAM)["b_k"].assumes == (LOSS_INVARIANT_PARAMETER,)
    d = derive_for(conformance_graph(eps=0.0), ADAM)
    assert EXACT_CANCELLATION in d.stated and EXACT_COPIES in d.stated
    assert all(EXACT_CANCELLATION in d.param_stated[p] for p in ("W_pre", "S_pre", "W_res", "S_res"))
    assert all(EXACT_CANCELLATION not in d.param_stated[p] for p in ("W_post", "W_up", "head"))
    zero_readout = Graph()
    hidden = zero_readout.act(zero_readout.linear(zero_readout.input("x", zero_readout.dim("in")),
                                                  zero_readout.dim("hidden", width=1), "first"), "relu")
    zero_readout.loss(zero_readout.linear(hidden, zero_readout.dim("out"), "last", zero_init=True))
    assert onset(zero_readout).update["first"] == 2
    for graph in (unrotated, _attention(rotated=True), mlp(), zero_readout):
        d = derive_for(graph, ADAM)
        assert EXACT_CANCELLATION not in d.stated and EXACT_COPIES not in d.stated
        assert not any(EXACT_CANCELLATION in stated for stated in d.param_stated.values())


def test_a_gradient_linear_update_does_not_state_the_cancellation():
    """A residue ~u moves a parameter by ~u lr under SGD (`Transform.linear`), a full step under Adam."""
    d = derive_for(_attention(rotated=False), SGD)
    assert EXACT_CANCELLATION not in d.stated
    assert not any(EXACT_CANCELLATION in stated for stated in d.param_stated.values())
    # on a normalised sphere the step is lr * radius whatever the residue's size: stated again
    for step, stated in ((ManifoldStep.NORMALIZED, True), (ManifoldStep.RAW, False)):
        d = derive_for(conformance_graph(eps=0.0), Sphere(SGD, step=step))
        assert all((EXACT_CANCELLATION in d.param_stated[p]) == stated for p in ("W_pre", "W_res"))


def test_a_linear_filter_under_a_division_is_not_gradient_linear():
    """AdEMAMix's two-EMA numerator is linear in the gradients but is divided by sqrt(v) + eps (Adam's), so a residue
    ~u still moves a parameter a full step: the cancellation is stated, as under Adam (`AdEMAMix.linear` stays False)."""
    d = derive_for(conformance_graph(eps=0.0), ADEMAMIX)
    assert EXACT_CANCELLATION in d.stated and all(EXACT_CANCELLATION in d.param_stated[p] for p in ("W_pre", "W_res"))
    assert not AdEMAMix().linear and not AdEMAMix().inner.linear


def _dead_scaling(optimizer, graph=None, sizes=FUSED):
    """The dead finding's scaling of the cancelled key slice of a fused query / key / value bias (stepped: its other
    slices are live), or of ``graph``'s one dead parameter."""
    name = "b_qkv" if graph is None else "b_k"
    found = lint(fused_attention_graph() if graph is None else graph, optimizer, sizes=sizes)
    (dead,) = [f for f in found if f.kind == "dead"]
    assert dead.params == (name,) and dead.scaling.startswith("zero in exact arithmetic only (a cancellation)")
    return dead.scaling


def test_lint_states_the_residues_step_by_the_update_it_goes_through():
    """Gradient-linear: ~u lr. Undamped scale-invariant (Lion): a full-size step. Adam, whose eps tracks the gradient:
    ~lr residue / eps, full-size only where eps is below the residue (~u times the terms), so not claimed outright. An
    unstepped parameter (a key bias invariant at every block) has no update: under every optimizer, nothing."""
    for optimizer in (SGD, LION, ADAM):
        assert _dead_scaling(optimizer, _attention(rotated=False), {"d_model": 16}).endswith(
            "which the update turns into nothing: the parameter has no optimizer step (frozen, or not stepped by the "
            "derivation)")
    assert "~u lr" in _dead_scaling(SGD) and "full-size" not in _dead_scaling(SGD)
    assert "a full-size step (`exact cancellation`" in _dead_scaling(LION)
    adam = _dead_scaling(ADAM)
    assert "~lr residue / eps" in adam and "a full-size one only where eps is below the residue (~u times the terms)" in adam
    assert "a full-size step" not in adam and "~u lr" not in adam
