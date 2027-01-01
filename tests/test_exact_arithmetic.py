"""What floating point does to the engine's exact-arithmetic results (`onset.cancelled`, `copies.exact_copies`), on the
executed path.

(a) A zero that is a product with an exact zero (the zero-init deadlock) is exact in IEEE arithmetic under every
rounding, summation order and stochastic rounding, while no eps vanishes where it is formed (0/0 = NaN): no
assumption. (b) A zero by cancellation (`onset.cancelled`) is a rounding residue ~u, which a non-gradient-linear update
makes a full-size step (`EXACT_CANCELLATION`). (c) Copies computed from copies stay bitwise identical under copy-alike
arithmetic; a shuffled reduction order, stochastic rounding or (on some CPU kernels) a tile remainder breaks them at ~u
(`EXACT_COPIES`). Stochastic rounding to bf16 and nondeterministic reduction order are emulated on CPU.
"""
from tensor_engine.objectives import CROSS_ENTROPY
import math

import numpy as np
import pytest
import torch

from experiments.precision_emulation import FORMAT_OF
from experiments.exact_arithmetic import derived
from tensor_engine import ADAFACTOR, ADAM, ADAM_MINI, ADEMAMIX, LION, SGD, AdEMAMix, Graph, derive_for, lint
from tensor_engine.activations import ACTIVATIONS, resolve
from tensor_engine.compounding import vanishes
from tensor_engine.assumptions import (EXACT_CANCELLATION, EXACT_COPIES, GRADIENT_CUT_PARAMETER, LOSS_INVARIANT_PARAMETER,
                                       NORM_EPS_NEGLIGIBLE, ZERO_PRODUCTS, Decision)
from tensor_engine.calculus import Elementwise, ManifoldStep, Sphere, transform_named
from tensor_engine.model_zoo.models import gpt, mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.errors import DerivationError
from tensor_engine.onset import DegenerateInit, block_null, invariant_layers, onset, orders, untrained
from tensor_engine.parameterization import Status, parameterize
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.calculus import executed_transforms
from tensor_engine.working_precision import working_dtype
from tensor_engine.dual import Dual
from tensor_engine.grades import Formed
from tensor_engine.unit_ball import UnitBall
from tests.cached import cache
from tests.test_liveness import FUSED, fused_attention_graph

KINDS = tuple(t.name for t in executed_transforms())
RELATIVE = tuple(k for k in KINDS if transform_named(k).weight_relative)     # no scale to step relative to at 0
BETAS = (0.9, 0.99)    # each group carries its own (`EngineOptimizer`)


# ----- (a) products with an exact zero ------------------------------------------------------------------------------


def eps_vanishes(transform, dtype, eps) -> bool:
    """Whether ``eps`` rounds away where it is added to some damped quantity of ``transform`` (0 at a zero gradient),
    in the dtype its declaration names for state ``dtype`` (`Transform.damped_quantities`): the step is then 0/0."""
    return any(vanishes(eps, FORMAT_OF[working_dtype(formed, dtype)].min_subnormal)
               for _, formed in transform.damped_quantities or ())


ZERO_INIT_KINDS = [kind for kind in KINDS if kind not in RELATIVE]


def test_the_vanishing_eps_cases_cover_both_precisions():
    """Some tested direction forms a damped quantity in fp16 (NaN) and some divides only in float32 (zero stays)."""
    damped = [kind for kind in ZERO_INIT_KINDS if transform_named(kind).damping is not None]
    outcomes = {eps_vanishes(transform_named(kind), torch.float16, 1e-8) for kind in damped}
    assert outcomes == {True, False}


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
    parameter does. The zero-init parameter itself moves at step 1 and claims nothing."""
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


def _chain(steps: tuple, zero_init: bool = True) -> Graph:
    """first(embed(x)) through ``steps`` (a number: an offset by it; a name: that activation), read by ``last``,
    ``first`` zero at init."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("hidden", width=1)
    x = g.linear(g.linear(g.input("x", vocab), n, "embed"), n, "first", zero_init=zero_init)
    for i, step in enumerate(steps):
        x = g.act(x, step, f"h{i}") if isinstance(step, str) else g.offset(x, f"off{i}", value=step)
    g.loss(g.linear(x, vocab, "last"))
    return g


def _shifted(act: str, offsets: tuple[float, ...], zero_init: bool = True) -> Graph:
    """phi(first(embed(x)) + c_1 + c_2 ...) read by ``last``, ``first`` zero at init."""
    return _chain((*offsets, act), zero_init)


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


def test_a_path_through_an_activation_at_a_constant_is_dead_only_where_its_derivative_is_zero():
    """relu(10) = 10 exactly (the core's piecewise value) puts relu6 on its flat piece: an exact saddle. sigmoid(0) + 6
    is a value the engine does not evaluate, known only positive, and relu6 is flat on [6, inf): not decided, so
    refused rather than read live. sigmoid(0) > 0 avoids relu's flat piece: live."""
    assert {"embed", "first"} <= set(onset(_chain((10.0, "relu", "relu6")), strict=False).never)
    with pytest.raises(DerivationError, match=r"h2: whether its Jacobian in off1 is zero at a value the engine does "
                                              r"not evaluate is not derived"):
        onset(_chain(("sigmoid", 6.0, "relu6")))
    assert onset(_chain(("sigmoid", "relu"))).update == {"embed": 2, "first": 1, "last": 1}


def _unexplained(xs: list, ys: list, points: set) -> list:
    """Consecutive nonzero samples of opposite sign with none of ``points`` between them."""
    kept = [(x, y) for x, y in zip(xs, ys) if y != 0 and math.isfinite(y)]
    return [(lo, hi) for (lo, s), (hi, t) in zip(kept, kept[1:])
            if s * t < 0 and not any(lo <= p <= hi for p in points)]


@pytest.mark.parametrize("fn", [fn for fn, a in ACTIVATIONS.items() if a.stationary is not None])
def test_a_declared_stationary_set_misses_no_sign_change_of_the_derivative(fn):
    """On a dyadic grid over [-12, 12], phi' changes sign only across a declared point where it may vanish (`flat`
    ends, breakpoints, `stationary`, which `bounds.derivative_live` reads), phi only across its `zeros` and zero pieces'
    ends (`onset._off_zeros`), and both are 0 at the declared points."""
    a = ACTIVATIONS[fn]
    phi = resolve(a.torch)
    x = torch.linspace(-12, 12, 24 * 1024 + 1, dtype=torch.float64, requires_grad=True)
    y = phi(x)
    (d,) = torch.autograd.grad(y.sum(), x)
    xs = x.detach().tolist()
    flat = {e for piece in a.flat for e in piece if math.isfinite(e)}
    assert not _unexplained(xs, d.tolist(), {*a.breakpoints, *a.stationary, *flat})
    if a.zeros is not None:
        assert not _unexplained(xs, y.detach().tolist(), {*a.zeros, *(e for p in a.zero_pieces for e in p)})
    at = torch.tensor([*a.stationary, *(a.zeros or ())], dtype=torch.float64, requires_grad=True)
    values = phi(at)
    (slopes,) = torch.autograd.grad(values.sum(), at)
    assert not slopes[:len(a.stationary)].any() and not values[len(a.stationary):].any()


def test_an_unknown_input_value_is_not_a_saddle():
    """Negative control: with ``first`` random its output, so relu's input, has no known value; flat_at claims nothing
    and every parameter moves at step 1."""
    from tensor_engine.primitives import of
    g = _shifted("relu", (-1.0,), zero_init=False)
    (act,) = [op for op in g.ops if op.kind == "act"]
    assert of(act).flat_at(act, [None], g) == ([False], False)
    assert onset(g).update == {"embed": 1, "first": 1, "last": 1}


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
    g.loss(g.linear(hidden, g.dim("out"), prefix + "last", zero_init=True), CROSS_ENTROPY)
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
    graph, optimizer = _zero_readout(""), _readout_optimizer(coupled, weight_decay)
    return graph, optimizer, derive_for(graph, optimizer)


def test_coupled_l2_steps_a_zero_gradient_parameter_from_step_one():
    """Before the zero-init readout moves, ``first``'s gradient is exactly 0. With L2 coupled into Adam's gradient,
    lambda W alone feeds the normaliser: a full sign step. With lambda > 0 declared the descriptor says so
    (`steps_at_zero_gradient`): onset moves it from step 1 and its step-1 update order is the full step mu. The gradient
    is still an exact zero product a normaliser reads, so `ZERO_PRODUCTS` stays stated (eps must not vanish there). An
    undeclared or zero lambda decides nothing. Control: decoupled decay leaves Adam's part 0 / (0 + eps) = 0, and the
    claim is stated."""
    graph, optimizer, d = _coupled_readout(True)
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


# ----- (b) cancellations --------------------------------------------------------------------------------------------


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
    assert plain["W_pre"].layers == (True, False) and NORM_EPS_NEGLIGIBLE in plain["W_pre"].reliance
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
    """The redundant finding's scaling of the cancelled key slice of a fused query / key / value bias (stepped: its
    other slices are live), or of ``graph``'s one dead parameter."""
    name = "b_qkv" if graph is None else "b_k"
    found = lint(fused_attention_graph() if graph is None else graph, optimizer, sizes=sizes)
    (redundant,) = [f for f in found if f.kind == "redundant"]
    assert redundant.params == (name,) and redundant.scaling.startswith("harmless to the loss in exact arithmetic")
    return redundant.scaling


def test_lint_states_the_residues_step_by_the_update_it_goes_through():
    """Gradient-linear: ~u lr. Undamped scale-invariant (Lion): a full-size step. Adam, whose eps tracks the gradient:
    ~lr residue / eps, full-size only where eps is below the residue (~u times the terms), so not claimed outright. An
    unstepped parameter (a key bias invariant at every block) has no update: under every optimizer, nothing."""
    for optimizer in (SGD, LION, ADAM):
        assert _dead_scaling(optimizer, _attention(rotated=False), {"d_model": 16}).endswith(
            "becomes nothing: the parameter has no optimizer step (frozen, or not stepped by the "
            "derivation)")
    assert "~u lr" in _dead_scaling(SGD) and "full-size" not in _dead_scaling(SGD)
    assert "a full-size step (`exact cancellation`" in _dead_scaling(LION)
    adam = _dead_scaling(ADAM)
    assert "~lr residue / eps" in adam and "a full-size one only where eps is below the residue (~u times the terms)" in adam
    assert "a full-size step" not in adam and "~u lr" not in adam
