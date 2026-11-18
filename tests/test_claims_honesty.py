"""Claims whose attained or exact reading rests on a stated premise: each premise's failure, executed through the
shipped ops (two sizes), and the derivation (or the claim's conditions) naming the premise."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Graph, derive, derive_for, parameterize, primitives, torch_ops
from tensor_engine.assumptions import (ACT_GRADIENT_INDEPENDENCE, BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE,
                                      NORMAL_PARTIAL_SUMS)
from tensor_engine.claims import (ACT_LIPSCHITZ, FIXED_SUM_ANNIHILATION, GAIN_PARAM_GRADIENT, LERP_DELTA,
                                  NORMALIZED_RESIDUAL_BACKWARD, NORMALIZED_RESIDUAL_STREAM_BACKWARD, ROUND_NEAREST_STALL)
from tensor_engine.claims.attainment import attains_table
from tensor_engine.claims.core import Bounds
from tensor_engine.exponents import ONE
from tensor_engine.formats import BF16, FP16
from tensor_engine.graph import DENSE
from tensor_engine.model_zoo import models as zoo
from tensor_engine.model_zoo.models import mlp, multi_stream
from tensor_engine.primitives.depth_read import attnres_graph, depth_read as depth_read_op
from tensor_engine.primitives.hyper_residual import STREAM_SUM_CARRIED, conformance_graph as hyper_conformance_graph
from tensor_engine.primitives.lerp import Lerp
from tensor_engine.primitives.pool import conformance_graph as pool_graph, pool as pool_op
from tensor_engine.primitives.route import moe_block
from tensor_engine.primitives.sink_softmax import conformance_graph as sink_graph, sink_softmax as sink_softmax_op
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.precision.stagnation import stays
from tensor_engine.solve import unattained_gradients
from tensor_engine.torch_model import GraphModel, Shape
from tools import formalization_map


@pytest.fixture
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def rms(x):
    return x.pow(2).mean().sqrt().item()


def stated(graph, **kwargs):
    return {s.name for s in derive_for(graph, ADAM, **kwargs).stated}


def conditions(claim):
    return formalization_map.conditions(formalization_map.CLAIMS[claim])


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True)


# ----- delta rule: write / erasure noncancellation (key, beta, decay gradients) -------------------------------------

def _scan(q, k, v, decay, beta):
    """`torch_ops.delta_rule` (erase, one head) with its autograd gradients."""
    from tensor_engine.torch_ops import delta_rule
    leaves = [x.clone().requires_grad_(True) for x in (q, k, v, decay, beta)]
    out = delta_rule(*(x[:, :, None] for x in leaves[:3]), leaves[3][:, :, None], leaves[4][:, :, None], erase=True)
    (out[:, :, 0] * torch.randn(out.shape[0], out.shape[1], out.shape[-1])).sum().backward()
    return [x.grad for x in leaves]


def test_a_self_read_with_no_write_strength_has_a_zero_decay_gradient(float64):
    """q = k unit and beta = 1: o_t = v_t, so the decay's gradient is 0 though its write and erasure paths are not."""
    torch.manual_seed(0)
    for n in (32, 128):
        k = _unit(torch.randn(8, 16, n))
        v = torch.randn(8, 16, n)
        decay = 0.9 + 0.1 * torch.rand(8, 16, n)
        *_, d_decay, _ = _scan(k, k, v, decay, torch.ones(8, 16))
        generic = _scan(_unit(torch.randn(8, 16, n)), k, v, decay, torch.sigmoid(torch.randn(8, 16)))[3]
        assert rms(d_decay) < 1e-12 and rms(generic) > 1e-3, n


def test_a_repeated_pair_with_beta_one_and_capped_decay_has_a_zero_beta_gradient_after_the_first_write(float64):
    """k_t = k_0, v_t = v_0, beta = 1, decay 1: the prediction error v - X^T k is 0 from t = 1 on."""
    torch.manual_seed(0)
    n = 32
    for T in (16, 64):
        k = _unit(torch.randn(4, 1, n)).expand(4, T, n).contiguous()
        v = torch.randn(4, 1, n).expand(4, T, n).contiguous()
        *_, d_beta = _scan(_unit(torch.randn(4, T, n)), k, v, torch.ones(4, T, n), torch.ones(4, T))
        assert rms(d_beta[:, 1:]) < 1e-12 and rms(d_beta[:, :1]) > 1e-3, T


def test_the_delta_rule_states_the_write_erasure_premise_for_its_key_beta_and_decay_gradients():
    from tests.test_liveness import delta_graph
    assert "write/erasure path noncancellation" in stated(delta_graph(True, "channel", True))
    for claim in ("delta_rule_backward_key", "delta_rule_backward_beta", "delta_rule_backward_decay"):
        assert "write/erasure path noncancellation" in conditions(claim), claim


# ----- delta rule: the query and value gradients need the memory and the contraction ------------------------------

def _read_gradients(q, k, v, beta):
    from tensor_engine.torch_ops import delta_rule
    q, v = q.clone().requires_grad_(True), v.clone().requires_grad_(True)
    out = delta_rule(q, k, v, decay=None, beta=beta, erase=True)
    (out * torch.randn_like(out)).sum().backward()
    return q.grad.pow(2).mean().item(), v.grad[:, 0].pow(2).mean().item()


def test_parallel_unit_keys_under_erasure_shrink_the_value_gradient_and_theta_three_grows_the_query_gradient(float64):
    """Erasing a parallel key (Phi k = (1 - theta)^(t-s) k, theta = 1) drops the first value's gradient against the
    non-erasing scan's exact Phi = I; theta = 3 outside the contraction grows it like 4^T."""
    torch.manual_seed(0)
    from tensor_engine.torch_ops import delta_rule
    for dk in (32, 128):
        q = _unit(torch.randn(8, 16, 1, dk))
        v = torch.randn(8, 16, 1, 32)
        parallel = _unit(torch.randn(8, 1, 1, dk)).expand(8, 16, 1, dk).contiguous()
        _, erased = _read_gradients(q, parallel, v, None)
        value = v.clone().requires_grad_(True)
        (delta_rule(q, parallel, value, None, None, erase=False) * torch.randn(8, 16, 1, 32)).sum().backward()
        assert value.grad[:, 0].pow(2).mean().item() / erased > 8, dk
    grown = []
    for T in (4, 8, 12):
        k = _unit(torch.randn(4, 1, 1, 64)).expand(4, T, 1, 64).contiguous()
        grown.append(_read_gradients(_unit(torch.randn(4, T, 1, 64)), k, torch.randn(4, T, 1, 16),
                                     torch.full((4, T, 1), 3.0))[0])
    assert grown[1] / grown[0] > 20 and grown[2] / grown[1] > 20, grown


def test_the_delta_rule_states_the_memory_and_contraction_premises_behind_its_query_and_value_gradients():
    from tests.test_liveness import delta_graph
    names = stated(delta_graph(True, "channel", True))
    for claim in ("delta_rule_backward_query", "delta_rule_backward_value"):
        assert {"effective memory", "erasure within its contraction"} <= set(conditions(claim)), claim
    assert {"effective memory", "erasure within its contraction"} <= names


# ----- delta rule: the readout moment's aligned reading -------------------------------------------------------------

def test_a_value_change_independent_of_the_scores_moves_the_read_like_the_root_of_the_memory(float64):
    """Term 0 reads the count T; a change independent of q, k gives T^1/2 (term 1)."""
    from tensor_engine.torch_ops import delta_rule
    gen = torch.Generator().manual_seed(0)
    n, ratios = 32, []
    for T in (64, 1024):
        q, k = (torch.randn(4, T, 1, n, generator=gen) / n ** 0.5 for _ in range(2))
        v = torch.randn(4, T, 1, n, generator=gen)
        dv = 1e-3 * torch.randn(4, T, 1, n, generator=gen)
        ratios.append(rms(delta_rule(q, k, v + dv, None, None, erase=False)
                          - delta_rule(q, k, v, None, None, erase=False)) / rms(dv))
    slope = math.log(ratios[1] / ratios[0]) / math.log(1024 / 64)
    assert 0.4 < slope < 0.6, (ratios, slope)


def test_the_readout_moment_conditions_name_the_scores_and_the_trained_memory():
    assert {"uncorrelated scores", "trained memory alignment"} <= set(conditions("delta_rule_readout_moment"))


# ----- shortconv ----------------------------------------------------------------------------------------------------

def test_zero_sum_taps_annihilate_a_change_shared_by_every_position(float64):
    """A difference filter on a change constant over positions: 0 once the window fills; random taps attain it."""
    from tensor_engine.primitives.shortconv import short_conv
    gen = torch.Generator().manual_seed(0)
    K = 4
    for n, T in ((64, 16), (256, 64)):
        x = torch.randn(4, T, n, generator=gen)
        dx = (1e-3 * torch.randn(n, generator=gen)).expand(4, T, n)
        zero_sum = torch.zeros(n, K)
        zero_sum[:, 0], zero_sum[:, 1] = 2 ** -0.5, -(2 ** -0.5)
        random = torch.randn(n, K, generator=gen) / K ** 0.5
        change = lambda w: short_conv(x + dx, w) - short_conv(x, w)
        assert rms(change(zero_sum)[:, K - 1:]) < 1e-12 and rms(change(random)[:, K - 1:]) > 1e-4 * rms(dx), n


def test_the_short_convolution_states_window_noncancellation_at_a_fixed_kernel():
    from tensor_engine.primitives.shortconv import conformance_graph
    assert "trained window noncancellation" in stated(conformance_graph())
    assert {"tap independence", "trained window noncancellation"} <= set(conditions("shortconv_window"))


# ----- add / bias / gain: change terms that tie --------------------------------------------------------------------

def test_tied_summand_changes_cancel(float64):
    from tensor_engine import torch_ops
    from tensor_engine.primitives.add import Add
    torch.manual_seed(0)
    for n in (256, 4096):
        h, dh = torch.randn(64, n), torch.randn(64, n) / n ** 0.5
        sum0, sum1 = (Add.run(None, None, [a, b], None, None) for a, b in ((h, -h), (h + dh, -h - dh)))
        dbias = torch.randn(n) / n ** 0.5
        x = torch.randn(64, n)
        bias = torch_ops.bias(x - dbias, torch.zeros(n) + dbias) - torch_ops.bias(x, torch.zeros(n))
        assert rms(dh) > 0 and rms(sum1 - sum0) < 1e-12 and rms(bias) < 1e-12, n


def test_a_gain_change_whose_two_terms_tie_cancels(float64):
    """dx (w + dw) = -x dw: dx w + x dw + dx dw = 0 while each term is at its factors' scale."""
    from tensor_engine import torch_ops
    torch.manual_seed(0)
    for n in (256, 4096):
        x, w, dw = torch.randn(64, n), torch.ones(n), torch.randn(n) / n ** 0.5
        dx = -x * dw / (w + dw)
        dy = torch_ops.gain(x + dx, w + dw) - torch_ops.gain(x, w)
        assert rms(dx) > 0.1 * rms(x) * rms(dw) and rms(dy) < 1e-12, n


def test_add_bias_and_gain_derivations_state_that_their_change_terms_are_not_anti_aligned():
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W")
    y = g.gain(g.bias(g.add(h, g.linear(h, d, "V"), "s"), "b", zero_init=False), "gain", (d,))
    g.loss(g.linear(y, g.dim("out"), "O"))
    assert "change terms not anti-aligned" in stated(g)
    assert {"change terms not anti-aligned"} <= set(conditions("add_bound")) & set(conditions("gain_delta"))
    assert {"product change moments", "multiplier scale bounds"} <= set(conditions("gain_delta"))


# ----- depth read's mean ---------------------------------------------------------------------------------------------

def test_a_shared_component_makes_the_mean_of_the_sources_exceed_their_root_scale(float64):
    torch.manual_seed(0)
    excess = {}
    for sources in (16, 256):
        shared = torch.randn(1, 512)
        for label, values in (("independent", torch.randn(sources, 512)),
                              ("shared", 0.7 * shared + 0.7 * torch.randn(sources, 512))):
            excess[label, sources] = rms(values.mean(0)) * sources ** 0.5 / rms(values)
    assert all(excess["independent", s] < 1.2 for s in (16, 256)), excess
    assert excess["shared", 16] > 2.5 and excess["shared", 256] > 3 * excess["shared", 16], excess


def test_the_depth_read_derivation_states_uncorrelated_sources():
    from tensor_engine.primitives.depth_read import attnres_graph
    assert "uncorrelated depth sources" in stated(attnres_graph(zero_init=True), init_independent_of=("depth",))
    assert "uncorrelated depth sources" in conditions("depthmix_mean")


# ----- sde steps -----------------------------------------------------------------------------------------------------

def test_the_step_count_is_not_duration_over_batch_past_one_step():
    D = 2 ** 12
    for B in (2 ** 14, 2 ** 15):
        steps = math.ceil(D / B)
        assert steps == 1 and steps > 2 * D / B, B


def test_the_schedule_states_at_least_one_step():
    from tensor_engine.calculus import Elementwise
    from tensor_engine.sde import TrainingScale, schedule
    scheduled = schedule(Elementwise(memory_class="fixed"), TrainingScale.weak_force(), betas=(0.2, 1e-5))
    assert "at least one step" in {a.name for a in scheduled.assumes}
    assert {"at least one step"} <= set(conditions("sde_steps")) & set(conditions("sde_filter_partial_sum"))


# ----- stochastic rounding -------------------------------------------------------------------------------------------

def test_below_the_normal_range_the_executed_rounding_variance_exceeds_the_formula():
    """float32 x = 2^-100 against fp16: c = x / spacing = 2^-76 is finer than the executed draw's 2^-53 grid."""
    from tensor_engine.formats import FP16
    from tensor_engine.precision import rounding
    x = torch.tensor([2.0 ** -100], dtype=torch.float32)
    magnitude, low, spacing = (v.item() for v in rounding.grid(x, FP16))
    c, h = Fraction(magnitude - low) / Fraction(spacing), Fraction(spacing)
    assert (c * 2 ** 53).denominator != 1
    p_executed = Fraction(math.ceil(c * 2 ** 53), 2 ** 53)       # P(U < c), U uniform on {k 2^-53}
    mean = p_executed * h
    executed = p_executed * (1 - p_executed) * h * h + (mean - Fraction(magnitude)) ** 2
    assert math.isclose(executed / Fraction(rounding.rounding_variance(x, FP16).item()), 2 ** 23, rel_tol=1e-9)


def test_the_rounding_claim_is_conditional_on_normal_range_storage():
    assert "normal-range storage" in conditions("stochastic_rounding_variance")


# ----- keymask / route -----------------------------------------------------------------------------------------------

def test_a_top_k_reselection_swaps_visible_keys_so_the_visible_change_is_unbounded(float64):
    from tensor_engine.primitives.keymask import keymask
    gen = torch.Generator().manual_seed(0)
    for T in (12, 24):
        s, selector = torch.randn(2, 3, T, T, generator=gen), torch.randn(2, 1, T, T, generator=gen)
        ds, dselector = 1e-2 * torch.randn(2, 3, T, T, generator=gen), 0.5 * torch.randn(2, 1, T, T, generator=gen)
        before = keymask(s, "topk", count=3, selector=selector)
        after = keymask(s + ds, "topk", count=3, selector=selector + dselector)
        kept = torch.isfinite(before) & torch.isfinite(after)
        swapped = torch.isfinite(before) ^ torch.isfinite(after)
        assert torch.allclose((after - before)[kept], ds[kept]) and swapped.any(), T


def test_the_keymask_and_route_derivations_state_their_premises():
    from tests.rulecheck_differential_shared import route_graph
    from tests.step_constants_cases import _keymasked_attention
    assert "selection fixed over a step" in stated(_keymasked_attention("topk", count=2))
    assert "spread routing weights" in stated(route_graph())
    assert "selection fixed over a step" in conditions("keymask_restriction")
    assert "spread routing weights" in conditions("route_backward_values")


def test_a_sharpened_router_concentrates_the_value_gradients_above_the_spread_reading(float64):
    """The values' gradient c w_e g has mean square (k/N) mean(w^2) |g|^2: spread weights w = 1/k read it, one weight ~ 1
    gives k times that."""
    from tensor_engine.torch_ops import route
    gen = torch.Generator().manual_seed(0)
    N, D, P = 64, 16, 128
    for k in (4, 16):
        gout = torch.randn(P, D, generator=gen)
        measured = {}
        for label, scores in (("spread", 1 + 0.1 * torch.rand(P, N, generator=gen)),
                              ("sharp", torch.cat([torch.ones(P, 1), 1e-6 * torch.ones(P, N - 1)], 1))):
            values = torch.randn(P, N, D, generator=gen).requires_grad_(True)
            (route(scores, values, k) * gout).sum().backward()
            measured[label] = values.grad.pow(2).mean().item() / (k / N / k ** 2 * gout.pow(2).mean().item())
        assert 0.9 < measured["spread"] < 1.2 and measured["sharp"] > 0.6 * k, (k, measured)

# ----- a read tensor's forward scale counts only where ATTAINS attains it (`solve.attained_forward`) -------------------

def _grown_read(pretrained: bool) -> Graph:
    """tanh(W x + b) with W and b zero-init: the tanh's input has only grown parts (`bias` / `linear` forward 'grown',
    upper_only in ATTAINS: exactly 0 at init); pretrained: both frozen, so it has no change either."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    b = g.bias(g.linear(x, g.dim("hidden", width=1), "W_in", zero_init=True), "b", zero_init=True)
    g.loss(g.linear(g.act(b, "tanh", "a"), g.dim("out"), "W_out"))
    if pretrained:
        g.freeze("W_in", "b", pretrained=True)
    return g


def _read_of_b(d):
    (read,) = [r for r in d.reads if r.tensor == "b"]
    return read


def test_grown_forward_term_is_not_attained_at_init_executed():
    """The table's reason holds through the shipped ops: at the engine's init the tanh's input is exactly zero at two
    widths, while the derived forward scale of it (its grown terms) is Theta(1)."""
    assert attains_table()["bias", "forward", "add_forward", 1, "grown"][0] == "upper_only"
    graph = _grown_read(False)
    d = derive_for(graph, ADAM)
    assert d.forward["b"] == ONE
    for width in (64, 256):
        torch.manual_seed(0)
        model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"in": 8, "hidden": 64, "out": 4},
                                                                  {"width": width / 64}, {})).double()
        x = torch.randn(4, 3, 8, dtype=torch.float64)
        recorded = model(None, record=True, inputs={"x": x})[1]
        assert recorded["b"][0].shape[-1] == width
        assert recorded["b"][0].abs().max().item() == 0.0
        assert recorded["a"][0].abs().max().item() == 0.0


def test_unattained_forward_supports_no_read():
    """The derivation no longer reads that forward scale as attained: the read's attained scale is its change's alone,
    and without an attained change (pretrained, frozen) the read is open in the nondegenerate-reads statement."""
    d = derive_for(_grown_read(False), ADAM)
    read = _read_of_b(d)
    assert read.enforced and read.forward_attained
    assert "b" not in d.attained_forward()
    assert read.attained_scale(d) == d.attained_delta["b"] + read.gain

    frozen = derive_for(_grown_read(True), ADAM)
    read = _read_of_b(frozen)
    assert frozen.delta["b"] is None and frozen.forward["b"] == ONE
    assert "b" not in frozen.attained_forward()
    assert read.attained_scale(frozen) is None
    assert frozen.regimes()[read] == "unknown"
    (statement,) = [s for s in frozen.stated if s.name == "nondegenerate reads"]
    assert "open: b (read by a)." in statement.statement

# ----- round_nearest_stall: the move constant is tight; its move part needs a normal partial sum ---------------------

_FORMATS = ((FP16, torch.float16), (BF16, torch.bfloat16))


def _rounds_to(w: float, d: float, dtype) -> float:
    """One round-to-nearest-even of the exact w + d into ``dtype`` (float64 holds w + d exactly here)."""
    return (torch.tensor(w, dtype=torch.float64) + d).to(dtype).item()


@pytest.mark.parametrize("fmt, dtype", _FORMATS, ids=lambda f: getattr(f, "name", ""))
@pytest.mark.parametrize("e", (0, 7))
def test_round_nearest_move_threshold_is_tight_at_a_power_of_two(fmt, dtype, e):
    """At w = 2^e every 0 < d < move u|w| is absorbed (the Lean tightness conjunct), just above it the sum moves."""
    move, u, w = float(ROUND_NEAREST_STALL.value("move")), float(fmt.unit_roundoff), 2.0 ** e
    for share in (0.51, 0.75, 0.99):
        d = share * move * u * w
        assert _rounds_to(w, d, dtype) == w and stays(fmt, w, d)
    d = 1.01 * move * u * w
    assert _rounds_to(w, d, dtype) != w and not stays(fmt, w, d)


@pytest.mark.parametrize("fmt, dtype", _FORMATS, ids=lambda f: getattr(f, "name", ""))
@pytest.mark.parametrize("below", (4, 64))
def test_round_nearest_move_fails_on_a_subnormal_partial_sum(fmt, dtype, below):
    """A subnormal w absorbs a term of 4 move u|w|, so the swamping readers state `NORMAL_PARTIAL_SUMS`."""
    w = float(fmt.min_normal) / below
    d = 4 * float(ROUND_NEAREST_STALL.value("move")) * float(fmt.unit_roundoff) * w
    assert w != 0 and _rounds_to(w, d, dtype) == w and stays(fmt, Fraction(w), Fraction(d))
    assert "normal partial sums" in conditions("round_nearest_stall")
    errors = accumulation_errors(derive(mlp(2)), fmt, "nearest")
    assert errors and all(NORMAL_PARTIAL_SUMS in e.stated for e in errors if e.swamping is not None)
    assert all(NORMAL_PARTIAL_SUMS not in e.stated for e in accumulation_errors(derive(mlp(2)), fmt, "stochastic"))


# ----- fixed_sum_annihilation: an upper bound only; zero-sum columns can annihilate a nonzero deviation ------------

def _rms(t: torch.Tensor) -> float:
    return t.pow(2).mean().sqrt().item()


@pytest.mark.parametrize("d", (256, 4096))
def test_fixed_sum_annihilation_is_not_attained(d):
    """Three streams, deviation (e, -e, 0), a change with zero column sums orthogonal to it: the mix's change is 0."""
    torch.manual_seed(0)
    m, e = torch.randn(1, d, dtype=torch.float64), torch.randn(1, d, dtype=torch.float64)
    x = m + torch.cat([e, -e, torch.zeros_like(e)])
    mixing = torch.full((3, 3), 1 / 3, dtype=torch.float64)
    change = 0.1 * torch.tensor([[1., 1., 1.], [1., 1., 1.], [-2., -2., -2.]], dtype=torch.float64)
    dy = torch_ops.mix_streams(mixing + change, x) - torch_ops.mix_streams(mixing, x)
    deviation = x - x.mean(0, keepdim=True)
    assert _rms(change) > 0.1 and _rms(deviation) > 0.5
    assert _rms(dy) < 1e-12 * _rms(change) * _rms(deviation)
    assert FIXED_SUM_ANNIHILATION.unattained and FIXED_SUM_ANNIHILATION.bounds is Bounds.UPPER


@pytest.mark.parametrize("n", (3, 8))
def test_fixed_sum_annihilation_bound_holds_executed(n):
    """The Cauchy-Schwarz conjunct on the executed mix: ms(dM X) <= n^2 ms(dM) ms(X - mean) for zero-sum columns."""
    torch.manual_seed(1)
    for _ in range(20):
        change = torch.randn(n, n, dtype=torch.float64)
        change -= change.mean(0, keepdim=True)
        x = torch.randn(n, 64, dtype=torch.float64) + torch.randn(1, 64, dtype=torch.float64)
        dy = torch_ops.mix_streams(change, x)
        deviation = x - x.mean(0, keepdim=True)
        assert _rms(dy) ** 2 <= n ** 2 * _rms(change) ** 2 * _rms(deviation) ** 2


def test_fixed_sum_mix_change_is_read_unattained():
    """The eps = 0 mHC stack's stream mixing: its change is bounded, no longer read attained."""
    d = derive(multi_stream(blocks=1, eps=0.0))
    assert d.delta["mixed0"] is not None and d.attained_delta["mixed0"] is None

SIZES = (256, 4096)


def _ms(t):
    return t.double().pow(2).mean().item()


# ----- act_lipschitz: upper only ------------------------------------------------------------------------------------

def test_act_lipschitz_change_vanishes_on_a_relu_input_shifted_negative():
    """relu(x + d) - relu(x) = 0 for x < -1 and |d| < 1, so its [dx] is not attained; the derivation leaves the
    activations out of the non-laziness desideratum."""
    gen = torch.Generator().manual_seed(0)
    for n in SIZES:
        x = -1 - torch.rand(64, n, generator=gen, dtype=torch.float64)
        d = torch.randn(64, n, generator=gen, dtype=torch.float64) / n ** 0.5
        assert _ms(d) > 0.5 / n and _ms(torch_ops.act(x + d, "relu") - torch_ops.act(x, "relu")) == 0
    assert ACT_LIPSCHITZ.unattained and formalization_map._demoted(ACT_LIPSCHITZ, "rule", frozenset()) == "rule"
    d = derive_for(zoo.mlp(2, "relu", biases=False), ADAM)
    assert {"h0", "h1"} <= set(d.exempt)


# ----- lerp_delta: upper only, its products' moments a stated premise ------------------------------------------------

def _lerp(a, b, w):
    return Lerp.run(None, None, [a, b], w, None)


def test_lerp_delta_aliased_ends_do_not_change_with_the_weight():
    gen = torch.Generator().manual_seed(1)
    for n in SIZES:
        a = torch.randn(64, n, generator=gen, dtype=torch.float64)
        w, dw = torch.full((n,), 0.5, dtype=torch.float64), torch.randn(n, generator=gen, dtype=torch.float64)
        assert _ms(dw) * _ms(a) > 0.5 and _ms(_lerp(a, a, w + dw) - _lerp(a, a, w)) == 0
    assert LERP_DELTA.unattained
    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    y = g.lerp(x, x, "y", "w")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    der = derive_for(g, ADAM)
    assert "y" in der.exempt and der.attained_delta.get("y") is None


def test_lerp_delta_upper_bound_reads_product_moments_under_the_stated_premise():
    """ms(w db) grows like n against ms(w) ms(db) = 1 for a weight and change on one entry: even the upper bound's
    scale reading needs `product change moments`, which every lerp logs."""
    for n in SIZES:
        a, b = (torch.zeros(1, n, dtype=torch.float64) for _ in range(2))
        spike = torch.zeros(n, dtype=torch.float64)
        spike[0] = n ** 0.5
        change = _lerp(a, b + spike, spike) - _lerp(a, b, spike)
        assert _ms(spike) == pytest.approx(1) and _ms(change) == pytest.approx(n)
    assert "product change moments" in formalization_map.conditions(LERP_DELTA)
    g = Graph()
    d = g.dim("d", width=1)
    y = g.lerp(g.input("a", d, encoding="dense"), g.input("b", d, encoding="dense"), "y", "w")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    assert "product change moments" in {s.name for s in derive_for(g, ADAM).stated}


# ----- gain_param_gradient: upper only -----------------------------------------------------------------------------

def test_gain_param_gradient_coherent_term_over_reads_random_sign_inputs():
    """The coherent term K x m over-reads a random-sign x by sqrt(K); the gains' updates are then not attained."""
    gen = torch.Generator().manual_seed(2)
    ratios = []
    for k in SIZES:
        x = torch_ops.norm(torch.randn(k, 64, generator=gen, dtype=torch.float64), (1,))
        w = torch.ones(64, dtype=torch.float64, requires_grad=True)
        dy = 1.0 + torch.randn(k, 64, generator=gen, dtype=torch.float64)
        (torch_ops.gain(x, w) * dy).sum().backward()
        ratios.append(_ms(w.grad) / (k * k * _ms(x)))       # against the coherent reading (K x m)^2, m = 1
    assert ratios[1] < ratios[0] / 8 and ratios[0] < 0.05      # falls like 1 / K
    assert GAIN_PARAM_GRADIENT.unattained
    der = derive_for(zoo.prenorm_mlp_stack(gain=True, final_gain=True), ADAM)
    weak, _ = unattained_gradients(der.graph, der.assumptions, set())
    gains = {op.param.name for op in der.graph.ops if op.kind in ("gain", "norm") and op.param is not None}
    assert gains and gains <= weak


# ----- nGPT stream gradient: its own claim, attained under `bounded radial share` -----------------------------------

def test_normalized_residual_stream_gradient_drops_a_radial_output_gradient():
    gen = torch.Generator().manual_seed(3)
    for n in SIZES:
        x = torch.randn(8, n, generator=gen, dtype=torch.float64)
        x = (x / x.pow(2).mean(-1, keepdim=True).sqrt()).requires_grad_(True)
        b = torch.randn(8, n, generator=gen, dtype=torch.float64)
        out = torch_ops.normalized_residual(x, b, torch.full((n,), 0.05, dtype=torch.float64), 1.0)
        (dx_random,) = torch.autograd.grad(out, x, torch.randn(out.shape, generator=gen, dtype=torch.float64),
                                           retain_graph=True)
        (dx_radial,) = torch.autograd.grad(out, x, out.detach())
        assert _ms(dx_random) > 0.8 and _ms(dx_radial) < 1e-20
    premise = "bounded radial share"
    for claim in (NORMALIZED_RESIDUAL_STREAM_BACKWARD, NORMALIZED_RESIDUAL_BACKWARD):
        assert premise in formalization_map.conditions(claim) and formalization_map._demoted(claim, "rule", frozenset()) == formalization_map.CONDITIONAL
    graph = zoo.deep_transformer(stream="normalized")
    residual = next(op for op in graph.ops if op.kind == "residual")
    assert premise in {s.name for s in primitives.of(residual).stated(residual)}
    assert premise in {s.name for s in derive_for(graph, ADAM).stated}


# ----- upper bounds the solver reads attained on delta / backward: each rests on a stated premise (or is upper only) --

def _w5_ms(t):
    return t.double().pow(2).mean().item()


def _w5_vjp(f, x, dy):
    x = x.detach().clone().requires_grad_(True)
    f(x).backward(dy)
    return x.grad


def _w5_stated(graph):
    return {s.name for s in derive_for(graph, ADAM).stated}


def test_softplus_gradient_falls_below_its_bound_on_a_drifting_input():
    """softplus' = sigmoid vanishes on a pre-activation drifting negative (sqrt_softplus' on one drifting positive),
    so [g] of `act_softplus_backward` is attained only under the stated O(1) Gaussian input."""
    gen = torch.Generator().manual_seed(0)
    for fn, sign, below in (("softplus", -1, 1e-7), ("sqrt_softplus", 1, 0.04)):
        ratios = []
        for n in (64, 1024):
            x = torch.full((8, n), sign * 2 * math.log(n), dtype=torch.float64)
            dy = torch.randn(8, n, generator=gen, dtype=torch.float64)
            ratios.append(_w5_ms(_w5_vjp(lambda t: torch_ops.act(t, fn), x, dy)) / _w5_ms(dy))
        assert ratios[0] < below and ratios[1] < ratios[0] / 1.5, (fn, ratios)
    claim = formalization_map.CLAIMS["act_softplus_backward"]
    assert ACT_GRADIENT_INDEPENDENCE.name in formalization_map.conditions(claim)
    for fn in ("softplus", "sqrt_softplus"):     # no other activation states it here
        assert ACT_GRADIENT_INDEPENDENCE.name in _w5_stated(zoo.mlp(2, fn))


def test_softmax_logit_gradient_vanishes_for_values_concentrated_on_their_mean():
    """p_k (v_k - out) = 0 when the values (pool) or the output gradient (feature softmax) are constant along the
    slots, and a sink keeps only p_sink of a constant gradient: `block_softmax_derivative` is attained only under the
    spread / noncancelling premises each user states."""
    gen = torch.Generator().manual_seed(1)
    for r in (4, 16):
        values = torch.randn(2, 4, 8, generator=gen, dtype=torch.float64).repeat_interleave(r, dim=1)
        logits = torch.randn(2, 4 * r, 8, generator=gen, dtype=torch.float64)
        dz = _w5_vjp(lambda z: pool_op(values, z, r), logits, torch.randn(2, 4, 8, generator=gen, dtype=torch.float64))
        assert _w5_ms(dz) < 1e-28
    for n in (16, 256):
        dy = torch.randn(4, 1, generator=gen, dtype=torch.float64).expand(4, n)
        dz = _w5_vjp(lambda z: torch.softmax(z, -1), torch.randn(4, n, generator=gen, dtype=torch.float64), dy)
        assert _w5_ms(dy) > 0.1 and _w5_ms(dz) < 1e-28
    shrunk = []
    for keys in (16, 256):
        scores = 0.1 * torch.randn(2, 1, keys, keys, generator=gen, dtype=torch.float64)
        ds = _w5_vjp(lambda s: sink_softmax_op(s, torch.zeros(1, dtype=torch.float64)), scores,
                     torch.ones(2, 1, keys, keys, dtype=torch.float64))
        shrunk.append(_w5_ms(ds) * keys ** 2)      # over its reading v - keys: ms ~ keys^-2
    assert shrunk[0] < 0.01 and shrunk[1] < shrunk[0] / 100, shrunk
    claim = formalization_map.CLAIMS["block_softmax_derivative"]
    assert {"spread pooling", "spread attention", "spread feature softmax"} <= set(formalization_map.conditions(claim))
    assert "spread pooling" in _w5_stated(pool_graph())
    assert "spread attention" in _w5_stated(sink_graph())
    assert "spread feature softmax" in _w5_stated(moe_block("softmax", shared_act="softplus", normalize=False))


def test_a_uniform_mixing_annihilates_a_stream_change_summing_to_zero_over_the_streams():
    """At init the Sinkhorn mixing is uniform: it passes the streams' mean and annihilates their deviation, so the
    transported change (and the gradient M g) of `column_substochastic_transport` is attained only for a nonzero sum
    over the streams (stated)."""
    gen = torch.Generator().manual_seed(2)
    mixing = torch_ops.sinkhorn(torch.zeros(4, 4, dtype=torch.float64), 20, 1e-6)
    for d in (16, 256):
        change = torch.randn(4, d, generator=gen, dtype=torch.float64)
        deviation = change - change.mean(0, keepdim=True)
        assert _w5_ms(deviation) > 0.5 and _w5_ms(torch_ops.mix_streams(mixing, deviation)) < 1e-28
        assert _w5_ms(_w5_vjp(lambda s: torch_ops.mix_streams(mixing, s), change, deviation)) < 1e-28
    assert STREAM_SUM_CARRIED.name in formalization_map.conditions(formalization_map.CLAIMS["column_substochastic_transport"])
    assert STREAM_SUM_CARRIED.name in _w5_stated(hyper_conformance_graph())


def test_an_iterated_sinkhorn_barely_moves_its_column_sums():
    """The mixing's change reaches the streams' mean only through its column sums (eps + change in
    `hyper_stream_deviation`): a doubly centred logit change at uniform logits moves them only to second order (any
    iters), and a 20-step Sinkhorn leaves a generic change's below 1e-6 eps |dM|. Read as an upper bound only."""
    gen = torch.Generator().manual_seed(4)
    eps = 1e-3
    for n in (4, 8):
        a = torch.randn(n, n, generator=gen, dtype=torch.float64)
        centred = a - a.mean(0, keepdim=True) - a.mean(1, keepdim=True) + a.mean()
        uniform = torch.zeros(n, n, dtype=torch.float64)
        for iters in (1, 2):
            shares = []
            for step in (1e-2, 1e-3):
                dm = torch_ops.sinkhorn(step * centred, iters, eps) - torch_ops.sinkhorn(uniform, iters, eps)
                shares.append((dm.sum(0).abs().max() / (eps * dm.abs().max())).item())
            assert shares[0] < 0.05 and shares[1] < shares[0] / 5, (n, iters, shares)
        start = torch.randn(n, n, generator=gen, dtype=torch.float64)
        dm = (torch_ops.sinkhorn(start + 1e-2 * torch.randn(n, n, generator=gen, dtype=torch.float64), 20, eps)
              - torch_ops.sinkhorn(start, 20, eps))
        assert dm.abs().max() > 1e-4 and dm.sum(0).abs().max() < 1e-6 * eps * dm.abs().max()
    claim = formalization_map.CLAIMS["hyper_stream_deviation"]
    assert claim.unattained and not formalization_map.read_past_bound(claim)


def test_keys_that_agree_leave_the_depth_weights_unchanged_by_a_query_step():
    """Sources that are positive multiples of one vector have one RMS-normalised key, so a query change moves every
    logit alike and no weight: the weights' change of `depthmix_spread_weights` is attained only for logit changes
    varying over the sources (stated in `query update as a readout`)."""
    gen = torch.Generator().manual_seed(5)
    for d in (16, 256):
        base = torch.randn(2, 1, 1, d, generator=gen, dtype=torch.float64)
        stack = base * torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float64).reshape(1, 1, 4, 1)
        stack = stack.expand(2, 3, 4, d)       # (batch, T, sources, d)
        query = torch.zeros(d, dtype=torch.float64)
        step = torch.randn(d, generator=gen, dtype=torch.float64)
        moved = depth_read_op(stack, query + step) - depth_read_op(stack, query)
        assert _w5_ms(stack - stack.mean(2, keepdim=True)) > 0.1 and _w5_ms(moved) < 1e-20
    assert "query update as a readout" in formalization_map.conditions(formalization_map.CLAIMS["depthmix_spread_weights"])
    assert "query update as a readout" in _w5_stated(attnres_graph())


def test_rms_norm_gradient_vanishes_for_a_radial_output_gradient():
    """u = lambda x gives dx = u (eps / (ms + eps)) / r: the attained reading of `rms_norm_backward` (read wherever a
    statistic has two entries) rests on `bounded radial share`."""
    gen = torch.Generator().manual_seed(6)
    for n in (64, 1024):
        x = torch.randn(8, n, generator=gen, dtype=torch.float64)
        assert _w5_ms(_w5_vjp(lambda t: torch_ops.norm(t, (-1,)), x, 3 * x)) < 1e-20
        assert _w5_ms(_w5_vjp(lambda t: torch_ops.norm(t, (-1,)), x, torch.randn(8, n, generator=gen,
                                                                                  dtype=torch.float64))) > 0.5
    for kind in ("rms", "l2"):
        assert BOUNDED_RADIAL_SHARE.name in formalization_map.conditions(formalization_map.CLAIMS[f"{kind}_norm_backward"])
    assert BOUNDED_CENTRED_SHARE.name in formalization_map.conditions(formalization_map.CLAIMS["layer_norm_backward"])
    assert BOUNDED_RADIAL_SHARE.name in _w5_stated(zoo.transformer())
