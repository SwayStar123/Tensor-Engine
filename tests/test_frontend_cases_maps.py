"""Value-changing elementwise maps (`tests/frontend_cases_maps.py`) trace to the rules of an equal form the engine
already traced, with the exponent law their reading rests on stated, or are refused with their reason."""
import re

import pytest
import torch

from tensor_engine import ADAM, derive_for, trace
from tensor_engine.errors import FrontendError
from tensor_engine.exponents import ONE
from tests.cached import cache
from tests.frontend_cases_maps import (AXES, NORMALISED_MISUSES, ClampedIds, Decay, Gated, LogVariance, Modulate,
                                       Normalised, PrefixDecay, Stacked, TiedGated, cancelling_example,
                                       growing_positions_example, ids_example, modulate_example,
                                       out_of_range_ids_example, tokens_example)
from tests.test_frontend_cases import rendered

TOKENS = {"x": "BTF"}
UNBOUNDED = "derives neither a bounded range nor a sub-Gaussian law at init for its input b.bias"


@cache
def derived(build, form, layouts=(("x", "BTF"),), example=tokens_example):
    return derive_for(trace(lambda width: build(width, form), example, None, dict(layouts), axes=AXES).graph, ADAM)


def stated(d):
    return {s.name for s in d.stated}


def exp_scales(d):
    return {name: scale for name, scale in d.forward.items() if name.startswith("exp")}


@pytest.mark.parametrize("form", ["exp_softplus", "logsigmoid"])
def test_a_decay_of_a_normalised_input_has_the_rules_of_the_sigmoid_it_equals(form):
    """exp(-softplus(s)) = exp(logsigmoid(-s)) = sigmoid(-s), s a linear map of an RMSNorm output: sub-Gaussian at init
    (Gaussian given the norm's output, whose mean square its statistic bounds), so exp reads it under that law."""
    d = derived(Decay, form)
    assert rendered(d) == rendered(derived(Decay, "sigmoid"))
    assert "sub-Gaussian input at exp" in stated(d)
    assert "sub-Gaussian input at exp" not in stated(derived(Decay, "sigmoid"))


def test_mambas_decay_traces_with_its_output_at_the_scale_of_one():
    """exp(softplus(W h + dt_bias) * -exp(A_log)), dt_bias a spread init (added, not mapped), A_log constant."""
    d = derived(Decay, "faithful")
    assert set(exp_scales(d).values()) == {ONE}
    assert {"sub-Gaussian input at exp_1", "regular map of a constant parameter"} <= stated(d)


SPREADS = {"uniform": lambda n: torch.empty(n).uniform_(1.0, 16.0).log(), "width": lambda n: torch.randn(n) / n ** 0.5}


@pytest.mark.parametrize("spread", SPREADS)
def test_exp_of_a_parameter_with_a_spread_init_is_refused(spread):
    """A_log = log(Uniform(1, 16)) as Mamba-2 draws it, and a spread shrinking with width alike."""
    with pytest.raises(FrontendError, match=re.escape("exp of parameter 'A_log' requires a fixed O(1) initial "
                                                      "constant; its entries spread over")):
        trace(lambda width: Decay(width, "faithful", SPREADS[spread]), tokens_example, None, TOKENS, axes=AXES)


def test_exp_of_a_prefix_sum_over_fixed_positions_has_the_rules_of_the_prefix_product_it_equals():
    """exp(cumsum(l)) = cumprod(exp(l)), l = -sigmoid(.) in (-1, 0) over 4 positions: the sum lies in (-4, 0)."""
    d = derived(PrefixDecay, False, (("u", "BTF"),))
    assert rendered(d) == rendered(derived(PrefixDecay, True, (("u", "BTF"),)))
    assert "bounded input range at exp" in stated(d)


def test_a_prefix_sum_over_growing_positions_is_refused():
    with pytest.raises(FrontendError, match="cumsum along positions growing like n"):
        trace(PrefixDecay, growing_positions_example, None, {"u": "BTF"}, axes=AXES)


def test_exp_of_a_log_variance_head_reading_a_layer_norm_traces_on_its_sub_gaussian_law():
    assert "sub-Gaussian input at exp" in stated(derived(lambda width, _: LogVariance(width), None))


@pytest.mark.parametrize("build", [lambda width: LogVariance(width, random_gain=True), Stacked],
                         ids=["random_norm_gain", "stacked_maps"])
def test_exp_of_a_map_of_an_input_without_a_bounded_mean_square_is_refused(build):
    with pytest.raises(FrontendError, match=UNBOUNDED):
        trace(build, tokens_example, None, TOKENS, axes=AXES)


def test_a_linear_map_of_a_layer_norm_output_is_at_the_scale_of_one_under_the_engine_s_init():
    """The law is scale-free: exp reads it at its input's derived scale, which the init rule keeps at one (no
    calibrated band for a pre-activation RMS exists, so the exponent is checked, not a measurement)."""
    d = derived(lambda width, _: LogVariance(width), None)
    assert d.forward["b.bias"] == ONE and set(exp_scales(d).values()) == {ONE}


@pytest.mark.parametrize("form", NORMALISED_MISUSES)
def test_a_norm_output_without_its_mean_square_bound_is_refused_at_exp(form):
    """A join with or product by an unbounded tensor, a slice of the norm's dims, a sum over positions, a GroupNorm's
    or BatchNorm's statistic over positions or the batch, a weight tied across the norm: no bound on the input's mean
    square, so no sub-Gaussian law at exp (a random norm gain is refused above)."""
    bias = "b_1_bias" if form == "tied" else "b.bias"
    with pytest.raises(FrontendError, match="^" + re.escape("exp: exp: exp is Lipschitz and bounded only on a bounded "
                                                            f"input range, and the graph {UNBOUNDED[:-len('b.bias')]}"
                                                            f"{bias} (")):
        trace(lambda width: Normalised(width, form), tokens_example, None, TOKENS, axes=AXES)


MODULATE = (("x", "BTF"), ("c", "BF"))


@pytest.mark.parametrize("form", ["expand_as", "expand", "addcmul"])
def test_a_modulate_spelled_with_expand_or_addcmul_has_the_rules_of_its_broadcast(form):
    assert rendered(derived(Modulate, form, MODULATE, modulate_example)) == \
        rendered(derived(Modulate, "unsqueeze", MODULATE, modulate_example))


def test_expand_as_read_by_a_sum_is_refused():
    with pytest.raises(FrontendError, match="expand_as is traced as the broadcast it is where every use is an "
                                            "elementwise op"):
        trace(lambda width: Modulate(width, "expand_as_read"), modulate_example, None, dict(MODULATE), axes=AXES)


@pytest.mark.parametrize("form, equal", [("clamp", "relu6_rescaled"), ("clip_method", "relu6_rescaled"),
                                         ("hardtanh", "relu6_rescaled"), ("clamp_min", "relu_shifted"),
                                         ("clamp_max", "relu_reflected"), ("logsigmoid", "neg_softplus")])
def test_a_map_has_the_rules_of_the_composition_it_equals(form, equal):
    assert rendered(derived(Gated, form)) == rendered(derived(Gated, equal))


CLAMP_SPELLINGS = [("hardtanh_default", "clamp_unit"), ("hardtanh_min", "clamp_low"), ("hardtanh_max", "clamp_high"),
                   ("hardtanh_inplace", "clamp_unit"), ("hardtanh_inplace_keyword", "clamp_unit"),
                   ("hardtanh_", "clamp_unit"), ("hardtanh_module", "clamp_unit"), ("clamp_", "clamp_unit"),
                   ("torch_clamp_", "clamp_unit"), ("clip_", "clamp"), ("clamp_min_", "clamp_min"),
                   ("clamp_max_", "clamp_max")]


@pytest.mark.parametrize("use_export", [False, True], ids=["fx", "dynamo"])
@pytest.mark.parametrize("form, equal", CLAMP_SPELLINGS)
def test_a_clamp_spelling_has_the_rules_of_the_clamp_with_its_bounds(form, equal, use_export):
    """Omitted hardtanh bounds take its defaults (-1, 1), and an in-place clamp no other node reads is the clamp; the
    graph check compares values. Dynamo records a call's arguments as written (fx binds hardtanh's defaults)."""
    def derivation(name):
        return derive_for(trace(lambda width: Gated(width, name), tokens_example, None, TOKENS, axes=AXES,
                                use_export=use_export).graph, ADAM)
    assert rendered(derivation(form)) == rendered(derivation(equal))


@pytest.mark.parametrize("form", ["clamp_to_zero", "clamp_from_zero", "clamp_min_zero", "clamp_max_zero"])
def test_a_clamp_input_at_its_bound_keeps_torch_s_gradient(form):
    """Half the tokens put the gate exactly at a bound of 0 through a nonzero input, where torch's clamp passes no
    gradient; the graph check compares the gate's gradient there."""
    trace(lambda width: TiedGated(width, form), cancelling_example, None, TOKENS, axes=AXES)


@pytest.mark.parametrize("use_export", [False, True], ids=["fx", "dynamo"])
@pytest.mark.parametrize("form, writer", [("clamp_read", "clamp_"), ("hardtanh_read", "hardtanh")])
def test_an_in_place_clamp_another_node_reads_through_is_refused(form, writer, use_export):
    with pytest.raises(FrontendError, match=re.escape(f"({writer}) writes in place while another node reads it")):
        trace(lambda width: Gated(width, form), tokens_example, None, TOKENS, axes=AXES, use_export=use_export)


def test_a_clamp_with_a_tensor_bound_is_refused():
    with pytest.raises(FrontendError, match="clamp with a tensor bound has no scale rule"):
        trace(lambda width: Gated(width, "clamp_tensor"), tokens_example, None, TOKENS, axes=AXES)


@pytest.mark.parametrize("form", ["clamp", "clamp_keywords", "clip_functional"])
def test_a_clamp_of_token_ids_has_the_rules_of_the_lookup_it_equals_inside_the_vocabulary(form):
    """Traced on ids outside the vocabulary, so the clamp acts and the graph check runs on the ids it chose."""
    assert rendered(derived(ClampedIds, form, (("t", "BT"),), out_of_range_ids_example)) == \
        rendered(derived(ClampedIds, "plain", (("t", "BT"),), ids_example))
