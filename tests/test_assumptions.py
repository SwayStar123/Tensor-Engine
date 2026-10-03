"""Typed assumptions: strings are coerced to enums / fractions, unknown values raise, and every coerced field
equals and serialises as the string it replaces."""
from fractions import Fraction

import pytest

from tensor_engine import Assumptions, Beta, Coherence, GradientScale, Mono, Propagation, Structure, TrainingScale
from tensor_engine import rules
from tensor_engine.sde import Regime
from tensor_engine.solve import CHANNELS

STRING_FIELDS = ("update_alignment", "delta_propagation", "activation_alignment", "gradient_scale", "depth_alignment",
                 "local_depth_alignment", "prop_depth_alignment", "value_independence")


def test_rules_still_exports_assumptions():
    assert rules.Assumptions is Assumptions


def test_strings_are_coerced_to_enums():
    a = Assumptions(update_alignment="flat", delta_propagation="independent", activation_alignment="independent",
                    gradient_scale="init", depth_alignment="aligned", local_depth_alignment="independent",
                    structures=(("W", "sign"),))
    assert a.update_alignment is Structure.FLAT
    assert a.delta_propagation is Propagation.INDEPENDENT
    assert a.activation_alignment is Coherence.INDEPENDENT
    assert a.gradient_scale is GradientScale.INIT
    assert a.depth_alignment is Coherence.ALIGNED
    assert a.local_depth_alignment is Coherence.INDEPENDENT
    assert a.structures == (("W", Structure.SIGN),) and a.structures[0][1] is Structure.SIGN
    assert Assumptions() == Assumptions(update_alignment="aligned", gradient_scale="training", value_independence="1")


@pytest.mark.parametrize("value, text", [("1", "1"), ("1/2", "1/2"), ("13/20", "13/20"), ("0", "0"),
                                         (Fraction(1, 2), "1/2"), (1, "1"), (0, "0")])
def test_fractions_keep_their_string_form(value, text):
    a = Assumptions(value_independence=value, depth_alignment=value, local_depth_alignment=value,
                    update_alignment=value)
    for name in ("value_independence", "depth_alignment", "local_depth_alignment", "update_alignment"):
        field = getattr(a, name)
        assert isinstance(field, Beta) and field == text and str(field) == text and f"{field}" == text
        assert field.fraction == Fraction(text)


@pytest.mark.parametrize("field", STRING_FIELDS)
def test_fields_format_as_the_old_strings(field):
    """str(), f-strings, format specs, hashing and equality of every coerced field match the plain string."""
    values = {"update_alignment": ["aligned", "flat", "sign", "independent", "1/2"],
              "delta_propagation": ["spectral", "independent"],
              "activation_alignment": ["aligned", "independent"],
              "gradient_scale": ["init", "training"],
              "depth_alignment": ["diluted", "aligned", "independent", "1/2"],
              "local_depth_alignment": ["diluted", "aligned", "independent", "0"],
              "prop_depth_alignment": ["independent", "aligned", "diluted", "1/2"],
              "value_independence": ["1", "1/2", "13/20"]}[field]
    for text in values:
        value = getattr(Assumptions(**{field: text}), field)
        assert value == text and hash(value) == hash(text)
        assert str(value) == text and repr(value) == repr(text) and f"{value}" == text and f"{value:12s}" == f"{text:12s}" and "%s" % value == text
        assert {text: 1}[value] == 1


@pytest.mark.parametrize("kwargs", [{"update_alignment": "algned"}, {"update_alignment": "diluted"},
                                    {"delta_propagation": "aligned"}, {"activation_alignment": "diluted"},
                                    {"activation_alignment": "1/2"}, {"gradient_scale": "train"},
                                    {"depth_alignment": "dilute"}, {"local_depth_alignment": "sign"},
                                    {"value_independence": "independent"}, {"value_independence": "3/2"},
                                    {"value_independence": "-1/2"}, {"depth_alignment": "2"},
                                    {"structures": (("W", "flt"),)}, {"value_independence": 0.5},
                                    {"gradient_scale": None}])
def test_unknown_values_raise(kwargs):
    with pytest.raises(ValueError):
        Assumptions(**kwargs)


def test_helpers_accept_strings_and_members():
    K, P = Mono.of(width=1), Mono.of(positions=1)
    assert rules.sum_gains(K, "aligned") == rules.sum_gains(K, Coherence.ALIGNED) == [K]
    assert rules.sum_gains(K, "1/2") == rules.sum_gains(K, Beta("1/2")) == rules.sum_gains(K, Fraction(1, 2))
    assert rules.update_gains(K, K, "flat") == rules.update_gains(K, K, Structure.FLAT)
    assert rules.update_gains(K, K, "diluted", P) == rules.sum_gains(K, "diluted", P)
    with pytest.raises(ValueError):
        rules.sum_gains(K, "algned")
    with pytest.raises(ValueError):
        rules.update_gains(K, K, "flatt")


def test_channels_equal_the_old_strings():
    assert CHANNELS == ("shared", "local", "prop")
    assert [f"D{c}" for c in CHANNELS] == ["Dshared", "Dlocal", "Dprop"]


def test_training_scale_regime():
    assert TrainingScale("signal").regime is Regime.SIGNAL and TrainingScale().regime == "noise"
    with pytest.raises(ValueError):
        TrainingScale("sigal")


def test_stated_assumptions_are_named_and_empty_by_default():
    from dataclasses import fields

    from tensor_engine.assumptions import Stated
    from tensor_engine.solve import Derivation
    s = Stated("spread_attention", "softmax weights spread over K_eff ~ K keys")
    assert (s.name, s.statement) == ("spread_attention", "softmax weights spread over K_eff ~ K keys")
    assert {f.name: f.default for f in fields(Derivation)}["stated"] == ()
