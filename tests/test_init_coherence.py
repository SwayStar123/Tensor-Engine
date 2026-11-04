"""Unit-gauge conformance for coherent forward uses of shared parameters."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import SGD, Assumptions, Mono, derive_for
from tensor_engine.parameterize import UnitInit
from tensor_engine.validate import _engine_slope, fired, measure, off

from tensor_engine.model_zoo.models import deep_transformer
from .slope_checks import slope_check
from .tp_models import attention_graph, unit

RATIOS = (1, 2, 4)
# Finite-size allowances (`validate.off`) on the coherent scale's slope over width 32..128, and on the CLT reading's
# gap to it (exactly width^1/2 in the engine), and the seeds giving each k se within them (the power rule)
UNIT_SIZES, CLT_GAP_SIZES = 0.3, 0.1
SEEDS = 3


def _forward_seeds(graph, derivation, base, base_depth, target, edit_rules=None):
    """The target's forward RMS at each width ratio, per seed, in the unit gauge."""
    _, _, data, _ = measure(graph, SGD, "width", RATIOS, base, base_depth, seeds=SEEDS, derivation=derivation,
                            gauge=UnitInit(), edit_rules=edit_rules)
    return [data[r][("forward", target)] for r in RATIOS]


@pytest.mark.slow
@pytest.mark.parametrize(
    "build,target,base,base_depth",
    [
        (unit(lambda: deep_transformer(tied=True), "unembed"), "unembed",
         {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "ctx": 4}, {"stream": 2}),
        (unit(lambda: attention_graph(shared_qk=True, scale_heads=False), "scores"), "scores",
         {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "ctx": 4}, {}),
    ],
)
def test_unit_gauge_coherent_forward_conforms_at_three_widths(build, target, base, base_depth):
    """The coherent LLN scale stays order one; a CLT multiplier would instead produce width^1/2."""
    graph = build()
    derivation = derive_for(graph, SGD)
    coherent = _forward_seeds(graph, derivation, base, base_depth, target)
    engine = _engine_slope(derivation.forward[target], "width", RATIOS)
    assert engine == 0
    assert off([slope_check("forward", target, engine, RATIOS, coherent)], UNIT_SIZES) == []

    if target == "scores":
        clt = derive_for(graph, SGD, Assumptions(init_coherent=()))
        clt_seeds = _forward_seeds(graph, clt, base, base_depth, target)
        # The readings' derived scores factors (`Derivation.factors`) differ by width^1/2; comparing paired slopes
        # avoids accepting a shared finite-width bias merely because it happens to have the convenient sign.
        gap = [[a / b for a, b in zip(c, o)] for c, o in zip(clt_seeds, coherent)]
        engine_gap = (_engine_slope(clt.factors[target], "width", RATIOS)
                      - _engine_slope(derivation.factors[target], "width", RATIOS))
        checks = [slope_check("forward", "CLT over coherent", engine_gap, RATIOS, gap)]
        assert off(checks, CLT_GAP_SIZES) == []
        assert fired([slope_check("forward", "CLT over coherent", 0.0, RATIOS, gap)], CLT_GAP_SIZES)


def test_the_unit_gauge_forward_gate_fires_on_a_shifted_init():
    """The shared query / key projection's init raised by width^1/2: the scores grow like width."""
    graph = unit(lambda: attention_graph(shared_qk=True, scale_heads=False), "scores")()
    derivation = derive_for(graph, SGD)

    def edit(rules):
        rules["W_q"] = replace(rules["W_q"], init_std=rules["W_q"].init_std + Mono.of(width=Fraction(1, 2)))
        return rules

    base = {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "ctx": 4}
    shifted = _forward_seeds(graph, derivation, base, {}, "scores", edit)
    assert fired([slope_check("forward", "scores", 0.0, RATIOS, shifted)], UNIT_SIZES)
