"""Unit-gauge conformance for coherent forward uses of shared parameters."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import SGD, Assumptions, Mono, derive_for
from tensor_engine.parameterization import UnitInit
from tensor_engine.validate import conformance, engine_slope, fired, measure, off

from tensor_engine.model_zoo.models import deep_transformer
from .slope_checks import slope_check
from .tp_models import attention_graph, unit

RATIOS = (1, 2, 4)
# Finite-size allowances (`validate.off`) on the coherent scale's slope over width 32..128, and on the CLT reading's
# gap to it (exactly width^1/2 in the engine), and the seeds giving each k se within them (the power rule)
UNIT_SIZES, CLT_GAP_SIZES = 0.3, 0.1
SEEDS = 3


def _forward_seeds(graph, derivation, base, base_depth, target, edit_rules=None):
    """The target's forward RMS at each width ratio, per seed, in the unit gauge, and its reading
    (`validate.seed_slopes`)."""
    _, _, data, executed = measure(graph, SGD, "width", RATIOS, base, base_depth, seeds=SEEDS, derivation=derivation,
                                   gauge=UnitInit(), edit_rules=edit_rules)
    return [data[r][("forward", target)] for r in RATIOS], ("forward", target) in executed.varying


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
    coherent, varying = _forward_seeds(graph, derivation, base, base_depth, target)
    engine = engine_slope(derivation.forward[target], "width", RATIOS)
    assert engine == 0
    check = slope_check("forward", target, engine, RATIOS, coherent, varying=varying)
    assert off([check], UNIT_SIZES) == []

    if target == "scores":
        clt = derive_for(graph, SGD, Assumptions(init_coherent=()))
        clt_seeds, clt_varying = _forward_seeds(graph, clt, base, base_depth, target)
        # The readings' derived scores factors (`Derivation.factors`) differ by width^1/2; comparing paired slopes
        # avoids accepting a shared finite-width bias merely because it happens to have the convenient sign.
        gap = [[a / b for a, b in zip(c, o)] for c, o in zip(clt_seeds, coherent)]
        engine_gap = (engine_slope(clt.factors[target], "width", RATIOS)
                      - engine_slope(derivation.factors[target], "width", RATIOS))
        varying |= clt_varying
        assert off([slope_check("forward", "CLT over coherent", engine_gap, RATIOS, gap, varying=varying)],
                   CLT_GAP_SIZES) == []
        # no gap (the readings agree) fires, at the level of the run's two slope checks
        refuted = slope_check("forward", "CLT over coherent", 0.0, RATIOS, gap, varying=varying)
        assert str(refuted) in fired([check, refuted], CLT_GAP_SIZES)


def test_the_unit_gauge_forward_gate_fires_on_a_shifted_init():
    """The shared query / key projection's init raised by width^1/2: the scores grow like width."""
    graph = unit(lambda: attention_graph(shared_qk=True, scale_heads=False), "scores")()
    derivation = derive_for(graph, SGD)

    def edit(rules):
        rules["W_q"] = replace(rules["W_q"], init_std=rules["W_q"].init_std + Mono.of(width=Fraction(1, 2)))
        return rules

    base = {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "ctx": 4}
    checks = conformance(graph, SGD, "width", RATIOS, base, seeds=SEEDS, derivation=derivation, gauge=UnitInit(),
                         edit_rules=edit)
    assert any(f.startswith(f"forward {'scores':16s} ") for f in fired(checks, UNIT_SIZES))
