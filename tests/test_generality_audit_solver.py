"""Generality audit 2, solver area: xfail demonstrations of the must-fix findings (ids GA2-S-n)."""
import pytest

from tensor_engine import ADAM, Mono, derive_for, parameterize, solve
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.rules import ParamScales
from tests.test_stream_sweeps import WHOLE_CHANGE_BUILT, n, slow_stream


def _far_slow_stream():
    """`slow_stream` with its updates far smaller (n^-29, n^-40): the stream's change climbs n^(1/8) per sweep."""
    g, scales = slow_stream()
    scales.update(embed=ParamScales(n(width="-1/4"), n(width=-29), n(width=-29)),
                  W_in=ParamScales(n(width=-1), n(width=-40), n(width=-40)),
                  W_out=ParamScales(n(width="-1/8"), n(width=-40), n(width=-40)))
    return g, scales


@pytest.mark.xfail(strict=True, reason="GA2-S-1: the stream fixed point is iterated under MAX_STREAM_ITERATIONS, "
                                       "not solved; a start far below it is reported unconverged")
def test_stream_fixed_point_does_not_depend_on_the_sweep_cap(monkeypatch):
    """The fixed point of the stream's sweep is a property of the scales, not of how many sweeps reach it: the engine's
    own fixed point (its sweep run without the cap binding) must be what evaluate returns at the default cap."""
    g, scales = _far_slow_stream()
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 10 ** 4)
    reference = solve.evaluate(g, scales, WHOLE_CHANGE_BUILT)
    assert not any("fixed point" in i for i in reference.issues)
    monkeypatch.undo()
    d = solve.evaluate(g, scales, WHOLE_CHANGE_BUILT)
    assert not any("fixed point" in i for i in d.issues)
    assert d.delta["stream"] == reference.delta["stream"]


@pytest.mark.xfail(strict=True, reason="GA2-S-2: a coupled rule from the sampled fallback (atlas budget exhausted) "
                                       "reaches Rule.assumes without a statement that it is sampled")
def test_a_sampled_coupled_rule_is_stated_on_its_rule(monkeypatch):
    """Results resting on an approximation say so (CLAUDE.md): a multi-axis rule checked only on sampled rays must
    carry a `Stated` saying so in the rules it sets."""
    monkeypatch.setattr(solve, "PARAMETRIC_REGION_BUDGET", 0)
    d = derive_for(deep_transformer(modern=True, positions=Mono.of(positions=1)), ADAM)
    assert "certificate-checked on the samples" in d.coupled["mu[W_q]"]     # the sampled fallback set mu[W_q]
    rule = parameterize(d, ADAM)["W_q"]
    assert any("sampl" in f"{s.name} {s.statement}".lower() for s in rule.assumes)
    assert any("sampl" in f"{s.name} {s.statement}".lower() for s in d.stated)
