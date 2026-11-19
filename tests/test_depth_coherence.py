"""The depth exponent's selector (`assumptions.DEPTH_COHERENCE`, `Assumptions.depth_coherence`): the blocks' update-built
changes keep a common share rho^2 = L^-beta, so L of them add as `rules.sum_gains(L, beta)` and the per-block change
that keeps the stream within its start is the inverse of that sum: alpha = max(1 - beta/2, 1/2)."""
import pytest

from tensor_engine import Assumptions, Mono, derive, rules
from tensor_engine.exponents import mono_max
from tensor_engine.model_zoo.models import deep_transformer, multi_stream

READINGS = ("aligned", "1/2", "1")


def depth_sum(how) -> Mono:
    """The exponent of L blocks' unit changes summed with coherence ``how`` (the rules' own sum)."""
    return mono_max(rules.sum_gains(Mono.of(depth=1), how))


@pytest.mark.parametrize("how", READINGS)
@pytest.mark.parametrize("graph", (deep_transformer, multi_stream), ids=("prenorm", "mhc"))
def test_branch_factor_is_the_inverse_of_the_blocks_change_sum(graph, how):
    d = derive(graph(), Assumptions(depth_coherence=how), init_independent_of=("depth",))
    residual = {name: f for name, f in d.factors.items() if f.get("depth")}
    assert residual, "a depth-scaled residual factor"
    assert set(residual.values()) == {-depth_sum(how)}
    assert "depth coherence policy" in {s.name for s in d.stated}


def test_the_family_spans_alpha_one_to_one_half():
    assert [depth_sum(how) for how in READINGS] == [Mono.of(depth=1), Mono.of(depth="3/4"), Mono.of(depth="1/2")]


@pytest.mark.parametrize("how", ("-1/2", "3/2", "coherent"))
def test_a_reading_outside_the_family_is_refused(how):
    with pytest.raises(ValueError):
        Assumptions(depth_coherence=how)
