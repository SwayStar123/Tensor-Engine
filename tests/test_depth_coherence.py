"""The depth exponent's selector (`assumptions.DEPTH_COHERENCE`, `Assumptions.depth_coherence`): the blocks' update-built
changes keep a common share (a Gram ratio) rho = L^-beta, so L of them add as `rules.sum_gains(L, beta)` and the
per-block change that keeps the stream within its start is the inverse of that sum: alpha = max(1 - beta/2, 1/2)."""
import pytest

from tensor_engine import Assumptions, Mono, derive, rules
from tensor_engine.exponents import mono_max
from tensor_engine.model_zoo.models import prenorm_mlp_stack

READINGS = ("aligned", "1/2", "1")


def depth_sum(how) -> Mono:
    """The exponent of L blocks' unit changes summed with coherence ``how`` (the rules' own sum)."""
    return mono_max(rules.sum_gains(Mono.of(depth=1), how))


@pytest.mark.parametrize("how", READINGS)       # deep_transformer's readings: derivation golden deep / default, depth_half
def test_a_free_branch_factor_is_the_inverse_of_the_blocks_change_sum(how):
    d = derive(prenorm_mlp_stack(), Assumptions(depth_coherence=how), init_independent_of=("depth",))
    residual = {f for f in d.factors.values() if f.get("depth")}
    assert residual == {-depth_sum(how)}
    premise = "trained depth coherence" if how == "aligned" else "asserted depth coherence"
    assert premise in {s.name for s in d.stated}


def test_the_family_ends_are_the_coherence_vocabulary():
    assert Assumptions(depth_coherence="0") == Assumptions()
    assert Assumptions(depth_coherence="1") == Assumptions(depth_coherence="independent")


@pytest.mark.parametrize("how", ("-1/2", "3/2", "coherent"))
def test_a_reading_outside_the_family_is_refused(how):
    with pytest.raises(ValueError):
        Assumptions(depth_coherence=how)
