"""The depth exponent's selector (`assumptions.DEPTH_COHERENCE`, `Assumptions.depth_coherence`): the blocks' update-built
changes keep a common share rho^2 = L^-beta, so L of them add as `rules.sum_gains(L, beta)` and the per-block change
that keeps the stream within its start is the inverse of that sum: alpha = max(1 - beta/2, 1/2)."""
import pytest
import torch

from tensor_engine import ADAM, Assumptions, Mono, MultiplierFree, derive, derive_for, parameterize, rules
from tensor_engine.exponents import mono_max
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.primitives.depth_read import attnres_graph
from tests.test_mhc_depth import _FusedMHC

READINGS = ("aligned", "1/2", "1")


def depth_sum(how) -> Mono:
    """The exponent of L blocks' unit changes summed with coherence ``how`` (the rules' own sum)."""
    return mono_max(rules.sum_gains(Mono.of(depth=1), how))


def mhc():
    torch.manual_seed(0)
    return trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)}).graph


@pytest.mark.parametrize("how", READINGS)
@pytest.mark.parametrize("graph", (deep_transformer, prenorm_mlp_stack))
def test_a_free_branch_factor_is_the_inverse_of_the_blocks_change_sum(graph, how):
    d = derive(graph(), Assumptions(depth_coherence=how), init_independent_of=("depth",))
    residual = {f for f in d.factors.values() if f.get("depth")}
    assert residual == {-depth_sum(how)}
    assert "depth coherence policy" in {s.name for s in d.stated}


@pytest.mark.parametrize("how", READINGS)
@pytest.mark.parametrize("graph", (attnres_graph, mhc), ids=("attnres", "mhc"))
def test_the_branch_outputs_lr_is_the_inverse_of_the_blocks_change_sum(graph, how):
    """A fixed branch factor: the branch outputs' lr carries the depth exponent (a depth stack's repeated reads sum
    their gradient with the grown maps' coherence, so the fixed points settle at every reading)."""
    d = derive_for(graph(), ADAM, Assumptions(depth_coherence=how))
    lrs = [r.lr.get("depth") for r in parameterize(d, ADAM, MultiplierFree()).values() if r.lr is not None]
    assert min(lrs) == -depth_sum(how).get("depth")


def test_the_family_spans_alpha_one_to_one_half():
    assert [depth_sum(how) for how in READINGS] == [Mono.of(depth=1), Mono.of(depth="3/4"), Mono.of(depth="1/2")]


@pytest.mark.parametrize("how", ("-1/2", "3/2", "coherent"))
def test_a_reading_outside_the_family_is_refused(how):
    with pytest.raises(ValueError):
        Assumptions(depth_coherence=how)
