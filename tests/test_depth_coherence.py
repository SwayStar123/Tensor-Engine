"""The depth exponent's selector (`assumptions.DEPTH_COHERENCE`, `Assumptions.depth_coherence`): the blocks' update-built
changes keep a common share (a Gram ratio) rho = L^-beta, so L of them add as `rules.sum_gains(L, beta)` and the
per-block change that keeps the stream within its start is the inverse of that sum: alpha = max(1 - beta/2, 1/2)."""
import pytest
import torch

from tensor_engine import ADAM, Assumptions, Mono, MultiplierFree, derive, derive_for, parameterize, rules
from tensor_engine.exponents import mono_max
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.primitives.depth_read import attnres_graph
from tests.mhc_depth_cases import _FusedMHC

READINGS = ("aligned", "1/2", "1")


def depth_sum(how) -> Mono:
    """The exponent of L blocks' unit changes summed with coherence ``how`` (the rules' own sum)."""
    return mono_max(rules.sum_gains(Mono.of(depth=1), how))


def mhc():
    torch.manual_seed(0)
    return trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)}).graph


@pytest.mark.parametrize("graph, how", [(prenorm_mlp_stack, how) for how in READINGS] + [(deep_transformer, "1/2")])
def test_a_free_branch_factor_is_the_inverse_of_the_blocks_change_sum(graph, how):
    d = derive(graph(), Assumptions(depth_coherence=how), init_independent_of=("depth",))
    residual = {f for f in d.factors.values() if f.get("depth")}
    assert residual == {-depth_sum(how)}
    premise = "trained depth coherence" if how == "aligned" else "asserted depth coherence"
    assert premise in {s.name for s in d.stated}


def lr_depth(graph, how) -> dict:
    d = derive_for(graph, ADAM, Assumptions(depth_coherence=how))
    return {n: r.lr.get("depth") for n, r in parameterize(d, ADAM, MultiplierFree()).items() if r.lr is not None}


@pytest.mark.parametrize("graph, readings", [(attnres_graph, READINGS[1:]), (mhc, ("1/2",))], ids=("attnres", "mhc"))
def test_a_fixed_branch_factor_moves_the_branch_outputs_lr_only(graph, readings):
    """A fixed branch factor: the parameters the coherent reading gives a depth lr (the branch outputs) take the
    inverse of the blocks' change sum, every other lr is unchanged (a depth stack's repeated reads sum their gradient
    with the grown maps' coherence, so its fixed points settle at every reading)."""
    g = graph()
    aligned = lr_depth(g, "aligned")
    branch = {n for n, e in aligned.items() if e}
    assert branch
    for how in readings:
        moved = lr_depth(g, how)
        assert {n: moved[n] for n in branch} == dict.fromkeys(branch, -depth_sum(how).get("depth"))
        assert {n: e for n, e in moved.items() if n not in branch} == {n: e for n, e in aligned.items() if n not in branch}


def test_the_family_ends_are_the_coherence_vocabulary():
    assert Assumptions(depth_coherence="0") == Assumptions()
    assert Assumptions(depth_coherence="1") == Assumptions(depth_coherence="independent")


@pytest.mark.parametrize("how", ("-1/2", "3/2", "coherent"))
def test_a_reading_outside_the_family_is_refused(how):
    with pytest.raises(ValueError):
        Assumptions(depth_coherence=how)
