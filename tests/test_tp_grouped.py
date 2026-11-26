"""The Tensor Programs limits of the per-member primitives (`grouped` stacks, `route`d experts) against finite-width
execution, with Muon's per-member spectra (`tests/test_tp_primitives.py` has the method and the other primitives)."""
import pytest

from tensor_engine import ADAM, MUON, SGD, derive_for
from tensor_engine.tp.select import UNTRACKED

from .tp_checks import (assert_converges, assert_engine_polar, assert_matches, assert_muon_spectra, data, flat_failures,
                        limit_vs_finite, record_muon)
from .tp_models import grouped_heads

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_grouped_heads_limit",
    "test_moe_limit[adam]",
    "test_moe_limit[muon]",
})

pytestmark = pytest.mark.slow


def _derived(graph, optimizer):
    """The derivation `limit_vs_finite` makes by default, made once for both the runs and `_check_muon`."""
    return derive_for(graph, optimizer, init_independent_of=("depth",))


def _check_muon(optimizer, record, derivation, not_polar, not_flat, straddling=frozenset()):
    """``not_polar``: per step, the kinds of matrix with a gradient value below a^-K (`assert_muon_spectra`): from
    step 2 the momentum history's weak directions; at step 1 a stack member's, a head block's, a fixed block's decaying
    spectrum. ``straddling``: step-1 kinds whose smallest values straddle a^-K across draws, allowed either way
    (grouped stack: 4e-4 to 1e-2 against 2.1e-3 over seeds and particle counts). ``not_flat``: the parameters whose finite gradient's
    participation does not grow like their counted rank (`flat_failures`, both steps): every matrix whose counted rank
    grows, since B P is fixed. The limit's rank is finite, so no exponent of these tests moves. ``derivation``: the one
    the runs used (`_derived`)."""
    if optimizer is MUON:
        found = assert_muon_spectra(record, 2)
        assert not_polar[1] <= found[1] <= not_polar[1] | straddling and found[2] == not_polar[2], found
        assert set(flat_failures(record, derivation.graph, MUON)) == {(name, t) for name in not_flat for t in (1, 2)}
        assert_engine_polar(derivation)
    else:
        assert record.calls == [] and record.skipped == [] and record.finite == {}


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_moe_limit(optimizer, monkeypatch):
    """Top-k routing over grouped experts (a broadcast group, a batched group), a shared expert: the selection is made
    by the router's r^-1/2 fluctuation at init (every score ties to leading order). Muon: the limit's spectra against
    the engine's polar branch (`tp_checks.assert_muon_spectra`)."""
    from tensor_engine.primitives.route import moe_block
    tokens, targets, _ = data(positions=8)
    base = {"vocab": 16, "d_model": 16, "ff": 16, "experts": 4, "topk": 2, "shared_ff": 16}
    record = record_muon(monkeypatch)
    d = _derived(moe_block("sqrt_softplus", shared_act="softplus"), optimizer)
    cmp = limit_vs_finite(d.graph, optimizer, base, tokens, targets, 2, derivation=d)
    _check_muon(optimizer, record, d, {1: set(), 2: {"grown", "explicit"}},
                {"W_gate", "W_up", "W_down", "W_shared_up", "W_shared_down"})
    # the routed sum picks k of N members per position: its sampling error is that of a few independent positions
    # after a step the router's noise (its gradient's sampled moments) is not tracked: reported, the only issue
    assert_matches(cmp, 32, names={"scores", "gate", "glu", "W_down", "routed", "moe", "res"}, at_least=8, slack=0.08,
                   refusals=(UNTRACKED,))
    assert cmp.refusals == [f"routed: {UNTRACKED} W_router__0 (updated)"]
    assert_converges(cmp)


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_grouped_stack_limit(optimizer, monkeypatch):
    """A stack of per-member matrices with a fixed number of members (each member a Gaussian matrix of the limit: its own
    gradient factors and update, per-member Muon), broadcast and batched."""
    from tensor_engine.primitives.grouped import grouped_block
    tokens, targets, _ = data(vocab=16, positions=8)
    base = {"vocab": 16, "d_model": 16, "heads": 3, "head_dim": 8, "merged": 24}
    record = record_muon(monkeypatch)
    d = _derived(grouped_block(), optimizer)
    ratios = (8, 32) if optimizer is MUON else (32,)      # Muon's participation slope needs both widths
    cmp = limit_vs_finite(d.graph, optimizer, base, tokens, targets, 2, lr=0.05 if optimizer is SGD else 0.02,
                          ratios=ratios, derivation=d)
    _check_muon(optimizer, record, d, {1: set(), 2: {"grown", "explicit"}}, {"W_q", "W_block", "W_o"},
                straddling={"grown"})
    assert_matches(cmp, 32, at_least=6)


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_grouped_heads_limit(optimizer, monkeypatch):
    """Per-head matrices with the heads growing with the width (Kimi's per-head projections): a broadcast stack with a
    growing group is one Gaussian matrix with the group among its output dims (per-head Muon orthogonalises each member's
    block on its own, `Orthogonal.per_member`); a batched one is block-diagonal with fixed blocks, an explicit array of the
    limit."""
    tokens, targets, _ = data(positions=8)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "merged": 16}
    record = record_muon(monkeypatch)
    d = _derived(grouped_heads(), optimizer)
    ratios = (8, 32) if optimizer is MUON else (32,)
    cmp = limit_vs_finite(d.graph, optimizer, base, tokens, targets, 2, lr=0.05 if optimizer is SGD else 0.02,
                          ratios=ratios, derivation=d)
    # the broadcast stack inits at its fan-in d_model, n^-1/2: its members are orthogonalised on their own, and polar
    _check_muon(optimizer, record, d, {1: {"dense"}, 2: {"dense", "grown", "explicit"}}, {"W_o"})
    if optimizer is MUON:
        assert {(c.step, c.kind) for c in record.calls} >= {(1, "member"), (2, "member")}
    assert_matches(cmp, 32, at_least=4)
