"""The Tensor Programs limits of the per-member primitives (`grouped` stacks, `route`d experts) against finite-width
execution, with Muon's per-member spectra (`tests/test_tp_primitives.py` has the method and the other primitives)."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, derive_for
from tensor_engine.tp.select import UNTRACKED

from .tp_checks import (GAIN, LAW_KINDS, Family, Sizing, assert_engine_polar, assert_muon_spectra, data,
                        flat_failures, limit_polar, limit_vs_finite, polar_seeds, record_muon)
from .tp_models import grouped_heads

pytestmark = pytest.mark.slow


def _derived(graph, optimizer):
    """The derivation `limit_vs_finite` makes by default, made once for both the runs and `_check_muon`."""
    return derive_for(graph, optimizer, init_independent_of=("depth",))


def _beyond_one_gradient(record) -> dict[int, set[str]]:
    """Per step, the kinds (`LAW_KINDS` aside) one of whose calls spans more directions than any step-1 call of its
    kind, which reads one gradient. An assumption of these tests, not engine theory (todo 'Muon: the momentum
    history's directions beyond one gradient'): from step 2 the history spans the earlier gradients too, and its
    directions beyond one gradient's span are that span's move in one step, small at these tests' lr (0.02, SGD's
    0.05 has no Muon calls) and placed below the polar edge by the pilot margins measured at it."""
    one = {}
    for c in record.calls:
        if c.step == 1:
            one[c.kind] = max(one.get(c.kind, 0), len(c.gradient))
    out = {c.step: set() for c in record.calls if c.kind not in LAW_KINDS}
    for c in record.calls:
        if c.kind not in LAW_KINDS and c.step > 1 and len(c.gradient) > one[c.kind]:
            out[c.step].add(c.kind)
    return out


def _check_muon(optimizer, record, derivation, not_flat, pilot):
    """Muon: every call's lift and a^K cap (`assert_muon_spectra`); the kinds with a gradient value below the polar band
    in the limit (`limit_polar`, sized by ``pilot``) are those whose history spans more than one gradient
    (`_beyond_one_gradient`, an lr-dependent assumption; at step 1 none, the polar branch every trained matrix's rule
    states), and a planted weak direction in each polar step-1 kind is found (the control). A fixed block's spectrum is
    random in the limit (`LAW_KINDS`): only its lift and cap are read. ``not_flat``: the parameters whose finite
    gradient's participation does not grow like their counted rank (`flat_failures`, both steps): every matrix whose
    counted rank grows, since B P is fixed. The limit's rank is finite, so no exponent of these tests moves.
    ``derivation``: the one the runs used (`_derived`)."""
    if optimizer is MUON:
        assert_muon_spectra(record, 2)
        expected = _beyond_one_gradient(record)
        assert limit_polar(record, pilot) == expected and expected[1] == set()
        for kind in {c.kind for c in record.calls if c.step == 1} - LAW_KINDS:
            assert limit_polar(_weakened(record, kind), pilot) == {**expected, 1: {kind}}, kind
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
    # (|log smallest value - log polar edge|, its sd over limit draws): a pilot's at lr 0.02, sizing the draws only
    pilot = {(1, "explicit"): (4.32, 0.05), (1, "grown"): (1.33, 0.26), (2, "explicit"): (2.28, 0.32),
             (2, "grown"): (4.26, 0.08)}
    cmp = limit_vs_finite(d.graph, optimizer, base, tokens, targets, 2, derivation=d,
                          seeds=Sizing(32, 0.05, 56, least=polar_seeds(pilot) if optimizer is MUON else 0))
    _check_muon(optimizer, record, d, {"W_gate", "W_up", "W_down", "W_shared_up", "W_shared_down"}, pilot)
    # the routed sum picks k of N members per position: its sampling error is that of a few independent positions
    # after a step the router's noise (its gradient's sampled moments) is not tracked: reported, the only issue
    with Family() as family:
        family.match(cmp, 32, names={"scores", "gate", "glu", "W_down", "routed", "moe", "res"}, at_least=8,
                     refusals=(UNTRACKED,))
        family.converges(cmp)
    assert cmp.refusals == [f"routed: {UNTRACKED} W_router__0 (updated)"]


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
    pilot = {(1, "explicit"): (3.77, 0.05), (1, "grown"): (1.33, 0.46), (2, "explicit"): (5.11, 0.38),
             (2, "grown"): (3.7, 0.79)}      # as `test_moe_limit`'s: lr 0.02, sizing only
    cmp = limit_vs_finite(d.graph, optimizer, base, tokens, targets, 2, lr=0.05 if optimizer is SGD else 0.02,
                          ratios=ratios, derivation=d, seeds=Sizing(32, 0.12 if optimizer is ADAM else 0.21, 28,
                                                                    least=polar_seeds(pilot) if optimizer is MUON else 0))
    _check_muon(optimizer, record, d, {"W_q", "W_block", "W_o"}, pilot)
    with Family() as family:
        family.match(cmp, 32, at_least=6)


def _weakened(record, kind: str):
    """``record`` with one more direction in each step-1 ``kind`` call, its gradient value a hundredth of a^-K."""
    def weak(c):
        if (c.step, c.kind) != (1, kind):
            return c
        return replace(c, gradient=torch.cat([c.gradient, c.gradient.new_tensor([0.01 / GAIN])]),
                       update=torch.cat([c.update, c.update.new_zeros(1)]))
    return replace(record, calls=[weak(c) for c in record.calls])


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
    # (|log-mean - edge|, log sd): sizes the draws and bounds their realised sd (`limit_polar`). explicit, grown: moe's
    # at lr 0.02; member: this model's limit over the held-out seeds 8-55
    pilot = {(1, "explicit"): (3.83, 0.06), (1, "grown"): (1.49, 0.34), (1, "member"): (2.44, 0.24),
             (2, "explicit"): (5.6, 0.28), (2, "grown"): (3.96, 0.96), (2, "member"): (2.42, 0.29)}
    cmp = limit_vs_finite(d.graph, optimizer, base, tokens, targets, 2, lr=0.05 if optimizer is SGD else 0.02,
                          ratios=ratios, derivation=d, seeds=Sizing(32, 0.19 if optimizer is ADAM else 0.24, 28,
                                                                    least=polar_seeds(pilot) if optimizer is MUON else 0))
    # the broadcast stack inits at its fan-in d_model, n^-1/2: its members are orthogonalised on their own, and polar
    _check_muon(optimizer, record, d, {"W_o"}, pilot)
    if optimizer is MUON:
        assert {(c.step, c.kind) for c in record.calls} >= {(1, "member"), (2, "member")}
    with Family() as family:
        family.match(cmp, 32, at_least=4)
