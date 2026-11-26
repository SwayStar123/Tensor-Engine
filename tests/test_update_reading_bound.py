"""The default update reading is the per-step worst case (findings 2026-10-23 "A normalised-update default buys
maximality, not safety"): the aligned gain bounds every structure's, and of the update readings only a declared weaker
coherence oversizes a step."""
import itertools
from dataclasses import replace

import pytest

from tensor_engine import ADAM, Graph, Mono
from tensor_engine.assumptions import Structure
from tensor_engine.exponents import ONE
from tensor_engine.rules import update_gains
from tensor_engine.bounds import UPPER
from tensor_engine.claims.attainment import attains_table
from tensor_engine.validate import ERROR_RATE, Deviation, conformance, expect, fired, n_tests, off


n = Mono.of(width=1)
FANS = (ONE, n, n + n, Mono.of(width=1, depth=1))


@pytest.mark.parametrize("fi, fo", list(itertools.product(FANS, FANS)), ids=str)
def test_aligned_gain_bounds_every_structure(fi, fo):
    """An update of entry RMS 1 acts on an RMS-1 input with gain at most fan_in (Cauchy-Schwarz through the Frobenius
    norm): `rules.update_gains`' aligned reading, the default, is at least every structure's (each `Structure` and two
    coherences, at every P_eff and rank cap) on every ray."""
    (aligned,) = update_gains(fi, fo, Structure.ALIGNED)
    for how, positions, rank in itertools.product((*Structure, "1/2", "1/4"), FANS, (None, *FANS)):
        for gain in update_gains(fi, fo, how, positions=positions, rank=rank):
            assert ONE.le(aligned - gain), (how, positions, rank, gain, aligned)


def _mlp(positions: Mono) -> Graph:
    g = Graph(positions=positions)
    width, d_out = g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in"), "relu")
    h = g.act(g.linear(h, width, "W_h"), "relu", name="a2")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


# Finite-size allowance (`validate.off`) on the per-step change's slope over width 64..1024: the default is within it, the
# misdeclared reading beyond it, the unaligned one's deviation beyond it; and the seeds that resolve the unaligned one's
# miss (~0.2) at the run's level (3 resolve it at one check's only)
READING_SIZES, READING_SEEDS = 0.1, 10
UNALIGNED = Deviation("delta", "a2", UPPER, "executed positions growing with width dilute what the default reads as "
                                            "aligned: its alignment fails and the step under-learns")


def _run(declared, executed):
    """A run's checks over width (`validate.conformance`) for the declared P_eff, with ``executed`` the positions run."""
    return conformance(_mlp(declared), ADAM, "width", (1, 4, 16), {"in": 16, "hidden": 64, "out": 16}, batch=1,
                       seq=1 if executed == ONE else 4, positions=executed, seeds=READING_SEEDS)


def _change(checks):
    """The hidden activation's per-step change among a run's checks."""
    return next(c for c in checks if (c.quantity, c.name) == ("delta", "a2"))


def test_of_the_update_readings_only_a_misdeclared_one_oversizes_the_step():
    """Adam's per-step change of the hidden activation as width grows 16x, on the same seeds. Rank-one steps (P_eff = 1)
    read with the default are width-independent (within seed noise, slopes -0.1 to 0.07 over ten seed sets). Read with a
    declared P_eff ~ width (`Graph(positions=...)`, the sign reading under `derive_for`) they grow like n^1/2: too
    large, beyond the gate. Steps whose positions do grow with width, read with the default, shrink: where the default's
    alignment fails it under-learns, within the derived upper bound relu's Lipschitz change gives: the one-sided gate
    does not fire on it and the stated deviation on that side is refused as derived, but read two-sided its slope is a
    powered deviation below the default's. The paired differences over the ten seed sets: misdeclared 0.42 to 0.43
    above the default, unaligned 0.11 to 0.30 below it."""
    default = _run(ONE, ONE)
    assert off([_change(default)], READING_SIZES) == []
    misdeclared = _run(n, ONE)
    assert str(_change(misdeclared)) in fired(misdeclared, READING_SIZES)
    unaligned = _run(ONE, n)
    change = _change(unaligned)
    # relu's change is its Lipschitz bound (an upper_only row): the derived bound is open on the under-learning side
    assert attains_table()[("act", "delta", "act_lipschitz", 0, "relu: dx0")][0] == "upper_only"
    assert change.bound.side == UPPER and str(change) not in fired(unaligned, READING_SIZES)
    with pytest.raises(ValueError, match="the derivation marks it"):     # the stated deviation is now derived
        expect([change], [UNALIGNED], "width")
    assert off([change], READING_SIZES) == []
    # the effect itself: read two-sided, at the run's level, the gate fires below the default's slope, and the
    # deviation on that side is seen (powered, beyond the allowance)
    two_sided = replace(change, bound=None)
    assert change.measured < _change(default).measured
    assert str(two_sided) in fired([two_sided if c is change else c for c in unaligned], READING_SIZES)
    assert replace(two_sided, expected=UNALIGNED).seen(READING_SIZES, ERROR_RATE / n_tests(unaligned))
