"""The default update reading is the per-step worst case (findings 2026-10-23 "A normalised-update default buys
maximality, not safety"): the aligned gain bounds every structure's, and of the update readings only a declared weaker
coherence oversizes a step."""
import itertools

import pytest

from tensor_engine import ADAM, Graph, Mono
from tensor_engine.assumptions import Structure
from tensor_engine.exponents import ONE
from tensor_engine.rules import update_gains
from tensor_engine.bounds import UPPER
from tensor_engine.validate import Deviation, conformance, expect, fired, off, stale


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
UNALIGNED = Deviation("delta", "relu(W_in)", UPPER, "executed positions growing with width dilute what the default "
                                                    "reads as aligned: its alignment fails and the step under-learns")


def _run(declared, executed):
    """A run's checks over width (`validate.conformance`) for the declared P_eff, with ``executed`` the positions run."""
    return conformance(_mlp(declared), ADAM, "width", (1, 4, 16), {"in": 16, "hidden": 64, "out": 16}, batch=1,
                       seq=1 if executed == ONE else 4, positions=executed, seeds=READING_SEEDS)


def _change(checks, name="a2"):
    """A hidden activation's per-step change among a run's checks."""
    return next(c for c in checks if (c.quantity, c.name) == ("delta", name))


def test_of_the_update_readings_only_a_misdeclared_one_oversizes_the_step():
    """Adam's per-step change of a hidden activation as width grows 16x, on the same seeds. Rank-one steps (P_eff = 1)
    read with the default are width-independent. Read with a declared P_eff ~ width (`Graph(positions=...)`, the sign
    reading under `derive_for`) they grow like n^1/2: too large, beyond the gate. Steps whose positions do grow with
    width, read with the default, shrink where the default's alignment fails: the first layer's, whose dense input has
    no mean over the positions (measured -0.25), under-learns (a stated deviation on the open side, which must be
    seen). The second layer's input (a ReLU's) has one, which with the loss seed's row mean (`CONFORMANCE_OBJECTIVE`)
    keeps its step aligned; it was diluted too under cross-entropy's zero row mean."""
    assert off([_change(_run(ONE, ONE))], READING_SIZES) == []
    misdeclared = _run(n, ONE)
    assert str(_change(misdeclared)) in fired(misdeclared, READING_SIZES)
    unaligned = _run(ONE, n)
    first = _change(unaligned, "relu(W_in)")
    assert str(first) in fired(unaligned, READING_SIZES)        # undeclared, the gate fires on it too
    declared = expect([first], [UNALIGNED], "width")
    assert off(declared, READING_SIZES) == [] and stale([declared], [UNALIGNED], READING_SIZES) == []
