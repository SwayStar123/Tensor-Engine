"""The default update reading is the per-step worst case (findings 2026-10-23 "A normalised-update default buys
maximality, not safety"): the aligned gain bounds every structure's, and of the update readings only a declared weaker
coherence oversizes a step."""
import itertools
import math

import pytest

from tensor_engine import ADAM, Graph, Mono
from tensor_engine.assumptions import Structure
from tensor_engine.exponents import ONE
from tensor_engine.rules import update_gains
from tensor_engine.validate import measure, seed_mean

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


def test_of_the_update_readings_only_a_misdeclared_one_oversizes_the_step():
    """Adam's per-step change of the hidden activation as width grows 16x, on the same seeds. Rank-one steps (P_eff = 1)
    read with the default are width-independent (within seed noise, slopes -0.1 to 0.07 over ten seed sets). Read with a
    declared P_eff ~ width (`Graph(positions=...)`, the sign reading under `derive_for`) they grow like n^1/2: too
    large. Steps whose positions do grow with width, read with the default, shrink: where the default's alignment fails
    it under-learns. The paired differences over the ten seed sets: misdeclared 0.42 to 0.43 above the default,
    unaligned 0.11 to 0.30 below it."""
    ratios = (1, 4, 16)

    def slope(declared, executed):
        _, _, data, _ = measure(_mlp(declared), ADAM, "width", ratios, {"in": 16, "hidden": 64, "out": 16}, {}, batch=1,
                             seq=1 if executed == ONE else 4, positions=executed, seeds=3)
        change = [seed_mean("delta", data[r][("delta", "a2")]) for r in (16, 1)]
        return math.log(change[0] / change[1]) / math.log(16)

    default, misdeclared, unaligned = slope(ONE, ONE), slope(n, ONE), slope(ONE, n)
    assert abs(default) < 0.15
    assert misdeclared - default > 0.3
    assert default - unaligned > 0.1
