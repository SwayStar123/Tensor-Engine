"""The default update reading is the worst case (findings 2026-10-23 "A normalised-update default buys maximality, not
safety"): the aligned gain bounds every structure's, and only a declared weaker coherence can oversize a step."""
import itertools
import math

import pytest

from tensor_engine import ADAM, Graph, Mono
from tensor_engine.assumptions import Structure
from tensor_engine.exponents import ONE
from tensor_engine.rules import update_gains
from tensor_engine.validate import measure

n = Mono.of(width=1)
FANS = (ONE, n, n + n, Mono.of(width=1, depth=1))


@pytest.mark.parametrize("fi, fo", list(itertools.product(FANS, FANS)), ids=str)
def test_aligned_gain_bounds_every_structure(fi, fo):
    """An update of entry RMS 1 acts on an RMS-1 input with gain at most fan_in (Cauchy-Schwarz through the Frobenius
    norm): `rules.update_gains`' aligned reading, the default, is at least every other structure's on every ray."""
    (aligned,) = update_gains(fi, fo, Structure.ALIGNED)
    others = [update_gains(fi, fo, Structure.SIGN, positions=p) for p in FANS]
    others += [update_gains(fi, fo, Structure.FLAT, rank=r) for r in (None, *FANS)]
    others += [update_gains(fi, fo, how) for how in (Structure.INDEPENDENT, "1/2", "1/4")]
    for gain in (g for terms in others for g in terms):
        assert ONE.le(aligned - gain), (gain, aligned)


def _mlp(positions: Mono) -> Graph:
    g = Graph(positions=positions)
    width, d_out = g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in"), "relu")
    h = g.act(g.linear(h, width, "W_h"), "relu", name="a2")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


@pytest.mark.parametrize("positions, slope", [(ONE, 0.0), (n, 0.5)], ids=["default", "misdeclared"])
def test_a_misdeclared_effective_position_count_oversizes_the_step(positions, slope):
    """Adam on rank-one steps (one position per step: P_eff = 1). Read with the default (P_eff fixed), the hidden
    layer's per-step output change is width-independent; declaring P_eff ~ width (`Graph(positions=...)`, the sign
    reading under `derive_for`) gives rates whose step grows like n^1/2 (finite widths reach ~0.4)."""
    ratios = (1, 4, 16)
    _, _, data = measure(_mlp(positions), ADAM, "width", ratios, {"in": 16, "hidden": 64, "out": 16}, {}, batch=1, seq=1,
                         seeds=3)
    change = [data[r][("delta", "a2")] for r in ratios]
    assert math.log(change[-1] / change[0]) / math.log(16) == pytest.approx(slope, abs=0.12)
