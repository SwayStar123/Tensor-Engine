"""`Derivation.crossovers`: where a dropped claim term outweighs the leading one below a width a base size sets."""
import math
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for
from tensor_engine.crossover import UNIT_CROSSOVER_CONSTANT, BaseCount

HALF = Fraction(1, 2)
TOLERANCE = 0.15


def head(vocab_size=50, uses=200, width_out=False):
    """features (width, base 32) -> W1 -> d (width, base 64) -> head -> vocab (fixed, base ``vocab_size``; or growing),
    every use summing over ``uses`` positions per step at the base build."""
    g = Graph()
    features = g.dim("features", width=1, base_size=32)
    d = g.dim("d", width=1, base_size=64)
    vocab = g.dim("vocab", width=1, base_size=vocab_size) if width_out else g.dim("vocab", base_size=vocab_size)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W1", base_uses=uses)
    g.loss(g.linear(h, vocab, "head", base_uses=uses))
    return g


def test_a_fixed_fan_out_head_under_adam_has_the_sign_law_and_propagation_split_crossovers():
    """The head's change: Adam's coherent term n^2/P_eff beats the CLT one n only past n* = (pi/2) P_eff (exact constant
    2/pi; P_eff <= the uses, so an upper bound), and W's coherent action on the change built through its transpose
    (fan_in - fan_out/2) beats the CLT one past n* ~ V (constant not derived). W1's update has the sign law's, at its
    own fan-in; the head's change rests on W1's too."""
    d = derive_for(head(), ADAM)
    uses = BaseCount("head's uses per step (batch x positions)", Mono(), 200, bound=True)
    fan_out = BaseCount("fan-out vocab", Mono(), 50)
    own = {(c.claim, c.tensor, c.quantity): c for cs in d.crossovers.values() for c in cs}
    sign, split = own["sign_update_coherence", "head", "delta"], own["propagation_split", "head", "delta"]
    first = own["sign_update_coherence", "W1", "delta"]
    assert set(own) == {("sign_update_coherence", "W1", "delta"), ("sign_update_coherence", "head", "delta"),
                        ("propagation_split", "head", "delta")}
    assert first.crossover == pytest.approx(math.pi / 2 * 200 / 32)
    assert first.base == (BaseCount("W1's uses per step (batch x positions)", Mono(), 200, bound=True),)
    assert (sign.axis, sign.leading, sign.dropped, sign.base) == ("width", 1, HALF, (uses,))
    assert sign.crossover == pytest.approx(math.pi / 2 * 200 / 64)
    assert sign.constant == pytest.approx(2 / math.pi) and sign.conservative and sign.stated == ()
    assert (split.axis, split.leading, split.dropped, split.base) == ("width", 1, HALF, (fan_out,))
    assert split.crossover == pytest.approx(50 / 64)
    assert split.constant is None and not split.conservative and split.stated == (UNIT_CROSSOVER_CONSTANT,)
    # local slope 1 - w/2, w = 1 / (1 + (n/n*)): within 0.15 once n >= n* (0.5/0.15 - 1)
    assert sign.min_ratio(TOLERANCE) == pytest.approx(sign.crossover * 7 / 3)
    assert sign.min_ratio(0.5) == 0.0
    assert d.crossovers["delta", "head"] == d.crossovers_along("width")["delta", "head"]
    assert d.crossovers["delta", "W1"] == (first,)
    assert set(d.crossovers["delta", "head"]) == {first, sign, split} and ("forward", "head") not in d.crossovers


def test_an_unknown_base_leaves_the_crossover_unknown():
    """A hand-built graph without traced use counts: the sign law's crossover is set by an unknown base."""
    g = head()
    g.base_uses.clear()
    (sign,) = [c for c in derive_for(g, ADAM).crossovers["delta", "head"]
               if (c.claim, c.tensor) == ("sign_update_coherence", "head")]
    assert sign.base[0].base is None and sign.crossover is None and sign.min_ratio(TOLERANCE) is None


@pytest.mark.parametrize("optimizer, uses", [(SGD, 200), (ADAM, 1)])
def test_no_base_size_sets_dominance_no_crossover(optimizer, uses):
    """A growing fan-out (both propagation terms grow alike), and SGD's single aligned term or Adam over one position
    (P_eff = 1: no fixed count above 1): no crossover."""
    assert derive_for(head(uses=uses, width_out=True), optimizer).crossovers == {}
