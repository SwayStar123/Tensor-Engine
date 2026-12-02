"""The magnitudes quoted for `adam_uniform_in_time` (claim text, docs) are what `tools/adam_uniform_constants.py`
computes from the Lean constants (`Proofs/UniformInTime/Adam/Defs.lean`)."""
from __future__ import annotations

import re
from pathlib import Path

from mpmath import log

from tools.adam_uniform_constants import constants, row

ROOT = Path(__file__).resolve().parents[1]
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
CLAIM = "tensor_engine/claims/uniform_in_time.py"
DOCS = (CLAIM, "docs/formalization.md")


def _quotes(path: str, k: int) -> bool:
    """`path` quotes 2^k, not as a prefix of a longer power."""
    text = (ROOT / path).read_text(encoding="utf-8")
    return re.search("2" + str(k).translate(SUP) + "(?![⁰¹²³⁴⁵⁶⁷⁸⁹])", text) is not None


def test_quoted_magnitudes():
    _, _, _, mstar, eta0, rate, width = row(1, "0.9", 1)
    assert (mstar, eta0, rate, round(width)) == (4, -5313, -5664, 73)
    assert all(_quotes(p, eta0) for p in DOCS)
    assert all(_quotes(p, 73) for p in DOCS)
    assert round(row("0.001", "0.9", 1)[6]) == 92 and _quotes(CLAIM, 92)
    k = constants(1, "0.9", 1)
    assert round(float(log(k["alpha"] / 4, 2))) == -37 and _quotes(CLAIM, -37)


def test_p8_comparison():
    """p8's own fractions give m* = 12, η₀ ≈ 2⁻¹⁷⁰⁰⁴ and width 2⁸⁷, and ours only improve η₀."""
    _, _, _, mstar, eta0, _, width = row(1, "0.9", 1, p8=True)
    assert (mstar, eta0, round(width)) == (12, -17004, 87)
    for case in ((1, "0.9", 1), ("0.1", "0", 4), ("0.001", "0.999", 1), (100, "0.5", 1)):
        assert constants(*case)["eta0"] > constants(*case, p8=True)["eta0"]
