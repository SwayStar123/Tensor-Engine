"""The magnitudes quoted for `adam_uniform_in_time` (claim text, docs) are what `tools/adam_uniform_constants.py`
computes from the Lean constants (`Proofs/UniformInTime/Adam/Defs.lean`)."""
from __future__ import annotations

from pathlib import Path

from tools.adam_uniform_constants import row

ROOT = Path(__file__).resolve().parents[1]
WIDTH = ("tensor_engine/claims/uniform_in_time.py", "docs/formalization.md", "docs/done.md",
         "docs/research/uniform_in_time.md")


def _sup(k: int) -> str:
    return "2" + str(k).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def test_quoted_magnitudes():
    _, _, _, mstar, eta0, rate, width = row(1, 0.9, 1)
    assert (mstar, eta0, rate) == (4, -5313, -5664) and 73 < width < 74
    for path in WIDTH + ("docs/todo.md",):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert _sup(eta0) in text and (_sup(73) in text or path not in WIDTH), path
    assert _sup(rate) in (ROOT / WIDTH[-1]).read_text(encoding="utf-8")
