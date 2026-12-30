"""The side a claim's Lean statement pins, read off its marked quantities.

A claim's statement template marks the quantity its exponent reading is about, ``⟪q⟫``, at each conclusion that bounds
it: ``⟪q⟫ ≤ b`` an upper side, ``a ≤ ⟪q⟫`` a lower one, ``⟪q⟫ = r`` both (r a posynomial). The generated statement
drops the marks; ``<statement>_sides`` (`Generated/Sides/`) keeps them as `Pinned.read`. Lean derives the side it
concludes (`Proofs/Core/CreditCheck.lean`, into `kinds.KINDS` by `tools/claim_kinds.py`): exact for a quantity bounded
both ways under the same binders (or equal to a posynomial), lower for one bounded below by a nonzero magnitude, else
upper; `#check_credits` checks the credit table against it."""
from __future__ import annotations

import re

OPEN, CLOSE = "⟪", "⟫"
_MARK = re.compile(f"{OPEN}([^{OPEN}{CLOSE}]*){CLOSE}")


def plain(text: str) -> str:
    """The statement: the template without its marks."""
    return text.replace(OPEN, "").replace(CLOSE, "")


def marked(text: str) -> str:
    """The statement's marked form, each marked quantity wrapped in `Pinned.read`."""
    return _MARK.sub(lambda m: f"Pinned.read ({m.group(1)})", text)
