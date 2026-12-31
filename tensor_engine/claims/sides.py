"""The side a claim's Lean statement pins, read off its marked quantities.

A claim's statement template marks the quantity its exponent reading is about, ``⟪q⟫``, at each conclusion that bounds
it: ``⟪q⟫ ≤ b`` an upper side, ``a ≤ ⟪q⟫`` a lower one, ``⟪q⟫ = r`` both (r a posynomial). The generated statement
drops the marks; ``<statement>_sides`` (`Generated/Sides/`) keeps them as `Pinned.read`. Lean derives the side it
concludes (`Proofs/Core/CreditCheck.lean`, into `kinds.KINDS` by `tools/claim_kinds.py`): exact for a quantity bounded
both ways under the same binders (or equal to a posynomial), lower for one bounded below by a nonzero magnitude, else
upper; `#check_credits` checks the credit table against it. A variable a stated premise fixes (`Claim.settings`) is typed
`Pinned.setting` there, which Lean checks against the claim's rests."""
from __future__ import annotations

import re

OPEN, CLOSE = "⟪", "⟫"
_MARK = re.compile(f"{OPEN}([^{OPEN}{CLOSE}]*){CLOSE}")


def plain(text: str) -> str:
    """The statement: the template without its marks."""
    return text.replace(OPEN, "").replace(CLOSE, "")


def marked(text: str, pinned: tuple[tuple[str, str], ...] = ()) -> str:
    """The statement's marked form, each marked quantity wrapped in `Pinned.read` and each binder `(v : α)` of
    ``pinned`` (variable, premise) typed `Pinned.setting "premise" (α)`."""
    out = _MARK.sub(lambda m: f"Pinned.read ({m.group(1)})", text)
    for variable, premise in pinned:
        start = f"({variable} : "
        if out.count(start) != 1:
            raise ValueError(f"no single binder {start}...) to pin by {premise!r}")
        i = j = out.index(start) + len(start)
        depth = 0
        while depth or out[j] != ")":
            depth += {"(": 1, ")": -1}.get(out[j], 0)
            j += 1
        out = f'{out[:i]}Pinned.setting "{premise}" ({out[i:j]}){out[j:]}'
    return out
