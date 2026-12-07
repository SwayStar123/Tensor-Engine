"""Same-draw terms of a change (P442, findings 2026-12-07). A whole row whose change has several sources is judged only
where a certificate on the whole observable bounds its finite-window slope (`core.certify`); leading exponents certify
neither side, so without one both sides stay open, with the missing obligation named, and its coefficients are judged
on terms they move alone.

At a stepped parameter's use y = f(W, x), multilinear in W and its operands x, the step from the pre-step state splits
exactly: y1 - y0 = own (W's step at the pre-step operands) + inherited (the operands' change at the pre-step W) + mixed
(the rest: dW dx for a bilinear use). The measured passes read the three from one draw by parameter class
(`validate._class_changes`: the class's step alone, every other class's, the joint step): exact at a use whose class
reaches none of its operands; a tied class's own row also holds its step through its operands. Own carries the
parameter's derived first-step law (`validate.own_bounded`, read with every other class suppressed, so no other
weight's trained size enters it); inherited and mixed have no law apart from the whole change (`OPEN`)."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction

from . import core

INHERITED, MIXED = "inherited", "mixed"
TERM_QUANTITIES = (INHERITED, MIXED)     # the rows `validate` reads beside each class's own row
SOURCE = "source"
HEAD = "its change has several sources"     # how `open_row`'s reason starts
# why a term has no derived first-step law: the obligation that leaves it open
OPEN = {
    INHERITED: ("the operands' change through the pre-step weight has no first-step law apart from the whole change "
                "(a reading holding this parameter reads every other weight at its trained size, as "
                "`validate.first_updates` keeps `grown`: an upper bound at step one)"),
    MIXED: ("the step's mixed term (dW dx for a bilinear use) has no first-step law (the grown action bounds it above "
            "at an assumed alignment, with no lower side)"),
    SOURCE: "one source's step alone, and the sources' interaction, have no law apart from the whole change",
}


def change_sources(tensor: str, stepped: Sequence[str], changed: Callable[[str], frozenset[str]]) -> list[str]:
    """The stepped parameters whose step can change ``tensor`` (``changed``: what each one's step reaches,
    `validate.downstream`)."""
    return [p for p in stepped if tensor in changed(p)]


def several_sources(uses: Mapping[str, list[str]], changed: Callable[[str], frozenset[str]]) -> frozenset[str]:
    """The stepped parameters (``uses``: each one's use outputs) one of whose uses another one's step can also change
    (``changed``, as `change_sources`): their change there has inherited and mixed terms beside the own one."""
    return frozenset(p for p, outs in uses.items() if any(t in changed(q) for t in outs for q in uses if q != p))


def open_row(found: Sequence[str], use_of: str | None, own: Fraction | None, own_why: str) -> str:
    """Why the whole change of a tensor with sources ``found`` has no certified side (`core.certify` on its terms): at
    a use of parameter ``use_of``, its own term (``own``: its derived exponent; None: why not, ``own_why``) beside the
    inherited and mixed ones; elsewhere each source's step alone and their interaction."""
    terms = ([(f"{use_of}'s own term", own, own_why), (INHERITED, None, OPEN[INHERITED]), (MIXED, None, OPEN[MIXED])]
             if use_of is not None else
             [*((f"{p}'s step alone", None, OPEN[SOURCE]) for p in found), ("their interaction", None, OPEN[SOURCE])])
    lower, upper = core.certify([e for _, e, _ in terms], False)
    # a term without a law leaves both sides open (`Core/Slope.lean`, `certify`)
    assert isinstance(lower, core.Open) and isinstance(upper, core.Open), (lower, upper)
    head = f"{HEAD} ({', '.join(found)}) and no growth certificate on their sum (P442): "
    if lower.why == "unavailable":
        laws = "; ".join(f"{label}: {'exponent ' + str(e) if e is not None else why}" for label, e, why in terms)
        return f"{head}{core.UNAVAILABLE}; its terms: {laws}"
    label, _, why = terms[lower.term]
    return f"{head}{label}: {why}"
