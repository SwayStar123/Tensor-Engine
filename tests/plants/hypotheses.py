"""Planted faults of the claim-hypothesis check (`tools.formalization_map.check_hypotheses`): an untagged hypothesis
beyond the ledger, an `hp_` key the claim does not declare or states not on every side its leaf serves, an unknown
`hd_` key, a stale ledger entry, a theorem missing from the dump, a ledger entry of no theorem and a listed tag
nothing uses; an unused index that is not known inhabited, a data-type bundle and a marked side outside the claim's."""
from __future__ import annotations

from tensor_engine.claims import CLAIMS
from tools import formalization_map as fm
from tests.plants import Plant

THEOREM = "equicorrelated_sum_identity_holds"
PREMISE = fm.Hypothesis("input", "hp_summed_terms_not_anticorrelated", (0,), "0 ≤ c")
UPPER_THEOREM = "dual_step_identity_holds"         # an upper claim: a leaf marked `lower` lies outside its credit row
LOWER_PREMISE = fm.Hypothesis("input", "hp_change_terms_not_anticorrelated", (0,), "x")
UNTAGGED = fm.Hypothesis("input", "-", (0,), "x")
DATA = next(iter(fm.DATA_TYPES))
BUNDLE = fm.Hypothesis("bundle@-", "-", (0,), "i : Fin n")          # an unused index of no known `Nonempty` type
INHABITED = fm.Hypothesis("inhabited", "-", (0,), "i : Fin (n + 1)")
DATA_BUNDLE = fm.Hypothesis(f"bundle@{DATA}", "-", (0,), "μ : Measure Ω")
OTHER_BUNDLE = fm.Hypothesis("bundle@UnlistedStructure", "-", (0,), "c : UnlistedStructure")
# one hypothesis per listed tag, so that nothing listed is unused
LISTED = [fm.Hypothesis("input", f"{prefix}_{key}", (0,), key) for prefix, tags in
          (("hd", fm.DEFINITION_TAGS), ("hr", fm.REGULARITY_TAGS), ("hf", fm.FACT_TAGS)) for key in tags
          ] + [fm.Hypothesis(f"bundle@{head}", "-", (0,), head) for head in fm.DATA_TYPES]


def _check(hypotheses: list[fm.Hypothesis] | None, ledger: dict[str, int], listed=LISTED,
           side: str = "lower", target: str = THEOREM) -> list[str]:
    """The check over every claim theorem concluding an equation, ``target`` assuming ``hypotheses`` (None: missing,
    another theorem then holding the listed tags), its leaf serving ``side``."""
    conclusions = [fm.Conclusion(0, "Eq", "exact")]
    statements = {f"TensorEngine.{theorem}": ([], conclusions) for claim in CLAIMS.values()
                  for theorem in claim.theorems()}
    if hypotheses is None:
        del statements[f"TensorEngine.{target}"]
        statements[f"TensorEngine.{UPPER_THEOREM}"] = (list(listed), conclusions)
    else:
        statements[f"TensorEngine.{target}"] = ([*hypotheses, *listed], [fm.Conclusion(0, "Eq", side)])
    return fm.check_hypotheses(statements, ledger)


def _plant(fault, clean, issue: str) -> Plant:
    """The fault's one finding is ``issue``; the clean case finds nothing."""
    return Plant(fault, clean, fired=lambda found: len(found) == 1 and issue in found[0],
                 silent=lambda found: found == [])


NOT_CHECKS = {      # defs of `tools/formalization_map.py` the plants' sources reach that decide nothing
    "tools.formalization_map:use_category": "the engine bridge a claim is credited via use, or None",
    "tools.formalization_map:use_category.<locals>.credit": "the best credit of one theorem, or None",
}

PLANTS = {
    "tools.formalization_map:check_hypotheses": (
        _plant(lambda: _check([PREMISE, UNTAGGED], {}), lambda: _check([PREMISE, UNTAGGED], {THEOREM: 1}),
               "1 untagged hypotheses, the ledger allows 0: ['x']"),
        _plant(lambda: _check([fm.Hypothesis("input", "hp_bogus", (0,), "0 ≤ c")], {}), lambda: _check([PREMISE], {}),
               "hp_ key not declared by the claim"),
        _plant(lambda: _check([fm.Hypothesis("input", "hd_bogus", (0,), "1 ≤ K")], {}), lambda: _check([PREMISE], {}),
               "hd_ key not listed"),
        _plant(lambda: _check([PREMISE], {THEOREM: 1}), lambda: _check([PREMISE], {}), "stale ledger entry 1"),
        _plant(lambda: _check(None, {}), lambda: _check([PREMISE], {}), f"{THEOREM}: not in the dump"),
        # `equicorrelated_sum` states the premise only on its attained (lower) side
        _plant(lambda: _check([PREMISE], {}, side="-"), lambda: _check([PREMISE], {}),
               "premise at no read of the upper side"),
        # a condition of a lower row is not stated at the upper read of the claim's upper theorem
        _plant(lambda: _check([LOWER_PREMISE], {}, side="upper", target="add_bound_identity_holds"),
               lambda: _check([LOWER_PREMISE], {}, side="lower", target="add_bound_lower_holds"),
               "add_bound_identity_holds: `hp_change_terms_not_anticorrelated`: premise at no read of the upper side"),
        _plant(lambda: _check([PREMISE], {"no_such_identity_holds": 1}), lambda: _check([PREMISE], {}),
               "ledger entry of no claim theorem"),
        _plant(lambda: _check([PREMISE, BUNDLE], {}), lambda: _check([PREMISE, INHABITED], {}),
               "the ledger allows 0: ['i : Fin n']"),
        _plant(lambda: _check([PREMISE, OTHER_BUNDLE], {}), lambda: _check([PREMISE, DATA_BUNDLE], {}),
               "the ledger allows 0: ['c : UnlistedStructure']"),
        _plant(lambda: _check([PREMISE], {}, listed=LISTED[:-1]), lambda: _check([PREMISE], {}),
               "listed data type, used by no bundle"),
        # a marker narrowing an upper claim's leaf to its lower side
        _plant(lambda: _check([], {}, side="lower", target=UPPER_THEOREM),
               lambda: _check([], {}, side="upper", target=UPPER_THEOREM), "is marked lower, outside the sides"),
        _plant(lambda: _check([PREMISE], {}, listed=LISTED[1:]), lambda: _check([PREMISE], {}),
               "listed, used by no hypothesis")),
}
