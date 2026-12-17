"""Planted faults of the claim-hypothesis check (`tools.formalization_map.unmapped_hypotheses`): an untagged hypothesis
beyond the ledger, an `hp_` key the claim does not declare, an unknown `hd_` key and a stale ledger entry."""
from __future__ import annotations

from tensor_engine.claims import CLAIMS
from tools.formalization_map import Conclusion, Hypothesis, unmapped_hypotheses
from tests.plants import Plant

THEOREM = "equicorrelated_sum_identity_holds"
PREMISE = Hypothesis("input", "hp_summed_terms_not_anticorrelated", (0,), "0 ≤ c")
UNTAGGED = Hypothesis("input", "-", (0,), "x")


def _unmapped(hypotheses: list[Hypothesis], ledger: dict[str, int]) -> list[str]:
    """The check over every claim theorem concluding an equation, ``THEOREM`` assuming ``hypotheses``."""
    statements = {f"TensorEngine.{theorem}": ([], [Conclusion(0, "Eq", "exact")])
                  for claim in CLAIMS.values() for theorem in claim.theorems()}
    return unmapped_hypotheses(statements | {f"TensorEngine.{THEOREM}": (hypotheses, [Conclusion(0, "Eq", "exact")])},
                               ledger)


NOT_CHECKS = {      # defs of `tools/formalization_map.py` the plants' sources reach that decide nothing
    "tools.formalization_map:use_category": "the engine bridge a claim is credited via use, or None",
    "tools.formalization_map:use_category.<locals>.credit": "the best credit of one theorem, or None",
}

PLANTS = {
    "tools.formalization_map:unmapped_hypotheses": (
        Plant(lambda: _unmapped([PREMISE, UNTAGGED], {}), lambda: _unmapped([PREMISE, UNTAGGED], {THEOREM: 1})),
        Plant(lambda: _unmapped([Hypothesis("input", "hp_bogus", (0,), "0 ≤ c")], {}),
              lambda: _unmapped([PREMISE], {})),
        Plant(lambda: _unmapped([Hypothesis("input", "hd_bogus", (0,), "1 ≤ K")], {}),
              lambda: _unmapped([Hypothesis("input", "hd_at_least_one_term", (0,), "1 ≤ K")], {})),
        Plant(lambda: _unmapped([PREMISE], {THEOREM: 1}), lambda: _unmapped([PREMISE], {}))),
}
