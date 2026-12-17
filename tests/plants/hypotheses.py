"""Planted faults of the claim-hypothesis check (`tools.formalization_map.check_hypotheses`): an untagged hypothesis
beyond the ledger, an `hp_` key the claim does not declare or states not on every side its leaf serves, an unknown
`hd_` key, a stale ledger entry, a theorem missing from the dump, a ledger entry of no theorem and a listed tag
nothing uses."""
from __future__ import annotations

from tensor_engine.claims import CLAIMS
from tools import formalization_map as fm
from tests.plants import Plant

THEOREM = "equicorrelated_sum_identity_holds"
PREMISE = fm.Hypothesis("input", "hp_summed_terms_not_anticorrelated", (0,), "0 ≤ c")
UPPER_THEOREM = "dual_step_identity_holds"         # an upper claim whose row states its condition on `upper` only
UPPER_PREMISE = fm.Hypothesis("input", "hp_a_norm_that_is_the_max_over_independent_blocks", (0,), "x")
UNTAGGED = fm.Hypothesis("input", "-", (0,), "x")
# one hypothesis per listed tag, so that nothing listed is unused
LISTED = [fm.Hypothesis("input", f"{prefix}_{key}", (0,), key) for prefix, tags in
          (("hd", fm.DEFINITION_TAGS), ("hr", fm.REGULARITY_TAGS), ("hf", fm.FACT_TAGS)) for key in tags]


def _check(hypotheses: list[fm.Hypothesis] | None, ledger: dict[str, int], listed=LISTED,
           side: str = "lower", target: str = THEOREM) -> list[str]:
    """The check over every claim theorem concluding an equation, ``target`` assuming ``hypotheses`` (None: missing),
    its leaf serving ``side``."""
    conclusions = [fm.Conclusion(0, "Eq", "exact")]
    statements = {f"TensorEngine.{theorem}": ([], conclusions) for claim in CLAIMS.values()
                  for theorem in claim.theorems()}
    statements[f"TensorEngine.{target}"] = ([*(hypotheses or []), *listed], [fm.Conclusion(0, "Eq", side)])
    if hypotheses is None:
        del statements[f"TensorEngine.{target}"]
    return fm.check_hypotheses(statements, ledger)


NOT_CHECKS = {      # defs of `tools/formalization_map.py` the plants' sources reach that decide nothing
    "tools.formalization_map:use_category": "the engine bridge a claim is credited via use, or None",
    "tools.formalization_map:use_category.<locals>.credit": "the best credit of one theorem, or None",
}

PLANTS = {
    "tools.formalization_map:check_hypotheses": (
        Plant(lambda: _check([PREMISE, UNTAGGED], {}), lambda: _check([PREMISE, UNTAGGED], {THEOREM: 1})),
        Plant(lambda: _check([fm.Hypothesis("input", "hp_bogus", (0,), "0 ≤ c")], {}), lambda: _check([PREMISE], {})),
        Plant(lambda: _check([fm.Hypothesis("input", "hd_bogus", (0,), "1 ≤ K")], {}), lambda: _check([PREMISE], {})),
        Plant(lambda: _check([PREMISE], {THEOREM: 1}), lambda: _check([PREMISE], {})),
        Plant(lambda: _check(None, {}), lambda: _check([PREMISE], {})),
        # `equicorrelated_sum` states the premise only on its attained (lower) side
        Plant(lambda: _check([PREMISE], {}, side="-"), lambda: _check([PREMISE], {})),
        # a condition of an upper credit row serves the upper side only
        Plant(lambda: _check([UPPER_PREMISE], {}, target=UPPER_THEOREM),
              lambda: _check([UPPER_PREMISE], {}, side="upper", target=UPPER_THEOREM)),
        Plant(lambda: _check([PREMISE], {"no_such_identity_holds": 1}), lambda: _check([PREMISE], {})),
        Plant(lambda: _check([PREMISE], {}, listed=LISTED[1:]), lambda: _check([PREMISE], {}))),
}
