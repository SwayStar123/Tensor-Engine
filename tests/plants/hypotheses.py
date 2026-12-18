"""Planted faults of the claim-hypothesis check (`tools.formalization_map.check_hypotheses`): an untagged hypothesis
beyond the ledger, an `hp_` key the claim does not declare or states not at every read of the sides its leaf
serves, an unknown `hd_` key, a stale ledger entry, a theorem missing from the dump, a ledger entry of no theorem
and a listed tag nothing uses; an unused index that is not known inhabited, a data-type bundle and a marked side
outside the claim's."""
from __future__ import annotations

from tensor_engine.claims import CLAIMS
from tools import formalization_map as fm
from tests.plants import Plant

THEOREM = "attend_mean_plus_noise_identity_holds"
PREMISE = fm.Hypothesis("input", "hp_attained_score_scale", (0,), "0 ≤ c")      # stated at its lower reads only
UPPER_THEOREM = "dual_step_identity_holds"         # an upper claim: a leaf marked `lower` lies outside its credit row
LOWER_PREMISE = fm.Hypothesis("input", "hp_change_terms_not_anticorrelated", (0,), "x")
SOME_READS = "act_backward_lower_identity_holds"    # every lower read states gradient independence, some symmetry
PARTIAL = fm.Hypothesis("input", "hp_symmetric_activation_input", (0,), "x")
EVERY_READ = fm.Hypothesis("input", "hp_activation_gradient_independence", (0,), "x")
# `noncancel_sum`'s lower reads are entries keyed under other claims (`conditional: noncancel_sum given ...`)
CONDITIONAL = "noncancel_sum_identity_holds"
PARTIAL_CONDITIONAL = fm.Hypothesis("input", "hp_summed_terms_not_anticorrelated", (0,), "x")
EVERY_CONDITIONAL = fm.Hypothesis("input", "hp_change_terms_not_anticorrelated", (0,), "x")
# a read with no ATTAINS row (a primitive reading the claim alone): `shortconv`'s, with the claim's premises only
ROWLESS = "aligned_update_action_identity_holds"
PARTIAL_ROWLESS = fm.Hypothesis("input", "hp_change_terms_not_anticorrelated", (0,), "x")
EVERY_ROWLESS = fm.Hypothesis("input", "hp_update_input_alignment", (0,), "x")
UNTAGGED = fm.Hypothesis("input", "-", (0,), "x")
DATA = next(iter(fm.DATA_TYPES))
BUNDLE = fm.Hypothesis("bundle@-", "-", (0,), "i : Fin n")          # an unused index of no known `Nonempty` type
INHABITED = fm.Hypothesis("inhabited", "-", (0,), "i : Fin (n + 1)")
DATA_BUNDLE = fm.Hypothesis(f"bundle@{DATA}", "-", (0,), "μ : Measure Ω")
OTHER_BUNDLE = fm.Hypothesis("bundle@Other.Structure", "-", (0,), "c : Other.Structure")
# one hypothesis per listed tag, so that nothing listed is unused
LISTED = [fm.Hypothesis("input", f"{prefix}_{key}", (0,), key) for prefix, tags in
          (("hd", fm.DEFINITION_TAGS), ("hr", fm.REGULARITY_TAGS), ("hf", fm.FACT_TAGS)) for key in tags
          ] + [fm.Hypothesis(f"bundle@{head}", "-", (0,), head) for head in fm.DATA_TYPES]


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
        # `attend_mean_plus_noise` states the premise only on its attained (lower) side
        Plant(lambda: _check([PREMISE], {}, side="-"), lambda: _check([PREMISE], {})),
        # a condition of a lower row is not stated at the upper read of the claim's upper theorem
        Plant(lambda: _check([LOWER_PREMISE], {}, side="upper", target="add_bound_identity_holds"),
              lambda: _check([LOWER_PREMISE], {}, side="lower", target="add_bound_lower_holds")),
        # a premise stated at some but not every lower read of its claim
        Plant(lambda: _check([PARTIAL], {}, target=SOME_READS), lambda: _check([EVERY_READ], {}, target=SOME_READS)),
        Plant(lambda: _check([PARTIAL_CONDITIONAL], {}, target=CONDITIONAL),
              lambda: _check([EVERY_CONDITIONAL], {}, target=CONDITIONAL)),
        Plant(lambda: _check([PARTIAL_ROWLESS], {}, target=ROWLESS),
              lambda: _check([EVERY_ROWLESS], {}, target=ROWLESS)),
        Plant(lambda: _check([PREMISE], {"no_such_identity_holds": 1}), lambda: _check([PREMISE], {})),
        Plant(lambda: _check([PREMISE, BUNDLE], {}), lambda: _check([PREMISE, INHABITED], {})),
        Plant(lambda: _check([PREMISE, OTHER_BUNDLE], {}), lambda: _check([PREMISE, DATA_BUNDLE], {})),
        Plant(lambda: _check([PREMISE], {}, listed=LISTED[:-1]), lambda: _check([PREMISE], {})),
        # a marker narrowing an upper claim's leaf to its lower side
        Plant(lambda: _check([], {}, side="lower", target=UPPER_THEOREM),
              lambda: _check([], {}, side="upper", target=UPPER_THEOREM)),
        Plant(lambda: _check([PREMISE], {}, listed=LISTED[1:]), lambda: _check([PREMISE], {}))),
}
