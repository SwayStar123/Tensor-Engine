"""L1: solver certificates.

`solve.derive` maximises the exponents lexicographically, one linear program per step, with scipy's HiGHS
(floats), and rationalises each optimum (`limit_denominator(1000)`). Its exact rational answers are only as
trustworthy as that rounding. `solver_certificates.py` re-derives, for given derivations, every
lexicographic solve of the final `_solve` and emits a certificate (the exact rows, the solved point, and dual
multipliers per step), verified in exact arithmetic in Python and checked by the Lean kernel
(formal/TensorEngine/Proofs/Solver/<Name>.lean). This claim is the checker's soundness: a certificate that
passes `Solver.check` is a lexicographic maximum over the reals.

Lean: statements generated into `formal/TensorEngine/Generated/Solver.lean`; proofs in
`formal/TensorEngine/Proofs/Solver.lean`; the checker in `formal/TensorEngine/Proofs/Solver/Check.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Solver"
# Lean modules the generated statements import: the certificate data types and the executable checker
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Solver.FixedPoint",)

LP_CERTIFICATE = Claim(
    name="lp_certificate",
    used_by=("not yet consumed by the engine; would be read by solve._solve_axis (each lexicographic step of each axis / ray solve), certified per derivation by "
             "claims.solver_certificates"),
    statement=("Weak LP duality, as an executable check (`Solver.check`, exact `Rat` arithmetic): if a point x* "
               "satisfies every row form_r . x <= b_r, and for each step k (target t_k, fixed set = the pins and "
               "t_0 .. t_{k-1}) there are multipliers y >= 0 such that sum_r y_r form_r - e_{t_k} vanishes off "
               "the fixed set and sum_r y_r b_r - (that form at x*) <= x*_{t_k}, then x* is lexicographically "
               "maximal over the reals: for each k, every real x satisfying every row and agreeing with x* on "
               "the pins and t_0 .. t_{k-1} has x_{t_k} <= x*_{t_k}. This is what `solve._solve_axis` computes "
               "(maximise each variable in `_objective_order`, the earlier ones and the pins fixed). Certified "
               "per derivation: every `_solve_axis` call of `derive`'s final `_solve` (the single-axis solves "
               "and the multi-axis ray solves of `_couplings`), with the LP rows that solve built. Not covered: "
               "the fixed-point iteration over `known` forward scales (derive's own equality check), the "
               "coupling detection and envelope fitting of `_couplings` (sampled rays only), and `evaluate`."),
    terms=(),
    lean_identity="""
∀ c : Solver.Certificate, Solver.check c = true →
  Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ))
""",
)

ENVELOPE_CERTIFICATE = Claim(
    name="envelope_certificate",
    used_by="not yet consumed by the engine; would be read by solve._couplings / solve._envelope (sampled rules that are a min or max of power laws where axes couple)",
    statement=("An envelope rule (`Solver.EnvelopeRule`: min or max of `pieces`, exponents per axis) reproduces "
               "certified solves: if every uniqueness certificate passes `Solver.uniqueOk` (so each solve's point is "
               "lexicographically maximal over its feasible set S, the rows and the desiderata, `uniqueness_certificate`) "
               "and the rule passes `Solver.envelopeOk` (exact `Rat` arithmetic) on their solves, then each sample "
               "(solve, variable, ray w) names a solve whose point is lexicographically maximal over S in its order, "
               "the variable is one it maximises, and its optimum equals min (or max) over pieces of piece . w. "
               "Certified per derivation for every mu / alpha envelope `derive` reports, sampled at every solve of its "
               "final `_solve` that maximises the variable: each single axis, `_couplings`' pair checks, rays and "
               "finite-difference points. A finite sample: says nothing between solved rays (the rule is sampled, "
               "not exact on the cone), and not about gradients (evaluated at the returned rules, not an LP)."),
    terms=(),
    lean_identity="""
∀ (us : List Solver.Uniqueness) (e : Solver.EnvelopeRule),
  us.all Solver.uniqueOk = true → Solver.envelopeOk (us.map (·.lp)) e = true →
  ∀ s ∈ e.samples, ∃ u ∈ us, Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) ∧
    s.2.1 ∈ u.lp.order ∧ Solver.envValue e s.2.2 = u.lp.at s.2.1
""",
)

UNIQUENESS_CERTIFICATE = Claim(
    name="uniqueness_certificate",
    used_by=("not yet consumed by the engine; would be read by uniqueness.analyse (determined objectives, gauges, trade-offs and face bounds of each lexicographic "
             "solve), certified per derivation by claims.solver_certificates"),
    statement=("What `Solver.uniqueOk` (exact `Rat` arithmetic) certifies about one lexicographic solve u.lp, whose "
               "pins are fixed throughout and whose engine point is x*, over the feasible set S: the rows, and the "
               "desiderata (`disjunctions`: at least one alternative of each holds; the single-alternative ones are "
               "rows). (i) x* satisfies every row and the desiderata, and is the lexicographic maximum over S in the "
               "engine's order (`lex`: for each objective, a proof tree, multipliers y >= 0 at the leaves, an "
               "inconsistency of them at an empty case, a case split over the alternatives of a disjunction at a "
               "node, bounds it by x* over S given the pins and the earlier objectives): the rows alone, or the "
               "union the desiderata make when `derive` kept their solve (`desiderata.enforce`). (ii) Each other bound "
               "(same proof trees) bounds a linear form by its value at x* over every real point of S agreeing "
               "with x* on the pins and the bound's `extra` variables. (iii) Every objective has such a bound on "
               "itself, with no extra fixing (determined: no priority order changes it) or with the pivots before "
               "it fixed (all of them, for a non-pivot). (iv) Each pivot is moved by a symmetry, determined from "
               "below too by the earlier pivots, or a trade-off. (v) A symmetry (`gauge`): x* plus any nonnegative "
               "multiple of its direction stays in S, with the pins and the other pivots fixed and its pivot lowered, "
               "every alternative that holds at x* is kept, and every row of two or more variables not built from "
               "the previous solve's exact scales (`frozen`) keeps its slack exactly: only the bounds on single "
               "tensors' scales move. So x* plus nonnegative multiples of all the directions together stays in S "
               "(the certified one-sided gauge cone), with the pins and the loss's tensors fixed and those rows' slacks unchanged. "
               "(vi) A trade-off: a point of S agreeing with x* on the pins and the other pivots that raises its "
               "partner objective and lowers its pivot; every priority order that maximises the partner first (only "
               "the pins fixed) ends above x* on it. (vii) Each `face` bound (multipliers, checked with the pins and "
               "every objective fixed) bounds a linear form over the lexicographic optimal face by its value at x*; "
               "two per reported quantity pin it to one value. Conditional corollaries: "
               "with the pivots fixed at x*, every priority order over the other objectives has x* as its "
               "lexicographic maximum over S, and every lexicographic maximum agreeing with x* there has x*'s values; "
               "and any priority order that lists the pivots first, in the engine's relative order, and then every "
               "other objective in any order (the pivots maximised, not fixed) has x* as its lexicographic maximum "
               "over S and no other values on the objectives. Certified per derivation: every `_solve_axis` call of `derive`'s final "
               "`_solve`, enforced ones included. Not covered: that every lexicographic maximum of every order "
               "lies in the cone (the Pareto frontier of S need not be, see docs/findings.md: with a pivot lowered "
               "the other objectives are not simultaneously maximal), that a symmetry is a symmetry of the "
               "derivation's tensors (it is of the LP; `uniqueness.symmetry_problems`, by `solve.evaluate`, checks it "
               "for the certified ones, not in Lean), the fixed-point iteration over `known` forward scales, the "
               "trade-offs' alternatives' own optimality, and S as a relaxation: a desideratum alternative reads "
               "the LP's bound variables where no exact scale expression exists. S contains every exactly stable "
               "point that satisfies the desiderata exactly (the bound variables can take the exact scales), so a "
               "bound proved over S holds over the exact set, while a witness is only a point of S."),
    terms=(),
    lean_identity="""
∀ u : Solver.Uniqueness, Solver.uniqueOk u = true → u.Sound
""",
)

FIXED_POINT_CERTIFICATE = Claim(
    name="fixed_point_certificate",
    used_by=("solve._check_previous_solve (the previous-solve fixed point is not stated where `frozen_reads.greatest` "
             "certifies it), certified per derivation by claims.solver_certificates"),
    statement=("What `Solver.fixedPointCheck` (exact `Rat` arithmetic) certifies about `frozen_reads.greatest`'s data: "
               "the formal build (each frozen read on a formal axis t of its own, a read at r^-t, at most 1 for t >= 0; "
               "its rows, case splits, and the exact minimums whose pieces read t, each at most every piece and at "
               "least one of them) and the final solve's rows and splits. Rows read on a ray w >= 0 of the scaling axes, with "
               "envelope constants as uninterpreted values. If the sign table holds (rows and splits get no looser as t "
               "grows, and no other row has a negative coefficient on a minimum; each such minimum's pieces only grow, "
               "read no other such minimum and have it with coefficient 1) and each final-solve constraint is a formal one at t = 0 (or "
               "nonpositive given the formal bound rows x_i <= 0), with each minimum the final solve has no variable "
               "for replaced by its first piece (checked to be its least piece at t = 0), then on every ray, every "
               "point feasible for the formal build at some reads t >= 0, with each such minimum lowered to its value "
               "at t = 0, meets every final-solve constraint; only those minima move, and only down. Certified per "
               "derivation where `greatest` holds. Not covered: that the formal build is the concrete build at each "
               "read <= 1 (`solve.formal`'s sweep, and the exempt `saturate` / `_proved` choices), that the final "
               "solve's lexicographic optimum is over these rows (`lp_certificate`, `uniqueness_certificate`; `holds` "
               "rejects a lowered minimum that is a variable of its rows), that every self-consistent point reads "
               "at most 1 (t >= 0), that the returned point is self-consistent (`frozen_reads.mismatched`, Python), "
               "and that the same other pins bind both points."),
    terms=(),
    lean_identity="""
∀ c : Solver.FixedPoint, Solver.fixedPointCheck c = true → c.Sound
""",
)

CLAIMS: tuple[Claim, ...] = (LP_CERTIFICATE, ENVELOPE_CERTIFICATE, UNIQUENESS_CERTIFICATE, FIXED_POINT_CERTIFICATE)

# further Lean theorems whose axioms the tests check: the certified derivations
# (claims.solver_certificates.CERTIFIED; `Solver.<Name>.lex_max` applies `lp_certificate` to its certificates,
# `Solver.<Name>.sampled_envelopes_match` applies `envelope_certificate` to its sampled envelope rules, `Solver.<Name>.unique`
# applies `uniqueness_certificate` to its uniqueness data, `Solver.<Name>.fixed_point_greatest` applies
# `fixed_point_certificate` to its previous-solve fixed point)
_CERTIFIED = ("MlpSgd", "MlpAdam", "MlpMuon", "MlpPositionsAdam", "DeepTransformerAdam", "TransformerAdam",
              "AttentionScaledAdam", "DeepTiedAdam", "NgptAdam", "DeepGqaAdam", "PrenormTanhHalfSgd",
              "AttentionUnitScoresAdam", "AdapterPinnedAdam")
_WITH_ENVELOPES = ("MlpPositionsAdam",)
_WITH_SEARCHES = _CERTIFIED[4:]
_WITH_FIXED_POINTS = ("TransformerAdam", "AttentionScaledAdam", "AttentionUnitScoresAdam", "AdapterPinnedAdam")
EXTRA_THEOREMS: tuple[str, ...] = tuple(
    f"Solver.{name}.{theorem}"
    for name in _CERTIFIED
    for theorem in ("lex_max", "unique", "pruning_checks")) + tuple(
        f"Solver.{name}.sampled_envelopes_match" for name in _WITH_ENVELOPES) + (
        "Solver.searchCheck_sound",
    ) + tuple(f"Solver.{name}.searches_sound" for name in _WITH_SEARCHES) + (
        "Solver.Controls.accepts_pruning_trace",
        "Solver.Controls.rejects_pruning_omitted_step",
        "Solver.Controls.rejects_pruning_wrong_position",
        "Solver.Controls.rejects_pruning_retargeted",
        "Solver.Controls.rejects_pruning_foreign_lp",
        "Solver.Controls.rejects_pruning_enlarged_base_prefix",
        "Solver.Controls.rejects_pruning_wrong_dual",
        "Solver.Controls.rejects_pruning_wrong_final_state",
        "Solver.Controls.accepts_merged_split",
        "Solver.Controls.accepts_form_shifted_split",
        "Solver.Controls.unshifted_search_passes_all_but_shiftedOk",
        "Solver.Controls.rejects_merged_split_of_unshifted_disjunctions",
        "Solver.Controls.repeated_search_passes_all_but_shiftedOk",
        "Solver.Controls.rejects_repeated_split_member",
        "Solver.lower_feasible",
        "Solver.Controls.accepts_fixed_point",
        "Solver.Controls.rejects_shrinking_piece",
        "Solver.Controls.rejects_loosening_row",
    ) + tuple(f"Solver.{name}.{theorem}" for name in _WITH_FIXED_POINTS
              for theorem in ("fixed_point_greatest", "fixed_point_rejects_flipped"))

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
