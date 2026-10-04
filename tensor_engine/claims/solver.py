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

from .core import Claim

AREA = "Solver"
# Lean modules the generated statements import: the certificate data types and the executable checker
LEAN_IMPORTS = ("TensorEngine.Proofs.Solver.Check",)

LP_CERTIFICATE = Claim(
    name="lp_certificate",
    used_by=("solve._solve_axis (each lexicographic step of each axis / ray solve), certified per derivation by "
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
               "coupling detection and envelope fitting of `_couplings`, and `evaluate`."),
    terms=(),
    lean_identity="""
∀ c : Solver.Certificate, Solver.check c = true →
  Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ))
""",
)

ENVELOPE_CERTIFICATE = Claim(
    name="envelope_certificate",
    used_by="solve._couplings / solve._envelope (rules that are a min or max of power laws where axes couple)",
    statement=("An envelope rule (`Solver.EnvelopeRule`: min or max of `pieces`, exponents per axis) reproduces "
               "certified solves: if every certificate passes `Solver.check` and the rule passes "
               "`Solver.envelopeOk` (exact `Rat` arithmetic), then each sample (certificate, variable, ray w) "
               "names a certificate whose solve is lexicographically maximal over the reals, the variable is "
               "one it maximises, and its optimum equals min (or max) over pieces of piece . w. Certified per "
               "derivation for every mu / alpha envelope `derive` reports, sampled at every solve of its final "
               "`_solve` that maximises the variable: each single axis, `_couplings`' pair checks, rays and "
               "finite-difference points. Says nothing between solved rays, and not about gradient envelopes "
               "(read off `evaluate`, not an LP)."),
    terms=(),
    lean_identity="""
∀ (cs : List Solver.Certificate) (e : Solver.EnvelopeRule),
  cs.all Solver.check = true → Solver.envelopeOk cs e = true →
  ∀ s ∈ e.samples, ∃ c ∈ cs, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
    s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1
""",
)

UNIQUENESS_CERTIFICATE = Claim(
    name="uniqueness_certificate",
    used_by=("uniqueness.analyse (order independence up to gauge, trade-offs and face bounds of each lexicographic "
             "solve), certified per derivation by claims.solver_certificates"),
    statement=("What `Solver.uniqueOk` (exact `Rat` arithmetic) certifies about one lexicographic solve u.lp, whose "
               "pins are fixed throughout and whose engine point is x*, over the feasible set S: the rows, and the "
               "desiderata (`disjunctions`: at least one alternative of each holds; the single-alternative ones are "
               "rows). (i) u.lp passes `Solver.check`: x* is the lexicographic maximum over the rows in the engine's "
               "order, and x* satisfies the desiderata. (ii) Each bound (a proof tree: multipliers y >= 0 at the "
               "leaves, an inconsistency of them at an empty case, a case split over the alternatives of a "
               "disjunction at a node) bounds a linear form by its value at x* over every real point of S agreeing "
               "with x* on the pins and the bound's `extra` variables. (iii) Every objective has such a bound on "
               "itself, with no extra fixing (determined: no priority order changes it) or with the pivots before "
               "it fixed (all of them, for a non-pivot). (iv) Each pivot is moved by a symmetry, determined from "
               "below too by the earlier pivots, or a trade-off. (v) A symmetry (`gauge`): x* plus any nonnegative "
               "multiple of its direction stays in S, with the pins and the other pivots fixed and its pivot lowered, "
               "and every row of two or more variables not built from the previous solve's exact scales "
               "(`frozen`) keeps its slack exactly: only the bounds on single tensors' scales move. (vi) A trade-off: "
               "a point of S agreeing with x* on the pins and the other pivots that raises its partner objective and "
               "lowers its pivot; every priority order that maximises the partner first (only the pins fixed) ends "
               "above x* on it. (vii) Each `face` bound (multipliers, checked with the pins and every objective "
               "fixed) bounds a linear form over the lexicographic optimal face by its value at x*; two per "
               "reported quantity pin it to one value. Corollary (order independence given the gauge): with the "
               "pivots fixed at x*, every priority order over the other objectives has x* as its lexicographic "
               "maximum over S, and every lexicographic maximum agreeing with x* there has x*'s values; with no "
               "pivots, every priority order over all objectives. A solve with no trade-off is order independent "
               "up to its gauge. Certified per derivation: every `_solve_axis` call of `derive`'s final `_solve`. "
               "Not covered: that a symmetry is a symmetry of the derivation's tensors (it is of the LP; "
               "`solve.evaluate`, not an LP, would show it), that every point of the symmetry orbit is reached from "
               "every point of S (the quotient by the gauge), the fixed-point iteration over `known` forward "
               "scales, the trade-offs' alternatives' own optimality, and S as a relaxation: a desideratum "
               "alternative reads the LP's bound variables where no exact scale expression exists, so a bound "
               "proved over S holds over the exact set while a witness is only a point of S."),
    terms=(),
    lean_identity="""
∀ u : Solver.Uniqueness, Solver.uniqueOk u = true → u.Sound
""",
)

CLAIMS: tuple[Claim, ...] = (LP_CERTIFICATE, ENVELOPE_CERTIFICATE, UNIQUENESS_CERTIFICATE)

# further Lean theorems whose axioms the tests check: the certified derivations
# (claims.solver_certificates.CERTIFIED; `Solver.<Name>.lex_max` applies `lp_certificate` to its certificates,
# `Solver.<Name>.envelopes_exact` applies `envelope_certificate` to its envelope rules, `Solver.<Name>.unique`
# applies `uniqueness_certificate` to its uniqueness data)
EXTRA_THEOREMS: tuple[str, ...] = tuple(
    f"Solver.{name}.{theorem}"
    for name in ("MlpSgd", "MlpAdam", "MlpMuon", "MlpPositionsAdam", "DeepTransformerAdam", "TransformerAdam",
                 "AttentionScaledAdam", "DeepTiedAdam", "NgptAdam", "DeepGqaAdam")
    for theorem in ("lex_max", "envelopes_exact", "unique"))

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
