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

CLAIMS: tuple[Claim, ...] = (LP_CERTIFICATE, ENVELOPE_CERTIFICATE)

# further Lean theorems whose axioms the tests check: the certified derivations
# (claims.solver_certificates.CERTIFIED; `Solver.<Name>.lex_max` applies `lp_certificate` to its certificates,
# `Solver.<Name>.envelopes_exact` applies `envelope_certificate` to its envelope rules)
EXTRA_THEOREMS: tuple[str, ...] = tuple(
    f"Solver.{name}.{theorem}"
    for name in ("MlpSgd", "MlpAdam", "MlpMuon", "MlpPositionsAdam", "DeepTransformerAdam")
    for theorem in ("lex_max", "envelopes_exact"))

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
