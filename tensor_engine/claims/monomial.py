"""RMS certificates for dependent products and quotients (P495)."""
from ..assumptions import (MONOMIAL_DOMAIN, MONOMIAL_INTEGRABILITY, MONOMIAL_MOMENTS, MONOMIAL_SCALES,
                           MONOMIAL_SMALL_BALL, NONZERO_NORM_ROWS, ROW_QUOTIENT_MOMENTS)
from .core import Bounds, Claim, F, PROBABILITY, claim_exports

AREA = "Monomial"
LEAN_IMPORTS = ("TensorEngine.OpsReal", "TensorEngine.Proofs.Monomial.Defs")
AXIOM_IMPORTS = ("TensorEngine.Proofs.Monomial.Row",)
LEAN_OPENS = ("MeasureTheory", "TensorEngine.Monomial")

_DOMAIN = PROBABILITY + """
  (n : ℕ) (X : Fin n → Ω → ℝ) (k : Fin n → ℝ)
  (hr_memlp_two : ∀ i, MemLp (X i) 2 volume)
  (hp_monomial_domain : ∀ i, 0 < lpNorm (X i) 2 volume)
  (hp_monomial_domain : ∀ᵐ ω, ∀ i, k i < 0 → X i ω ≠ 0)"""
_MOMENTS = """
  (w : Fin n → ℝ) (hp_monomial_moments : ∀ i, 0 ≤ w i)
  (hp_monomial_moments : ∑ i, w i ≤ 1)
  (hp_monomial_moments : ∀ i, MemLp (factor (X i) (k i)) (order (w i)) volume)"""
_EVENT = """
  (a : Fin n → ℝ) (π : ℝ) (hp_monomial_small_ball : ∀ i, 0 < k i → 0 < a i)
  (hp_monomial_small_ball : 0 < π)
  (hp_monomial_small_ball : π ≤ volume.real {ω | ∀ i, 0 < k i → a i ≤ unit (X i) ω})"""
_NOTATION = ("For any coupling, s_i = ‖X_i‖₂ positive and finite, U_i = |X_i|/s_i, real powers k_i "
             "(X_i nonzero a.s. for k_i < 0), M = Π |X_i|^k_i, S = Π s_i^k_i and Z = Π U_i^k_i. ")

MONOMIAL_UPPER = Claim(
    name="monomial_upper",
    used_by="monomial exponent (dependent elementwise product upper certificate)",
    statement=_NOTATION + (
        "For w_i ≥ 0 summing to at most one and finite H_i = ‖U_i^k_i‖_{2/w_i} (essential supremum "
        "at w_i = 0), Z and M are square integrable and ‖M‖₂ ≤ S Π H_i."),
    terms=(),
    bounds=Bounds.UPPER,
    rests=(MONOMIAL_DOMAIN, MONOMIAL_MOMENTS),
    lean_identity=_DOMAIN + _MOMENTS + """,
  MemLp (mixed X k) 2 volume ∧ MemLp (raw X k) 2 volume ∧
    lpNorm (raw X k) 2 volume ≤ scale X k * ∏ i, lpNorm (factor (X i) (k i)) (order (w i)) volume
""",
)

MONOMIAL_LOWER = Claim(
    name="monomial_lower",
    used_by="monomial exponent (dependent elementwise product lower certificate)",
    statement=_NOTATION + (
        "For square-integrable Z, b = Σ max(-k_i,0), A = Π U_i^max(k_i,0) and r = 2/(1+b), "
        "A^r is integrable and (E A^r)^(1+b) ≤ E Z². If simultaneously U_i ≥ a_i > 0 for all k_i > 0 "
        "with probability at least π > 0, then ‖M‖₂ ≥ S π^((1+b)/2) Π_{k_i>0} a_i^k_i."),
    terms=(),
    bounds=Bounds.LOWER,
    rests=(MONOMIAL_DOMAIN, MONOMIAL_INTEGRABILITY, MONOMIAL_SMALL_BALL),
    lean_identity=_DOMAIN + """
  (hp_monomial_integrability : MemLp (mixed X k) 2 volume),
  let d := 1 + degree k
  let A := fun ω => numerator k (fun i => unit (X i) ω)
  Integrable (fun ω => A ω ^ (2 / d)) volume ∧
    (∫ ω, A ω ^ (2 / d)) ^ d ≤ ∫ ω, mixed X k ω ^ 2 ∧
    ∀ """ + _EVENT.strip().replace("\n", "\n    ") + """,
      scale X k * (π ^ (d / 2) * numerator k a) ≤ lpNorm (raw X k) 2 volume
""",
)

MONOMIAL_EXPONENT = Claim(
    name="monomial_exponent",
    used_by="dependent elementwise scaling (accumulate the powered input exponents)",
    statement=_NOTATION + (
        "‖M‖₂ = S ‖Z‖₂. At every N > 0 with l_i N^α_i ≤ s_i ≤ u_i N^α_i, l_i > 0, H_i bounding the norms "
        "of monomial_upper and the joint event of monomial_lower, ‖M‖₂ lies between N^(Σ k_i α_i) "
        "times Π min(l_i^k_i,u_i^k_i) times the event multiplier and that power times "
        "Π max(l_i^k_i,u_i^k_i) Π H_i. Fixed arity, powers and uniform constants give the exponent; "
        "the scaling identity adds the powered exponents k_i α_i to an initial partial sum β (start at zero)."),
    terms=((("partial", F(1)), ("factor", F(1))),),
    bounds=Bounds.EXACT,
    rests=(MONOMIAL_DOMAIN, MONOMIAL_MOMENTS, MONOMIAL_SMALL_BALL, MONOMIAL_SCALES),
    lean_identity=_DOMAIN + _MOMENTS + _EVENT + """
  (N : ℝ) (hd_scale_base : 0 < N) (α l u H : Fin n → ℝ)
  (hp_monomial_scales : ∀ i, 0 < l i)
  (hp_monomial_scales : ∀ i, l i * N ^ α i ≤ lpNorm (X i) 2 volume)
  (hp_monomial_scales : ∀ i, lpNorm (X i) 2 volume ≤ u i * N ^ α i)
  (hp_monomial_moments : ∀ i, lpNorm (factor (X i) (k i)) (order (w i)) volume ≤ H i),
  let P := N ^ (∑ i, k i * α i)
  lpNorm (raw X k) 2 volume = scale X k * lpNorm (mixed X k) 2 volume ∧
    (∏ i, min (l i ^ k i) (u i ^ k i)) * P * (π ^ ((1 + degree k) / 2) * numerator k a)
      ≤ lpNorm (raw X k) 2 volume ∧
    lpNorm (raw X k) 2 volume ≤ (∏ i, max (l i ^ k i) (u i ^ k i)) * P * ∏ i, H i
""",
    lean_scaling="""
∀ (N β : ℝ) (n : ℕ) (α k : Fin n → ℝ) (hd_scale_base : 0 < N),
  N ^ β * (∏ i, (N ^ α i) ^ k i) = N ^ ({c0_partial} * β + ∑ i, {c0_factor} * (k i * α i))
""",
)

ROW_QUOTIENT = Claim(
    name="row_quotient",
    used_by="same-row RMS normalisation (row bounds, not bounds on an individual coordinate)",
    statement=("For row mean square m and ε ≥ 0 with m + ε > 0, ms(x / √(m + ε)) = m/(m + ε). "
               "For random rows with this domain a.s., square-integrable m, E m > 0, e = ε/E m and "
               "E[(m/E m)²] ≤ D, the output row mean square is integrable with expectation between "
               "1/(D+e) and 1/(1+e). No inverse moment or coordinate independence."),
    terms=(),
    bounds=Bounds.EXACT,
    rests=(NONZERO_NORM_ROWS, ROW_QUOTIENT_MOMENTS),
    lean_identity="""
(∀ (n : ℕ) (x : Fin n → ℝ) (ε : ℝ) (hp_row_quotient_moments : 0 ≤ ε)
  (hp_nonzero_norm_rows : 0 < Ops.meanSquare n x + ε),
  Ops.meanSquare n (fun i => x i / Real.sqrt (Ops.meanSquare n x + ε)) =
    Ops.meanSquare n x / (Ops.meanSquare n x + ε)) ∧
""" + PROBABILITY + """
  (n : ℕ) (X : Ω → Fin n → ℝ) (ε D : ℝ) (hp_row_quotient_moments : 0 ≤ ε),
  let m := fun ω => Ops.meanSquare n (X ω)
  let s := ∫ ω, m ω
  let e := ε / s
  let Y := fun ω => Ops.meanSquare n (fun i => X ω i / Real.sqrt (m ω + ε))
  ∀ (hr_memlp_two : MemLp m 2 volume) (hp_row_quotient_moments : 0 < s)
    (hp_nonzero_norm_rows : ∀ᵐ ω, 0 < m ω + ε)
    (hp_row_quotient_moments : (∫ ω, (m ω / s) ^ 2) ≤ D),
    Integrable Y volume ∧ 1 / (D + e) ≤ (∫ ω, Y ω) ∧ (∫ ω, Y ω) ≤ 1 / (1 + e)
""",
)

CLAIMS = (MONOMIAL_UPPER, MONOMIAL_LOWER, MONOMIAL_EXPONENT, ROW_QUOTIENT)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
