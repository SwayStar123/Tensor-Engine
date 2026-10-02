/- Rational bracket checks for the Gaussian activation moments (the atoms the coefficient checker can use;
   `tensor_engine/claims/act_lower.py` mirrors `bracketOk` in exact `Fraction` arithmetic and computes the
   enclosures). Executable: only `Rat` arithmetic and `decide`, the same imports as
   `Proofs/Coefficients/Check.lean`, so the checker can call it under `decide +kernel`.

   `bracketOk k a b lo hi = true` certifies lo ≤ m_k(v) ≤ hi for every variance v ∈ [a, b] (a ≥ 0), where
   m_k(v) is E φ(z)² or E φ'(z)² for z ~ N(0, v) and φ the executed activation (soundness:
   `ActLower.bracketOk_sound`, `Proofs/ActLower/Brackets.lean`). Each test compares the enclosure with a closed-form
   bound that is monotone in v, evaluated at the box end where it is weakest; the bounds with a square root are
   tested by squaring (no irrational number is computed), and no test divides (so the casts to ℝ are plain):

   | moment            | lower bound (at a or b)         | upper bound                         |
   |-------------------|---------------------------------|-------------------------------------|
   | tanhSq    E tanh²   | v/(1 + 3v)            (at a)  | 1 − 1/√(1 + 2v)          (at b)     |
   | siluSq    E silu²   | v/4                   (at a)  | v/2                      (at b)     |
   | sigmoidSq E σ²      | 1/4 + v/(4(4 + 3v))   (at a)  | 1/2 − 1/(4√(1 + v/2))    (at b)     |
   | reluD     E relu'²  | 1/2 (needs a > 0)             | 1/2                                 |
   | tanhD     E tanh'²  | 1/√(1 + 4v)           (at b)  | (1 + 2v)/(1 + 3v)        (at a)     |
   | sigmoidD  E σ'²     | 1/(16√(1 + v))        (at b)  | (2 + v)/(8(4 + 3v))      (at a)     |
   | siluD     E silu'²  | 1/8                           | 9/4                                 |
   | geluSq    E gelu²   | v/4                   (at a)  | v/2                      (at b)     |
   | geluD     E gelu'²  | 1/4                           | 13/16                               |
   (gelu is the exact GELU x Φ(x), `TensorEngine/OpsReal/Gelu.lean`; its brackets: `Proofs/Gelu/Gaussian.lean`.) -/
import Mathlib.Basic.Real.Basic

namespace TensorEngine.ActLower

/-- The Gaussian moments with rational brackets: E φ(z)² (`...Sq`) and E φ'(z)² (`...D`) for z ~ N(0, v). -/
inductive Moment where
  | tanhSq | siluSq | sigmoidSq | reluD | tanhD | sigmoidD | siluD | geluSq | geluD
  deriving DecidableEq, Repr

/-- `lo ≤ m_k(v) ≤ hi` for every v ∈ [a, b]: a rational test (see the table in the module doc). -/
def bracketOk : Moment → Rat → Rat → Rat → Rat → Bool
  | .tanhSq, a, b, lo, hi =>
    decide (0 ≤ a) && decide (a ≤ b) && decide (lo * (1 + 3 * a) ≤ a) &&
      (decide (1 ≤ hi) || decide ((1 - hi) * (1 - hi) * (1 + 2 * b) ≤ 1))
  | .siluSq, a, b, lo, hi =>
    decide (0 ≤ a) && decide (a ≤ b) && decide (4 * lo ≤ a) && decide (b ≤ 2 * hi)
  | .sigmoidSq, a, b, lo, hi =>
    decide (0 ≤ a) && decide (a ≤ b) && decide ((4 * lo - 1) * (4 + 3 * a) ≤ a) &&
      (decide (1 ≤ 2 * hi) || decide (2 * ((1 - 2 * hi) * (1 - 2 * hi)) * (2 + b) ≤ 1))
  | .reluD, a, b, lo, hi =>
    decide (0 < a) && decide (a ≤ b) && decide (2 * lo ≤ 1) && decide (1 ≤ 2 * hi)
  | .tanhD, a, b, lo, hi =>
    decide (0 ≤ a) && decide (a ≤ b) && (decide (lo ≤ 0) || decide (lo * lo * (1 + 4 * b) ≤ 1)) &&
      decide (1 + 2 * a ≤ hi * (1 + 3 * a))
  | .sigmoidD, a, b, lo, hi =>
    decide (0 ≤ a) && decide (a ≤ b) && (decide (lo ≤ 0) || decide (256 * (lo * lo) * (1 + b) ≤ 1)) &&
      decide (2 + a ≤ hi * (8 * (4 + 3 * a)))
  | .siluD, a, b, lo, hi =>
    decide (0 ≤ a) && decide (a ≤ b) && decide (8 * lo ≤ 1) && decide (9 ≤ 4 * hi)
  | .geluSq, a, b, lo, hi =>
    decide (0 ≤ a) && decide (a ≤ b) && decide (4 * lo ≤ a) && decide (b ≤ 2 * hi)
  | .geluD, a, b, lo, hi =>
    decide (0 ≤ a) && decide (a ≤ b) && decide (4 * lo ≤ 1) && decide (13 ≤ 16 * hi)

end TensorEngine.ActLower
