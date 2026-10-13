/- Rational brackets of the standard normal CDF Φ over a box of arguments, an executable check (exact `Rat`
   arithmetic and `decide`, the imports of `Proofs/ActLower/Check.lean`), sound by `ActLower.cdfOk_sound`
   (`Proofs/Gelu/CdfSeries.lean`).

   Φ(q) = 1/2 + I(q)/√(2π) with I(q) = ∫_0^q e^{−t²/2} dt. The Maclaurin partial sums of e^{−u} (u = t²/2 ≥ 0)
   alternate around it, so integrating them, I(q) lies between the partial sums
   `cdfSeries q (2m)` ≤ I(q) ≤ `cdfSeries q (2m + 1)` (q ≥ 0), where
   `cdfSeries q n` = Σ_{k<n} c_k q^{2k+1}/(2k+1), c_k = (−1)^k/(2^k k!) (`cdfCoef`, by its recursion).
   √(2π) ∈ [`sqrtTwoPiLo`, `sqrtTwoPiHi`] = [2.506628274631, 2.506628274632] (checked by squaring against π's
   20-digit bounds). Negative arguments by Φ(−q) = 1 − Φ(q). The check `cdfOk m a b lo hi` accepts iff a ≤ b, lo is
   below the lower bound at a and hi above the upper bound at b (Φ is increasing). The brackets are tight (~1e-12 plus
   the truncation) for |q| up to a few units when m is large enough (m = 30 covers |q| ≤ 4); for large |q| they are
   valid but loose. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Basic.Real.Basic

namespace TensorEngine.ActLower

variable {α : Type} [DivisionRing α]

/-- c_k = (−1)^k / (2^k k!): c_0 = 1, c_{k+1} = −c_k / (2 (k + 1)). -/
def cdfCoef : ℕ → α
  | 0 => 1
  | k + 1 => -cdfCoef k / (2 * ((k : α) + 1))

/-- Σ_{k<n} c_k q^{2k+1} / (2k+1), the integral over [0, q] of the n-term Maclaurin sum of e^{−t²/2}. -/
def cdfSeries (q : α) : ℕ → α
  | 0 => 0
  | k + 1 => cdfSeries q k + cdfCoef k * q ^ (2 * k + 1) / (2 * (k : α) + 1)

/-- A rational lower bound of √(2π). -/
def sqrtTwoPiLo : ℚ := 2506628274631 / 1000000000000

/-- A rational upper bound of √(2π). -/
def sqrtTwoPiHi : ℚ := 2506628274632 / 1000000000000

/-- A rational lower bound of Φ(q) from 2m series terms. -/
def cdfLower (m : ℕ) (q : ℚ) : ℚ :=
  if 0 ≤ q then 1 / 2 + max (cdfSeries q (2 * m)) 0 / sqrtTwoPiHi
  else 1 / 2 - cdfSeries (-q) (2 * m + 1) / sqrtTwoPiLo

/-- A rational upper bound of Φ(q) from 2m + 1 series terms. -/
def cdfUpper (m : ℕ) (q : ℚ) : ℚ :=
  if 0 ≤ q then 1 / 2 + cdfSeries q (2 * m + 1) / sqrtTwoPiLo
  else 1 / 2 - max (cdfSeries (-q) (2 * m)) 0 / sqrtTwoPiHi

/-- `lo ≤ Φ(v) ≤ hi` for every v ∈ [a, b] (m: the number of series term pairs). -/
def cdfOk (m : ℕ) (a b lo hi : ℚ) : Bool :=
  decide (a ≤ b) && decide (lo ≤ cdfLower m a) && decide (cdfUpper m b ≤ hi)

end TensorEngine.ActLower
