/- The abstract value of a tensor: the exponent the engine's rule computes, with explicit constants, a width
   threshold and the stated assumptions it rests on (a certificate), and what it means for a quantity (`Holds`). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.AbsInt

open Rules Exp

/-- A tensor's certificate: exponent, upper constant `hi`, lower constant `lo` (`some`: two-sided), width threshold
    `N0`, and the names of the stated assumptions (`assumptions.py`) it rests on. -/
structure Cert where
  exp : Exp
  hi : ℝ
  lo : Option ℝ
  N0 : ℝ
  stated : List String := []

/-- The certificate of exponent `e` with constants `(hi, lo, N0)`. -/
def Cert.of (e : Exp) (k : ℝ × Option ℝ × ℝ) (stated : List String) : Cert := ⟨e, k.1, k.2.1, k.2.2, stated⟩

variable (A : Finset String) (r : String → ℝ)

/-- `q` lies within the certificate beyond its threshold: `q N ≤ hi N^(2 val exp)`, and `≥ lo N^(2 val exp)` with
    `lo > 0` when declared. -/
def Holds (q : ℝ → ℝ) (c : Cert) : Prop :=
  (∀ l, c.lo = some l → 0 < l) ∧ ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N →
    q N ≤ c.hi * N ^ (2 * val A r c.exp) ∧ ∀ l, c.lo = some l → l * N ^ (2 * val A r c.exp) ≤ q N

variable {A r}

/-- A certificate held by a nonnegative quantity has a nonnegative upper constant. -/
theorem Holds.hi_nonneg {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) (h0 : ∀ N, 0 ≤ q N) : 0 ≤ c.hi := by
  have hN : 1 ≤ max c.N0 1 := le_max_right _ _
  exact nonneg_of_mul_nonneg_left ((h0 _).trans (h.2 _ hN (le_max_left _ _)).1)
    (Real.rpow_pos_of_pos (by linarith) _)

end TensorEngine.AbsInt
