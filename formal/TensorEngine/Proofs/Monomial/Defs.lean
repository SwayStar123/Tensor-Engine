import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm

/-! Magnitude monomials, their RMS scales and the two parts of the normalised product. -/

open MeasureTheory
open scoped ENNReal

noncomputable section
namespace TensorEngine.Monomial

variable {Ω : Type*} [MeasureSpace Ω] {n : ℕ}

/-- The reciprocal weight convention includes the essential supremum at zero. -/
def order (w : ℝ) : ℝ≥0∞ := 2 / ENNReal.ofReal w

def unit (X : Ω → ℝ) (ω : Ω) : ℝ := |X ω| / lpNorm X 2 volume

def factor (X : Ω → ℝ) (k : ℝ) (ω : Ω) : ℝ := unit X ω ^ k

def raw (X : Fin n → Ω → ℝ) (k : Fin n → ℝ) (ω : Ω) : ℝ := ∏ i, |X i ω| ^ k i

def scale (X : Fin n → Ω → ℝ) (k : Fin n → ℝ) : ℝ := ∏ i, lpNorm (X i) 2 volume ^ k i

def mixed (X : Fin n → Ω → ℝ) (k : Fin n → ℝ) (ω : Ω) : ℝ := ∏ i, factor (X i) (k i) ω

def numerator (k x : Fin n → ℝ) : ℝ := ∏ i, x i ^ max (k i) 0

def degree (k : Fin n → ℝ) : ℝ := ∑ i, max (-k i) 0

end TensorEngine.Monomial
