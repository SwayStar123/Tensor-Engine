import Mathlib.MeasureTheory.Measure.Typeclasses.Finite
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Event-level flip-probability bound

`smallGap x` is an abstract event (intended: the cutoff gap is at most `τ x`); no measurability or law of the scores
is assumed. From two-sided probability bounds `c x^β` on it, a flip event squeezed between two small-gap events, and a
conditional lower bound `q`, the flip probability is bracketed. The exponent `β` for any concrete score law is not
proved here.
-/

open MeasureTheory Set

namespace TensorEngine.RouteFlips

/-- The oscillation of a finite vector is bounded by twice its largest absolute coordinate. -/
theorem oscillation_le_two_mul_maxAbs {E : ℕ} (u : Fin E → ℝ) (M : ℝ)
    (hM : ∀ e, |u e| ≤ M) (i j : Fin E) : u j - u i ≤ 2 * M := by
  have hj : u j ≤ M := le_trans (le_abs_self _) (hM j)
  have hi : -u i ≤ M := le_trans (neg_le_abs _) (hM i)
  linarith

/-- Event-level conditional flip-probability bracket. -/
theorem conditional_flip_exponent
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsFiniteMeasure μ]
    (smallGap : ℝ → Set Ω) (flip favorable : Set Ω) (τ r x0 C a q cMinus cPlus β : ℝ)
    (hτ : 0 < τ) (hr : 0 < r) (hC : 0 < C) (ha : 0 < a)
    (hq : 0 ≤ q)
    (hscale : max C (a / 2) * r / τ ≤ x0)
    (hgapLower : ∀ x, 0 < x → x ≤ x0 →
      cMinus * Real.rpow x β ≤ (μ (smallGap x)).toReal)
    (hgapUpper : ∀ x, 0 < x → x ≤ x0 →
      (μ (smallGap x)).toReal ≤ cPlus * Real.rpow x β)
    (hflipUpper : flip ⊆ smallGap (C * r / τ))
    (hwitnessFlip : smallGap (a * r / (2 * τ)) ∩ favorable ⊆ flip)
    (hconditional : q * (μ (smallGap (a * r / (2 * τ)))).toReal ≤
      (μ (smallGap (a * r / (2 * τ)) ∩ favorable)).toReal) :
    q * cMinus * Real.rpow (a * r / (2 * τ)) β ≤ (μ flip).toReal ∧
      (μ flip).toReal ≤ cPlus * Real.rpow (C * r / τ) β := by
  have hhalfPos : 0 < a * r / (2 * τ) := by positivity
  have hhalfScale : a * r / (2 * τ) ≤ x0 := by
    have hmax : a / 2 ≤ max C (a / 2) := le_max_right _ _
    calc
      a * r / (2 * τ) = (a / 2) * r / τ := by ring
      _ ≤ max C (a / 2) * r / τ := by
        exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hmax hr.le) hτ.le
      _ ≤ x0 := hscale
  have hCScale : C * r / τ ≤ x0 := by
    have hmax : C ≤ max C (a / 2) := le_max_left _ _
    exact le_trans (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hmax hr.le) hτ.le) hscale
  have hmuWitness : (μ (smallGap (a * r / (2 * τ)) ∩ favorable)).toReal ≤
      (μ flip).toReal :=
    ENNReal.toReal_mono (MeasureTheory.measure_ne_top μ flip) (measure_mono hwitnessFlip)
  have hmuFlip : (μ flip).toReal ≤ (μ (smallGap (C * r / τ))).toReal :=
    ENNReal.toReal_mono (MeasureTheory.measure_ne_top μ _) (measure_mono hflipUpper)
  constructor
  · have hlower := hgapLower _ hhalfPos hhalfScale
    have := mul_le_mul_of_nonneg_left hlower hq
    nlinarith
  · exact hmuFlip.trans (hgapUpper _ (by positivity) hCScale)


/-- A score vector has a selected-to-unselected gap below the supplied threshold. -/
def CutoffSmallGap {E : ℕ} (A : Finset (Fin E)) (s : Fin E → ℝ) (g : ℝ) : Prop :=
  ∃ i ∈ A, ∃ j ∉ A, s i - s j < g



end TensorEngine.RouteFlips
