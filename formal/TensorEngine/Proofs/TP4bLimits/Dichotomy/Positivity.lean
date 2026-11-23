import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits

/- [lem:preserve_positivity, TP4b:3282–3291]
  \label{lem:preserve_positivity}If $F,G:\R\to\R$ preserve positivity
  and are nonnegative,%
  \footnote{
    Obviously $F,G$ need to be measurable for the expectation to make sense but let's not get too pedantic;
    rather all functions in this paper are measurable by default.}
  then
  \[
  \EV F(X)G(Y)>0
  \]
  for any nonzero random variables $X,Y$ with $\EV XY\ge0$.
The uniform law on Fin 3 assigns mass 1/3 to each displayed pair. Both marginals
are centered and nonzero. ReLU is continuous, nonnegative, and positive on (0,∞). -/
/-- Positive covariance on three atoms can coexist with disjoint positive phases [lem:preserve_positivity]. -/
theorem disjoint_positive_phases :
    let X : Fin 3 → ℝ := ![1,-1,0]
    let Y : Fin 3 → ℝ := ![-(1/2),-1,3/2]
    (∑ i, X i) = 0 ∧ (∑ i, Y i) = 0 ∧ X 0 ≠ 0 ∧ Y 0 ≠ 0 ∧
      (∑ i, X i * Y i) / 3 = 1/6 ∧ (∑ i, max (X i) 0 * max (Y i) 0) / 3 = 0 := by
  norm_num [Fin.sum_univ_succ, max_def]

/-- Positive mass in the simultaneous positive region suffices at the disputed call sites [TP4b:3242,3251]. -/
theorem integral_mul_pos_of_overlap {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {X Y : Ω → ℝ} {F G : ℝ → ℝ} (hF : ∀ x, 0 ≤ F x) (hG : ∀ x, 0 ≤ G x)
    (hF' : ∀ x, 0 < x → 0 < F x) (hG' : ∀ x, 0 < x → 0 < G x)
    (hi : Integrable (fun w => F (X w) * G (Y w)) μ)
    (hp : 0 < μ {w | 0 < X w ∧ 0 < Y w}) :
    0 < ∫ w, F (X w) * G (Y w) ∂μ := by
  apply (integral_pos_iff_support_of_nonneg (fun w => mul_nonneg (hF _) (hG _)) hi).2
  exact hp.trans_le (measure_mono fun w hw => (mul_pos (hF' _ hw.1) (hG' _ hw.2)).ne')

end TensorEngine.TP4bLimits
