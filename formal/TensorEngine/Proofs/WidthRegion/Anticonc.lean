import TensorEngine.Proofs.WidthRegion.Empirical
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.ActLower.HomMean
import TensorEngine.Proofs.AttnBall.SmallBall
import TensorEngine.Proofs.Programs.Rate.IID

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
open TensorEngine.Programs (stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

/-- The mean absolute value of a standard normal. -/
def absMean : ℝ := ∫ t, |t| ∂gaussianReal 0 1

lemma absMean_sq : absMean ^ 2 = 2 / Real.pi := by
  have h := ActLower.integral_abs_gauss 1
  have hpi : 0 < Real.pi := Real.pi_pos
  unfold absMean
  rw [h, mul_pow, Real.sq_sqrt (by positivity)]
  push_cast
  field_simp

lemma one_sub_absMean_sq_pos : 0 < 1 - absMean ^ 2 := by
  rw [absMean_sq]
  have := Real.pi_gt_three
  have h : 2 / Real.pi < 1 := (div_lt_one Real.pi_pos).2 (by linarith)
  linarith

lemma memLp_abs_gauss : MemLp (fun t : ℝ => |t|) 2 (gaussianReal 0 1) :=
  Limits.memLp_two_of_growth (f := fun t : ℝ => |t|) (by fun_prop) (C := 1) (p := 1)
    (fun x => by simp [abs_abs]; linarith [abs_nonneg x]) 1

lemma variance_abs_gauss : variance (fun t : ℝ => |t|) (gaussianReal 0 1) = 1 - absMean ^ 2 := by
  have h := variance_eq_sub (μ := gaussianReal 0 1) memLp_abs_gauss
  rw [h]
  simp only [Pi.pow_apply, sq_abs]
  rw [TensorEngine.integral_sq_gaussianReal_zero]
  simp [absMean]

end TensorEngine.WidthRegion
