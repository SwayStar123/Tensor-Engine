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
    (fun x => by simp [abs_abs]) 1

lemma variance_abs_gauss : variance (fun t : ℝ => |t|) (gaussianReal 0 1) = 1 - absMean ^ 2 := by
  have h := variance_eq_sub (μ := gaussianReal 0 1) memLp_abs_gauss
  rw [h]
  simp only [Pi.pow_apply, sq_abs]
  rw [TensorEngine.integral_sq_gaussianReal_zero]
  simp [absMean]


/-- Σ |g_i| has mean a E|G| and variance a Var|G| under the standard law. -/
lemma sumAbs_second_moment (a : ℕ) :
    ∫ g, ((∑ i, |g i|) - a * absMean) ^ 2 ∂(stdPi a) = a * (1 - absMean ^ 2) := by
  have hv := variance_sum_pi (ι := Fin a) (Ω := fun _ => ℝ) (μ := fun _ => gaussianReal 0 1)
    (X := fun _ x => |x|) (fun _ => memLp_abs_gauss)
  rw [variance_abs_gauss] at hv
  have hm : ∫ g, (∑ i, |g i|) ∂(stdPi a) = a * absMean := by
    rw [integral_finset_sum _ fun i _ => ?_]
    · simp only [fun i => TensorEngine.Programs.integral_stdPi_coord i (f := fun x : ℝ => |x|)
        (by fun_prop)]
      simp [absMean]
    · exact (memLp_abs_gauss.comp_measurePreserving
        (measurePreserving_eval (fun _ : Fin a => gaussianReal 0 1) i)).integrable one_le_two
  rw [variance_eq_integral (by fun_prop)] at hv
  simp only [Finset.sum_apply, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hv
  have hm' : ∫ x : Fin a → ℝ, ∑ c, |x c| ∂(Measure.pi fun _ => gaussianReal 0 1) = a * absMean := hm
  rw [hm'] at hv
  exact hv


private def StdSpace (a : ℕ) := Fin a → ℝ

private instance (a : ℕ) : MeasureSpace (StdSpace a) :=
  { (inferInstanceAs (MeasurableSpace (Fin a → ℝ))) with volume := stdPi a }

private instance (a : ℕ) : IsProbabilityMeasure (volume : Measure (StdSpace a)) :=
  inferInstanceAs (IsProbabilityMeasure (stdPi a))

/-- The empirical mean of |g_i| deviates from E|G| by a constant multiple of 1/√a with probability bounded
    below, uniformly in a (Paley-Zygmund on the squared normalised deviation). -/
lemma meanAbs_anticonc : ∃ p c : ℝ, 0 < p ∧ 0 < c ∧ ∀ a : ℕ, 0 < a →
    p ≤ (stdPi a {g | c / √(a : ℝ) ≤ |(∑ i, |g i|) / a - absMean|}).toReal := by
  set σ2 := 1 - absMean ^ 2 with hσ
  have hσ0 : 0 < σ2 := one_sub_absMean_sq_pos
  have h4 : MemLp (fun t : ℝ => |t|) ((2 * 2 : ℕ) : ℝ≥0∞) (gaussianReal 0 1) := by
    simpa [Real.norm_eq_abs] using
      (memLp_id_gaussianReal' (μ := 0) (v := 1) (((2 * 2 : ℕ) : ℝ≥0∞)) (by simp)).norm
  set M : ℝ := ∫ z, |(|z|) - ∫ b, |b| ∂gaussianReal 0 1| ^ (2 * 2) ∂gaussianReal 0 1 with hM
  have hM0 : 0 ≤ M := integral_nonneg fun _ => by positivity
  refine ⟨σ2 ^ 2 / (4 * (256 * M + 1)), √(σ2 / 2), by positivity, by positivity, fun a ha => ?_⟩
  obtain ⟨hint4, hbound4⟩ := TensorEngine.Rate.iid_mean_even_moment (gaussianReal 0 1)
    (f := fun t : ℝ => |t|) (p := 2) (n := a) (by norm_num) ha h4
  have ha' : (0 : ℝ) < a := Nat.cast_pos.2 ha
  let avg : (Fin a → ℝ) → ℝ := fun g => (∑ i, |g i|) / a
  let Y : (Fin a → ℝ) → ℝ := fun g => a * (avg g - absMean) ^ 2
  have hYm : Measurable Y := by
    unfold Y avg
    fun_prop
  have hYmean : ∫ g, Y g ∂(stdPi a) = σ2 := by
    have h := sumAbs_second_moment a
    have : ∀ g : Fin a → ℝ, Y g = (1 / a) * ((∑ i, |g i|) - a * absMean) ^ 2 := fun g => by
      simp only [Y, avg]
      field_simp
    simp_rw [this]
    rw [integral_const_mul, h]
    field_simp
  sorry

end TensorEngine.WidthRegion
