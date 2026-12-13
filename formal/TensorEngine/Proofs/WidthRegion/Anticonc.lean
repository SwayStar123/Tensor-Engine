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

private instance (a : ℕ) : MeasureSpace (StdSpace a) where
  toMeasurableSpace := (inferInstance : MeasurableSpace (Fin a → ℝ))
  volume := stdPi a

private instance (a : ℕ) : IsProbabilityMeasure (volume : Measure (StdSpace a)) := by
  change IsProbabilityMeasure (stdPi a)
  infer_instance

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
    exact hσ.symm
  have hYfour : ∀ g : Fin a → ℝ, Y g ^ 2 = (a : ℝ) ^ 2 * |avg g - absMean| ^ (2 * 2) := fun g => by
    simp only [Y]
    rw [mul_pow, pow_mul, sq_abs]
  have hYint : Integrable (fun g => Y g ^ 2) (stdPi a) := by
    simp_rw [hYfour]
    exact hint4.const_mul _
  have hY2 : MemLp Y 2 (stdPi a) := (memLp_two_iff_integrable_sq hYm.aestronglyMeasurable).2 hYint
  have hY4 : ∫ g, Y g ^ 2 ∂(stdPi a) ≤ 256 * M := by
    simp_rw [hYfour]
    rw [integral_const_mul]
    calc (a : ℝ) ^ 2 * ∫ g, |avg g - absMean| ^ (2 * 2) ∂(stdPi a)
        ≤ (a : ℝ) ^ 2 * (((2 * (2 : ℕ) : ℝ) ^ (2 * 2) * M) / (a : ℝ) ^ 2) := by
          gcongr
          exact hbound4
      _ = 256 * M := by
          push_cast
          field_simp
          norm_num
          ring
  have hYsq : σ2 ^ 2 ≤ ∫ g, Y g ^ 2 ∂(stdPi a) := by
    have h1 := variance_eq_sub (μ := stdPi a) hY2
    have h2 := variance_nonneg Y (stdPi a)
    rw [h1] at h2
    have h3 : ∫ g, Y g ∂(stdPi a) = σ2 := hYmean
    simp only [Pi.pow_apply] at h2
    rw [h3] at h2
    linarith
  let Ys : StdSpace a → ℝ := fun g => Y g
  have hpos : 0 < ∫ g, Ys g := by
    change 0 < ∫ g, Y g ∂(stdPi a)
    rw [hYmean]
    exact hσ0
  have hpz := paley_zygmund_identity_holds Ys (1 / 2) hYm.stronglyMeasurable hY2
    (fun g => by positivity) hpos (by norm_num) (by norm_num)
  have hpz' : (1 - 1 / 2) ^ 2 * (∫ g, Y g ∂(stdPi a)) ^ 2 / (∫ g, Y g ^ 2 ∂(stdPi a)) ≤
      (stdPi a {g | 1 / 2 * ∫ g, Y g ∂(stdPi a) ≤ Y g}).toReal := hpz
  clear hpz
  rw [hYmean] at hpz'
  have hν : 0 < ∫ g, Y g ^ 2 ∂(stdPi a) := lt_of_lt_of_le (by positivity) hYsq
  have hlow : σ2 ^ 2 / (4 * (256 * M + 1)) ≤ (1 - 1 / 2) ^ 2 * σ2 ^ 2 / (∫ g, Y g ^ 2 ∂(stdPi a)) := by
    rw [show (1 - 1 / 2 : ℝ) ^ 2 * σ2 ^ 2 = σ2 ^ 2 / 4 by ring, div_div]
    exact div_le_div_of_nonneg_left (by positivity) (by linarith) (by linarith)
  refine hlow.trans (hpz'.trans (ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono ?_)))
  intro g hg
  simp only [Set.mem_setOf_eq] at hg ⊢
  have hle : σ2 / 2 / a ≤ (avg g - absMean) ^ 2 := by
    rw [div_le_iff₀ ha']
    simp only [Y] at hg
    nlinarith
  have hsq : √(σ2 / 2) / √(a : ℝ) = √(σ2 / 2 / a) := (Real.sqrt_div' _ ha'.le).symm
  rw [hsq]
  change _ ≤ |avg g - absMean|
  calc √(σ2 / 2 / a) ≤ √((avg g - absMean) ^ 2) := Real.sqrt_le_sqrt hle
    _ = |avg g - absMean| := Real.sqrt_sq_eq_abs _

end TensorEngine.WidthRegion
