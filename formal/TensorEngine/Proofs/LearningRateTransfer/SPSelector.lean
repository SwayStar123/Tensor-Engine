/- A measurable maximal learning-rate minimizer for the executed Gaussian SP network. -/
import TensorEngine.Proofs.LearningRateTransferSPInitMoments
import TensorEngine.Proofs.LearningRateTransferSPNoTransfer
import TensorEngine.Proofs.LearningRateTransferSPSmallProbability
import TensorEngine.Proofs.LearningRateTransfer.MeasurableArgmin

open Set MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

open Programs Programs.GenX

def initLoss (n : ℕ) (Ws : Idx 13 n → ℝ) (η : ℝ) : ℝ :=
  loss (-1) η (initA Ws) (initU Ws) (initV Ws)

@[fun_prop]
theorem continuous_initA (n : ℕ) : Continuous (initA : (Idx 13 n → ℝ) → Fin n → Fin n → ℝ) := by
  unfold initA blk
  fun_prop

@[fun_prop]
theorem continuous_initU (n : ℕ) : Continuous (initU : (Idx 13 n → ℝ) → Fin n → ℝ) := by
  apply continuous_pi
  intro i
  simp only [initU, gaussianColumn, Ops.linear_apply, blk]
  fun_prop

@[fun_prop]
theorem continuous_initV (n : ℕ) : Continuous (initV : (Idx 13 n → ℝ) → Fin n → ℝ) := by
  unfold initV gaussianColumn
  simp only [Ops.linear_apply, blk]
  fun_prop

theorem continuous_initLoss (n : ℕ) :
    Continuous (fun p : (Idx 13 n → ℝ) × ℝ => initLoss n p.1 p.2) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have he : (fun p : (Idx 13 0 → ℝ) × ℝ => initLoss 0 p.1 p.2) = fun _ => (1 / 2 : ℝ) := by
      funext p
      simp [initLoss, loss, stepOutput, netOut_apply]
    rw [he]
    exact continuous_const
  · simp only [initLoss, loss, stepOutput_eq hn, output_eq hn]
    fun_prop

def gaussianArgmin (n : ℕ) (Ws : Idx 13 n → ℝ) : ℝ :=
  maxArgmin (initLoss n) 0 2 Ws

def gaussianMinArgmin (n : ℕ) (Ws : Idx 13 n → ℝ) : ℝ :=
  minArgmin (initLoss n) 0 2 Ws

theorem gaussianArgmin_measurable (n : ℕ) : Measurable (gaussianArgmin n) :=
  measurable_maxArgmin (by norm_num) (continuous_initLoss n)

theorem gaussianArgmin_isArgmin (n : ℕ) (Ws : Idx 13 n → ℝ) :
    IsArgminOn (initLoss n Ws) 0 2 (gaussianArgmin n Ws) :=
  maxArgmin_isArgmin (by norm_num) (continuous_initLoss n) Ws

theorem gaussianMinArgmin_measurable (n : ℕ) : Measurable (gaussianMinArgmin n) :=
  measurable_minArgmin (by norm_num) (continuous_initLoss n)

theorem gaussianMinArgmin_isArgmin (n : ℕ) (Ws : Idx 13 n → ℝ) :
    IsArgminOn (initLoss n Ws) 0 2 (gaussianMinArgmin n Ws) :=
  minArgmin_isArgmin (by norm_num) (continuous_initLoss n) Ws

theorem le_gaussianArgmin_of_zero {n : ℕ} (Ws : Idx 13 n → ℝ) {η : ℝ}
    (hη : η ∈ Icc 0 2) (hz : initLoss n Ws η = 0) : η ≤ gaussianArgmin n Ws := by
  apply le_maxArgmin (by norm_num) (continuous_initLoss n) Ws
  refine ⟨hη, fun ζ hζ => ?_⟩
  rw [hz]
  exact div_nonneg (sq_nonneg _) (by norm_num)

theorem gaussianMinArgmin_le_of_zero {n : ℕ} (Ws : Idx 13 n → ℝ) {η : ℝ}
    (hη : η ∈ Icc 0 2) (hz : initLoss n Ws η = 0) : gaussianMinArgmin n Ws ≤ η := by
  apply minArgmin_le (by norm_num) (continuous_initLoss n) Ws
  refine ⟨hη, fun ζ hζ => ?_⟩
  rw [hz]
  exact div_nonneg (sq_nonneg _) (by norm_num)

theorem gaussianArgmin_ge_of_large_root {n : ℕ} (Ws : Idx 13 n → ℝ)
    (hroot : ∃ η ∈ Icc (1 / 100 : ℝ) 2, initLoss n Ws η = 0) :
    (1 / 100 : ℝ) ≤ gaussianArgmin n Ws := by
  obtain ⟨η, hη, hz⟩ := hroot
  exact hη.1.trans (le_gaussianArgmin_of_zero Ws ⟨by linarith [hη.1], hη.2⟩ hz)

/-- The measurable largest compact minimizer has nonvanishing mass away from zero. -/
theorem gaussianArgmin_mass_away_zero :
    0 < favorableMass / 2 ∧
      ∀ᶠ n in atTop, favorableMass / 2 ≤
        matsLaw 13 n {Ws | (1 / 100 : ℝ) ≤ |gaussianArgmin n Ws - 0|} := by
  obtain ⟨hp, hbound⟩ := gaussian_large_argmin_probability
  refine ⟨hp, ?_⟩
  filter_upwards [hbound] with n hn
  apply hn.trans (measure_mono ?_)
  intro Ws hWs
  obtain ⟨η, hη, hz, _⟩ := hWs
  have h := gaussianArgmin_ge_of_large_root Ws ⟨η, hη, hz⟩
  change (1 / 100 : ℝ) ≤ |gaussianArgmin n Ws - 0|
  simpa only [sub_zero] using h.trans (le_abs_self _)

/-- Canonical SP with all three groups trained has a measurable compact argmin
    that does not converge to zero under its Gaussian initialization. -/
theorem gaussianArgmin_not_cvp_zero :
    ¬ CvP (fun n => matsLaw 13 n) gaussianArgmin 0 := by
  intro h
  have hlim := h (1 / 100) (by norm_num)
  have hzero : favorableMass / 2 ≤ 0 :=
    le_of_tendsto_of_tendsto tendsto_const_nhds hlim gaussianArgmin_mass_away_zero.2
  exact (not_le_of_gt gaussianArgmin_mass_away_zero.1) hzero

theorem gaussian_sp_measurable_counterexample :
    (∀ n, Measurable (gaussianArgmin n)) ∧
      (∀ n Ws, IsArgminOn (initLoss n Ws) 0 2 (gaussianArgmin n Ws)) ∧
      ¬ CvP (fun n => matsLaw 13 n) gaussianArgmin 0 :=
  ⟨gaussianArgmin_measurable, gaussianArgmin_isArgmin, gaussianArgmin_not_cvp_zero⟩

/-- With probability tending to one, the smallest optimal rate is at most 1/n. -/
theorem gaussianMinArgmin_reciprocal_bound :
    Tendsto (fun n => matsLaw 13 n {Ws | 1 / (n : ℝ) < gaussianMinArgmin n Ws}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    gaussian_small_argmin_probability (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_ge_atTop 1] with n hn
  apply measure_mono
  intro Ws hbad hgood
  obtain ⟨η, hη, hz, _⟩ := hgood
  have hnR : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hrecip : 1 / (n : ℝ) ≤ 1 := (div_le_one (by linarith : (0 : ℝ) < n)).mpr hnR
  have hmin := gaussianMinArgmin_le_of_zero Ws ⟨hη.1, by linarith [hη.2]⟩ hz
  exact (not_lt_of_ge (hmin.trans hη.2)) hbad

theorem gaussianMinArgmin_cvp_zero :
    CvP (fun n => matsLaw 13 n) gaussianMinArgmin 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    gaussianMinArgmin_reciprocal_bound (Eventually.of_forall fun _ => zero_le) ?_
  have hsmall : ∀ᶠ n : ℕ in atTop, 1 / (n : ℝ) < ε :=
    (tendsto_order.mp tendsto_one_div_atTop_nhds_zero_nat).2 _ hε
  filter_upwards [hsmall] with n hn
  apply measure_mono
  intro Ws hbad
  change ε ≤ |gaussianMinArgmin n Ws - 0| at hbad
  have hnonneg := (gaussianMinArgmin_isArgmin n Ws).1.1
  change 1 / (n : ℝ) < gaussianMinArgmin n Ws
  have hbad' : ε ≤ gaussianMinArgmin n Ws := by
    simpa only [sub_zero, abs_of_nonneg hnonneg] using hbad
  exact hn.trans_le hbad'

/-- The same Gaussian SP network has both a shrinking measurable argmin and a
    measurable argmin that fails to shrink; argmin selection matters. -/
theorem gaussian_sp_argmin_selection_contrast :
    (∀ n, Measurable (gaussianMinArgmin n)) ∧
      (∀ n Ws, IsArgminOn (initLoss n Ws) 0 2 (gaussianMinArgmin n Ws)) ∧
      CvP (fun n => matsLaw 13 n) gaussianMinArgmin 0 ∧
      ¬ CvP (fun n => matsLaw 13 n) gaussianArgmin 0 :=
  ⟨gaussianMinArgmin_measurable, gaussianMinArgmin_isArgmin, gaussianMinArgmin_cvp_zero,
    gaussianArgmin_not_cvp_zero⟩

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.gaussianArgmin_measurable
#print axioms TensorEngine.LearningRateTransfer.SP.gaussianArgmin_isArgmin
#print axioms TensorEngine.LearningRateTransfer.SP.gaussianArgmin_ge_of_large_root
#print axioms TensorEngine.LearningRateTransfer.SP.gaussian_sp_measurable_counterexample
#print axioms TensorEngine.LearningRateTransfer.SP.gaussianMinArgmin_measurable
#print axioms TensorEngine.LearningRateTransfer.SP.gaussianMinArgmin_isArgmin
#print axioms TensorEngine.LearningRateTransfer.SP.gaussianMinArgmin_reciprocal_bound
#print axioms TensorEngine.LearningRateTransfer.SP.gaussian_sp_argmin_selection_contrast
