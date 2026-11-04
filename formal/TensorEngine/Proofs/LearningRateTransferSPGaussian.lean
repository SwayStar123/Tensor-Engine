/- A positive-probability event for the Gaussian SP initial output.
   This is a conditional Gaussian law bound, not an SP argmin theorem. -/
import TensorEngine.Proofs.LearningRateTransferSP
import TensorEngine.Proofs.NetLaw.Lemmas

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

/-- A fixed, positive standard-Gaussian interval mass. -/
def favorableMass : ENNReal := gaussianReal 0 1 (Set.Icc (3 / 2 : ℝ) 2)

theorem favorableMass_pos : 0 < favorableMass := by
  apply pos_iff_ne_zero.2
  intro h
  have hv := gaussianReal_absolutelyContinuous' 0 (by norm_num : (1 : NNReal) ≠ 0) h
  norm_num at hv

/-- Variances in [1/2,2] give uniformly positive probability of an output in [1,3]. -/
theorem gaussian_favorable (q : NNReal) (hqlo : (1 / 2 : ℝ) ≤ q) (hqhi : (q : ℝ) ≤ 2) :
    favorableMass ≤ gaussianReal 0 q (Set.Icc (1 : ℝ) 3) := by
  rw [Limits.gaussianReal_eq_map_sqrt, Measure.map_apply (by fun_prop) measurableSet_Icc]
  apply measure_mono
  intro z hz
  change (NNReal.sqrt q : ℝ) * z ∈ Set.Icc (1 : ℝ) 3
  rw [Real.coe_sqrt]
  have hq : (2 / 3 : ℝ) ^ 2 ≤ q := by
    norm_num
    linarith
  have hslo : (2 / 3 : ℝ) ≤ Real.sqrt q := Real.le_sqrt_of_sq_le hq
  have hshi : Real.sqrt (q : ℝ) ≤ 3 / 2 := Real.sqrt_le_iff.2 ⟨by norm_num, by linarith⟩
  have hz0 : 0 ≤ z := by linarith [hz.1]
  constructor
  · have h := mul_le_mul hslo hz.1 (by norm_num : (0 : ℝ) ≤ 3 / 2) (Real.sqrt_nonneg _)
    nlinarith
  · have h := mul_le_mul hshi hz.2 hz0 (by norm_num : (0 : ℝ) ≤ 3 / 2)
    linarith

section Conditional

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {n : ℕ}

/-- A Gaussian readout independent of the features has a favorable event wherever their mean square is controlled. -/
theorem independent_readout_favorable (a : Ω → Fin n → ℝ) (ha : Measurable a) :
    favorableMass * μ {ω | Ops.meanSquare n (a ω) ∈ Set.Icc (1 / 2 : ℝ) 2} ≤
      (μ.prod (Programs.stdPi n))
        {z | (∑ i, z.2 i * a z.1 i) / Real.sqrt n ∈ Set.Icc (1 : ℝ) 3} := by
  have hq : Measurable fun ω => Ops.meanSquare n (a ω) := by
    simp only [Ops.meanSquare_eq]
    fun_prop
  have he : MeasurableSet {z : Ω × (Fin n → ℝ) |
      (∑ i, z.2 i * a z.1 i) / Real.sqrt n ∈ Set.Icc (1 : ℝ) 3} := by
    apply measurableSet_Icc.preimage
    fun_prop
  rw [Measure.prod_apply he]
  have hE : MeasurableSet {ω | Ops.meanSquare n (a ω) ∈ Set.Icc (1 / 2 : ℝ) 2} :=
    measurableSet_Icc.preimage hq
  rw [← lintegral_indicator_const (μ := μ) hE favorableMass]
  apply lintegral_mono
  intro ω
  by_cases hw : Ops.meanSquare n (a ω) ∈ Set.Icc (1 / 2 : ℝ) 2
  · rw [Set.indicator_of_mem (show ω ∈ {ω | Ops.meanSquare n (a ω) ∈ Set.Icc (1 / 2 : ℝ) 2} from hw)]
    have hmap := Limits.map_row_gaussian (1 / Real.sqrt n) (a ω)
    have hvariance : (1 / Real.sqrt (n : ℝ)) ^ 2 * ∑ i, a ω i ^ 2 = Ops.meanSquare n (a ω) := by
      rw [Ops.meanSquare_eq, div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
      ring
    rw [hvariance] at hmap
    have hq0 := Ops.meanSquare_nonneg n (a ω)
    have hg := gaussian_favorable (Ops.meanSquare n (a ω)).toNNReal
      (by simpa [Real.coe_toNNReal _ hq0] using hw.1)
      (by simpa [Real.coe_toNNReal _ hq0] using hw.2)
    rw [← hmap, Measure.map_apply (by fun_prop) measurableSet_Icc] at hg
    convert hg using 2
    · rfl
    · ext g
      simp only [Set.mem_preimage, Set.mem_ofPred_eq, mul_one_div]
  · rw [Set.indicator_of_notMem (show ω ∉ {ω | Ops.meanSquare n (a ω) ∈ Set.Icc (1 / 2 : ℝ) 2} from hw)]
    exact bot_le

end Conditional

/-- Canonical SP output of the executable linear MLP at independent Gaussian initialization. -/
def gaussianInitOutput {n : ℕ}
    (z : ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ)) : ℝ :=
  output (fun i j => z.1.2 i j / Real.sqrt n) z.1.1 (fun i => z.2 i / Real.sqrt n)

lemma gaussianInitOutput_eq {n : ℕ} (hn : 0 < n)
    (z : ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ)) :
    gaussianInitOutput z =
      (∑ i, z.2 i * Ops.linear (1 / Real.sqrt n) z.1.2 z.1.1 i) / Real.sqrt n := by
  rw [gaussianInitOutput, output_eq hn]
  simp only [Ops.linear_apply]
  simp_rw [div_mul_eq_mul_div, ← Finset.sum_div, mul_one_div]

/-- The Gaussian SP network has a positive-probability favorable output whenever its second-layer norm is controlled. -/
theorem gaussian_network_favorable {n : ℕ} (hn : 0 < n) :
    favorableMass * ((Programs.stdPi n).prod (Limits.weightLaw n n))
        {z | Ops.meanSquare n (Ops.linear (1 / Real.sqrt n) z.2 z.1) ∈ Set.Icc (1 / 2 : ℝ) 2} ≤
      (((Programs.stdPi n).prod (Limits.weightLaw n n)).prod (Programs.stdPi n))
        {z | gaussianInitOutput z ∈ Set.Icc (1 : ℝ) 3} := by
  have h := independent_readout_favorable ((Programs.stdPi n).prod (Limits.weightLaw n n))
    (fun z => Ops.linear (1 / Real.sqrt n) z.2 z.1) (by
      apply measurable_pi_iff.2
      intro i
      simp only [Ops.linear_apply]
      fun_prop)
  simpa only [gaussianInitOutput_eq hn] using h

/-- The arrays used by `GenX.tState` at initialization, reordered as (features, readout). -/
def gaussianArrays {M n : ℕ} (w₀ w₁ w₂ : Fin M) (Ws : Programs.Idx M n → ℝ) :
    ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ) :=
  ((Programs.GenX.gaussianColumn Ws w₁, Programs.blk Ws w₀), Programs.GenX.gaussianColumn Ws w₂)

lemma measurable_gaussianArrays {M : ℕ} (w₀ w₁ w₂ : Fin M) (n : ℕ) :
    Measurable (gaussianArrays (n := n) w₀ w₁ w₂) :=
  ((Programs.GenX.measurable_gaussianColumn w₁).prodMk (Programs.measurable_blk w₀)).prodMk
    (Programs.GenX.measurable_gaussianColumn w₂)

/-- The executed initialization has the independent Gaussian law used above. -/
theorem gaussianArrays_law {M : ℕ} (w₀ w₁ w₂ : Fin M)
    (h₀₁ : w₀ ≠ w₁) (h₀₂ : w₀ ≠ w₂) (h₁₂ : w₁ ≠ w₂) (n : ℕ) :
    (Programs.matsLaw M n).map (gaussianArrays w₀ w₁ w₂) =
      (((Programs.stdPi n).prod (Limits.weightLaw n n)).prod (Programs.stdPi n)) := by
  let R : ((Fin n → ℝ) × (Fin n → ℝ)) × (Fin n → Fin n → ℝ) →
      ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ) :=
    fun z => ((z.1.1, z.2), z.1.2)
  have hR : Measurable R := by fun_prop
  have hp : ((((Programs.stdPi n).prod (Programs.stdPi n)).prod (Limits.weightLaw n n))).map R
      = (((Programs.stdPi n).prod (Limits.weightLaw n n)).prod (Programs.stdPi n)) := by
    apply Measure.ext_prod₃_iff'.2
    intro s t u hs ht hu
    rw [Measure.map_apply hR ((hs.prod ht).prod hu)]
    have he : R ⁻¹' ((s ×ˢ t) ×ˢ u) = (s ×ˢ u) ×ˢ t := by
      ext z
      simp only [R, Set.mem_preimage, Set.mem_prod]
      tauto
    rw [he]
    simp only [Measure.prod_prod]
    ac_rfl
  have hi := Programs.GenX.matsLaw_map_two_columns_blk (n := n) w₀ w₁ w₂ h₀₁ h₀₂ h₁₂
  rw [← hi, Measure.map_map hR] at hp
  · exact hp
  · exact ((Programs.GenX.measurable_gaussianColumn w₁).prodMk
      (Programs.GenX.measurable_gaussianColumn w₂)).prodMk (Programs.measurable_blk w₀)

/-- A favorable-event bound directly under the engine program's Gaussian driving law. -/
theorem matsLaw_gaussian_favorable {M n : ℕ} (w₀ w₁ w₂ : Fin M)
    (h₀₁ : w₀ ≠ w₁) (h₀₂ : w₀ ≠ w₂) (h₁₂ : w₁ ≠ w₂) (hn : 0 < n) :
    favorableMass * Programs.matsLaw M n
        {Ws | Ops.meanSquare n (Ops.linear (1 / Real.sqrt n) (Programs.blk Ws w₀)
          (Programs.GenX.gaussianColumn Ws w₁)) ∈ Set.Icc (1 / 2 : ℝ) 2} ≤
      Programs.matsLaw M n
        {Ws | gaussianInitOutput (gaussianArrays w₀ w₁ w₂ Ws) ∈ Set.Icc (1 : ℝ) 3} := by
  let E : Set ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) :=
    {z | Ops.meanSquare n (Ops.linear (1 / Real.sqrt n) z.2 z.1) ∈ Set.Icc (1 / 2 : ℝ) 2}
  let F : Set (((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ)) :=
    {z | gaussianInitOutput z ∈ Set.Icc (1 : ℝ) 3}
  have hE : MeasurableSet E := by
    apply measurableSet_Icc.preimage
    simp only [Ops.meanSquare_eq, Ops.linear_apply]
    fun_prop
  have hF : MeasurableSet F := by
    apply measurableSet_Icc.preimage
    change Measurable (fun z => gaussianInitOutput (n := n) z)
    simp only [gaussianInitOutput_eq hn, Ops.linear_apply]
    fun_prop
  have h := gaussian_network_favorable hn
  have hFmap := Measure.map_apply (μ := Programs.matsLaw M n) (measurable_gaussianArrays w₀ w₁ w₂ n) hF
  rw [gaussianArrays_law w₀ w₁ w₂ h₀₁ h₀₂ h₁₂ n] at hFmap
  have hEmap := Measure.map_apply (μ := Programs.matsLaw M n)
    (measurable_gaussianArrays w₀ w₁ w₂ n) (hE.prod MeasurableSet.univ)
  rw [gaussianArrays_law w₀ w₁ w₂ h₀₁ h₀₂ h₁₂ n, Measure.prod_prod, measure_univ, mul_one] at hEmap
  change favorableMass * ((Programs.stdPi n).prod (Limits.weightLaw n n)) E ≤
    (((Programs.stdPi n).prod (Limits.weightLaw n n)).prod (Programs.stdPi n)) F at h
  rw [hEmap, hFmap] at h
  have he : gaussianArrays w₀ w₁ w₂ ⁻¹' (E ×ˢ Set.univ) =
      {Ws | Ops.meanSquare n (Ops.linear (1 / Real.sqrt n) (Programs.blk Ws w₀)
        (Programs.GenX.gaussianColumn Ws w₁)) ∈ Set.Icc (1 / 2 : ℝ) 2} := by
    ext Ws
    simp [E, gaussianArrays]
  rw [he] at h
  exact h

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.favorableMass_pos
#print axioms TensorEngine.LearningRateTransfer.SP.gaussian_favorable
#print axioms TensorEngine.LearningRateTransfer.SP.independent_readout_favorable
#print axioms TensorEngine.LearningRateTransfer.SP.gaussian_network_favorable

#print axioms TensorEngine.LearningRateTransfer.SP.gaussianArrays_law
#print axioms TensorEngine.LearningRateTransfer.SP.matsLaw_gaussian_favorable
