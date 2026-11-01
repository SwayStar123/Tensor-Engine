/- Fixed deterministic C/sqrt(n) cannot give a probability-tending-to-one
   one-step output-discrepancy inequality for the nonzero-target Gaussian network.
   This does not exclude a fixed-confidence statement with a confidence-dependent C. -/
import TensorEngine.Proofs.LongTraining.GaussianRadialResponse
import TensorEngine.Proofs.LongTraining.GaussianStabilityRadialLaw
import TensorEngine.Proofs.LongTraining.GaussianInitialTight
import TensorEngine.Proofs.LongTraining.GaussianExecutedPath

open MeasureTheory Filter Topology
noncomputable section
namespace TensorEngine.LongTraining
open Programs Programs.GenX Programs.Stab GaussianLinear

lemma ofNetwork_radialScale {n : ℕ} (a : ℝ) (θ : GaussianNetwork n) :
    ofNetwork (radialScale a θ) = scaleU a (ofNetwork θ) := rfl

lemma radialScale_output_zero {n : ℕ} (η y a : ℝ) (θ : GaussianNetwork n) :
    gaussianLinearOutput η y n (radialScale a θ) 0 = a * gaussianLinearOutput η y n θ 0 := by
  simp only [gaussianLinearOutput_zero, ← out_ofNetwork, ofNetwork_radialScale, out_scaleU]

lemma gaussianInit_region {n : ℕ} {δ : ℝ} {θ : GaussianNetwork n}
    (h : GaussianLinearInit δ θ) : Region (ofNetwork θ) := by
  have hu := rms_sq (ofNetwork θ).u
  have hv := rms_sq (ofNetwork θ).v
  have hu0 := rms_nonneg (ofNetwork θ).u
  have hv0 := rms_nonneg (ofNetwork θ).v
  change (9 / 16 : ℝ) ≤ ms (ofNetwork θ).u ∧ ms (ofNetwork θ).u ≤ 25 / 16 ∧
    (9 / 16 : ℝ) ≤ ms (ofNetwork θ).v ∧ ms (ofNetwork θ).v ≤ 25 / 16 ∧
    OpNormLe (ofNetwork θ).A 8 ∧ _ at h
  refine ⟨?_, ?_, ?_, ?_, opNormLe_mono (by norm_num) (by norm_num) h.2.2.2.2.1⟩ <;>
    nlinarith [h.1, h.2.1, h.2.2.1, h.2.2.2.1]

lemma radialScale_first_step_difference {n : ℕ} (hn : 0 < n) (η y a : ℝ) (θ : GaussianNetwork n) :
    gaussianLinearOutput η y n (radialScale a θ) 1 - gaussianLinearOutput η y n θ 1 =
      (a - 1) * radialResponse y η a (ofNetwork θ) := by
  simp only [gaussianLinearOutput_trajectory hn, trajectory, ofNetwork_radialScale]
  exact out_step_scaleU y η a (ofNetwork θ)

lemma radialScale_first_step_separation {η a : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    (ha : 0 < a) {n : ℕ} (hn : 0 < n) (hα : 1 / 2 ≤ 1 - a / Real.sqrt n)
    {θ : GaussianNetwork n} (h : GaussianLinearInit (η / 100000000) θ) :
    a * η / 1000000 ≤ Real.sqrt n *
      |gaussianLinearOutput η gaussianTrainingTarget n (radialScale (1 - a / Real.sqrt n) θ) 1 -
        gaussianLinearOutput η gaussianTrainingTarget n θ 1| := by
  have hs : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  have hα' : 1 - a / Real.sqrt n ≤ 2 :=
    (sub_le_self _ (div_nonneg ha.le hs.le)).trans (by norm_num)
  have hf : |out (ofNetwork θ)| ≤ η / 100000000 := by
    rw [out_ofNetwork]
    exact h.2.2.2.2.2
  have hR := radialResponse_lower hη hη' hα hα' (gaussianInit_region h) hf
  have hR0 : 0 ≤ radialResponse gaussianTrainingTarget η (1 - a / Real.sqrt n) (ofNetwork θ) :=
    (by positivity : (0 : ℝ) ≤ η / 1000000).trans hR
  rw [radialScale_first_step_difference hn, abs_mul, abs_of_nonneg hR0]
  have hdiff : |1 - a / Real.sqrt n - 1| = a / Real.sqrt n := by
    rw [show 1 - a / Real.sqrt n - 1 = -(a / Real.sqrt n) by ring,
      abs_neg, abs_of_pos (div_pos ha hs)]
  rw [hdiff]
  calc
    a * η / 1000000 = a * (η / 1000000) := by ring
    _ ≤ a * radialResponse gaussianTrainingTarget η (1 - a / Real.sqrt n) (ofNetwork θ) :=
      mul_le_mul_of_nonneg_left hR ha.le
    _ = _ := by field_simp

lemma paired_discrepancy_bound {q C σ α f F F' L : ℝ}
    (_hq : 0 ≤ q) (hq' : q ≤ 1) (hσ : 0 < σ) (hα : 0 ≤ α) (hα' : α ≤ 1)
    (hf : |σ * f| < 100)
    (hF : |F - L| ≤ q * |f| + C / σ)
    (hF' : |F' - L| ≤ q * |α * f| + C / σ) :
    σ * |F' - F| ≤ 200 + 2 * C := by
  have hqf : q * |f| ≤ |f| := mul_le_of_le_one_left (abs_nonneg _) hq'
  have hqaf : q * |α * f| ≤ |f| := by
    rw [abs_mul, abs_of_nonneg hα]
    exact (mul_le_of_le_one_left (mul_nonneg hα (abs_nonneg _)) hq').trans
      (mul_le_of_le_one_left (abs_nonneg _) hα')
  have htri := abs_sub_le F' L F
  rw [abs_sub_comm L F] at htri
  have hb : |F' - F| ≤ 2 * |f| + 2 * (C / σ) := by linarith
  have hmul := mul_le_mul_of_nonneg_left hb hσ.le
  have he : σ * (2 * |f| + 2 * (C / σ)) = 2 * (σ * |f|) + 2 * C := by field_simp
  rw [he] at hmul
  rw [abs_mul, abs_of_pos hσ] at hf
  linarith

lemma gaussianLinearLimit_initial (η y : ℝ) : gaussianLinearLimit η y 0 = 0 :=
  (gaussianLinearOutput_fixed η y 0).unique (gaussianLinearOutput_init η y)

/-- For the full iid Gaussian network with nonzero target, a deterministic
    `C / sqrt n` one-step discrepancy bound cannot hold with probability tending
    to one. This is already an obstruction at the first executed step. It does
    not rule out confidence-dependent constants on events of fixed probability. -/
theorem gaussian_nonzero_no_fixed_C_probability_one {η q C : ℝ}
    (hη : 0 < η) (hη' : η ≤ 1 / 1000) (hq : 0 ≤ q) (hq' : q ≤ 1) (hC : 0 ≤ C) :
    ¬ Tendsto (fun n => netLawD 2 n {θ |
      ¬ |gaussianLinearOutput η gaussianTrainingTarget n θ 1 - gaussianLinearLimit η gaussianTrainingTarget 1| ≤
        q * |gaussianLinearOutput η gaussianTrainingTarget n θ 0 - gaussianLinearLimit η gaussianTrainingTarget 0| +
          C / Real.sqrt n}) atTop (𝓝 0) := by
  classical
  intro hbad
  simp only [gaussianLinearLimit_initial, sub_zero] at hbad
  let a : ℝ := 1000000 * (201 + 2 * C) / η
  have ha : 0 < a := by dsimp [a]; positivity
  let B : ∀ n, Set (GaussianNetwork n) := fun n => {θ |
    ¬ |gaussianLinearOutput η gaussianTrainingTarget n θ 1 - gaussianLinearLimit η gaussianTrainingTarget 1| ≤
      q * |gaussianLinearOutput η gaussianTrainingTarget n θ 0| + C / Real.sqrt n}
  have hB : ∀ n, MeasurableSet (B n) := by
    intro n
    have h1 := measurable_sgdRun_out id (fun _ => 1) (fun f => f - gaussianTrainingTarget)
      measurable_id measurable_const (by fun_prop) η (n := n) 1
    have h0 := measurable_sgdRun_out id (fun _ => 1) (fun f => f - gaussianTrainingTarget)
      measurable_id measurable_const (by fun_prop) η (n := n) 0
    exact (measurableSet_le (h1.sub_const _).abs ((h0.abs.const_mul q).add_const _)).compl
  have hshift := radialScale_contiguous ha B hB hbad
  let Bad : ∀ n, Set (GaussianNetwork n) := fun n =>
    {θ | ¬ GaussianLinearInit (η / 100000000) θ} ∪
      (B n ∪ (radialScale (1 - a / Real.sqrt n)) ⁻¹' B n)
  have hBad : Tendsto (fun n => netLawD 2 n (Bad n)) atTop (𝓝 0) := by
    apply measure_zero_of_subset_two (fun _ => Set.Subset.rfl)
      (gaussianLinearInit_high_probability (δ := η / 100000000) (by positivity))
    exact measure_zero_of_subset_two (fun _ => Set.Subset.rfl) hbad hshift
  have hquarter := hBad.eventually (gt_mem_nhds (show (0 : ENNReal) < 1 / 4 by norm_num))
  have hrootlim : Tendsto (fun n : ℕ => Real.sqrt (n : ℝ)) atTop atTop :=
    Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop
  have hroot := (tendsto_atTop.1 hrootlim) (2 * a)
  have hfalse : ∀ᶠ n : ℕ in atTop, False := by
    filter_upwards [eventually_gt_atTop 0, hquarter, hroot, gaussian_initial_sqrt_tight]
      with n hn hbadn hrootn htail
    have hs : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
    have hdiv : a / Real.sqrt n ≤ 1 / 2 := by
      rw [div_le_iff₀ hs]
      linarith
    have hα : 1 / 2 ≤ 1 - a / Real.sqrt n := by linarith
    have hα' : 1 - a / Real.sqrt n ≤ 1 := sub_le_self _ (div_nonneg ha.le hs.le)
    let Tail : Set (GaussianNetwork n) :=
      {θ | (100 : ℝ) ≤ |Real.sqrt n * netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]|}
    have hex : ∃ θ : GaussianNetwork n, θ ∉ Bad n ∧ θ ∉ Tail := by
      by_contra hnone
      have hcover : Set.univ ⊆ Bad n ∪ Tail := by
        intro θ _
        by_cases hb : θ ∈ Bad n
        · exact Or.inl hb
        · right
          by_contra ht
          exact hnone ⟨θ, hb, ht⟩
      have hone : (1 : ENNReal) ≤ netLawD 2 n (Bad n) + netLawD 2 n Tail := by
        calc
          1 = netLawD 2 n Set.univ := measure_univ.symm
          _ ≤ netLawD 2 n (Bad n ∪ Tail) := measure_mono hcover
          _ ≤ _ := measure_union_le _ _
      have hh := hone.trans (add_le_add hbadn.le htail)
      have hh' := ENNReal.toReal_mono (by simp : (1 / 4 : ENNReal) + 1 / 4 ≠ ⊤) hh
      norm_num [ENNReal.toReal_add] at hh'
    obtain ⟨θ, hθ, ht⟩ := hex
    have hg : GaussianLinearInit (η / 100000000) θ := by
      by_contra hc
      exact hθ (Or.inl hc)
    have ho : |gaussianLinearOutput η gaussianTrainingTarget n θ 1 - gaussianLinearLimit η gaussianTrainingTarget 1| ≤
        q * |gaussianLinearOutput η gaussianTrainingTarget n θ 0| + C / Real.sqrt n := by
      by_contra hc
      exact hθ (Or.inr (Or.inl hc))
    have hr : |gaussianLinearOutput η gaussianTrainingTarget n (radialScale (1 - a / Real.sqrt n) θ) 1 -
        gaussianLinearLimit η gaussianTrainingTarget 1| ≤
        q * |gaussianLinearOutput η gaussianTrainingTarget n (radialScale (1 - a / Real.sqrt n) θ) 0| +
          C / Real.sqrt n := by
      by_contra hc
      exact hθ (Or.inr (Or.inr hc))
    rw [radialScale_output_zero] at hr
    have hf : |Real.sqrt n * gaussianLinearOutput η gaussianTrainingTarget n θ 0| < 100 :=
      lt_of_not_ge ht
    have hu := paired_discrepancy_bound hq hq' hs (by linarith : 0 ≤ 1 - a / Real.sqrt n)
      hα' hf ho hr
    have hl := radialScale_first_step_separation hη hη' ha hn hα hg
    have haeq : a * η / 1000000 = 201 + 2 * C := by dsimp [a]; field_simp
    rw [haeq] at hl
    linarith
  obtain ⟨n, hn⟩ := hfalse.exists
  exact hn

#print axioms gaussian_nonzero_no_fixed_C_probability_one

/-- The same Gaussian obstruction, stated directly for the executed `tState`
    network and any choice of its driving-array horizon. -/
theorem gaussian_tState_no_fixed_C_probability_one {η q C : ℝ}
    (hη : 0 < η) (hη' : η ≤ 1 / 1000) (hq : 0 ≤ q) (hq' : q ≤ 1) (hC : 0 ≤ C)
    (H : ℕ → ℕ) :
    ¬ Tendsto (fun n => matsLaw (tK (H n) + 1) n {Ws |
      ¬ |executedOutput id (fun _ => 1) (fun f => f - gaussianTrainingTarget) η (H n) n 1 Ws -
          gaussianLinearLimit η gaussianTrainingTarget 1| ≤
        q * |executedOutput id (fun _ => 1) (fun f => f - gaussianTrainingTarget) η (H n) n 0 Ws -
          gaussianLinearLimit η gaussianTrainingTarget 0| + C / Real.sqrt n}) atTop (𝓝 0) := by
  intro h
  apply gaussian_nonzero_no_fixed_C_probability_one hη hη' hq hq' hC
  apply h.congr
  intro n
  let E : Set (GaussianNetwork n) := {θ |
    ¬ |gaussianLinearOutput η gaussianTrainingTarget n θ 1 - gaussianLinearLimit η gaussianTrainingTarget 1| ≤
      q * |gaussianLinearOutput η gaussianTrainingTarget n θ 0 - gaussianLinearLimit η gaussianTrainingTarget 0| +
        C / Real.sqrt n}
  have hE : MeasurableSet E := by
    have h1 := measurable_sgdRun_out id (fun _ => 1) (fun f => f - gaussianTrainingTarget)
      measurable_id measurable_const (by fun_prop) η (n := n) 1
    have h0 := measurable_sgdRun_out id (fun _ => 1) (fun f => f - gaussianTrainingTarget)
      measurable_id measurable_const (by fun_prop) η (n := n) 0
    exact (measurableSet_le (h1.sub_const _).abs (((h0.sub_const _).abs.const_mul q).add_const _)).compl
  have hm := Measure.map_apply (μ := matsLaw (tK (H n) + 1) n)
    (gaussianFullInit_measurable (H n) n) hE
  rw [gaussianFullInit_law] at hm
  simpa only [E, Set.preimage_setOf_eq, gaussianFullInit_output] using hm.symm

#print axioms gaussian_tState_no_fixed_C_probability_one

end TensorEngine.LongTraining
