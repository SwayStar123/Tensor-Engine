import TensorEngine.Proofs.LongTraining.GaussianLinearExec

/-! The initial Gaussian output is tight at the central-limit scale. -/

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX Programs.Stab GaussianLinear

lemma gaussian_row_tail {n : ℕ} (a : Fin n → ℝ) (k : ℝ) {D : ℝ} (hD : 0 < D) :
    stdPi n {v | D ≤ |(∑ i, v i * a i) * k|} ≤
      ENNReal.ofReal ((k ^ 2 * ∑ i, a i ^ 2) / D ^ 2) := by
  let V : NNReal := (k ^ 2 * ∑ i, a i ^ 2).toNNReal
  have hmeas : Measurable (fun v : Fin n → ℝ => (∑ i, v i * a i) * k) := by fun_prop
  have hset : MeasurableSet {x : ℝ | D ≤ |x|} := measurableSet_le measurable_const measurable_abs
  change stdPi n ((fun v => (∑ i, v i * a i) * k) ⁻¹' {x : ℝ | D ≤ |x|}) ≤ _
  rw [← Measure.map_apply hmeas hset]
  change (Measure.pi fun _ : Fin n => gaussianReal 0 1).map _ _ ≤ _
  rw [Limits.map_row_gaussian]
  have hc := meas_ge_le_variance_div_sq (memLp_id_gaussianReal (μ := 0) (v := V) 2) hD
  change (gaussianReal 0 V) {x | D ≤ |x - ∫ y, y ∂gaussianReal 0 V|} ≤
    ENNReal.ofReal (Var[(fun x : ℝ => x); gaussianReal 0 V] / D ^ 2) at hc
  simpa only [integral_id_gaussianReal, sub_zero, variance_fun_id_gaussianReal, V,
    Real.coe_toNNReal _ (by positivity : 0 ≤ k ^ 2 * ∑ i, a i ^ 2)] using hc

lemma gaussian_readout_tail {n : ℕ} (hn : 0 < n) (U : Fin n → Fin 2 → ℝ)
    (W : Fin n → Fin n → ℝ) {D : ℝ} (hD : 0 < D)
    (hu : ms (fun i => U i 0) ≤ 25 / 16)
    (hW : OpNormLe (fun i j => W i j / Real.sqrt n) 8) :
    stdPi n {v | D ≤ |Real.sqrt n * netOut id W U v ![1, 0]|} ≤ ENNReal.ofReal (100 / D ^ 2) := by
  let a := netH2 id W U ![1, 0]
  have h := gaussian_row_tail a (Real.sqrt n / n) hD
  have hfun : ∀ v, Real.sqrt n * netOut id W U v ![1, 0] = (∑ i, v i * a i) * (Real.sqrt n / n) := by
    intro v
    rw [netOut_apply]
    simp only [id_eq, a]
    ring
  simp_rw [hfun]
  refine h.trans (ENNReal.ofReal_le_ofReal ?_)
  have he : (Real.sqrt n / n) ^ 2 * ∑ i, a i ^ 2 = ms a := by
    unfold ms
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp
  rw [he]
  apply div_le_div_of_nonneg_right _ (sq_nonneg D)
  let θ : GaussianNetwork n := (U, W, fun _ => 0)
  have hm := rms_mv_le (by norm_num : (0 : ℝ) ≤ 8) hW (fun i => U i 0)
  have hs : ms a ≤ 64 * ms (fun i => U i 0) := by
    have heq : GaussianLinear.mv (fun i j => W i j / Real.sqrt n) (fun i => U i 0) = a := mv_ofNetwork θ
    rw [heq] at hm
    have hsq := (sq_le_sq₀ (rms_nonneg a) (mul_nonneg (by norm_num) (rms_nonneg (fun i => U i 0)))).mpr hm
    simpa only [mul_pow, rms_sq, show (8 : ℝ) ^ 2 = 64 by norm_num] using hsq
  linarith

def GaussianLinearUWGood {n : ℕ} (θ : GaussianNetwork n) : Prop :=
  ms (fun i => θ.1 i 0) ≤ 25 / 16 ∧ OpNormLe (fun i j => θ.2.1 i j / Real.sqrt n) 8

lemma gaussian_initial_good_tail {n : ℕ} (hn : 0 < n) {D : ℝ} (hD : 0 < D) :
    netLawD 2 n {θ | GaussianLinearUWGood θ ∧ D ≤ |Real.sqrt n * netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]|} ≤
      ENNReal.ofReal (100 / D ^ 2) := by
  let S : Set (GaussianNetwork n) := {θ | GaussianLinearUWGood θ ∧
    D ≤ |Real.sqrt n * netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]|}
  have hS : MeasurableSet S := by
    apply MeasurableSet.inter _ (measurableSet_le measurable_const
      ((measurable_const.mul (measurable_netOut measurable_id n)).abs))
    change MeasurableSet {θ : GaussianNetwork n | ms (fun i => θ.1 i 0) ≤ 25 / 16 ∧
      OpNormLe (fun i j => θ.2.1 i j / Real.sqrt n) 8}
    have hU : Measurable (fun θ : GaussianNetwork n => ms (fun i => θ.1 i 0)) := by
      unfold ms
      fun_prop
    have hW : Measurable (fun θ : GaussianNetwork n => fun i j => θ.2.1 i j / Real.sqrt n) := by fun_prop
    exact (measurableSet_le hU measurable_const).inter ((measurableSet_opNormLe n 8).preimage hW)
  change netLawD 2 n S ≤ _
  unfold netLawD
  rw [Measure.prod_apply hS]
  calc
    _ ≤ ∫⁻ _U, ENNReal.ofReal (100 / D ^ 2) ∂Limits.weightLaw n 2 := by
      apply lintegral_mono
      intro U
      dsimp only
      rw [Measure.prod_apply (measurable_prodMk_left hS)]
      calc
        _ ≤ ∫⁻ _W, ENNReal.ofReal (100 / D ^ 2) ∂Limits.weightLaw n n := by
          apply lintegral_mono
          intro W
          dsimp only
          by_cases hgood : ms (fun i => U i 0) ≤ 25 / 16 ∧ OpNormLe (fun i j => W i j / Real.sqrt n) 8
          · have hs : Prod.mk W ⁻¹' (Prod.mk U ⁻¹' S) =
                {v | D ≤ |Real.sqrt n * netOut id W U v ![1, 0]|} := by
              ext v
              simp only [Set.mem_preimage, S, Set.mem_ofPred_eq, GaussianLinearUWGood]
              exact and_iff_right hgood
            rw [hs]
            exact gaussian_readout_tail hn U W hD hgood.1 hgood.2
          · have hs : Prod.mk W ⁻¹' (Prod.mk U ⁻¹' S) = ∅ := by
              ext v
              simp only [Set.mem_preimage, S, Set.mem_ofPred_eq, GaussianLinearUWGood, Set.mem_empty_iff_false]
              tauto
            rw [hs, measure_empty]
            exact zero_le
        _ = _ := by simp
    _ = _ := by simp

/-- A fixed central-limit-scale interval retains at least three quarters of the Gaussian initial law. -/
theorem gaussian_initial_sqrt_tight :
    ∀ᶠ n : ℕ in atTop, netLawD 2 n
      {θ | (100 : ℝ) ≤ |Real.sqrt n * netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]|} ≤ 1 / 4 := by
  have he := (gaussianLinearInit_high_probability (δ := 1) (by norm_num)).eventually
    (gt_mem_nhds (show (0 : ENNReal) < 1 / 8 by norm_num))
  filter_upwards [he, eventually_gt_atTop 0] with n hn hn0
  have hsub : {θ : GaussianNetwork n | (100 : ℝ) ≤ |Real.sqrt n * netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]|} ⊆
      {θ | ¬ GaussianLinearInit 1 θ} ∪
      {θ | GaussianLinearUWGood θ ∧ (100 : ℝ) ≤ |Real.sqrt n * netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]|} := by
    intro θ hθ
    by_cases hinit : GaussianLinearInit 1 θ
    · exact Or.inr ⟨⟨hinit.2.1, hinit.2.2.2.2.1⟩, hθ⟩
    · exact Or.inl hinit
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
  have hb := gaussian_initial_good_tail hn0 (D := 100) (by norm_num)
  calc
    _ ≤ (1 / 8 : ENNReal) + ENNReal.ofReal (100 / (100 : ℝ) ^ 2) := add_le_add hn.le hb
    _ ≤ 1 / 4 := by
      have hh : (1 / 8 : ENNReal) + ENNReal.ofReal (100 / (100 : ℝ) ^ 2) =
          ENNReal.ofReal ((1 / 8 : ℝ) + 100 / (100 : ℝ) ^ 2) := by
        rw [ENNReal.ofReal_add (by norm_num) (by norm_num)]
        congr 1
        rw [ENNReal.ofReal_div_of_pos (by norm_num : (0 : ℝ) < 8)]
        norm_num
      rw [hh]
      have hh' : (1 / 4 : ENNReal) = ENNReal.ofReal (1 / 4 : ℝ) := by
        rw [ENNReal.ofReal_div_of_pos (by norm_num)]
        norm_num
      rw [hh']
      exact ENNReal.ofReal_le_ofReal (by norm_num)

#print axioms gaussian_initial_sqrt_tight

end TensorEngine.LongTraining
