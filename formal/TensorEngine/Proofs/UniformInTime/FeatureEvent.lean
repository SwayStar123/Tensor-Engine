import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.UniformInTime.Feature

/-! Gaussian initialization supplies nonvanishing hidden-feature movement with probability tending to one. -/

open MeasureTheory ProbabilityTheory Filter TensorEngine.Programs TensorEngine.Programs.GenX
open scoped Topology BigOperators Matrix.Norms.L2Operator

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

private lemma gaussian_square_stats {ι : Type*} [Fintype ι] [DecidableEq ι]
    (hι : 0 < Fintype.card ι) :
    MemLp (fun v : ι → ℝ => (∑ i, v i ^ 2) / Fintype.card ι) 2 (stdG ι) ∧
    (∫ v : ι → ℝ, (∑ i, v i ^ 2) / Fintype.card ι ∂stdG ι) = 1 ∧
    Var[fun v : ι → ℝ => (∑ i, v i ^ 2) / Fintype.card ι; stdG ι] = 2 / Fintype.card ι := by
  let N : ℝ := Fintype.card ι
  have hN : 0 < N := Nat.cast_pos.mpr hι
  have hi (i : ι) : MemLp (fun v : ι → ℝ => v i ^ 2) 2 (stdG ι) :=
    (gaussian_pow_memLp 1 2).comp_measurePreserving (measurePreserving_eval _ i)
  have hmem : MemLp (fun v : ι → ℝ => (∑ i, v i ^ 2) / N) 2 (stdG ι) := by
    simpa only [div_eq_mul_inv] using (memLp_finsetSum Finset.univ (fun i _ => hi i)).mul_const N⁻¹
  have hmean : (∫ v, (∑ i, v i ^ 2) / N ∂stdG ι) = 1 := by
    rw [integral_div, integral_finsetSum _ (fun i _ => (hi i).integrable one_le_two)]
    have he (i : ι) : (∫ v : ι → ℝ, v i ^ 2 ∂stdG ι) = 1 := by
      have hh := integral_map (μ := stdG ι) (φ := fun v : ι → ℝ => v i) (f := fun r : ℝ => r ^ 2)
        (measurable_pi_apply i).aemeasurable (by fun_prop)
      rw [map_coord] at hh
      exact hh.symm.trans integral_sq_std
    simp only [he, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
    exact div_self hN.ne'
  have hvar : Var[fun v : ι → ℝ => (∑ i, v i ^ 2) / N; stdG ι] = 2 / N := by
    have he : (fun v : ι → ℝ => ∑ i, v i ^ 2) = ∑ i, fun v => v i ^ 2 := by
      ext v
      simp
    change Var[fun v : ι → ℝ => (∑ i, v i ^ 2) * N⁻¹; stdG ι] = _
    rw [variance_mul_const, he]
    change Var[∑ i, fun v : ι → ℝ => v i ^ 2; Measure.pi fun _ : ι => gaussianReal 0 1] * N⁻¹ ^ 2 = _
    rw [variance_sum_pi (fun _ => gaussian_pow_memLp 1 2)]
    simp only [gaussian_square_variance, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    change (N * 2) * N⁻¹ ^ 2 = 2 / N
    field_simp
  exact ⟨hmem, hmean, hvar⟩

private lemma gaussian_square_sum_bad_le {ι : Type*} [Fintype ι] [DecidableEq ι]
    (hι : 0 < Fintype.card ι) {δ : ℝ} (hδ : 0 < δ) :
    stdG ι {v | δ ≤ |(∑ i, v i ^ 2) / Fintype.card ι - 1|} ≤
      ENNReal.ofReal (2 / (Fintype.card ι * δ ^ 2)) := by
  obtain ⟨hm, he, hv⟩ := gaussian_square_stats hι
  have hb := meas_ge_le_variance_div_sq hm hδ
  rw [he, hv] at hb
  exact hb.trans_eq (by congr 1; ring)

private lemma gaussian_selection {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι] [DecidableEq κ]
    (e : ι → κ) (he : Function.Injective e) :
    MeasurePreserving (fun w : κ → ℝ => fun i => w (e i)) (stdG κ) (stdG ι) := by
  let L : (κ → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun w i => w (e i)
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  refine ⟨by fun_prop, map_linear_orthonormal L ?_⟩
  intro i j
  simp only [coefOf, L, LinearMap.coe_mk, AddHom.coe_mk, Pi.single_apply]
  by_cases hij : i = j
  · subst j
    simp [eq_comm]
  · have hne : e i ≠ e j := fun h => hij (he h)
    rw [ite_eq_right_iff.mpr (fun h => False.elim (hij h))]
    apply Finset.sum_eq_zero
    intro k _
    split_ifs <;> simp_all

private def matrixDefect (W : Fin n × Fin n → ℝ) : ℝ :=
  (∑ i, ((∑ j, W (i, j) ^ 2) / n - 1) ^ 2) / n +
    (∑ j, ((∑ i, W (i, j) ^ 2) / n - 1) ^ 2) / n

private lemma matrix_defect_bad_le (hn : 0 < n) :
    stdG (Fin n × Fin n) {W | ¬ matrixDefect W ≤ 1 / 1024} ≤ ENNReal.ofReal (4096 / n) := by
  let F (v : Fin n → ℝ) := ((∑ j, v j ^ 2) / n - 1) ^ 2
  have hs := gaussian_square_stats (ι := Fin n) (by simpa using hn)
  have hFi : Integrable F (stdPi n) := by
    simpa only [F, Fintype.card_fin, Pi.sub_apply, stdG_fin] using
      ((hs.1.sub (memLp_const 1)).integrable_sq)
  have hFe : (∫ v, F v ∂stdPi n) = 2 / n := by
    have hh := hs.2.2
    rw [variance_eq_integral hs.1.aemeasurable, hs.2.1] at hh
    simpa only [F, Fintype.card_fin, stdG_fin] using hh
  have hr (i : Fin n) := gaussian_selection (fun j : Fin n => (i, j)) (by
    intro j k h
    exact (Prod.mk.inj h).2)
  have hc (j : Fin n) := gaussian_selection (fun i : Fin n => (i, j)) (by
    intro i k h
    exact (Prod.mk.inj h).1)
  have hir : Integrable (fun W : Fin n × Fin n → ℝ => (∑ i, F (fun j => W (i, j))) / n)
      (stdG (Fin n × Fin n)) := by
    exact (integrable_finsetSum Finset.univ fun i _ => (hr i).integrable_comp_of_integrable hFi).div_const _
  have hic : Integrable (fun W : Fin n × Fin n → ℝ => (∑ j, F (fun i => W (i, j))) / n)
      (stdG (Fin n × Fin n)) := by
    exact (integrable_finsetSum Finset.univ fun j _ => (hc j).integrable_comp_of_integrable hFi).div_const _
  have hi : Integrable (matrixDefect (n := n)) (stdG (Fin n × Fin n)) := hir.add hic
  have he : (∫ W, matrixDefect W ∂stdG (Fin n × Fin n)) = 4 / n := by
    change (∫ W, (∑ i, F (fun j => W (i, j))) / n +
      (∑ j, F (fun i => W (i, j))) / n ∂stdG (Fin n × Fin n)) = _
    rw [integral_add hir hic]
    simp_rw [integral_div]
    have hir' (i : Fin n) : Integrable (fun W : Fin n × Fin n → ℝ => F (fun j => W (i, j)))
        (stdG (Fin n × Fin n)) := (hr i).integrable_comp_of_integrable hFi
    have hic' (j : Fin n) : Integrable (fun W : Fin n × Fin n → ℝ => F (fun i => W (i, j)))
        (stdG (Fin n × Fin n)) := (hc j).integrable_comp_of_integrable hFi
    rw [integral_finsetSum Finset.univ (fun i _ => hir' i),
      integral_finsetSum Finset.univ (fun j _ => hic' j)]
    have her (i : Fin n) : (∫ W, F (fun j => W (i, j)) ∂stdG (Fin n × Fin n)) = 2 / n :=
      by
        have hh := integral_map (μ := stdG (Fin n × Fin n)) (f := F) (hr i).measurable.aemeasurable
          (show AEStronglyMeasurable F _ from
            (show Measurable F by dsimp [F]; fun_prop).aestronglyMeasurable)
        rw [(hr i).map_eq] at hh
        exact hh.symm.trans hFe
    have hec (j : Fin n) : (∫ W, F (fun i => W (i, j)) ∂stdG (Fin n × Fin n)) = 2 / n :=
      by
        have hh := integral_map (μ := stdG (Fin n × Fin n)) (f := F) (hc j).measurable.aemeasurable
          (show AEStronglyMeasurable F _ from
            (show Measurable F by dsimp [F]; fun_prop).aestronglyMeasurable)
        rw [(hc j).map_eq] at hh
        exact hh.symm.trans hFe
    change (∑ i, ∫ W, F (fun j => W (i, j)) ∂stdG (Fin n × Fin n)) / n +
      (∑ j, ∫ W, F (fun i => W (i, j)) ∂stdG (Fin n × Fin n)) / n = _
    simp only [her, hec, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Fintype.card_fin]
    field_simp
    ring
  have hb := (hi.const_mul 1024).measure_le_integral (Eventually.of_forall fun W => by
    dsimp [matrixDefect]
    positivity) (s := {W | ¬ matrixDefect W ≤ 1 / 1024}) (fun W hW => by
      change ¬ matrixDefect W ≤ 1 / 1024 at hW
      change 1 ≤ 1024 * matrixDefect W
      linarith [not_le.mp hW])
  rw [integral_const_mul, he] at hb
  exact hb.trans_eq (by congr 1; ring)

private lemma gaussian_fourth_sum_bad_le (hn : 0 < n) :
    stdPi n {v | ¬ (∑ j, v j ^ 4) ≤ 4 * n} ≤ ENNReal.ofReal (96 / n) := by
  have hb := Limits.lln_pi (gaussianReal 0 1) (gaussian_pow_memLp 1 4) hn (by norm_num : (0 : ℝ) < 1)
  have hv : Var[fun x : ℝ => x ^ 4; gaussianReal 0 1] = 96 := by
    rw [variance_eq_sub (gaussian_pow_memLp 1 4)]
    simp only [Pi.pow_apply, ← pow_mul, (gaussian_moments 1).1, (gaussian_moments 1).2]
    norm_num
  rw [hv, (gaussian_moments 1).1] at hb
  apply (measure_mono ?_).trans (by simpa [stdPi] using hb)
  intro v hv
  change ¬ (∑ j, v j ^ 4) ≤ 4 * n at hv
  change (1 : ℝ) ≤ |(∑ j, v j ^ 4) / n - 3|
  have hh := (lt_div_iff₀ (Nat.cast_pos.mpr hn)).mpr (not_le.mp hv)
  exact (le_abs_self _).trans' (by norm_num at *; linarith)

private lemma matrix_action_bad_le (hn : 0 < n) (x₀ : Fin n → ℝ)
    (hx : (∑ j, x₀ j ^ 2) ≤ n) :
    stdG (Fin n × Fin n) {W | ¬ ((∑ i, (∑ j, W (i, j) / Real.sqrt n * x₀ j) ^ 2) ≤
      (17 / 16 : ℝ) * n ∧ (∑ i, (∑ j, W (i, j) / Real.sqrt n * x₀ j) ^ 4) ≤ 4 * n)} ≤
      ENNReal.ofReal (512 / n) + ENNReal.ofReal (96 / n) := by
  let q : ℝ := (∑ j, x₀ j ^ 2) / n
  have hq0 : 0 ≤ q := by dsimp [q]; positivity
  have hq1 : q ≤ 1 := (div_le_one (Nat.cast_pos.mpr hn)).mpr hx
  by_cases hq : q = 0
  · have hx0 : ∀ j, x₀ j = 0 := by
      have he : ∑ j, x₀ j ^ 2 = 0 := (div_eq_zero_iff.mp hq).resolve_right (Nat.cast_ne_zero.mpr hn.ne')
      intro j
      have hh := Finset.single_le_sum (fun k _ => sq_nonneg (x₀ k)) (Finset.mem_univ j)
      rw [he] at hh
      nlinarith [sq_nonneg (x₀ j)]
    simp [hx0, Nat.cast_nonneg n]
  · have hqpos : 0 < q := lt_of_le_of_ne hq0 (Ne.symm hq)
    have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
    have hsq : Real.sqrt q ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hqpos)
    let v (j : Fin n) := x₀ j / (Real.sqrt n * Real.sqrt q)
    have hv : ∑ j, v j ^ 2 = 1 := by
      simp only [v, div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n), Real.sq_sqrt hq0]
      rw [← Finset.sum_div]
      have he : ∑ j, x₀ j ^ 2 = (n : ℝ) * q := by dsimp [q]; field_simp
      rw [he]
      exact div_self (mul_ne_zero (Nat.cast_ne_zero.mpr hn.ne') hq)
    have hm : Measurable (gaussianRows v) :=
      (LinearMap.continuous_of_finiteDimensional (gaussianRows v)).measurable
    have hmap := gaussianRows_law v hv
    have he (W : Fin n × Fin n → ℝ) (i : Fin n) :
        (∑ j, W (i, j) / Real.sqrt n * x₀ j) = Real.sqrt q * gaussianRows v W i := by
      simp only [gaussianRows, LinearMap.coe_mk, AddHom.coe_mk, Finset.mul_sum, v]
      apply Finset.sum_congr rfl
      intro j _
      field_simp
    let E : Set (Fin n → ℝ) := {z | ¬ (∑ i, z i ^ 2) ≤ (17 / 16 : ℝ) * n}
    let F : Set (Fin n → ℝ) := {z | ¬ (∑ i, z i ^ 4) ≤ 4 * n}
    have hEm : MeasurableSet E := by
      dsimp [E]
      exact (measurableSet_le (show Measurable (fun z : Fin n → ℝ => ∑ i, z i ^ 2) by fun_prop)
        measurable_const).compl
    have hFm : MeasurableSet F := by
      dsimp [F]
      exact (measurableSet_le (show Measurable (fun z : Fin n → ℝ => ∑ i, z i ^ 4) by fun_prop)
        measurable_const).compl
    apply (measure_mono (show _ ⊆ (gaussianRows v) ⁻¹' (E ∪ F) from ?_)).trans
      ((measure_union_le ((gaussianRows v) ⁻¹' E) ((gaussianRows v) ⁻¹' F)).trans ?_)
    · intro W hW
      by_contra hh
      have hg : (∑ i, gaussianRows v W i ^ 2) ≤ (17 / 16 : ℝ) * n ∧
          (∑ i, gaussianRows v W i ^ 4) ≤ 4 * n := by simpa [E, F] using hh
      apply hW
      constructor
      · calc
          _ = q * ∑ i, gaussianRows v W i ^ 2 := by simp [he, mul_pow, Real.sq_sqrt hq0, Finset.mul_sum]
          _ ≤ 1 * ∑ i, gaussianRows v W i ^ 2 := mul_le_mul_of_nonneg_right hq1 (by positivity)
          _ ≤ _ := by simpa using hg.1
      · have hq2 : q ^ 2 ≤ 1 := by nlinarith
        calc
          _ = q ^ 2 * ∑ i, gaussianRows v W i ^ 4 := by
            simp only [he, mul_pow, show Real.sqrt q ^ 4 = q ^ 2 by nlinarith [Real.sq_sqrt hq0],
              Finset.mul_sum]
          _ ≤ 1 * ∑ i, gaussianRows v W i ^ 4 := mul_le_mul_of_nonneg_right hq2 (by positivity)
          _ ≤ _ := by simpa using hg.2
    · rw [← Measure.map_apply hm hEm, ← Measure.map_apply hm hFm, hmap]
      apply add_le_add _ (gaussian_fourth_sum_bad_le hn)
      have hb := gaussian_square_sum_bad_le (ι := Fin n) (by simpa using hn)
        (by norm_num : (0 : ℝ) < 1 / 16)
      apply (measure_mono ?_).trans (by
        simpa only [Fintype.card_fin, stdG_fin] using hb.trans_eq (by congr 1; norm_num; ring))
      intro z hz
      change ¬ (∑ i, z i ^ 2) ≤ (17 / 16 : ℝ) * n at hz
      change (1 / 16 : ℝ) ≤ |(∑ i, z i ^ 2) / n - 1|
      have hh := (lt_div_iff₀ (Nat.cast_pos.mpr hn)).mpr (not_le.mp hz)
      exact (le_abs_self _).trans' (by linarith)

private lemma input_vector_law (n : ℕ) :
    (weightsLaw n).map (fun w => fun i => w.U i 0) = stdPi n := by
  have hm : Measurable (fun w : Weights n => fun i => w.U i 0) := by fun_prop
  rw [weightsLaw_eq_samples, Measure.map_map hm ((measurable_ofSeed n).comp (measurable_samplesSeed n))]
  exact measurePreserving_fst.map_eq

private lemma matrix_array_law (n : ℕ) :
    (weightsLaw n).map (fun w => fun ij : Fin n × Fin n => w.W ij.1 ij.2) = stdG (Fin n × Fin n) := by
  have hm : Measurable (fun w : Weights n => fun ij : Fin n × Fin n => w.W ij.1 ij.2) := by fun_prop
  rw [weightsLaw_eq_samples, Measure.map_map hm ((measurable_ofSeed n).comp (measurable_samplesSeed n))]
  exact (measurePreserving_fst.comp measurePreserving_snd).map_eq

@[fun_prop] private lemma measurable_initial_u (n : ℕ) (j : Fin n) :
    Measurable (fun w : Weights n => u (coordinates w) j) := by
  simp only [u, coordinates, pack, netH1, TensorEngine.Ops.linear_apply, Sum.elim_inl]
  fun_prop

@[fun_prop] private lemma measurable_initial_A (n : ℕ) (i j : Fin n) :
    Measurable (fun w : Weights n => A (coordinates w) i j) := by
  simp only [A, coordinates, pack, Sum.elim_inl, Sum.elim_inr]
  fun_prop

private lemma input_energy_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ (∑ j, u (coordinates w) j ^ 2) ≤ (17 / 16 : ℝ) * n} ≤
      ENNReal.ofReal (512 / n) := by
  have hm : Measurable (fun w : Weights n => fun j => w.U j 0) := by fun_prop
  have hset : MeasurableSet {v : Fin n → ℝ | ¬ (∑ j, v j ^ 2) ≤ (17 / 16 : ℝ) * n} := by
    exact (measurableSet_le (show Measurable (fun v : Fin n → ℝ => ∑ j, v j ^ 2) by fun_prop)
      measurable_const).compl
  have he : {w : Weights n | ¬ (∑ j, u (coordinates w) j ^ 2) ≤ (17 / 16 : ℝ) * n} =
      (fun w : Weights n => fun j => w.U j 0) ⁻¹' {v | ¬ (∑ j, v j ^ 2) ≤ (17 / 16 : ℝ) * n} := by
    ext w
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, (forward_coordinates hn w).1]
  rw [he, ← Measure.map_apply hm hset, input_vector_law]
  have hb := gaussian_square_sum_bad_le (ι := Fin n) (by simpa using hn)
    (by norm_num : (0 : ℝ) < 1 / 16)
  apply (measure_mono ?_).trans (by
    simpa only [stdG_fin, Fintype.card_fin] using hb.trans_eq (by congr 1; norm_num; ring))
  intro v hv
  change ¬ (∑ j, v j ^ 2) ≤ (17 / 16 : ℝ) * n at hv
  change (1 / 16 : ℝ) ≤ |(∑ j, v j ^ 2) / n - 1|
  have hh := (lt_div_iff₀ (Nat.cast_pos.mpr hn)).mpr (not_le.mp hv)
  exact (le_abs_self _).trans' (by linarith)

private lemma input_fourth_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ (∑ j, u (coordinates w) j ^ 4) ≤ 4 * n} ≤ ENNReal.ofReal (96 / n) := by
  have hm : Measurable (fun w : Weights n => fun j => w.U j 0) := by fun_prop
  have hset : MeasurableSet {v : Fin n → ℝ | ¬ (∑ j, v j ^ 4) ≤ 4 * n} :=
    (measurableSet_le (show Measurable (fun v : Fin n → ℝ => ∑ j, v j ^ 4) by fun_prop)
      measurable_const).compl
  have he : {w : Weights n | ¬ (∑ j, u (coordinates w) j ^ 4) ≤ 4 * n} =
      (fun w : Weights n => fun j => w.U j 0) ⁻¹' {v | ¬ (∑ j, v j ^ 4) ≤ 4 * n} := by
    ext w
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, (forward_coordinates hn w).1]
  rw [he, ← Measure.map_apply hm hset, input_vector_law]
  exact gaussian_fourth_sum_bad_le hn

private def normalizedMatrixDefect (M : Matrix (Fin n) (Fin n) ℝ) : ℝ :=
  (∑ i, ((∑ j, M i j ^ 2) - 1) ^ 2) / n + (∑ j, ((∑ i, M i j ^ 2) - 1) ^ 2) / n

private lemma matrix_defect_weights_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ normalizedMatrixDefect (A (coordinates w)) ≤ 1 / 1024} ≤
      ENNReal.ofReal (4096 / n) := by
  have hm : Measurable (fun w : Weights n => fun ij : Fin n × Fin n => w.W ij.1 ij.2) := by fun_prop
  have hset : MeasurableSet {W : Fin n × Fin n → ℝ | ¬ matrixDefect W ≤ 1 / 1024} :=
    (measurableSet_le (show Measurable (matrixDefect (n := n)) by unfold matrixDefect; fun_prop)
      measurable_const).compl
  have he : {w : Weights n | ¬ normalizedMatrixDefect (A (coordinates w)) ≤ 1 / 1024} =
      (fun w : Weights n => fun ij : Fin n × Fin n => w.W ij.1 ij.2) ⁻¹'
        {W | ¬ matrixDefect W ≤ 1 / 1024} := by
    ext w
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, normalizedMatrixDefect, matrixDefect,
      (forward_coordinates hn w).2.1, div_pow, Real.sq_sqrt (Nat.cast_nonneg n), ← Finset.sum_div]
  rw [he, ← Measure.map_apply hm hset, matrix_array_law]
  exact matrix_defect_bad_le hn

@[fun_prop] private lemma measurable_initial_h (n : ℕ) (i : Fin n) :
    Measurable (fun w : Weights n => h (coordinates w) i) := by
  unfold h x
  fun_prop

private lemma sample_initial_coordinates (hn : 0 < n) (p₀ : Samples n) :
    u (coordinates (ofSeed (samplesSeed p₀))) = p₀.1 ∧
      A (coordinates (ofSeed (samplesSeed p₀))) = fun i j => p₀.2.1 (i, j) / Real.sqrt n := by
  constructor
  · ext i
    simpa only [ofSeed, samplesSeed, Sum.elim_inl, Matrix.cons_val_zero] using
      (forward_coordinates hn (ofSeed (samplesSeed p₀))).1 i
  · ext i j
    exact (forward_coordinates hn (ofSeed (samplesSeed p₀))).2.1 i j

private lemma hidden_moments_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ ((∑ i, h (coordinates w) i ^ 2) ≤ (17 / 16 : ℝ) * n ∧
      (∑ i, h (coordinates w) i ^ 4) ≤ 4 * n)} ≤
      ENNReal.ofReal (512 / n) + ENNReal.ofReal (96 / n) := by
  let F : Set (Weights n) := {w | ¬ ((∑ i, h (coordinates w) i ^ 2) ≤ (17 / 16 : ℝ) * n ∧
    (∑ i, h (coordinates w) i ^ 4) ≤ 4 * n)}
  have hFm : MeasurableSet F :=
    ((measurableSet_le (show Measurable (fun w : Weights n => ∑ i, h (coordinates w) i ^ 2) by fun_prop)
      measurable_const).inter
      (measurableSet_le (show Measurable (fun w : Weights n => ∑ i, h (coordinates w) i ^ 4) by fun_prop)
        measurable_const)).compl
  rw [weightsLaw_eq_samples, Measure.map_apply
    ((measurable_ofSeed n).comp (measurable_samplesSeed n)) hFm]
  have hm := hFm.preimage ((measurable_ofSeed n).comp (measurable_samplesSeed n))
  rw [samplesLaw, Measure.prod_apply hm]
  apply le_trans (lintegral_mono (g := fun _ =>
    ENNReal.ofReal (512 / n) + ENNReal.ofReal (96 / n)) fun u₀ => ?_) (by simp)
  have hx : (∑ j, Real.tanh (u₀ j) ^ 2) ≤ n := by
    calc
      _ ≤ ∑ _ : Fin n, (1 : ℝ) := Finset.sum_le_sum fun j _ => (Real.tanh_sq_lt_one _).le
      _ = _ := by simp
  have he (W₀ : Fin n × Fin n → ℝ) (a₀ : Fin n → ℝ) :
      h (coordinates (ofSeed (samplesSeed (u₀, W₀, a₀)))) =
        fun i => ∑ j, W₀ (i, j) / Real.sqrt n * Real.tanh (u₀ j) := by
    funext i
    simp only [h, x, (sample_initial_coordinates hn _).1, (sample_initial_coordinates hn _).2]
  rw [Measure.prod_apply (measurable_prodMk_left hm)]
  have hs (W₀ : Fin n × Fin n → ℝ) :
      (stdPi n) {a₀ | ofSeed (samplesSeed (u₀, W₀, a₀)) ∈ F} =
      if ¬ ((∑ i, (∑ j, W₀ (i, j) / Real.sqrt n * Real.tanh (u₀ j)) ^ 2) ≤ (17 / 16 : ℝ) * n ∧
        (∑ i, (∑ j, W₀ (i, j) / Real.sqrt n * Real.tanh (u₀ j)) ^ 4) ≤ 4 * n) then 1 else 0 := by
    have hpre : {a₀ | ofSeed (samplesSeed (u₀, W₀, a₀)) ∈ F} =
        {a₀ : Fin n → ℝ | ¬ ((∑ i, (∑ j, W₀ (i, j) / Real.sqrt n * Real.tanh (u₀ j)) ^ 2) ≤
          (17 / 16 : ℝ) * n ∧ (∑ i, (∑ j, W₀ (i, j) / Real.sqrt n * Real.tanh (u₀ j)) ^ 4) ≤ 4 * n)} := by
      ext a₀
      simp only [F, Set.mem_ofPred_eq, he]
    rw [hpre]
    split_ifs <;> simp_all
  change (∫⁻ W₀, (stdPi n) {a₀ | ofSeed (samplesSeed (u₀, W₀, a₀)) ∈ F}
    ∂stdG (Fin n × Fin n)) ≤ _
  simp_rw [hs]
  have hset : MeasurableSet {W : Fin n × Fin n → ℝ |
      ¬ ((∑ i, (∑ j, W (i, j) / Real.sqrt n * Real.tanh (u₀ j)) ^ 2) ≤ (17 / 16 : ℝ) * n ∧
        (∑ i, (∑ j, W (i, j) / Real.sqrt n * Real.tanh (u₀ j)) ^ 4) ≤ 4 * n)} := by
    exact ((measurableSet_le (show Measurable (fun W : Fin n × Fin n → ℝ =>
      ∑ i, (∑ j, W (i, j) / Real.sqrt n * Real.tanh (u₀ j)) ^ 2) by fun_prop) measurable_const).inter
      (measurableSet_le (show Measurable (fun W : Fin n × Fin n → ℝ =>
        ∑ i, (∑ j, W (i, j) / Real.sqrt n * Real.tanh (u₀ j)) ^ 4) by fun_prop) measurable_const)).compl
  have hei := lintegral_indicator_one (μ := stdG (Fin n × Fin n)) hset
  simp only [Set.indicator, Set.mem_ofPred_eq, Pi.one_apply] at hei
  rw [hei]
  exact matrix_action_bad_le hn (fun j => Real.tanh (u₀ j)) hx

/-- Initial moments and matrix row and column energies used to certify first-step feature movement. -/
def FeatureGeometry (w : Weights n) : Prop :=
  ‖A (coordinates w)‖ ≤ 8 ∧ (∑ j, u (coordinates w) j ^ 2) ≤ (17 / 16 : ℝ) * n ∧
    (∑ j, u (coordinates w) j ^ 4) ≤ 4 * n ∧
    ((∑ i, h (coordinates w) i ^ 2) ≤ (17 / 16 : ℝ) * n ∧
      (∑ i, h (coordinates w) i ^ 4) ≤ 4 * n) ∧
    normalizedMatrixDefect (A (coordinates w)) ≤ 1 / 1024

private lemma measurableSet_featureGeometry (n : ℕ) : MeasurableSet (FeatureGeometry (n := n)) := by
  unfold FeatureGeometry normalizedMatrixDefect
  apply (measurableSet_le (measurable_operator n) measurable_const).inter
  exact (measurableSet_le (show Measurable (fun w : Weights n => ∑ j, u (coordinates w) j ^ 2)
    by fun_prop) measurable_const).inter
    ((measurableSet_le (show Measurable (fun w : Weights n => ∑ j, u (coordinates w) j ^ 4)
      by fun_prop) measurable_const).inter
      (((measurableSet_le (show Measurable (fun w : Weights n => ∑ i, h (coordinates w) i ^ 2)
        by fun_prop) measurable_const).inter
        (measurableSet_le (show Measurable (fun w : Weights n => ∑ i, h (coordinates w) i ^ 4)
          by fun_prop) measurable_const)).inter
        (measurableSet_le (show Measurable (fun w : Weights n =>
          (∑ i, ((∑ j, A (coordinates w) i j ^ 2) - 1) ^ 2) / (n : ℝ) +
            (∑ j, ((∑ i, A (coordinates w) i j ^ 2) - 1) ^ 2) / (n : ℝ)) by fun_prop) measurable_const)))

/-- The geometric initialization conditions hold with probability tending to one. -/
theorem feature_geometry_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ FeatureGeometry w}) atTop (𝓝 0) := by
  have hb (n : ℕ) (hn : 0 < n) : weightsLaw n {w | ¬ FeatureGeometry w} ≤
      weightsLaw n {w | ¬ ‖A (coordinates w)‖ ≤ 8} + ENNReal.ofReal (512 / n) +
        ENNReal.ofReal (96 / n) + (ENNReal.ofReal (512 / n) + ENNReal.ofReal (96 / n)) +
          ENNReal.ofReal (4096 / n) := by
    have hh := measure_five_failures_le (weightsLaw n)
      (fun w => ‖A (coordinates w)‖ ≤ 8)
      (fun w => (∑ j, u (coordinates w) j ^ 2) ≤ (17 / 16 : ℝ) * n)
      (fun w => (∑ j, u (coordinates w) j ^ 4) ≤ 4 * n)
      (fun w => (∑ i, h (coordinates w) i ^ 2) ≤ (17 / 16 : ℝ) * n ∧
        (∑ i, h (coordinates w) i ^ 4) ≤ 4 * n)
      (fun w => normalizedMatrixDefect (A (coordinates w)) ≤ 1 / 1024)
      FeatureGeometry (fun _ h => h)
    exact hh.trans (add_le_add (add_le_add (add_le_add (add_le_add le_rfl
      (input_energy_bad_le hn)) (input_fourth_bad_le hn)) (hidden_moments_bad_le hn))
      (matrix_defect_weights_bad_le hn))
  have hp := (((operator_bad_tendsto.add (tendsto_ofReal_div_width 512)).add
    (tendsto_ofReal_div_width 96)).add
    ((tendsto_ofReal_div_width 512).add (tendsto_ofReal_div_width 96))).add
    (tendsto_ofReal_div_width 4096)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using hp) (Eventually.of_forall fun _ => zero_le)
  exact eventually_atTop.mpr ⟨1, fun n hn => by simpa only [not_le] using hb n (by omega)⟩

private lemma sample_geometry_iff (hn : 0 < n) (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ)
    (a₀ : Fin n → ℝ) :
    FeatureGeometry (ofSeed (samplesSeed (u₀, W₀, a₀))) ↔
      FeatureGeometry (ofSeed (samplesSeed (u₀, W₀, fun _ => 0))) := by
  simp only [FeatureGeometry, h, x, (sample_initial_coordinates hn _).1,
    (sample_initial_coordinates hn _).2]

private lemma sample_localized_energy (hn : 0 < n) (p₀ : Samples n) :
    localizedBackwardEnergy (coordinates (ofSeed (samplesSeed p₀))) =
      (∑ j, gaussianDot (localizedCoeff p₀.1 p₀.2.1 j) p₀.2.2 ^ 2) / n := by
  unfold localizedBackwardEnergy
  rw [(sample_initial_coordinates hn _).1]
  have hb := backward_eq_map hn p₀.1 p₀.2.1 p₀.2.2
  change b (coordinates (ofSeed (samplesSeed p₀))) = backwardMap p₀.1 p₀.2.1 p₀.2.2 at hb
  rw [hb]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  by_cases hj : |p₀.1 j| ≤ 2
  · simp [hj, localizedCoeff, gaussianDot, backwardMap, mul_comm]
  · simp [hj, localizedCoeff, gaussianDot]

private lemma weighted_energy_le (n : ℕ) (g e : Fin n → ℝ)
    (hg₂ : (∑ j, g j ^ 2) ≤ (17 / 16 : ℝ) * n) (hg₄ : (∑ j, g j ^ 4) ≤ 4 * n)
    (he : (∑ j, (e j - 1) ^ 2) ≤ (n : ℝ) / 1024) :
    (∑ j, g j ^ 2 * e j) ≤ (9 / 8 : ℝ) * n := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => g j ^ 2) (fun j => e j - 1)
  have hp := mul_le_mul hg₄ he (Finset.sum_nonneg fun j _ => sq_nonneg (e j - 1))
    (by positivity : (0 : ℝ) ≤ 4 * n)
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hs : (∑ j, g j ^ 2 * (e j - 1)) ≤ (n : ℝ) / 16 := by
    simp only [← pow_mul, show (2 : ℕ) * 2 = 4 by norm_num] at hcs
    nlinarith
  have hid : (∑ j, g j ^ 2 * e j) = (∑ j, g j ^ 2 * (e j - 1)) + ∑ j, g j ^ 2 := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  linarith

private lemma geometry_trace_lower (hn : 0 < n) (u₀ : Fin n → ℝ)
    (M : Matrix (Fin n) (Fin n) ℝ)
    (hu₂ : (∑ j, u₀ j ^ 2) ≤ (17 / 16 : ℝ) * n) (hu₄ : (∑ j, u₀ j ^ 4) ≤ 4 * n)
    (hv₂ : (∑ i, (∑ j, M i j * Real.tanh (u₀ j)) ^ 2) ≤ (17 / 16 : ℝ) * n)
    (hv₄ : (∑ i, (∑ j, M i j * Real.tanh (u₀ j)) ^ 4) ≤ 4 * n)
    (hD : normalizedMatrixDefect M ≤ 1 / 1024) :
    featureEnergyFloor * n ≤ ∑ j, ∑ i,
      (if |u₀ j| ≤ 2 then M i j * D (∑ k, M i k * Real.tanh (u₀ k)) else 0) ^ 2 := by
  let r (i : Fin n) := ∑ j, M i j ^ 2
  let c (j : Fin n) := ∑ i, M i j ^ 2
  have hr0 : 0 ≤ ∑ i, (r i - 1) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hc0 : 0 ≤ ∑ j, (c j - 1) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  change (∑ i, (r i - 1) ^ 2) / (n : ℝ) + (∑ j, (c j - 1) ^ 2) / (n : ℝ) ≤ 1 / 1024 at hD
  rw [← add_div] at hD
  have hD' := (div_le_iff₀ (Nat.cast_pos.mpr hn)).mp hD
  have hr : (∑ i, (r i - 1) ^ 2) ≤ (n : ℝ) / 1024 := by linarith
  have hc : (∑ j, (c j - 1) ^ 2) ≤ (n : ℝ) / 1024 := by linarith
  have hF : (7 / 8 : ℝ) * n ≤ ∑ i, ∑ j, M i j ^ 2 := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin n => (1 : ℝ)) (fun i => r i - 1)
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one, Fintype.card_fin] at hcs
    have hh := mul_le_mul_of_nonneg_left hr (Nat.cast_nonneg n)
    have hid : (∑ i, (r i - 1)) = (∑ i, ∑ j, M i j ^ 2) - n := by simp [r, Finset.sum_sub_distrib]
    rw [hid] at hcs
    nlinarith [Nat.cast_nonneg (α := ℝ) n]
  exact localized_matrix_trace_lower n u₀ M hF (weighted_energy_le n u₀ c hu₂ hu₄ hc)
    (weighted_energy_le n (fun i => ∑ j, M i j * Real.tanh (u₀ j)) r hv₂ hv₄ hr)

private lemma sample_trace_lower (hn : 0 < n) (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ)
    (hG : FeatureGeometry (ofSeed (samplesSeed (u₀, W₀, fun _ => 0)))) :
    featureEnergyFloor ≤ (∑ j, ∑ i, localizedCoeff u₀ W₀ j i ^ 2) / n := by
  have hg := hG
  unfold FeatureGeometry at hg
  simp only [h, x, (sample_initial_coordinates hn _).1, (sample_initial_coordinates hn _).2] at hg
  apply (le_div_iff₀ (Nat.cast_pos.mpr hn)).mpr
  simpa only [localizedCoeff, backwardCoeff, Matrix.of_apply] using geometry_trace_lower hn u₀
    (Matrix.of (fun i j => W₀ (i, j) / Real.sqrt n)) hg.2.1 hg.2.2.1 hg.2.2.2.1.1 hg.2.2.2.1.2 hg.2.2.2.2

@[fun_prop] private lemma measurable_localized_energy (n : ℕ) :
    Measurable (fun w : Weights n => localizedBackwardEnergy (coordinates w)) := by
  unfold localizedBackwardEnergy
  apply Measurable.div_const
  apply Finset.measurable_sum
  intro j _
  have hu : Measurable (fun w : Weights n => u (coordinates w) j) := by fun_prop
  have hb : Measurable (fun w : Weights n => b (coordinates w) j) := by
    simp only [b, p, a, h, x, u, A, coordinates, pack, netH1, TensorEngine.Ops.linear_apply,
      D, Sum.elim_inl, Sum.elim_inr]
    fun_prop
  exact (hb.pow_const 2).ite (measurableSet_le (continuous_abs.measurable.comp hu) measurable_const) measurable_const

/-- On the geometric event, conditioning on hidden weights gives a vanishing backward-energy failure bound. -/
theorem localized_backward_energy_bad_le (hn : 0 < n) :
    weightsLaw n {w | FeatureGeometry w ∧
      ¬ featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w)} ≤
      ENNReal.ofReal (8192 / (n * (featureEnergyFloor / 2) ^ 2)) := by
  let F : Set (Weights n) := {w | FeatureGeometry w ∧
    ¬ featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w)}
  have hFm : MeasurableSet F := (measurableSet_featureGeometry n).inter
    ((measurableSet_le measurable_const (measurable_localized_energy n)).compl)
  rw [weightsLaw_eq_samples, Measure.map_apply
    ((measurable_ofSeed n).comp (measurable_samplesSeed n)) hFm]
  have hm := hFm.preimage ((measurable_ofSeed n).comp (measurable_samplesSeed n))
  rw [samplesLaw, Measure.prod_apply hm]
  apply le_trans (lintegral_mono (g := fun _ =>
    ENNReal.ofReal (8192 / (n * (featureEnergyFloor / 2) ^ 2))) fun u₀ => ?_) (by simp)
  rw [Measure.prod_apply (measurable_prodMk_left hm)]
  apply le_trans (lintegral_mono (g := fun _ =>
    ENNReal.ofReal (8192 / (n * (featureEnergyFloor / 2) ^ 2))) fun W₀ => ?_) (by simp)
  by_cases hg : FeatureGeometry (ofSeed (samplesSeed (u₀, W₀, fun _ => 0)))
  · have hA : ‖Matrix.of (fun i j => W₀ (i, j) / Real.sqrt n)‖ ≤ 8 := by
      have hh := hg.1
      rw [(sample_initial_coordinates hn _).2] at hh
      exact hh
    have hb := gaussian_square_average_bad_le hn (localizedCoeff u₀ W₀) (δ := featureEnergyFloor / 2)
      (localized_covariance_bound u₀ W₀ hA) (div_pos featureEnergyFloor_bounds.1 (by norm_num))
    apply (measure_mono ?_).trans hb
    intro a₀ ha₀
    have hh := ha₀.2
    change ¬ featureEnergyFloor / 2 ≤
      localizedBackwardEnergy (coordinates (ofSeed (samplesSeed (u₀, W₀, a₀)))) at hh
    rw [sample_localized_energy hn] at hh
    change featureEnergyFloor / 2 ≤ |(∑ j, gaussianDot (localizedCoeff u₀ W₀ j) a₀ ^ 2) / n -
      (∑ j, ∑ i, localizedCoeff u₀ W₀ j i ^ 2) / n|
    exact (neg_le_abs _).trans' (by linarith [sample_trace_lower hn u₀ W₀ hg, not_le.mp hh])
  · have he : {a₀ | ofSeed (samplesSeed (u₀, W₀, a₀)) ∈ F} = ∅ := by
      ext a₀
      simp only [F, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_and]
      intro ha₀
      exact False.elim (hg ((sample_geometry_iff hn u₀ W₀ a₀).mp ha₀))
    change stdPi n {a₀ | ofSeed (samplesSeed (u₀, W₀, a₀)) ∈ F} ≤ _
    rw [he, measure_empty]
    exact zero_le

/-- Localized initial backward energy has a positive floor with probability tending to one. -/
theorem localized_backward_energy_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w |
      ¬ featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w)}) atTop (𝓝 0) := by
  have hb (n : ℕ) (hn : 0 < n) : weightsLaw n {w |
      ¬ featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w)} ≤
      weightsLaw n {w | ¬ FeatureGeometry w} +
        ENNReal.ofReal (8192 / (n * (featureEnergyFloor / 2) ^ 2)) := by
    apply (measure_mono (show {w : Weights n |
      ¬ featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w)} ⊆
      {w | ¬ FeatureGeometry w} ∪ {w | FeatureGeometry w ∧
        ¬ featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w)} from by
          intro w hw
          by_cases hg : FeatureGeometry w
          · exact Or.inr ⟨hg, hw⟩
          · exact Or.inl hg)).trans
    exact (measure_union_le _ _).trans (add_le_add le_rfl (localized_backward_energy_bad_le hn))
  have hp : Tendsto (fun n : ℕ => ENNReal.ofReal (8192 / (n * (featureEnergyFloor / 2) ^ 2)))
      atTop (𝓝 0) := by
    convert tendsto_ofReal_div_width (8192 / (featureEnergyFloor / 2) ^ 2) using 1
    ext n
    congr 1
    ring
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using feature_geometry_bad_tendsto.add hp) (Eventually.of_forall fun _ => zero_le)
  exact eventually_atTop.mpr ⟨1, fun n hn => hb n (by omega)⟩

/-- For nonzero targets and the stated step budget, the executed movement bound fails with vanishing probability. -/
theorem feature_movement_bad_tendsto (η y : ℝ) (hη : 0 < η)
    (hprod : η * |y| ≤ 1 / (3 * featureBackwardCutoff)) (hy : y ≠ 0) :
    Tendsto (fun n => weightsLaw n {w | ¬ featureMovementConstant * η ^ 2 * y ^ 2 ≤
      norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2}) atTop (𝓝 0) := by
  have hβ : 0 < |y| / 2 := div_pos (abs_pos.mpr hy) (by norm_num)
  have hb (n : ℕ) (hn : 0 < n) : weightsLaw n {w | ¬ featureMovementConstant * η ^ 2 * y ^ 2 ≤
      norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2} ≤
      weightsLaw n {w | ¬ featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w)} +
        weightsLaw n {w | ¬ norm₄ (b (coordinates w)) ≤ 16} +
          weightsLaw n {w | ¬ |out (coordinates w)| ≤ |y| / 2} := by
    have hh := measure_five_failures_le (weightsLaw n)
      (fun w => featureEnergyFloor / 2 ≤ localizedBackwardEnergy (coordinates w))
      (fun w => norm₄ (b (coordinates w)) ≤ 16) (fun w => |out (coordinates w)| ≤ |y| / 2)
      (fun _ => True) (fun _ => True)
      (fun w => featureMovementConstant * η ^ 2 * y ^ 2 ≤
        norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2)
      (fun w h => executed_feature_movement_lower hn η y w hη hprod h.1 h.2.1 h.2.2.1)
    simpa only [not_true_eq_false, Set.ofPred_false, measure_empty, add_zero] using hh
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa only [zero_add, add_zero] using
      (localized_backward_energy_bad_tendsto.add backward_bad_tendsto).add (output_bad_tendsto hβ))
    (Eventually.of_forall fun _ => zero_le)
  exact eventually_atTop.mpr ⟨1, fun n hn => hb n (by omega)⟩

/-- With probability tending to one, the first executed step moves hidden features by at least `c η² y²`. -/
theorem feature_learning (η y : ℝ) (hη : 0 < η) (hprod : η * |y| ≤ 1 / (3 * featureBackwardCutoff)) (hy : y ≠ 0) :
    Tendsto (fun n => weightsLaw n {w | featureMovementConstant * η ^ 2 * y ^ 2 ≤
      norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2}) atTop (𝓝 1) := by
  have hbad := feature_movement_bad_tendsto η y hη hprod hy
  have hlo (n : ℕ) : 1 - weightsLaw n {w | ¬ featureMovementConstant * η ^ 2 * y ^ 2 ≤
      norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2} ≤
      weightsLaw n {w | featureMovementConstant * η ^ 2 * y ^ 2 ≤
        norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2} := by
    apply tsub_le_iff_right.mpr
    calc
      _ = weightsLaw n ({w | featureMovementConstant * η ^ 2 * y ^ 2 ≤
          norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2} ∪
            {w | ¬ featureMovementConstant * η ^ 2 * y ^ 2 ≤
              norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2}) := by
        rw [show ({w : Weights n | featureMovementConstant * η ^ 2 * y ^ 2 ≤
          norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2} ∪
            {w | ¬ featureMovementConstant * η ^ 2 * y ^ 2 ≤
              norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2}) = Set.univ from
                Set.union_compl_self _]
        simp
      _ ≤ _ := measure_union_le _ _
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le
    (by simpa only [tsub_zero] using
      ENNReal.Tendsto.sub (tendsto_const_nhds (x := (1 : ENNReal))) hbad (Or.inl ENNReal.one_ne_top))
    tendsto_const_nhds hlo (fun _ => prob_le_one)

end

end TensorEngine.UniformInTime.Tanh
