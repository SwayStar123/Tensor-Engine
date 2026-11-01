import TensorEngine.Proofs.UniformInTime.Feature

/-! Gaussian initialization supplies nonvanishing hidden-feature movement with probability tending to one. -/

open MeasureTheory ProbabilityTheory Filter TensorEngine.Programs TensorEngine.Programs.GenX
open scoped Topology BigOperators Matrix.Norms.L2Operator

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

private lemma gaussian_square_sum_bad_le {ι : Type*} [Fintype ι] [DecidableEq ι]
    (hι : 0 < Fintype.card ι) {δ : ℝ} (hδ : 0 < δ) :
    stdG ι {v | δ ≤ |(∑ i, v i ^ 2) / Fintype.card ι - 1|} ≤
      ENNReal.ofReal (2 / (Fintype.card ι * δ ^ 2)) := by
  let N : ℝ := Fintype.card ι
  have hN : 0 < N := Nat.cast_pos.mpr hι
  have hi (i : ι) : MemLp (fun v : ι → ℝ => v i ^ 2) 2 (stdG ι) :=
    (gaussian_pow_memLp 1 2).comp_measurePreserving (measurePreserving_eval _ i)
  let F (v : ι → ℝ) := (∑ i, v i ^ 2) / N
  have hmem : MemLp F 2 (stdG ι) := by
    simpa only [F, div_eq_mul_inv] using (memLp_finsetSum Finset.univ (fun i _ => hi i)).mul_const N⁻¹
  have hmean : (∫ v, F v ∂stdG ι) = 1 := by
    dsimp [F]
    rw [integral_div, integral_finsetSum _ (fun i _ => (hi i).integrable one_le_two)]
    have he (i : ι) : (∫ v : ι → ℝ, v i ^ 2 ∂stdG ι) = 1 := by
      have hh := integral_map (μ := stdG ι) (φ := fun v : ι → ℝ => v i) (f := fun r : ℝ => r ^ 2)
        (measurable_pi_apply i).aemeasurable (by fun_prop)
      rw [map_coord] at hh
      exact hh.symm.trans gaussian_square_mean
    simp only [he, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
    exact div_self hN.ne'
  have hvar : Var[F; stdG ι] = 2 / N := by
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
  have hb := meas_ge_le_variance_div_sq hmem hδ
  rw [hmean, hvar] at hb
  exact hb.trans_eq (by
    congr 1
    dsimp [N]
    ring)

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
    weightsLaw n {w | ¬ (∑ j, u (coordinates w) j ^ 2) ≤ 2 * n} ≤ ENNReal.ofReal (2 / n) := by
  have hm : Measurable (fun w : Weights n => fun j => w.U j 0) := by fun_prop
  have hset : MeasurableSet {v : Fin n → ℝ | ¬ (∑ j, v j ^ 2) ≤ 2 * n} := by
    exact (measurableSet_le (show Measurable (fun v : Fin n → ℝ => ∑ j, v j ^ 2) by fun_prop) measurable_const).compl
  have he : {w : Weights n | ¬ (∑ j, u (coordinates w) j ^ 2) ≤ 2 * n} =
      (fun w : Weights n => fun j => w.U j 0) ⁻¹' {v | ¬ (∑ j, v j ^ 2) ≤ 2 * n} := by
    ext w
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, (forward_coordinates hn w).1]
  rw [he, ← Measure.map_apply hm hset, input_vector_law]
  have hb := gaussian_square_sum_bad_le (ι := Fin n) (by simpa using hn) (by norm_num : (0 : ℝ) < 1)
  apply (measure_mono ?_).trans (by simpa only [stdG_fin, Fintype.card_fin, one_pow, mul_one] using hb)
  intro v hv
  change ¬ (∑ j, v j ^ 2) ≤ 2 * n at hv
  change (1 : ℝ) ≤ |(∑ j, v j ^ 2) / n - 1|
  apply (le_abs_self _).trans'
  have hh := (lt_div_iff₀ (Nat.cast_pos.mpr hn)).mpr (not_le.mp hv)
  linarith

private lemma matrix_energy_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ (n : ℝ) / 2 ≤ ∑ i, ∑ j, A (coordinates w) i j ^ 2} ≤
      ENNReal.ofReal (8 / n) := by
  have hm : Measurable (fun w : Weights n => fun ij : Fin n × Fin n => w.W ij.1 ij.2) := by fun_prop
  let E : Set (Fin n × Fin n → ℝ) := {W | (∑ ij, W ij ^ 2) / (n : ℝ) ^ 2 < 1 / 2}
  have hset : MeasurableSet E := measurableSet_lt (by fun_prop) measurable_const
  have he : {w : Weights n | ¬ (n : ℝ) / 2 ≤ ∑ i, ∑ j, A (coordinates w) i j ^ 2} =
      (fun w : Weights n => fun ij : Fin n × Fin n => w.W ij.1 ij.2) ⁻¹' E := by
    ext w
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, E, (forward_coordinates hn w).2.1,
      div_pow, Real.sq_sqrt (Nat.cast_nonneg n), ← Finset.sum_div, Fintype.sum_prod_type, not_le]
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    rw [div_lt_iff₀ (sq_pos_of_pos hn')]
    rw [div_lt_iff₀ hn']
    constructor <;> intro h <;> nlinarith
  rw [he, ← Measure.map_apply hm hset, matrix_array_law]
  have hb := gaussian_square_sum_bad_le (ι := Fin n × Fin n) (by simpa using Nat.mul_pos hn hn)
    (by norm_num : (0 : ℝ) < 1 / 2)
  apply (measure_mono ?_).trans (hb.trans ?_)
  · intro W hW
    change (∑ ij, W ij ^ 2) / (n : ℝ) ^ 2 < 1 / 2 at hW
    simp only [Fintype.card_prod, Fintype.card_fin, Nat.cast_mul]
    change (1 / 2 : ℝ) ≤ |(∑ ij, W ij ^ 2) / ((n : ℝ) * n) - 1|
    rw [← pow_two]
    exact (neg_le_abs _).trans' (by linarith)
  · apply ENNReal.ofReal_le_ofReal
    simp only [Fintype.card_prod, Fintype.card_fin, Nat.cast_mul]
    have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
    apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
    nlinarith

/-- Operator, input energy, and matrix energy bounds used to certify initial hidden movement. -/
def FeatureGeometry (w : Weights n) : Prop :=
  ‖A (coordinates w)‖ ≤ 8 ∧ (∑ j, u (coordinates w) j ^ 2) ≤ 2 * n ∧
    (n : ℝ) / 2 ≤ ∑ i, ∑ j, A (coordinates w) i j ^ 2

private lemma measurableSet_featureGeometry (n : ℕ) : MeasurableSet (FeatureGeometry (n := n)) := by
  have hu : Measurable (fun w : Weights n => ∑ j, u (coordinates w) j ^ 2) := by fun_prop
  have hA : Measurable (fun w : Weights n => ∑ i, ∑ j, A (coordinates w) i j ^ 2) := by fun_prop
  exact (measurableSet_le (measurable_operator n) measurable_const).inter
    ((measurableSet_le hu measurable_const).inter (measurableSet_le measurable_const hA))

/-- The geometric initialization conditions hold with probability tending to one. -/
theorem feature_geometry_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ FeatureGeometry w}) atTop (𝓝 0) := by
  have hb (n : ℕ) (hn : 0 < n) : weightsLaw n {w | ¬ FeatureGeometry w} ≤
      weightsLaw n {w | ¬ ‖A (coordinates w)‖ ≤ 8} + ENNReal.ofReal (2 / n) + ENNReal.ofReal (8 / n) := by
    have hh := measure_five_failures_le (weightsLaw n)
      (fun w => ‖A (coordinates w)‖ ≤ 8) (fun w => (∑ j, u (coordinates w) j ^ 2) ≤ 2 * n)
      (fun w => (n : ℝ) / 2 ≤ ∑ i, ∑ j, A (coordinates w) i j ^ 2) (fun _ => True) (fun _ => True)
      FeatureGeometry (fun _ h => ⟨h.1, h.2.1, h.2.2.1⟩)
    simp only [not_true_eq_false, Set.ofPred_false, measure_empty, add_zero] at hh
    exact hh.trans (add_le_add (add_le_add le_rfl (input_energy_bad_le hn)) (matrix_energy_bad_le hn))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa only [zero_add, add_zero] using
      (operator_bad_tendsto.add (tendsto_ofReal_div_width 2)).add (tendsto_ofReal_div_width 8))
    (Eventually.of_forall fun _ => zero_le)
  exact eventually_atTop.mpr ⟨1, fun n hn => hb n (by omega)⟩

private lemma sample_initial_coordinates (hn : 0 < n) (p₀ : Samples n) :
    u (coordinates (ofSeed (samplesSeed p₀))) = p₀.1 ∧
      A (coordinates (ofSeed (samplesSeed p₀))) = fun i j => p₀.2.1 (i, j) / Real.sqrt n := by
  constructor
  · ext i
    simpa only [ofSeed, samplesSeed, Sum.elim_inl, Matrix.cons_val_zero] using
      (forward_coordinates hn (ofSeed (samplesSeed p₀))).1 i
  · ext i j
    exact (forward_coordinates hn (ofSeed (samplesSeed p₀))).2.1 i j

private lemma sample_geometry_iff (hn : 0 < n) (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ)
    (a₀ : Fin n → ℝ) :
    FeatureGeometry (ofSeed (samplesSeed (u₀, W₀, a₀))) ↔
      FeatureGeometry (ofSeed (samplesSeed (u₀, W₀, fun _ => 0))) := by
  simp only [FeatureGeometry, (sample_initial_coordinates hn _).1, (sample_initial_coordinates hn _).2]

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
  by_cases hj : |p₀.1 j| ≤ 128
  · simp [hj, localizedCoeff, gaussianDot, backwardMap, mul_comm]
  · simp [hj, localizedCoeff, gaussianDot]

private lemma sample_trace_lower (hn : 0 < n) (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ)
    (hG : FeatureGeometry (ofSeed (samplesSeed (u₀, W₀, fun _ => 0)))) :
    featureEnergyFloor ≤ (∑ j, ∑ i, localizedCoeff u₀ W₀ j i ^ 2) / n := by
  have hg := hG
  unfold FeatureGeometry at hg
  rw [(sample_initial_coordinates hn _).1, (sample_initial_coordinates hn _).2] at hg
  apply (le_div_iff₀ (Nat.cast_pos.mpr hn)).mpr
  simpa only [localizedCoeff, backwardCoeff, Matrix.of_apply] using localized_matrix_trace_lower hn u₀
    (Matrix.of (fun i j => W₀ (i, j) / Real.sqrt n)) hg.1 hg.2.1 hg.2.2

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

/-- For nonzero targets and `η |y| ≤ 1/2`, the executed hidden-movement lower bound fails with vanishing probability. -/
theorem feature_movement_bad_tendsto (η y : ℝ) (hη : 0 < η) (hprod : η * |y| ≤ 1 / 2) (hy : y ≠ 0) :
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
theorem feature_learning (η y : ℝ) (hη : 0 < η) (hprod : η * |y| ≤ 1 / 2) (hy : y ≠ 0) :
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

#print axioms TensorEngine.UniformInTime.Tanh.localized_backward_energy_bad_le
#print axioms TensorEngine.UniformInTime.Tanh.feature_learning
