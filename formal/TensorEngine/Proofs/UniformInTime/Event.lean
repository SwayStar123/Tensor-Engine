import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import TensorEngine.Proofs.UniformInTime.Law
import TensorEngine.Proofs.Programs.Stability.OpNorm

/-! Gaussian initialization estimates for the deterministic tanh event used by the executed engine. -/

open MeasureTheory ProbabilityTheory Filter TensorEngine.Programs TensorEngine.Programs.GenX
open scoped Topology BigOperators Matrix.Norms.L2Operator

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

/-- Stability's quadratic bound is exactly the Euclidean operator norm bound. -/
theorem opNormLe_iff_norm_le (M : Matrix (Fin n) (Fin n) ℝ) {C : ℝ} (hC : 0 ≤ C) :
    Stab.OpNormLe M C ↔ ‖M‖ ≤ C := by
  constructor
  · intro hM
    change ‖Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M‖ ≤ C
    apply ContinuousLinearMap.opNorm_le_bound _ hC
    intro v
    have he := hM (WithLp.ofLp v)
    change (∑ i, (∑ j, M i j * v j) ^ 2) ≤ C ^ 2 * ∑ j, v j ^ 2 at he
    have hs : ‖Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M v‖ ^ 2 ≤
        (C * ‖v‖) ^ 2 := by
      rw [EuclideanSpace.real_norm_sq_eq, mul_pow, EuclideanSpace.real_norm_sq_eq]
      exact he
    exact (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hC (norm_nonneg _))).mp hs
  · intro hM v
    have he := (Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M).le_opNorm (WithLp.toLp 2 v)
    have hh : ‖Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M (WithLp.toLp 2 v)‖ ≤
        C * ‖(WithLp.toLp 2 v : EuclideanSpace ℝ (Fin n))‖ :=
      he.trans (mul_le_mul_of_nonneg_right hM (norm_nonneg _))
    have hs := (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hC (norm_nonneg _))).mpr hh
    rw [EuclideanSpace.real_norm_sq_eq, mul_pow, EuclideanSpace.real_norm_sq_eq] at hs
    exact hs

private lemma measurable_operator (n : ℕ) :
    Measurable (fun w : Weights n => ‖A (coordinates w)‖) := by
  let L : (Fin n → Fin n → ℝ) →ₗ[ℝ]
      (EuclideanSpace ℝ (Fin n) →L[ℝ] EuclideanSpace ℝ (Fin n)) :=
    (Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ)).toAlgEquiv.toLinearMap
  have hm : Measurable (fun w : Weights n => fun i j => w.W i j / Real.sqrt n) := by
    fun_prop
  change Measurable (fun w : Weights n => ‖L (fun i j => w.W i j / Real.sqrt n)‖)
  exact ((LinearMap.continuous_of_finiteDimensional L).measurable.comp hm).norm

/-- The finite-width operator failure probability has the repository's exponential bound. -/
theorem operator_bad_le (n : ℕ) :
    weightsLaw n {w | ¬ ‖A (coordinates w)‖ ≤ 8} ≤
      ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
  have hm : MeasurableSet {w : Weights n | ¬ ‖A (coordinates w)‖ ≤ 8} :=
    (measurableSet_le (measurable_operator n) measurable_const).compl
  rw [← (measurePreserving_init 0 n).map_eq,
    Measure.map_apply (measurePreserving_init 0 n).measurable hm]
  apply le_trans (measure_mono ?_) (Stab.opNorm_bad_le (tK 0 + 1) 0 n)
  intro Ws hWs hM
  apply hWs
  have hW := congrArg (fun q => q.2.1) (init_eq_tState_zero 0 0 0 Ws)
  dsimp only [tState] at hW
  have he : A (coordinates (init 0 Ws)) = fun i j => blk Ws 0 i j / Real.sqrt n := by
    change (fun i j => (init 0 Ws).W i j / Real.sqrt n) = _
    rw [hW]
  change ‖A (coordinates (init 0 Ws))‖ ≤ 8
  rw [he]
  exact (opNormLe_iff_norm_le _ (by norm_num)).mp hM

/-- The operator component holds with probability tending to one. -/
theorem operator_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ ‖A (coordinates w)‖ ≤ 8}) atTop (𝓝 0) := by
  have hp : Tendsto (fun n : ℕ => ENNReal.ofReal ((81 * Real.exp (-8)) ^ n)) atTop (𝓝 0) := by
    simpa only [Function.comp_def, ENNReal.ofReal_zero] using (ENNReal.continuous_ofReal.tendsto 0).comp
      (tendsto_pow_atTop_nhds_zero_of_lt_one (by positivity) Stab.eighty_one_exp_lt_one)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hp
    (fun _ => zero_le) operator_bad_le

private abbrev Samples (n : ℕ) :=
  (Fin n → ℝ) × ((Fin n × Fin n → ℝ) × (Fin n → ℝ))

private def samplesLaw (n : ℕ) : Measure (Samples n) :=
  (stdPi n).prod ((stdG (Fin n × Fin n)).prod (stdPi n))

private def samplesSeed (p : Samples n) : Seed n → ℝ :=
  Sum.elim p.1 (Sum.elim p.2.1 p.2.2)

private lemma samplesLaw_map (n : ℕ) : (samplesLaw n).map samplesSeed = stdG (Seed n) := by
  have h1 := measurePreserving_sumPiEquivProdPi_symm
    (fun _ : Seed n => gaussianReal 0 1)
  have h2 := measurePreserving_sumPiEquivProdPi_symm
    (fun _ : (Fin n × Fin n) ⊕ Fin n => gaussianReal 0 1)
  have h := h1.comp ((MeasurePreserving.id (stdPi n)).prod h2)
  exact h.map_eq

private lemma measurable_samplesSeed (n : ℕ) : Measurable (samplesSeed (n := n)) := by
  apply Measurable.of_eval
  intro i
  rcases i with i | (i | i) <;> simp only [samplesSeed, Sum.elim_inl, Sum.elim_inr] <;> fun_prop

private lemma weightsLaw_eq_samples (n : ℕ) :
    weightsLaw n = (samplesLaw n).map (ofSeed ∘ samplesSeed) := by
  rw [weightsLaw, ← samplesLaw_map n,
    Measure.map_map (measurable_ofSeed n) (measurable_samplesSeed n)]

private lemma gaussian_dot_bad_le {n : ℕ} (c : Fin n → ℝ) {ε : ℝ} (hε : 0 < ε) :
    stdPi n {a | ε ≤ |∑ i, a i * c i|} ≤ ENNReal.ofReal ((∑ i, c i ^ 2) / ε ^ 2) := by
  let v := (∑ i, c i ^ 2).toNNReal
  have hv : (v : ℝ) = ∑ i, c i ^ 2 := Real.coe_toNNReal _ (by positivity)
  have hm : Measurable (fun a : Fin n → ℝ => ∑ i, a i * c i) := by fun_prop
  have hmap := Stab.map_sum_gaussian c
  have hb := meas_ge_le_variance_div_sq
    (memLp_id_gaussianReal (μ := 0) (v := v) 2) hε
  simp only [id_eq, integral_id_gaussianReal, sub_zero, variance_id_gaussianReal, hv] at hb
  rw [← hmap, Measure.map_apply hm (measurableSet_le measurable_const continuous_abs.measurable)] at hb
  exact hb

private def sampleFeature (p : Samples n) (i : Fin n) : ℝ :=
  Real.tanh (∑ j, p.2.1 (i, j) / Real.sqrt n * Real.tanh (p.1 j))

private lemma sample_output (hn : 0 < n) (p₀ : Samples n) :
    out (coordinates (ofSeed (samplesSeed p₀))) =
      ∑ i, p₀.2.2 i * (sampleFeature p₀ i / n) := by
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  have hcancel (r : ℝ) : Real.sqrt n * (r / Real.sqrt n) = r := by field_simp
  simp [out, coordinates, ofSeed, pack, u, A, a, x, z, h, samplesSeed, sampleFeature,
    netH1, input, TensorEngine.Ops.linear_apply, Fin.sum_univ_two, hcancel, Finset.sum_div,
    mul_div_assoc]

private lemma measurable_sample_output (n : ℕ) :
    Measurable (fun p : Samples n => out (coordinates (ofSeed (samplesSeed p)))) := by
  simp [out, coordinates, ofSeed, pack, u, A, a, x, z, h, samplesSeed,
    netH1, TensorEngine.Ops.linear_apply]
  simp_rw [Real.tanh_eq_sinh_div_cosh]
  fun_prop

/-- Output concentration is asymptotic: the Chebyshev scale is 2^158 / n. -/
theorem output_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ |out (coordinates w)| ≤ (2 ^ 79 : ℝ)⁻¹} ≤
      ENNReal.ofReal ((2 ^ 158 : ℝ) / n) := by
  have hm : MeasurableSet {p : Samples n |
      ¬ |out (coordinates (ofSeed (samplesSeed p)))| ≤ (2 ^ 79 : ℝ)⁻¹} := by
    exact (measurableSet_le
      (continuous_abs.measurable.comp (measurable_sample_output n)) measurable_const).compl
  rw [weightsLaw_eq_samples, Measure.map_apply
    ((measurable_ofSeed n).comp (measurable_samplesSeed n))]
  · change samplesLaw n {p | ¬ |out (coordinates (ofSeed (samplesSeed p)))| ≤ (2 ^ 79 : ℝ)⁻¹} ≤ _
    rw [samplesLaw, Measure.prod_apply hm]
    apply le_trans (lintegral_mono (g := fun _ => ENNReal.ofReal ((2 ^ 158 : ℝ) / n)) fun u₀ => ?_) (by simp)
    rw [Measure.prod_apply (measurable_prodMk_left hm)]
    apply le_trans (lintegral_mono (g := fun _ => ENNReal.ofReal ((2 ^ 158 : ℝ) / n)) fun W₀ => ?_) (by simp)
    have hb := gaussian_dot_bad_le
      (fun i => sampleFeature (u₀, W₀, fun _ => 0) i / n)
      (by positivity : 0 < (2 ^ 79 : ℝ)⁻¹)
    apply le_trans (measure_mono ?_) (hb.trans ?_)
    · intro a₀ ha₀
      change ¬ |out (coordinates (ofSeed (samplesSeed (u₀, W₀, a₀))))| ≤ (2 ^ 79 : ℝ)⁻¹ at ha₀
      rw [sample_output hn] at ha₀
      exact (not_le.mp ha₀).le
    · apply ENNReal.ofReal_le_ofReal
      have hsum : ∑ i, (sampleFeature (u₀, W₀, fun _ => 0) i / n) ^ 2 ≤ 1 / n := by
        calc
          _ ≤ ∑ _ : Fin n, (1 : ℝ) / n ^ 2 := by
            apply Finset.sum_le_sum
            intro i _
            rw [div_pow]
            apply div_le_div_of_nonneg_right _ (sq_nonneg _)
            exact (Real.tanh_sq_lt_one _).le
          _ = _ := by
            simp
            field_simp
      have hε : ((2 ^ 79 : ℝ)⁻¹) ^ 2 = (2 ^ 158 : ℝ)⁻¹ := by norm_num
      rw [hε, div_inv_eq_mul]
      calc
        (∑ i, (sampleFeature (u₀, W₀, fun _ => 0) i / n) ^ 2) * 2 ^ 158 ≤
            ((1 : ℝ) / n) * 2 ^ 158 := mul_le_mul_of_nonneg_right hsum (by positivity)
        _ = _ := by ring
  · have hmo : Measurable (fun w : Weights n => out (coordinates w)) := by
      simp [out, coordinates, pack, a, z, h, x, u, A, netH1,
        TensorEngine.Ops.linear_apply]
      simp_rw [Real.tanh_eq_sinh_div_cosh]
      fun_prop
    exact (measurableSet_le (continuous_abs.measurable.comp hmo) measurable_const).compl

/-- The initial output component has vanishing failure probability. -/
theorem output_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ |out (coordinates w)| ≤ (2 ^ 79 : ℝ)⁻¹})
      atTop (𝓝 0) := by
  have hp : Tendsto (fun n : ℕ => ENNReal.ofReal ((2 ^ 158 : ℝ) / n)) atTop (𝓝 0) := by
    have hh := ENNReal.tendsto_ofReal
      ((tendsto_const_nhds (x := (2 ^ 158 : ℝ))).div_atTop
        (tendsto_natCast_atTop_atTop (R := ℝ)))
    simpa using hh
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hp
    (Eventually.of_forall fun _ => zero_le)
  exact eventually_atTop.mpr ⟨1, fun n hn => output_bad_le (by omega)⟩

private lemma gaussian_integrable_pow (k : ℕ) :
    Integrable (fun x : ℝ => x ^ k) (gaussianReal 0 1) := by
  have hh := (memLp_id_gaussianReal (μ := 0) (v := 1) k).integrable_norm_pow' (p := k)
  exact hh.mono' (by fun_prop) (Eventually.of_forall fun x => by simp)

private lemma gaussian_fourth_memLp : MemLp (fun x : ℝ => x ^ 4) 2 (gaussianReal 0 1) := by
  apply (memLp_two_iff_integrable_sq (by fun_prop)).mpr
  simpa only [← pow_mul] using gaussian_integrable_pow 8

private lemma gaussian_cosh_integral :
    Integrable Real.cosh (gaussianReal 0 1) ∧
      (∫ x, Real.cosh x ∂gaussianReal 0 1) = Real.exp (1 / 2) := by
  have hp := integrable_exp_mul_gaussianReal (μ := 0) (v := 1) 1
  have hm := integrable_exp_mul_gaussianReal (μ := 0) (v := 1) (-1)
  simp only [one_mul, neg_one_mul] at hp hm
  have hpi := congrFun (mgf_id_gaussianReal (μ := 0) (v := 1)) 1
  have hmi := congrFun (mgf_id_gaussianReal (μ := 0) (v := 1)) (-1)
  simp [mgf] at hpi hmi
  have he : Real.cosh = fun x => (Real.exp x + Real.exp (-x)) / 2 := funext Real.cosh_eq
  rw [he]
  refine ⟨(hp.add hm).div_const 2, ?_⟩
  rw [integral_div, integral_add hp hm, hpi, hmi]
  ring_nf

private lemma exp_half_lt_two : Real.exp (1 / 2) < 2 := by
  have hh : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by
    rw [← Real.exp_nat_mul]
    norm_num
  nlinarith [Real.exp_one_lt_three, Real.exp_pos (1 / 2)]

private lemma gaussian_fourth_mean_le :
    (∫ x : ℝ, x ^ 4 ∂gaussianReal 0 1) ≤ 12 := by
  have hpoint (x : ℝ) : 1 + x ^ 2 / 2 + x ^ 4 / 24 ≤ Real.cosh x := by
    have hh := sum_le_hasSum (Finset.range 3)
      (fun k _ => div_nonneg (by
        rw [pow_mul]
        positivity) (Nat.cast_nonneg _)) (Real.hasSum_cosh x)
    norm_num [Finset.sum_range_succ] at hh
    exact hh
  have hint := integral_mono
    ((integrable_const 1).add ((gaussian_integrable_pow 2).div_const 2) |>.add
      ((gaussian_integrable_pow 4).div_const 24)) gaussian_cosh_integral.1 hpoint
  have h2 : (∫ x : ℝ, x ^ 2 ∂gaussianReal 0 1) = 1 := by
    have hh := variance_eq_integral (μ := gaussianReal 0 1) (X := id) measurable_id.aemeasurable
    simpa using hh.symm
  have hs1 : (∫ x : ℝ, 1 + x ^ 2 / 2 + x ^ 4 / 24 ∂gaussianReal 0 1) =
      (∫ x : ℝ, 1 + x ^ 2 / 2 ∂gaussianReal 0 1) +
        ∫ x : ℝ, x ^ 4 / 24 ∂gaussianReal 0 1 :=
    integral_add ((integrable_const 1).add ((gaussian_integrable_pow 2).div_const 2))
      ((gaussian_integrable_pow 4).div_const 24)
  have hs2 : (∫ x : ℝ, 1 + x ^ 2 / 2 ∂gaussianReal 0 1) =
      (∫ _ : ℝ, (1 : ℝ) ∂gaussianReal 0 1) + ∫ x : ℝ, x ^ 2 / 2 ∂gaussianReal 0 1 :=
    integral_add (integrable_const 1) ((gaussian_integrable_pow 2).div_const 2)
  dsimp only [Pi.add_apply] at hint
  rw [hs1, hs2] at hint
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul, integral_div,
    h2, gaussian_cosh_integral.2] at hint
  have he := exp_half_lt_two
  linarith

private lemma gaussian_fourth_variance_le :
    Var[fun x : ℝ => x ^ 4; gaussianReal 0 1] ≤ 80640 := by
  have hp (x : ℝ) : x ^ 8 / 40320 ≤ Real.cosh x := by
    have hh := sum_le_hasSum ({4} : Finset ℕ)
      (fun k _ => div_nonneg (by
        rw [pow_mul]
        positivity) (Nat.cast_nonneg _)) (Real.hasSum_cosh x)
    norm_num at hh
    exact hh
  have hi := integral_mono ((gaussian_integrable_pow 8).div_const 40320)
    gaussian_cosh_integral.1 hp
  rw [integral_div, gaussian_cosh_integral.2] at hi
  have hv := variance_le_expectation_sq
    (μ := gaussianReal 0 1) (X := fun x : ℝ => x ^ 4) (by fun_prop)
  simp only [Pi.pow_apply, ← pow_mul] at hv
  nlinarith [exp_half_lt_two]

/-- A normalized fourth norm is the fourth root of the empirical fourth moment. -/
lemma norm₄_fourth (v : Fin n → ℝ) : norm₄ v ^ 4 = (∑ i, v i ^ 4) / n := by
  rw [show (4 : ℕ) = 2 * 2 by norm_num, pow_mul, norm₄,
    Real.sq_sqrt (show 0 ≤ norm₂ (fun i => v i ^ 2) from norm_nonneg _), norm₂_sq]
  simp only [← pow_mul]

private lemma readout_law (n : ℕ) : (weightsLaw n).map Weights.v = stdPi n := by
  rw [weightsLaw_eq_samples, Measure.map_map measurable_v
    ((measurable_ofSeed n).comp (measurable_samplesSeed n))]
  exact (measurePreserving_snd.comp measurePreserving_snd).map_eq

/-- Chebyshev controls the readout fourth norm, using the finite Gaussian eighth moment. -/
theorem readout_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ norm₄ (a (coordinates w)) ≤ 2} ≤
      ENNReal.ofReal (5040 / n) := by
  have hnorm : {w : Weights n | ¬ norm₄ (a (coordinates w)) ≤ 2} =
      Weights.v ⁻¹' {v : Fin n → ℝ | 16 < (∑ i, v i ^ 4) / n} := by
    ext w
    have ha : a (coordinates w) = w.v := by
      funext i
      exact (forward_coordinates hn w).2.2.1 i
    change (¬ norm₄ (a (coordinates w)) ≤ 2) ↔ 16 < (∑ i, w.v i ^ 4) / n
    rw [ha]
    simp only [not_le]
    rw [← norm₄_fourth]
    have hn0 : 0 ≤ norm₄ w.v := Real.sqrt_nonneg _
    constructor
    · intro h
      nlinarith [sq_nonneg (norm₄ w.v), sq_nonneg (norm₄ w.v ^ 2 - 4)]
    · intro h
      by_contra hc
      have hh : norm₄ w.v ^ 2 ≤ 4 := by nlinarith
      have hh2 : (norm₄ w.v ^ 2) ^ 2 ≤ 16 := by nlinarith [sq_nonneg (norm₄ w.v)]
      nlinarith
  have hset : MeasurableSet {v : Fin n → ℝ | 16 < (∑ i, v i ^ 4) / n} :=
    measurableSet_lt measurable_const (by fun_prop)
  rw [hnorm, ← Measure.map_apply measurable_v hset, readout_law]
  have hb := lln_pi_gen (gaussianReal 0 1) gaussian_fourth_memLp hn (by norm_num : (0 : ℝ) < 4)
  apply (measure_mono ?_).trans (hb.trans ?_)
  · intro v hv
    change 16 < (∑ i, v i ^ 4) / n at hv
    have hm := gaussian_fourth_mean_le
    change (4 : ℝ) ≤ |(∑ i, v i ^ 4) / n - ∫ x : ℝ, x ^ 4 ∂gaussianReal 0 1|
    exact le_abs_self _ |>.trans' (by linarith)
  · apply ENNReal.ofReal_le_ofReal
    calc
      _ ≤ 80640 / (n * (4 : ℝ) ^ 2) :=
        div_le_div_of_nonneg_right gaussian_fourth_variance_le (by positivity)
      _ = 5040 / n := by ring

/-- The readout component holds with probability tending to one. -/
theorem readout_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ norm₄ (a (coordinates w)) ≤ 2}) atTop (𝓝 0) := by
  have hp : Tendsto (fun n : ℕ => ENNReal.ofReal (5040 / (n : ℝ))) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal
      ((tendsto_const_nhds (x := (5040 : ℝ))).div_atTop (tendsto_natCast_atTop_atTop (R := ℝ)))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hp
    (Eventually.of_forall fun _ => zero_le)
  exact eventually_atTop.mpr ⟨1, fun n hn => readout_bad_le (by omega)⟩

private lemma tanh_sq_polynomial (v : ℝ) : v ^ 2 / 24 - v ^ 4 / 576 ≤ Real.tanh v ^ 2 := by
  have hs : v ^ 2 ≤ Real.sinh v ^ 2 := by
    by_cases hv : 0 ≤ v
    · have hh := Real.self_le_sinh_iff.mpr hv
      nlinarith [Real.sinh_nonneg_iff.mpr hv]
    · have hh := Real.self_le_sinh_iff.mpr (show 0 ≤ -v by linarith)
      rw [Real.sinh_neg] at hh
      nlinarith [Real.sinh_nonpos_iff.mpr (le_of_not_ge hv)]
  have he : Real.tanh v ^ 2 * (1 + Real.sinh v ^ 2) = Real.sinh v ^ 2 := by
    rw [show 1 + Real.sinh v ^ 2 = Real.cosh v ^ 2 by
      nlinarith [Real.cosh_sq_sub_sinh_sq v], Real.tanh_eq_sinh_div_cosh, div_pow]
    field_simp [ne_of_gt (Real.cosh_pos v)]
  have ht := (Real.tanh_sq_lt_one v).le
  have hg : v ^ 2 ≤ Real.tanh v ^ 2 * (1 + v ^ 2) := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr ht)]
  by_cases hv : v ^ 2 ≤ 1
  · have hh : v ^ 2 / 2 ≤ Real.tanh v ^ 2 := by
      nlinarith [mul_nonneg (sq_nonneg (Real.tanh v)) (sub_nonneg.mpr hv)]
    nlinarith [sq_nonneg v, sq_nonneg (v ^ 2)]
  · have hh : (1 / 2 : ℝ) ≤ Real.tanh v ^ 2 := by
      by_contra hc
      nlinarith [mul_nonneg (by linarith : 0 ≤ v ^ 2 - 1)
        (by linarith : 0 ≤ 1 / 2 - Real.tanh v ^ 2)]
    nlinarith [sq_nonneg (v ^ 2 - 12)]

private def feature (q : ℝ) (v : ℝ) : ℝ := Real.tanh (Real.sqrt q * v) ^ 2

private lemma measurable_feature (q : ℝ) : Measurable (feature q) := by
  unfold feature
  simp_rw [Real.tanh_eq_sinh_div_cosh]
  fun_prop

private lemma feature_memLp (q : ℝ) : MemLp (feature q) 2 (gaussianReal 0 1) := by
  apply (memLp_const (1 : ℝ)).mono (measurable_feature q).aestronglyMeasurable
  exact Eventually.of_forall fun v => by
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), norm_one]
    exact (Real.tanh_sq_lt_one _).le

private lemma feature_mean_lower {q : ℝ} (hq : 0 ≤ q) (hq1 : q ≤ 1) :
    q / 48 ≤ ∫ v, feature q v ∂gaussianReal 0 1 := by
  have hpoint (v : ℝ) : q * v ^ 2 / 24 - q ^ 2 * v ^ 4 / 576 ≤ feature q v := by
    have hh := tanh_sq_polynomial (Real.sqrt q * v)
    have hs4 : Real.sqrt q ^ 4 = q ^ 2 := by nlinarith [Real.sq_sqrt hq]
    simpa only [feature, mul_pow, Real.sq_sqrt hq, hs4] using hh
  have hm := integral_mono
    (((gaussian_integrable_pow 2).const_mul q).div_const 24 |>.sub
      (((gaussian_integrable_pow 4).const_mul (q ^ 2)).div_const 576))
    ((feature_memLp q).integrable (by norm_num)) hpoint
  have h2 : (∫ x : ℝ, x ^ 2 ∂gaussianReal 0 1) = 1 := by
    have hh := variance_eq_integral (μ := gaussianReal 0 1) (X := id) measurable_id.aemeasurable
    simpa using hh.symm
  have hs : (∫ v : ℝ, q * v ^ 2 / 24 - q ^ 2 * v ^ 4 / 576 ∂gaussianReal 0 1) =
      q / 24 - q ^ 2 * (∫ v : ℝ, v ^ 4 ∂gaussianReal 0 1) / 576 := by
    rw [integral_sub (((gaussian_integrable_pow 2).const_mul q).div_const 24)
      (((gaussian_integrable_pow 4).const_mul (q ^ 2)).div_const 576)]
    simp only [integral_div, integral_const_mul, h2, mul_one]
  dsimp only [Pi.sub_apply] at hm
  rw [hs] at hm
  have hh := mul_le_mul_of_nonneg_left gaussian_fourth_mean_le (sq_nonneg q)
  nlinarith [mul_nonneg hq (sub_nonneg.mpr hq1)]

private lemma feature_variance_le (q : ℝ) : Var[feature q; gaussianReal 0 1] ≤ 1 := by
  have hh := variance_le_sq_of_bounded (μ := gaussianReal 0 1) (X := feature q)
    (a := -1) (b := 1) (Eventually.of_forall fun v => by
      dsimp [feature]
      exact ⟨by nlinarith [sq_nonneg (Real.tanh (Real.sqrt q * v))],
        (Real.tanh_sq_lt_one _).le⟩) (measurable_feature q).aemeasurable
  norm_num at hh
  exact hh

private lemma feature_bad_le {q c δ : ℝ} (hq : 0 ≤ q) (hq1 : q ≤ 1)
    (hδ : 0 < δ) (hc : c + δ ≤ q / 48) (hn : 0 < n) :
    stdPi n {v | (∑ i, feature q (v i)) / n < c} ≤ ENNReal.ofReal (1 / (n * δ ^ 2)) := by
  have hb := lln_pi_gen (gaussianReal 0 1) (feature_memLp q) hn hδ
  apply le_trans (measure_mono ?_) (hb.trans ?_)
  · intro v hv
    change (∑ i, feature q (v i)) / n < c at hv
    change δ ≤ |(∑ i, feature q (v i)) / n - ∫ v, feature q v ∂gaussianReal 0 1|
    have hh := feature_mean_lower hq hq1
    exact neg_le_abs _ |>.trans' (by linarith)
  · exact ENNReal.ofReal_le_ofReal
      (div_le_div_of_nonneg_right (feature_variance_le q) (by positivity))

private def sampleQ (u₀ : Fin n → ℝ) : ℝ := (∑ i, Real.tanh (u₀ i) ^ 2) / n

private lemma sampleQ_bounds (hn : 0 < n) (u₀ : Fin n → ℝ) :
    0 ≤ sampleQ u₀ ∧ sampleQ u₀ ≤ 1 := by
  constructor
  · exact div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg n)
  · apply (div_le_iff₀ (Nat.cast_pos.mpr hn)).mpr
    calc
      _ ≤ ∑ _ : Fin n, (1 : ℝ) := Finset.sum_le_sum fun i _ => (Real.tanh_sq_lt_one _).le
      _ = _ := by simp

private lemma first_feature_samples_bad_le (hn : 0 < n) :
    stdPi n {u₀ | sampleQ u₀ < (2 ^ 7 : ℝ)⁻¹} ≤ ENNReal.ofReal (65536 / n) := by
  have hh := feature_bad_le (q := 1) (c := (2 ^ 7 : ℝ)⁻¹) (δ := 1 / 256)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) hn
  have he : (1 : ℝ) / (n * (1 / 256 : ℝ) ^ 2) = 65536 / n := by ring
  simpa only [sampleQ, feature, Real.sqrt_one, one_mul, he] using hh

private lemma input_law (n : ℕ) :
    (weightsLaw n).map (fun w i => w.U i 0) = stdPi n := by
  have hm : Measurable (fun w : Weights n => fun i => w.U i 0) := by fun_prop
  rw [weightsLaw_eq_samples, Measure.map_map hm
    ((measurable_ofSeed n).comp (measurable_samplesSeed n))]
  exact measurePreserving_fst.map_eq

/-- The first feature lower bound is an auxiliary event for the second-layer estimate. -/
theorem first_feature_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ (2 ^ 7 : ℝ)⁻¹ ≤ norm₂ (x (coordinates w)) ^ 2} ≤
      ENNReal.ofReal (65536 / n) := by
  have he : {w : Weights n | ¬ (2 ^ 7 : ℝ)⁻¹ ≤ norm₂ (x (coordinates w)) ^ 2} =
      (fun w i => w.U i 0) ⁻¹' {u₀ | sampleQ u₀ < (2 ^ 7 : ℝ)⁻¹} := by
    ext w
    change (¬ (2 ^ 7 : ℝ)⁻¹ ≤ norm₂ (x (coordinates w)) ^ 2) ↔ _
    rw [norm₂_sq]
    simp only [not_le, sampleQ, x, (forward_coordinates hn w).1]
    rfl
  have hm : Measurable (fun w : Weights n => fun i => w.U i 0) := by fun_prop
  have hs : MeasurableSet {u₀ : Fin n → ℝ | sampleQ u₀ < (2 ^ 7 : ℝ)⁻¹} := by
    unfold sampleQ
    simp_rw [Real.tanh_eq_sinh_div_cosh]
    exact measurableSet_lt (by fun_prop) measurable_const
  rw [he, ← Measure.map_apply hm hs, input_law]
  exact first_feature_samples_bad_le hn

private def gaussianRows (v : Fin n → ℝ) :
    (Fin n × Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun W i := ∑ j, W (i, j) * v j
  map_add' W W' := by
    ext i
    simp [add_mul, Finset.sum_add_distrib]
  map_smul' c W := by
    ext i
    simp [Finset.mul_sum, mul_assoc]

private lemma gaussianRows_law (v : Fin n → ℝ) (hv : ∑ i, v i ^ 2 = 1) :
    (stdG (Fin n × Fin n)).map (gaussianRows v) = stdPi n := by
  apply map_linear_orthonormal
  intro i j
  have hc (k : Fin n) (a : Fin n × Fin n) :
      coefOf (gaussianRows v) k a = if a.1 = k then v a.2 else 0 := by
    rcases a with ⟨r, c⟩
    simp only [coefOf, gaussianRows, LinearMap.coe_mk, AddHom.coe_mk, Pi.single_apply,
      Prod.mk.injEq, ite_and, ite_mul, one_mul, zero_mul]
    by_cases hr : r = k
    · subst r
      simp
    · simp [hr, Ne.symm hr]
  simp_rw [hc]
  by_cases hij : i = j
  · subst j
    simpa [Fintype.sum_prod_type, ite_mul, mul_ite, ← pow_two] using hv
  · simp [Fintype.sum_prod_type, ite_mul, mul_ite, hij, Ne.symm hij]

private lemma hidden_feature_samples_bad_le (hn : 0 < n) (u₀ : Fin n → ℝ)
    (hu : (2 ^ 7 : ℝ)⁻¹ ≤ sampleQ u₀) :
    stdG (Fin n × Fin n) {W₀ | (∑ i, sampleFeature (u₀, W₀, fun _ => 0) i ^ 2) / n <
      (2 ^ 14 : ℝ)⁻¹} ≤ ENNReal.ofReal (268435456 / n) := by
  let q := sampleQ u₀
  have hq : 0 < q := lt_of_lt_of_le (by norm_num) hu
  have hq1 : q ≤ 1 := (sampleQ_bounds hn u₀).2
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  have hsq : Real.sqrt q ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hq)
  let v (j : Fin n) := Real.tanh (u₀ j) / (Real.sqrt n * Real.sqrt q)
  have hv : ∑ j, v j ^ 2 = 1 := by
    simp only [v, div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n), Real.sq_sqrt hq.le]
    rw [← Finset.sum_div]
    have he : ∑ j, Real.tanh (u₀ j) ^ 2 = (n : ℝ) * q := by
      dsimp [q, sampleQ]
      field_simp
    rw [he]
    exact div_self (mul_ne_zero hn' hq.ne')
  have hmap := gaussianRows_law v hv
  have hm : Measurable (gaussianRows v) :=
    (LinearMap.continuous_of_finiteDimensional (gaussianRows v)).measurable
  have he (W₀ : Fin n × Fin n → ℝ) (i : Fin n) :
      sampleFeature (u₀, W₀, fun _ => 0) i ^ 2 = feature q (gaussianRows v W₀ i) := by
    unfold sampleFeature feature
    congr 2
    simp only [gaussianRows, LinearMap.coe_mk, AddHom.coe_mk, Finset.mul_sum, v]
    apply Finset.sum_congr rfl
    intro j _
    field_simp
  have hb := feature_bad_le hq.le hq1 (c := (2 ^ 14 : ℝ)⁻¹) (δ := (2 ^ 14 : ℝ)⁻¹)
    (by positivity) (by
      dsimp [q] at hu ⊢
      norm_num at hu ⊢
      linarith) hn
  have hset : MeasurableSet {v₀ : Fin n → ℝ |
      (∑ i, feature q (v₀ i)) / n < (2 ^ 14 : ℝ)⁻¹} :=
    measurableSet_lt (by
      unfold feature
      simp_rw [Real.tanh_eq_sinh_div_cosh]
      fun_prop) measurable_const
  rw [← hmap, Measure.map_apply hm hset] at hb
  have hr : (1 : ℝ) / (n * ((2 ^ 14 : ℝ)⁻¹) ^ 2) = 268435456 / n := by
    norm_num
    ring
  simpa only [Set.preimage_ofPred_eq, he, hr] using hb

private def hiddenQ (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ) : ℝ :=
  (∑ i, sampleFeature (u₀, W₀, fun _ => 0) i ^ 2) / n

private lemma measurable_hiddenQ (n : ℕ) :
    Measurable (fun p : (Fin n → ℝ) × (Fin n × Fin n → ℝ) => hiddenQ p.1 p.2) := by
  unfold hiddenQ sampleFeature
  simp_rw [Real.tanh_eq_sinh_div_cosh]
  fun_prop

private lemma second_feature_samples_bad_le (hn : 0 < n) :
    ((stdPi n).prod (stdG (Fin n × Fin n)))
      {p | hiddenQ p.1 p.2 < (2 ^ 14 : ℝ)⁻¹} ≤ ENNReal.ofReal (268500992 / n) := by
  let μ := (stdPi n).prod (stdG (Fin n × Fin n))
  let E : Set ((Fin n → ℝ) × (Fin n × Fin n → ℝ)) :=
    {p | sampleQ p.1 < (2 ^ 7 : ℝ)⁻¹}
  let F : Set ((Fin n → ℝ) × (Fin n × Fin n → ℝ)) :=
    {p | (2 ^ 7 : ℝ)⁻¹ ≤ sampleQ p.1 ∧ hiddenQ p.1 p.2 < (2 ^ 14 : ℝ)⁻¹}
  have hqm : Measurable (sampleQ (n := n)) := by
    unfold sampleQ
    simp_rw [Real.tanh_eq_sinh_div_cosh]
    fun_prop
  have hFm : MeasurableSet F :=
    (measurableSet_le measurable_const (hqm.comp measurable_fst)).inter
      (measurableSet_lt (measurable_hiddenQ n) measurable_const)
  have hE : μ E ≤ ENNReal.ofReal (65536 / n) := by
    have hm : MeasurableSet {u₀ : Fin n → ℝ | sampleQ u₀ < (2 ^ 7 : ℝ)⁻¹} :=
      measurableSet_lt hqm measurable_const
    have he := Measure.map_apply (μ := μ) measurable_fst hm
    rw [measurePreserving_fst.map_eq] at he
    rw [show μ E = stdPi n {u₀ | sampleQ u₀ < (2 ^ 7 : ℝ)⁻¹} from he.symm]
    exact first_feature_samples_bad_le hn
  have hF : μ F ≤ ENNReal.ofReal (268435456 / n) := by
    rw [Measure.prod_apply hFm]
    apply le_trans (lintegral_mono (g := fun _ => ENNReal.ofReal (268435456 / n)) fun u₀ => ?_)
      (by simp)
    by_cases hu : (2 ^ 7 : ℝ)⁻¹ ≤ sampleQ u₀
    · apply (measure_mono ?_).trans (hidden_feature_samples_bad_le hn u₀ hu)
      intro W₀ hW₀
      exact hW₀.2
    · have he : Prod.mk u₀ ⁻¹' F = ∅ := by
        ext W₀
        change ((2 ^ 7 : ℝ)⁻¹ ≤ sampleQ u₀ ∧ _) ↔ False
        simp [hu]
      rw [he, measure_empty]
      exact zero_le
  calc
    _ ≤ μ (E ∪ F) := measure_mono (by
      intro p hp
      by_cases hu : (2 ^ 7 : ℝ)⁻¹ ≤ sampleQ p.1
      · exact Or.inr ⟨hu, hp⟩
      · exact Or.inl (lt_of_not_ge hu))
    _ ≤ μ E + μ F := measure_union_le _ _
    _ ≤ ENNReal.ofReal (65536 / n) + ENNReal.ofReal (268435456 / n) := add_le_add hE hF
    _ = _ := by
      rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
      congr 1
      ring

private lemma sample_second_feature (hn : 0 < n) (p₀ : Samples n) :
    norm₂ (z (coordinates (ofSeed (samplesSeed p₀)))) ^ 2 = hiddenQ p₀.1 p₀.2.1 := by
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  have hcancel (r : ℝ) : Real.sqrt n * (r / Real.sqrt n) = r := by field_simp
  rw [norm₂_sq]
  simp [z, h, A, x, u, coordinates, pack, ofSeed, samplesSeed, hiddenQ, sampleFeature,
    netH1, input, TensorEngine.Ops.linear_apply, Fin.sum_univ_two, hcancel]

/-- The second-feature lower bound follows by conditioning on the first feature vector. -/
theorem second_feature_bad_le (hn : 0 < n) :
    weightsLaw n {w | ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) ^ 2} ≤
      ENNReal.ofReal (268500992 / n) := by
  let φ : Samples n → (Fin n → ℝ) × (Fin n × Fin n → ℝ) := fun p => (p.1, p.2.1)
  have hφ : MeasurePreserving φ (samplesLaw n) ((stdPi n).prod (stdG (Fin n × Fin n))) :=
    (MeasurePreserving.id (stdPi n)).prod measurePreserving_fst
  have hset : MeasurableSet {p : (Fin n → ℝ) × (Fin n × Fin n → ℝ) |
      hiddenQ p.1 p.2 < (2 ^ 14 : ℝ)⁻¹} :=
    measurableSet_lt (measurable_hiddenQ n) measurable_const
  have he : (ofSeed ∘ samplesSeed) ⁻¹'
      {w : Weights n | ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) ^ 2} =
      φ ⁻¹' {p | hiddenQ p.1 p.2 < (2 ^ 14 : ℝ)⁻¹} := by
    ext p
    change (¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates (ofSeed (samplesSeed p)))) ^ 2) ↔ _
    rw [sample_second_feature hn]
    exact not_le
  have hm : MeasurableSet {w : Weights n |
      ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) ^ 2} := by
    have hmo : Measurable (fun w : Weights n => norm₂ (z (coordinates w)) ^ 2) := by
      simp [norm₂_sq, z, h, A, x, u, coordinates, pack, netH1,
        TensorEngine.Ops.linear_apply]
      simp_rw [Real.tanh_eq_sinh_div_cosh]
      fun_prop
    exact (measurableSet_le measurable_const hmo).compl
  rw [weightsLaw_eq_samples, Measure.map_apply
    ((measurable_ofSeed n).comp (measurable_samplesSeed n)) hm, he,
    ← Measure.map_apply hφ.measurable hset, hφ.map_eq]
  exact second_feature_samples_bad_le hn

/-- Both auxiliary and second-layer feature failures vanish with width. -/
theorem feature_bad_tendsto :
    Tendsto (fun n => weightsLaw n
      {w | ¬ (2 ^ 7 : ℝ)⁻¹ ≤ norm₂ (x (coordinates w)) ^ 2}) atTop (𝓝 0) ∧
    Tendsto (fun n => weightsLaw n
      {w | ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) ^ 2}) atTop (𝓝 0) := by
  have hp (C : ℝ) : Tendsto (fun n : ℕ => ENNReal.ofReal (C / n)) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal
      ((tendsto_const_nhds (x := C)).div_atTop (tendsto_natCast_atTop_atTop (R := ℝ)))
  constructor
  · apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hp 65536)
      (Eventually.of_forall fun _ => zero_le)
    exact eventually_atTop.mpr ⟨1, fun n hn => first_feature_bad_le (by omega)⟩
  · apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hp 268500992)
      (Eventually.of_forall fun _ => zero_le)
    exact eventually_atTop.mpr ⟨1, fun n hn => second_feature_bad_le (by omega)⟩

/-- Coefficients of the readout-to-backward Gaussian linear map at fixed hidden weights. -/
def backwardCoeff (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ) (j i : Fin n) : ℝ :=
  W₀ (i, j) / Real.sqrt n *
    D (∑ k, W₀ (i, k) / Real.sqrt n * Real.tanh (u₀ k))

private def backwardMap (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ) :
    (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun a₀ j := ∑ i, backwardCoeff u₀ W₀ j i * a₀ i
  map_add' a₀ a₁ := by
    ext j
    simp [mul_add, Finset.sum_add_distrib]
  map_smul' c a₀ := by
    ext j
    simp [Finset.mul_sum, mul_assoc, mul_comm]

private lemma sample_backward (hn : 0 < n) (u₀ a₀ : Fin n → ℝ)
    (W₀ : Fin n × Fin n → ℝ) :
    b (coordinates (ofSeed (samplesSeed (u₀, W₀, a₀)))) = backwardMap u₀ W₀ a₀ := by
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  have hcancel (r : ℝ) : Real.sqrt n * (r / Real.sqrt n) = r := by field_simp
  funext j
  simp [b, p, a, h, A, x, u, coordinates, pack, ofSeed, samplesSeed, backwardMap,
    backwardCoeff, netH1, input, TensorEngine.Ops.linear_apply, Fin.sum_univ_two, hcancel]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Conditional on the hidden weights, the actual backward vector is a Gaussian linear image of the readout. -/
theorem backward_conditional_gaussian (hn : 0 < n) (u₀ : Fin n → ℝ)
    (W₀ : Fin n × Fin n → ℝ) :
    let B := fun a₀ : Fin n → ℝ => b (coordinates
      (⟨fun i => ![u₀ i, 0], fun i j => W₀ (i, j), a₀⟩ : Weights n))
    HasGaussianLaw B (stdPi n) ∧
    ∀ j k, cov[fun a₀ => B a₀ j, fun a₀ => B a₀ k; stdPi n] =
      ∑ i, backwardCoeff u₀ W₀ j i * backwardCoeff u₀ W₀ k i := by
  dsimp only
  have he (a₀ : Fin n → ℝ) : b (coordinates
      (⟨fun i => ![u₀ i, 0], fun i j => W₀ (i, j), a₀⟩ : Weights n)) =
      backwardMap u₀ W₀ a₀ := sample_backward hn u₀ a₀ W₀
  rw [← stdG_fin n]
  simp_rw [he]
  constructor
  · exact (IsGaussian.hasGaussianLaw_id (μ := stdG (Fin n))).map_fun
      (LinearMap.toContinuousLinearMap (backwardMap u₀ W₀))
  · intro j k
    have hh := cov_linear (backwardMap u₀ W₀) (backwardMap u₀ W₀) j k
    simpa [coefOf, backwardMap, Pi.single_apply, mul_ite] using hh

/-- The conditional covariance operator is bounded by 64 on the operator event. -/
theorem backward_covariance_bound (u₀ : Fin n → ℝ) (W₀ : Fin n × Fin n → ℝ)
    (hA : ‖Matrix.of (fun i j => W₀ (i, j) / Real.sqrt n)‖ ≤ 8)
    (v : Fin n → ℝ) :
    (∑ i, (∑ j, backwardCoeff u₀ W₀ j i * v j) ^ 2) ≤ 64 * ∑ j, v j ^ 2 := by
  have hM := (opNormLe_iff_norm_le _ (by norm_num : (0 : ℝ) ≤ 8)).mpr hA v
  calc
    _ ≤ ∑ i, (∑ j, W₀ (i, j) / Real.sqrt n * v j) ^ 2 := by
      apply Finset.sum_le_sum
      intro i _
      let d := D (∑ k, W₀ (i, k) / Real.sqrt n * Real.tanh (u₀ k))
      have hd : 0 ≤ d ∧ d ≤ 1 := by
        have hh := (Real.tanh_sq_lt_one
          (∑ k, W₀ (i, k) / Real.sqrt n * Real.tanh (u₀ k))).le
        dsimp [d, D]
        constructor <;> nlinarith [sq_nonneg
          (Real.tanh (∑ k, W₀ (i, k) / Real.sqrt n * Real.tanh (u₀ k)))]
      have he : (∑ j, backwardCoeff u₀ W₀ j i * v j) =
          d * ∑ j, W₀ (i, j) / Real.sqrt n * v j := by
        simp only [backwardCoeff, d, Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j _
        ring
      rw [he, mul_pow]
      have hh : d ^ 2 ≤ 1 := by nlinarith [hd.1, hd.2]
      exact mul_le_of_le_one_left (sq_nonneg _) hh
    _ ≤ _ := by
      norm_num at hM ⊢
      exact hM

end

end TensorEngine.UniformInTime.Tanh

#print axioms TensorEngine.UniformInTime.Tanh.opNormLe_iff_norm_le
#print axioms TensorEngine.UniformInTime.Tanh.operator_bad_le
#print axioms TensorEngine.UniformInTime.Tanh.operator_bad_tendsto

#print axioms TensorEngine.UniformInTime.Tanh.output_bad_le
#print axioms TensorEngine.UniformInTime.Tanh.output_bad_tendsto

#print axioms TensorEngine.UniformInTime.Tanh.readout_bad_le
#print axioms TensorEngine.UniformInTime.Tanh.readout_bad_tendsto

#print axioms TensorEngine.UniformInTime.Tanh.first_feature_bad_le

#print axioms TensorEngine.UniformInTime.Tanh.second_feature_bad_le
#print axioms TensorEngine.UniformInTime.Tanh.feature_bad_tendsto

#print axioms TensorEngine.UniformInTime.Tanh.backward_conditional_gaussian
#print axioms TensorEngine.UniformInTime.Tanh.backward_covariance_bound

#print axioms TensorEngine.UniformInTime.Tanh.norm₄_fourth
