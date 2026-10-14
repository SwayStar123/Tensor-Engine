/- The limit of one μP step in Tensor Programs IV form: the row triple Z = (Z^h, Z^h̄, Z^v) = (hrow ξ r,
   hrow ξ̄ r, vrow r), r ~ N(0, I_(d+1)), is a centred Gaussian vector with covariance
       [[|ξ|²/d, ⟨ξ,ξ̄⟩/d, 0], [⟨ξ̄,ξ⟩/d, |ξ̄|²/d, 0], [0, 0, 1]]
   (`rowZ_hasGaussianLaw`, `rowZ_integral`, `rowZ_cov`), and the limit output f̊' (`outLimit`) is the expectation
   of the TP4 map under its law (`outLimit_eq_map`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Limit
import TensorEngine.Proofs.Programs.Training.Adam
import TensorEngine.Proofs.Elementwise

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

lemma snoc_dot (x : Fin d → ℝ) (c : ℝ) (r : Fin (d + 1) → ℝ) :
    ∑ b, (Fin.snoc (α := fun _ => ℝ) (fun j => x j * (1 / Real.sqrt d)) c : Fin (d + 1) → ℝ) b * r b
      = (∑ j, r j.castSucc * x j) * (1 / Real.sqrt d) + c * r (Fin.last d) := by
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.snoc_castSucc, Fin.snoc_last, Finset.sum_mul]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

lemma rowZ_sum (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) (a : Fin 3) :
    rowZ ξ ξ' r a = ∑ b, zCoef ξ ξ' a b * r b := rfl

lemma rowZ_apply (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) :
    rowZ ξ ξ' r 0 = hrow ξ r ∧ rowZ ξ ξ' r 1 = hrow ξ' r ∧ rowZ ξ ξ' r 2 = vrow r := by
  refine ⟨?_, ?_, ?_⟩
  · rw [rowZ_sum]
    show ∑ b, (Fin.snoc (α := fun _ => ℝ) (fun j => ξ j * (1 / Real.sqrt d)) 0 : Fin (d + 1) → ℝ) b * r b = _
    rw [snoc_dot, zero_mul, add_zero]
    rfl
  · rw [rowZ_sum]
    show ∑ b, (Fin.snoc (α := fun _ => ℝ) (fun j => ξ' j * (1 / Real.sqrt d)) 0 : Fin (d + 1) → ℝ) b * r b = _
    rw [snoc_dot, zero_mul, add_zero]
    rfl
  · rw [rowZ_sum]
    show ∑ b, (Pi.single (Fin.last d) 1 : Fin (d + 1) → ℝ) b * r b = _
    simp [Pi.single_apply, vrow]

lemma coefOf_rowZ (ξ ξ' : Fin d → ℝ) (a : Fin 3) (b : Fin (d + 1)) :
    coefOf (rowZ ξ ξ') a b = zCoef ξ ξ' a b := by
  rw [coefOf, rowZ_sum]
  simp [Pi.single_apply]

lemma snoc_inner (x y : Fin d → ℝ) :
    ∑ b, (Fin.snoc (α := fun _ => ℝ) (fun j => x j * (Real.sqrt d)⁻¹) 0 : Fin (d + 1) → ℝ) b
        * (Fin.snoc (α := fun _ => ℝ) (fun j => y j * (Real.sqrt d)⁻¹) 0 : Fin (d + 1) → ℝ) b
      = gram x y := by
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.snoc_castSucc, Fin.snoc_last, mul_zero, add_zero, gram]
  have h := inv_sqrt_mul_self d
  simp only [one_div] at h
  rw [div_eq_mul_inv (∑ j, x j * y j), ← h, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

lemma integral_coord_stdG (k : ℕ) (s : Fin k) : ∫ x, x s ∂(stdG (Fin k)) = 0 := by
  have := integral_map (μ := stdG (Fin k)) (φ := fun x : Fin k → ℝ => x s) (f := id)
    (measurable_pi_apply s).aemeasurable aestronglyMeasurable_id
  rw [map_coord] at this
  simpa using this.symm

/-- The initial pre-activation is the centred Gaussian with variance `gram ξ ξ`. -/
theorem hinit_map (ξ : Fin d → ℝ) :
    (stdPi d).map (hinit ξ) = gaussianReal 0 (gram ξ ξ).toNNReal := by
  let L : (Fin d → ℝ) →ₗ[ℝ] (Fin 1 → ℝ) :=
    Matrix.mulVecLin (fun _ j => ξ j * (1 / Real.sqrt d))
  have hG : HasGaussianLaw (fun u => L u 0) (stdPi d) := by
    rw [← stdG_fin]
    exact ((IsGaussian.hasGaussianLaw_id (μ := stdG (Fin d))).map_fun
      (LinearMap.toContinuousLinearMap L)).eval 0
  have hfun : (fun u => L u 0) = hinit ξ := by
    funext u
    change (∑ j, ξ j * (1 / Real.sqrt d) * u j) = _
    unfold hinit
    simp only [Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [← hfun]
  have hm : ∫ u, L u 0 ∂(stdPi d) = 0 := by
    rw [← stdG_fin]
    change ∫ u, (∑ j, ξ j * (1 / Real.sqrt d) * u j) ∂(stdG (Fin d)) = 0
    rw [integral_finsetSum _ fun j _ =>
      ((memLp_coord (A := Fin d) j).const_mul _).integrable one_le_two]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [integral_const_mul, integral_coord_stdG, mul_zero]
  have hv : Var[fun u => L u 0; stdPi d] = gram ξ ξ := by
    rw [← stdG_fin]
    have hmeas : AEMeasurable (fun u => L u 0) (stdG (Fin d)) :=
      ((measurable_pi_apply 0).comp (LinearMap.continuous_of_finiteDimensional L).measurable).aemeasurable
    rw [← covariance_self hmeas]
    rw [cov_linear]
    simp only [coefOf]
    have hsingle (j : Fin d) :
        L (Pi.single j 1) 0 = ξ j * (1 / Real.sqrt d) := by
      rw [congrFun hfun (Pi.single j 1)]
      simp [hinit, Pi.single_apply]
    change (∑ j, L (Pi.single j 1) 0 * L (Pi.single j 1) 0) = _
    simp_rw [hsingle]
    rw [gram]
    simp only [one_div]
    change (∑ x, ξ x * (Real.sqrt d)⁻¹ * (ξ x * (Real.sqrt d)⁻¹)) =
      (∑ j, ξ j * ξ j) * (d : ℝ)⁻¹
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hs := inv_sqrt_mul_self d
    calc
      ξ j * (Real.sqrt d)⁻¹ * (ξ j * (Real.sqrt d)⁻¹) =
          ξ j * ξ j * ((Real.sqrt d)⁻¹ * (Real.sqrt d)⁻¹) := by ring
      _ = ξ j * ξ j * (d : ℝ)⁻¹ := by simpa only [one_div] using congrArg (ξ j * ξ j * ·) hs
  have hmap := hG.map_eq_gaussianReal
  rw [hm, hv] at hmap
  exact hmap

lemma integral_hinit_sq_eq {φ' : ℝ → ℝ} (hφ'm : Measurable φ') (ξ : Fin d → ℝ) :
    ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d)
      = ∫ z, φ' z ^ 2 ∂(gaussianReal 0 (gram ξ ξ).toNNReal) := by
  have hh : Measurable (hinit ξ) := by unfold hinit; fun_prop
  rw [← hinit_map ξ, integral_map hh.aemeasurable (hφ'm.pow_const 2).aestronglyMeasurable]

theorem featureChange_limit_pos_of_gaussian {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ')
    (hM : ∀ x, |φ' x| ≤ M) (ξ : Fin d → ℝ)
    (hpos : 0 < ∫ z, φ' z ^ 2 ∂(gaussianReal 0 (gram ξ ξ).toNNReal)) {c : ℝ} (hc : c ≠ 0) :
    0 < c ^ 2 * ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d) := by
  have hint : Integrable (fun u => φ' (hinit ξ u) ^ 2) (stdPi d) := by
    refine Integrable.of_bound (C := M ^ 2) ?_ (Filter.Eventually.of_forall fun u => ?_)
    · exact ((hφ'm.comp (by unfold hinit; fun_prop)).pow_const 2).aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) (hM _) 2
  have hintpos : 0 < ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d) := by
    rwa [integral_hinit_sq_eq hφ'm ξ]
  have hsupp : 0 < (stdPi d) (Function.support fun u => φ' (hinit ξ u) ^ 2) :=
    (integral_pos_iff_support_of_nonneg (fun u => sq_nonneg _) hint).mp hintpos
  have hs : Function.support (fun u => φ' (hinit ξ u) ^ 2) = {u | φ' (hinit ξ u) ≠ 0} := by
    ext u
    simp [Function.mem_support]
  rw [hs] at hsupp
  apply featureChange_limit_pos hφ'm hM ξ
  · exact hsupp
  · exact hc

/-- ReLU gives a positive one-step SGD feature-change limit for a nonzero input and coefficient. -/
theorem relu_featureChange_limit_pos (ξ : Fin d → ℝ) (hξ : ξ ≠ 0) {c : ℝ} (hc : c ≠ 0) :
    0 < c ^ 2 * ∫ u, Ops.reluVjp 1 (hinit ξ u) ^ 2 ∂(stdPi d) := by
  apply featureChange_limit_pos_of_gaussian ActLower.measurable_reluVjp_one (M := 1)
  · intro x
    rw [Ops.reluVjp]
    split_ifs <;> norm_num
  · apply relu_deriv_gaussian_pos
    rw [ne_eq, Real.toNNReal_eq_zero, not_le]
    obtain ⟨j, hj⟩ := Function.ne_iff.1 hξ
    unfold gram
    refine div_pos ?_ (Nat.cast_pos.2 (Fin.pos j))
    exact lt_of_lt_of_le (mul_self_pos.2 hj)
      (Finset.single_le_sum (fun k _ => mul_self_nonneg (ξ k)) (Finset.mem_univ j))
  · exact hc

/-- SiLU gives a positive one-step SGD feature-change limit for every input and nonzero coefficient. -/
theorem silu_featureChange_limit_pos (ξ : Fin d → ℝ) {c : ℝ} (hc : c ≠ 0) :
    0 < c ^ 2 * ∫ u, Ops.siluVjp 1 (hinit ξ u) ^ 2 ∂(stdPi d) := by
  have hm : Measurable fun x : ℝ => Ops.siluVjp 1 x := by
    simp only [ActLower.siluVjp_one]
    fun_prop
  apply featureChange_limit_pos_of_gaussian (M := 3 / 2) hm ActLower.abs_siluVjp_le ξ
  · exact silu_deriv_gaussian_pos _
  · exact hc

/-- Exact GELU gives a positive one-step SGD feature-change limit for every input and nonzero coefficient. -/
theorem gelu_featureChange_limit_pos (ξ : Fin d → ℝ) {c : ℝ} (hc : c ≠ 0) :
    0 < c ^ 2 * ∫ u, Gelu.geluD (hinit ξ u) ^ 2 ∂(stdPi d) := by
  apply featureChange_limit_pos_of_gaussian (M := 5 / 4) Gelu.measurable_geluD Gelu.abs_geluD_le ξ
  · exact gelu_deriv_gaussian_pos _
  · exact hc

/-- ReLU has a positive first-step Adam feature-change limit on every nonzero training input. -/
theorem relu_adam_feature_integral_pos {η ε χ : ℝ} (hη : η ≠ 0) (hε : 0 < ε) (hχ : χ ≠ 0)
    (ξ : Fin d → ℝ) (hξ : ξ ≠ 0) :
    0 < ∫ r, adamFeat (Ops.reluVjp 1) η ε χ ξ ξ r ^ 2 ∂(stdPi (d + 1)) := by
  apply adam_feature_integral_pos_of_input_support (M := 1) ActLower.measurable_reluVjp_one
    (fun x => by rw [Ops.reluVjp]; split_ifs <;> norm_num) hη hε hχ hξ
  apply deriv_support_pos_of_integral ActLower.measurable_reluVjp_one (M := 1)
    (fun x => by rw [Ops.reluVjp]; split_ifs <;> norm_num) ξ
  simpa using relu_featureChange_limit_pos ξ hξ (c := 1) one_ne_zero

/-- SiLU has a positive first-step Adam feature-change limit on every nonzero training input. -/
theorem silu_adam_feature_integral_pos {η ε χ : ℝ} (hη : η ≠ 0) (hε : 0 < ε) (hχ : χ ≠ 0)
    (ξ : Fin d → ℝ) (hξ : ξ ≠ 0) :
    0 < ∫ r, adamFeat (Ops.siluVjp 1) η ε χ ξ ξ r ^ 2 ∂(stdPi (d + 1)) := by
  have hm : Measurable fun x : ℝ => Ops.siluVjp 1 x := by simp only [ActLower.siluVjp_one]; fun_prop
  apply adam_feature_integral_pos_of_input_support (M := 3 / 2)
    hm ActLower.abs_siluVjp_le hη hε hχ hξ
  apply deriv_support_pos_of_integral hm ActLower.abs_siluVjp_le ξ
  simpa using silu_featureChange_limit_pos ξ (c := 1) one_ne_zero

/-- Exact GELU has a positive first-step Adam feature-change limit on every nonzero training input. -/
theorem gelu_adam_feature_integral_pos {η ε χ : ℝ} (hη : η ≠ 0) (hε : 0 < ε) (hχ : χ ≠ 0)
    (ξ : Fin d → ℝ) (hξ : ξ ≠ 0) :
    0 < ∫ r, adamFeat Gelu.geluD η ε χ ξ ξ r ^ 2 ∂(stdPi (d + 1)) := by
  apply adam_feature_integral_pos_of_input_support (M := 5 / 4)
    Gelu.measurable_geluD Gelu.abs_geluD_le hη hε hχ hξ
  apply deriv_support_pos_of_integral Gelu.measurable_geluD Gelu.abs_geluD_le ξ
  simpa using gelu_featureChange_limit_pos ξ (c := 1) one_ne_zero

/-- The executed ReLU self-input feature change converges to a positive constant. -/
theorem relu_adam_feature_limit_pos {dloss : ℝ → ℝ} (hℓ : ContinuousAt dloss 0)
    {β₁ β₂ η ε : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (hη : η ≠ 0) (hε : 0 < ε)
    (hχ : dloss 0 ≠ 0) (ξ : Fin d → ℝ) (hξ : ξ ≠ 0) :
    ∃ c, 0 < c ∧ CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        hid (adamU Ops.relu (Ops.reluVjp 1) dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ i -
          hid (Ue E) ξ i)) c := by
  refine adam_feature_limit_pos_of_input_support (Lφ := 1) (M := 1) ?_
    ActLower.measurable_reluVjp_one (fun x => by rw [Ops.reluVjp]; split_ifs <;> norm_num)
    hℓ hβ₁ hβ₂ hη hε hχ hξ ?_
  · intro x y
    simpa [Ops.relu_real] using abs_max_sub_max_le_abs x y 0
  · apply deriv_support_pos_of_integral ActLower.measurable_reluVjp_one (M := 1)
      (fun x => by rw [Ops.reluVjp]; split_ifs <;> norm_num) ξ
    simpa using relu_featureChange_limit_pos ξ hξ (c := 1) one_ne_zero

/-- The executed SiLU self-input feature change converges to a positive constant. -/
theorem silu_adam_feature_limit_pos {dloss : ℝ → ℝ} (hℓ : ContinuousAt dloss 0)
    {β₁ β₂ η ε : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (hη : η ≠ 0) (hε : 0 < ε)
    (hχ : dloss 0 ≠ 0) (ξ : Fin d → ℝ) (hξ : ξ ≠ 0) :
    ∃ c, 0 < c ∧ CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        hid (adamU Ops.silu (Ops.siluVjp 1) dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ i -
          hid (Ue E) ξ i)) c := by
  have hm : Measurable fun x : ℝ => Ops.siluVjp 1 x := by simp only [ActLower.siluVjp_one]; fun_prop
  refine adam_feature_limit_pos_of_input_support (Lφ := 3 / 2) (M := 3 / 2) ?_
    hm ActLower.abs_siluVjp_le hℓ hβ₁ hβ₂ hη hε hχ hξ ?_
  · intro x y
    simp only [Ops.silu_real]
    exact abs_sub_le_of_deriv (f := fun z => z * Real.sigmoid z)
      (f' := fun z => 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)))
      (fun z => (hasDerivAt_id' z).mul (Real.hasDerivAt_sigmoid z))
      (fun z => by
        rw [show 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)) =
          Real.sigmoid z * (1 + z * (1 - Real.sigmoid z)) by ring]
        simpa [ActLower.siluVjp_one] using ActLower.abs_siluVjp_le z) x y
  · apply deriv_support_pos_of_integral hm ActLower.abs_siluVjp_le ξ
    simpa using silu_featureChange_limit_pos ξ (c := 1) one_ne_zero

/-- The executed exact-GELU self-input feature change converges to a positive constant. -/
theorem gelu_adam_feature_limit_pos {dloss : ℝ → ℝ} (hℓ : ContinuousAt dloss 0)
    {β₁ β₂ η ε : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (hη : η ≠ 0) (hε : 0 < ε)
    (hχ : dloss 0 ≠ 0) (ξ : Fin d → ℝ) (hξ : ξ ≠ 0) :
    ∃ c, 0 < c ∧ CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        hid (adamU Ops.gelu Gelu.geluD dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ i -
          hid (Ue E) ξ i)) c := by
  refine adam_feature_limit_pos_of_input_support (Lφ := 5 / 4) (M := 5 / 4) Gelu.gelu_lipschitz
    Gelu.measurable_geluD Gelu.abs_geluD_le hℓ hβ₁ hβ₂ hη hε hχ hξ ?_
  apply deriv_support_pos_of_integral Gelu.measurable_geluD Gelu.abs_geluD_le ξ
  simpa using gelu_featureChange_limit_pos ξ (c := 1) one_ne_zero

/-- Z = (Z^h, Z^h̄, Z^v) is a Gaussian vector under the row law N(0, I_(d+1)). -/
theorem rowZ_hasGaussianLaw (ξ ξ' : Fin d → ℝ) : HasGaussianLaw (rowZ ξ ξ') (stdPi (d + 1)) := by
  rw [← stdG_fin]
  exact (IsGaussian.hasGaussianLaw_id (μ := stdG (Fin (d + 1)))).map_fun
    (LinearMap.toContinuousLinearMap (rowZ ξ ξ'))

/-- Z is centred. -/
theorem rowZ_integral (ξ ξ' : Fin d → ℝ) (a : Fin 3) : ∫ r, rowZ ξ ξ' r a ∂(stdPi (d + 1)) = 0 := by
  have : (fun r => rowZ ξ ξ' r a) = fun r => ∑ b, coefOf (rowZ ξ ξ') a b * r b :=
    funext fun r => linear_eq_sum (rowZ ξ ξ') r a
  rw [this, ← stdG_fin, integral_finsetSum _ fun b _ =>
    ((memLp_coord (A := Fin (d + 1)) b).const_mul _).integrable one_le_two]
  refine Finset.sum_eq_zero fun b _ => ?_
  rw [integral_const_mul, integral_coord_stdG, mul_zero]

/-- The covariance of Z is the TP4 kernel: (input Gram)/d on (Z^h, Z^h̄), Z^v ~ N(0, 1) independent. -/
theorem rowZ_cov (ξ ξ' : Fin d → ℝ) (a b : Fin 3) :
    cov[fun r => rowZ ξ ξ' r a, fun r => rowZ ξ ξ' r b; stdPi (d + 1)] = zCov ξ ξ' a b := by
  rw [← stdG_fin, cov_linear]
  simp only [coefOf_rowZ]
  fin_cases a <;> fin_cases b <;>
    simp [zCoef, zCov, snoc_inner, Pi.single_apply]

/-- f̊' = E[limF(Z)], Z ~ the centred Gaussian law with covariance `zCov` (the law of `rowZ`). -/
theorem outLimit_eq_map {φ φ' : ℝ → ℝ} (hφ : Continuous φ) (hφ' : Measurable φ') (η χ : ℝ)
    (ξ ξ' : Fin d → ℝ) :
    outLimit φ φ' η χ ξ ξ'
      = ∫ z, limF φ φ' η χ (gram ξ ξ') z ∂((stdPi (d + 1)).map (rowZ ξ ξ')) := by
  have hm : Measurable (rowZ ξ ξ') := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hF : Measurable (limF φ φ' η χ (gram ξ ξ')) := by
    unfold limF
    have h0 : Measurable fun z : Fin 3 → ℝ => z 0 := measurable_pi_apply 0
    have h1 : Measurable fun z : Fin 3 → ℝ => z 1 := measurable_pi_apply 1
    have h2 : Measurable fun z : Fin 3 → ℝ => z 2 := measurable_pi_apply 2
    exact (h2.sub ((hφ.measurable.comp h0).const_mul _)).mul
      (hφ.measurable.comp (h1.sub ((h2.mul (hφ'.comp h0)).const_mul _)))
  rw [integral_map hm.aemeasurable hF.aestronglyMeasurable]
  unfold outLimit
  congr 1
  funext r
  obtain ⟨h0, h1, h2⟩ := rowZ_apply ξ ξ' r
  simp only [limF, stepMap, h0, h1, h2]

/-! ### Any Gaussian law with the same mean and covariance -/

/-- A continuous linear functional on ℝ^k is Σ_a L(e_a) z_a. -/
lemma dual_eq_sum {k : ℕ} (L : StrongDual ℝ (Fin k → ℝ)) :
    (L : (Fin k → ℝ) → ℝ) = fun z => ∑ a, L (Pi.single a 1) * z a := by
  funext z
  conv_lhs => rw [pi_eq_sum_univ' z]
  rw [map_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [map_smul, smul_eq_mul, mul_comm]

/-- Two Gaussian laws on ℝ^k with the same coordinate means and covariances are equal. -/
theorem gaussian_ext_fin {k : ℕ} (μ ν : Measure (Fin k → ℝ)) [IsGaussian μ] [IsGaussian ν]
    (hm : ∀ a, ∫ z, z a ∂μ = ∫ z, z a ∂ν)
    (hc : ∀ a b, cov[fun z => z a, fun z => z b; μ] = cov[fun z => z a, fun z => z b; ν]) : μ = ν := by
  have hmean : ∀ (ρ : Measure (Fin k → ℝ)) [IsGaussian ρ] (a : Fin k), (∫ z, z ∂ρ) a = ∫ z, z a ∂ρ :=
    fun ρ _ a => (IsGaussian.integral_dual (μ := ρ) (ContinuousLinearMap.proj a)).symm
  have hmem : ∀ (ρ : Measure (Fin k → ℝ)) [IsGaussian ρ] (a : Fin k), MemLp (fun z : Fin k → ℝ => z a) 2 ρ :=
    fun ρ _ a => IsGaussian.memLp_dual ρ (ContinuousLinearMap.proj a) 2 (by simp)
  have hcov : ∀ (ρ : Measure (Fin k → ℝ)) [IsGaussian ρ] (L₁ L₂ : StrongDual ℝ (Fin k → ℝ)),
      covarianceBilinDual ρ L₁ L₂
        = ∑ a, ∑ b, L₁ (Pi.single a 1) * L₂ (Pi.single b 1) * cov[fun z => z a, fun z => z b; ρ] := by
    intro ρ _ L₁ L₂
    rw [covarianceBilinDual_eq_covariance IsGaussian.memLp_two_id, dual_eq_sum L₁, dual_eq_sum L₂,
      covariance_fun_sum_fun_sum (fun a => (hmem ρ a).const_mul _) (fun b => (hmem ρ b).const_mul _)]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    rw [covariance_const_mul_left, covariance_const_mul_right]
    simp only [Pi.single_apply, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    ring
  refine IsGaussian.ext_covarianceBilinDual ?_ ?_
  · funext a
    simp only [id]
    rw [hmean μ a, hmean ν a, hm a]
  · ext L₁ L₂
    rw [hcov μ, hcov ν]
    simp_rw [hc]

/-- **TP4 form, law-level.** For ANY Gaussian law ν on ℝ³ with mean 0 and covariance `zCov ξ ξ̄`, the one-step
    limit is f̊' = E_ν limF(Z): the limit depends on the row law only through these moments. -/
theorem outLimit_eq_gaussian {φ φ' : ℝ → ℝ} (hφ : Continuous φ) (hφ' : Measurable φ') (η χ : ℝ)
    (ξ ξ' : Fin d → ℝ) (ν : Measure (Fin 3 → ℝ)) [IsGaussian ν] (hm : ∀ a, ∫ z, z a ∂ν = 0)
    (hc : ∀ a b, cov[fun z => z a, fun z => z b; ν] = zCov ξ ξ' a b) :
    outLimit φ φ' η χ ξ ξ' = ∫ z, limF φ φ' η χ (gram ξ ξ') z ∂ν := by
  have hZ : Measurable (rowZ ξ ξ') := (LinearMap.continuous_of_finiteDimensional _).measurable
  have : IsGaussian ((stdPi (d + 1)).map (rowZ ξ ξ')) := (rowZ_hasGaussianLaw ξ ξ').isGaussian_map
  have hcoord : ∀ a, Measurable fun z : Fin 3 → ℝ => z a := fun a => measurable_pi_apply a
  have heq : (stdPi (d + 1)).map (rowZ ξ ξ') = ν := by
    refine gaussian_ext_fin _ _ (fun a => ?_) (fun a b => ?_)
    · rw [integral_map hZ.aemeasurable (hcoord a).aestronglyMeasurable, hm a]
      exact rowZ_integral ξ ξ' a
    · rw [covariance_map (hcoord a).aestronglyMeasurable (hcoord b).aestronglyMeasurable hZ.aemeasurable, hc]
      exact rowZ_cov ξ ξ' a b
  rw [outLimit_eq_map hφ hφ' η χ ξ ξ', heq]

/-! ### No atom at the kink at initialisation -/

lemma gram_self_pos {x : Fin d → ℝ} (hx : x ≠ 0) : 0 < gram x x := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hx
  have hd : (0 : ℝ) < d := Nat.cast_pos.2 (Fin.pos j)
  unfold gram
  refine div_pos ?_ hd
  exact lt_of_lt_of_le (mul_self_pos.2 hj)
    (Finset.single_le_sum (f := fun j => x j * x j) (fun j _ => mul_self_nonneg (x j)) (Finset.mem_univ j))

/-- At initialisation the pre-activation of a nonzero input has no atom (it is N(0, |x|²/d)). -/
theorem noAtom_zero (x : Fin d → ℝ) (hx : x ≠ 0) : stdPi (d + 1) {r | hu (Fin.init r) x = 0} = 0 := by
  have hG := (rowZ_hasGaussianLaw x x).eval 0
  have hm : Measurable fun r : Fin (d + 1) → ℝ => rowZ x x r 0 :=
    ((continuous_apply 0).comp (LinearMap.continuous_of_finiteDimensional (rowZ x x))).measurable
  have hmap := hG.map_eq_gaussianReal
  have hmean : (stdPi (d + 1))[fun r => rowZ x x r 0] = 0 := rowZ_integral x x 0
  have hvar : Var[fun r => rowZ x x r 0; stdPi (d + 1)] = gram x x := by
    rw [← covariance_self hm.aemeasurable, rowZ_cov]
    simp [zCov]
  rw [hmean, hvar] at hmap
  have hset : {r : Fin (d + 1) → ℝ | hu (Fin.init r) x = 0} = (fun r => rowZ x x r 0) ⁻¹' {0} := by
    ext r
    simp only [Set.mem_setOf_eq, Set.mem_preimage, Set.mem_singleton_iff, (rowZ_apply x x r).1]
    rfl
  rw [hset, ← Measure.map_apply hm (measurableSet_singleton 0), hmap]
  have hv : (gram x x).toNNReal ≠ 0 := by
    rw [Ne, Real.toNNReal_eq_zero, not_le]
    exact gram_self_pos hx
  have := nullSingletonClass_gaussianReal (μ := 0) hv
  exact measure_singleton 0

end TensorEngine.Programs.Training
