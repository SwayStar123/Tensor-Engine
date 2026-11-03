/- The real-ratio limit of `tanhSpec` (A·tanh 1, then Aᵀ·tanh(1 + Z_0)) averaged by ψ = Σu, in closed form:
   (ρ_true / ρ_false) E[H tanh(1 + H)] / tanh 1 with H ~ N(0, tanh² 1). It is positive and depends on the ratios.
   Also witnesses for the identification lemmas. -/
import Mathlib.Analysis.SpecialFunctions.Artanh
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.VardimReal.CfcPinv
import TensorEngine.Proofs.VardimReal.IdentifyLemmas
import TensorEngine.Proofs.VardimReal.RealRecursionStep

open MeasureTheory ProbabilityTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal

theorem tanh_strictMono : StrictMono Real.tanh := fun x y hxy => lt_of_not_ge fun hle => by
  have h := Real.artanh_le_artanh (Real.neg_one_lt_tanh y) (Real.tanh_lt_one x) hle
  rw [Real.artanh_tanh, Real.artanh_tanh] at h
  linarith

theorem tanh_one_pos : 0 < Real.tanh 1 := by
  simpa using tanh_strictMono one_pos

/-- Under H ~ N(0, tanh² 1), a nonnegative integrable f vanishing only at 0 has positive mean. -/
theorem integral_pos_of_ne_zero {f : ℝ → ℝ} (hnn : ∀ x, 0 ≤ f x)
    (hf : Integrable f (gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal)) (hs : ∀ x ≠ 0, f x ≠ 0) :
    0 < ∫ x, f x ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal := by
  have hv : (Real.tanh 1 ^ 2).toNNReal ≠ 0 := by
    simpa using tanh_one_pos.ne'
  rw [integral_pos_iff_support_of_nonneg hnn hf]
  refine lt_of_lt_of_le ?_ (measure_mono fun x (hx : x ∈ ({0} : Set ℝ)ᶜ) => hs x hx)
  rw [measure_compl (measurableSet_singleton 0) (measure_ne_top _ _),
    gaussianReal_absolutelyContinuous 0 hv (Real.volume_singleton), measure_univ]
  simp

/-- E[H tanh(1 + H)] for H ~ N(0, tanh² 1). -/
def tanhCross : ℝ := ∫ x, x * Real.tanh (1 + x) ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal

/-- E[H tanh(1 + H)] = E[H (tanh(1 + H) - tanh 1)] > 0: the integrand is ≥ 0 and vanishes only at H = 0. -/
theorem tanhCross_pos : 0 < tanhCross := by
  set μ := gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal
  have hid : Integrable (fun x : ℝ => x) μ := (memLp_id_gaussianReal 1).integrable le_rfl
  have hm : Integrable (fun x : ℝ => Real.tanh (1 + x) * x) μ :=
    hid.bdd_mul (c := 1) (ActLower.continuous_tanh.comp (continuous_const.add continuous_id)).aestronglyMeasurable
      (.of_forall fun x => (Real.abs_tanh_lt_one _).le)
  have hf : tanhCross = ∫ x, x * (Real.tanh (1 + x) - Real.tanh 1) ∂μ := by
    simp_rw [mul_sub]
    rw [integral_sub (hm.congr (.of_forall fun x => mul_comm _ _)) (hid.mul_const _), integral_mul_const,
      integral_id_gaussianReal, zero_mul, sub_zero]
    rfl
  have hnn : ∀ x : ℝ, 0 ≤ x * (Real.tanh (1 + x) - Real.tanh 1) := fun x => by
    rcases lt_trichotomy x 0 with h | h | h
    · exact mul_nonneg_of_nonpos_of_nonpos h.le (sub_nonpos.2 (tanh_strictMono (by linarith)).le)
    · simp [h]
    · exact mul_nonneg h.le (sub_nonneg.2 (tanh_strictMono (by linarith)).le)
  rw [hf]
  exact integral_pos_of_ne_zero hnn ((hm.congr (.of_forall fun x => mul_comm _ _)).sub (hid.mul_const _) |>.congr
    (.of_forall fun x => (mul_sub _ _ _).symm))
    fun x hx => mul_ne_zero hx (sub_ne_zero.2 (tanh_strictMono.injective.ne (by simpa using hx)))

variable (ρ : Bool → ℝ)

/-- tanhSpec (forward use, then transposed reuse) is a Lipschitz moment-free program of horizon 2. -/
theorem tanh_lipschitzProgram : LipschitzProgram tanhSpec 2 1 :=
  tanh_propagation_witness.2.2.2.2.2.2.choose.toLipschitzProgram

/-- The irrational class ratios ρ_false = √2, ρ_true = 1. -/
def tanhRatio (c : Bool) : ℝ := if c then 1 else Real.sqrt 2

theorem tanhRatio_pos (c : Bool) : 0 < tanhRatio c := by
  cases c <;> simp [tanhRatio]

theorem tanh_rowInput_zero {k : ℕ} (z : Fin k → ℝ) : tanhSpec.rowInput z 0 = Real.tanh 1 := by
  simp [Spec.rowInput, tanhSpec]

theorem tanh_stageInput_one (h : ℕ → ℝ) : (tanhSpec.stage ρ 1).input tanhSpec 1 1 h = Real.tanh (1 + h 0) := by
  simp [Stage.input, Spec.rowInput, Spec.row, tanhSpec, Spec.outputClass, Spec.inputClass]
  rfl

theorem tanh_stage_one_hatCov (hρ : ∀ c, 0 < ρ c) :
    (tanhSpec.stage ρ 1).hatCov 1 = Matrix.of fun _ _ => Real.tanh 1 ^ 2 := by
  ext i j
  obtain rfl := Subsingleton.elim i 0
  obtain rfl := Subsingleton.elim j 0
  change (tanhSpec.stage ρ (0 + 1)).cov 0 0 = _
  rw [tanhSpec.stage_succ_cov_new ρ 0 (Or.inl ⟨rfl, le_rfl⟩)]
  simp only [Stage.expect, Stage.input, tanh_rowInput_zero, integral_const, probReal_univ, one_smul]
  simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, tanhSpec, (hρ false).ne', sq]

/-- A function of the first hat, averaged at stage 1, is its average under N(0, tanh² 1). -/
theorem tanh_expect_one (hρ : ∀ c, 0 < ρ c) (g : ℝ → ℝ) (hg : Continuous g) :
    (tanhSpec.stage ρ 1).expect 1 (fun h => g (h 0)) =
      ∫ x, g x ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal := by
  have hS := tanhSpec.stage_posSemidef ρ tanh_lipschitzProgram.toPL hρ (k := 1) (by norm_num)
  rw [tanh_stage_one_hatCov ρ hρ] at hS
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0) hS (i := 0)
  simp only [Stage.expect, padHats, tanh_stage_one_hatCov ρ hρ, zero_lt_one, dite_true]
  change ∫ h : EuclideanSpace ℝ (Fin 1), g (h 0) ∂_ = _
  rw [← integral_map hmp.measurable.aemeasurable (hmp.map_eq ▸ hg.aestronglyMeasurable), hmp.map_eq]
  simp

theorem tanh_reverse_one_zero : tanhSpec.reverse 1 0 := by
  simp [Spec.reverse, tanhSpec]

/-- The correction coefficient of the transposed instruction: (ρ_true / ρ_false) E[H tanh(1 + H)] / tanh² 1. -/
theorem tanh_coefVec (hρ : ∀ c, 0 < ρ c) :
    (tanhSpec.stage ρ 1).coefVec tanhSpec ρ 1 0 = ρ true / ρ false * tanhCross / Real.tanh 1 ^ 2 := by
  have hv : Real.tanh 1 ^ 2 ≠ 0 := pow_ne_zero 2 tanh_one_pos.ne'
  have hG : (tanhSpec.stage ρ 1).gram tanhSpec 1 = Matrix.of fun _ _ => Real.tanh 1 ^ 2 := by
    ext i j
    obtain rfl := Subsingleton.elim i 0
    obtain rfl := Subsingleton.elim j 0
    simp only [Stage.gram, Matrix.of_apply, Fin.val_zero, tanh_reverse_one_zero, and_self, ite_true,
      Stage.input, tanh_rowInput_zero]
    rw [tanh_expect_one ρ hρ (fun _ => Real.tanh 1 * Real.tanh 1) continuous_const]
    simp [sq]
  have hb : (tanhSpec.stage ρ 1).cross tanhSpec 1 = fun _ => tanhCross := by
    funext i
    obtain rfl := Subsingleton.elim i 0
    simp only [Stage.cross, Fin.val_zero, tanh_reverse_one_zero, ite_true, tanh_stageInput_one]
    exact tanh_expect_one ρ hρ (fun x => x * Real.tanh (1 + x))
      (continuous_id.mul (ActLower.continuous_tanh.comp (continuous_const.add continuous_id)))
  have hw : (tanhSpec.stage ρ 1).cross tanhSpec 1 =
      (tanhSpec.stage ρ 1).gram tanhSpec 1 *ᵥ fun _ => tanhCross / Real.tanh 1 ^ 2 := by
    funext i
    simp [hb, hG, Matrix.mulVec, dotProduct, mul_div_cancel₀ _ hv]
  have hn := congrFun
    (mulVec_cfc_inv_normal ((tanhSpec.stage ρ 1).gram_isSelfAdjoint tanhSpec 1) hw (tanhSpec.aspect ρ 1)⁻¹) 0
  rw [← Stage.coefVec] at hn
  simp only [hG, hb, Matrix.mulVec, dotProduct, Matrix.of_apply, Finset.univ_unique, Finset.sum_singleton,
    Pi.smul_apply, smul_eq_mul] at hn
  rw [eq_div_iff hv, mul_comm]
  refine hn.trans ?_
  simp [Spec.aspect, Spec.outputClass, Spec.inputClass, tanhSpec]

/-- The limit at any positive ratios: (ρ_true / ρ_false) E[H tanh(1 + H)] / tanh 1. -/
theorem tanh_realLimit (hρ : ∀ c, 0 < ρ c) :
    tanhSpec.realLimit (T := 2) ρ false (fun u => ∑ j, u j) = ρ true / ρ false * tanhCross / Real.tanh 1 := by
  have hrow : ∀ h : EuclideanSpace ℝ (Fin 2), ∑ j, tanhSpec.realRow ρ 2 false h j =
      h 1 + (tanhSpec.stage ρ 1).coefVec tanhSpec ρ 1 0 * Real.tanh 1 := fun h => by
    simp only [Spec.realRow, Fin.sum_univ_two, Spec.row, padHats, Spec.stage_succ_coef, Fin.isValue,
      Fin.val_zero, Finset.univ_unique, Finset.sum_singleton, Fin.default_eq_zero, tanh_rowInput_zero]
    simp [Spec.outputClass, tanhSpec]
    rfl
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0) (i := 1)
    (tanhSpec.stage_posSemidef ρ tanh_lipschitzProgram.toPL hρ (k := 2) le_rfl)
  have hg : Continuous fun x : ℝ => x + (tanhSpec.stage ρ 1).coefVec tanhSpec ρ 1 0 * Real.tanh 1 := by fun_prop
  have hm := integral_map (μ := multivariateGaussian 0 ((tanhSpec.stage ρ 2).hatCov 2))
    hmp.measurable.aemeasurable hg.aestronglyMeasurable
  simp only [hmp.map_eq, WithLp.ofLp_zero, Pi.zero_apply] at hm
  simp only [Spec.realLimit, hrow]
  have hid : Integrable (fun x : ℝ => x) (gaussianReal 0 ((tanhSpec.stage ρ 2).hatCov 2 1 1).toNNReal) :=
    (memLp_id_gaussianReal 1).integrable le_rfl
  rw [← hm, integral_add hid (integrable_const _), integral_id_gaussianReal,
    integral_const, probReal_univ, one_smul, tanh_coefVec ρ hρ]
  have := tanh_one_pos.ne'
  field_simp
  simp

/-- The limit of `tanh_real_ratio_instance`: E[H tanh(1 + H)] / (√2 tanh 1) > 0, and √2 times larger at ratios
    (1, 1), so it depends on the real ratios. -/
theorem tanh_real_ratio_limit :
    tanhSpec.realLimit (T := 2) tanhRatio false (fun u => ∑ j, u j) = tanhCross / (Real.sqrt 2 * Real.tanh 1) ∧
      0 < tanhSpec.realLimit (T := 2) tanhRatio false (fun u => ∑ j, u j) ∧
      tanhSpec.realLimit (T := 2) (fun _ => 1) false (fun u => ∑ j, u j) =
        Real.sqrt 2 * tanhSpec.realLimit (T := 2) tanhRatio false (fun u => ∑ j, u j) := by
  have hlim := tanh_realLimit tanhRatio tanhRatio_pos
  have h2 : Real.sqrt 2 ≠ 0 := by positivity
  have ht := tanh_one_pos.ne'
  simp only [tanhRatio, ite_true, Bool.false_eq_true, ite_false] at hlim
  refine ⟨?_, ?_, ?_⟩
  · rw [hlim]
    field_simp
  · rw [hlim]
    exact div_pos (mul_pos (by positivity) tanhCross_pos) tanh_one_pos
  · rw [tanh_realLimit _ fun _ => one_pos, hlim]
    field_simp

#print axioms integral_pos_of_ne_zero
#print axioms tanhCross_pos
#print axioms tanh_real_ratio_limit

end TensorEngine.VardimReal

/-! Witnesses for the identification lemmas: a singular Gaussian with a nonzero correction, and a rank drop with
    convergent fitted values. -/

noncomputable section

open MeasureTheory ProbabilityTheory
open scoped RealInnerProductSpace NNReal ENNReal

namespace TensorEngine.VardimReal.Identify

private abbrev Plane := EuclideanSpace ℝ (Fin 2)

private def e₀ : Plane := EuclideanSpace.basisFun (Fin 2) ℝ 0
private def e₁ : Plane := EuclideanSpace.basisFun (Fin 2) ℝ 1
private def singularMap : Plane →L[ℝ] Plane := InnerProductSpace.rankOne ℝ e₀ e₀
private def nonlinearTest (v : Plane) (_ : Unit) : ℝ := ⟪e₀, v⟫ + |⟪e₀, v⟫|

private lemma norm_e₀ : ‖e₀‖ = 1 := (EuclideanSpace.basisFun (Fin 2) ℝ).orthonormal.norm_eq_one 0
private lemma norm_e₁ : ‖e₁‖ = 1 := (EuclideanSpace.basisFun (Fin 2) ℝ).orthonormal.norm_eq_one 1

private lemma inner_e₀ : ⟪e₀, e₀⟫ = 1 := by
  rw [real_inner_self_eq_norm_sq, norm_e₀]
  norm_num

private lemma singular_apply (g : Plane) : singularMap g = ⟪e₀, g⟫ • e₀ := rfl

private lemma test_lipschitz : ∀ u, LipschitzWith 2 (fun v => nonlinearTest v u) := by
  intro u
  have h : LipschitzWith 1 (fun v : Plane => ⟪e₀, v⟫) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    simpa only [dist_eq_norm, ← inner_sub_right, norm_e₀, one_mul, NNReal.coe_one] using
      norm_inner_le_norm e₀ (x - y)
  have habs : LipschitzWith 1 (fun v : Plane => |⟪e₀, v⟫|) := by
    simpa only [one_mul, Function.comp_def, Real.norm_eq_abs] using lipschitzWith_one_norm.comp h
  exact (h.add habs).weaken (by norm_num)

private lemma test_memLp : MemLp (fun p : Plane × Unit => nonlinearTest (singularMap p.1) p.2)
    2 ((stdGaussian Plane).prod (Measure.dirac ())) := by
  have hG : MemLp (fun p : Plane × Unit => p.1) 2
      ((stdGaussian Plane).prod (Measure.dirac ())) := IsGaussian.memLp_two_id.comp_fst _
  have ht : MemLp (fun p : Plane × Unit => ⟪e₀, singularMap p.1⟫) 2
      ((stdGaussian Plane).prod (Measure.dirac ())) := (singularMap.comp_memLp' hG).const_inner e₀
  simpa only [nonlinearTest, Real.norm_eq_abs, Pi.add_def] using ht.add ht.norm

private lemma singular_covector : gaussianCovector (Measure.dirac ()) singularMap nonlinearTest = e₀ := by
  let μ := stdGaussian Plane
  let t (g : Plane) := ⟪e₀, g⟫
  have ht : MemLp t 2 μ := IsGaussian.memLp_two_id.const_inner e₀
  have hodd : ∫ g, |t g| * t g ∂μ = 0 := by
    let r := LinearIsometryEquiv.neg ℝ (E := Plane)
    have hp : MeasurePreserving r μ μ := ⟨r.continuous.measurable, stdGaussian_map r⟩
    have h := hp.integral_comp r.toHomeomorph.measurableEmbedding (fun g => |t g| * t g)
    change (∫ x, |⟪e₀, -x⟫| * ⟪e₀, -x⟫ ∂μ) = (∫ y, |t y| * t y ∂μ) at h
    simp only [inner_neg_right, abs_neg, mul_neg, integral_neg] at h
    change -(∫ x, |t x| * t x ∂μ) = (∫ y, |t y| * t y ∂μ) at h
    linarith
  have hs : ∫ g, t g ^ 2 ∂μ = 1 := by
    simpa [norm_e₀, μ, t] using integral_inner_sq_stdGaussian e₀
  rw [gaussianCovector]
  have heq (p : Plane × Unit) : nonlinearTest (singularMap p.1) p.2 • singularMap p.1 =
      ((t p.1) ^ 2 + |t p.1| * t p.1) • e₀ := by
    simp only [nonlinearTest, singular_apply, inner_smul_right, inner_e₀, mul_one, smul_smul, t]
    congr 1
    ring
  simp_rw [heq]
  rw [integral_smul_const, integral_fun_fst (fun g : Plane => t g ^ 2 + |t g| * t g)]
  simp only [Measure.real, Measure.dirac_apply_of_mem (Set.mem_univ ()), ENNReal.toReal_one, one_smul]
  have ho : Integrable (fun g => |t g| * t g) μ := by
    simpa only [Real.norm_eq_abs, Pi.mul_def] using ht.norm.integrable_mul ht
  rw [integral_add ht.integrable_sq ho, hs, hodd, add_zero, one_smul]

/-- A rank-one Gaussian and a nonlinear Lipschitz test have a nonzero correction. -/
theorem singular_gaussian_witness :
    (∀ u, LipschitzWith 2 (fun v => nonlinearTest v u)) ∧
    MemLp (fun p : Plane × Unit => nonlinearTest (singularMap p.1) p.2) 2
      ((stdGaussian Plane).prod (Measure.dirac ())) ∧
    (singularMap.comp singularMap.adjoint) e₁ = 0 ∧ e₁ ≠ 0 ∧
    Module.finrank ℝ (singularMap.comp singularMap.adjoint).range < 2 ∧
    (singularMap.comp singularMap.adjoint) e₀ = e₀ ∧
    gaussianCovector (Measure.dirac ()) singularMap nonlinearTest = e₀ ∧
    ‖gaussianCovector (Measure.dirac ()) singularMap nonlinearTest‖ = 1 ∧
    nonlinearTest e₀ () + nonlinearTest (-e₀) () ≠ 2 * nonlinearTest 0 () ∧
    ∃ c ∈ (singularMap.comp singularMap.adjoint).range,
      singularMap (singularMap.adjoint c) = gaussianCovector (Measure.dirac ()) singularMap nonlinearTest ∧
      ‖c‖ ≤ 2 := by
  have he : ⟪e₀, e₁⟫ = 0 := by
    exact (EuclideanSpace.basisFun (Fin 2) ℝ).orthonormal.inner_eq_zero (by decide)
  have hzero : (singularMap.comp singularMap.adjoint) e₁ = 0 := by
    simp [singularMap, InnerProductSpace.rankOne_apply, he]
  have hne : e₁ ≠ 0 := (EuclideanSpace.basisFun (Fin 2) ℝ).toBasis.ne_zero 1
  have hrank : Module.finrank ℝ (singularMap.comp singularMap.adjoint).range < 2 := by
    let S := (singularMap.comp singularMap.adjoint).toLinearMap
    have hk : 0 < Module.finrank ℝ S.ker := by
      apply Module.finrank_pos_iff_exists_ne_zero.mpr
      refine ⟨⟨e₁, hzero⟩, ?_⟩
      intro h
      exact hne (congrArg Subtype.val h)
    have hn := S.finrank_range_add_finrank_ker
    have hd : Module.finrank ℝ Plane = 2 := finrank_euclideanSpace_fin
    rw [hd] at hn
    change Module.finrank ℝ S.range < 2
    omega
  refine ⟨test_lipschitz, test_memLp, hzero, hne, hrank, ?_, singular_covector, ?_, ?_, ?_⟩
  · simp [singularMap, InnerProductSpace.rankOne_apply, norm_e₀]
  · rw [singular_covector, norm_e₀]
  · simp only [nonlinearTest, inner_neg_right, inner_zero_right, inner_e₀]
    norm_num
  · exact gaussian_covariance_solution (Measure.dirac ()) singularMap nonlinearTest 2 test_lipschitz test_memLp

private def diagonalMatrix (t : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, t]
private def diagonalMap (t : ℝ) : Plane →L[ℝ] Plane := (diagonalMatrix t).toEuclideanLin.toContinuousLinearMap

private lemma diagonal_gram (t : ℝ) (x : Plane) :
    ‖diagonalMap t x‖ ^ 2 = ⟪x, diagonalMap (t ^ 2) x⟫ := by
  simp [diagonalMap, diagonalMatrix, Matrix.toEuclideanLin, Matrix.toLpLin_apply,
    EuclideanSpace.real_norm_sq_eq, PiLp.inner_apply, Fin.sum_univ_two, Matrix.mulVec_diagonal]
  ring

private lemma diagonal_history (t : ℝ) :
    Matrix.gram ℝ ![e₀, t • e₁] = diagonalMatrix (t ^ 2) := by
  have h01 : ⟪e₀, e₁⟫ = 0 :=
    (EuclideanSpace.basisFun (Fin 2) ℝ).orthonormal.inner_eq_zero (by decide)
  ext i j
  fin_cases i
  · fin_cases j
    · change ⟪e₀, e₀⟫ = 1
      exact inner_e₀
    · change ⟪e₀, t • e₁⟫ = 0
      rw [real_inner_smul_right, h01, mul_zero]
  · fin_cases j
    · change ⟪t • e₁, e₀⟫ = 0
      rw [real_inner_comm, real_inner_smul_right, h01, mul_zero]
    · change ⟪t • e₁, t • e₁⟫ = t ^ 2
      rw [real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_e₁]
      ring

private lemma diagonal_rank_zero : (diagonalMatrix 0).rank = 1 := by
  classical
  rw [diagonalMatrix, Matrix.rank_diagonal]
  norm_num [Fintype.card_subtype, Finset.univ_fin2, Finset.filter_insert, Finset.filter_singleton]

private lemma diagonal_rank {t : ℝ} (ht : t ≠ 0) : (diagonalMatrix t).rank = 2 := by
  rw [Matrix.rank_of_det_ne_zero]
  · rfl
  · simpa [diagonalMatrix, Matrix.det_diagonal, Fin.prod_univ_two] using ht

private lemma diagonal_axis₀ (t : ℝ) : diagonalMap t e₀ = e₀ := by
  ext i
  fin_cases i
  all_goals simp [diagonalMap, diagonalMatrix, e₀, Matrix.toEuclideanLin, Matrix.toLpLin_apply,
    EuclideanSpace.basisFun_apply]

private lemma diagonal_axis₁ (t : ℝ) : diagonalMap t e₁ = t • e₁ := by
  ext i
  fin_cases i
  all_goals simp [diagonalMap, diagonalMatrix, e₁, Matrix.toEuclideanLin, Matrix.toLpLin_apply,
    EuclideanSpace.basisFun_apply]

private lemma norm_coeff : ‖e₀ + e₁‖ ≤ (2 : ℝ) := by
  apply (norm_add_le _ _).trans
  rw [norm_e₀, norm_e₁]
  norm_num

private def step (n : ℕ) : ℝ := 1 / ((n : ℝ) + 1)

/-- The fitted values converge through a two-to-one rank drop although the coefficients miss a₀. -/
theorem rank_change_witness :
    Filter.Tendsto (fun n => diagonalMatrix (step n ^ 2)) Filter.atTop (nhds (diagonalMatrix 0)) ∧
    (diagonalMatrix 0).rank = 1 ∧ ‖e₀‖ = 1 ∧ e₀ + e₁ ≠ e₀ ∧
    Matrix.gram ℝ ![e₀, (0 : Plane)] = diagonalMatrix 0 ∧
    (∀ n, (diagonalMatrix (step n ^ 2)).rank = 2 ∧
      Matrix.gram ℝ ![e₀, step n • e₁] = diagonalMatrix (step n ^ 2) ∧
      (∀ x, ‖diagonalMap (step n) x‖ ^ 2 = ⟪x, diagonalMap (step n ^ 2) x⟫) ∧
      diagonalMap (step n ^ 2) (e₀ + e₁) = e₀ + step n ^ 2 • e₁ ∧
      diagonalMap 0 e₀ = e₀ ∧ ‖e₀ + e₁‖ ≤ 2 ∧
      ‖diagonalMap (step n) (e₀ + e₁) - diagonalMap 0 e₀‖ = step n ∧
      ‖diagonalMap (step n) (e₀ + e₁) - diagonalMap 0 e₀‖ ≤
        2 * Real.sqrt (∑ i, ‖(diagonalMap (step n) - diagonalMap 0)
          (EuclideanSpace.basisFun (Fin 2) ℝ i)‖ ^ 2) +
        Real.sqrt (4 * (2 * ‖diagonalMap (step n ^ 2) - diagonalMap 0‖ +
          ‖(e₀ + step n ^ 2 • e₁) - e₀‖))) ∧
    Filter.Tendsto (fun n => ‖diagonalMap (step n) (e₀ + e₁) - diagonalMap 0 e₀‖)
      Filter.atTop (nhds 0) := by
  have hstep : Filter.Tendsto step Filter.atTop (nhds 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have hpos (n) : 0 < step n := by
    unfold step
    positivity
  have hfit (n) : ‖diagonalMap (step n) (e₀ + e₁) - diagonalMap 0 e₀‖ = step n := by
    rw [map_add, diagonal_axis₀, diagonal_axis₁, diagonal_axis₀, add_sub_cancel_left, norm_smul]
    rw [norm_e₁, mul_one, Real.norm_eq_abs, abs_of_pos (hpos n)]
  refine ⟨?_, diagonal_rank_zero, norm_e₀, ?_, ?_, ?_, ?_⟩
  · have hc : Continuous (fun t : ℝ => diagonalMatrix (t ^ 2)) := by
      apply continuous_pi
      intro i
      apply continuous_pi
      intro j
      fin_cases i
      all_goals fin_cases j
      all_goals norm_num [diagonalMatrix, Matrix.diagonal_apply]
      all_goals fun_prop
    simpa only [zero_pow two_ne_zero, Function.comp_def] using hc.continuousAt.tendsto.comp hstep
  · intro h
    have he : e₁ = 0 := add_left_cancel (show e₀ + e₁ = e₀ + 0 by simpa using h)
    exact (EuclideanSpace.basisFun (Fin 2) ℝ).toBasis.ne_zero 1 he
  · simpa using diagonal_history 0
  · intro n
    have hnormal : diagonalMap (step n ^ 2) (e₀ + e₁) = e₀ + step n ^ 2 • e₁ := by
      rw [map_add, diagonal_axis₀, diagonal_axis₁]
    refine ⟨diagonal_rank (pow_ne_zero 2 (ne_of_gt (hpos n))), diagonal_history _, diagonal_gram _, hnormal,
      diagonal_axis₀ _, norm_coeff, hfit n, ?_⟩
    have h := normalEquations_basis_estimate (EuclideanSpace.basisFun (Fin 2) ℝ)
      (diagonalMap (step n)) (diagonalMap 0) (diagonalMap (step n ^ 2)) (diagonalMap 0)
      (e₀ + step n ^ 2 • e₁) e₀ (e₀ + e₁) e₀ 2 (by norm_num)
      (by simpa using diagonal_gram 0) hnormal (diagonal_axis₀ 0) norm_coeff (by
        rw [norm_e₀]
        norm_num)
    simpa only [show (2 : ℝ) * 2 = 4 by norm_num] using h
  · simpa only [hfit] using hstep

#print axioms singular_gaussian_witness
#print axioms rank_change_witness

end TensorEngine.VardimReal.Identify
