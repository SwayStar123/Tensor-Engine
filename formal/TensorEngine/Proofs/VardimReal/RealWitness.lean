/- The real-ratio limit of `tanhSpec` (A·tanh 1, then Aᵀ·tanh(1 + Z_0)) averaged by ψ = Σu, in closed form:
   (ρ_true / ρ_false) E[H tanh(1 + H)] / tanh 1 with H ~ N(0, tanh² 1). It is positive and depends on the ratios. -/
import Mathlib.Analysis.SpecialFunctions.Artanh
import TensorEngine.Proofs.VardimReal.CfcPinv
import TensorEngine.Proofs.VardimReal.RealRecursionStep

open MeasureTheory ProbabilityTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal

theorem tanh_strictMono : StrictMono Real.tanh := fun x y hxy => lt_of_not_ge fun hle => by
  have h := Real.artanh_le_artanh (Real.neg_one_lt_tanh y) (Real.tanh_lt_one x) hle
  rw [Real.artanh_tanh, Real.artanh_tanh] at h
  linarith

theorem tanh_continuous : Continuous Real.tanh := by
  simp_rw [funext Real.tanh_eq_sinh_div_cosh]
  exact Real.continuous_sinh.div Real.continuous_cosh fun x => (Real.cosh_pos x).ne'

theorem tanh_one_pos : 0 < Real.tanh 1 := by
  simpa using tanh_strictMono one_pos

/-- E[H tanh(1 + H)] for H ~ N(0, tanh² 1). -/
def tanhCross : ℝ := ∫ x, x * Real.tanh (1 + x) ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal

/-- E[H tanh(1 + H)] = E[H (tanh(1 + H) - tanh 1)] > 0: the integrand is ≥ 0 and vanishes only at H = 0. -/
theorem tanhCross_pos : 0 < tanhCross := by
  set μ := gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal
  have hv : (Real.tanh 1 ^ 2).toNNReal ≠ 0 := by
    simpa using tanh_one_pos.ne'
  have hid : Integrable (fun x : ℝ => x) μ := (memLp_id_gaussianReal 1).integrable le_rfl
  have hm : Integrable (fun x : ℝ => Real.tanh (1 + x) * x) μ :=
    hid.bdd_mul (c := 1) (tanh_continuous.comp (continuous_const.add continuous_id)).aestronglyMeasurable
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
  rw [hf, integral_pos_iff_support_of_nonneg hnn
    ((hm.congr (.of_forall fun x => mul_comm _ _)).sub (hid.mul_const _) |>.congr
      (.of_forall fun x => (mul_sub _ _ _).symm))]
  have hsupp : {(0 : ℝ)}ᶜ ⊆ Function.support fun x : ℝ => x * (Real.tanh (1 + x) - Real.tanh 1) :=
    fun x hx => mul_ne_zero hx (sub_ne_zero.2 (tanh_strictMono.injective.ne (by simpa using hx)))
  refine lt_of_lt_of_le ?_ (measure_mono hsupp)
  rw [measure_compl (measurableSet_singleton 0) (measure_ne_top _ _),
    gaussianReal_absolutelyContinuous 0 hv (Real.volume_singleton), measure_univ]
  simp

variable (ρ : Bool → ℝ)

/-- tanhSpec (forward use, then transposed reuse) is a Lipschitz moment-free program of horizon 2. -/
theorem tanh_lipschitzProgram : LipschitzProgram tanhSpec 2 1 :=
  tanh_propagation_witness.2.2.2.2.2.2.choose.toLipschitzProgram

/-- The irrational class ratios ρ_false = √2, ρ_true = 1. -/
def tanhRatio (c : Bool) : ℝ := if c then 1 else Real.sqrt 2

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
  have hS := tanhSpec.stage_posSemidef ρ tanh_lipschitzProgram hρ (k := 1) (by norm_num)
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
      (continuous_id.mul (tanh_continuous.comp (continuous_const.add continuous_id)))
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
    (tanhSpec.stage_posSemidef ρ tanh_lipschitzProgram hρ (k := 2) le_rfl)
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
  have hρ : ∀ c, 0 < tanhRatio c := fun c => by
    cases c <;> simp [tanhRatio]
  have hlim := tanh_realLimit tanhRatio hρ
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

#print axioms tanhCross_pos
#print axioms tanh_real_ratio_limit

end TensorEngine.VardimReal
