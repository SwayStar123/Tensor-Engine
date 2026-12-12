import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import TensorEngine.Proofs.VardimRate.BorelTails.Model
import TensorEngine.Proofs.VardimRate.StretchedWitness

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Matrix

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Forward VardimRate

/-- Three MatMuls on one class: A₀1, Aᵀ(g^k), then A applied to the second output. -/
def refocusSpec (k : ℕ) : Spec Unit :=
  { onesSpec () with
    M := 2
    source := fun _ => ()
    target := fun _ => ()
    mat := fun j => if j = 0 then 0 else 1
    tr := fun j => decide (j = 1)
    φ := fun j _ u => if h : j = 1 then (u ⟨0, by omega⟩) ^ k
      else if h : j = 2 then u ⟨1, by omega⟩ else 1 }

/-- Read the last coordinate of the transposed-pair witness. -/
def refocus (k : ℕ) (f : ℝ → ℝ) : Observable Unit :=
  ⟨refocusSpec k, 3, (), fun u => f (u 2)⟩

/-- Population marginal of the tested coordinate, before applying a possibly nonintegrable test. -/
def refocusRowLaw (k : ℕ) : Measure ℝ :=
  ((gaussianReal 0 1).prod (gaussianReal 0 1)).map
    (fun z : ℝ × ℝ => z.1 ^ k + Real.sqrt (∫ x, x ^ (2*k) ∂gaussianReal 0 1) * z.2)

/-- Population normal equations identify the final marginal at the equal-width ratio. -/
lemma refocus_center (k : ℕ) (f : ℝ → ℝ) (hf : Measurable f) :
    center (refocus k f) (fun _ => 1) = ∫ x, f x ∂refocusRowLaw k := by
  let S := refocusSpec k
  let ρ := fun _ : Unit => (1:ℝ)
  let v := ∫ x, x ^ (2*k) ∂gaussianReal 0 1
  have hv : 0 < v := by
    have : (gaussianReal 0 1).IsOpenPosMeasure :=
      ⟨fun U hU hne h0 => (hU.measure_ne_zero volume hne)
        (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
    have hi : Integrable (fun x : ℝ => x ^ (2*k)) (gaussianReal 0 1) :=
      integrable_pow_of_mem_interior_integrableExpSet
        (by simp [integrableExpSet_fun_id_gaussianReal]) _
    exact integral_pos_of_integrable_nonneg_nonzero (x := 1) (by fun_prop) hi
      (fun x => by
            rw [mul_comm, pow_mul]
            exact sq_nonneg _) (by simp)
  have hc₀ : (S.stage ρ 1).cov 0 0 = 1 := by
    rw [S.stage_succ_cov_new ρ 0 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Spec.sameClass, Spec.hatScale, S, refocusSpec, onesSpec, ρ, Stage.expect,
      Stage.input, Spec.rowInput]
  have hS₁ : (S.stage ρ 1).hatCov 1 = Matrix.diagonal fun _ => 1 := by
    ext i j
    fin_cases i
    fin_cases j
    exact hc₀
  have hm₀ := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (0 : Fin 1))
    (hS₁ ▸ Matrix.PosSemidef.diagonal fun _ => zero_le_one)
  have h₀ : (S.stage ρ 1).hatCov 1 0 0 = 1 := hc₀
  simp only [PiLp.zero_apply, h₀, Real.toNNReal_one] at hm₀
  have hinput (h : ℕ → ℝ) : (S.stage ρ 1).input S 1 1 h = h 0 ^ k := by
    change 1 * S.row (S.stage ρ 1).coef h 1 (Fin.last 0) ^ k = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_zero, add_zero, one_mul]
  have hc₁ : (S.stage ρ 2).cov 1 1 = v := by
    rw [S.stage_succ_cov_new ρ 1 (Or.inl ⟨rfl, le_rfl⟩)]
    simp only [show S.sameClass 1 1 from ⟨rfl, rfl⟩, ↓reduceIte,
      show S.hatScale ρ 1 = 1 from div_self one_ne_zero, one_mul, Stage.expect, hinput,
      ← pow_add, ← two_mul]
    change (∫ h : EuclideanSpace ℝ (Fin 1), (fun x : ℝ => x ^ (2*k)) (h 0)
      ∂multivariateGaussian 0 ((S.stage ρ 1).hatCov 1)) = _
    rw [← integral_map hm₀.measurable.aemeasurable
      (show Measurable (fun x : ℝ => x^(2*k)) by fun_prop).aestronglyMeasurable, hm₀.map_eq]
  have hc₀' : (S.stage ρ 2).cov 0 0 = 1 :=
    (S.stage_cov_of_le ρ one_le_two zero_lt_one zero_lt_one).trans hc₀
  have hS₂ : (S.stage ρ 2).hatCov 2 = Matrix.diagonal ![1, v] := by
    ext i j
    fin_cases i <;> fin_cases j
    · exact hc₀'
    · change (S.stage ρ 2).cov 0 1 = _
      rw [S.stage_succ_cov_new ρ 1 (Or.inr ⟨rfl, zero_le_one⟩)]
      simp [Spec.sameClass, S, refocusSpec]
    · change (S.stage ρ 2).cov 1 0 = _
      rw [S.stage_succ_cov_new ρ 1 (Or.inl ⟨rfl, zero_le_one⟩)]
      simp [Spec.sameClass, S, refocusSpec]
    · exact hc₁
  have hPSD₂ : ((S.stage ρ 2).hatCov 2).PosSemidef := by
    rw [hS₂]
    exact Matrix.PosSemidef.diagonal fun i => by fin_cases i <;> simp [hv.le]
  have hm₂ (i : Fin 2) := measurePreserving_eval_multivariateGaussian (μ := 0) (i := i) hPSD₂
  have he₀ := hm₂ 0
  have he₁ := hm₂ 1
  simp only [PiLp.zero_apply, hS₂, Matrix.diagonal_apply_eq, Matrix.cons_val_zero,
    Matrix.cons_val_one, Real.toNNReal_one] at he₀ he₁
  have hin₁ (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) : S.rowInput (S.row a h 2) 1 = h 0 ^ k := by
    change 1 * S.row a h 2 (Fin.castSucc (Fin.last 0)) ^ k = _
    rw [Spec.row, Fin.snoc_castSucc, Spec.row, Fin.snoc_last, Fin.sum_univ_zero, add_zero, one_mul]
  have hin₂ (h : ℕ → ℝ) : (S.stage ρ 2).input S 2 2 h = h 1 := by
    have hc : (S.stage ρ 2).coef 1 0 = 0 := by
      have hb : (S.stage ρ 1).cross S 1 = 0 := by
        funext i
        rw [Fin.fin_one_eq_zero i]
        simp [Stage.cross, Spec.reverse, S, refocusSpec]
      rw [Spec.stage_succ_coef]
      simp [Stage.coefVec, hb]
    change 1 * S.row (S.stage ρ 2).coef h 2 (Fin.last 1) = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_one, Fin.val_zero 1, hc, zero_mul, add_zero, one_mul]
  have hmoment : (S.stage ρ 2).expect 2 (fun h => h 1 * h 1) = v := by
    rw [Stage.expect, hS₂]
    change (∫ h : EuclideanSpace ℝ (Fin 2), h 1 * h 1 ∂multivariateGaussian 0 (Matrix.diagonal ![1,v])) = _
    simp only [← sq]
    rw [← integral_map he₁.measurable.aemeasurable
      (show Measurable (fun x : ℝ => x^2) by fun_prop).aestronglyMeasurable, he₁.map_eq,
      integral_sq_gaussianReal_zero, Real.coe_toNNReal _ hv.le]
  have hc₂ : (S.stage ρ 3).cov 2 2 = v := by
    rw [S.stage_succ_cov_new ρ 2 (Or.inl ⟨rfl, le_rfl⟩)]
    simp only [show S.sameClass 2 2 from ⟨rfl, rfl⟩, ↓reduceIte, hin₂, hmoment,
      show S.hatScale ρ 2 = 1 from div_self one_ne_zero, one_mul]
  have hrev : S.reverse 2 1 := ⟨rfl, Ne.symm Bool.false_ne_true⟩
  have hnr : ¬ S.reverse 2 0 := by simp [Spec.reverse, S, refocusSpec]
  have hG : (S.stage ρ 2).gram S 2 = Matrix.diagonal ![0,v] := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [Stage.gram, hnr, hrev]
    simp only [Stage.input, hin₁, Stage.expect, hS₂, ← pow_add, ← two_mul]
    change (∫ h : EuclideanSpace ℝ (Fin 2), (fun x : ℝ => x ^ (2*k)) (h 0)
      ∂multivariateGaussian 0 (Matrix.diagonal ![1,v])) = _
    rw [← integral_map he₀.measurable.aemeasurable
      (show Measurable (fun x : ℝ => x^(2*k)) by fun_prop).aestronglyMeasurable, he₀.map_eq]
  have hb : (S.stage ρ 2).cross S 2 = ![0,v] := by
    funext j
    fin_cases j <;> simp [Stage.cross, hnr, hrev, hin₂, hmoment]
  have hw : (S.stage ρ 2).cross S 2 = (S.stage ρ 2).gram S 2 *ᵥ ![0,1] := by
    rw [hG,hb]
    funext i
    fin_cases i <;> simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hc : (S.stage ρ 3).coef 2 1 = 1 := by
    have hn := congrFun (mulVec_cfc_inv_normal ((S.stage ρ 2).gram_isSelfAdjoint S 2)
      hw (S.aspect ρ 2)⁻¹) 1
    rw [← Stage.coefVec, hG, hb] at hn
    simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.diagonal_apply_ne _
      (by decide : (1:Fin 2) ≠ 0), Matrix.diagonal_apply_eq, zero_mul, zero_add, Pi.smul_apply,
      smul_eq_mul, Matrix.cons_val_one, show S.aspect ρ 2 = 1 from div_self one_ne_zero,
      inv_one, one_mul] at hn
    rw [Spec.stage_succ_coef, ite_eq_left rfl, dite_eq_left one_lt_two]
    exact mul_left_cancel₀ hv.ne' (hn.trans (mul_one v).symm)
  have hz : (S.stage ρ 3).coef 2 0 = 0 := by
    have hzero := cfc_inv_mulVec_eq_zero ((S.stage ρ 2).gram_isSelfAdjoint S 2)
      ((S.stage ρ 2).gram_row_eq_zero S (i := (0:Fin 2)) hnr) ((S.stage ρ 2).cross S 2)
    rw [Spec.stage_succ_coef, ite_eq_left rfl, dite_eq_left (by decide : 0 < 2), Stage.coefVec,
      Pi.smul_apply]
    exact (congrArg (fun z : ℝ => (S.aspect ρ 2)⁻¹ • z) hzero).trans (smul_zero _)
  have hrow (h : EuclideanSpace ℝ (Fin 3)) : S.realRow ρ 3 () h 2 = h 0 ^ k + h 2 := by
    change S.row (S.stage ρ 3).coef (padHats h) 3 (Fin.last 2) = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_two, Fin.val_zero, Fin.val_one,
      hz, hc, zero_mul, zero_add, one_mul, hin₁, add_comm]
    rfl
  have hS₃ : (S.stage ρ 3).hatCov 3 = Matrix.diagonal ![1,v,v] := by
    ext i j
    fin_cases i <;> fin_cases j
    · exact (S.stage_cov_of_le ρ (by decide : 2 ≤ 3) zero_lt_two zero_lt_two).trans hc₀'
    · exact (S.stage_cov_of_le ρ (by decide : 2 ≤ 3) zero_lt_two one_lt_two).trans
        (show (S.stage ρ 2).hatCov 2 0 1 = 0 by
            rw [hS₂]
            simp)
    · change (S.stage ρ 3).cov 0 2 = _
      rw [S.stage_succ_cov_new ρ 2 (Or.inr ⟨rfl, zero_le⟩)]
      simp [Spec.sameClass, S, refocusSpec]
    · exact (S.stage_cov_of_le ρ (by decide : 2 ≤ 3) one_lt_two zero_lt_two).trans
        (show (S.stage ρ 2).hatCov 2 1 0 = 0 by
            rw [hS₂]
            simp)
    · exact (S.stage_cov_of_le ρ (by decide : 2 ≤ 3) one_lt_two one_lt_two).trans hc₁
    · change (S.stage ρ 3).cov 1 2 = _
      rw [S.stage_succ_cov_new ρ 2 (Or.inr ⟨rfl, one_le_two⟩)]
      simp [Spec.sameClass, S, refocusSpec]
    · change (S.stage ρ 3).cov 2 0 = _
      rw [S.stage_succ_cov_new ρ 2 (Or.inl ⟨rfl, zero_le⟩)]
      simp [Spec.sameClass, S, refocusSpec]
    · change (S.stage ρ 3).cov 2 1 = _
      rw [S.stage_succ_cov_new ρ 2 (Or.inl ⟨rfl, one_le_two⟩)]
      simp [Spec.sameClass, S, refocusSpec]
    · exact hc₂
  let ν := multivariateGaussian (0 : EuclideanSpace ℝ (Fin 3)) ((S.stage ρ 3).hatCov 3)
  have hPSD : ((S.stage ρ 3).hatCov 3).PosSemidef := by
    rw [hS₃]
    exact Matrix.PosSemidef.diagonal fun i => by fin_cases i <;> simp [hv.le]
  have hj : HasGaussianLaw (fun h => (h 0, h 2)) ν :=
    (IsGaussian.hasGaussianLaw_id (μ := ν)).map_fun
      ((EuclideanSpace.proj (𝕜 := ℝ) (0 : Fin 3)).prod (EuclideanSpace.proj (𝕜 := ℝ) (2 : Fin 3)))
  have hi := hj.indepFun_of_covariance_eq_zero
    ((covariance_eval_multivariateGaussian hPSD 0 2).trans (by
        rw [hS₃]
        simp))
  have hpair := hi.map_prod_eq_prod_map_map (by fun_prop) (by fun_prop)
  have hmap (i : Fin 3) := (measurePreserving_eval_multivariateGaussian
    (μ := 0) (i := i) hPSD).map_eq
  have hscale : gaussianReal 0 v.toNNReal = (gaussianReal 0 1).map (Real.sqrt v * ·) := by
    rw [gaussianReal_map_const_mul, mul_zero, mul_one]
    congr 1
    ext
    simp [Real.sq_sqrt hv.le, Real.coe_toNNReal _ hv.le]
  unfold ν at hpair
  rw [hmap 0, hmap 2, hS₃] at hpair
  simp only [PiLp.zero_apply, Matrix.diagonal_apply_eq, Matrix.cons_val_zero, show (![1,v,v] : Fin 3 → ℝ) 2 = v from rfl,
    Real.toNNReal_one] at hpair
  rw [hscale] at hpair
  have hp := Measure.map_prod_map (gaussianReal 0 1) (gaussianReal 0 1) measurable_id
    (measurable_const.mul measurable_id : Measurable (fun x : ℝ => Real.sqrt v * x))
  rw [Measure.map_id] at hp
  erw [hp] at hpair
  let g := fun z : ℝ × ℝ => f (z.1 ^ k + z.2)
  have hg : Measurable g := hf.comp (by fun_prop : Measurable (fun z : ℝ × ℝ => z.1 ^ k + z.2))
  change (∫ h, f (S.realRow ρ 3 () h 2) ∂ν) = _
  simp only [hrow, ν, hS₃]
  rw [← integral_map (by fun_prop : Measurable (fun h : EuclideanSpace ℝ (Fin 3) => (h 0,h 2))).aemeasurable
    hg.aestronglyMeasurable, hpair, integral_map (by fun_prop) hg.aestronglyMeasurable,
    refocusRowLaw, integral_map (by fun_prop) hf.aestronglyMeasurable]
  rfl

end TensorEngine.VardimReal.BorelTails
