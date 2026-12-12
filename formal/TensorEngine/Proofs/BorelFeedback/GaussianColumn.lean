import Mathlib.Algebra.Polynomial.Roots
import TensorEngine.Proofs.BorelFeedback.Program
import TensorEngine.Proofs.Gelu.Cdf
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Programs.ClipMom.Seed

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- A normalized Gaussian matrix applied to the constant-one vector. -/
def gaussianColumn {M n : ℕ} (w : Fin M) (W : Idx M n → ℝ) (i : Fin n) : ℝ :=
  (1/Real.sqrt n) * ∑ j, W (w,i,j)

lemma measurable_gaussianColumn {M n : ℕ} (w : Fin M) :
    Measurable (gaussianColumn (n := n) w) :=
  measurable_pi_iff.2 fun i => (Finset.measurable_sum _ fun j _ =>
    measurable_pi_apply (w,i,j)).const_mul _

/-- The entries in a normalized constant-input Gaussian column are iid standard normals. -/
lemma gaussianColumn_law {M n : ℕ} (w : Fin M) (hn : 0 < n) :
    (matsLaw M n).map (gaussianColumn w) = stdPi n := by
  let v : Fin n → ℝ := fun _ => (Real.sqrt n)⁻¹
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hv : ∑ j, v j ^ 2 = 1 := by
    simp only [v, inv_pow, Real.sq_sqrt hn'.le, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    exact mul_inv_cancel₀ hn'.ne'
  have h₁ : Measurable (rowMap w v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have h₂ : Measurable (restMap w v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  haveI := (Measure.isProbabilityMeasure_map_iff h₂.aemeasurable).2
    (inferInstance : IsProbabilityMeasure (matsLaw M n))
  have he : gaussianColumn (n := n) w = rowMap w v := by
    funext W i
    simpa [gaussianColumn, rowMap, v, one_div, Finset.mul_sum, mul_comm]
  rw [he]
  have h := congrArg (Measure.map Prod.fst) (rank_one w v hv)
  rw [Measure.map_map measurable_fst (h₁.prodMk h₂), Measure.map_fst_prod, measure_univ, one_smul] at h
  exact h

lemma gaussianColumn_coordinate_law {M n : ℕ} (w : Fin M) (i : Fin n) :
    (matsLaw M n).map (fun W => gaussianColumn w W i) = gaussianReal 0 1 := by
  have hEval : Measurable (fun u : Row n => u i) := measurable_pi_apply i
  change (matsLaw M n).map ((fun u : Row n => u i) ∘ gaussianColumn w) = _
  rw [← Measure.map_map hEval (measurable_gaussianColumn w), gaussianColumn_law w i.isLt.pos]
  exact (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i).map_eq

private def columnLinear {M n : ℕ} (w : Fin M) (a : Row n) (W : Idx M n → ℝ) : ℝ :=
  ∑ i, gaussianColumn w W i * a i

private lemma measurable_columnLinear {M n : ℕ} (w : Fin M) (a : Row n) :
    Measurable (columnLinear w a) :=
  Finset.measurable_sum _ fun i _ =>
    (((measurable_pi_apply i).comp (measurable_gaussianColumn w)).mul_const _)

private lemma columnLinear_law {M n : ℕ} (w : Fin M) (hn : 0 < n) (a : Row n) :
    (matsLaw M n).map (columnLinear w a) = gaussianReal 0 (∑ i, a i ^ 2).toNNReal := by
  let f (u : Row n) := ∑ i, u i * a i
  have hf : Measurable f := Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).mul_const _
  change (matsLaw M n).map (f ∘ gaussianColumn w) = _
  rw [← Measure.map_map hf (measurable_gaussianColumn w), gaussianColumn_law w hn]
  exact Stab.map_sum_gaussian a

private lemma columnLinear_ne_zero {M n : ℕ} (w : Fin M) (hn : 0 < n) (a : Row n)
    (ha : 0 < ∑ i, a i ^ 2) : ∀ᵐ W ∂matsLaw M n, columnLinear w a W ≠ 0 := by
  letI : NullSingletonClass (gaussianReal 0 (∑ i, a i ^ 2).toNNReal) :=
    nullSingletonClass_gaussianReal (Real.toNNReal_pos.2 ha).ne'
  apply ae_iff.2
  rw [show {W | ¬ columnLinear w a W ≠ 0} = (columnLinear w a) ⁻¹' {0} by ext W; simp,
    ← Measure.map_apply (measurable_columnLinear w a) (measurableSet_singleton 0),
    columnLinear_law w hn a, measure_singleton]

/-- A Gaussian constant-input column has pairwise distinct entries almost surely. -/
lemma gaussianColumn_injective_ae {M n : ℕ} (w : Fin M) :
    ∀ᵐ W ∂matsLaw M n, Function.Injective (gaussianColumn w W) := by
  classical
  let p (W : Idx M n → ℝ) (i j : Fin n) := i ≠ j → gaussianColumn w W i ≠ gaussianColumn w W j
  have h : ∀ᵐ W ∂matsLaw M n, ∀ i j, p W i j := by
    apply ae_all_iff.2
    intro i
    apply ae_all_iff.2
    intro j
    by_cases hij : i = j
    · exact ae_of_all _ fun W => by simp [p, hij]
    let a : Row n := Pi.single i 1 - Pi.single j 1
    have ha : a i = 1 := by simp [a, Pi.single_apply, hij]
    have hv : 0 < ∑ k, a k ^ 2 := by
      have h := single_le_sum (f := fun k => a k ^ 2) (fun _ _ => sq_nonneg _) (mem_univ i)
      rw [ha, one_pow] at h
      exact zero_lt_one.trans_le h
    filter_upwards [columnLinear_ne_zero w i.isLt.pos a hv] with W hW hne
    apply sub_ne_zero.mp
    convert hW using 1
    simp [columnLinear, a, Pi.single_apply, mul_sub, Finset.sum_sub_distrib, mul_ite]
  filter_upwards [h] with W hW i j hEq
  exact not_ne_iff.mp fun hij => hW i j hij hEq

lemma gaussianColumn_mean_ne_zero {M n : ℕ} (w : Fin M) (hn : 0 < n) :
    ∀ᵐ W ∂matsLaw M n, avg (gaussianColumn w W) ≠ 0 := by
  let a : Row n := fun _ => (n : ℝ)⁻¹
  have ha : 0 < (n : ℝ)⁻¹ := inv_pos.2 (by exact_mod_cast hn)
  have hvar : 0 < ∑ i, a i ^ 2 := by
    exact (sq_pos_of_pos ha).trans_le
      (single_le_sum (f := fun i => a i ^ 2) (fun _ _ => sq_nonneg _) (mem_univ (⟨0,hn⟩ : Fin n)))
  filter_upwards [columnLinear_ne_zero w hn a hvar] with W hW
  simpa [columnLinear, a, avg, Programs.Measurable.winAvg, Fin.isLt, Finset.mul_sum, mul_comm] using hW

/-- A constant-input column's empirical mean is nonpositive with probability one half. -/
lemma gaussianColumn_mean_nonpos {M n : ℕ} (w : Fin M) (hn : 0 < n) :
    matsLaw M n {W | avg (gaussianColumn w W) ≤ 0} = 1/2 := by
  let a : Row n := fun _ => (Real.sqrt n)⁻¹
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have ha : 0 < (Real.sqrt n)⁻¹ := inv_pos.2 (Real.sqrt_pos.2 hn')
  have hv : ∑ i, a i ^ 2 = 1 := by
    simp only [a, inv_pow, Real.sq_sqrt hn'.le, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    exact mul_inv_cancel₀ hn'.ne'
  have he : {W | avg (gaussianColumn w W) ≤ 0} = columnLinear w a ⁻¹' Set.Iic 0 := by
    ext W
    simp only [Set.mem_setOf_eq, Set.mem_preimage, Set.mem_Iic, avg, Programs.Measurable.winAvg,
      Fin.isLt, if_true, columnLinear, a, ← Finset.sum_mul]
    have hL (x : ℝ) : (n : ℝ)⁻¹ * x ≤ 0 ↔ x ≤ 0 := by
      simpa only [mul_zero] using (mul_le_mul_iff_right₀ (b := x) (c := 0) (inv_pos.2 hn'))
    have hR (x : ℝ) : x * (Real.sqrt n)⁻¹ ≤ 0 ↔ x ≤ 0 := by
      simpa only [zero_mul] using (mul_le_mul_iff_left₀ (b := x) (c := 0) ha)
    rw [hL, hR]
  rw [he, ← Measure.map_apply (measurable_columnLinear w a) measurableSet_Iic,
    columnLinear_law w hn, hv, Real.toNNReal_one, ← ofReal_cdf]
  change ENNReal.ofReal (Ops.normCdf 0) = 1/2
  rw [Gelu.normCdf_zero, one_div, ENNReal.ofReal_inv_of_pos (by norm_num : 0 < (2 : ℝ))]
  norm_num

/-- A nonzero polynomial on every fibre of one continuous product coordinate vanishes only on a null set. -/
lemma ae_ne_zero_of_polynomial_fibre {ι : Type*} [Fintype ι] [DecidableEq ι]
    (i : ι) (μ : Measure ℝ) [IsProbabilityMeasure μ] [NullSingletonClass μ]
    {f : (ι → ℝ) → ℝ} (hf : Measurable f)
    (h : ∀ w, ∃ p : Polynomial ℝ, p ≠ 0 ∧ ∀ x, f (Function.update w i x) = p.eval x) :
    ∀ᵐ w ∂Measure.pi (fun _ : ι => μ), f w ≠ 0 := by
  let e := MeasurableEquiv.piEquivPiSubtypeProd (fun _ : ι => ℝ) (fun j => j ≠ i)
  have hmp := (measurePreserving_piEquivPiSubtypeProd (fun _ : ι => μ) (fun j => j ≠ i)).symm e
  have hm : MeasurableSet {w | f w ≠ 0} :=
    (measurableSet_eq_fun hf measurable_const).compl
  rw [← hmp.map_eq]
  apply (ae_map_iff e.symm.measurable.aemeasurable hm).2
  apply (Measure.ae_prod_iff_ae_ae (e.symm.measurable hm)).2
  refine ae_of_all _ fun w => ?_
  obtain ⟨p,hp,he⟩ := h (e.symm (w, 0))
  let j₀ : {j : ι // ¬ j ≠ i} := ⟨i, by simp⟩
  have hp' : ∀ᵐ x ∂μ, p.eval x ≠ 0 := by
    apply ae_iff.2
    simpa only [not_not, Polynomial.IsRoot] using (Polynomial.finite_setOfPred_isRoot hp).measure_zero μ
  filter_upwards [(measurePreserving_eval (fun _ : {j : ι // ¬ j ≠ i} => μ) j₀).quasiMeasurePreserving.ae hp'] with y hy
  have hy' : e.symm (w, y) = Function.update (e.symm (w, 0)) i (y j₀) := by
    funext j
    by_cases hj : j = i
    · subst j
      simp [e, j₀, MeasurableEquiv.piEquivPiSubtypeProd, Equiv.piEquivPiSubtypeProd_symm_apply]
    · simp [e, hj, MeasurableEquiv.piEquivPiSubtypeProd, Equiv.piEquivPiSubtypeProd_symm_apply]
  rwa [hy', he]

end TensorEngine.BorelFeedback
