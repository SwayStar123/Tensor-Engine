-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.RankModel
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality
import TensorEngine.Proofs.Programs.Measurable.Design
import Mathlib.LinearAlgebra.Matrix.Rank

open Finset MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L k d n : ℕ} {P : Program M L}

/-- Positive rowwise rescaling bounds every feature without altering the vanishing relations. -/
def normalizedFeatures (Y : Row k → Row d) (u : Row k) : Row d :=
  (1+‖Y u‖)⁻¹ • Y u

lemma measurable_normalizedFeatures {Y : Row k → Row d} (hY : Measurable Y) :
    Measurable (normalizedFeatures Y) :=
  ((measurable_const.add hY.norm).inv).smul hY

lemma normalizedFeatures_bound (Y : Row k → Row d) (u : Row k) (i : Fin d) :
    |normalizedFeatures Y u i| ≤ 1 := by
  have h := norm_le_pi_norm (Y u) i
  rw [Real.norm_eq_abs] at h
  simp only [normalizedFeatures,Pi.smul_apply,smul_eq_mul,abs_mul,abs_inv,
    abs_of_nonneg (show 0 ≤ (1:ℝ)+‖Y u‖ by positivity)]
  rw [inv_mul_eq_div]
  apply (div_le_iff₀ (by positivity)).2
  linarith

lemma normalized_dot_zero_iff (Y : Row k → Row d) (u : Row k) (v : Row d) :
    (∑ i, v i * normalizedFeatures Y u i) = 0 ↔ (∑ i, v i * Y u i) = 0 := by
  have hn : (1+‖Y u‖)⁻¹ ≠ 0 := inv_ne_zero (by positivity)
  simp only [normalizedFeatures,Pi.smul_apply,smul_eq_mul]
  rw [show (∑ i, v i * ((1+‖Y u‖)⁻¹ * Y u i)) =
      (1+‖Y u‖)⁻¹ * ∑ i, v i * Y u i by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring]
  exact mul_eq_zero_iff_left hn

/-- A positive-width empirical Gram has exactly the simultaneous rowwise zero relations. -/
lemma empiricalGram_ker_iff (hn : 0 < n) (Y : Row k × Row L → Row d)
    (G : Fin n → Row k) (v : Row d) :
    v ∈ matrixKer (empiricalGram P Y G) ↔ ∀ i : Fin n, ∑ j, v j * Y (G i,P.evalScalars G) j = 0 := by
  let A : Matrix (Fin n) (Fin d) ℝ := Matrix.of fun i j => Y (G i,P.evalScalars G) j
  have he : empiricalGram P Y G = (n:ℝ)⁻¹ • (Aᵀ*A) := by
    ext i j
    simp only [empiricalGram,avg,Programs.Measurable.winAvg_self,Matrix.of_apply,Matrix.smul_apply,
      Matrix.mul_apply,Matrix.transpose_apply,smul_eq_mul,A]
  have hc : LinearMap.ker (Aᵀ*A).mulVecLin = LinearMap.ker A.mulVecLin := by
    simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using Matrix.ker_mulVecLin_conjTranspose_mul_self A
  have h₀ : (n:ℝ)⁻¹ ≠ 0 := inv_ne_zero (Nat.cast_ne_zero.2 hn.ne')
  rw [he, matrixKer, LinearMap.mem_ker, Matrix.toLin'_apply, Matrix.smul_mulVec, smul_eq_zero]
  simp only [h₀,false_or]
  change v ∈ LinearMap.ker (Aᵀ*A).mulVecLin ↔ _
  rw [hc,LinearMap.mem_ker]
  simp [funext_iff, Matrix.mulVec, dotProduct, A, mul_comm]

/-- For bounded features the population Gram kernel is exactly the almost-everywhere zero relation. -/
lemma bounded_populationGram_ker_iff [IsFiniteMeasure (P.pop k).law]
    {Z : Row k → Row d} (hm : Measurable Z) (hB : ∀ u i, |Z u i| ≤ 1) (v : Row d) :
    v ∈ matrixKer (populationGram P (fun x => Z x.1)) ↔
      ∀ᵐ u ∂(P.pop k).law, ∑ j, v j * Z u j = 0 := by
  let μ := (P.pop k).law
  let A := populationGram P (fun x => Z x.1)
  let z (i : Fin d) (u : Row k) := Z u i
  let L (u : Row k) := ∑ j, v j * z j u
  let B := ∑ j, |v j|
  have hzm (i : Fin d) : Measurable (z i) := (measurable_pi_apply i).comp hm
  have hLm : Measurable L := Finset.measurable_sum _ fun i _ => (hzm i).const_mul _
  have hB₀ : 0 ≤ B := sum_nonneg fun _ _ => abs_nonneg _
  have hL (u : Row k) : |L u| ≤ B := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul]
    conv_rhs => rw [← mul_one |v j|]
    exact mul_le_mul_of_nonneg_left (hB u j) (abs_nonneg _)
  have hI (i j : Fin d) : Integrable (fun u => z i u*z j u*v j) μ := by
    refine (integrable_const |v j|).mono'
      (((hzm i).mul (hzm j)).mul_const _).aestronglyMeasurable (ae_of_all _ fun u => ?_)
    rw [Real.norm_eq_abs,abs_mul,abs_mul]
    exact (mul_le_mul_of_nonneg_right
      (mul_le_mul (hB u i) (hB u j) (abs_nonneg _) zero_le_one) (abs_nonneg _)).trans_eq (by simp)
  have hJ (i : Fin d) : Integrable (fun u => z i u*L u) μ := by
    refine (integrable_const B).mono' ((hzm i).mul hLm).aestronglyMeasurable (ae_of_all _ fun u => ?_)
    rw [Real.norm_eq_abs,abs_mul]
    exact (mul_le_mul (hB u i) (hL u) (abs_nonneg _) zero_le_one).trans_eq (one_mul _)
  have hQ : Integrable (fun u => L u^2) μ := by
    refine (integrable_const (B^2)).mono' (hLm.pow_const 2).aestronglyMeasurable (ae_of_all _ fun u => ?_)
    rw [Real.norm_eq_abs,abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (hL u) 2
  have hRow (i : Fin d) : (A *ᵥ v) i = ∫ u, z i u*L u ∂μ := by
    change (∑ j, (∫ u, z i u*z j u ∂μ)*v j) = _
    simp_rw [← integral_mul_const]
    rw [← integral_finset_sum _ (fun j _ => hI i j)]
    apply integral_congr_ae
    refine ae_of_all _ fun u => ?_
    change (∑ j, z i u * z j u * v j) = z i u * L u
    rw [show L u = ∑ j, v j*z j u from rfl, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hQuad : (∫ u, L u^2 ∂μ) = ∑ i, v i*(A *ᵥ v) i := by
    simp_rw [hRow,← integral_const_mul]
    rw [← integral_finset_sum _ (fun i _ => (hJ i).const_mul (v i))]
    apply integral_congr_ae
    refine ae_of_all _ fun u => ?_
    change L u^2 = ∑ j, v j*(z j u*L u)
    rw [pow_two]
    change (∑ j, v j*z j u)*L u = ∑ j, v j*(z j u*L u)
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [matrixKer,LinearMap.mem_ker,Matrix.toLin'_apply]
  constructor
  · intro h
    change A *ᵥ v = 0 at h
    have hZero : (∫ u, L u^2 ∂μ) = 0 := by simp [hQuad,h]
    filter_upwards [(integral_eq_zero_iff_of_nonneg (fun u => sq_nonneg (L u)) hQ).1 hZero] with u hu
    exact (pow_eq_zero_iff two_ne_zero).1 hu
  · intro h
    funext i
    rw [hRow]
    exact (integral_congr_ae (g := fun _ => 0) (h.mono fun u h => by change L u = 0 at h; simp [h])).trans
      (by simp)

/-- All inputs in a class as one vector-valued row feature. -/
def Program.classInputFeatures (P : Program M L) {k : ℕ} (w : Fin (2*M)) (x : Row k × Row L) : Row k :=
  fun j => if cls P.mat P.tr j.val = w then P.inputAt j.val x.1 x.2 else 0

lemma popInputRank_eq_gram (w : Fin (2*M)) (k : ℕ) :
    popInputRank P k w = (populationGram P (P.classInputFeatures w : Row k × Row L → Row k)).rank := by
  unfold popInputRank populationGram
  congr 1
  ext a b
  by_cases ha : cls P.mat P.tr a.val = w <;> by_cases hb : cls P.mat P.tr b.val = w <;>
    simp [Matrix.of_apply,Program.center,Program.classInputFeatures,ha,hb]

/-- The empirical feature Gram has the rank of its data matrix at positive widths. -/
lemma empiricalGram_rank_eq_data (hn : 0 < n) (Y : Row k × Row L → Row d)
    (G : Fin n → Row k) :
    (empiricalGram P Y G).rank =
      (Matrix.of (fun i j => Y (G i,P.evalScalars G) j) : Matrix (Fin n) (Fin d) ℝ).rank := by
  let A : Matrix (Fin n) (Fin d) ℝ := Matrix.of fun i j => Y (G i,P.evalScalars G) j
  have he : empiricalGram P Y G = (n:ℝ)⁻¹ • (Aᵀ*A) := by
    ext i j
    simp only [empiricalGram,avg,Programs.Measurable.winAvg_self,Matrix.of_apply,Matrix.smul_apply,
      Matrix.mul_apply,Matrix.transpose_apply,smul_eq_mul,A]
  have hN : ((n:ℝ)⁻¹) ∈ nonZeroDivisors ℝ :=
    mem_nonZeroDivisors_of_ne_zero (inv_ne_zero (Nat.cast_ne_zero.2 hn.ne'))
  rw [he,Matrix.rank_smul_of_mem_nonZeroDivisors _ hN,← Matrix.conjTranspose_eq_transpose_of_trivial,
    Matrix.rank_conjTranspose_mul_self]

/-- The empirical class input span has exactly the rank of its row-feature Gram. -/
lemma classInputSpan_rank_eq_gram (hn : 0 < n) (w : Fin (2*M)) (G : Fin n → Row k) :
    Module.finrank ℝ (finiteInputSpan P w G) =
      (empiricalGram P (P.classInputFeatures w) G).rank := by
  let Y : Row k × Row L → Row k := P.classInputFeatures w
  rw [empiricalGram_rank_eq_data hn, Matrix.rank_eq_finrank_span_cols]
  apply congrArg (fun S : Submodule ℝ (Fin n → ℝ) => Module.finrank ℝ S)
  apply le_antisymm
  · apply Submodule.span_le.2
    rintro _ ⟨j,hj,hw,rfl⟩
    apply Submodule.subset_span
    refine ⟨⟨j,hj⟩, ?_⟩
    funext i
    simp [Matrix.col,Matrix.of_apply,Program.classInputFeatures,hw,xin_eq_inputAt]
  · apply Submodule.span_le.2
    rintro _ ⟨j,rfl⟩
    by_cases hj : cls P.mat P.tr j.val = w
    · apply Submodule.subset_span
      refine ⟨j.val,j.isLt,hj,?_⟩
      funext i
      simp [Matrix.col,Matrix.of_apply,Program.classInputFeatures,hj,xin_eq_inputAt]
    · have he : Matrix.col (Matrix.of fun i a => P.classInputFeatures w (G i,P.evalScalars G) a) j = 0 := by
        funext i
        simp [Matrix.col,Matrix.of_apply,Program.classInputFeatures,hj]
      rw [he]
      exact Submodule.zero_mem _

end TensorEngine.BorelFeedback
