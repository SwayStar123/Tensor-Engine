import TensorEngine.Proofs.BorelFeedback.RankModel
import TensorEngine.Proofs.Programs.Measurable.Design
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Topology.MetricSpace.Thickening

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {k d N r : ℕ}

/-- The empirical Gram's kernel is the simultaneous relation on the first r actual rows. -/
lemma active_gram_kernel (hr : 0 < r) (hrN : r ≤ N)
    (Y : Fin N → Row d) (v : Row d) :
    v ∈ matrixKer (Matrix.of fun i j => winAvg r fun a => Y a i * Y a j) ↔
      ∀ a : Fin r, ∑ j, v j * Y (Fin.castLE hrN a) j = 0 := by
  let A : Matrix (Fin r) (Fin d) ℝ := Matrix.of fun i j => Y (Fin.castLE hrN i) j
  have he : (Matrix.of fun i j => winAvg r fun a => Y a i * Y a j) = (r : ℝ)⁻¹ • (Aᵀ*A) := by
    ext i j
    simp only [winAvg_eq hrN, Matrix.of_apply, Matrix.smul_apply, Matrix.mul_apply,
      Matrix.transpose_apply,smul_eq_mul,A]
  have hc : LinearMap.ker (Aᵀ*A).mulVecLin = LinearMap.ker A.mulVecLin := by
    simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using Matrix.ker_mulVecLin_conjTranspose_mul_self A
  have h₀ : (r : ℝ)⁻¹ ≠ 0 := inv_ne_zero (Nat.cast_ne_zero.2 hr.ne')
  rw [he, matrixKer, LinearMap.mem_ker, Matrix.toLin'_apply, Matrix.smul_mulVec, smul_eq_zero]
  simp only [h₀,false_or]
  change v ∈ LinearMap.ker (Aᵀ*A).mulVecLin ↔ _
  rw [hc,LinearMap.mem_ker]
  simp [funext_iff, Matrix.mulVec, dotProduct, A, mul_comm]

/-- For bounded features the population Gram kernel is exactly the almost-everywhere zero relation. -/
lemma bounded_window_population_kernel (μ : Measure (Row k)) [IsFiniteMeasure μ]
    {Z : Row k → Row d} (hm : Measurable Z) (hB : ∀ u i, |Z u i| ≤ 1) (v : Row d) :
    v ∈ matrixKer (Matrix.of fun i j => ∫ u, Z u i * Z u j ∂μ) ↔
      ∀ᵐ u ∂μ, ∑ j, v j * Z u j = 0 := by
  let A := Matrix.of fun i j => ∫ u, Z u i * Z u j ∂μ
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

/-- Once its kernel is identified, the Gram rank follows by linear-map rank-nullity. -/
lemma gram_rank_of_kernel_eq (A : Matrix (Fin d) (Fin d) ℝ)
    (N : Submodule ℝ (Row d)) (h : matrixKer A = N) :
    A.rank = d - Module.finrank ℝ N := by
  have hr := LinearMap.finrank_range_add_finrank_ker A.mulVecLin
  have hN : LinearMap.ker A.mulVecLin = N := h
  rw [hN,Module.finrank_fintype_fun_eq_card] at hr
  change Module.finrank ℝ A.mulVecLin.range = _
  simpa only [Fintype.card_fin] using (Nat.eq_sub_of_add_eq hr)

/-- Rank bounded below is open: compress to a fixed invertible matrix at the reference. -/
lemma matrix_rank_ge_open (r : ℕ) : IsOpen {A : Matrix (Fin d) (Fin d) ℝ | r ≤ A.rank} := by
  classical
  apply isOpen_iff_mem_nhds.2
  intro A hA
  let F := A.mulVecLin
  let V := F.range
  let e := (Module.finBasis ℝ V).equivFun
  let rank := Module.finrank ℝ V
  obtain ⟨right,hRight⟩ := F.rangeRestrict.exists_rightInverse_of_surjective F.range_rangeRestrict
  obtain ⟨left,hLeft⟩ := V.subtype.exists_leftInverse_of_injective V.ker_subtype
  let B : Matrix (Fin d) (Fin rank) ℝ := LinearMap.toMatrix' (right.comp e.symm.toLinearMap)
  let C : Matrix (Fin rank) (Fin d) ℝ := LinearMap.toMatrix' (e.toLinearMap.comp left)
  have h₁ (x : V) : F.rangeRestrict (right x) = x :=
    congrArg (fun f : V →ₗ[ℝ] V => f x) hRight
  have h₂ (x : V) : left (V.subtype x) = x :=
    congrArg (fun f : V →ₗ[ℝ] V => f x) hLeft
  have hABC : C * A * B = 1 := by
    apply Matrix.toLin'.injective
    rw [Matrix.toLin'_mul, Matrix.toLin'_mul, Matrix.toLin'_one]
    simp only [B,C,Matrix.toLin'_toMatrix']
    apply LinearMap.ext
    intro x
    simp only [LinearMap.comp_apply, LinearEquiv.coe_coe,LinearMap.id_apply]
    rw [show A.toLin' = F from Matrix.toLin'_apply' A]
    change e (left (V.subtype (F.rangeRestrict (right (e.symm x))))) = x
    rw [h₁,h₂,e.apply_symm_apply]
  have hM : Continuous (fun X : Matrix (Fin d) (Fin d) ℝ => (C * X * B).det) :=
    ((continuous_const.matrix_mul continuous_id).matrix_mul continuous_const).matrix_det
  have hdit : {X : Matrix (Fin d) (Fin d) ℝ | (C * X * B).det ≠ 0} ∈ 𝓝 A := by
    change (fun X : Matrix (Fin d) (Fin d) ℝ => (C * X * B).det) ⁻¹'
      ({0}ᶜ : Set ℝ) ∈ 𝓝 A
    exact hM.continuousAt.preimage_mem_nhds
      (isClosed_singleton.isOpen_compl.mem_nhds (by simp [hABC]))
  filter_upwards [hdit] with X hX
  change r ≤ X.rank
  have hRank : (C * X * B).rank = rank := by
    rw [Matrix.rank_of_det_ne_zero hX,Fintype.card_fin]
  calc
    r ≤ rank := hA
    _ = (C * X * B).rank := hRank.symm
    _ ≤ (C * X).rank := Matrix.rank_mul_le_left _ _
    _ ≤ X.rank := Matrix.rank_mul_le_right _ _

open scoped Matrix.Norms.Elementwise in
/-- A compact family of matrices of rank at least r has a uniform rank-preserving tolerance. -/
lemma compact_matrix_rank_tolerance {α : Type*} [TopologicalSpace α] {G : Set α}
    (hG : IsCompact G) {F : α → Matrix (Fin d) (Fin d) ℝ} (hF : ContinuousOn F G)
    (r : ℕ) (h : ∀ x ∈ G, r ≤ (F x).rank) :
    ∃ δ > (0 : ℝ), ∀ x ∈ G, ∀ A : Matrix (Fin d) (Fin d) ℝ,
      ‖A - F x‖ < δ → r ≤ A.rank := by
  have hSub : F '' G ⊆ {A : Matrix (Fin d) (Fin d) ℝ | r ≤ A.rank} := by
    rintro _ ⟨x,hx,rfl⟩
    exact h x hx
  obtain ⟨δ,hδ,hU⟩ := (hG.image_of_continuousOn hF).exists_thickening_subset_open
    (matrix_rank_ge_open r) hSub
  refine ⟨δ,hδ,fun x hx A hNorm => hU ?_⟩
  exact Metric.mem_thickening_iff.2 ⟨F x,⟨x,hx,rfl⟩,by simpa only [dist_eq_norm] using hNorm⟩

/-- Linear independence of finitely many continuous row coefficients is open. -/
lemma basis_parameters_open {l q : ℕ} (b : Fin q → Row l → Row d) (hb : ∀ j, Continuous (b j)) :
    IsOpen {t : Row l | LinearIndependent ℝ (fun j => b j t)} := by
  let A (t : Row l) : Matrix (Fin d) (Fin q) ℝ := Matrix.of fun i j => b j t i
  have hA : Continuous A := continuous_pi fun i => continuous_pi fun j => (continuous_apply i).comp (hb j)
  let F (t : Row l) := (A t)ᵀ * A t
  have hF : Continuous F := hA.matrix_transpose.matrix_mul hA
  have he : {t : Row l | LinearIndependent ℝ (fun j => b j t)} =
      F ⁻¹' {M : Matrix (Fin q) (Fin q) ℝ | q ≤ M.rank} := by
    ext t
    change LinearIndependent ℝ (fun j => b j t) ↔ q ≤ ((A t)ᵀ * A t).rank
    rw [← Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.rank_conjTranspose_mul_self,
      Matrix.rank_eq_finrank_span_cols, linearIndependent_iff_card_le_finrank_span]
    simp only [Set.finrank,Fintype.card_fin]
    rfl
  rw [he]
  exact (matrix_rank_ge_open q).preimage hF

/-- A continuously lifted basis stays independent uniformly near its compact set of centres. -/
lemma compact_basis_parameter_tolerance {α : Type*} [TopologicalSpace α] {G : Set α}
    {l q : ℕ} {θ : α → Row l} (hG : IsCompact G) (hθ : ContinuousOn θ G)
    (b : Fin q → Row l → Row d) (hb : ∀ j, Continuous (b j))
    (h : ∀ a ∈ G, LinearIndependent ℝ (fun j => b j (θ a))) :
    ∃ δ > (0 : ℝ), ∀ a ∈ G, ∀ t, ‖t - θ a‖ < δ → LinearIndependent ℝ (fun j => b j t) := by
  have hsub : θ '' G ⊆ {t : Row l | LinearIndependent ℝ (fun j => b j t)} := by
    rintro _ ⟨a,ha,rfl⟩
    exact h a ha
  obtain ⟨δ,hδ,hU⟩ := (hG.image_of_continuousOn hθ).exists_thickening_subset_open
    (basis_parameters_open b hb) hsub
  refine ⟨δ,hδ,fun a ha t ht => hU ?_⟩
  exact Metric.mem_thickening_iff.2 ⟨θ a,⟨a,ha,rfl⟩,by simpa only [dist_eq_norm] using ht⟩

end TensorEngine.BorelFeedback.VarDim
