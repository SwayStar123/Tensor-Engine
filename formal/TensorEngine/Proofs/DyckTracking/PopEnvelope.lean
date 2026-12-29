/- The completed hat maps range over a compact subset of the general linear group
   as soon as the earlier positive pivots and input moments have uniform bounds. -/
import Mathlib.Analysis.Matrix.Normed
import TensorEngine.Proofs.DyckTracking.PopGaussian
import TensorEngine.Proofs.DyckTracking.PopProjection
import TensorEngine.Proofs.DyckTracking.Coef

open MeasureTheory Finset Real Metric
open scoped Matrix Matrix.Norms.Elementwise

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {n : PosProfile C} {N : ι → PosProfile C}

private lemma mat_action_bound (a : Matrix (Fin k) (Fin k) ℝ) (x : Row k) :
    ‖a *ᵥ x‖ ≤ k * ‖a‖ * ‖x‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun j => ?_
  rw [Real.norm_eq_abs]
  exact CameronMartin.abs_dot_le (c := a j) ((sum_le_sum
    (fun i (_ : i ∈ univ) => (show |a j i| ≤ ‖a‖ from a.norm_entry_le_entrywise_sup_norm))).trans_eq
      (by simp)) x

private lemma matrix_bounds {A : ι → Matrix (Fin k) (Fin k) ℝ} {D δ : ℝ} (hd : 0 < δ)
    (hu : ∀ i, ‖A i‖ ≤ D) (hl : ∀ i, δ ≤ |(A i).det|) :
    ∃ B : ℝ, 0 < B ∧ ∀ i, (∀ x, ‖A i *ᵥ x‖ ≤ B * ‖x‖) ∧ (∀ x, ‖(A i)⁻¹ *ᵥ x‖ ≤ B * ‖x‖) ∧
      (B⁻¹ ≤ |(A i).det|⁻¹) ∧ |(A i).det|⁻¹ ≤ B := by
  let S := closedBall (0 : Matrix (Fin k) (Fin k) ℝ) D ∩ {a | δ ≤ |a.det|}
  have hS : IsCompact S := (isCompact_closedBall _ _).inter_right
    (isClosed_le continuous_const continuous_id.matrix_det.abs)
  have he (i) : A i ∈ S := ⟨by simpa using hu i, hl i⟩
  have hc : ContinuousOn Inv.inv S := fun a ha =>
    (continuousAt_matrix_inv a (NormedRing.inverse_continuousAt
      (Units.mk0 _ (abs_pos.mp (hd.trans_le ha.2))))).continuousWithinAt
  obtain ⟨J, hJ⟩ := hS.exists_bound_of_continuousOn hc
  obtain ⟨T, hT⟩ := hS.exists_bound_of_continuousOn continuous_id.matrix_det.continuousOn
  let B := max δ⁻¹ (max T (max ((k : ℝ)*D) ((k : ℝ)*J)))
  refine ⟨B, lt_max_of_lt_left (by positivity), fun i => ?_⟩
  have h1 : (k : ℝ)*D ≤ B := by grind
  have h2 : (k : ℝ)*J ≤ B := by grind
  have h3 : T ≤ B := by grind
  have h4 : δ⁻¹ ≤ B := le_max_left _ _
  refine ⟨fun x => (mat_action_bound _ x).trans (mul_le_mul_of_nonneg_right
    ((mul_le_mul_of_nonneg_left (hu i) (Nat.cast_nonneg k)).trans h1) (norm_nonneg _)),
    fun x => (mat_action_bound _ x).trans (mul_le_mul_of_nonneg_right
      ((mul_le_mul_of_nonneg_left (hJ _ (he i)) (Nat.cast_nonneg k)).trans h2) (norm_nonneg _)),
    inv_anti₀ (hd.trans_le (hl i)) ((hT _ (he i)).trans h3), (inv_anti₀ hd (hl i)).trans h4⟩

/-- Uniform input and pivot estimates strictly before k. -/
def Levels (U : Usage C M 0) (N : ι → PosProfile C) (k : ℕ) : Prop :=
  ∃ D δ : ℝ, 0 < D ∧ 0 < δ ∧ ∀ i, ∀ j < k, gramAt U (N i) j j j ≤ D ∧
    (0 < pivot U (N i) j → δ ≤ pivot U (N i) j)

omit [Fintype C] [Nonempty C] in
lemma Levels.zero : Levels U N 0 := ⟨1, 1, one_pos, one_pos, fun _ _ hj => absurd hj (Nat.not_lt_zero _)⟩

omit [Fintype C] [Nonempty C] in
lemma Levels.extend (hs : Levels U N k) {E η : ℝ} (hn : 0 < η)
    (hu : ∀ i, gramAt U (N i) k k k ≤ E)
    (hl : ∀ i, 0 < pivot U (N i) k → η ≤ pivot U (N i) k) : Levels U N (k + 1) := by
  obtain ⟨D, δ, hd, hδ, h⟩ := hs
  refine ⟨max D E, min δ η, lt_max_of_lt_left hd, lt_min hδ hn, fun i j hj => ?_⟩
  rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
  · exact ⟨(h i j hj).1.trans (le_max_left _ _), fun hp => (min_le_left _ _).trans ((h i j hj).2 hp)⟩
  · exact ⟨(hu i).trans (le_max_right _ _), fun hp => (min_le_right _ _).trans (hl i hp)⟩

variable (h : FreeReusable U K)
include h

lemma lift_inv (hk : k ≤ K) (n : PosProfile C) (x : Row k) :
    (liftEquiv h hk n).symm x = (complete U n k)⁻¹ *ᵥ x := by
  apply (liftEquiv h hk n).injective
  rw [ContinuousLinearEquiv.apply_symm_apply]
  change x = complete U n k *ᵥ ((complete U n k)⁻¹ *ᵥ x)
  rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ (complete_det h hk n), Matrix.one_mulVec]

lemma Levels.envelope (hk : k ≤ K) (hs : Levels U N k) :
    ∃ A, Envelope (fun i => liftEquiv h hk (N i)) A := by
  obtain ⟨D, δ, hd, hδ, hl⟩ := hs
  have h1 (i) : ‖complete U (N i) k‖ ≤ (1 + D)+1 := by
    refine (Matrix.norm_le_iff (by positivity)).mpr fun j t => ?_
    have hj := j.isLt.trans_le hk
    have hu : |hatMat U (N i) k j t| ≤ 1 + D := by
      refine (abs_le_one_add_of_sq_le ?_)
      change cholAt U (N i) k j t ^ 2 ≤ _
      rw [cholAt_eq_stage h hk hj j.isLt.le t]
      exact (cholRec_sq_le_popGram h hj le_rfl).trans (hl i j j.isLt).1
    rw [Real.norm_eq_abs, complete, Matrix.add_apply, Matrix.diagonal_apply]
    exact (abs_add_le _ _).trans (add_le_add hu (by split_ifs <;> simp))
  have h2 (i) : (min (√δ) 1)^k ≤ |(complete U (N i) k).det| := by
    rw [Matrix.det_of_isLowerTriangular _ (complete_lower _ _ _), Finset.abs_prod]
    refine le_trans (le_of_eq (show (min (√δ) 1)^k = ∏ _j : Fin k, min (√δ) 1 by simp))
      (prod_le_prod₀ (fun _ _ => by positivity) fun j _ => ?_)
    rw [complete, Matrix.add_apply, Matrix.diagonal_apply_eq]
    have hsq : hatMat U (N i) k j j ^ 2 = pivot U (N i) j := cholAt_diag_sq h hk j.isLt
    split
    · rename_i hz
      rw [sq_eq_zero_iff.mp (hsq.trans hz), zero_add, abs_one]
      exact min_le_right _ _
    · rename_i hn
      rw [add_zero]
      refine (min_le_left _ _).trans ?_
      have ht := sqrt_le_sqrt ((hl i j j.isLt).2 ((pivot_nn _ _ _).lt_of_ne (Ne.symm hn)))
      rwa [← hsq, sqrt_sq_eq_abs] at ht
  obtain ⟨A, hA, hb⟩ := matrix_bounds (by positivity) h1 h2
  refine ⟨A, hA, fun i => (hb i).1, fun i x => ?_, fun i => ?_⟩
  · rw [lift_inv]
    exact (hb i).2.1 _
  · have he : jac (liftEquiv h hk (N i)) = |(complete U (N i) k).det|⁻¹ := by
      change |(LinearMap.det (Matrix.toLin' (complete U (N i) k)))⁻¹| = _
      rw [LinearMap.det_toLin', abs_inv]
    rw [he]
    exact (hb i).2.2

end TensorEngine.DyckTracking.AllRoots
