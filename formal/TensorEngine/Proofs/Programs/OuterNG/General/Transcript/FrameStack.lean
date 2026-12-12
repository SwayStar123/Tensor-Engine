import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameCalculus
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameAlgebra

/-! Isometric insertion of new register and MatMul slots into row coordinates. -/

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterRate

abbrev RowE (n k : ℕ) := EuclideanSpace ℝ (Fin n × Fin (k+k))
abbrev VecE (n : ℕ) := EuclideanSpace ℝ (Fin n)

private def stackRows {n k : ℕ} (z : RowE n k × VecE n × VecE n) : Rows n ((k+1)+(k+1)) :=
  fun i => Fin.append (Fin.snoc (fun j => z.1 (i,Fin.castAdd k j)) (z.2.1 i))
    (Fin.snoc (fun j => z.1 (i,Fin.natAdd k j)) (z.2.2 i))

private def stackLinear (n k : ℕ) : (RowE n k × VecE n × VecE n) →ₗ[ℝ] RowE n (k+1) where
  toFun z := euclideanRows (stackRows z)
  map_add' z w := by
    ext ⟨i,j⟩
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · refine Fin.lastCases ?_ (fun j => ?_) j <;>
        simp [euclideanRows,stackRows,Fin.append_left,Fin.append_right]
    · refine Fin.lastCases ?_ (fun j => ?_) j <;>
        simp only [euclideanRows,WithLp.ofLp_add,WithLp.ofLp_toLp,Pi.add_apply,stackRows,
          Fin.append_right,Fin.snoc_last,Fin.snoc_castSucc]
        <;> rfl
  map_smul' b z := by
    ext ⟨i,j⟩
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · refine Fin.lastCases ?_ (fun j => ?_) j <;>
        simp [euclideanRows,stackRows,Fin.append_left,Fin.append_right]
    · refine Fin.lastCases ?_ (fun j => ?_) j <;>
        simp only [euclideanRows,WithLp.ofLp_smul,WithLp.ofLp_toLp,Pi.smul_apply,stackRows,
          Fin.append_right,Fin.snoc_last,Fin.snoc_castSucc,RingHom.id_apply]
        <;> rfl

/-- Insert the new register and G-variable slots into the two halves. -/
def stack (n k : ℕ) : (RowE n k × VecE n × VecE n) →L[ℝ] RowE n (k+1) :=
  (stackLinear n k).toContinuousLinearMap

lemma stack_apply {n k : ℕ} (X : Rows n (k+k)) (g r : Fin n → ℝ) :
    stack n k (euclideanRows X,WithLp.toLp 2 g,WithLp.toLp 2 r) =
      euclideanRows (fun i =>
        Fin.append (Fin.snoc (fun j => X i (Fin.castAdd k j)) (g i))
          (Fin.snoc (fun j => X i (Fin.natAdd k j)) (r i))) := rfl

lemma norm_stack_sq {n k : ℕ} (z : RowE n k × VecE n × VecE n) :
    ‖stack n k z‖^2 = ‖z.1‖^2 + ‖z.2.1‖^2 + ‖z.2.2‖^2 := by
  simp only [EuclideanSpace.norm_sq_eq,Fintype.sum_prod_type,Real.norm_eq_abs,sq_abs]
  have he (i : Fin n) : (∑ j : Fin ((k+1)+(k+1)), (stack n k z (i,j))^2) =
      (∑ j : Fin (k+k), z.1 (i,j)^2) + (z.2.1 i)^2 + (z.2.2 i)^2 := by
    change (∑ j : Fin ((k+1)+(k+1)), (stackRows z i j)^2) = _
    simp only [stackRows, Fin.sum_univ_add, Fin.append_left, Fin.append_right, Fin.sum_univ_castSucc,
      Fin.snoc_castSucc, Fin.snoc_last]
    ring
  simp_rw [he,Finset.sum_add_distrib]

def stackOld (n k : ℕ) : RowE n k →L[ℝ] RowE n (k+1) :=
  (stack n k).comp (ContinuousLinearMap.inl ℝ _ _)

def stackG (n k : ℕ) : VecE n →L[ℝ] RowE n (k+1) :=
  (stack n k).comp ((ContinuousLinearMap.inr ℝ _ _).comp (ContinuousLinearMap.inl ℝ _ _))

def stackR (n k : ℕ) : VecE n →L[ℝ] RowE n (k+1) :=
  (stack n k).comp ((ContinuousLinearMap.inr ℝ _ _).comp (ContinuousLinearMap.inr ℝ _ _))

lemma norm_stackOld (n k : ℕ) : ‖stackOld n k‖ ≤ 1 := by
  refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun X => ?_
  change ‖stack n k (X,0,0)‖ ≤ 1*‖X‖
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).1
  simp [norm_stack_sq]

lemma norm_stackG (n k : ℕ) : ‖stackG n k‖ ≤ 1 := by
  refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun g => ?_
  change ‖stack n k (0,g,0)‖ ≤ 1*‖g‖
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).1
  simp [norm_stack_sq]

lemma norm_stackR (n k : ℕ) : ‖stackR n k‖ ≤ 1 := by
  refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun r => ?_
  change ‖stack n k (0,0,r)‖ ≤ 1*‖r‖
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).1
  simp [norm_stack_sq]

lemma stack_eq_sum {n k : ℕ} (X : RowE n k) (g r : VecE n) :
    stack n k (X,g,r) = stackOld n k X + stackG n k g + stackR n k r := by
  rw [show (X,g,r) = (X,0,0)+(0,g,0)+(0,0,r) by simp, map_add,map_add]
  rfl

end TensorEngine.Programs.OuterNG.Transcript
