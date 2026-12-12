import TensorEngine.Proofs.VardimRate.BetaStar.AdaptiveTaggedProjection
import TensorEngine.Proofs.VardimRate.BetaStar.ProgramSupport

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- The square ambient block at one matrix tag. -/
def diagonalBlock (Z : P.TaggedMatrix n) (m : Fin P.spec.M) : Matrix (Coord n) (Coord n) ℝ :=
  Matrix.of fun i j => Z (m,i) (m,j)

private def maskDiag (c : C) : Matrix (Coord n) (Coord n) ℝ :=
  Matrix.diagonal (fun i => if i.1=c then 1 else 0)

private theorem weights_eq_maskBlock (Z : P.TaggedMatrix n) (m : Fin P.spec.M) :
    P.weights n (P.taggedWeights n Z) m =
      factor P.spec n m • (maskDiag n (P.spec.target m)*P.diagonalBlock n Z m*
        maskDiag n (P.spec.source m)) := by
  ext i j
  rw [Matrix.smul_apply]
  unfold maskDiag
  rw [Matrix.mul_diagonal,Matrix.diagonal_mul]
  rcases i with ⟨ci,i⟩
  rcases j with ⟨cj,j⟩
  by_cases hi : ci = P.spec.target m <;> by_cases hj : cj = P.spec.source m
  · subst ci cj
    simp [weights,taggedWeights,taggedEntry,maskDiag,diagonalBlock,Matrix.smul_apply,smul_eq_mul]
  · simp [weights,maskDiag,hi,hj]
  · simp [weights,maskDiag,hi]
  · simp [weights,maskDiag,hi]

private theorem tagged_left_block (W : WIdx P.spec n → ℝ) (b : Bool) (k : ℕ)
    (Z : P.TaggedMatrix n) (m : Fin P.spec.M) :
    P.diagonalBlock n ((1-P.taggedProjector n W b k)*Z) m =
      (1-(P.queries n).orientedProjector (P.inputs n W) m b k)*P.diagonalBlock n Z m := by
  ext i j
  rw [Matrix.sub_mul,Matrix.one_mul,Matrix.sub_mul,Matrix.one_mul]
  simp only [diagonalBlock,Matrix.of_apply,Matrix.sub_apply,sub_right_inj,Matrix.mul_apply,
    Fintype.sum_prod_type]
  rw [sum_eq_single m]
  · simp only [taggedProjector,Matrix.of_apply,if_pos rfl,if_true]
  · intro m' _ hm
    simp [taggedProjector,Ne.symm hm]
  · simp

private theorem tagged_right_block (W : WIdx P.spec n → ℝ) (b : Bool) (k : ℕ)
    (Z : P.TaggedMatrix n) (m : Fin P.spec.M) :
    P.diagonalBlock n (Z*(1-P.taggedProjector n W b k)) m =
      P.diagonalBlock n Z m*(1-(P.queries n).orientedProjector (P.inputs n W) m b k) := by
  ext i j
  rw [Matrix.mul_sub,Matrix.mul_one,Matrix.mul_sub,Matrix.mul_one]
  simp only [diagonalBlock,Matrix.of_apply,Matrix.sub_apply,sub_right_inj,Matrix.mul_apply,
    Fintype.sum_prod_type]
  rw [sum_eq_single m]
  · simp only [taggedProjector,Matrix.of_apply,if_pos rfl,if_true]
  · intro m' _ hm
    simp [taggedProjector,hm]
  · simp

private theorem oriented_mask (W : WIdx P.spec n → ℝ) (m : Fin P.spec.M) (b : Bool) (k : ℕ) :
    let c := if b then P.spec.target m else P.spec.source m
    let A := (P.queries n).orientedProjector (P.inputs n W) m b k
    maskDiag n c*A = A ∧ A*maskDiag n c = A := by
  let c := if b then P.spec.target m else P.spec.source m
  let Q := P.queries n
  let A := Q.orientedProjector (P.inputs n W) m b k
  have hc (s : ℕ) (hs : s ∈ Q.orientedHistory m b k) : P.spec.inputClass s = c := by
    obtain ⟨hm,ht⟩ := (mem_filter.mp hs).2
    change P.spec.mat s = m at hm
    change P.spec.tr s = b at ht
    simp only [Spec.inputClass,hm,ht,c]
  have hEntry {i j : Coord n} (hi : i.1 ≠ c ∨ j.1 ≠ c) : A i j = 0 := by
    simp only [A,Queries.orientedProjector,Matrix.sum_apply]
    refine sum_eq_zero fun s hs => ?_
    simp only [Matrix.of_apply]
    rcases hi with hi|hj
    · rw [P.unit_supported n W s i (by rwa [hc s hs]),zero_mul]
    · rw [P.unit_supported n W s j (by rwa [hc s hs]),mul_zero]
  change maskDiag n c*A=A ∧ A*maskDiag n c=A
  constructor <;> ext i j
  · unfold maskDiag
    rw [Matrix.diagonal_mul]
    by_cases hi : i.1=c
    · simp [maskDiag,hi]
    · simp [maskDiag,hi,hEntry (Or.inl hi)]
  · unfold maskDiag
    rw [Matrix.mul_diagonal]
    by_cases hj : j.1=c
    · simp [maskDiag,hj]
    · simp [maskDiag,hj,hEntry (Or.inr hj)]

/-- A tagged two-sided residual restricts exactly to the scaled, padded original residual. -/
theorem tagged_sandwich_restrict (W : WIdx P.spec n → ℝ) (k : ℕ) (Z : P.TaggedMatrix n) :
    let L := 1-P.taggedProjector n W true k
    let R := 1-P.taggedProjector n W false k
    ∀ m, P.weights n (P.taggedWeights n (L*Z*R)) m =
      (P.queries n).residual (P.inputs n W) k m (P.weights n (P.taggedWeights n Z) m) := by
  let Q := P.queries n
  let h := P.inputs n W
  dsimp only
  intro m
  let U := Q.orientedProjector h m false k
  let V := Q.orientedProjector h m true k
  let M := maskDiag n (P.spec.target m)
  let N := maskDiag n (P.spec.source m)
  have hMV : M * V = V := (P.oriented_mask n W m true k).1
  have hVM : V * M = V := (P.oriented_mask n W m true k).2
  have hNU : N * U = U := (P.oriented_mask n W m false k).1
  have hUN : U * N = U := (P.oriented_mask n W m false k).2
  have hL : M*(1-V) = (1-V)*M := by
    rw [Matrix.mul_sub,Matrix.mul_one,Matrix.sub_mul,Matrix.one_mul,hMV,hVM]
  have hR : (1-U)*N = N*(1-U) := by
    rw [Matrix.sub_mul,Matrix.one_mul,Matrix.mul_sub,Matrix.mul_one,hNU,hUN]
  change P.weights n (P.taggedWeights n ((1-P.taggedProjector n W true k)*Z*
    (1-P.taggedProjector n W false k))) m =
    (1-V)*P.weights n (P.taggedWeights n Z) m*(1-U)
  rw [P.weights_eq_maskBlock n,P.weights_eq_maskBlock n,P.tagged_right_block n,
    P.tagged_left_block n, Matrix.mul_smul,Matrix.smul_mul]
  change factor P.spec n m • (M*((1-V)*P.diagonalBlock n Z m*(1-U))*N) =
    factor P.spec n m • ((1-V)*(M*P.diagonalBlock n Z m*N)*(1-U))
  congr 1
  calc
    _ = (M*(1-V))*P.diagonalBlock n Z m*((1-U)*N) := by noncomm_ring
    _ = _ := by
      rw [hL,hR]
      noncomm_ring

end TensorEngine.VardimReal.BetaStar.Program
