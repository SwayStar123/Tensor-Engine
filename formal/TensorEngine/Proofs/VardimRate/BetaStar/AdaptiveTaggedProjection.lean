-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.AdaptiveTaggedProgram
import TensorEngine.Proofs.VardimRate.BetaStar.ProgramSupport

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

open Gaussian.AdaptiveQueries

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- The tagged projector is diagonal in the original matrix tags. -/
def taggedProjector (W : WIdx P.spec n → ℝ) (b : Bool) (k : ℕ) : P.TaggedMatrix n :=
  Matrix.of fun i j => if i.1=j.1 then
    (P.queries n).orientedProjector (P.inputs n W) i.1 b k i.2 j.2 else 0

theorem taggedProjector_block (W : WIdx P.spec n → ℝ) (b : Bool) (k : ℕ)
    (v : P.TagCoord n → ℝ) (m : Fin P.spec.M) :
    (fun i => (P.taggedProjector n W b k).mulVec v (m,i)) =
      ((P.queries n).orientedProjector (P.inputs n W) m b k).mulVec (fun i => v (m,i)) := by
  funext i
  rw [Matrix.mulVec_apply_eq_sum,Matrix.mulVec_apply_eq_sum,Fintype.sum_prod_type,sum_eq_single m]
  · simp only [taggedProjector,Matrix.of_apply,if_pos rfl,if_true]
  · intro m' _ hm'
    simp [taggedProjector,hm',Ne.symm hm']
  · simp

/-- The padded projector matches the span projector returned by the shared adaptive Gaussian theorem. -/
theorem tagged_projector_match (p q : ℕ) (hp : P.Valid p q) (A : P.TaggedMatrix n) {k : ℕ} (hk : k ≤ P.T) (b : Bool) :
    let Q := P.taggedQueries n p q hp
    let s := Q.transcript () k A
    (if b then Q.outputProjection () s else Q.inputProjection () s) =
      P.taggedProjector n (P.taggedWeights n A) b k := by
  let Q := P.taggedQueries n p q hp
  let s := Q.transcript () k A
  let W := P.taggedWeights n A
  let P₀ := if b then Q.outputProjection () s else Q.inputProjection () s
  let P₁ := P.taggedProjector n W b k
  let h := P.inputs n W
  let B (i : Fin k) := if P.spec.tr i = b then P.tagVector n (P.spec.mat i) (h i).ofLp else 0
  have hA (i : Fin k) : P.taggedDirection n i.val (MatrixQueries.past s i) =
      P.tagVector n (P.spec.mat i) (h i).ofLp := by
    have hk' : i.val ≤ P.T := i.isLt.le.trans hk
    unfold s
    rw [P.matrix_transcript_past n Q A i,taggedDirection,if_pos (i.isLt.trans_le hk),
      P.tagged_transcript_outputs n p q hp A i.val hk',P.transcriptInput_observations]
  have hP₀ : ProjectsOnto P₀ B := by
    have hB : (fun i : Fin k => if b then Q.v i ((),MatrixQueries.past s i) else
        Q.u i ((),MatrixQueries.past s i)) = B := by
      funext i
      cases b <;> cases ht : P.spec.tr i <;>
        simp [Q,taggedQueries,MatrixQueries.u,MatrixQueries.v,B,ht,hA]
    rw [← hB]
    cases b
    · exact Q.inputProjection_spec () s
    · exact Q.outputProjection_spec () s
  have hP₁sym : P₁.transpose = P₁ := by
    ext ⟨m,i⟩ ⟨m',j⟩
    by_cases hm : m=m'
    · subst m'
      have hSym := ((P.queries n).orientedProjector_spec h m b k).1
      simpa only [P₁,taggedProjector,Matrix.of_apply,if_pos rfl,if_true,Matrix.transpose_apply] using
        congrFun (congrFun hSym i) j
    · simp [P₁,taggedProjector,hm,Ne.symm hm]
  have hP₁Id : P₁*P₁ = P₁ := by
    apply Matrix.mulVec_injective
    funext v ⟨m,i⟩
    change ((P₁*P₁).mulVec v) (m,i) = _
    rw [← Matrix.mulVec_mulVec]
    change P₁.mulVec (P₁.mulVec v) (m,i) = P₁.mulVec v (m,i)
    have he (v : P.TagCoord n → ℝ) :
        (fun i => P₁.mulVec v (m,i)) =
          ((P.queries n).orientedProjector h m b k).mulVec (fun i => v (m,i)) :=
      P.taggedProjector_block n W b k v m
    let T := (P.queries n).orientedProjector h m b k
    have hId : T*T=T := ((P.queries n).orientedProjector_spec h m b k).2.1
    have hcomp : T.mulVec (T.mulVec (fun j => v (m,j))) = T.mulVec (fun j => v (m,j)) := by
      rw [Matrix.mulVec_mulVec,hId]
    have hh := congrFun (he (P₁.mulVec v)) i
    change P₁.mulVec (P₁.mulVec v) (m,i) = (T.mulVec (fun j => P₁.mulVec v (m,j))) i at hh
    have hev : (fun j => P₁.mulVec v (m,j)) = T.mulVec (fun j => v (m,j)) := he v
    rw [hev,hcomp] at hh
    exact hh.trans (congrFun (he v) i).symm
  have hDot (v : P.TagCoord n → ℝ) (i : Fin k) (hi : P.spec.tr i=b) :
      dotProduct (B i) v =
        ⟪h i,(WithLp.toLp 2 (fun j => v (P.spec.mat i,j)) : Vec (Coord n))⟫_ℝ := by
    unfold B
    rw [if_pos hi,dotProduct,Fintype.sum_prod_type,sum_eq_single (P.spec.mat i)]
    · simp only [tagVector,if_pos rfl,if_true,PiLp.inner_apply,WithLp.ofLp_toLp,RCLike.inner_apply,
        conj_trivial,mul_comm]
    · intro m _ hm
      simp [tagVector,hm]
    · simp
  have hKer (v : P.TagCoord n → ℝ) : P₁.mulVec v = 0 ↔ ∀ i, dotProduct (B i) v = 0 := by
    have hloc (m : Fin P.spec.M) :
        (fun j => P₁.mulVec v (m,j)) = 0 ↔
          ∀ i ∈ (P.queries n).orientedHistory m b k,
            ⟪h i,(WithLp.toLp 2 (fun j => v (m,j)) : Vec (Coord n))⟫_ℝ = 0 := by
      have hS := ((P.queries n).orientedProjector_spec h m b k).2.2
        (WithLp.toLp 2 fun j => v (m,j))
      rw [P.taggedProjector_block n W b k v m]
      have he : ((P.queries n).orientedProjector h m b k).mulVec (fun j => v (m,j)) = 0 ↔
          Queries.mv ((P.queries n).orientedProjector h m b k)
            (WithLp.toLp 2 (fun j => v (m,j))) = 0 := by
        constructor
        · intro hh
          change WithLp.toLp 2 (((P.queries n).orientedProjector h m b k).mulVec _) = 0
          rw [hh,WithLp.toLp_zero]
        · intro hh
          exact congrArg WithLp.ofLp hh
      exact he.trans hS
    have hSwap : P₁.mulVec v = 0 ↔ ∀ m : Fin P.spec.M, (fun j => P₁.mulVec v (m,j)) = 0 := by
      constructor
      · intro h m
        rw [h]
        rfl
      · intro H
        funext ⟨m,j⟩
        exact congrFun (H m) j
    rw [hSwap]
    simp_rw [hloc]
    constructor
    · intro hv i
      by_cases hi : P.spec.tr i=b
      · rw [hDot v i hi]
        exact hv (P.spec.mat i) i (mem_filter.mpr ⟨mem_range.mpr i.isLt,rfl,hi⟩)
      · simp [B,hi]
    · intro hv m i hi
      obtain ⟨hit,hm,hb⟩ := mem_filter.mp hi
      change P.spec.mat i = m at hm
      let j : Fin k := ⟨i,mem_range.mp hit⟩
      have hd := hDot v j hb
      change dotProduct (B j) v = ⟪h i,(WithLp.toLp 2 (fun l => v (P.spec.mat i,l)) : Vec (Coord n))⟫_ℝ at hd
      rw [hm] at hd
      exact hd.symm.trans (hv j)
  have hComp (D : P.TaggedMatrix n) (hD : D*D=D) (v : P.TagCoord n → ℝ) :
      D.mulVec ((1-D).mulVec v) = 0 := by
    rw [Matrix.mulVec_mulVec,Matrix.mul_sub,Matrix.mul_one,hD,sub_self,Matrix.zero_mulVec]
  have hfix₀ (v : P.TagCoord n → ℝ) :
      (1-P₀).mulVec ((1-P₁).mulVec v) = (1-P₁).mulVec v :=
    (complement_mulVec_eq_self _).2 ((hP₀.2.2 _).2 ((hKer _).1 (hComp P₁ hP₁Id v)))
  have hfix₁ (v : P.TagCoord n → ℝ) :
      (1-P₁).mulVec ((1-P₀).mulVec v) = (1-P₀).mulVec v :=
    (complement_mulVec_eq_self _).2 ((hKer _).2 ((hP₀.2.2 _).1 (hComp P₀ hP₀.2.1 v)))
  have he := eq_of_mutual_fix (P := 1-P₀) (Q := 1-P₁)
    (by rw [Matrix.transpose_sub,Matrix.transpose_one,hP₀.1])
    (by rw [Matrix.transpose_sub,Matrix.transpose_one,hP₁sym]) hfix₀ hfix₁
  exact sub_right_inj.mp he

end TensorEngine.VardimReal.BetaStar.Program
