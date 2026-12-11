-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.AdaptiveMatrixReuse
import TensorEngine.Proofs.VardimRate.BetaStar.TaggedExecution
import TensorEngine.Proofs.VardimRate.BetaStar.QueryProjector

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

open Gaussian.AdaptiveQueries

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- P445's rectangular blocks are diagonal subblocks of one standard tagged matrix. -/
abbrev TaggedMatrix := Matrix (P.TagCoord n) (P.TagCoord n) ℝ

/-- Pull back the tagged matrix to the shipped array of raw weights. -/
def taggedWeights (A : P.TaggedMatrix n) (i : WIdx P.spec n) : ℝ :=
  A (P.taggedEntry n i).1 (P.taggedEntry n i).2

theorem taggedWeights_law :
    MeasurePreserving (P.taggedWeights n) (matrixLaw (P.TagCoord n) (P.TagCoord n)) (law P.spec n) := by
  let F := (ofFlat (M := P.TagCoord n) (N := P.TagCoord n))
  have hF : Measurable F := measurable_ofFlat
  have hM : Measurable (P.taggedWeights n) :=
    Measurable.of_eval fun j => (measurable_pi_apply _).comp (measurable_pi_apply _)
  refine ⟨hM,?_⟩
  unfold matrixLaw
  rw [Measure.map_map hM hF]
  exact (P.taggedWeightLaw n).map_eq

abbrev BlockWidth := matrixWidth (P.TagCoord n) (P.TagCoord n)

/-- Decode the actual output half of an abstract tagged transcript. -/
def readTaggedTranscript {k : ℕ} (s : Fin (k*P.BlockWidth n) → ℝ)
    (i : Fin k) : Vec (Coord n) × Vec (Coord n) :=
  let m := P.spec.mat i
  let b (j : Coord n) := if P.spec.tr i then Sum.inr (m,j) else Sum.inl (m,j)
  (embed n (P.spec.outputClass i) (fun j =>
    factor P.spec n m * s (finProdFinEquiv (i,(Fintype.equivFin _) (b ⟨P.spec.outputClass i,j⟩)))),0)

theorem readTaggedTranscript_measurable (k : ℕ) : Measurable (P.readTaggedTranscript n (k := k)) := by
  refine Measurable.of_eval fun i => ((WithLp.measurable_toLp 2 _).comp ?_).prodMk measurable_const
  -- A coordinate of an output is either a fixed transcript coordinate or an exact zero.
  refine Measurable.of_eval fun j => ?_
  split
  · exact (measurable_pi_apply _).const_mul _
  · exact measurable_const

/-- Build the Borel read direction from the actual earlier output rows in either orientation. -/
def taggedDirection (k : ℕ) (q : Fin (k*P.BlockWidth n) → ℝ) : P.TagCoord n → ℝ :=
  if k < P.T then
    P.tagVector n (P.spec.mat k) (P.transcriptInput n (P.readTaggedTranscript n q)).ofLp
  else 0

theorem taggedDirection_measurable (p q : ℕ) (hp : P.Valid p q) (k : ℕ) :
    Measurable (P.taggedDirection n k) := by
  unfold taggedDirection
  by_cases hk : k < P.T
  · simp only [if_pos hk]
    exact (P.tagVector_measurable n _).comp ((WithLp.measurable_ofLp 2 _).comp
      ((P.transcriptInput_measurable n p q hp hk).comp (P.readTaggedTranscript_measurable n k)))
  · simp only [if_neg hk]
    exact measurable_const

/-- The existing adaptive matrix query accepts the program's deterministic slot orientations. -/
def taggedQueries (p q : ℕ) (hp : P.Valid p q) : MatrixQueries (P.TagCoord n) (P.TagCoord n) Unit where
  forward k _ := P.spec.tr k = false
  measurable_forward k := by
    by_cases h : P.spec.tr k = false <;> simp [h]
  rightInput k z := P.taggedDirection n k z.2
  leftInput k z := P.taggedDirection n k z.2
  measurable_rightInput k := (P.taggedDirection_measurable n p q hp k).comp measurable_snd
  measurable_leftInput k := (P.taggedDirection_measurable n p q hp k).comp measurable_snd

theorem matrix_transcript_past (Q : MatrixQueries (P.TagCoord n) (P.TagCoord n) Unit)
    {k : ℕ} (W : P.TaggedMatrix n) (i : Fin k) :
    MatrixQueries.past (Q.transcript () k W) i = Q.transcript () i.val W := by
  unfold MatrixQueries.past MatrixQueries.transcript
  exact observe_prefix (X := Unit) _ () (fun j : P.TagCoord n × P.TagCoord n => W j.1 j.2)
    (Nat.mul_le_mul_right _ i.isLt.le)

/-- Decoding the augmented matrix tape recovers the shipped outputs, with dummy noise. -/
theorem tagged_transcript_outputs (p q : ℕ) (hp : P.Valid p q) (A : P.TaggedMatrix n)
    (k : ℕ) (hk : k ≤ P.T) :
    P.readTaggedTranscript n ((P.taggedQueries n p q hp).transcript () k A) =
      P.observations n (P.taggedWeights n A) (fun _ => 0) k := by
  let Q := P.taggedQueries n p q hp
  let W := P.taggedWeights n A
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    funext i
    have hi : i.val < P.T := i.isLt.trans_le hk
    have hDir : P.taggedDirection n i.val (MatrixQueries.past (Q.transcript () k A) i) =
        P.tagVector n (P.spec.mat i) (P.inputs n W i).ofLp := by
      rw [P.matrix_transcript_past,taggedDirection,if_pos hi,ih i.val i.isLt (i.isLt.le.trans hk),
        P.transcriptInput_observations]
    have hmat (j : Coord n) :
        (Q.transcript () k A) (finProdFinEquiv (i,(Fintype.equivFin _) (if P.spec.tr i then
          Sum.inr (P.spec.mat i,j) else Sum.inl (P.spec.mat i,j)))) =
        (if P.spec.tr i then A.transpose.mulVec (P.tagVector n (P.spec.mat i) (P.inputs n W i).ofLp)
           else A.mulVec (P.tagVector n (P.spec.mat i) (P.inputs n W i).ofLp)) (P.spec.mat i,j) := by
      let o := ((), MatrixQueries.past (Q.transcript () k A) i)
      have hf : Q.forward i o ↔ P.spec.tr i = false := Iff.rfl
      have hr : Q.rightInput i o = P.tagVector n (P.spec.mat i) (P.inputs n W i).ofLp := hDir
      have hl : Q.leftInput i o = P.tagVector n (P.spec.mat i) (P.inputs n W i).ofLp := hDir
      cases ht : P.spec.tr i
      · have h := Q.transcript_apply () k A i (.inl (P.spec.mat i,j))
        change _ = (A.mulVec (Q.u i o)) (P.spec.mat i,j) at h
        simpa only [ht,if_false,Bool.false_eq_true,MatrixQueries.u,hf,hr,if_true] using h
      · have h := Q.transcript_apply () k A i (.inr (P.spec.mat i,j))
        change _ = (A.transpose.mulVec (Q.v i o)) (P.spec.mat i,j) at h
        simpa only [ht,if_true,MatrixQueries.v,hf,hl,if_false,Bool.true_eq_false] using h
    let u := P.tagVector n (P.spec.mat i) (P.inputs n W i).ofLp
    let y := if P.spec.tr i then A.transpose.mulVec u else A.mulVec u
    have he (j : Fin (n (P.spec.outputClass i))) :
        (Q.transcript () k A) (finProdFinEquiv (i, (Fintype.equivFin _)
          (if P.spec.tr i then Sum.inr (P.spec.mat i,⟨P.spec.outputClass i,j⟩)
            else Sum.inl (P.spec.mat i,⟨P.spec.outputClass i,j⟩)))) =
        y (P.spec.mat i,⟨P.spec.outputClass i,j⟩) := hmat _
    have hh : (P.readTaggedTranscript n (Q.transcript () k A) i).1 = P.outputs n W i := by
      calc
        _ = embed n (P.spec.outputClass i) (fun j => factor P.spec n (P.spec.mat i) *
          y (P.spec.mat i,⟨P.spec.outputClass i,j⟩)) := by
          unfold readTaggedTranscript
          dsimp only
          apply congrArg (embed n (P.spec.outputClass i))
          exact funext fun j => congrArg (factor P.spec n (P.spec.mat i) * ·) (he j)
        _ = _ := (P.taggedOutput_eq n A i).symm
    exact Prod.ext hh rfl

end TensorEngine.VardimReal.BetaStar.Program
