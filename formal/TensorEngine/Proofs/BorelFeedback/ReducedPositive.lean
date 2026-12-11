-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Pivots
import TensorEngine.Proofs.BorelFeedback.ReducedAppendLaw
import Mathlib.MeasureTheory.Constructions.Pi

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

variable {M L k : ℕ} {P : Program M L}

private def posCastSucc (P : Program M L) {k : ℕ} (a : ↑(P.pos k)) : ↑(P.pos (k+1)) :=
  ⟨a.val.castSucc, Finset.mem_filter.2 ⟨mem_univ _, (Finset.mem_filter.1 a.property).2⟩⟩

private def posLast (hp : 0 < P.pivot k) : ↑(P.pos (k+1)) :=
  ⟨Fin.last k,Finset.mem_filter.2 ⟨mem_univ _,hp⟩⟩

private def posEarlier (i : ↑(P.pos (k+1))) (hi : i.val.val < k) : ↑(P.pos k) :=
  ⟨⟨i.val.val,hi⟩, Finset.mem_filter.2 ⟨mem_univ _, (Finset.mem_filter.1 i.property).2⟩⟩

private def posSuccIndex (P : Program M L) (k : ℕ) (hp : 0 < P.pivot k) :
    Fin (Fintype.card ↑(P.pos k) + 1) ≃ ↑(P.pos (k+1)) where
  toFun := Fin.lastCases (posLast hp) (fun i => posCastSucc P ((Fintype.equivFin ↑(P.pos k)).symm i))
  invFun i := if h : i.val.val < k then (Fintype.equivFin ↑(P.pos k) (posEarlier i h)).castSucc
    else Fin.last _
  left_inv i := by
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp [posLast]
    · simp [posCastSucc, posEarlier]
  right_inv i := by
    by_cases h : i.val.val < k
    · simp only [dif_pos h, Fin.lastCases_castSucc, Equiv.symm_apply_apply]
      rfl
    · simp only [dif_neg h, Fin.lastCases_last]
      apply Subtype.ext
      apply Fin.ext
      change k = i.val.val
      exact le_antisymm (Nat.le_of_not_gt h) (Nat.le_of_lt_succ i.val.isLt)

private def positiveReindex (P : Program M L) (k : ℕ) (hp : 0 < P.pivot k) :
    Fin (Fintype.card ↑(P.pos k) + 1) ≃ Fin (Fintype.card ↑(P.pos (k+1))) :=
  (posSuccIndex P k hp).trans (Fintype.equivFin ↑(P.pos (k+1)))

/-- Split a positive successor row into its earlier positive coordinates and the innovation. -/
def positiveSplit (P : Program M L) (k : ℕ) (hp : 0 < P.pivot k) :
    Row (Fintype.card ↑(P.pos (k+1))) ≃ᵐ Row (Fintype.card ↑(P.pos k)) × ℝ :=
  ((MeasurableEquiv.piCongrLeft (fun _ => ℝ) (positiveReindex P k hp).symm).trans
    (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last _))).trans MeasurableEquiv.prodComm

/-- The split only reindexes finite-dimensional Lebesgue measure and factors off the new coordinate. -/
lemma volume_preserving_positiveSplit (hp : 0 < P.pivot k) :
    MeasurePreserving (positiveSplit P k hp) := by
  let e := positiveReindex P k hp
  have hr := volume_measurePreserving_piCongrLeft (fun _ => ℝ) e.symm
  have hs := volume_preserving_piFinSuccAbove (fun _ : Fin (Fintype.card ↑(P.pos k)+1) => ℝ)
    (Fin.last _)
  exact Measure.measurePreserving_swap.comp (hs.comp hr)

private lemma positiveReindex_apply (P : Program M L) (k : ℕ) (hp : 0 < P.pivot k)
    (u : Row (Fintype.card ↑(P.pos (k+1)))) (j : Fin (Fintype.card ↑(P.pos k)+1)) :
    MeasurableEquiv.piCongrLeft (fun _ => ℝ) (positiveReindex P k hp).symm u j =
      u (positiveReindex P k hp j) := by
  simpa only [Equiv.symm_apply_apply] using
    (MeasurableEquiv.piCongrLeft_apply_apply (positiveReindex P k hp).symm (β := fun _ => ℝ)
      u (positiveReindex P k hp j))

/-- The split agrees with the operational row append, regardless of the positive-set enumeration. -/
lemma positiveSplit_pick (hp : 0 < P.pivot k) (u : Row (k+1)) :
    positiveSplit P k hp (pick (P.pos (k+1)) u) = (pick (P.pos k) (Fin.init u), u (Fin.last k)) := by
  apply Prod.ext
  · funext i
    change MeasurableEquiv.piCongrLeft (fun _ => ℝ) (positiveReindex P k hp).symm
      (pick (P.pos (k+1)) u) ((Fin.last _).succAbove i) = _
    rw [Fin.succAbove_last,positiveReindex_apply]
    simp [positiveReindex,posSuccIndex,posCastSucc,pick,Fin.init]
  · change MeasurableEquiv.piCongrLeft (fun _ => ℝ) (positiveReindex P k hp).symm
      (pick (P.pos (k+1)) u) (Fin.last _) = _
    rw [positiveReindex_apply]
    simp [positiveReindex,posSuccIndex,posLast,pick]

/-- Joining positive coordinates is a reindexing of the usual row append. -/
lemma positiveSplit_symm_apply (hp : 0 < P.pivot k)
    (u : Row (Fintype.card ↑(P.pos k))) (y : ℝ) :
    (positiveSplit P k hp).symm (u,y) = fun i =>
      Fin.snoc (α := fun _ => ℝ) u y ((positiveReindex P k hp).symm i) := by
  apply (positiveSplit P k hp).injective
  rw [MeasurableEquiv.apply_symm_apply]
  symm
  apply Prod.ext
  · funext i
    change MeasurableEquiv.piCongrLeft (fun _ => ℝ) (positiveReindex P k hp).symm
      (fun j => Fin.snoc (α := fun _ => ℝ) u y ((positiveReindex P k hp).symm j)) ((Fin.last _).succAbove i) = u i
    simp only [Fin.succAbove_last,positiveReindex_apply,Equiv.symm_apply_apply,Fin.snoc_castSucc]
  · change MeasurableEquiv.piCongrLeft (fun _ => ℝ) (positiveReindex P k hp).symm
      (fun j => Fin.snoc (α := fun _ => ℝ) u y ((positiveReindex P k hp).symm j)) (Fin.last _) = y
    simp only [positiveReindex_apply,Equiv.symm_apply_apply,Fin.snoc_last]

lemma norm_positiveSplit_symm_le (hp : 0 < P.pivot k)
    (u : Row (Fintype.card ↑(P.pos k))) (y : ℝ) :
    ‖(positiveSplit P k hp).symm (u,y)‖ ≤ ‖u‖ + |y| := by
  rw [positiveSplit_symm_apply]
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  exact (norm_le_pi_norm (Fin.snoc (α := fun _ => ℝ) u y) _).trans
    (Programs.Measurable.norm_snoc_le u y)

end TensorEngine.BorelFeedback
