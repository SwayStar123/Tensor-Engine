-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Population
import Mathlib.MeasureTheory.Constructions.Pi

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L}

/-- A positive output slot is an earlier slot when the new pivot vanishes. -/
private lemma pos_before_zero (hz : P.pivot k = 0) (i : ↑(P.pos (k+1))) : i.val.val < k := by
  have ht : 0 < P.pivot i.val.val := (Finset.mem_filter.1 i.property).2
  have hl := i.val.isLt
  by_contra h
  have hEq : i.val.val = k := by omega
  rw [hEq,hz] at ht
  exact (lt_irrefl _ ht)

/-- Reindex the positive coordinates through a zero-pivot instruction. -/
def zeroPositiveIndex (P : Program M L) (k : ℕ) (hz : P.pivot k = 0) :
    ↑(P.pos k) ≃ ↑(P.pos (k+1)) where
  toFun i := ⟨i.val.castSucc, by
    exact Finset.mem_filter.2 ⟨Finset.mem_univ _, (Finset.mem_filter.1 i.property).2⟩⟩
  invFun i := ⟨⟨i.val.val, pos_before_zero hz i⟩, by
    exact Finset.mem_filter.2 ⟨Finset.mem_univ _, (Finset.mem_filter.1 i.property).2⟩⟩
  left_inv _ := rfl
  right_inv _ := rfl

private def zeroReducedIndex (P : Program M L) (k : ℕ) (hz : P.pivot k = 0) :
    Fin (Fintype.card ↑(P.pos k)) ≃ Fin (Fintype.card ↑(P.pos (k+1))) :=
  (Fintype.equivFin ↑(P.pos k)).symm.trans ((zeroPositiveIndex P k hz).trans (Fintype.equivFin ↑(P.pos (k+1))))

def zeroReducedLift (P : Program M L) (k : ℕ) (hz : P.pivot k = 0)
    (u : Row (Fintype.card ↑(P.pos k))) : Row (Fintype.card ↑(P.pos (k+1))) :=
  fun i => u ((zeroReducedIndex P k hz).symm i)

lemma measurable_zeroReducedLift (hz : P.pivot k = 0) : Measurable (zeroReducedLift P k hz) :=
  measurable_pi_iff.2 fun _ => measurable_pi_apply _

lemma volume_preserving_zeroReducedLift (hz : P.pivot k = 0) :
    MeasurePreserving (zeroReducedLift P k hz) := by
  let e := zeroReducedIndex P k hz
  have he : zeroReducedLift P k hz = MeasurableEquiv.piCongrLeft (fun _ => ℝ) e := by
    funext u i
    simpa only [zeroReducedLift,e,Equiv.apply_symm_apply] using
      (MeasurableEquiv.piCongrLeft_apply_apply e (β := fun _ => ℝ) u (e.symm i)).symm
  rw [he]
  exact volume_measurePreserving_piCongrLeft (fun _ => ℝ) e

lemma norm_zeroReducedLift_le (hz : P.pivot k = 0) (u : Row (Fintype.card ↑(P.pos k))) :
    ‖zeroReducedLift P k hz u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u ((zeroReducedIndex P k hz).symm i)

lemma zeroReducedLift_pick (hz : P.pivot k = 0) (u : Row (k+1)) :
    zeroReducedLift P k hz (pick (P.pos k) (Fin.init u)) = pick (P.pos (k+1)) u := by
  funext i
  unfold zeroReducedLift pick zeroReducedIndex
  simp [zeroPositiveIndex, Fin.init]

lemma reducedLaw_zero_succ (h : Standing P K) (hk : k < K) (hz : P.pivot k = 0) :
    (P.reducedLaw k).map (zeroReducedLift P k hz) = P.reducedLaw (k+1) := by
  have mi : Measurable (Fin.init (α := fun _ : Fin (k+1) => ℝ)) :=
    measurable_pi_iff.2 fun _ => measurable_pi_apply _
  unfold Program.reducedLaw
  rw [← population_law_init h hk, Measure.map_map (measurable_pick _) mi,
    Measure.map_map (measurable_zeroReducedLift hz) ((measurable_pick _).comp mi)]
  congr 1
  exact funext (zeroReducedLift_pick hz)

end TensorEngine.BorelFeedback
