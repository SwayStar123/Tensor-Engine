-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.BorelFeedback.ReducedPositive

open Finset MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L k : ℕ} {P : Program M L}

/-- A finite selected-coordinate read is a contraction, allowing zero for a missing source. -/
def selectedCoordinateCLM {d e : ℕ} (S : Finset (Fin d)) (f : Fin e → ℕ) :
    Row (Fintype.card ↑S) →L[ℝ] Row e :=
  LinearMap.toContinuousLinearMap {
    toFun := fun u i => picked S u (f i)
    map_add' := fun u v => by
      funext i
      simp only [Pi.add_apply]
      unfold picked
      split_ifs <;> simp
    map_smul' := fun r u => by
      funext i
      simp only [Pi.smul_apply,smul_eq_mul,RingHom.id_apply]
      unfold picked
      split_ifs <;> simp [Pi.smul_apply,smul_eq_mul] }

lemma selectedCoordinateCLM_norm {d e : ℕ} (S : Finset (Fin d)) (f : Fin e → ℕ) :
    ‖selectedCoordinateCLM S f‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro u
  rw [one_mul]
  exact (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_picked_le_reduced _ _ _

/-- The earlier positive row obtained by forgetting the newly added coordinate. -/
def Program.positiveForgetCLM (P : Program M L) (k : ℕ) :
    Row (Fintype.card ↑(P.pos (k+1))) →L[ℝ] Row (Fintype.card ↑(P.pos k)) :=
  selectedCoordinateCLM (P.pos (k+1)) (fun i => ((Fintype.equivFin ↑(P.pos k)).symm i).val.val)

lemma norm_positiveForgetCLM_le (P : Program M L) (k : ℕ) : ‖P.positiveForgetCLM k‖ ≤ 1 :=
  selectedCoordinateCLM_norm _ _

lemma positiveForgetCLM_pick (P : Program M L) (u : Row (k+1)) :
    P.positiveForgetCLM k (pick (P.pos (k+1)) u) = pick (P.pos k) (Fin.init u) :=
  restrictPositiveRow_pick P k.le_succ u

/-- Replay the old singular coordinates in the enumeration of the new prefix. -/
def Program.deadReplayCLM (P : Program M L) (dead : Set ℕ) (k : ℕ) :
    Row (Fintype.card ↑(P.deadAt dead k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt dead (k+1))) :=
  selectedCoordinateCLM (P.deadAt dead k)
    (fun i => ((Fintype.equivFin ↑(P.deadAt dead (k+1))).symm i).val.val)

lemma norm_deadReplayCLM_le (P : Program M L) (dead : Set ℕ) (k : ℕ) :
    ‖P.deadReplayCLM dead k‖ ≤ 1 :=
  selectedCoordinateCLM_norm _ _

private lemma deadAt_earlier_of_last_not_mem {dead : Set ℕ}
    (hLast : Fin.last k ∉ P.deadAt dead (k+1)) (j : ↑(P.deadAt dead (k+1))) :
    j.val.val < k := by
  by_contra! h
  have he : j.val = Fin.last k := Fin.ext (by rw [Fin.val_last]; have := j.val.isLt; omega)
  exact hLast (he ▸ j.property)

private lemma positive_last_not_dead {dead : Set ℕ} (hp : 0 < P.pivot k) :
    Fin.last k ∉ P.deadAt dead (k+1) := by
  classical
  simp [Program.deadAt,Program.zeros,hp.ne']

lemma deadReplayCLM_pick_of_last_not_mem {dead : Set ℕ}
    (hLast : Fin.last k ∉ P.deadAt dead (k+1)) (u : Row (k+1)) :
    P.deadReplayCLM dead k (pick (P.deadAt dead k) (Fin.init u)) =
      pick (P.deadAt dead (k+1)) u := by
  classical
  funext i
  let j := (Fintype.equivFin ↑(P.deadAt dead (k+1))).symm i
  let a : Fin k := ⟨j.val.val,deadAt_earlier_of_last_not_mem hLast j⟩
  have ha : a ∈ P.deadAt dead k := by
    simpa [Program.deadAt,Program.zeros,a] using j.property
  exact picked_pick_of_mem (P.deadAt dead k) (Fin.init u) a ha

lemma norm_deadReplayCLM_of_last_not_mem {dead : Set ℕ}
    (_hLast : Fin.last k ∉ P.deadAt dead (k+1))
    (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    ‖P.deadReplayCLM dead k v‖ = ‖v‖ := by
  classical
  have hup : ‖P.deadReplayCLM dead k v‖ ≤ ‖v‖ :=
    ((P.deadReplayCLM dead k).le_opNorm v).trans (by
      simpa using mul_le_mul_of_nonneg_right (norm_deadReplayCLM_le P dead k) (norm_nonneg v))
  refine le_antisymm hup ?_
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  let a := (Fintype.equivFin ↑(P.deadAt dead k)).symm i
  have hA : a.val.castSucc ∈ P.deadAt dead (k+1) := by
    simpa [Program.deadAt,Program.zeros] using a.property
  let j := Fintype.equivFin ↑(P.deadAt dead (k+1)) ⟨a.val.castSucc,hA⟩
  have hj : P.deadReplayCLM dead k v j = v i := by
    change picked (P.deadAt dead k) v
      ((Fintype.equivFin ↑(P.deadAt dead (k+1))).symm j).val.val = v i
    simp [picked,j,a,a.val.isLt,a.property]
  rw [← hj]
  exact norm_le_pi_norm _ _

lemma deadReplayCLM_pick (hp : 0 < P.pivot k) (dead : Set ℕ) (u : Row (k+1)) :
    P.deadReplayCLM dead k (pick (P.deadAt dead k) (Fin.init u)) =
      pick (P.deadAt dead (k+1)) u :=
  deadReplayCLM_pick_of_last_not_mem (positive_last_not_dead hp) u

lemma norm_deadReplayCLM (hp : 0 < P.pivot k) (dead : Set ℕ)
    (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    ‖P.deadReplayCLM dead k v‖ = ‖v‖ :=
  norm_deadReplayCLM_of_last_not_mem (positive_last_not_dead hp) v

private lemma sum_picked_coords {d : ℕ} (S : Finset (Fin d)) (u : Row (Fintype.card ↑S))
    (f : Fin d → ℝ) :
    (∑ a : Fin d, f a * picked S u a.val) =
      ∑ j : Fin (Fintype.card ↑S), f ((Fintype.equivFin ↑S).symm j).val * u j := by
  classical
  calc
    (∑ a : Fin d, f a * picked S u a.val) = ∑ a ∈ S, f a * picked S u a.val := by
      symm
      apply Finset.sum_subset (Finset.subset_univ S)
      intro a _ ha
      simp [picked, a.isLt, ha]
    _ = ∑ a : ↑S, f a.val * u (Fintype.equivFin ↑S a) := by
      rw [← Finset.sum_attach]
      apply Finset.sum_congr rfl
      intro a _
      simp [picked, a.val.isLt, a.property]
    _ = _ := Fintype.sum_equiv (Fintype.equivFin ↑S) _ _ (fun a => by simp)

/-- One coordinate of the frozen surrogate is the retained regression sum. -/
lemma surrogate_picked_eq_sum (P : Program M L) (dead : Set ℕ) (k : ℕ)
    (u : Row (Fintype.card ↑(P.pos k))) (i : Fin k) (hi : i ∈ P.deadAt dead k) :
    picked (P.deadAt dead k) (P.surrogate dead k u) i.val =
      ∑ a ∈ P.same i.val, P.coef i.val a * picked (P.pos k) u a := by
  classical
  simp only [picked, i.isLt, hi, dite_eq_left, Program.surrogate,
    LinearMap.coe_toContinuousLinearMap', Matrix.toLin'_apply, Matrix.mulVec, dotProduct,
    Matrix.of_apply, Equiv.symm_apply_apply]
  change (∑ j, (if ((Fintype.equivFin ↑(P.pos k)).symm j).val.val ∈ P.same i.val
      then P.coef i.val (((Fintype.equivFin ↑(P.pos k)).symm j).val.val) else 0) * u j) =
    ∑ a ∈ P.same i.val, P.coef i.val a * picked (P.pos k) u a
  rw [← sum_picked_coords (P.pos k) u (fun a => if a.val ∈ P.same i.val then P.coef i.val a.val else 0)]
  rw [Fin.sum_univ_eq_sum_range (fun a =>
    (if a ∈ P.same i.val then P.coef i.val a else 0) * picked (P.pos k) u a)]
  simp only [ite_mul,zero_mul]
  rw [← Finset.sum_filter]
  have he : (Finset.range k).filter (fun j => j ∈ P.same i.val) = P.same i.val := by
    ext a
    simp only [Finset.mem_filter,Finset.mem_range]
    exact ⟨And.right,fun h => ⟨(TensorEngine.Programs.Measurable.mem_retained_iff.1 h).1.trans i.isLt,h⟩⟩
  rw [he]

lemma picked_positiveForget (P : Program M L) (k : ℕ)
    (u : Row (Fintype.card ↑(P.pos (k+1)))) (a : ℕ) (ha : a < k) :
    picked (P.pos k) (P.positiveForgetCLM k u) a = picked (P.pos (k+1)) u a := by
  classical
  by_cases hp : 0 < P.pivot a
  · have hi : (⟨a,ha⟩ : Fin k) ∈ P.pos k := by simp [Program.pos,hp]
    rw [show picked (P.pos k) (P.positiveForgetCLM k u) a =
        P.positiveForgetCLM k u (Fintype.equivFin ↑(P.pos k) ⟨⟨a,ha⟩,hi⟩) by
      simp only [picked,ha,hi,dite_eq_left]]
    change picked (P.pos (k+1)) u
      ((Fintype.equivFin ↑(P.pos k)).symm (Fintype.equivFin ↑(P.pos k) ⟨⟨a,ha⟩,hi⟩)).val.val = _
    simp
  · have hk : a < k+1 := ha.trans (Nat.lt_succ_self k)
    have hi : (⟨a,ha⟩ : Fin k) ∉ P.pos k := by simp [Program.pos,hp]
    have hi' : (⟨a,hk⟩ : Fin (k+1)) ∉ P.pos (k+1) := by simp [Program.pos,hp]
    simp only [picked,ha,hk,hi,hi',dite_true,dite_false]

/-- A positive successor merely pads the linear surrogate with an unused input. -/
lemma surrogate_append_commute_of_last_not_mem {dead : Set ℕ}
    (hLast : Fin.last k ∉ P.deadAt dead (k+1))
    (u : Row (Fintype.card ↑(P.pos (k+1)))) :
    P.deadReplayCLM dead k (P.surrogate dead k (P.positiveForgetCLM k u)) =
      P.surrogate dead (k+1) u := by
  classical
  funext i
  let a := (Fintype.equivFin ↑(P.deadAt dead (k+1))).symm i
  let j : Fin k := ⟨a.val.val,deadAt_earlier_of_last_not_mem hLast a⟩
  have hj : j ∈ P.deadAt dead k := by simpa [Program.deadAt,Program.zeros,j] using a.property
  change picked (P.deadAt dead k) (P.surrogate dead k (P.positiveForgetCLM k u)) j.val =
    P.surrogate dead (k+1) u i
  have he : picked (P.deadAt dead (k+1)) (P.surrogate dead (k+1) u) a.val.val =
      P.surrogate dead (k+1) u i := by simp [picked,a,a.val.isLt,a.property]
  rw [← he, surrogate_picked_eq_sum _ _ _ _ j hj,
    surrogate_picked_eq_sum _ _ _ _ a.val a.property]
  apply Finset.sum_congr rfl
  intro b hb
  rw [picked_positiveForget _ _ _ b
    ((TensorEngine.Programs.Measurable.mem_retained_iff.1 hb).1.trans j.isLt)]

lemma surrogate_positive_commute (hp : 0 < P.pivot k) (dead : Set ℕ)
    (u : Row (Fintype.card ↑(P.pos (k+1)))) :
    P.deadReplayCLM dead k (P.surrogate dead k (P.positiveForgetCLM k u)) =
      P.surrogate dead (k+1) u :=
  surrogate_append_commute_of_last_not_mem (positive_last_not_dead hp) u

lemma replay_comp_norm_le {dead : Set ℕ}
    (A : Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt dead k))) :
    ‖(P.deadReplayCLM dead k).comp (A.comp (P.positiveForgetCLM k))‖ ≤ ‖A‖ := by
  have h := (A.opNorm_comp_le _).trans
    (by simpa using mul_le_mul_of_nonneg_left (norm_positiveForgetCLM_le P k) (norm_nonneg A))
  refine ((P.deadReplayCLM dead k).opNorm_comp_le _).trans ?_
  exact (mul_le_mul (norm_deadReplayCLM_le P dead k) h (norm_nonneg _) zero_le_one).trans_eq (one_mul _)

end TensorEngine.BorelFeedback
