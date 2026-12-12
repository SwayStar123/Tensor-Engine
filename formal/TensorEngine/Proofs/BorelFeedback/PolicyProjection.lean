-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveReindexMaps

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L j k : ℕ} {P : Program M L} {dead : Set ℕ}

/-- Restrict the singular coordinates to those visible at the earlier prefix. -/
def Program.restrictDeadCLM (P : Program M L) (dead : Set ℕ) (j k : ℕ) :
    Row (Fintype.card ↑(P.deadAt dead k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt dead j)) :=
  selectedCoordinateCLM (P.deadAt dead k)
    (fun i => ((Fintype.equivFin ↑(P.deadAt dead j)).symm i).val.val)

lemma norm_restrictDeadCLM_le (P : Program M L) (dead : Set ℕ) (j k : ℕ) :
    ‖P.restrictDeadCLM dead j k‖ ≤ 1 :=
  selectedCoordinateCLM_norm _ _

lemma restrictDeadCLM_pick (P : Program M L) (dead : Set ℕ) (h : j ≤ k) (u : Row k) :
    P.restrictDeadCLM dead j k (pick (P.deadAt dead k) u) =
      pick (P.deadAt dead j) (GenX.restrRow h u) := by
  classical
  funext i
  let a := (Fintype.equivFin ↑(P.deadAt dead j)).symm i
  have ha : a.val.castLE h ∈ P.deadAt dead k := by
    simpa [Program.deadAt,Program.zeros] using a.property
  exact picked_pick_of_mem _ _ _ ha

lemma picked_restrictPositive (P : Program M L) (h : j ≤ k) (a : ℕ) (ha : a < j)
    (u : Row (Fintype.card ↑(P.pos k))) :
    picked (P.pos j) (P.restrictPositiveRow j k u) a = picked (P.pos k) u a := by
  classical
  by_cases hp : 0 < P.pivot a
  · have hm : (⟨a,ha⟩ : Fin j) ∈ P.pos j := by simp [Program.pos,hp]
    simp only [picked,ha,hm,dite_eq_left]
    change picked (P.pos k) u
      ((Fintype.equivFin ↑(P.pos j)).symm (Fintype.equivFin ↑(P.pos j) ⟨⟨a,ha⟩,hm⟩)).val.val =
      picked (P.pos k) u a
    simp
  · have ha' := ha.trans_le h
    have hm : (⟨a,ha⟩ : Fin j) ∉ P.pos j := by simp [Program.pos,hp]
    have hm' : (⟨a,ha'⟩ : Fin k) ∉ P.pos k := by simp [Program.pos,hp]
    simp only [picked,ha,ha',hm,hm',dite_true,dite_false]

private lemma picked_restrictDead (P : Program M L) (dead : Set ℕ) (h : j ≤ k) (a : ℕ) (ha : a < j)
    (hm : (⟨a,ha⟩ : Fin j) ∈ P.deadAt dead j) (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    picked (P.deadAt dead j) (P.restrictDeadCLM dead j k v) a = picked (P.deadAt dead k) v a := by
  classical
  simp only [picked,ha,hm,dite_eq_left]
  change picked (P.deadAt dead k) v
    ((Fintype.equivFin ↑(P.deadAt dead j)).symm
      (Fintype.equivFin ↑(P.deadAt dead j) ⟨⟨a,ha⟩,hm⟩)).val.val = _
  simp <;> rfl

/-- Frozen linear surrogates respect truncation of a reconstructed row. -/
lemma surrogate_restrict (P : Program M L) (dead : Set ℕ) (h : j ≤ k)
    (u : Row (Fintype.card ↑(P.pos k))) :
    P.restrictDeadCLM dead j k (P.surrogate dead k u) =
      P.surrogate dead j (P.restrictPositiveRow j k u) := by
  classical
  funext i
  let a := (Fintype.equivFin ↑(P.deadAt dead j)).symm i
  have hA : a.val.castLE h ∈ P.deadAt dead k := by
    simpa [Program.deadAt,Program.zeros] using a.property
  change picked (P.deadAt dead k) (P.surrogate dead k u) (a.val.castLE h).val =
    P.surrogate dead j (P.restrictPositiveRow j k u) i
  have ha (v : Row (Fintype.card ↑(P.deadAt dead j))) :
      picked (P.deadAt dead j) v a.val.val = v i := by
    simp [picked,a,a.val.isLt,a.property]
  rw [← ha (P.surrogate dead j (P.restrictPositiveRow j k u)), surrogate_picked_eq_sum _ _ _ _ (a.val.castLE h) hA,
    surrogate_picked_eq_sum _ _ _ _ a.val a.property]
  apply sum_congr rfl
  intro b hb
  rw [picked_restrictPositive P h b ((TensorEngine.Programs.Measurable.mem_retained_iff.1 hb).1.trans a.val.isLt)]
  rfl

/-- Restriction of a split row may be performed on its two coordinate families. -/
lemma restrRow_merge (P : Program M L) (h : j ≤ k)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt Set.univ k))) :
    GenX.restrRow h (P.merge k u v) =
      P.merge j (P.restrictPositiveRow j k u) (P.restrictDeadCLM Set.univ j k v) := by
  classical
  funext i
  let I := i.castLE h
  change P.merge k u v I = _
  have hp : I ∈ P.pos k ↔ i ∈ P.pos j := by simp [Program.pos,I]
  by_cases hi : i ∈ P.pos j
  · have hI : I ∈ P.pos k := hp.2 hi
    simp only [Program.merge,hi,hI,if_true]
    exact (picked_restrictPositive P h i.val i.isLt u).symm
  · have hI : I ∉ P.pos k := fun h => hi (hp.1 h)
    have hz : P.pivot i.val = 0 := le_antisymm
      (le_of_not_gt fun hp => hi (Finset.mem_filter.2 ⟨Finset.mem_univ _,hp⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    have hd : i ∈ P.deadAt Set.univ j := by simp [Program.deadAt,Program.zeros,hz]
    simp only [Program.merge,hi,hI,if_false]
    exact (picked_restrictDead P Set.univ h i.val i.isLt hd v).symm

/-- Restriction commutes with the causal embedding at a fixed parameter vector. -/
lemma restrRow_embed (P : Program M L) (dead : Set ℕ) (c : Coefficients L)
    (h : j ≤ k) (t : Row L) (u : Row (Fintype.card ↑(P.pos k)))
    (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    GenX.restrRow h (P.embed dead c k t u v) =
      P.embed dead c j t (P.restrictPositiveRow j k u) (P.restrictDeadCLM dead j k v) := by
  let w := P.embed dead c k t u v
  have h₁ : pick (P.pos k) w = u := pick_embed_pos t u v
  have h₂ : pick (P.deadAt dead k) w = v := pick_embed_dead t u v
  have hw : w = P.embed dead c k t (pick (P.pos k) w) (pick (P.deadAt dead k) w) := by rw [h₁,h₂]
  have hEq := restrRow_embed_of_eq h w t hw
  change GenX.restrRow h w = P.embed dead c j t (pick (P.pos j) (GenX.restrRow h w))
    (pick (P.deadAt dead j) (GenX.restrRow h w)) at hEq
  rw [← restrictPositiveRow_pick P h w,← restrictDeadCLM_pick P dead h w,h₁,h₂] at hEq
  exact hEq

end TensorEngine.BorelFeedback
