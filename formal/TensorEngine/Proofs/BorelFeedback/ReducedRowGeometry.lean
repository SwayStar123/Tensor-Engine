import TensorEngine.Proofs.BorelFeedback.Pivots

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L k : ℕ} {P : Program M L}

/-- Reading a selected coordinate after restriction gives the original coordinate. -/
lemma picked_pick_of_mem (S : Finset (Fin k)) (u : Row k) (i : Fin k) (hi : i ∈ S) :
    picked S (pick S u) i.val = u i := by
  simp [picked,pick,i.isLt,hi]

/-- Restriction cannot increase the row supremum norm. -/
lemma norm_pick_le_reduced (S : Finset (Fin k)) (u : Row k) : ‖pick S u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun _ => norm_le_pi_norm u _

/-- Reading any selected coordinate is bounded by the reduced row supremum norm. -/
lemma norm_picked_le_reduced (S : Finset (Fin k)) (u : Row (Fintype.card ↑S)) (i : ℕ) :
    ‖picked S u i‖ ≤ ‖u‖ := by
  unfold picked
  split_ifs
  · exact norm_le_pi_norm u _
  · simpa using norm_nonneg u
  · simpa using norm_nonneg u

/-- The reassembled row is bounded by the sum of the two coordinate norms. -/
lemma norm_merge_le (P : Program M L) (k : ℕ) (u : Row (Fintype.card ↑(P.pos k)))
    (v : Row (Fintype.card ↑(P.deadAt Set.univ k))) :
    ‖P.merge k u v‖ ≤ ‖u‖+‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  unfold Program.merge
  split_ifs
  · exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_right (norm_nonneg v))
  · exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_left (norm_nonneg u))

lemma restricted_picked_pos (pivot : ℕ → ℝ) {j : ℕ} (hjk : j ≤ k) (w : Row k) {a : ℕ} (ha : a < j) :
    picked (positiveSlots pivot j) (pick (positiveSlots pivot j) (GenX.restrRow hjk w)) a =
      picked (positiveSlots pivot k) (pick (positiveSlots pivot k) w) a := by
  classical
  let i : Fin j := ⟨a,ha⟩
  let I : Fin k := i.castLE hjk
  by_cases h : 0 < pivot a
  · have hi : i ∈ positiveSlots pivot j := by simp [positiveSlots,i,h]
    have hI : I ∈ positiveSlots pivot k := by simp [positiveSlots,I,i,h]
    exact (picked_pick_of_mem _ _ i hi).trans (picked_pick_of_mem _ _ I hI).symm
  · have hi : i ∉ positiveSlots pivot j := by simp [positiveSlots,i,h]
    have hI : I ∉ positiveSlots pivot k := by simp [positiveSlots,I,i,h]
    have hk : a < k := ha.trans_le hjk
    have hI' : (⟨a,hk⟩ : Fin k) ∉ positiveSlots pivot k := by simp [positiveSlots,h]
    simp [picked,ha,hk,i,hi,hI']

/-- Restricting an exactly reconstructed row preserves its earlier reconstructed coordinates. -/
lemma restrict_rebuild (pivot : ℕ → ℝ) (keep : ℕ → Finset ℕ)
    (hkeep : ∀ i, ∀ a ∈ keep i, a < i) (dead : Set ℕ) (c : Coefficients L) {j : ℕ} (hjk : j ≤ k)
    (w : Row k) (t : Row L)
    (hw : w = rebuildRow (positiveSlots pivot k) (zeroSlots pivot dead k) keep (fun a => c a t)
       (pick (positiveSlots pivot k) w) (pick (zeroSlots pivot dead k) w)) :
    let v := GenX.restrRow hjk w
    v = rebuildRow (positiveSlots pivot j) (zeroSlots pivot dead j) keep (fun a => c a t)
       (pick (positiveSlots pivot j) v) (pick (zeroSlots pivot dead j) v) := by
  classical
  let v := GenX.restrRow hjk w
  funext i
  let I : Fin k := i.castLE hjk
  have hOld := congrFun hw I
  have hPos : I ∈ positiveSlots pivot k ↔ i ∈ positiveSlots pivot j := by simp [positiveSlots,I]
  have hDead : I ∈ zeroSlots pivot dead k ↔ i ∈ zeroSlots pivot dead j := by
    simp [zeroSlots,I]
  by_cases hp : i ∈ positiveSlots pivot j
  · simp only [rebuildRow,hp,if_true]
    exact (picked_pick_of_mem _ v i hp).symm
  · by_cases hd : i ∈ zeroSlots pivot dead j
    · simp only [rebuildRow,hp,hd,if_false,if_true]
      exact (picked_pick_of_mem _ v i hd).symm
    · have hp' : I ∉ positiveSlots pivot k := fun h => hp (hPos.1 h)
      have hd' : I ∉ zeroSlots pivot dead k := fun h => hd (hDead.1 h)
      simp only [rebuildRow,hp',hd',if_false] at hOld
      simp only [rebuildRow,hp,hd,if_false]
      change w I = _
      rw [hOld]
      apply Finset.sum_congr rfl
      intro a ha
      rw [restricted_picked_pos pivot hjk w ((hkeep _ a ha).trans i.isLt)] <;> rfl

/-- Restricting an exactly reconstructed row preserves its earlier reconstructed coordinates. -/
lemma restrRow_embed_of_eq {j : ℕ} {dead : Set ℕ} {c : Coefficients L} (hjk : j ≤ k)
    (w : Row k) (t : Row L)
    (hw : w = P.embed dead c k t (pick (P.pos k) w) (pick (P.deadAt dead k) w)) :
    let v := GenX.restrRow hjk w
    v = P.embed dead c j t (pick (P.pos j) v) (pick (P.deadAt dead j) v) := by
  exact restrict_rebuild P.pivot P.same (fun _ _ ha => (Programs.Measurable.mem_retained_iff.1 ha).1)
    dead c hjk w t hw

/-- Project a reduced row to the positive coordinates visible at an earlier step. -/
def Program.restrictPositiveRow (P : Program M L) (j k : ℕ) (v : Row (Fintype.card ↑(P.pos k))) :
    Row (Fintype.card ↑(P.pos j)) :=
  fun i => picked (P.pos k) v ((Fintype.equivFin ↑(P.pos j)).symm i).val.val

lemma measurable_restrictPositiveRow (P : Program M L) (j k : ℕ) :
    Measurable (P.restrictPositiveRow j k) := by
  apply measurable_pi_iff.2
  intro i
  unfold Program.restrictPositiveRow picked
  split_ifs
  · exact measurable_pi_apply _
  · exact measurable_const
  · exact measurable_const

lemma norm_restrictPositiveRow_le (P : Program M L) (j k : ℕ)
    (u : Row (Fintype.card ↑(P.pos k))) : ‖P.restrictPositiveRow j k u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun _ => norm_picked_le_reduced _ _ _

lemma restrictPositiveRow_pick (P : Program M L) {j k : ℕ} (hj : j ≤ k) (u : Row k) :
    P.restrictPositiveRow j k (pick (P.pos k) u) = pick (P.pos j) (GenX.restrRow hj u) := by
  funext i
  let a := (Fintype.equivFin ↑(P.pos j)).symm i
  have hA : a.val.castLE hj ∈ P.pos k := by
    simpa [Program.pos, positiveSlots] using a.property
  exact picked_pick_of_mem _ _ _ hA

/-- The positive rows supplied to the embedding are recovered verbatim by projection. -/
lemma pick_embed_pos {dead : Set ℕ} {c : Coefficients L} (t : Row L)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    pick (P.pos k) (P.embed dead c k t u v) = u := by
  funext i
  let a := (Fintype.equivFin ↑(P.pos k)).symm i
  have ha : a.val ∈ P.pos k := a.property
  change P.embed dead c k t u v a.val = u i
  simp [Program.embed, rebuildRow,picked,a,ha,a.val.isLt]

/-- The dead rows supplied to the embedding are recovered verbatim by projection. -/
lemma pick_embed_dead {dead : Set ℕ} {c : Coefficients L} (t : Row L)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    pick (P.deadAt dead k) (P.embed dead c k t u v) = v := by
  classical
  funext i
  let a := (Fintype.equivFin ↑(P.deadAt dead k)).symm i
  have ha : a.val ∈ P.deadAt dead k := a.property
  have hz : P.pivot a.val.val = 0 := by
    exact (Finset.mem_filter.1 ha).2.1
  have hp : a.val ∉ P.pos k := by simp [Program.pos, positiveSlots,hz]
  change P.embed dead c k t u v a.val = v i
  simp [Program.embed, rebuildRow,picked,a,ha,hp,a.val.isLt]

lemma sum_picked_coords {d : ℕ} (S : Finset (Fin d)) (u : Row (Fintype.card ↑S))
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

end TensorEngine.BorelFeedback
