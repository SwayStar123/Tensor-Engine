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

/-- The positive and singular restrictions, reassembled, recover the original row. -/
lemma merge_picks (P : Program M L) (k : ℕ) (u : Row k) :
    P.merge k (pick (P.pos k) u) (pick (P.deadAt Set.univ k) u) = u := by
  funext i
  by_cases hi : i ∈ P.pos k
  · simp only [Program.merge,hi,if_true]
    exact picked_pick_of_mem _ _ _ hi
  · have hz : P.pivot i.val = 0 := le_antisymm
      (le_of_not_gt fun hp => hi (Finset.mem_filter.2 ⟨Finset.mem_univ _,hp⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    have hm : i ∈ P.deadAt Set.univ k := by simp [Program.deadAt,Program.zeros,hz]
    simp only [Program.merge,hi,if_false]
    exact picked_pick_of_mem _ _ _ hm

/-- The reassembled row is bounded by the sum of the two coordinate norms. -/
lemma norm_merge_le (P : Program M L) (k : ℕ) (u : Row (Fintype.card ↑(P.pos k)))
    (v : Row (Fintype.card ↑(P.deadAt Set.univ k))) :
    ‖P.merge k u v‖ ≤ ‖u‖+‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  unfold Program.merge
  split_ifs
  · exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_right (norm_nonneg v))
  · exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_left (norm_nonneg u))

/-- Restricting a selected family to an earlier prefix cannot increase its norm. -/
lemma norm_pick_restr_le {j : ℕ} (hjk : j ≤ k)
    (S : Finset (Fin j)) (T : Finset (Fin k)) (hST : ∀ i ∈ S, i.castLE hjk ∈ T) (u : Row k) :
    ‖pick S (GenX.restrRow hjk u)‖ ≤ ‖pick T u‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  let a := (Fintype.equivFin ↑S).symm i
  have hA := hST a.val a.property
  have he : pick S (GenX.restrRow hjk u) i = picked T (pick T u) (a.val.castLE hjk).val :=
    (picked_pick_of_mem T u (a.val.castLE hjk) hA).symm
  rw [he]
  exact norm_picked_le_reduced _ _ _

private lemma restricted_picked_pos {j : ℕ} (hjk : j ≤ k) (w : Row k) {a : ℕ} (ha : a < j) :
    picked (P.pos j) (pick (P.pos j) (GenX.restrRow hjk w)) a =
      picked (P.pos k) (pick (P.pos k) w) a := by
  classical
  let i : Fin j := ⟨a,ha⟩
  let I : Fin k := i.castLE hjk
  by_cases h : 0 < P.pivot a
  · have hi : i ∈ P.pos j := by simp [Program.pos,i,h]
    have hI : I ∈ P.pos k := by simp [Program.pos,I,i,h]
    exact (picked_pick_of_mem _ _ i hi).trans (picked_pick_of_mem _ _ I hI).symm
  · have hi : i ∉ P.pos j := by simp [Program.pos,i,h]
    have hI : I ∉ P.pos k := by simp [Program.pos,I,i,h]
    have hk : a < k := ha.trans_le hjk
    have hI' : (⟨a,hk⟩ : Fin k) ∉ P.pos k := by simp [Program.pos,h]
    simp [picked,ha,hk,i,hi,hI']

/-- Restricting an exactly reconstructed row preserves its earlier reconstructed coordinates. -/
lemma restrRow_embed_of_eq {j : ℕ} {dead : Set ℕ} {c : Coefficients L} (hjk : j ≤ k)
    (w : Row k) (t : Row L)
    (hw : w = P.embed dead c k t (pick (P.pos k) w) (pick (P.deadAt dead k) w)) :
    let v := GenX.restrRow hjk w
    v = P.embed dead c j t (pick (P.pos j) v) (pick (P.deadAt dead j) v) := by
  classical
  let v := GenX.restrRow hjk w
  funext i
  let I : Fin k := i.castLE hjk
  have hOld := congrFun hw I
  have hPos : I ∈ P.pos k ↔ i ∈ P.pos j := by simp [Program.pos,I]
  have hDead : I ∈ P.deadAt dead k ↔ i ∈ P.deadAt dead j := by
    simp [Program.deadAt,Program.zeros,I]
  by_cases hp : i ∈ P.pos j
  · simp only [Program.embed,hp,if_true]
    exact (picked_pick_of_mem _ v i hp).symm
  · by_cases hd : i ∈ P.deadAt dead j
    · simp only [Program.embed,hp,hd,if_false,if_true]
      exact (picked_pick_of_mem _ v i hd).symm
    · have hp' : I ∉ P.pos k := fun h => hp (hPos.1 h)
      have hd' : I ∉ P.deadAt dead k := fun h => hd (hDead.1 h)
      simp only [Program.embed,hp',hd',if_false] at hOld
      simp only [Program.embed,hp,hd,if_false]
      change w I = _
      rw [hOld]
      apply Finset.sum_congr rfl
      intro a ha
      rw [restricted_picked_pos hjk w ((Programs.Measurable.mem_retained_iff.1 ha).1.trans i.isLt)] <;> rfl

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
    simpa [Program.pos] using a.property
  exact picked_pick_of_mem _ _ _ hA

/-- The positive rows supplied to the embedding are recovered verbatim by projection. -/
lemma pick_embed_pos {dead : Set ℕ} {c : Coefficients L} (t : Row L)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    pick (P.pos k) (P.embed dead c k t u v) = u := by
  funext i
  let a := (Fintype.equivFin ↑(P.pos k)).symm i
  have ha : a.val ∈ P.pos k := a.property
  change P.embed dead c k t u v a.val = u i
  simp [Program.embed,picked,a,ha,a.val.isLt]

/-- The dead rows supplied to the embedding are recovered verbatim by projection. -/
lemma pick_embed_dead {dead : Set ℕ} {c : Coefficients L} (t : Row L)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    pick (P.deadAt dead k) (P.embed dead c k t u v) = v := by
  classical
  funext i
  let a := (Fintype.equivFin ↑(P.deadAt dead k)).symm i
  have ha : a.val ∈ P.deadAt dead k := a.property
  have hz : P.pivot a.val.val = 0 := by
    have hz : a.val ∈ P.zeros k ∧ a.val.val ∈ dead := by
      simpa only [Program.deadAt,Finset.mem_filter] using ha
    exact (Finset.mem_filter.1 hz.1).2
  have hp : a.val ∉ P.pos k := by simp [Program.pos,hz]
  change P.embed dead c k t u v a.val = v i
  simp [Program.embed,picked,a,ha,hp,a.val.isLt]

lemma pick_merge_dead (P : Program M L) (k : ℕ)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt Set.univ k))) :
    pick (P.deadAt Set.univ k) (P.merge k u v) = v := by
  classical
  have he := pick_embed_dead (P := P) (dead := Set.univ) (c := fun _ _ => 0) (0 : Row L) u v
  have hh : P.embed Set.univ (fun _ _ => 0) k 0 u v = P.merge k u v := by
    funext i
    by_cases hi : i ∈ P.pos k
    · simp [Program.embed, Program.merge, hi]
    · have hz : P.pivot i.val = 0 := le_antisymm
        (le_of_not_gt fun hp => hi (Finset.mem_filter.2 ⟨Finset.mem_univ _,hp⟩))
        (integral_nonneg fun _ => sq_nonneg _)
      have hm : i ∈ P.deadAt Set.univ k := by simp [Program.deadAt,Program.zeros,hz]
      simp [Program.embed,Program.merge,hi,hm]
  rwa [hh] at he

lemma pick_merge_pos (P : Program M L) (k : ℕ)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt Set.univ k))) :
    pick (P.pos k) (P.merge k u v) = u := by
  funext i
  let a := (Fintype.equivFin ↑(P.pos k)).symm i
  have ha : a.val ∈ P.pos k := a.property
  change P.merge k u v a.val = u i
  simp [Program.merge,picked,a,ha,a.val.isLt]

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
