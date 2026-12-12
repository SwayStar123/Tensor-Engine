import TensorEngine.Proofs.BorelFeedback.PositiveReindexMaps
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k j : ℕ}
variable {P : Program C M L} {p : Scales}

/-- Restrict any selected row coordinates to the matching slots at a shorter prefix. -/
def selectedPrefix (I : Finset (Fin j)) (J : Finset (Fin k)) :
    Row (Fintype.card ↑J) →L[ℝ] Row (Fintype.card ↑I) :=
  BorelFeedback.selectedCoordinateCLM J (fun i => ((Fintype.equivFin ↑I).symm i).val)

lemma selectedPrefix_apply (I : Finset (Fin j)) (J : Finset (Fin k))
    (u : Row (Fintype.card ↑J)) (i : Fin (Fintype.card ↑I)) :
    selectedPrefix I J u i = picked J u ((Fintype.equivFin ↑I).symm i).val := rfl

lemma selectedPrefix_norm_le (I : Finset (Fin j)) (J : Finset (Fin k))
    (u : Row (Fintype.card ↑J)) : ‖selectedPrefix I J u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_picked_le_reduced _ _ _

lemma selectedPrefix_opNorm_le (I : Finset (Fin j)) (J : Finset (Fin k)) : ‖selectedPrefix I J‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro u
  rw [one_mul]
  exact selectedPrefix_norm_le I J u

lemma selectedPrefix_at_mem (I : Finset (Fin j)) (J : Finset (Fin k)) (i : ↑I) (a : ↑J)
    (he : i.val.val = a.val.val) (u : Row (Fintype.card ↑J)) :
    selectedPrefix I J u (Fintype.equivFin ↑I i) = u (Fintype.equivFin ↑J a) := by
  rw [selectedPrefix_apply,Equiv.symm_apply_apply,he]
  simp [picked,a.val.isLt,a.property]

lemma selectedPrefix_pick (hjk : j ≤ k) (I : Finset (Fin j)) (J : Finset (Fin k))
    (hIJ : ∀ a ∈ I, a.castLE hjk ∈ J) (u : Row k) :
    selectedPrefix I J (pick J u) = pick I (GenX.restrRow hjk u) := by
  funext i
  let a := (Fintype.equivFin ↑I).symm i
  exact picked_pick_of_mem J u (a.val.castLE hjk) (hIJ a.val a.property)

/-- The reference positive subrow at an earlier prefix is exactly the pushforward of the later one. -/
lemma reducedLaw_window_prefix (h : P.jointBorel K) (hj : j ≤ k) (hk : k ≤ K) :
    (P.reducedLaw p k).map (selectedPrefix (P.pos p j) (P.pos p k)) = P.reducedLaw p j := by
  have hP (a : ℕ) : Measurable (pick (P.pos p a)) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  unfold Program.reducedLaw
  rw [Measure.map_map (selectedPrefix _ _).continuous.measurable (hP k),
    ← population_window_restrRow h hj hk, Measure.map_map (hP j) (GenX.measurable_restrRow hj)]
  congr 1
  exact funext (selectedPrefix_pick hj _ _ (fun i hi => by simpa [Program.pos] using hi))

private lemma window_restricted_picked_pos {a : ℕ} (hjk : j ≤ k) (w : Row k) (ha : a < j) :
    picked (P.pos p j) (pick (P.pos p j) (GenX.restrRow hjk w)) a =
      picked (P.pos p k) (pick (P.pos p k) w) a := by
  let i : Fin j := ⟨a,ha⟩
  let I : Fin k := i.castLE hjk
  by_cases h : 0 < P.pivot p a
  · have hi : i ∈ P.pos p j := by simp [Program.pos,i,h]
    have hI : I ∈ P.pos p k := by simp [Program.pos,I,i,h]
    exact (picked_pick_of_mem _ _ i hi).trans (picked_pick_of_mem _ _ I hI).symm
  · have hi : i ∉ P.pos p j := by simp [Program.pos,i,h]
    have hk : a < k := ha.trans_le hjk
    have hI : (⟨a,hk⟩ : Fin k) ∉ P.pos p k := by simp [Program.pos,h]
    simp [picked,ha,hk,i,hi,hI]

/-- Restricting a reconstructed row preserves the preceding reconstructed slots verbatim. -/
lemma window_restrRow_embed_of_eq {dead : Set ℕ} {b : Coefficients L} (hjk : j ≤ k)
    (w : Row k) (t : Row L)
    (hw : w = P.embed p dead b k t (pick (P.pos p k) w) (pick (P.deadAt p dead k) w)) :
    let v := GenX.restrRow hjk w
    v = P.embed p dead b j t (pick (P.pos p j) v) (pick (P.deadAt p dead j) v) := by
  let v := GenX.restrRow hjk w
  funext i
  let I : Fin k := i.castLE hjk
  have hOld := congrFun hw I
  have hPos : I ∈ P.pos p k ↔ i ∈ P.pos p j := by simp [Program.pos,I]
  have hDead : I ∈ P.deadAt p dead k ↔ i ∈ P.deadAt p dead j := by simp [Program.deadAt,I]
  by_cases hp : i ∈ P.pos p j
  · simp only [Program.embed,hp,if_true]
    exact (picked_pick_of_mem _ v i hp).symm
  · by_cases hd : i ∈ P.deadAt p dead j
    · simp only [Program.embed,hp,hd,if_false,if_true]
      exact (picked_pick_of_mem _ v i hd).symm
    · have hp' : I ∉ P.pos p k := fun h => hp (hPos.1 h)
      have hd' : I ∉ P.deadAt p dead k := fun h => hd (hDead.1 h)
      simp only [Program.embed,hp',hd',if_false] at hOld
      simp only [Program.embed,hp,hd,if_false]
      change w I = _
      rw [hOld]
      apply Finset.sum_congr rfl
      intro a ha
      rw [window_restricted_picked_pos hjk w ((mem_retained_iff.1 ha).1.trans i.isLt)] <;> rfl

/-- Feeding an embedding its own retained projections recovers the supplied coordinates. -/
lemma pick_window_embed_pos {dead : Set ℕ} {b : Coefficients L} (t : Row L)
    (u : Row (Fintype.card ↑(P.pos p k))) (v : Row (Fintype.card ↑(P.deadAt p dead k))) :
    pick (P.pos p k) (P.embed p dead b k t u v) = u := by
  funext i
  let j := (Fintype.equivFin ↑(P.pos p k)).symm i
  change P.embed p dead b k t u v j.val = u i
  simp [Program.embed,j,picked,j.property,j.val.isLt]

lemma pick_window_embed_dead {dead : Set ℕ} {b : Coefficients L} (t : Row L)
    (u : Row (Fintype.card ↑(P.pos p k))) (v : Row (Fintype.card ↑(P.deadAt p dead k))) :
    pick (P.deadAt p dead k) (P.embed p dead b k t u v) = v := by
  funext i
  let j := (Fintype.equivFin ↑(P.deadAt p dead k)).symm i
  have hz := (Finset.mem_filter.1 j.property).2.1
  have hpos : j.val ∉ P.pos p k := by simp [Program.pos,hz]
  change P.embed p dead b k t u v j.val = v i
  simp [Program.embed,picked,hpos,j.property,j.val.isLt,j]

private lemma selectedPrefix_picked (hjk : j ≤ k) (u : Row (Fintype.card ↑(P.pos p k)))
    {a : ℕ} (ha : a < j) :
    picked (P.pos p j) (selectedPrefix (P.pos p j) (P.pos p k) u) a = picked (P.pos p k) u a := by
  let i : Fin j := ⟨a,ha⟩
  have hka : a < k := ha.trans_le hjk
  by_cases hp : 0 < P.pivot p a
  · have hi : i ∈ P.pos p j := by simp [Program.pos,i,hp]
    have hi' : (⟨a,ha⟩ : Fin j) ∈ P.pos p j := hi
    rw [show picked (P.pos p j) (selectedPrefix (P.pos p j) (P.pos p k) u) a =
        selectedPrefix (P.pos p j) (P.pos p k) u (Fintype.equivFin _ ⟨i,hi⟩) by
      unfold picked
      rw [dite_eq_left ha,dite_eq_left hi']]
    rw [selectedPrefix_apply,Equiv.symm_apply_apply]
  · have hi : i ∉ P.pos p j := by simp [Program.pos,i,hp]
    have hk' : (⟨a,hka⟩ : Fin k) ∉ P.pos p k := by simp [Program.pos,hp]
    simp only [picked,ha,hka,dite_true,show (⟨a,ha⟩ : Fin j) = i from rfl,hi,hk',dite_false]

private lemma sum_picked_window (S : Finset (Fin k)) (u : Row (Fintype.card ↑S))
    (f : Fin k → ℝ) :
    (∑ a : Fin k, f a * picked S u a.val) =
      ∑ j : Fin (Fintype.card ↑S), f ((Fintype.equivFin ↑S).symm j).val * u j := by
  calc
    (∑ a : Fin k, f a * picked S u a.val) = ∑ a ∈ S, f a * picked S u a.val := by
      symm
      apply Finset.sum_subset (Finset.subset_univ S)
      intro a _ ha
      simp [picked,a.isLt,ha]
    _ = ∑ a : ↑S, f a.val * u (Fintype.equivFin ↑S a) := by
      rw [← Finset.sum_attach]
      exact Finset.sum_congr rfl fun a _ => by simp [picked,a.val.isLt,a.property]
    _ = _ := Fintype.sum_equiv (Fintype.equivFin ↑S) _ _ (fun a => by simp)

/-- The surrogate's row formula uses only the retained inputs before its output index. -/
lemma surrogate_picked_coordinate (dead : Set ℕ) (u : Row (Fintype.card ↑(P.pos p k)))
    (i : Fin k) (hi : i ∈ P.deadAt p dead k) :
    picked (P.deadAt p dead k) (P.surrogate p dead k u) i.val =
      ∑ a ∈ P.keep p i (cls P.mat P.tr i), P.coef p i a * picked (P.pos p k) u a := by
  let J := P.pos p k
  let S := P.keep p i (cls P.mat P.tr i)
  let D := P.deadAt p dead k
  let e := Fintype.equivFin ↑D ⟨i,hi⟩
  have hP : picked D (P.surrogate p dead k u) i.val = P.surrogate p dead k u e := by
    simp [picked,i.isLt,hi,e,D]
  rw [hP]
  let f (a : Fin k) := if a.val ∈ S then P.coef p i a else 0
  have he : P.surrogate p dead k u e =
      ∑ j, f ((Fintype.equivFin ↑J).symm j).val * u j := by
    unfold Program.surrogate
    change (∑ j, (if ((Fintype.equivFin ↑J).symm j).val.val ∈
      P.keep p ((Fintype.equivFin ↑D).symm e).val.val
        (cls P.mat P.tr ((Fintype.equivFin ↑D).symm e).val.val)
      then P.coef p ((Fintype.equivFin ↑D).symm e).val.val ((Fintype.equivFin ↑J).symm j).val.val else 0) *
      u j) = _
    simp [e,f,S]
  rw [he,← sum_picked_window]
  rw [Fin.sum_univ_eq_sum_range (fun a =>
    (if a ∈ S then P.coef p i a else 0)*picked (P.pos p k) u a)]
  simp only [ite_mul,zero_mul]
  rw [← Finset.sum_filter]
  have hS : (Finset.range k).filter (fun a => a ∈ S) = S := by
    ext a
    simp only [Finset.mem_filter,Finset.mem_range]
    exact ⟨And.right, fun ha => ⟨(mem_retained_iff.1 ha).1.trans i.isLt,ha⟩⟩
  rw [hS]

/-- Prefix projection of the dead residual equals the residual of the projected row. -/
lemma surrogate_prefix_commutes {dead : Set ℕ} (hjk : j ≤ k) (u : Row (Fintype.card ↑(P.pos p k))) :
    selectedPrefix (P.deadAt p dead j) (P.deadAt p dead k) (P.surrogate p dead k u) =
      P.surrogate p dead j (selectedPrefix (P.pos p j) (P.pos p k) u) := by
  funext i
  let a := (Fintype.equivFin ↑(P.deadAt p dead j)).symm i
  have ha : a.val.castLE hjk ∈ P.deadAt p dead k := by simpa [Program.deadAt] using a.property
  have he : (Fintype.equivFin ↑(P.deadAt p dead j) a) = i := Equiv.apply_symm_apply _ _
  have hs₁ := surrogate_picked_coordinate dead u (a.val.castLE hjk) ha
  have hs₂ := surrogate_picked_coordinate dead (selectedPrefix (P.pos p j) (P.pos p k) u) a.val a.property
  have hraw :
      P.surrogate p dead j (selectedPrefix (P.pos p j) (P.pos p k) u) i =
        picked (P.deadAt p dead j)
          (P.surrogate p dead j (selectedPrefix (P.pos p j) (P.pos p k) u)) a.val := by
    simp [picked,a.val.isLt,a.property,he]
  rw [selectedPrefix_apply,hraw,hs₂]
  change picked (P.deadAt p dead k) (P.surrogate p dead k u) (a.val.castLE hjk).val = _
  rw [hs₁]
  exact Finset.sum_congr rfl fun b hb => by
    rw [selectedPrefix_picked hjk u ((mem_retained_iff.1 hb).1.trans a.val.isLt)]
    rfl

/-- Appending a coordinate preserves all earlier reconstruction identities; only the last
    coordinate needs a separate verification. -/
lemma append_embed_of_last {dead : Set ℕ} {b : Coefficients L}
    (w : Row (k+1)) (t : Row L)
    (hOld : Fin.init w = P.embed p dead b k t
      (pick (P.pos p k) (Fin.init w)) (pick (P.deadAt p dead k) (Fin.init w)))
    (hLast : w (Fin.last k) = P.embed p dead b (k+1) t
      (pick (P.pos p (k+1)) w) (pick (P.deadAt p dead (k+1)) w) (Fin.last k)) :
    w = P.embed p dead b (k+1) t (pick (P.pos p (k+1)) w) (pick (P.deadAt p dead (k+1)) w) := by
  funext i
  refine Fin.lastCases ?_ (fun a => ?_) i
  · exact hLast
  · let A : Fin (k+1) := a.castSucc
    have hh := congrFun hOld a
    change w A = P.embed p dead b (k+1) t (pick (P.pos p (k+1)) w) (pick (P.deadAt p dead (k+1)) w) A
    by_cases hp' : A ∈ P.pos p (k+1)
    · simp only [Program.embed,hp',ite_true]
      exact (picked_pick_of_mem _ _ _ hp').symm
    · by_cases hd' : A ∈ P.deadAt p dead (k+1)
      · simp only [Program.embed,hp',ite_false,hd',ite_true]
        exact (picked_pick_of_mem _ _ _ hd').symm
      · have hn : a ∉ P.pos p k := by
          simpa only [A,Program.pos,Finset.mem_filter,Finset.mem_univ,true_and,Fin.val_castSucc] using hp'
        have hd : a ∉ P.deadAt p dead k := by
          simpa only [A,Program.deadAt,Finset.mem_filter,Finset.mem_univ,true_and,Fin.val_castSucc] using hd'
        simp only [Program.embed,hn,hd,ite_false] at hh
        simp only [Program.embed,hp',hd',ite_false]
        change w A = _
        rw [show w A = Fin.init w a from rfl,hh]
        apply Finset.sum_congr rfl
        intro x hx
        exact congrArg (b a t x * ·)
          (window_restricted_picked_pos (Nat.le_succ k) w ((mem_retained_iff.1 hx).1.trans a.isLt))

/-- A live coordinate already occurs among the retained coordinates in the reconstruction. -/
lemma append_live_embed {dead : Set ℕ} {b : Coefficients L} (hp : 0 < P.pivot p k)
    (w : Row (k+1)) (t : Row L)
    (hOld : Fin.init w = P.embed p dead b k t
      (pick (P.pos p k) (Fin.init w)) (pick (P.deadAt p dead k) (Fin.init w))) :
    w = P.embed p dead b (k+1) t (pick (P.pos p (k+1)) w) (pick (P.deadAt p dead (k+1)) w) := by
  apply append_embed_of_last w t hOld
  have h : Fin.last k ∈ P.pos p (k+1) := by simp [Program.pos,hp]
  simp only [Program.embed,h,ite_true]
  exact (picked_pick_of_mem _ _ _ h).symm

/-- Earlier dead-coordinate errors are replayed at the same coordinates. -/
lemma dead_energy_earlier {dead : Set ℕ} (c : C) (q : ℕ)
    (w : Row (k+1)) :
    (∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
      |Fin.init w j - picked (P.deadAt p dead k)
        (P.surrogate p dead k (pick (P.pos p k) (Fin.init w))) j|^(2*q) else 0) =
    (∑ j ∈ (P.deadAt p dead (k+1)).erase (Fin.last k), if P.outputClass j = c then
      |w j - picked (P.deadAt p dead (k+1))
        (P.surrogate p dead (k+1) (pick (P.pos p (k+1)) w)) j|^(2*q) else 0) := by
  classical
  let D₀ := P.deadAt p dead k
  let D₁ := P.deadAt p dead (k+1)
  let u := pick (P.pos p (k+1)) w
  let u₀ := pick (P.pos p k) (Fin.init w)
  let s := P.surrogate p dead (k+1) u
  let s₀ := P.surrogate p dead k u₀
  have he : selectedPrefix D₀ D₁ s = s₀ := by
    rw [show s = P.surrogate p dead (k+1) u from rfl, surrogate_prefix_commutes (Nat.le_succ k)]
    congr 1
    exact selectedPrefix_pick (Nat.le_succ k) _ _ (fun j hj => by simpa [Program.pos] using hj) w
  have hD (a : Fin k) (ha : a ∈ D₀) : a.castSucc ∈ D₁ := by simpa [D₀,D₁,Program.deadAt] using ha
  refine Finset.sum_bij (fun a _ => a.castSucc)
    (fun a ha => Finset.mem_erase.2 ⟨Fin.castSucc_ne_last a,hD a ha⟩)
    (fun a _ b _ hab => Fin.castSucc_injective _ hab) ?_ ?_
  · intro a ha
    have hlt : a.val < k := by
      by_contra! H
      have he : a.val = k := le_antisymm (Nat.le_of_lt_succ a.isLt) H
      exact (Finset.mem_erase.1 ha).1 (Fin.ext he)
    let b : Fin k := ⟨a.val,hlt⟩
    exact ⟨b,by simpa [D₀,D₁,Program.deadAt,b] using (Finset.mem_erase.1 ha).2,Fin.ext rfl⟩
  · intro a ha
    have hproj : picked D₀ s₀ a = picked D₁ s a.castSucc := by
      let j : ↑D₀ := ⟨a,ha⟩
      let j' : ↑D₁ := ⟨a.castSucc,hD a ha⟩
      have ha₁ : (⟨a.castSucc.val,a.castSucc.isLt⟩ : Fin (k+1)) ∈ D₁ := hD a ha
      unfold picked
      rw [dite_eq_left a.isLt,dite_eq_left a.castSucc.isLt,
        dite_eq_left ha,dite_eq_left ha₁,← he]
      exact selectedPrefix_at_mem D₀ D₁ j j' rfl s
    change (if P.outputClass a = c then |Fin.init w a - picked D₀ s₀ a|^(2*q) else 0) =
      (if P.outputClass a = c then |w a.castSucc - picked D₁ s a.castSucc|^(2*q) else 0)
    rw [hproj]
    rfl

/-- No new free coordinate means that the energy consists only of old errors. -/
lemma dead_energy_append_no_dead {dead : Set ℕ} (hn : Fin.last k ∉ P.deadAt p dead (k+1)) (c : C) (q : ℕ)
    (w : Row (k+1)) :
    (∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
      |Fin.init w j - picked (P.deadAt p dead k)
        (P.surrogate p dead k (pick (P.pos p k) (Fin.init w))) j|^(2*q) else 0) =
    (∑ j ∈ P.deadAt p dead (k+1), if P.outputClass j = c then
      |w j - picked (P.deadAt p dead (k+1))
        (P.surrogate p dead (k+1) (pick (P.pos p (k+1)) w)) j|^(2*q) else 0) := by
  simpa only [Finset.erase_eq_of_notMem hn] using dead_energy_earlier (P := P) (p := p) (dead := dead) c q w

/-- A live append creates no dead-coordinate error. -/
lemma dead_energy_append_live {dead : Set ℕ} (hp : 0 < P.pivot p k) (c : C) (q : ℕ)
    (w : Row (k+1)) :
    (∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
      |Fin.init w j - picked (P.deadAt p dead k)
        (P.surrogate p dead k (pick (P.pos p k) (Fin.init w))) j|^(2*q) else 0) =
    (∑ j ∈ P.deadAt p dead (k+1), if P.outputClass j = c then
      |w j - picked (P.deadAt p dead (k+1))
        (P.surrogate p dead (k+1) (pick (P.pos p (k+1)) w)) j|^(2*q) else 0) :=
  dead_energy_append_no_dead (by simp [Program.deadAt,hp.ne']) c q w

/-- Removing a newly positive coordinate does not remove any selected dead coordinate. -/
lemma dead_prefix_leftInverse (dead : Set ℕ) (hp : 0 < P.pivot p k) :
    Function.LeftInverse (selectedPrefix (P.deadAt p dead (k+1)) (P.deadAt p dead k))
      (selectedPrefix (P.deadAt p dead k) (P.deadAt p dead (k+1))) := by
  intro u
  let D₀ := P.deadAt p dead k
  let D₁ := P.deadAt p dead (k+1)
  funext i
  let a := (Fintype.equivFin ↑D₁).symm i
  have hk : a.val.val < k := by
    by_contra! h
    have he : a.val.val = k := le_antisymm (Nat.le_of_lt_succ a.val.isLt) h
    exact hp.ne' (by simpa [he] using (Finset.mem_filter.1 a.property).2.1)
  have ha : (⟨a.val.val,hk⟩ : Fin k) ∈ D₀ := by simpa [D₀,D₁,Program.deadAt] using a.property
  let j : ↑D₀ := ⟨⟨a.val.val,hk⟩,ha⟩
  change selectedPrefix D₁ D₀ (selectedPrefix D₀ D₁ u) i = _
  have hEq : (Fintype.equivFin ↑D₁) a = i := Equiv.apply_symm_apply _ _
  rw [← hEq,selectedPrefix_at_mem D₁ D₀ a j rfl,selectedPrefix_at_mem D₀ D₁ j a rfl]

end TensorEngine.BorelFeedback.VarDim
