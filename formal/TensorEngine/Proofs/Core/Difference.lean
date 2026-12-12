/- The midpoint guard needs a signed joint ray outside a union of open cones.
   All strict systems are checked by Exclusion.intersect, including on equality strata. -/
import TensorEngine.Core.Difference
import TensorEngine.Proofs.Core.Exclusion

namespace TensorEngine.Core.Exclusion

open TensorEngine.Rules

private noncomputable def read (r : String → ℝ) (m : Exp) := Exp.val m.axes.toFinset r m

private theorem read_on (r : String → ℝ) (m : Exp) (A : Finset String)
    (h : m.axes.toFinset ⊆ A) : read r m = Exp.val A r m := by
  apply Finset.sum_subset h
  intro a _ ha
  simp [Exp.get_eq_zero_of_not_mem m a (by simpa using ha)]

private theorem read_neg (r : String → ℝ) (m : Exp) :
    read r (Exp.neg m) = -read r m := by
  rw [read_on r _ ((Exp.neg m).axes.toFinset ∪ m.axes.toFinset) Finset.subset_union_left,
    read_on r m _ Finset.subset_union_right, Exp.val_neg]

private theorem read_project (r : String → ℝ) (m t : Exp) :
    read r (project m t) = read r t - (t.get (pivot m) : ℝ) * (read r m / (m.get (pivot m) : ℝ)) := by
  let A := (project m t).axes.toFinset ∪ t.axes.toFinset ∪ m.axes.toFinset
  have h₁ : (project m t).axes.toFinset ⊆ A :=
    fun _ h => Finset.mem_union.mpr (.inl (Finset.mem_union.mpr (.inl h)))
  have h₂ : t.axes.toFinset ⊆ A :=
    fun _ h => Finset.mem_union.mpr (.inl (Finset.mem_union.mpr (.inr h)))
  rw [read_on r (project m t) A h₁, read_on r t A h₂, read_on r m A Finset.subset_union_right,
      project, Exp.val_sub, Exp.val_smul, Rat.cast_div, div_mul_eq_mul_div, mul_div_assoc]

private noncomputable def flatten (m : Exp) (r : String → ℝ) (a : String) : ℝ :=
  r a - if a = pivot m then read r m / (m.get a : ℝ) else 0

private theorem read_flatten (r : String → ℝ) (m t : Exp) :
    read (flatten m r) t = read r (project m t) := by
  rw [read_project]
  unfold read Exp.val flatten
  simp only [mul_sub, Finset.sum_sub_distrib, mul_ite, mul_zero, Finset.sum_ite_eq']
  by_cases h : pivot m ∈ t.axes
  · simp [h, read, Exp.val]
  · simp [h, Exp.get_eq_zero_of_not_mem t _ h]

private theorem flatten_zero (m : Exp) (r : String → ℝ) :
    read (flatten m r) m = 0 := by
  rw [read_flatten, read_project]
  by_cases h : m.get (pivot m) = 0
  · have hn : m.axes.find? (fun a => m.get a != 0) = none := by
      cases he : m.axes.find? (fun a => m.get a != 0) with
      | none => rfl
      | some a =>
        have ha := List.find?_some he
        simp [pivot, he] at h
        simp [h] at ha
    have hz : read r m = 0 := by
      simp [List.find?_eq_none] at hn
      unfold read Exp.val
      apply Finset.sum_eq_zero
      intro a ha
      simp [hn a (List.mem_toFinset.mp ha)]
    simp [hz]
  · rw [mul_div_cancel₀ _ (by exact_mod_cast h), sub_self]

private theorem section_iff (m : Exp) (s : Scale) (r : String → ℝ) :
    Excluded (sectionAt m s) r ↔ Excluded s (flatten m r) := by
  change (∃ g ∈ sectionAt m s, ∀ t ∈ g, 0 < read r t) ↔ ∃ g ∈ s, ∀ t ∈ g, 0 < read (flatten m r) t
  simp [sectionAt, read_flatten]

private theorem strict_iff (m : Exp) (s : Scale) (r : String → ℝ) :
    Excluded (s.map (Exp.neg m :: ·)) r ↔ read r m < 0 ∧ Excluded s r := by
  change (∃ g ∈ s.map (Exp.neg m :: ·), ∀ t ∈ g, 0 < read r t) ↔
    read r m < 0 ∧ ∃ g ∈ s, ∀ t ∈ g, 0 < read r t
  constructor
  · rintro ⟨g, hg, hp⟩
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hg
    obtain ⟨h, ht⟩ := List.forall_mem_cons.mp hp
    exact ⟨by simpa [read_neg] using h, k, hk, ht⟩
  · rintro ⟨h, g, hg, hp⟩
    refine ⟨_, List.mem_map_of_mem hg, List.forall_mem_cons.mpr ⟨?_, hp⟩⟩
    simpa [read_neg] using h

private theorem outside (g : List Exp) (s : Scale) (r : String → ℝ) :
    ¬ Excluded (g :: s) r ↔ (∃ m ∈ g, read r m ≤ 0) ∧ ¬ Excluded s r := by
  simp [Excluded, read]

private theorem search_false {c : Cone} {ps : List (Scale × Scale)} {n}
    (h : searchRemaining c n ps = .ok false) {x : String → ℝ} (hx : ∀ i, 0 ≤ x i) :
    ∀ p ∈ ps, Excluded p.1 (image c x) → Excluded p.2 (image c x) := by
  induction n generalizing ps with
  | zero => cases ps <;> simp_all [searchRemaining]
  | succ n ih =>
    match ps with
    | [] => simp
    | (d, e) :: ps =>
      rw [searchRemaining.eq_def] at h
      cases hi : intersect d c with
      | error msg => simp [hi] at h
      | ok o =>
        cases o with
        | none =>
          simp only [hi] at h
          exact List.forall_mem_cons.mpr ⟨fun hd => (misses hi x hx hd).elim, ih h⟩
        | some w =>
          cases e with
          | nil => simp [hi] at h
          | cons g rest =>
            simp only [hi] at h
            have hb := ih h
            refine List.forall_mem_cons.mpr ⟨?_, fun p hp => hb p (List.mem_append_right _ hp)⟩
            intro hd
            by_contra he
            obtain ⟨⟨m, hm, hm'⟩, hr⟩ := (outside ..).mp he
            rcases hm'.lt_or_eq with hn | hz
            · exact hr (hb _ (List.mem_append_left _ (List.mem_flatMap.mpr ⟨m, hm,
                List.mem_cons_self⟩)) ((strict_iff ..).mpr ⟨hn, hd⟩))
            · have hid : flatten m (image c x) = image c x := by
                funext a
                simp [flatten, hz]
              have hs := hb _ (List.mem_append_left _ (List.mem_flatMap.mpr ⟨m, hm,
                List.mem_cons_of_mem _ List.mem_cons_self⟩)) ((section_iff ..).mpr (hid.symm ▸ hd))
              exact hr (hid ▸ (section_iff ..).mp hs)

private theorem search_true {c : Cone} {ps : List (Scale × Scale)} {n}
    (h : searchRemaining c n ps = .ok true) :
    ∃ p ∈ ps, ∃ r, Excluded p.1 r ∧ ¬ Excluded p.2 r := by
  induction n generalizing ps with
  | zero => cases ps <;> simp [searchRemaining] at h
  | succ n ih =>
    match ps with
    | [] => simp [searchRemaining] at h
    | (d, e) :: ps =>
      rw [searchRemaining.eq_def] at h
      cases hi : intersect d c with
      | error msg => simp [hi] at h
      | ok o =>
        cases o with
        | none =>
          simp only [hi] at h
          obtain ⟨p, hp, he⟩ := ih h
          exact ⟨p, List.mem_cons_of_mem _ hp, he⟩
        | some w =>
          cases e with
          | nil => exact ⟨_, List.mem_cons_self, _, (meets hi).2, by simp [Excluded]⟩
          | cons g rest =>
            simp only [hi] at h
            obtain ⟨p, hp, r, hd, he⟩ := ih h
            rcases List.mem_append.mp hp with hp | hp
            · refine ⟨_, List.mem_cons_self, ?_⟩
              obtain ⟨m, hm, hp⟩ := List.mem_flatMap.mp hp
              simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
              rcases hp with rfl | rfl
              · obtain ⟨hn, hd⟩ := (strict_iff ..).mp hd
                exact ⟨r, hd, (outside ..).mpr ⟨⟨m, hm, hn.le⟩, he⟩⟩
              · exact ⟨flatten m r, (section_iff ..).mp hd, (outside ..).mpr
                  ⟨⟨m, hm, (flatten_zero m r).le⟩, mt (section_iff ..).mpr he⟩⟩
            · exact ⟨p, List.mem_cons_of_mem _ hp, r, hd, he⟩

/-- A waiver covers every required direction generated by c, even a boundary-only reading. -/
theorem remaining_false {c : Cone} {d e : Scale} {n}
    (h : remaining c d e n = .ok false) {x : String → ℝ} (hx : ∀ i, 0 ≤ x i)
    (hd : Excluded d (image c x)) : Excluded e (image c x) :=
  search_false h hx _ List.mem_cons_self hd

/-- A positive answer exhibits a required signed direction outside every exclusion. -/
theorem remaining_true {c : Cone} {d e : Scale} {n}
    (h : remaining c d e n = .ok true) :
    ∃ r, Excluded d r ∧ ¬ Excluded e r := by
  simpa using search_true h

end TensorEngine.Core.Exclusion
