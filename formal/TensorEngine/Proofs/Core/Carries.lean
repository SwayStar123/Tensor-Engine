/- What `Cert.carries` gives a lower replay that dropped terms (`Core/Carries.lean`): no kept term is above every full
   term of its channel, and in each channel the kept terms have a term in, a kept term is at least every full term of
   it, so the dropped terms carry none of the channel's scale. Verifies the comparison only, not that
   the kept terms are summands of the change (trusted, as `Expr.dropOver`'s) or the values are the terms' scales at
   x*. -/
import TensorEngine.Core.Carries

namespace TensorEngine.Core.Cert

/-- A nonempty list has an entry no entry exceeds. -/
theorem exists_peak : ∀ l : List (String × Rat), l ≠ [] → ∃ t ∈ l, ∀ u ∈ l, u.2 ≤ t.2
  | [], h => absurd rfl h
  | [a], _ => ⟨a, List.mem_singleton_self a, fun u hu => by rw [List.mem_singleton.mp hu]; exact Rat.le_refl⟩
  | a :: b :: l, _ => by
    obtain ⟨t, ht, hmax⟩ := exists_peak (b :: l) (List.cons_ne_nil b l)
    by_cases h : a.2 ≤ t.2
    · exact ⟨t, List.mem_cons_of_mem a ht, fun u hu => by
        rcases List.mem_cons.mp hu with rfl | hu
        · exact h
        · exact hmax u hu⟩
    · exact ⟨a, List.mem_cons_self, fun u hu => by
        rcases List.mem_cons.mp hu with rfl | hu
        · exact Rat.le_refl
        · exact Rat.le_trans (hmax u hu) (Rat.le_of_lt (Rat.not_le.mp h))⟩

/-- Every full term of a kept term's channel is at most some kept term of it. -/
theorem carries_dominates {full kept : List (String × Rat)} (h : carries full kept = true) {k s : String × Rat}
    (hk : k ∈ kept) (hs : s ∈ full) (hc : s.1 = k.1) : ∃ t ∈ kept, t.1 = k.1 ∧ s.2 ≤ t.2 := by
  simp only [carries, Bool.and_eq_true, List.all_eq_true, List.any_eq_true, decide_eq_true_eq,
    beq_iff_eq, List.mem_filter] at h
  obtain ⟨t, ht, hch, hle⟩ := h.2 k hk s ⟨hs, by simpa using hc⟩
  exact ⟨t, ht, hch, hle⟩

/-- No kept term is above every full term of its channel. -/
theorem carries_kept {full kept : List (String × Rat)} (h : carries full kept = true) :
    ∀ t ∈ kept, ∃ u ∈ full, u.1 = t.1 ∧ t.2 ≤ u.2 := by
  simp only [carries, Bool.and_eq_true, List.all_eq_true, List.any_eq_true, decide_eq_true_eq,
    beq_iff_eq] at h
  intro t ht
  obtain ⟨u, hu, hch, hle⟩ := h.1 t ht
  exact ⟨u, hu, hch, hle⟩

/-- A kept term of each channel the kept terms have a term in is that channel's full peak: at least every full term
    of it and at most one. -/
theorem carries_peak {full kept : List (String × Rat)} (h : carries full kept = true) {k : String × Rat}
    (hk : k ∈ kept) :
    ∃ t ∈ kept, t.1 = k.1 ∧ (∃ u ∈ full, u.1 = k.1 ∧ t.2 ≤ u.2) ∧ ∀ s ∈ full, s.1 = k.1 → s.2 ≤ t.2 := by
  have hne : kept.filter (·.1 == k.1) ≠ [] := by
    intro he
    have := List.filter_eq_nil_iff.mp he k hk
    simp at this
  obtain ⟨t, ht, hmax⟩ := exists_peak _ hne
  obtain ⟨htk, htc⟩ := List.mem_filter.mp ht
  have htc : t.1 = k.1 := by simpa using htc
  obtain ⟨u, hu, huc, hle⟩ := carries_kept h t htk
  refine ⟨t, htk, htc, ⟨u, hu, huc.trans htc, hle⟩, fun s hs hc => ?_⟩
  obtain ⟨w, hw, hwc, hle⟩ := carries_dominates h hk hs hc
  exact Rat.le_trans hle (hmax w (List.mem_filter.mpr ⟨hw, by simp [hwc]⟩))

end TensorEngine.Core.Cert
