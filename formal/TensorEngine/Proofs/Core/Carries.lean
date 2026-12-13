/- What `Cert.carries` gives a lower replay that dropped terms (`Core/Carries.lean`): in each channel it keeps a term
   in, a kept term is a term of the full replay no other term of that channel exceeds, so the dropped terms carry none
   of the channel's scale. Verifies the comparison only, not that the kept terms are summands of the change (trusted,
   as `Expr.dropOver`'s) or the values are the terms' scales at x*. -/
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
  simp only [carries, List.all_eq_true, List.any_eq_true, decide_eq_true_eq, Bool.and_eq_true,
    beq_iff_eq, List.mem_filter] at h
  obtain ⟨t, ht, hch, hle⟩ := h k hk s ⟨hs, by simpa using hc⟩
  exact ⟨t, ht, hch, hle⟩

/-- Where the kept terms are among the full replay's, a kept term of each channel is its full peak. -/
theorem carries_peak {full kept : List (String × Rat)} (h : carries full kept = true) (hsub : ∀ t ∈ kept, t ∈ full)
    {k : String × Rat} (hk : k ∈ kept) :
    ∃ t ∈ kept, t ∈ full ∧ t.1 = k.1 ∧ ∀ s ∈ full, s.1 = k.1 → s.2 ≤ t.2 := by
  have hne : kept.filter (·.1 == k.1) ≠ [] := by
    intro he
    have := List.filter_eq_nil_iff.mp he k hk
    simp at this
  obtain ⟨t, ht, hmax⟩ := exists_peak _ hne
  obtain ⟨htk, htc⟩ := List.mem_filter.mp ht
  have htc : t.1 = k.1 := by simpa using htc
  refine ⟨t, htk, hsub t htk, htc, fun s hs hc => ?_⟩
  obtain ⟨u, hu, huc, hle⟩ := carries_dominates h hk hs hc
  exact Rat.le_trans hle (hmax u (List.mem_filter.mpr ⟨hu, by simp [huc]⟩))

end TensorEngine.Core.Cert
