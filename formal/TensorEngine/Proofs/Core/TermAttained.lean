/- The per-term attainment decision (`Core/TermAttained.lean`, the engine's `core.attained_terms`): `attained` holds
   for a term exactly where it has a factor and each factor has a claim with, at the term's role, a row of the
   attainment table in some variant of the op and, in every variant with such a row, a row the table attains whose
   structural conditions the op meets and none of whose premises fails there. -/
import TensorEngine.Core.TermAttained

namespace TensorEngine.Core.TermAttained

/-- `r` is an attaining row of claim `c` at role `role` in variant `v` at site `s`. -/
def Attains (s : Site) (c role v : String) (r : Generated.Reading) : Prop :=
  r.kind = s.kind ∧ r.direction = s.direction ∧ r.claim = c ∧ r.role = role ∧ r.variant = v ∧ r.attained = true ∧
    (∀ x ∈ r.structural, x ∈ s.meets) ∧ ∀ p ∈ r.premises, p ∉ s.fails

/-- `r` is a row of claim `c` at role `role` in variant `v` at site `s`. -/
def Lists (s : Site) (c role v : String) (r : Generated.Reading) : Prop :=
  r.kind = s.kind ∧ r.direction = s.direction ∧ r.claim = c ∧ r.role = role ∧ r.variant = v

theorem lists_iff (s : Site) (c role v : String) (r : Generated.Reading) :
    s.lists c role v r = true ↔ Lists s c role v r := by
  simp [Site.lists, Lists, and_assoc]

theorem grants_iff (s : Site) (r : Generated.Reading) :
    s.grants r = true ↔ r.attained = true ∧ (∀ x ∈ r.structural, x ∈ s.meets) ∧ ∀ p ∈ r.premises, p ∉ s.fails := by
  simp [Site.grants, and_assoc]

theorem reached_iff (s : Site) (c role : String) :
    reached s c role = true ↔
      (∃ v ∈ s.variants, ∃ r ∈ Generated.readings, Lists s c role v r) ∧
      ∀ v ∈ s.variants, (∃ r ∈ Generated.readings, Lists s c role v r) →
        ∃ r ∈ Generated.readings, Attains s c role v r := by
  simp only [reached, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff_exists_mem, List.mem_filter,
    List.all_eq_true, List.any_eq_true, lists_iff, grants_iff]
  constructor
  · rintro ⟨⟨v, hv, r, hr, hl⟩, h⟩
    refine ⟨⟨v, hv, r, hr, hl⟩, fun w hw hl' => ?_⟩
    obtain ⟨q, hq, ⟨k, d, cl, ro, va⟩, a, st, pr⟩ := h w ⟨hw, hl'⟩
    exact ⟨q, hq, k, d, cl, ro, va, a, st, pr⟩
  · rintro ⟨⟨v, hv, r, hr, hl⟩, h⟩
    refine ⟨⟨v, hv, r, hr, hl⟩, fun w ⟨hw, hl'⟩ => ?_⟩
    obtain ⟨q, hq, k, d, cl, ro, va, a, st, pr⟩ := h w hw hl'
    exact ⟨q, hq, ⟨k, d, cl, ro, va⟩, a, st, pr⟩

/-- Term `t` is decided attained exactly where it has a factor and every factor has a claim reached at `t`'s role:
    listed there in some variant, and attained there in each variant that lists it. -/
theorem attained_iff (s : Site) (t : Term) :
    attained s t = true ↔ t.factors ≠ [] ∧ ∀ cs ∈ t.factors, ∃ c ∈ cs,
      (∃ v ∈ s.variants, ∃ r ∈ Generated.readings, Lists s c t.role v r) ∧
      ∀ v ∈ s.variants, (∃ r ∈ Generated.readings, Lists s c t.role v r) →
        ∃ r ∈ Generated.readings, Attains s c t.role v r := by
  simp only [attained, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff_exists_mem,
    List.all_eq_true, List.any_eq_true, reached_iff]
  refine and_congr ⟨fun ⟨x, hx⟩ h => by simp [h] at hx, List.exists_mem_of_ne_nil _⟩ Iff.rfl

end TensorEngine.Core.TermAttained
