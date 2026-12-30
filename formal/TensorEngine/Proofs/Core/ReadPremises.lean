/- What the terms' moments gate gives and what the norm own-update rows rest on. Not proved: that `rowRun` and
   `attainedRun` call the gate, and that the generated tables are complete (`claims.rests.term_moments`). -/
import TensorEngine.Core.Attained
import TensorEngine.Proofs.Core.Overlap

namespace TensorEngine.Core.Cert

/-- Where the terms' moments check passes, every claim of `claims` read under a counted sum (any count), and the kind
    of a rule summing a count with no claim, rests on `sumTermMoments`, stated for the derivation and decided
    nowhere. -/
theorem termMomentRests_ok {c : Cert} {kind direction : String} {claims : List String}
    {l : List (String × String)} (h : termMomentRests c kind direction claims = .ok l) {read : String}
    (hr : read ∈ countedReads kind direction claims) :
    c.statedAny Generated.sumTermMoments = true ∧ (c.decided.lookup Generated.sumTermMoments).isNone = true ∧
      (read, Generated.sumTermMoments) ∈ l := by
  unfold termMomentRests at h
  split at h
  · next hn => simp [hn] at hr
  · next claim rest hn =>
    split at h
    · next hs =>
      simp only [Bool.and_eq_true] at hs
      injection h with h
      subst h
      exact ⟨hs.1, hs.2, List.mem_map.2 ⟨read, hn ▸ hr, rfl⟩⟩
    · simp at h

/-- The consumer check shared by gradient replay and update attainment covers each live
    use, even for an obligation from an edge shared with another parameter. -/
theorem momentChecks_sound {c : Cert} {p : String} {ps : List Source}
    (h : momentChecks c p ps = true) (hr : Generated.sumTermMoments ∈ ps.map (·.premise))
    {g : GOp} (hg : g ∈ c.ops) (hp : g.param = some p) (hl : g.live = true) :
    c.statedFor g.out Generated.sumTermMoments = true := by
  obtain ⟨src, hs, he⟩ := List.mem_map.mp hr
  have ha : ps.any (·.premise == Generated.sumTermMoments) = true :=
    List.any_eq_true.mpr ⟨src, hs, by simp [he]⟩
  simp only [momentChecks, ha, Bool.not_true, Bool.or_false, Bool.or_eq_true, Bool.not_eq_true', ← Bool.not_eq_true,
    Overlap.members_iff] at h
  rcases h with glob | loc
  · simp only [Cert.statedFor, glob, Bool.true_or]
  · have mem : (Generated.sumTermMoments, g.out) ∈ c.statedAt := by
      apply Classical.byContradiction
      intro hn
      apply loc
      refine List.mem_filterMap.mpr ⟨g, List.mem_filter.mpr ⟨hg, ?_⟩, hp⟩
      simp only [hl, Bool.true_and, Bool.not_eq_true', ← Bool.not_eq_true, Overlap.members_iff]
      rintro hm
      obtain ⟨⟨a, b⟩, hm, hb⟩ := List.mem_map.mp hm
      obtain ⟨hm, eq⟩ := List.mem_filter.mp hm
      have ha : a = Generated.sumTermMoments := beq_iff_eq.mp eq
      apply hn
      rw [← ha, ← hb]
      exact hm
    have hw : wholePremises.contains Generated.sumTermMoments = false := by decide
    simp only [Cert.statedFor, hw, Bool.not_false, Bool.true_and, Bool.or_eq_true, List.contains_iff_mem]
    exact .inr mem

/-- A norm gain's own update rows rest on the product's moments and on the rows' floor attenuation in training. -/
theorem norm_passthrough_premises :
    ∀ r ∈ Generated.readings, r.kind = "norm" → r.direction = "delta" → r.claim = "passthrough" →
      "product change moments" ∈ r.premises ∧ "floored divisor attenuation attained in training" ∈ r.premises := by
  decide +kernel

end TensorEngine.Core.Cert
