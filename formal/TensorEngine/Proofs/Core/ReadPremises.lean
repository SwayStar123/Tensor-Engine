/- What the terms' moments gate gives and what the norm own-update rows rest on. Not proved: that `rowRun` and
   `attainedRun` call the gate, and that the generated tables are complete (`claims.rests.term_moments`). -/
import TensorEngine.Core.Attained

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

/-- A norm gain's own update rows rest on the product's moments and on the rows' floor attenuation in training. -/
theorem norm_passthrough_premises :
    ∀ r ∈ Generated.readings, r.kind = "norm" → r.direction = "delta" → r.claim = "passthrough" →
      "product change moments" ∈ r.premises ∧ "floored divisor attenuation attained in training" ∈ r.premises := by
  decide +kernel

end TensorEngine.Core.Cert
