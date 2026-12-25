/- What a certified step coefficient (`Core/Step.lean`, a `coef ... certified` report line) rests on. `coefVerdict`
   certifies only a derived value equal to the stated one, every variable in its `vars` settled, its step claims
   credited exact and its backward rows' from above, a reading-carried or what-if-accepted claim aside
   (`coefVerdict_sound`, `Derived.uncredited_sound`); a rejected one's report lines are its rejection
   (`coefLines_rejected`). The backward gradients are the least values meeting the rows that rebuilt and the loss seeds
   (`sweep_least`). Not proved: that the rebuilt rows are the engine's (the generated rules are trusted, as in
   `Core/Cert.lean`), `rowRun`'s premise and attainment checks, that `vars` lists every variable read, that a row
   which did not rebuild cannot reach a certified gradient (`gradOf` refuses every such row above the parameter's
   uses), nor the claims themselves (`Generated/Credit.lean` credits those). -/
import TensorEngine.Core.Step
import TensorEngine.Proofs.Core.MaxPlus

namespace TensorEngine.Core.Cert

/-- A certified coefficient was re-derived at the stated value, reads only settled variables and has no uncredited
    claim. -/
theorem coefVerdict_sound {c : Cert} {settled : List Nat} {refusal : Nat → Rejection} {stated : Rat}
    {r : Checked Derived} (h : coefVerdict c settled refusal stated r = none) :
    ∃ d, r = .ok d ∧ d.value = stated ∧ (∀ i ∈ d.vars, i ∈ settled) ∧ d.uncredited c = none := by
  cases r with
  | error e => simp [coefVerdict] at h
  | ok d =>
    simp only [coefVerdict] at h
    split at h
    · simp at h
    · next hv =>
      split at h
      · simp at h
      · next hf =>
        refine ⟨d, rfl, by simpa using hv, fun i hi => ?_, h⟩
        have := List.find?_eq_none.mp hf i hi
        simpa using this

/-- No uncredited claim: each backward-row claim is credited from above and each step claim exact, for the
    coefficient's ops on its premises, unless a reading carries it or a what-if accepts it. -/
theorem Derived.uncredited_sound {c : Cert} {d : Derived} (h : d.uncredited c = none) :
    (∀ name ∈ d.rows, Generated.readingsAt.any (·.1 == name) = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .upper d.ops (d.premises.map (·.premise)) name = none) ∧
    ∀ name ∈ d.claims, Generated.readingsAt.any (·.1 == name) = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .exact d.ops (d.premises.map (·.premise)) name = none := by
  unfold Derived.uncredited at h
  rw [List.findSome?_eq_none_iff] at h
  have key : ∀ name side, (name, side) ∈ d.rows.map (·, Generated.Side.upper) ++ d.claims.map (·, Generated.Side.exact) →
      Generated.readingsAt.any (·.1 == name) = true ∨ c.accepts s!"credit {name}" = true ∨
        creditFault c side d.ops (d.premises.map (·.premise)) name = none := by
    intro name side hm
    have := h (name, side) hm
    simp only at this
    by_cases hr : Generated.readingsAt.any (·.1 == name) = true
    · exact Or.inl hr
    by_cases ha : c.accepts s!"credit {name}" = true
    · exact Or.inr (Or.inl ha)
    · refine Or.inr (Or.inr ?_)
      have hcond : (Generated.readingsAt.any (·.1 == name) || c.accepts s!"credit {name}") = false := by
        simp only [Bool.not_eq_true] at hr ha
        simp [hr, ha]
      simpa [hcond] using this
  exact ⟨fun name hn => key name _ (List.mem_append_left _ (List.mem_map.mpr ⟨name, hn, rfl⟩)),
         fun name hn => key name _ (List.mem_append_right _ (List.mem_map.mpr ⟨name, hn, rfl⟩))⟩

/-- A rejected coefficient's report lines are its rejection and blocker: never a certified line. -/
theorem coefLines_rejected {s : Solved} {rs : List Replay} {solve : List Source} {ss : Scales} {w : Swept}
    {kind p : String} {stated : Rat} {why : Rejection}
    (h : coefVerdict s.cert s.settled s.refusal stated (derive s.cert rs ss w kind p) = some why) :
    coefLines s rs solve ss w (kind, p, stated) = rejectedLines kind p why := by
  simp only [coefLines, h]

/-- A swept backward pass's gradients meet every rebuilt row and seed, and are at most any other values that do. -/
theorem sweep_least {c : Cert} {ss : Scales} {v : MaxPlus.Values} (h : (sweep c ss).values = some v) :
    MaxPlus.holds (edgesOf (sweep c ss).names (sweep c ss).sent) (seedsOf c (sweep c ss).names) v = true ∧
    ∀ w, MaxPlus.holds (edgesOf (sweep c ss).names (sweep c ss).sent) (seedsOf c (sweep c ss).names) w = true →
      MaxPlus.Below v w :=
  ⟨MaxPlus.solve_holds h, fun _ hw => MaxPlus.solve_least h hw⟩

end TensorEngine.Core.Cert
