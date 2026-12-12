/- A change used by an inherited row has a derivation by recipe terms, not just an LP upper bound. -/
import TensorEngine.Core.Change
import TensorEngine.Proofs.Core.Divisor

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

variable {c : Cert} {rs : List Replay} {lower : Lower} {known : List Change}
  {j i : ℕ} {g : GOp} {p : Row × Row} {b : Change} {holds : String → Prop}

/-- One pair of a lower replay, including the premises used to count it. -/
def AttainedPair (holds : String → Prop) (lower : Lower) (c : Cert) (rs : List Replay) (j : ℕ)
    (g : GOp) (channels : List String) (p : Row × Row) : Prop :=
  (holds cancellationPremise ∨ soleChange c rs j = true) ∧
  ∃ k ∈ changeCalls c j, ∃ call rp, c.calls[k]? = some call ∧ lower k call = .ok rp ∧
    liveUpdate c k = false ∧ rp.attained = true ∧ deltaAttained c g rp = true ∧
    (∀ pair ∈ restsOn c j rp.witnessClaims, holds pair.2) ∧
    ∃ t ∈ inChannels channels rp, operandRows c [] t = some p

private theorem attained_pair {channels : List String}
    (premises : ∀ n, statedFact c n = true → holds n)
    (h : p ∈ changePairs lower c rs j g channels) : AttainedPair holds lower c rs j g channels p := by
  unfold changePairs at h
  split at h
  · cases h
  · rename_i ok
    refine ⟨?_, ?_⟩
    · by_cases hc : statedFact c cancellationPremise = true
      · exact Or.inl (premises _ hc)
      · exact Or.inr (by simpa [hc] using ok)
    obtain ⟨k, hk, hp⟩ := List.mem_flatMap.mp h
    split at hp
    · cases hp
    · rename_i rp hr
      obtain ⟨call, hcall, hr⟩ := Option.bind_eq_some_iff.mp hr
      cases he : lower k call with
      | error => simp [he, Except.toOption] at hr
      | ok r =>
        simp only [he, Except.toOption, Option.some.injEq] at hr
        subst r
        split at hp
        · cases hp
        · rename_i ok
          simp only [Bool.not_eq_true, Bool.or_eq_false_iff, Bool.not_eq_false', Option.isSome_eq_false_iff,
            Option.isNone_iff_eq_none] at ok
          obtain ⟨⟨⟨hl, ha⟩, hd⟩, hs⟩ := ok
          refine ⟨k, hk, call, rp, hcall, he, hl, ha, hd, ?_, List.mem_filterMap.mp hp⟩
          intro pair hm
          apply premises
          unfold unstated at hs
          have hv := List.find?_eq_none.mp (Option.map_eq_none_iff.mp hs) _ hm
          simp [statedFact]
          simp at hv
          exact ⟨hv.1, fun _ y hm he => hv.2 y (he.symm ▸ hm)⟩

/-- All positive input changes have their own derivation. A stream entry has at most one summand,
    and no direct or transitive read of that stream. The premises are about the model, not the LP. -/
inductive ChangeAtLeast (holds : String → Prop) (lower : Lower) (c : Cert) (rs : List Replay) : Change → Prop where
  | op (j : ℕ) (g : GOp) (i : ℕ) (p : Row × Row) (x : ℕ → ℚ) (sources : List String)
      (hg : c.ops[j]? = some g) (ho : changeOwner c g i = true)
      (stream : g.stream ≠ "" → holds grownPremise ∧ singleSummand c g.stream = true ∧ g.stream ∈ sources)
      (pair : AttainedPair holds lower c rs j g (channelsOf (c.vars.getD i ("", "")).1) p)
      (prior : List Change) (previous : ∀ a ∈ prior, ChangeAtLeast holds lower c rs a)
      (reads : ∀ e ∈ pairForm p,
        (parameterRead c e.1 = true ∧ x e.1 = c.lp.at e.1) ∨
        (∃ t, c.vars[e.1]? = some ("F", t) ∧ ScaleAt (unassisted c) (rs.map (statedReplay c)) t (x e.1)) ∨
        (0 < e.2 ∧ ∃ deps, g.stream ∉ deps ∧ deps ⊆ sources ∧
          ⟨e.1, x e.1, deps⟩ ∈ prior)) :
      ChangeAtLeast holds lower c rs ⟨i, valueAt x p, sources⟩

private theorem best_mem (h : bestChange known i = some b) : b ∈ known ∧ b.index = i := by
  obtain ⟨_, _, he⟩ := Option.bind_eq_some_iff.mp h
  simpa using List.mem_filter.mp (List.mem_of_find?_eq_some he)

private theorem step_sound (premises : ∀ n, statedFact c n = true → holds n)
    (ih : ∀ a ∈ known, ChangeAtLeast holds lower c rs a) (hg : c.ops[j]? = some g)
    (h : b ∈ changeStep lower c rs (attainedScales c rs) known j g) : ChangeAtLeast holds lower c rs b := by
  obtain ⟨i, _, hb⟩ := List.mem_flatMap.mp h
  split at hb
  · cases hb
  · rename_i ho
    simp only [Bool.not_eq_true', Bool.not_eq_false] at ho
    obtain ⟨p, hp, hb⟩ := List.mem_filterMap.mp hb
    cases hc : checkReads c (attainedScales c rs) (pairForm p) with
    | error => simp [hc, guard, Except.toOption] at hb
    | ok u =>
      simp [hc, guard, Except.toOption, Option.bind_eq_some_iff] at hb
      obtain ⟨hr, rfl⟩ := hb
      refine .op j g i p _ _ hg ho ?_ (attained_pair premises hp) known ih ?_
      · intro nonempty
        have ne : g.stream.isEmpty ≠ true := fun h => nonempty (String.isEmpty_iff.mp h)
        simp only [changeOwner, Bool.and_eq_true, Option.any_eq_true] at ho
        obtain ⟨_, ⟨k, _⟩, _, ok⟩ := ho
        simp only [ne] at ok
        change ((k == "S" || k == "Sprop") && statedFact c grownPremise && singleSummand c g.stream) = true at ok
        simp only [Bool.and_eq_true] at ok
        obtain ⟨⟨_, hst⟩, hsum⟩ := ok
        exact ⟨premises _ hst, hsum, by simp [changeSources, String.isEmpty_iff, nonempty]⟩
      intro e he
      have hread := hr e.1 e.2 he
      change changeRead c known g.stream e = true at hread
      unfold changeRead at hread
      by_cases hpar : parameterRead c e.1 = true
      · left
        refine ⟨hpar, ?_⟩
        simp only [changePoint, hpar, Bool.true_or, ite_true, scalePoint, scaleRead]
        split
        · rename_i t hv
          simp [parameterRead, hv, free] at hpar
        · rfl
      right
      by_cases hf : ((c.vars[e.1]?).any (·.1 == "F")) = true
      · left
        simp only [Option.any_eq_true] at hf
        obtain ⟨⟨k, t⟩, hv, hk⟩ := hf
        change (k == "F") = true at hk
        obtain rfl := beq_iff_eq.mp hk
        refine ⟨t, hv, ?_⟩
        simp only [changePoint, hv, Option.any_some, beq_self_eq_true, Bool.or_true, ite_true]
        exact scales_sound (checked_scale hc he hv)
      right
      simp only [hpar, hf, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq, Option.any_eq_true,
        Bool.not_eq_true'] at hread
      obtain ⟨hpos, a, ha, hn⟩ := hread
      obtain ⟨hm, hi⟩ := best_mem ha
      refine ⟨hpos, a.streams, by simpa using hn, ?_, ?_⟩
      · intro s hs
        have hmem : s ∈ (pairForm p).flatMap (fun (i, _) =>
            ((bestChange known i).map (·.streams)).getD []) :=
          List.mem_flatMap.mpr ⟨e, he, by simp [ha, hs]⟩
        unfold changeSources
        split <;> simp [hmem]
      · have hx : changePoint c (attainedScales c rs) known e.1 = a.value := by
          simp [changePoint, hpar, hf, ha]
        rw [hx, ← hi]
        exact hm

theorem changesAt_sound (premises : ∀ n, statedFact c n = true → holds n)
    (h : b ∈ changesAt lower c rs) : ChangeAtLeast holds lower c rs b := by
  suffices ∀ b ∈ changesAt lower c rs, ChangeAtLeast holds lower c rs b from this _ h
  unfold changesAt
  refine List.foldlRecOn (motive := fun bs : List Change => ∀ b ∈ bs, ChangeAtLeast holds lower c rs b)
    _ _ (by simp) ?_
  intro known ih j _
  cases hg : c.ops[j]? with
  | none => exact ih
  | some g =>
    intro a ha
    rcases List.mem_append.mp ha with hm | hm
    · exact ih _ hm
    · exact step_sound premises ih hg hm

/-- A successful inherited check has a change derivation meeting each forward alternative. -/
theorem inheritedMet_sound {fs : List Exp} (premises : ∀ n, statedFact c n = true → holds n)
    (h : inheritedMet c (changesAt lower c rs) g fs = true) :
    ∀ f ∈ fs, ∃ r, termRow c.axis (f.sub g.budget) [] = some r ∧
      ∃ ch ∈ ["prop", "prop_grown"], ∃ a : Change, varOf c ("D" ++ ch) g.out = some a.index ∧
        ChangeAtLeast holds lower c rs a ∧ residual r c.lp.at ≤ a.value := by
  simp only [inheritedMet, List.all_eq_true, List.any_eq_true, Option.any_eq_true, decide_eq_true_eq] at h
  intro f hf
  obtain ⟨r, hr, ch, hch, i, hi, a, ha, hle⟩ := h f hf
  obtain ⟨hm, he⟩ := best_mem ha
  exact ⟨r, hr, ch, hch, a, by rw [he, hi], changesAt_sound premises hm, hle⟩

end TensorEngine.Core.Cert
