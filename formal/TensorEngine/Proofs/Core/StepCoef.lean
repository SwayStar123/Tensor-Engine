/- What a certified step coefficient (`Core/StepCoef.lean`, a `coef ... certified` report line) rests on. `coefVerdict`
   certifies only a derived value equal to the stated one, every variable in its `vars` settled, its step claims
   credited exact and its backward rows' from above, a reading-carried or what-if-accepted claim aside
   (`coefVerdict_sound`, `Derived.uncredited_sound`); a rejected one's report lines are its rejection
   (`coefLines_rejected`). The backward gradients are the least values meeting the rows that rebuilt and the loss seeds
   (`sweep_least`). The step lines do not depend on the point's exact-minimum coordinates (`stepLines_minima`: the
   solve's verdicts, steps and pins and the certificate's other fields, its limit mask among them, held fixed), so
   `vars` lists no minimum. A re-derived gradient's lookup-led averages read from both sides have a lookup reaching
   their normed sum's replayed forward scale (`gradOf_led`, `ledFault_sound`). For a carry,
   `gradOf_stream_bound` checks the accumulated upper separately, without any average lower law. Not proved: that `c.needed d.ops` covers every two-sided decision the
   gradient or its scales use, that `ss[x]` bounds the sum's true scale, the Gram law's link to the lookups' scale,
   that they equal the lines re-derived at `x*` itself, minima uncleared; that the rebuilt rows are the
   engine's (the generated rules are trusted, as in `Core/Cert.lean`), `rowRun`'s premise and attainment checks, that
   `vars` lists every other variable read (`readVars`), that a row which did not rebuild cannot reach a certified
   gradient (`gradOf` refuses every such row above the parameter's uses), nor the claims themselves
   (`Generated/Credit.lean` credits those). -/
import TensorEngine.Core.StepCoef
import TensorEngine.Proofs.Core.Divisor
import TensorEngine.Proofs.Core.MaxPlus

namespace TensorEngine.Core.Cert

/-- A certified coefficient was stated at the derived value, reads only settled variables and has no uncredited
    claim. -/
theorem coefVerdict_sound {c : Cert} {settled : List Nat} {refusal : Nat → Rejection} {stated : Option Rat}
    {r : Checked Derived} (h : coefVerdict c settled refusal stated r = none) :
    ∃ d, r = .ok d ∧ stated = some d.value ∧ (∀ i ∈ d.vars, i ∈ settled) ∧ d.uncredited c = none := by
  simp only [coefVerdict] at h
  split at h
  · simp at h
  · cases r with
    | error e => simp at h
    | ok d =>
      simp only at h
      split at h
      · simp at h
      · next hv =>
        split at h
        · simp at h
        · next hf =>
          have hs : some d.value = stated := by simpa using hv
          refine ⟨d, rfl, hs.symm, fun i hi => ?_, h⟩
          have := List.find?_eq_none.mp hf i hi
          simpa using this

/-- No uncredited claim: each backward-row claim is credited from above and each step claim exact, for the
    coefficient's ops on its premises, unless a reading carries it or a what-if accepts it. -/
theorem Derived.uncredited_sound {c : Cert} {d : Derived} (h : d.uncredited c = none) :
    (∀ name ∈ d.rows, claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .upper d.ops (d.premises.map (·.premise)) name = none) ∧
    ∀ name ∈ d.claims, claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .exact d.ops (d.premises.map (·.premise)) name = none := by
  unfold Derived.uncredited at h
  rw [List.findSome?_eq_none_iff] at h
  have key : ∀ name side, (name, side) ∈ d.rows.map (·, Generated.Side.upper) ++ d.claims.map (·, Generated.Side.exact) →
      claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
        creditFault c side d.ops (d.premises.map (·.premise)) name = none := by
    intro name side hm
    have := h (name, side) hm
    simp only at this
    by_cases hr : claimless name = true
    · exact Or.inl hr
    by_cases ha : c.accepts s!"credit {name}" = true
    · exact Or.inr (Or.inl ha)
    · refine Or.inr (Or.inr ?_)
      have hcond : (claimless name || c.accepts s!"credit {name}") = false := by
        simp only [Bool.not_eq_true] at hr ha
        simp [hr, ha]
      simpa [hcond] using this
  exact ⟨fun name hn => key name _ (List.mem_append_left _ (List.mem_map.mpr ⟨name, hn, rfl⟩)),
         fun name hn => key name _ (List.mem_append_right _ (List.mem_map.mpr ⟨name, hn, rfl⟩))⟩

/-- A rejected coefficient's report lines are its rejection and blocker: never a certified line. -/
theorem coefLines_rejected {s : Solved} {rs : List Replay} {solve : List Source} {ss : Scales} {w : Swept}
    {kind p : String} {stated : Option Rat} {why : Rejection}
    (h : coefVerdict s.cert s.settled s.refusal stated (derive s.cert rs ss w kind p) = some why) :
    coefLines s rs solve ss w (kind, p, stated) = rejectedLines kind p why := by
  simp only [coefLines, h]

/-- A swept backward pass's gradients meet every rebuilt row and seed, and are at most any other values that do. -/
theorem sweep_least {c : Cert} {ss : Scales} {v : MaxPlus.Values} (h : (sweep c ss).values = some v) :
    MaxPlus.holds (edgesOf (sweep c ss).names (sweep c ss).sent) (seedsOf c (sweep c ss).names) v = true ∧
    ∀ w, MaxPlus.holds (edgesOf (sweep c ss).names (sweep c ss).sent) (seedsOf c (sweep c ss).names) w = true →
      MaxPlus.Below v w :=
  ⟨MaxPlus.solve_holds h, fun _ hw => MaxPlus.solve_least h hw⟩

/-- A gradient that re-derives passed `ledFault` on the ops whose rows it reads. -/
theorem gradOf_led {c : Cert} {rs : List Replay} {ss : Scales} {w : Swept} {p : String} {d : Derived}
    (h : gradOf c rs ss w p = .ok d) : ledFault c rs ss d.ops = none := by
  unfold gradOf at h
  cases hr : gradRows c rs ss w p with
  | error e => simp [hr, bind, Except.bind] at h
  | ok d' =>
    cases hf : ledFault c rs ss d'.ops with
    | none =>
      simp [hr, hf, bind, Except.bind, pure, Except.pure] at h
      exact h ▸ hf
    | some why => simp [hr, hf, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h

/-- Every free multiplier of a step's needed writes is among the listed reads,
    including multipliers absent from the returned forward terms. -/
theorem writeFactor_reads {c : Cert} {g : GOp} {f : Rat} {outs : List String}
    (hu : g.out ∈ c.needed outs) (hf : writeFactor c g = some f) (hfree : g.factor = some none)
    (rs : List Replay) (ex : List (String × Exact)) :
    ∃ i, varOf c "alpha" g.out = some i ∧ i ∈ readVars c rs ex outs ∧ c.lp.at i = f := by
  simp only [writeFactor, hfree, bind, Option.bind_some, Option.bind_eq_some_iff, pure, Option.some.injEq] at hf
  obtain ⟨i, hi, rfl⟩ := hf
  obtain ⟨hlt, hv, _⟩ := Array.findIdx?_eq_some_iff_getElem.mp hi
  have he : c.vars[i]? = some ("alpha", g.out) := by
    rw [Array.getElem?_eq_getElem hlt]
    simp only [Bool.and_eq_true, beq_iff_eq] at hv
    exact congrArg some (Prod.ext hv.1 hv.2)
  refine ⟨_, hi, List.mem_filter.mpr ⟨List.mem_range.mpr hlt, ?_⟩, rfl⟩
  simp [he, free, Cert.minimum, hu]

/-- At every needed stream lead of a successful gradient, a lookup covers the
    depth-summed model. The only model hypothesis is the local upper laws; neither
    recipe success nor any downstream lower law is assumed. -/
theorem gradOf_stream_bound {c : Cert} {rs : List Replay} {ss : Scales} {w : Swept}
    {p : String} {d : Derived} {j : Nat} {g : GOp} {los : List String} {carry : Dependence.Carry}
    (h : gradOf c rs ss w p = .ok d) (hg : c.ops[j]? = some g)
    (hc : carry ∈ c.streams) (hl : c.leads.getD j none = some (carry.output, los))
    (hn : g.out ∈ c.needed d.ops) (ha : c.divisorAverage j = some true) :
    ∃ o ∈ los, ∃ s, (c.ops.find? (·.out == o)).bind c.lookupScale = some s ∧
      ∀ T, DepthLaws c rs (c.needed d.ops) T → T carry.output ≤ s := by
  obtain ⟨_, _, _, hb, o, ho, s, hs, hle⟩ := ledFault_sound (gradOf_led h) hg hl hn ha
  obtain ⟨_, hu, hq⟩ := hb carry hc rfl
  exact ⟨_, ho, _, hs, fun _ law => (hu.covers law).trans (hq.trans hle)⟩

/-- `c` at another point `x`. -/
def atPoint (c : Cert) (x : List Rat) : Cert := { c with lp := { c.lp with point := x } }

/-- Points that agree off the exact minima clear to one certificate. -/
theorem offMinima_atPoint {c : Cert} {x : List Rat}
    (h : ∀ i < c.vars.size, c.minimum i = false → x.getD i 0 = c.lp.at i) :
    (atPoint c x).offMinima = c.offMinima := by
  simp only [Cert.offMinima, atPoint]
  congr 2
  refine List.map_congr_left fun i hi => ?_
  have hi := List.mem_range.mp hi
  by_cases hm : c.minimum i = true
  · simp [Cert.minimum] at hm ⊢
    simp [hm]
  · have := h i hi (by simpa using hm)
    simp only [Bool.not_eq_true] at hm
    simp [Cert.minimum, Solver.Certificate.at] at hm this ⊢
    simp [hm, this]

/-- The step lines read no exact minimum: they are the same at every point that agrees with `x*` off the minima. -/
theorem stepLines_minima {s : Solved} {solve : List Source} {x : List Rat}
    (h : ∀ i < s.cert.vars.size, s.cert.minimum i = false → x.getD i 0 = s.cert.lp.at i) :
    stepLines { s with cert := atPoint s.cert x } solve = stepLines s solve := by
  have hc := offMinima_atPoint h
  simp only [stepLines] at hc ⊢
  rw [hc]
  rfl

end TensorEngine.Core.Cert
