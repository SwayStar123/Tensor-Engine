/- What a certified step coefficient (`Core/StepCoef.lean`, a `coef ... certified` report line) rests on. `coefVerdict`
   certifies only a derived value equal to the stated one, every variable in its `vars` settled, its step claims
   credited exact and its backward rows' from above, a reading-carried or what-if-accepted claim aside
   (`coefVerdict_sound`, `Derived.uncredited_sound`); a rejected one's report lines are its rejection
   (`coefLines_rejected`). The backward gradients are the least values meeting the rows that rebuilt and the loss seeds
   (`sweep_least`). The step lines do not depend on the point's exact-minimum coordinates (`stepLines_minima`: the
   solve's verdicts, steps and pins and the certificate's other fields, its limit mask among them, held fixed).
   The `readVars` filter excludes minima from the gradient's conservative support. The gate covers
   the whole sweep, not just retained edges. Every successful gradient rechecks all two-sided leads at their sums' replayed
   scales; a certified gradient settles their lookup variables (`gradOf_led`, `ledFault_sound`, `stepLines_grad`).
   The lead decisions and lookup powers are unchanged by clearing (`coreAverage_offMinima`, `lookupScale_offMinima`).
   Under local row laws the scale is exact (`led_scale`); the lookup share and Gram lower bound are
   `led_gram_scale`'s under the Gram law. Still trusted: the row laws, realization of the table and factor
   powers, and the per-position leading RMS upper bound at the row exponent. The lines equal the lines re-derived at `x*` itself if forward
   terms and exact forms use only in-range non-minimum variables (`stepLines_uncleared`). Not proved: that
   this syntactic condition follows from parsing; that the rebuilt rows are the engine's (the generated rules are trusted, as in `Core/Cert.lean`), `rowRun`'s premise and attainment checks, that
   `vars` lists every other variable read (`readVars`), that a row which did not rebuild cannot reach a certified
   gradient (`gradOf` refuses every such row above the parameter's uses), nor the claims themselves
   (`Generated/Credit.lean` credits those). -/
import TensorEngine.Core.StepCoef
import TensorEngine.Proofs.Core.Divisor
import TensorEngine.Proofs.Core.MaxPlus

namespace TensorEngine.Core.Cert

/-- A certified coefficient was stated at the derived value, lists only settled variables and has no uncredited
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

theorem readUnion_mem {c : Cert} {a b : List Nat} {i : ℕ} :
    i ∈ readUnion c a b ↔ i < c.vars.size ∧ (i ∈ a ∨ i ∈ b) := by
  simp only [readUnion, List.mem_filter, List.mem_range, indexed_mem, List.contains_iff_mem, List.mem_append]

private theorem gradRows_vars {c : Cert} {rs : List Replay} {ss : Scales} {w : Swept} {p : String} {d : Derived}
    (h : gradRows c rs ss w p = .ok d) :
    d.vars = readUnion c (readVars c rs (exacts c) d.ops w.leadReads) w.leadSupport := by
  simp only [gradRows, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
  repeat' split at h
  all_goals cases h
  rfl

private theorem varOf_read {c : Cert} {k o : String} {i : Nat} (h : varOf c k o = some i) :
    c.vars[i]? = some (k, o) := by
  obtain ⟨hi, he, _⟩ := Array.findIdx?_eq_some_iff_getElem.mp h
  simp only [Bool.and_eq_true, beq_iff_eq] at he
  rw [Array.getElem?_eq_getElem hi]
  exact congrArg some (Prod.ext he.1 he.2)

/-- A point coordinate preserved when clearing all exact minima. -/
def OffMin (c : Cert) (i : ℕ) : Prop := i < c.vars.size ∧ c.minimum i = false

theorem OffMin.at {c : Cert} {i : ℕ} (h : OffMin c i) : c.offMinima.lp.at i = c.lp.at i := by
  simp only [Cert.offMinima, Solver.Certificate.at, List.getD_eq_getElem?_getD, List.getElem?_map,
    List.getElem?_range h.1, Option.map_some, Option.getD_some, h.2, Bool.false_eq_true, ite_false]

theorem clear_var {c : Cert} {k o : String} {i : ℕ} (h : varOf c k o = some i) (hk : k ≠ "M") :
    c.offMinima.lp.at i = c.lp.at i := by
  have he := varOf_read h
  exact OffMin.at ⟨(Array.getElem?_eq_some_iff.mp he).1, by simp [Cert.minimum, he, hk]⟩

theorem lookupScale_offMinima (c : Cert) : c.offMinima.lookupScale = c.lookupScale := by
  funext g
  have hf : (varOf c.offMinima "alpha" g.out).map c.offMinima.lp.at = (varOf c "alpha" g.out).map c.lp.at :=
    Option.map_congr (x := varOf c "alpha" g.out) fun _ hi => clear_var hi (by decide)
  unfold Cert.lookupScale scaleFrom
  apply Option.bind_congr
  intro t _
  apply Option.bind_congr (o := varOf c "sigma" t)
  intro i hi
  rw [clear_var hi (by decide)]
  unfold factorFrom
  rw [hf]
  rfl

/-- At the cleared point, two-sided decisions and all the lookup powers are exactly the ones at x*. -/
theorem coreAverage_offMinima (c : Cert) : c.offMinima.coreAverage = c.coreAverage := by
  funext j
  have h : c.offMinima.ledTied j = c.ledTied j := by
    have vl : varOf c.offMinima = varOf c := rfl
    simp only [Cert.ledTied, show c.offMinima.leads = c.leads from rfl, vl,
      lookupScale_offMinima, show c.offMinima.ops = c.ops from rfl]
    cases c.leads.getD j none with
    | none => rfl
    | some l =>
      simp only [Option.all_some]
      cases hi : varOf c "F" l.1 with
      | none => rfl
      | some i => simp only [Option.any_some, clear_var hi (by decide)]
  unfold Cert.coreAverage
  rw [h]
  rfl

/-- Even a lead outside the ancestry of a parameter's retained rows contributes its lookup variables. -/
theorem ledVars_read {c : Cert} {rs : List Replay} {ex : List (String × Exact)} {outs : List String} {j i : Nat}
    (ha : c.coreAverage j = some true) (hv : i ∈ c.ledVars j) : i ∈ readVars c rs ex outs (leadReads c.leadTable) := by
  cases hl : c.leads.getD j none with
  | none => simp only [Cert.ledVars, hl, Option.map_none, Option.getD_none, List.not_mem_nil] at hv
  | some l =>
    have act : (leadAt c j).active = true := by simp [leadAt, ha]
    have hvar : ∃ k o, c.vars[i]? = some (k, o) ∧ k ≠ "M" := by
      simp only [Cert.ledVars, hl, Option.map_some, Option.getD_some] at hv
      obtain ⟨o, _, h⟩ := List.mem_flatMap.mp hv
      simp only [List.mem_append, Option.mem_toList, Option.bind_eq_some_iff] at h
      rcases h with ⟨n, _, hs⟩ | he
      · exact ⟨"sigma", n, varOf_read hs, by decide⟩
      · exact ⟨"alpha", o, varOf_read he, by decide⟩
    obtain ⟨k, o, hvo, hm⟩ := hvar
    unfold readVars
    refine List.mem_filter.mpr ⟨List.mem_range.mpr (Array.getElem?_eq_some_iff.mp hvo).1, ?_⟩
    simp only [hvo, Option.any_some, Cert.minimum, beq_eq_false_iff_ne.mpr hm, Bool.not_false, Bool.true_and,
      Bool.or_eq_true, indexed_mem, List.contains_iff_mem]
    have hj : leadAt c j ∈ c.leadTable := by
      rw [leadTable_eq]
      exact List.mem_map_of_mem (lead_index hl)
    exact .inr (List.mem_flatMap.mpr ⟨_, List.mem_map.mpr ⟨_, hj, rfl⟩, by simpa only [act, ite_true, Option.all_none] using (show i ∈ (leadAt c j).vars from hv)⟩)

/-- A gradient from the actual sweep passed the shared gate and included its lead roots in readVars. -/
theorem gradOf_led {c : Cert} {rs : List Replay} {ss : Scales} {p : String} {d : Derived}
    (h : gradOf c rs ss (sweep c ss) p = .ok d) :
    ledFault c ss = none ∧
      readVars c (replays c) (exacts c) (ledSums c.leadTable) (leadReads c.leadTable) ⊆ d.vars := by
  unfold gradOf at h
  have hw : (sweep c ss).fault = ledFault c ss := rfl
  rw [hw] at h
  cases hr : gradRows c rs ss (sweep c ss) p with
  | error e => simp [hr, bind, Except.bind] at h
  | ok d' =>
    cases hf : ledFault c ss with
    | none =>
      simp [hr, hf, bind, Except.bind, pure, Except.pure] at h
      subst d
      refine ⟨rfl, fun i hi => ?_⟩
      rw [gradRows_vars hr, readUnion_mem]
      exact ⟨List.mem_range.mp (List.mem_filter.mp hi).1, .inr hi⟩
    | some why => simp [hr, hf, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h

/-- On the replays, scales and sweep actually used by the report: either the gradient is
    rejected or *every* two-sided lead passes and all its table and multiplier variables
    are settled. The quantifier includes calls outside the retained backward edges. -/
theorem stepLines_grad {s : Solved} {p : String} {stated : Option Rat} (solve : List Source)
    (mem : ("grad", p, stated) ∈ s.cert.coefs) :
    let c := s.cert.offMinima
    let rs := replays c
    let ss := scales c rs (exacts c)
    let w := sweep c ss
    (∃ why, coefVerdict c s.settled s.refusal stated (gradOf c rs ss w p) = some why ∧
      rejectedLines "grad" p why ⊆ stepLines s solve) ∨
    ∃ d, gradOf c rs ss w p = .ok d ∧ stated = some d.value ∧ ledFault c ss = none ∧
      (∀ j, c.coreAverage j = some true → ∀ i ∈ c.ledVars j, i ∈ s.settled) ∧
      s!"coef grad {Rules.Protocol.pctEncode p} certified {d.value} {encode (d.claims ++ d.rows)} {
        encode ((solve ++ d.premises).map (·.premise)).eraseDups} {encode (d.vars.map toString)}" ∈ stepLines s solve := by
  intro c rs ss w
  have ne := List.isEmpty_eq_false_iff.mpr (List.ne_nil_of_mem mem)
  cases hv : coefVerdict c s.settled s.refusal stated (gradOf c rs ss w p) with
  | some why =>
    refine .inl ⟨why, rfl, fun l h => ?_⟩
    simp only [stepLines, ne, Bool.false_eq_true, ite_false]
    refine List.mem_flatMap.mpr ⟨_, mem, ?_⟩
    rw [coefLines_rejected (why := why) (by exact hv)]
    exact h
  | none =>
    obtain ⟨d, hg, hd, ht, _⟩ := coefVerdict_sound hv
    obtain ⟨hf, hr⟩ := gradOf_led hg
    refine .inr ⟨d, hg, hd, hf, fun j ha i hi => ht i ?_, ?_⟩
    · exact hr (ledVars_read ha hi)
    · simp only [stepLines, ne, Bool.false_eq_true, ite_false]
      refine List.mem_flatMap.mpr ⟨_, mem, ?_⟩
      simp only [coefLines, derive]
      erw [hv, hg]
      exact List.mem_singleton_self _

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
