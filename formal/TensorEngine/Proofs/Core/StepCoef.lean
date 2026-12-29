/- What a certified step coefficient (`Core/StepCoef.lean`, a `coef ... certified` report line) rests on. `coefVerdict`
   certifies only a derived value equal to the stated one, every variable in its `vars` settled, its step claims
   credited exact and its backward rows' from above, a reading-carried or what-if-accepted claim aside
   (`coefVerdict_sound`, `Derived.uncredited_sound`); a rejected one's report lines are its rejection
   (`coefLines_rejected`). The backward gradients are the least values meeting the rows that rebuilt and the loss seeds
   (`sweep_least`). The step lines do not depend on the point's exact-minimum coordinates (`stepLines_minima`: the
   solve's verdicts, steps and pins and the certificate's other fields, its limit mask among them, held fixed), so
   `vars` lists no minimum. A re-derived gradient's lookup-led averages read from both sides have a lookup reaching
   their normed sum's replayed forward scale (`gradOf_led`, `ledFault_sound`). For a carry,
   `gradOf_stream_bound` checks the accumulated upper separately, without any average lower law. An eps the engine sizes at another reading is read at the smaller
   of its gradients at both gradient scales (`epsOf_sized`), the other replayed with the `gs` assumption flipped
   (`otherScale_gs`), which each replayed call reads where its op's fields set no `gs` (`fieldsOf_otherScale_gs`; that
   `gop`'s refusal gives this of every parsed op is not proved; the other certificate lines, the trained evaluation's,
   are trusted to hold there) and, at init, every loss law proved to keep its seed (`otherGrad_seeds`). Not proved:
   that no step, layer or slice reading the engine also reads lies below both (the engine is trusted there),
   that `c.needed d.ops` covers every two-sided decision the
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

open TensorEngine.Rules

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
    row's own op or the step's ops on the coefficient's premises, unless a reading carries it or a what-if accepts it. -/
theorem Derived.uncredited_sound {c : Cert} {d : Derived} (h : d.uncredited c = none) :
    (∀ name out, (name, out) ∈ d.rows → claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .upper [out] (d.premises.map (·.premise)) name = none) ∧
    ∀ name ∈ d.claims, claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .exact d.ops (d.premises.map (·.premise)) name = none := by
  unfold Derived.uncredited at h
  rw [List.findSome?_eq_none_iff] at h
  have key : ∀ name side ops, (name, side, ops) ∈
      d.rows.map (fun (n, out) => (n, Generated.Side.upper, [out])) ++ d.claims.map (·, Generated.Side.exact, d.ops) →
      claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
        creditFault c side ops (d.premises.map (·.premise)) name = none := by
    intro name side ops hm
    have := h (name, side, ops) hm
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
  exact ⟨fun name out hn => key name _ _ (List.mem_append_left _ (List.mem_map.mpr ⟨(name, out), hn, rfl⟩)),
         fun name hn => key name _ _ (List.mem_append_right _ (List.mem_map.mpr ⟨name, hn, rfl⟩))⟩

/-- A rejected coefficient's report lines are its rejection and blocker: never a certified line. -/
theorem coefLines_rejected {s : Solved} {rs : List Replay} {solve : List Source} {ss : Scales} {w : Swept}
    {o : Thunk Rescaled} {kind p : String} {stated : Option Rat} {why : Rejection}
    (h : coefVerdict s.cert s.settled s.refusal stated (derive s.cert rs ss w o kind p) = some why) :
    coefLines s rs solve ss w o (kind, p, stated) = rejectedLines kind p why := by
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

/-- A step rule that reads the gradient (its probe's power is not 0) is the rule at the rebuilt gradient's value. -/
theorem stepRule_reads {c : Cert} {p : String} {claims : List String} {rule : Exp → Except String Exp}
    {grad : Checked Derived} {base d : Derived} {probe : Exp} (h : stepRule c p claims rule grad base = .ok d)
    (hp : rule [(gradAxis, 1)] = .ok probe) (hg : probe.get gradAxis ≠ 0) :
    ∃ g e, grad = .ok g ∧ rule (c.along g.value) = .ok e ∧ c.gain 0 e = some d.value := by
  simp only [stepRule, hp, Except.mapError, bind, Except.bind] at h
  simp only [show (probe.get gradAxis == 0) = false from by simpa using hg, Bool.false_eq_true, ite_false] at h
  cases grad with
  | error _ => simp at h
  | ok g =>
    cases he : rule (c.along g.value) with
    | error _ => simp [he] at h
    | ok e =>
      simp only [he, pure, Except.pure] at h
      cases hv : c.gain 0 e with
      | none => simp [hv] at h
      | some v =>
        cases hs : stepRests c p claims with
        | error _ => simp [hv, hs] at h
        | ok _ =>
          simp only [hv, hs, Except.ok.injEq] at h
          exact ⟨g, e, rfl, he, by rw [hv, ← h]⟩

/-- The other scale's certificate reads its gradients at the other gradient scale: init for training, else training. -/
theorem otherScale_gs (c : Cert) :
    Protocol.lookupField c.otherScale.assume "gs" =
      some (if Protocol.str c.assume "gs" "training" == "training" then "init" else "training") := by
  simp only [Cert.otherScale, Protocol.lookupField, List.find?_append]
  rw [List.find?_eq_none.mpr (fun x hx => by simpa using (List.mem_filter.mp hx).2)]
  simp

/-- A replayed call's fields are its op's, then the assumptions, then its own, which never set `gs`. -/
theorem fieldsOf_shape {c : Cert} {k : Nat} {call : Call} {g : GOp} {f : Protocol.Fields} {own : Own}
    (h : fieldsOf c k call = .ok (g, f, own)) :
    c.ops[call.op]? = some g ∧ Protocol.lookupField call.fields "gs" = none ∧
      ∃ factor aa, f = callFields c g call factor aa := by
  unfold fieldsOf at h
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExcept.throw] at h
  cases hop : c.ops[call.op]? with
  | none => simp [hop] at h
  | some o =>
    simp only [hop, Option.elim_some, Except.pure] at h
    split at h
    · simp at h
    · next hk =>
      have hc : Protocol.lookupField call.fields "gs" = none := by
        simp only [Protocol.lookupField, Option.map_eq_none_iff, List.find?_eq_none]
        intro x hx hg
        have hkey : ∀ y ∈ call.fields, callKeys.contains y.1 = true := by
          cases hfind : call.fields.find? (fun y => !callKeys.contains y.1) with
          | none => exact fun y hy => by simpa using List.find?_eq_none.mp hfind y hy
          | some y => exact (hk _ _ hfind).elim
        have := hkey x hx
        rw [beq_iff_eq.mp hg] at this
        exact absurd this (by decide)
      repeat' split at h
      all_goals first
        | (simp only [reduceCtorEq] at h)
        | (cases h; exact ⟨rfl, hc, _, _, rfl⟩)

/-- The replay at the other scale reads the flip of the `gs` the certificate's own replay reads, for each call of an
    op whose fields set none (`gop` refuses a line that does). -/
theorem fieldsOf_otherScale_gs {c : Cert} {k : Nat} {call : Call} {g g' : GOp} {f f' : Protocol.Fields}
    {own own' : Own} (h : fieldsOf c k call = .ok (g, f, own))
    (h' : fieldsOf c.otherScale k call = .ok (g', f', own'))
    (hg : Protocol.lookupField g.fields "gs" = none) :
    Protocol.lookupField f' "gs" = some (if Protocol.str f "gs" "training" == "training" then "init" else "training") := by
  obtain ⟨hop, hc, factor, aa, rfl⟩ := fieldsOf_shape h
  obtain ⟨hop', -, factor', aa', rfl⟩ := fieldsOf_shape h'
  obtain rfl : g = g' := Option.some.inj (hop.symm.trans hop')
  have hsel : ∀ (v : String) (rest : Protocol.Fields),
      Protocol.lookupField (("selects", v) :: rest) "gs" = Protocol.lookupField rest "gs" := by
    simp [Protocol.lookupField]
  have happ : ∀ a b : Protocol.Fields,
      Protocol.lookupField (a ++ b) "gs" = (Protocol.lookupField a "gs").or (Protocol.lookupField b "gs") := by
    intro a b
    simp only [Protocol.lookupField, List.find?_append, Option.map_or]
  have haa : ∀ a : Protocol.Fields,
      Protocol.lookupField (a.filter (·.1 != "aa")) "gs" = Protocol.lookupField a "gs" := by
    intro a
    simp only [Protocol.lookupField, List.find?_filter]
    congr 2
    funext x
    by_cases hx : x.1 = "gs" <;> simp [hx]
  have htail : ∀ x y : String, Protocol.lookupField [("factor", x), ("aa", y)] "gs" = none := by
    simp [Protocol.lookupField]
  have hshare (v : Option Exp) :
      Protocol.lookupField (v.map fun e => ("read_share", e.toStr)).toList "gs" = none := by
    cases v <;> rfl
  simp only [callFields, Protocol.str, hsel, happ, haa, hg, hc, htail, hshare, otherScale_gs, Option.none_or, Option.or_none]
  rfl

/-- A gradient re-derived at init rests on loss laws each proved to keep its seed (`Netsor.provedLoss`). -/
theorem otherGrad_seeds {c : Cert} {o : Rescaled} {p : String} {d : Derived} (h : otherGrad c o p = .ok d)
    (hi : Protocol.str o.cert.assume "gs" = "init") :
    ∀ g ∈ c.ops, g.loss = true → g.ignored = false →
      Netsor.provedLoss (Protocol.str g.fields "lossLaw" "-") ((Protocol.str g.fields "lossDim" "0").toNat?.getD 0) := by
  intro g hg hl hn
  have hs : unprovedSeed c = none := by
    cases hu : unprovedSeed c with
    | none => rfl
    | some t => simp [otherGrad, hi, hu, bind, Except.bind, throw, throwThe, MonadExcept.throw] at h
  simp only [unprovedSeed, Option.map_eq_none_iff, List.find?_eq_none] at hs
  simpa [hl, hn] using hs g hg

/-- An eps the engine sizes at another reading than its stored gradient (`epsSized`), where its damping claim reads
    the gradient: both gradients (stored, and at the other scale) are rebuilt and the eps is its step rule at their
    smaller value, marked as reading the run (`runRead`). -/
theorem epsOf_sized {c : Cert} {grad : Checked Derived} {other : Unit → Checked Derived} {p : String} {d : Derived}
    {r : Rules.Step.Reading}
    {claim : String} {power : Rat} {probe : Exp} (hr : readingOf c p = .ok r) (hs : r.epsSized = true)
    (he : r.eps = some (claim, power)) (hp : Rules.Step.eps r [(gradAxis, 1)] = .ok (some probe))
    (hg : probe.get gradAxis ≠ 0) (h : epsOf c grad other p = .ok d) :
    ∃ gT gI e, grad = .ok gT ∧ other () = .ok gI ∧
      Rules.Step.eps r (c.along (min gT.value gI.value)) = .ok (some e) ∧ c.gain 0 e = some d.value ∧
      d.runRead = true := by
  simp only [epsOf, hr, he, hs, bind, Except.bind, ite_true] at h
  split at h
  · simp at h
  · next s hstep =>
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    obtain ⟨g, e, hgr, hrule, hgain⟩ := stepRule_reads hstep (by simp [hp]; rfl) hg
    cases hT : grad with
    | error _ => simp [hT] at hgr
    | ok gT =>
      cases hI : other () with
      | error _ => simp [hT, hI] at hgr
      | ok gI =>
        simp only [hT, hI, pure, Except.pure, Except.ok.injEq] at hgr
        subst hgr
        cases hx : Rules.Step.eps r (c.along (gT.least gI).value) with
        | error _ => simp [hx] at hrule
        | ok o =>
          cases o with
          | none => simp [hx] at hrule
          | some e' =>
            simp only [hx, pure, Except.pure, Except.ok.injEq] at hrule
            subst hrule
            exact ⟨gT, gI, e', rfl, rfl, hx, hgain, rfl⟩

end TensorEngine.Core.Cert
