/- What a certified step coefficient (`Core/StepCoef.lean`, a `coef ... certified` report line) rests on. `coefVerdict`
   certifies only a derived value equal to the stated one, every variable in its `vars` settled, its step claims
   credited exact and its backward rows' from above (including the guarded trained product
   route, AdamCredit.verdict_sound), a reading-carried or what-if-accepted claim aside
   (`coefVerdict_sound`, `Derived.uncredited_sound`); a rejected one's report lines are its rejection
   (`coefLines_rejected`). The backward gradients are the least values meeting the rows that rebuilt and the loss seeds
   (`sweep_least`). The step lines do not depend on the point's exact-minimum coordinates (`stepLines_minima`: the
   solve's verdicts, steps and pins and the certificate's other fields, its limit mask among them, held fixed).
   The `readVars` filter excludes minima from the gradient's conservative support. The gate covers
   the whole sweep, not just retained edges. Every successful gradient rechecks all divisor-active leads at their sums' replayed
   scales; a certified gradient settles their lookup variables (`gradOf_led`, `ledFault_sound`, `stepLines_grad`).
   The lead decisions and lookup powers are unchanged by clearing.
   For a carry, `gradOf_stream_bound` checks the accumulated upper separately, without any average lower law.
   Under local row laws the scale is exact (`led_scale`); the lookup share and Gram lower bound are
   `led_gram_scale`'s under the Gram law. Still trusted: the row laws, realization of the table and factor
   powers, and the per-position leading RMS upper bound at the row exponent. The lines equal the lines re-derived at `x*` itself if forward
   terms and exact forms use only in-range non-minimum variables at both gradient scales (`stepLines_uncleared`).
   An eps the engine sizes at another reading is read at the smaller
   of its gradients at both gradient scales (`epsOf_sized`), the other replayed with the `gs` assumption flipped
   (`otherScale_gs`), which each replayed call reads where its op's fields set no `gs` (`fieldsOf_otherScale_gs`; that
   `gop`'s refusal gives this of every parsed op is not proved; the other certificate lines, the trained evaluation's,
   are trusted to hold there) and, at init, every loss law proved to keep its seed (`otherGrad_seeds`). Not proved:
   that no step, layer or slice reading the engine also reads lies below both (the engine is trusted there),
   that the syntactic condition follows from parsing; that the rebuilt rows are the engine's (the generated rules are trusted, as in `Core/Cert.lean`), `rowRun`'s premise and attainment checks, that
   `vars` lists every other variable read (`readVars`), that a row which did not rebuild cannot reach a certified
   gradient (`gradOf` refuses every such row above the parameter's uses), nor the claims themselves
   (`Generated/Credit.lean` credits those). -/
import TensorEngine.Proofs.Core.AdamCredit
import TensorEngine.Proofs.Core.MaxPlusOrder

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- A successful projection separates degree from gain, with no third coordinate. -/
theorem gain_coordinates {c : Cert} {k q : Rat} {t : Exp} (h : c.gain k t = some q) :
    c.axis ≠ gradAxis ∧ t.get gradAxis = k ∧ t.get c.axis = q ∧
      ∀ a ∈ t.axes, a = gradAxis ∨ a = c.axis := by
  unfold Cert.gain at h
  split at h
  · next ok =>
    simp only [Bool.and_eq_true, bne_iff_ne, beq_iff_eq, List.all_eq_true, Bool.or_eq_true] at ok
    exact ⟨ok.1.1, ok.1.2, Option.some.inj h, ok.2⟩
  · cases h

/-- The shared table in stepLines indexes precisely the same reads as
    standalone replay, not an externally supplied list of permissions. -/
theorem sharedOrders_eq {c : Cert} (w : Swept) (o : Thunk Rescaled)
    (hc : c.offMinima = c) (hw : w = c.primary.w) (ho : o.get = c.rescaled) :
    c.sharedOrders w o hc hw ho = c.orderCache :=
  Subtype.ext (Thunk.ext ((c.sharedOrders w o hc hw ho).property.trans c.orderCache.property.symm))

theorem stepLines_cached (s : Solved) (solve : List Source) :
    stepLines s solve =
      if s.cert.coefs.isEmpty then [] else
        let s := { s with cert := s.cert.offMinima }
        let r := s.cert.primary
        s.cert.coefs.flatMap (coefLines s r.rs solve r.ss r.w (Thunk.mk fun _ => s.cert.rescaled)) := by
  unfold stepLines
  split
  · rfl
  · dsimp only
    erw [sharedOrders_eq]
    rfl

/-- A certified coefficient was stated at the derived value, lists only settled variables and has no uncredited
    claim. -/
theorem coefVerdict_sound {c : Cert} {settled : List Nat} {refusal : Nat → Rejection} {stated : Option Rat}
    {fault : Option Rejection} {r : Checked Derived} (h : coefVerdict c settled refusal fault stated r = none) :
    ∃ d, r = .ok d ∧ stated = some d.value ∧ (∀ i ∈ d.vars, i ∈ settled) ∧ d.uncredited c = none ∧ fault = none := by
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
          simp only [Option.orElse_eq_or, Option.or_eq_none_iff] at h
          refine ⟨d, rfl, hs.symm, fun i hi => ?_, h⟩
          have := List.find?_eq_none.mp hf i hi
          simpa using this

private theorem orderIndex_mem (xs : List (String × String)) (key : String × String) :
    (Option.bind (orderIndex xs) (· key)).isSome = true ↔ key ∈ xs := by
  cases xs with
  | nil => simp [orderIndex]
  | cons x xs =>
    have eq := (AdamCompile.materialized ((x :: xs).map (·, ()))).property
    simp only [orderIndex, List.isEmpty_cons, Bool.false_eq_true, ite_false, Option.bind_some,
      eq, indexed_mem, List.contains_iff_mem]

/-- A certified coefficient's backward rows are credited from above, its tight ones (`Derived.lower`) from below too,
    either by a credit row or by the two-sided order proof at an output checked on this solve; its step claims exact,
    never by that proof. -/
theorem Derived.uncredited_sound {c : Cert} {d : Derived} (h : d.uncredited c = none) :
    (∀ name out, (name, out) ∈ d.rows → claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .upper [out] (d.premises.map (·.premise)) name = none ∨
      (name,out) ∈ c.orderEvidence) ∧
    (∀ name out, (name, out) ∈ d.lower → claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .lower [out] (d.premises.map (·.premise)) name = none ∨
      (name,out) ∈ c.orderEvidence) ∧
    ∀ name ∈ d.claims, claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
      creditFault c .exact d.ops (d.premises.map (·.premise)) name = none := by
  unfold Derived.uncredited at h
  rw [List.findSome?_eq_none_iff] at h
  have side : ∀ (sd : Generated.Side), sd ≠ .exact → ∀ name out,
      (name, sd, [out]) ∈ (d.rows.map fun (name, out) => (name, Generated.Side.upper, [out])) ++
        (d.lower.map fun (name, out) => (name, Generated.Side.lower, [out])) ++
        d.claims.map (·, Generated.Side.exact, d.ops) →
      claimless name = true ∨ c.accepts s!"credit {name}" = true ∨
        creditFault c sd [out] (d.premises.map (·.premise)) name = none ∨ (name,out) ∈ c.orderEvidence := by
    intro sd hsd name out hm
    have := h _ hm
    have hne : (sd != Generated.Side.exact) = true := by cases sd <;> simp_all
    simp only [hne, Bool.true_and, List.any_cons, List.any_nil, Bool.or_false,
      c.orderCache.property, orderIndex_mem, Bool.or_eq_true] at this
    split at this
    · tauto
    split at this
    · tauto
    · simp_all
  refine ⟨fun name out hn => side .upper (by decide) name out ?_, fun name out hn => side .lower (by decide) name out ?_,
    fun name hn => ?_⟩
  · exact List.mem_append_left _ (List.mem_append_left _ (List.mem_map.mpr ⟨(name, out), hn, rfl⟩))
  · exact List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨(name, out), hn, rfl⟩))
  · have := h (name, .exact, d.ops) (List.mem_append_right _ (List.mem_map.mpr ⟨name, hn, rfl⟩))
    simp only [show (Generated.Side.exact != .exact) = false by rfl, Bool.false_and,
      Bool.false_eq_true, ite_false, Bool.or_eq_true] at this
    split at this
    · tauto
    · simp_all

theorem mapM_zip_ok {α β ε : Type} {f : α → Except ε β} :
    ∀ {l : List α} {r : List β}, l.mapM f = .ok r → ∀ x y, (x, y) ∈ l.zip r → x ∈ l ∧ f x = .ok y
  | [], r, h => by simp
  | a :: l, r, h => by
    simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
    cases ha : f a with
    | error e => simp [ha] at h
    | ok b =>
      cases hl : l.mapM f with
      | error e => simp [ha, hl] at h
      | ok r' =>
        simp only [ha, hl, Except.ok.injEq] at h
        subst h
        intro x y hm
        rcases List.mem_cons.mp hm with he | he
        · cases he
          exact ⟨List.mem_cons_self, ha⟩
        · obtain ⟨hx, hy⟩ := mapM_zip_ok hl x y he
          exact ⟨List.mem_cons_of_mem _ hx, hy⟩

/-- The gate behind a gradient read from both sides (`Proofs/Core/MaxPlusOrder.lean`), at the sweep's values: the
    tensors whose gradient reaches the parameter's uses (`d.ops`) are closed under the backward edges; each sent row
    into them is rebuilt; at each of them with a value, every tight row (its source's value plus its largest gain is
    the value) has its witnesses' lower claims (`BackRow.lowerBy`) read from below (`Derived.lower`) and there is one tight part only (strict dominance) or the
    consumer-sum noncancellation premise is stated undecided there; the value is the uses' largest output value plus
    gain, and likewise every tight use row is read from below and a tie at the parameter rests on use-sum
    noncancellation (`tight` counts rows: a row's own terms are attained together, in its op's output). -/
theorem gradRows_fans {c : Cert} {rs : List Replay} {ss : Scales} {w : Swept} {p : String} {d : Derived}
    (h : gradRows c rs ss w p = .ok d) :
    ∃ values rows own, w.values = some values ∧ d.ops = w.above ((c.usesOf p).map (·.1.out)) ∧
      (∀ s ∈ w.sent, s.dst ∈ d.ops → s.src ∈ d.ops) ∧
      (w.into d.ops).mapM Sent.checked = .ok rows ∧ (c.usesOf p).mapM (paramRow c ss w values) = .ok own ∧
      useValue own = some d.value ∧
      (∀ t single tightRows, (t, tightRows, single) ∈ fanIns c w values d.ops ((w.into d.ops).zip rows) →
        (∀ r ∈ tightRows, ∀ x ∈ r.lowerBy, x ∈ d.lower) ∧
        tieFault c Generated.consumerSumNoncancellation s!"the gradient of {t}" [t] single = none) ∧
      (∀ r ∈ (tight own none d.value).1, ∀ x ∈ r.lowerBy, x ∈ d.lower) ∧
      tieFault c Generated.useSumNoncancellation s!"the gradient of {p}" ((c.usesOf p).map (·.1.out))
        (tight own none d.value).2 = none := by
  simp only [gradRows, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
  repeat' split at h
  all_goals try (cases h; done)
  all_goals cases h
  all_goals
    rename_i _ _ _ _ _ values hv hclosed _ rows hrows _ own hown _ value hvalue _ _ hfind _ huse _ _
    refine ⟨values, rows, own, hv, rfl, fun s hs hd => ?_, hrows, hown, hvalue, fun t single tr hm => ?_,
      fun r hr x hx => ?_, ?_⟩
    · have := List.any_eq_false.mp (Bool.not_eq_true _ ▸ hclosed) s hs
      simp_all
    · have hn := List.findSome?_eq_none_iff.mp (Option.eq_none_iff_forall_not_mem.mpr hfind) _ hm
      refine ⟨fun r hr x hx => ?_, hn⟩
      simp only [List.mem_eraseDups, List.mem_flatMap, List.mem_append]
      exact ⟨r, .inl ⟨_, hm, hr⟩, hx⟩
    · simp only [List.mem_eraseDups, List.mem_flatMap, List.mem_append]
      exact ⟨r, .inr hr, hx⟩
    · exact Option.eq_none_iff_forall_not_mem.mpr huse

/-- What a swept backward pass's values mean (`Proofs/Core/MaxPlusOrder.lean`): for sizes realizing its rows, each
    within its upper claim along an acyclic choice of terms, every tensor's gradient is `O(n^v)`; on a set of tensors
    closed under the edges' sources (as `gradRows_fans` shows `d.ops` is), where the tight rows and seeds into it are
    attained and pass into their targets, a finite one is `Ω(n^v)` too. Attained and passing are hypotheses: the
    gate gives their claims' lower credit and the tie premises, not the sizes. -/
theorem sweep_order {c : Cert} {ss : Scales} {v : MaxPlus.Values} (hv : (sweep c ss).values = some v)
    {s : MaxPlus.Sizes} {terms : List Nat} {rank : Nat → Nat} {S : Nat → Prop}
    (hb : MaxPlus.Bounded s (edgesOf (sweep c ss).names (sweep c ss).sent) (seedsOf c (sweep c ss).names) terms rank)
    (hS : ∀ e ∈ edgesOf (sweep c ss).names (sweep c ss).sent, S e.dst → S e.src) (i : Nat) :
    MaxPlus.UpTo (s.node i) (v.at i) ∧
      (MaxPlus.Attained s (edgesOf (sweep c ss).names (sweep c ss).sent) (seedsOf c (sweep c ss).names) v S →
        S i → ∀ a, v.at i = some a → MaxPlus.AtLeast (s.node i) a) :=
  ⟨MaxPlus.upTo_least hb hv i, fun ha hi _ ha' => MaxPlus.atLeast_tight hS ha hv hi ha'⟩

/-- A rejected coefficient's report lines are its rejection and blocker: never a certified line. -/
theorem coefLines_rejected {s : Solved} {rs : List Replay} {solve : List Source} {ss : Scales} {w : Swept}
    {o : Thunk Rescaled} {kind p : String} {stated : Option Rat} {why : Rejection}
    (h : coefVerdict s.cert s.settled s.refusal s.pointFault stated (derive s.cert rs ss w o kind p) = some why) :
    coefLines s rs solve ss w o s.cert.orderCache (kind, p, stated) = rejectedLines kind p why := by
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
  all_goals rfl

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

private theorem ledTied_offMinima (c : Cert) : c.offMinima.ledTied = c.ledTied := by
  funext j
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

/-- Clearing preserves ordinary and divisor-only lower candidates. -/
theorem coreAverage_offMinima (c : Cert) : c.offMinima.coreAverage = c.coreAverage := by
  funext j
  simp only [Cert.coreAverage, ledTied_offMinima]
  rfl

theorem divisorAverage_offMinima (c : Cert) : c.offMinima.divisorAverage = c.divisorAverage := by
  funext j
  simp only [Cert.divisorAverage, ledTied_offMinima, coreAverage_offMinima]
  rfl

/-- Even a lead outside the ancestry of a parameter's retained rows contributes its lookup variables. -/
theorem ledVars_read {c : Cert} {rs : List Replay} {ex : List (String × Exact)} {outs : List String} {j i : Nat}
    (ha : c.divisorAverage j = some true) (hv : i ∈ c.ledVars j) : i ∈ readVars c rs ex outs (leadReads c.leadTable) := by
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
    (h : gradOf c rs ss (sweep c ss rs) p = .ok d) :
    ledFault c rs ss = none ∧
      readVars c rs (exacts c) (ledSums c.leadTable) (leadReads c.leadTable) ⊆ d.vars := by
  unfold gradOf at h
  have hw : (sweep c ss rs).fault = ledFault c rs ss := rfl
  rw [hw] at h
  cases hr : gradRows c rs ss (sweep c ss rs) p with
  | error e => simp [hr, bind, Except.bind] at h
  | ok d' =>
    cases hf : ledFault c rs ss with
    | none =>
      simp [hr, hf, bind, Except.bind, pure, Except.pure] at h
      subst d
      refine ⟨rfl, fun i hi => ?_⟩
      rw [gradRows_vars hr, readUnion_mem]
      exact ⟨List.mem_range.mp (List.mem_filter.mp hi).1, .inr hi⟩
    | some why => simp [hr, hf, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h

/-- On the replays, scales and sweep actually used by the report: either the gradient is
    rejected or *every* divisor-active lead passes and all its table and multiplier variables
    are settled. The quantifier includes calls outside the retained backward edges. -/
theorem stepLines_grad {s : Solved} {p : String} {stated : Option Rat} (solve : List Source)
    (mem : ("grad", p, stated) ∈ s.cert.coefs) :
    let c := s.cert.offMinima
    let rs := replays c
    let ss := scales c rs (exacts c)
    let w := sweep c ss rs (exacts c)
    (∃ why, coefVerdict c s.settled s.refusal s.pointFault stated (gradOf c rs ss w p) = some why ∧
      rejectedLines "grad" p why ⊆ stepLines s solve) ∨
    ∃ d, gradOf c rs ss w p = .ok d ∧ stated = some d.value ∧ ledFault c rs ss = none ∧
      (∀ j, c.divisorAverage j = some true → ∀ i ∈ c.ledVars j, i ∈ s.settled) ∧
      s!"coef grad {Rules.Protocol.pctEncode p} certified {d.value} {encode (d.claims ++ (d.rows.map Prod.fst).eraseDups)} {
        encode ((solve ++ d.premises).map (·.premise)).eraseDups} {encode (d.vars.map toString)}" ∈ stepLines s solve := by
  intro c rs ss w
  have ne := List.isEmpty_eq_false_iff.mpr (List.ne_nil_of_mem mem)
  cases hv : coefVerdict c s.settled s.refusal s.pointFault stated (gradOf c rs ss w p) with
  | some why =>
    refine .inl ⟨why, rfl, fun l h => ?_⟩
    simp only [stepLines_cached, Cert.primary, ne, Bool.false_eq_true, ite_false]
    refine List.mem_flatMap.mpr ⟨_, mem, ?_⟩
    rw [coefLines_rejected (why := why) (by exact hv)]
    exact h
  | none =>
    obtain ⟨d, hg, hd, ht, _⟩ := coefVerdict_sound hv
    obtain ⟨hf, hr⟩ := gradOf_led hg
    refine .inr ⟨d, hg, hd, hf, fun j ha i hi => ht i ?_, ?_⟩
    · exact hr (ledVars_read ha hi)
    · simp only [stepLines_cached, Cert.primary, ne, Bool.false_eq_true, ite_false]
      refine List.mem_flatMap.mpr ⟨_, mem, ?_⟩
      simp only [coefLines, derive]
      erw [hv, hg]
      exact List.mem_singleton_self _

/-- Every free multiplier of a step's needed writes is among the listed reads,
    including multipliers absent from the returned forward terms. -/
theorem writeFactor_reads {c : Cert} {g : GOp} {f : Rat} {outs : List String}
    (hu : g.out ∈ c.needed outs) (hf : writeFactor c g = some f) (hfree : g.factor = some none)
    (rs : List Replay) (ex : List (String × Exact)) (reads : List (Option String × List Nat)) :
    ∃ i, varOf c "alpha" g.out = some i ∧ i ∈ readVars c rs ex outs reads ∧ c.lp.at i = f := by
  simp only [writeFactor, hfree, bind, Option.bind_some, Option.bind_eq_some_iff, pure, Option.some.injEq] at hf
  obtain ⟨i, hi, rfl⟩ := hf
  obtain ⟨hlt, hv, _⟩ := Array.findIdx?_eq_some_iff_getElem.mp hi
  have he : c.vars[i]? = some ("alpha", g.out) := by
    rw [Array.getElem?_eq_getElem hlt]
    simp only [Bool.and_eq_true, beq_iff_eq] at hv
    exact congrArg some (Prod.ext hv.1 hv.2)
  refine ⟨_, hi, List.mem_filter.mpr ⟨List.mem_range.mpr hlt, ?_⟩, rfl⟩
  simp only [indexed_mem]
  simp [he, free, Cert.minimum, hu]

/-- At every active stream lead of a successful gradient, a lookup covers the
    depth-summed model. The only model hypothesis is the local upper laws; neither
    recipe success nor any downstream lower law is assumed. -/
theorem gradOf_stream_bound {c : Cert} {rs : List Replay} {ss : Scales}
    {p : String} {d : Derived} {j : Nat} {los : List String} {carry : Dependence.Carry}
    (h : gradOf c rs ss (sweep c ss rs) p = .ok d)
    (hc : carry ∈ c.streams) (hl : c.leads.getD j none = some (carry.output, los))
    (ha : c.divisorAverage j = some true) :
    ∃ o ∈ los, ∃ s, (c.ops.find? (·.out == o)).bind c.lookupScale = some s ∧
      ∀ T, DepthLaws c rs (c.needed (ledSums c.leadTable)) T → T carry.output ≤ s := by
  obtain ⟨_, _, _, hb, o, ho, s, hs, hle⟩ := ledFault_sound (gradOf_led h).1 hl ha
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

/-- The extra guard is checked at the cleared point, even when
    comparing the lines to an uncleared derivation. -/
theorem coefVerdict_offMinima (c : Cert) (settled : List ℕ) (refuse : ℕ → Rejection)
    (fault : Option Rejection)
    (stated : Option ℚ) (d : Checked Derived) :
    coefVerdict c.offMinima settled refuse fault stated d = coefVerdict c settled refuse fault stated d := by
  have idem : c.offMinima.orderEvidence = c.orderEvidence := by simp only [Cert.orderEvidence, Cert.clear_twice]
  simp only [coefVerdict, Derived.uncredited, c.orderCache.property, c.offMinima.orderCache.property, idem]
  rfl

/-- The step lines read no exact minimum: they are the same at every point that agrees with `x*` off the minima. -/
theorem stepLines_minima {s : Solved} {solve : List Source} {x : List Rat}
    (h : ∀ i < s.cert.vars.size, s.cert.minimum i = false → x.getD i 0 = s.cert.lp.at i) :
    stepLines { s with cert := atPoint s.cert x } solve = stepLines s solve := by
  have hc := offMinima_atPoint h
  simp only [stepLines_cached, Cert.primary] at hc ⊢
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
    obtain ⟨g, e, hgr, hrule, hgain⟩ := stepRule_reads hstep (by simp [hp]) hg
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

/-- Wiring check: the generated lr rule (`Rules/StepRules.lean`) is the stored update less the step's entry. That it
    is `calculus.STEP_LR` rests on generation and its freshness test, not on this theorem. -/
theorem step_lr_eq (r : Rules.Step.Reading) (mu g : Exp) :
    Rules.Step.lr r mu g = (Rules.Step.entry r g).map mu.sub := by
  cases h : Rules.Step.entry r g <;>
    simp [Rules.Step.lr, Rules.Step.run, Rules.Step.env, Rules.StepRules.lr, h, Rules.eval, Rules.oneTerm, Rules.need,
      bind, Except.bind, Except.map, pure, Except.pure, StateT.run', StateT.bind, StateT.pure]

/-- Wiring check: the generated update-radius weight-decay rule is claim `weight_decay_equilibrium` at ratio 1. That
    it is `calculus.UPDATE_DECAY` rests on generation and its freshness test, not on this theorem. -/
theorem step_weightDecay_eq (lr : Exp) :
    Rules.Step.weightDecay lr = Rules.Step.read Claims.WEIGHT_DECAY_EQUILIBRIUM.name [("ratio", Exp.one), ("lr", lr)]
      [Claims.WEIGHT_DECAY_EQUILIBRIUM] := by
  simp [Rules.Step.weightDecay, Rules.Step.run, Rules.Step.env, Rules.StepRules.weightDecay, Rules.Step.read,
    Rules.eval, Rules.evalArgs, Rules.claimTerms, Rules.combinations, Rules.Claim.exponent, Rules.Claim.termValue,
    Claims.WEIGHT_DECAY_EQUILIBRIUM, Rules.need, bind, Except.bind, pure, Except.pure, StateT.run', StateT.bind,
    StateT.pure, StateT.lift]

end TensorEngine.Core.Cert

namespace TensorEngine.Core.AdamCredit

open Cert TensorEngine.Rules

/-- In particular, a strict coefficient using the reading with no
    premise-table credit has the trained order proof, even for eps.
    This credits a row; the coefficient also relies on the LP and declared attainment. -/
theorem verdict_sound {c : Cert.Cert} {d : Derived} {name out : String} (strict : c.whatIf = [])
    (read : (name,out) ∈ d.rows) (due : claimless name = false)
    (old : creditFault c .upper [out] (d.premises.map (·.premise)) name ≠ none)
    {settled : List ℕ} {refuse : ℕ → Rejection} {stated : Option ℚ} {fault : Option Rejection}
    (h : coefVerdict c settled refuse fault stated (.ok d) = none) : Sound c.offMinima name out := by
  obtain ⟨d', he, _, _, ok, _⟩ := coefVerdict_sound h
  obtain rfl := Except.ok.inj he
  rcases (Derived.uncredited_sound ok).1 _ _ read with h' | h' | h' | h'
  · simp [due] at h'
  · simp [Cert.Cert.accepts, strict] at h'
  · contradiction
  · exact credit_sound h'

/-- On the report's actual derivation, every backward reading needing
    credit outside the table is the checked reading of a trained edge. -/
theorem derive_sound {c : Cert.Cert} (strict : c.whatIf = []) (kind param : String)
    {settled : List ℕ} {refuse : ℕ → Rejection} {stated : Option ℚ} {fault : Option Rejection} :
    let a := c.offMinima
    let r := a.primary
    let result := derive a r.rs r.ss r.w (Thunk.mk fun _ => a.rescaled) kind param
    coefVerdict a settled refuse fault stated result = none →
      ∃ d, result = .ok d ∧ stated = some d.value ∧
        ∀ name out, (name,out) ∈ d.rows → claimless name = false →
          creditFault a .upper [out] (d.premises.map (·.premise)) name ≠ none →
          Sound a name out := by
  intro a r result hv
  obtain ⟨d,hd,hs,_⟩ := coefVerdict_sound hv
  rw [hd] at hv
  refine ⟨d,hd,hs,?_⟩
  intro name out read due old
  have h := verdict_sound (c := a) strict read due old hv
  simpa only [a, Cert.clear_twice] using h

#print axioms verdict_sound
#print axioms derive_sound

end TensorEngine.Core.AdamCredit
