/- Soundness of the derivation certificate checker (`Core/Cert.lean`), its LP layer: a coefficient the report certifies
   is lexicographically maximal, in closure order holding the pins read, over the listed rows
   together with the checker's rebuild of the rows the recipe imposes on the bound graph (`Imposed`: each capped
   variable's bound and every row of each owning op's recipe calls in every channel its rows are built from, none of
   the families the rebuild refuses present: `Rebuilt`), and its bound rests on its masked LP, every row of which is
   `0 ≤ 0` or a listed row whose justification checked (`rowError` none). The rebuild is the checker's own, from the
   bound lines and the rule model, not proved equal to the engine's LP, and `Imposed` is relative to the bound operands:
   the op lines' `reads`, `budget`, `unit`, `zero`, `mapped` and `split` are Python analyses it trusts.
   `certified_maximal` also compares against points satisfying the recipe at arbitrary capped divisor scales.
   Not proved: that a checked replay is the rule model's term at every point
   (`Proofs/Core/Replay.lean` proves replay commutes with substitution on `Expr.substFrag`; the link from `rowError`
   none to it is open). -/
import TensorEngine.Core.Cert
import TensorEngine.Proofs.Core.Divisor
import TensorEngine.Proofs.Core.Verdict

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- A row's rejection is `none` exactly where its justification checks. -/
theorem errors_none (c : Cert) (i : Nat) (h : (errors c)[i]? = some none) :
    ∃ r w, c.lp.rows[i]? = some r ∧ c.whys[i]? = some w ∧ rowError c (replays c) r w = none := by
  simp only [errors, List.getElem?_map, List.getElem?_zip_eq_some, Option.map_eq_some_iff] at h
  obtain ⟨⟨r, w⟩, ⟨hr, hw⟩, he⟩ := h
  exact ⟨r, w, hr, hw, he⟩

/-! ### The recipe's rows -/

/-- `mapM id` succeeds only where every entry is `ok`, and keeps each one's value. -/
theorem mapM_id_ok {ε α : Type} : ∀ (l : List (Except ε α)) (ys : List α), l.mapM id = .ok ys →
    ∀ e ∈ l, ∃ y, e = .ok y ∧ y ∈ ys
  | [], _, _, e, he => absurd he List.not_mem_nil
  | a :: l, ys, h, e, he => by
    cases a with
    | error x => simp [List.mapM_cons, bind, Except.bind] at h
    | ok y =>
      cases hl : l.mapM id with
      | error x => simp [List.mapM_cons, hl, bind, Except.bind] at h
      | ok ys' =>
        simp only [List.mapM_cons, id, hl, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        rcases List.mem_cons.mp he with rfl | he
        · exact ⟨y, rfl, List.mem_cons_self ..⟩
        · obtain ⟨z, hz, hzs⟩ := mapM_id_ok l ys' hl e he
          exact ⟨z, hz, List.mem_cons_of_mem _ hzs⟩

/-- `required` succeeded: every entry the recipe imposes is a row it holds. -/
theorem required_ok (c : Cert) (rs : List Replay) (rows : List (String × Row)) (h : required c rs = .ok rows) :
    ∀ e ∈ entries c rs, ∃ w r, e = .ok (w, r) ∧ (w, r) ∈ rows := by
  intro e he
  obtain ⟨⟨w, r⟩, rfl, hr⟩ := mapM_id_ok _ rows h e he
  exact ⟨w, r, rfl, hr⟩

/-- `rows` holds every row the checker's rebuild imposes on the bound graph: each capped variable's bound and, for
    each op owning it and each channel its rows are built from (`callChannels`), every row of the op's recipe calls
    there, of which there is one at least; and each mapped parameter's step bound. -/
def Imposed (c : Cert) (rs : List Replay) (rows : List Row) : Prop :=
  (∀ (i : Nat) (kind o : String), c.vars[i]? = some (kind, o) → capped kind = true →
    ⟨[(i, 1)], 0⟩ ∈ rows ∧ ∀ j g, c.ops[j]? = some g → ownedBy c g i = true →
      ∀ channel ∈ callChannels kind,
      recipeCalls c kind j channel ≠ [] ∧ ∀ k ∈ recipeCalls c kind j channel,
        ∀ e ∈ callRows (lowerCall c) c rs (scales c rs) i kind k, ∃ w r, e = .ok (w, r) ∧ r ∈ rows) ∧
  ∀ g ∈ c.ops, g.mapped = true → ∀ e ∈ mappedEntries c g, ∃ w r, e = .ok (w, r) ∧ r ∈ rows

/-- `rows` meets the non-laziness desideratum where the derivation enables it: at each op outside a stream the core
    shows covered (`uncovered` none), each forward term has one complete alternative in `rows`. -/
def Desired (c : Cert) (rs : List Replay) (rows : List Row) : Prop :=
  "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|" →
    ∀ j g l, c.ops[j]? = some g → g.stream.isNone = true →
    lazyOf c rs (exacts c) j g = .ok l → uncovered c rs g l = none →
    ∀ alts, some alts ∈ lazyRows c g l → alts ≠ [] → ∃ choice ∈ alts, ∀ r ∈ choice, r ∈ rows

/-- The row families the recipe's rebuild refuses are absent, unless the what-if accepts them (`Cert.accepts`,
    `Cert.acceptsDecided`; the strict check accepts none): every desideratum refusal (`desideratumEntries`: a row x*
    misses at an op not shown covered, a row not rebuilt, a nondegenerate regime read: the engine's nondegenerate rows
    come only from regime reads of logged calls), no op it refuses (`refusedOp`: an exactly unit tensor,
    split forward reads, a copy axis), and every variable of a kind whose rows are rebuilt or of a free one. -/
def Rebuilt (c : Cert) (rs : List Replay) : Prop :=
  (∀ m, Except.error m ∈ desideratumEntries c rs → c.accepts m.family = true) ∧
    (∀ g ∈ c.ops, refusedOp c g = none) ∧
      ∀ (i : Nat) (kind o : String), c.vars[i]? = some (kind, o) →
        capped kind = true ∨ free kind = true ∨ c.accepts s!"kind {kind}" = true

theorem mem_entries_var {c : Cert} {rs : List Replay} {i : Nat} {kind o : String} {e : Entry}
    (hv : c.vars[i]? = some (kind, o)) (hc : capped kind = true)
    (he : e ∈ varEntries (lowerCall c) c rs (scales c rs) i kind) :
    e ∈ entries c rs := by
  have hi : i < c.vars.length := (List.getElem?_eq_some_iff.mp hv).1
  simp only [entries, List.mem_append]
  refine Or.inl (Or.inr (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ?_⟩))
  simpa [hv, hc] using he

theorem mem_varEntries_slot {c : Cert} {rs : List Replay} {i : Nat} {kind : String} {j : Nat} {g : GOp}
    {channel : String} {e : Entry} (hg : c.ops[j]? = some g) (ho : ownedBy c g i = true)
    (hch : channel ∈ callChannels kind) (he : e ∈ slotEntries (lowerCall c) c rs (scales c rs) i kind j channel) :
    e ∈ varEntries (lowerCall c) c rs (scales c rs) i kind := by
  have hj : j < c.ops.length := (List.getElem?_eq_some_iff.mp hg).1
  refine List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj, ?_⟩)
  simp only [hg, Option.any_some, ho, ite_true]
  exact List.mem_flatMap.mpr ⟨channel, hch, he⟩

/-- The selected alternative contributes every row of its conjunction. -/
theorem lazyEntries_covered {c : Cert} {rs : List Replay} {ex : List (String × Exact)} {j : Nat} {g : GOp}
    {l : Lazy} (hl : lazyOf c rs ex j g = .ok l) (hu : uncovered c rs g l = none) {alts : List (List Row)}
    (ha : some alts ∈ lazyRows c g l) (hne : alts ≠ []) :
    ∃ choice ∈ alts, ∀ r ∈ choice, ∃ w, Except.ok (w, r) ∈ lazyEntries c rs ex j g := by
  obtain ⟨first, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
  simp only [lazyEntries, hl, hu]
  suffices ∃ choice ∈ first :: rest, ∀ r ∈ choice, ∃ w, Except.ok (w, r) ∈
      lazyChoice c g none (some (first :: rest)) by
    obtain ⟨ys, hy, he⟩ := this
    refine ⟨ys, hy, fun r hr => ?_⟩
    obtain ⟨w, hw⟩ := he r hr
    exact ⟨w, List.mem_flatMap.mpr ⟨_, ha, hw⟩⟩
  simp only [lazyChoice]
  split
  · rename_i ys hf
    exact ⟨ys, List.mem_of_find?_eq_some hf, fun r hr => ⟨_, List.mem_map.mpr ⟨r, hr, rfl⟩⟩⟩
  · exact ⟨first, by simp, fun r hr => ⟨_, List.mem_map.mpr ⟨r, hr, rfl⟩⟩⟩

theorem mem_desideratumEntries {c : Cert} {rs : List Replay} {j : Nat} {g : GOp} {e : Entry}
    (hn : "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|") (hg : c.ops[j]? = some g)
    (hs : g.stream.isNone = true) (he : e ∈ lazyEntries c rs (exacts c) j g) : e ∈ desideratumEntries c rs := by
  have hj : j < c.ops.length := (List.getElem?_eq_some_iff.mp hg).1
  refine List.mem_flatMap.mpr ⟨"non_lazy", hn, ?_⟩
  simp only [show ("non_lazy" == "-") = false from rfl, show ("non_lazy" == "non_lazy") = true from rfl,
    Bool.false_eq_true, ite_false, ite_true]
  exact List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj, by simpa [hg, hs] using he⟩

/-- Every entry `ok` and held in `rows`: the recipe's rows are all in `rows`, and what it refuses is absent. -/
theorem imposed (c : Cert) (rs : List Replay) (rows : List (String × Row))
    (h : ∀ e ∈ entries c rs, ∃ w r, e = .ok (w, r) ∧ (w, r) ∈ rows) :
    Imposed c rs (rows.map (·.2)) ∧ Desired c rs (rows.map (·.2)) ∧ Rebuilt c rs := by
  have held : ∀ e ∈ entries c rs, ∃ w r, e = .ok (w, r) ∧ r ∈ rows.map (·.2) := fun e he => by
    obtain ⟨w, r, rfl, hr⟩ := h e he
    exact ⟨w, r, rfl, List.mem_map.mpr ⟨(w, r), hr, rfl⟩⟩
  have noError : ∀ m, Except.error m ∉ entries c rs := fun m hm => by
    obtain ⟨_, _, he, _⟩ := held _ hm
    cases he
  have desired : ∀ e ∈ desideratumEntries c rs, (∃ w r, e = .ok (w, r)) → e ∈ entries c rs := fun e he hok => by
    obtain ⟨w, r, rfl⟩ := hok
    simp only [entries, List.mem_append]
    exact Or.inl (Or.inl (Or.inl (List.mem_filter.mpr ⟨he, rfl⟩)))
  refine ⟨⟨fun i kind o hv hc => ?_, fun g hg hm e he => held e ?_⟩, fun hn j g l hg hs hl hu alts ha hne => ?_,
    ⟨fun m hm => ?_, fun g hg => ?_, fun i kind o hv => ?_⟩⟩
  · have hvar : ∀ e ∈ varEntries (lowerCall c) c rs (scales c rs) i kind, ∃ w r, e = .ok (w, r) ∧ r ∈ rows.map (·.2) :=
      fun e he => held e (mem_entries_var hv hc he)
    refine ⟨?_, fun j g hg ho channel hch => ?_⟩
    · obtain ⟨w, r, he, hr⟩ := hvar _ (List.mem_cons_self ..)
      cases he
      exact hr
    · have hslot : ∀ e ∈ slotEntries (lowerCall c) c rs (scales c rs) i kind j channel,
        ∃ w r, e = .ok (w, r) ∧ r ∈ rows.map (·.2) :=
        fun e he => hvar e (mem_varEntries_slot hg ho hch he)
      cases hks : recipeCalls c kind j channel with
      | nil =>
        simp only [slotEntries, hks] at hslot
        obtain ⟨_, _, he, _⟩ := hslot _ (List.mem_singleton_self _)
        cases he
      | cons k ks =>
        refine ⟨List.cons_ne_nil k ks, fun k' hk' e he => hslot e ?_⟩
        simp only [slotEntries, hks]
        exact List.mem_flatMap.mpr ⟨k', hk', he⟩
  · simp only [entries, List.mem_append]
    exact Or.inr (List.mem_flatMap.mpr ⟨g, hg, by simpa [hm] using he⟩)
  · obtain ⟨choice, hc, he⟩ := lazyEntries_covered hl hu ha hne
    refine ⟨choice, hc, fun r hr => ?_⟩
    obtain ⟨w, he⟩ := he r hr
    obtain ⟨_, _, hok, hr'⟩ := held _ (desired _ (mem_desideratumEntries hn hg hs he) ⟨w, r, rfl⟩)
    cases hok
    exact hr'
  · by_contra hne
    apply noError m
    simp only [entries, List.mem_append]
    exact Or.inl (Or.inl (Or.inl (List.mem_filter.mpr ⟨hm, by simpa using hne⟩)))
  · cases hr : refusedOp c g with
    | none => rfl
    | some m =>
      exfalso
      apply noError m
      simp only [entries, List.mem_append]
      exact Or.inl (Or.inl (Or.inr (List.mem_filterMap.mpr ⟨g, hg, by simp [hr]⟩)))
  · have hi : i < c.vars.length := (List.getElem?_eq_some_iff.mp hv).1
    by_contra hk
    rw [not_or, not_or, Bool.not_eq_true, Bool.not_eq_true, Bool.not_eq_true] at hk
    apply noError
    simp only [entries, List.mem_append]
    refine Or.inl (Or.inr (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ?_⟩))
    simp [hv, hk.1, hk.2.1, hk.2.2]
    rfl

/-- `unmet` none: the recipe's rows are rebuilt and `x*` satisfies each. -/
theorem unmet_none (c : Cert) (h : unmet c = none) : ∃ rows, required c (replays c) = .ok rows ∧
    Feasible (rows.map (·.2)) (fun i => ((c.lp.at i : ℚ) : ℝ)) := by
  unfold unmet at h
  split at h
  · simp at h
  · rename_i rows hr
    refine ⟨rows, hr, fun r hr' => ?_⟩
    obtain ⟨⟨w, r'⟩, hm, rfl⟩ := List.mem_map.mp hr'
    have hnone := Option.map_eq_none_iff.mp h
    have hle := List.find?_eq_none.mp hnone _ hm
    rw [evalR_cast]
    exact_mod_cast (by simpa using hle)

/-- The strict check (`cert`, no families) accepts no family: every gate a what-if relaxes holds. -/
theorem accepts_strict {c : Cert} (h : c.whatIf = []) (family : String) :
    c.accepts family = false ∧ c.acceptsDecided family = false := by
  simp [Cert.accepts, Cert.acceptsDecided, h]

/-- What the two LP checks establish with `pins` held at the reported point. -/
def Certified (c : Cert) (k : Nat) (pins : List Nat) : Prop :=
    let lp := sub c (masked c.lp.rows (errors c)) k
    (∃ t, c.lp.steps[k]? = some t ∧ t.target ∈ lp.order) ∧
    ∃ rows : List (String × Row), required c (replays c) = .ok rows ∧ Imposed c (replays c) (rows.map (·.2)) ∧
      Desired c (replays c) (rows.map (·.2)) ∧ Rebuilt c (replays c) ∧
      LexMax (c.lp.rows ++ rows.map (·.2)) pins lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMax lp.rows pins lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      ∀ (i : Nat) (r : Row), lp.rows[i]? = some r → r = ⟨[], 0⟩ ∨
        (c.lp.rows[i]? = some r ∧ ∃ w, c.whys[i]? = some w ∧ rowError c (replays c) r w = none)

/-- The headline: a coefficient the report certifies (`verdict` none over `errors` and `unmet`) is lexicographically
    maximal, in closure order holding the pins read, over the listed rows together with the checker's rebuild of the
    rows the recipe imposes on the bound graph (`required`, holding every `Imposed` row, none of the families it
    refuses present: `Rebuilt`); and the LP its bound rests on has only `0 ≤ 0` rows and listed rows whose
    justification checked (`accepts_strict`: in the strict check). In a what-if (`whatIf ≠ []`) the rows, recipe rows,
    refusals, decided reads and call fields of the families it accepts are taken as given unchecked: a what-if, never
    a verdict. -/
theorem certified (c : Cert) (k : Nat) {why : Nat → Option Rejection}
    (h : verdict c (errors c) (unmet c) why k = none) :
    (∀ p ∈ pinReads c k, why p = none) ∧ Certified c k (pinReads c k) := by
  obtain ⟨hall, hmask, hunmet, hp, ht⟩ := verdict_none_lexMax c (errors c) (unmet c) k h
  refine ⟨hp, ?_⟩
  unfold Certified
  intro lp
  obtain ⟨rows, hreq, hfeas⟩ := unmet_none c hunmet
  obtain ⟨himp, hdes, hreb⟩ := imposed c (replays c) rows (required_ok c (replays c) rows hreq)
  refine ⟨ht, rows, hreq, himp, hdes, hreb, lexMax_append _ _ _ _ _ hall hfeas, hmask, fun i r hr => ?_⟩
  rcases masked_row c.lp.rows (errors c) i r hr with h0 | ⟨hr', he⟩
  · exact Or.inl h0
  · obtain ⟨r', w, hr'', hw, hok⟩ := errors_none c i he
    rw [hr''] at hr'
    cases hr'
    exact Or.inr ⟨hr'', w, hw, hok⟩

/-- Recipe feasibility with actual divisor reads: the calls (lower replay for attained changes),
    each capped bound, and one alternative of each covered non-lazy row. -/
def Holds (c : Cert) (rs : List Replay) (s y : ℕ → ℝ) : Prop :=
  Satisfies (lowerCall c) (fun _ => lazyOf c rs (exacts c)) c rs s y

theorem justified_holds {c : Cert} {rs : List Replay} {s y : ℕ → ℝ} {r : Row} {w : Why}
    (hcap : CappedScales c s) (hy : Holds c rs s y) (h : rowError c rs r w = none)
    (hstrict : c.whatIf = []) : evalR r.form y ≤ r.bound := by
  unfold rowError at h
  split at h
  · rename_i read he
    exact rowCheck_implied hcap hy he
  · rename_i e _
    simp [(accepts_strict hstrict e.family).1] at h

/-- At the solved point every recipe entry is checked, in particular both operands have exact
    divisors even if just one operand supplies the row. -/
theorem imposed_holds {c : Cert} {rs : List Replay} {rows : List Row} (hstrict : c.whatIf = [])
    (hi : Imposed c rs rows) (hd : Desired c rs rows) (hf : Feasible rows (solved c)) :
    Holds c rs (exactPoint c (scales c rs)) (solved c) := by
  refine ⟨fun i k o hv hc => ?_, fun i kind o hv hc j g hg ho ch hch k hk d hm => ?_,
    fun hn j g l hg hs hl hu alts ha hne => ?_⟩
  · simpa [evalR] using hf _ (hi.1 i k o hv hc).1
  · have he : entry c (scales c rs) d ∈ callRows (lowerCall c) c rs (scales c rs) i kind k := by
      apply List.mem_filter.mpr
      refine ⟨List.mem_map.mpr ⟨.ok d, hm, rfl⟩, ?_⟩
      split
      · rename_i e _
        simp [(accepts_strict hstrict e.family).1]
      · rfl
    obtain ⟨w, r, hr, hmem⟩ := ((hi.1 i kind o hv hc).2 j g hg ho ch hch).2 k hk _ he
    exact (entry_spec hr).mp (hf r hmem)
  · obtain ⟨r, hr, hr'⟩ := hd hn j g l hg hs hl hu alts ha hne
    exact ⟨r, hr, fun t ht => hf t (hr' t ht)⟩

/-- Strict check only. No competitor at any capped divisor scales improves the target while preserving
    its closure's earlier targets. The solved point meets the recipe at its own scales. `exactPoint` defaults
    unavailable scales to 0; `entry_scales` shows every divisor read by a checked entry is available. -/
theorem certified_maximal (c : Cert) (k : ℕ) {step : Step} (hk : c.lp.steps[k]? = some step)
    {why : Nat → Option Rejection} (h : verdict c (errors c) (unmet c) why k = none) (hstrict : c.whatIf = []) :
    let rs := replays c
    let lp := sub c (masked c.lp.rows (errors c)) k
    Holds c rs (exactPoint c (scales c rs)) (solved c) ∧ CappedScales c (exactPoint c (scales c rs)) ∧
      ∀ s y, CappedScales c s → Holds c rs s y →
        (∀ j ∈ lp.pins ++ lp.order.take (lp.order.idxOf step.target), y j = solved c j) →
        y step.target ≤ solved c step.target := by
  intro rs lp
  obtain ⟨_, _, rows, _, hi, hd, _, hfull, hmax, hrows⟩ := certified c k h
  have hstar := imposed_holds hstrict hi hd (fun r hr => hfull.1 r (List.mem_append_right _ hr))
  refine ⟨hstar, scales_capped hstar, ?_⟩
  intro s y hs hy hfix
  have feasible : Feasible lp.rows y := by
    intro r hr
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hr
    rcases hrows i r hi with rfl | ⟨_, w, _, hw⟩
    · simp [evalR]
    · exact justified_holds hs hy hw hstrict
  have hm : step.target ∈ lp.order :=
    List.mem_map.mpr ⟨step, List.mem_filterMap.mpr ⟨k, by simp [closure], hk⟩, rfl⟩
  have hb := hmax.2 _ (List.idxOf_lt_length_of_mem hm) y feasible hfix
  simpa only [List.getElem_idxOf] using! hb

end TensorEngine.Core.Cert
