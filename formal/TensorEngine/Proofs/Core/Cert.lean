/- Soundness of the derivation certificate checker (`Core/Cert.lean`), its LP layer: a coefficient the report certifies
   is lexicographically maximal, in its closure's bound order and without pins, over the certificate's listed rows
   together with the checker's rebuild of the rows the recipe imposes on the bound graph (`Imposed`: each capped
   variable's bound and every row of each owning op's recipe calls in every channel its rows are built from, none of
   the families the rebuild refuses present: `Rebuilt`), and its bound rests on its masked LP, every row of which is
   `0 ≤ 0` or a listed row whose justification checked (`rowError` none). The rebuild is the checker's own, from the
   bound lines and the rule model, not proved equal to the engine's LP, and `Imposed` is relative to the bound operands:
   the op lines' `reads`, `budget`, `unit`, `mapped` and `split` are Python analyses it trusts; a rebuilt row's
   premises and fragment are not reported (a row only narrows what x* may be). Not proved: that a checked replay is
   the rule model's term at every point
   (`Proofs/Core/Replay.lean` proves replay commutes with substitution on `Expr.substFrag`; the link from `rowError`
   none to it is open). -/
import TensorEngine.Core.Cert
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- Each row of a masked LP is `0 ≤ 0` or the row at its index, whose rejection is `none`. -/
theorem masked_row (rows : List Row) (errs : List (Option String)) (i : Nat) (r : Row)
    (h : (masked rows errs)[i]? = some r) : r = ⟨[], 0⟩ ∨ (rows[i]? = some r ∧ errs[i]? = some none) := by
  simp only [masked, List.getElem?_map, List.getElem?_zip_eq_some, Option.map_eq_some_iff] at h
  obtain ⟨⟨r', e⟩, ⟨hr, he⟩, rfl⟩ := h
  cases e with
  | none => exact Or.inr ⟨hr, he⟩
  | some _ => exact Or.inl rfl

/-- A row's rejection is `none` exactly where its justification checks. -/
theorem errors_none (c : Cert) (i : Nat) (h : (errors c)[i]? = some none) :
    ∃ r w, c.lp.rows[i]? = some r ∧ c.whys[i]? = some w ∧ rowError c (replays c) r w = none := by
  simp only [errors, List.getElem?_map, List.getElem?_zip_eq_some, Option.map_eq_some_iff] at h
  obtain ⟨⟨r, w⟩, ⟨hr, hw⟩, he⟩ := h
  exact ⟨r, w, hr, hw, he⟩

/-- A point satisfying every row satisfies the masked rows. -/
theorem feasible_masked (rows : List Row) (errs : List (Option String)) (x : Nat → ℝ) (hx : Feasible rows x) :
    Feasible (masked rows errs) x := by
  intro r hr
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hr
  rcases masked_row rows errs i r hi with rfl | ⟨hr', _⟩
  · simp [evalR]
  · exact hx r (List.mem_of_getElem? hr')

/-- No row `violated` finds: `x*` satisfies every row. -/
theorem violated_none (lp : Certificate) (h : violated lp = none) :
    Feasible lp.rows (fun i => ((lp.at i : ℚ) : ℝ)) := by
  intro r hr
  have hle : Solver.eval r.form lp.at ≤ r.bound := by simpa using List.findIdx?_eq_none_iff.mp h r hr
  rw [evalR_cast]
  exact_mod_cast hle

/-- A certified coefficient: `x*` is lexicographically maximal, in its closure's order and without pins, over the whole
    certificate LP and over its masked LP, and `recipe` is none. -/
theorem verdict_none_lexMax (c : Cert) (errs : List (Option String)) (recipe : Option String) (k : Nat)
    (h : verdict c errs recipe k = none) :
    let lp := sub c (masked c.lp.rows errs) k
    LexMax c.lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMax lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧ recipe = none := by
  intro lp
  unfold verdict at h
  split at h
  · simp at h
  · rename_i hv
    have hchk : check lp = true ∧ recipe = none := by
      dsimp only at h
      split at h
      · exact ⟨by assumption, h⟩
      · split at h
        · simp at h
        · split at h <;> simp at h
    have hmask : LexMax lp.rows lp.pins lp.order (fun i => ((lp.at i : ℚ) : ℝ)) :=
      lp_certificate_identity_holds lp hchk.1
    refine ⟨⟨violated_none c.lp hv, fun j hj y hy hfix => ?_⟩, hmask, hchk.2⟩
    exact hmask.2 j hj y (feasible_masked c.lp.rows errs y hy) hfix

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
      recipeCalls c kind j channel ≠ [] ∧ ∀ k ∈ recipeCalls c kind j channel, ∀ e ∈ callRows c rs i kind k,
        ∃ w r, e = .ok (w, r) ∧ r ∈ rows) ∧
  ∀ g ∈ c.ops, g.mapped = true → ∀ e ∈ mappedEntries c g, ∃ w r, e = .ok (w, r) ∧ r ∈ rows

/-- `rows` meets the non-laziness desideratum where the derivation enables it: at each op outside a stream the core
    shows covered (`uncovered` none), each forward term's alternatives (`lazyRows`, all along the axis) have one in
    `rows`. -/
def Desired (c : Cert) (rs : List Replay) (rows : List Row) : Prop :=
  "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|" → ∀ j g l, c.ops[j]? = some g → g.stream.isEmpty = true →
    lazyOf c rs (exacts c) j g = .ok l → uncovered c rs g l = none →
    ∀ alts ∈ lazyRows c g l, ∀ ys, alts.mapM id = some ys → ys ≠ [] → ∃ r ∈ ys, r ∈ rows

/-- The row families the recipe's rebuild refuses are absent, unless the what-if accepts them (`Cert.accepts`,
    `Cert.acceptsDecided`; the strict check accepts none): every desideratum refusal (`desideratumEntries`: a row x*
    misses at an op not shown covered, a row not rebuilt), no op it refuses (`refusedOp`: an exactly unit tensor,
    split forward reads, a copy axis), and every variable of a kind whose rows are rebuilt or of a free one. -/
def Rebuilt (c : Cert) (rs : List Replay) : Prop :=
  (∀ m, Except.error m ∈ desideratumEntries c rs → c.accepts (familyOf m) = true) ∧
    (∀ g ∈ c.ops, refusedOp c g = none) ∧
      ∀ (i : Nat) (kind o : String), c.vars[i]? = some (kind, o) →
        capped kind = true ∨ free kind = true ∨ c.accepts s!"kind {kind}" = true

theorem mem_entries_var {c : Cert} {rs : List Replay} {i : Nat} {kind o : String} {e : Entry}
    (hv : c.vars[i]? = some (kind, o)) (hc : capped kind = true) (he : e ∈ varEntries c rs i kind) :
    e ∈ entries c rs := by
  have hi : i < c.vars.length := (List.getElem?_eq_some_iff.mp hv).1
  simp only [entries, List.mem_append]
  refine Or.inl (Or.inr (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ?_⟩))
  simpa [hv, hc] using he

theorem mem_varEntries_slot {c : Cert} {rs : List Replay} {i : Nat} {kind : String} {j : Nat} {g : GOp}
    {channel : String} {e : Entry} (hg : c.ops[j]? = some g) (ho : ownedBy c g i = true)
    (hch : channel ∈ callChannels kind) (he : e ∈ slotEntries c rs i kind j channel) :
    e ∈ varEntries c rs i kind := by
  have hj : j < c.ops.length := (List.getElem?_eq_some_iff.mp hg).1
  refine List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj, ?_⟩)
  simp only [hg, Option.any_some, ho, ite_true]
  exact List.mem_flatMap.mpr ⟨channel, hch, he⟩

theorem mem_of_mapM_id {α : Type} : ∀ (alts : List (Option α)) (ys : List α), alts.mapM id = some ys →
    ∀ y ∈ ys, some y ∈ alts
  | [], ys, h, y, hy => by simp_all
  | a :: as, ys, h, y, hy => by
    simp only [List.mapM_cons, id, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at h
    obtain ⟨b, rfl, bs, hbs, rfl⟩ := h
    rcases List.mem_cons.mp hy with rfl | hy
    · exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ (mem_of_mapM_id as bs hbs y hy)

/-- At an op shown covered, each forward term's alternatives give a `lazyEntries` entry holding one of them. -/
theorem lazyEntries_covered {c : Cert} {rs : List Replay} {ex : List (String × Exact)} {j : Nat} {g : GOp}
    {l : Lazy} (hl : lazyOf c rs ex j g = .ok l) (hu : uncovered c rs g l = none) {alts : List (Option Row)}
    (ha : alts ∈ lazyRows c g l) {ys : List Row} (hy : alts.mapM id = some ys) (hne : ys ≠ []) :
    ∃ w, ∃ r ∈ ys, Except.ok (w, r) ∈ lazyEntries c rs ex j g := by
  obtain ⟨first, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
  simp only [lazyEntries, hl]
  cases hf : (first :: rest).find? fun r => decide (Solver.eval r.form c.lp.at ≤ r.bound) with
  | some r =>
    exact ⟨s!"the non-lazy row of {g.out}", r, List.mem_of_find?_eq_some hf, List.mem_filterMap.mpr ⟨alts, ha, by simp [hy, hf]⟩⟩
  | none =>
    exact ⟨s!"the non-lazy row of {g.out}", first, List.mem_cons_self .., List.mem_filterMap.mpr ⟨alts, ha, by simp [hy, hf, hu]⟩⟩

theorem mem_desideratumEntries {c : Cert} {rs : List Replay} {j : Nat} {g : GOp} {e : Entry}
    (hn : "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|") (hg : c.ops[j]? = some g)
    (hs : g.stream.isEmpty = true) (he : e ∈ lazyEntries c rs (exacts c) j g) : e ∈ desideratumEntries c rs := by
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
  refine ⟨⟨fun i kind o hv hc => ?_, fun g hg hm e he => held e ?_⟩, fun hn j g l hg hs hl hu alts ha ys hy hne => ?_,
    ⟨fun m hm => ?_, fun g hg => ?_, fun i kind o hv => ?_⟩⟩
  · have hvar : ∀ e ∈ varEntries c rs i kind, ∃ w r, e = .ok (w, r) ∧ r ∈ rows.map (·.2) :=
      fun e he => held e (mem_entries_var hv hc he)
    refine ⟨?_, fun j g hg ho channel hch => ?_⟩
    · obtain ⟨w, r, he, hr⟩ := hvar _ (List.mem_cons_self ..)
      cases he
      exact hr
    · have hslot : ∀ e ∈ slotEntries c rs i kind j channel, ∃ w r, e = .ok (w, r) ∧ r ∈ rows.map (·.2) :=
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
  · obtain ⟨w, r, hr, he⟩ := lazyEntries_covered hl hu ha hy hne
    obtain ⟨_, _, hok, hr'⟩ := held _ (desired _ (mem_desideratumEntries hn hg hs he) ⟨w, r, rfl⟩)
    cases hok
    exact ⟨r, hr, hr'⟩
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

/-- More rows `x*` satisfies keep it lexicographically maximal. -/
theorem lexMax_append (rows more : List Row) (order : List Nat) (x : Nat → ℝ) (h : LexMax rows [] order x)
    (hm : Feasible more x) : LexMax (rows ++ more) [] order x := by
  refine ⟨fun r hr => ?_, fun k hk y hy hfix => h.2 k hk y (fun r hr => hy r (List.mem_append_left _ hr)) hfix⟩
  rcases List.mem_append.mp hr with hr | hr
  · exact h.1 r hr
  · exact hm r hr

/-- The strict check (`cert`, no families) accepts no family: every gate a what-if relaxes holds. -/
theorem accepts_strict {c : Cert} (h : c.whatIf = []) (family : String) :
    c.accepts family = false ∧ c.acceptsDecided family = false := by
  simp [Cert.accepts, Cert.acceptsDecided, h]

/-- The headline: a coefficient the report certifies (`verdict` none over `errors` and `unmet`) is lexicographically
    maximal, in its closure's order and without pins, over the listed rows together with the checker's rebuild of the
    rows the recipe imposes on the bound graph (`required`, holding every `Imposed` row, none of the families it
    refuses present: `Rebuilt`); and the LP its bound rests on has only `0 ≤ 0` rows and listed rows whose
    justification checked (`accepts_strict`: in the strict check). In a what-if (`whatIf ≠ []`) the rows, recipe rows,
    refusals, decided reads and call fields of the families it accepts are taken as given unchecked: a what-if, never
    a verdict. -/
theorem certified (c : Cert) (k : Nat) (h : verdict c (errors c) (unmet c) k = none) :
    let lp := sub c (masked c.lp.rows (errors c)) k
    ∃ rows : List (String × Row), required c (replays c) = .ok rows ∧ Imposed c (replays c) (rows.map (·.2)) ∧
      Desired c (replays c) (rows.map (·.2)) ∧ Rebuilt c (replays c) ∧ LexMax (c.lp.rows ++ rows.map (·.2)) [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMax lp.rows [] lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      ∀ (i : Nat) (r : Row), lp.rows[i]? = some r → r = ⟨[], 0⟩ ∨
        (c.lp.rows[i]? = some r ∧ ∃ w, c.whys[i]? = some w ∧ rowError c (replays c) r w = none) := by
  intro lp
  obtain ⟨hall, hmask, hunmet⟩ := verdict_none_lexMax c (errors c) (unmet c) k h
  obtain ⟨rows, hreq, hfeas⟩ := unmet_none c hunmet
  obtain ⟨himp, hdes, hreb⟩ := imposed c (replays c) rows (required_ok c (replays c) rows hreq)
  refine ⟨rows, hreq, himp, hdes, hreb, lexMax_append _ _ _ _ hall hfeas, hmask, fun i r hr => ?_⟩
  rcases masked_row c.lp.rows (errors c) i r hr with h0 | ⟨hr', he⟩
  · exact Or.inl h0
  · obtain ⟨r', w, hr'', hw, hok⟩ := errors_none c i he
    rw [hr''] at hr'
    cases hr'
    exact Or.inr ⟨hr'', w, hw, hok⟩

end TensorEngine.Core.Cert

namespace TensorEngine.Rules

/-- Planted case of `Expr.specialize`'s `orElse` guard (no generated rule's first operand compares, so no certificate
    plant reaches it): a first operand comparing an unknown is refused, an untainted one specialises. -/
private def orElseRefused (a : Expr) : Bool :=
  let env : Env := { op := { kind := "" }, xs := [], p := Option.none, ctx := {} }
  match ((Expr.orElse a .unit |>.specialize env false []).run ([], [])).run {} with
  | .error m => m == "an orElse's first operand compares an unknown"
  | .ok _ => false

#guard orElseRefused (.maxOf (.var .sigma))
#guard !orElseRefused (.var .sigma)

end TensorEngine.Rules
