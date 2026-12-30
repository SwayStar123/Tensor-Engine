/- Soundness of the derivation certificate checker (`Core/Cert.lean`), its LP layer: a coefficient the report certifies
   is lexicographically maximal, in closure order holding the pins read, over the listed rows
   together with the checker's rebuild of the rows the recipe imposes on the bound graph (`Imposed`: each capped
   variable's bound and every row of each owning op's recipe calls in every channel its rows are built from, none of
   the families the rebuild refuses present: `Rebuilt`), and its bound rests on its masked LP, every row of which is
   `0 ≤ 0` or a listed row whose justification checked (`rowError` none). The rebuild is the checker's own, from the
   bound lines and the rule model, not proved equal to the engine's LP, and `Imposed` is relative to the bound operands:
   the op lines' `reads`, `budget`, `unit`, `zero` (sent only for an op without a term; else `decideZeros_spec`),
   `sends` and `live` (likewise; else `decideLives_spec`: a `true`, the only value consumers read, is a may-reach
   trusted as reach, the jet's live slots plus a complete `ign` and `cut`; the core proves only dead slots, so a
   cancellation the jet does not see, e.g. a one-slot softmax or `x - copy(x)` without a `cut`, gives `true` on an
   identically zero gradient), `sums` (`[[]]` without a term; else `decideSums_spec`, `Scalar.summedSlots_spec`:
   proved only of the classification code, not against the term's value; trusted: the label sorts and their placement
   on the inputs' axes, the whole-axis selections and the declared lookup encodings),
   `odd` (none without a term; else `decideOdd_spec`, `Scalar.mem_oddSlots_some`: the parity table's, not the
   term's value; its rules are `Interval.parity_sound`'s, over ℝ; trusted: that the kernels keep them),
   `carry`, `blocks`, `regroup`, `joint` (none without a term; else `Term.Valued.mem_carries`, `mem_found`,
   `mem_joint`, `sliceParity_odd`: proved against `Core/TermEval`'s value over ℝ; trusted: the term wire `vt` and that
   `TermEval` is the op's value),
   `law`, `mapped` and `split` are Python analyses it trusts, as is each `prog` being the op's term (the encoder) and
   the kernel keeping the value laws the term decisions read (`Scalar.CopyLaw`, `Scalar.Sample.Equation`).
   `Desired` and `Rebuilt` account for each member by rows, an attained scale or a reported premise.
   `certified_maximal` and `certified_ub` also compare against points satisfying the recipe's facts (`Holds`) at arbitrary
   capped divisor scales.
   Not proved: that a checked replay is the rule model's term at every point
   (`Proofs/Core/Replay.lean` proves replay commutes with substitution on `Expr.substFrag`; the link from `rowError`
   none to it is open). -/
import TensorEngine.Proofs.Core.Divisor
import TensorEngine.Proofs.Core.ScalarInit
import TensorEngine.Proofs.Core.Verdict

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- A terminal attained projection adds no term to the lower replay, keeps the terms
    independent of the dropped input changes, and rebuilds exactly the listed rows at that
    variable (up to `sameRow`). There are no downstream change reads, splits or pins on it. -/
theorem projectedTerms_sound {c : Cert} {k : Nat} {call : Call} {rp : Replayed} {ts : List (Exp × Exp)}
    (h : projectedTerms c k call rp = some ts) :
    ts ≠ [] ∧ ts ⊆ rp.terms ∧
    (∀ a b, (a, b) ∈ rp.terms → ((a, b) ∈ ts ↔ ∀ i ∈ unknowns (a ++ b), some i ∉ changeVars c k)) ∧
    ∃ g i rows, c.ops[call.op]? = some g ∧ varOf c ("A" ++ rp.channel) g.out = some i ∧
      c.statedFor g.out Generated.noncancellingChange ∧
      c.decided.lookup Generated.noncancellingChange = none ∧
      (∃ j other sparse, c.calls[j]? = some other ∧ changeVars c j = g.ins.map (fun _ => none) ∧
        (replay c j other none true).toOption = some sparse ∧ sparse.terms = ts) ∧
      ts.mapM (fun (a, b) => do
        guard (a == b)
        termRow c.axis a [(i, -1)]) = some rows ∧
      (∀ r ∈ Row.mk [(i, 1)] 0 :: rows, ∃ l ∈ c.lp.rows, l.form.any (·.1 == i) ∧ sameRow r l) ∧
      (∀ l ∈ c.lp.rows, l.form.any (·.1 == i) → ∃ r ∈ Row.mk [(i, 1)] 0 :: rows, sameRow l r) ∧
      i ∉ c.lp.pins ∧ (∀ s ∈ c.lp.steps, s.target ≠ i) ∧
      (∀ u ∈ c.ubs, ∀ q, (i, q) ∉ u.1) ∧ (∀ d ∈ c.disjs, ∀ r ∈ d, ∀ q, (i, q) ∉ r.form) ∧
      ∀ j < c.calls.size, some i ∉ changeVars c j := by
  simp only [projectedTerms, bind, Option.bind_eq_some_iff, Option.guard_eq_some', Bool.and_eq_true] at h
  obtain ⟨_, _, g, hg, i, hi, _, ⟨⟨⟨_, hc⟩, hn⟩, _⟩, _, ⟨hne, -⟩, h⟩ := h
  split at h
  · rename_i j hj
    have sparseCall := List.find?_some hj
    simp only [Bool.and_eq_true, beq_iff_eq] at sparseCall
    simp only [Option.bind_eq_some_iff, Option.guard_eq_some', Option.pure_def, Option.some.injEq] at h
    obtain ⟨other, ho, sparse, hrp, _, ⟨heq, _⟩, rows, hr, _, ⟨hf, hb⟩, _, ⟨⟨⟨⟨hp, hs⟩, hu⟩, hd⟩, hcs⟩, rfl⟩ := h
    refine ⟨by simpa using hne, fun _ h => (List.mem_filter.mp h).1, ?_, g, i, rows, hg, hi, hc,
      Option.isNone_iff_eq_none.mp hn, ⟨j, other, sparse, ho, sparseCall.2, hrp, beq_iff_eq.mp heq⟩,
      hr, ?_, ?_, by simpa using hp, ?_, ?_, ?_, ?_⟩
    · intro a b hab
      simp [hab]
    · intro r hmem
      obtain ⟨l, hl, he⟩ := List.any_eq_true.mp (List.all_eq_true.mp hf r hmem)
      exact ⟨l, (List.mem_filter.mp hl).1, (List.mem_filter.mp hl).2, he⟩
    · exact fun l hl hread => List.any_eq_true.mp (List.all_eq_true.mp hb l (List.mem_filter.mpr ⟨hl, hread⟩))
    · simpa using hs
    · simpa using hu
    · simpa using hd
    · simpa using hcs
  · cases h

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
        ∀ e ∈ callRows (lowerCall c) c rs (scales c rs (exacts c)) i kind k, ∃ w r, e = .ok (w, r) ∧ r ∈ rows) ∧
  ∀ g ∈ c.ops, g.mapped = true → ∀ e ∈ mappedEntries c g, ∃ w r, e = .ok (w, r) ∧ r ∈ rows

/-- Every wire component has a canonical, positive rate vector; no skipped tokens, including
    empty ones. Exactly that direction's key participates in the membership tests. -/
theorem scopeKeys_sound {s : String} {ks : List Exp} (h : scopeKeys s = some ks) :
    ks ≠ [] ∧ List.Forall₂ (fun t k => ∃ w : Exp, Protocol.pctDecode t = .ok w.toStr ∧
      t = Protocol.pctEncode w.toStr ∧ Protocol.parseMono w.toStr = .ok w ∧ w ≠ [] ∧
      (∀ a q, (a, q) ∈ w → validAxis a ∧ 0 < q) ∧ k = rayKey w) (s.splitOn "|") ks := by
  simp only [scopeKeys, bind, Option.bind_eq_some_iff, Option.guard_eq_some', pure, Option.some.injEq] at h
  obtain ⟨ks, hm, _, hn, rfl⟩ := h
  refine ⟨by simpa using hn, ?_⟩
  clear hn
  generalize s.splitOn "|" = ts at *
  induction ts generalizing ks with
  | nil =>
    have : [] = ks := Option.some.inj hm
    exact this ▸ .nil
  | cons t ts ih =>
    simp only [List.mapM_cons, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at hm
    obtain ⟨k, hk, tail, ht, rfl⟩ := hm
    refine .cons ?_ (ih tail ht)
    simp only [Option.guard_eq_some', beq_iff_eq] at hk
    obtain ⟨rates, hr, _, he, w, hw, rfl⟩ := hk
    cases hp : Protocol.pctDecode t with
    | error => simp [hp, Except.toOption] at hr
    | ok u =>
      have : u = rates := by simpa [hp, Except.toOption] using hr
      subst u
      cases hq : Protocol.parseMono rates with
      | error => simp [parseWeights, hq, bind, Except.bind, Except.toOption] at hw
      | ok v =>
        simp only [parseWeights, hq, bind, Except.bind] at hw
        split at hw
        · cases hw
        rename_i good
        simp only [Bool.or_eq_true, not_or, bne_iff_ne, not_not, List.isEmpty_iff, List.any_eq_true] at good
        have : v = w := Option.some.inj hw
        subst w
        refine ⟨v, by rw [good.1.1], by rw [good.1.1, he], by rw [good.1.1, hq], good.1.2, ?_, rfl⟩
        intro a q hmem
        have ha : (!validAxis a) ≠ true := fun bad => good.2 ⟨(a, q), hmem, Or.inl bad⟩
        exact ⟨by simpa using ha, lt_of_not_ge fun bad => good.2 ⟨(a, q), hmem, Or.inr (decide_eq_true bad)⟩⟩

/-- One complete refutation record, with no implicit positive directions. -/
def Scoped (c : Cert) (name : String) (failed allowed : List Exp) : Prop :=
  ∃ d, c.decided.filter (·.1 == name) = [d] ∧ d.2.startsWith "failed:" ∧ name ∉ c.stated ∧
    scopeKeys (d.2.dropPrefix "failed:").toString = some failed ∧
    (match c.statedOn.filter (·.1 == name) with
     | [] | [(_, "-")] => allowed = []
     | [(_, rates)] => scopeKeys rates = some allowed
     | _ => False) ∧ (failed ++ allowed).Nodup

theorem scopedRecord_iff (c : Cert) (name : String) (failed allowed : List Exp) :
    scopedRecord c name = some (failed, allowed) ↔ Scoped c name failed allowed := by
  unfold scopedRecord Scoped
  generalize c.decided.filter (·.1 == name) = ds
  generalize c.statedOn.filter (·.1 == name) = ss
  rcases ds with _ | ⟨⟨n, how⟩, _ | ds⟩
  · simp
  · rcases ss with _ | ⟨⟨a, raw⟩, _ | ss⟩
    · cases allowed <;> simp [Option.bind_eq_some_iff, and_assoc]
    · by_cases hr : raw = "-"
      · cases allowed <;> simp [hr, Option.bind_eq_some_iff, and_assoc]
      · simp [Option.bind_eq_some_iff, and_assoc]
    · simp
  · simp

/-- Global, site and ray declarations cannot compete. Repeating a global fact is idempotent. -/
def OneMode (c : Cert) (name : String) : Prop :=
  (name ∈ c.stated → (∀ out, (name, out) ∉ c.statedAt) ∧ (∀ rates, (name, rates) ∉ c.statedOn)) ∧
  ∀ out, (name, out) ∈ c.statedAt → ∀ rates, (name, rates) ∉ c.statedOn

theorem singleMode_iff (c : Cert) (name : String) : singleMode c name ↔ OneMode c name := by
  simp [singleMode, OneMode]
  grind

/-- For a permitted fallback (`b = true`): either an unconditional statement without any decision,
    or a unique scoped statement including the ray, paired with a unique scoped refutation excluding it.
    Even when not using a premise (`b = false`), neither sort of failure may apply. -/
def MemberAt (c : Cert) (name : String) (b : Bool) : Prop :=
  (parseWeights c.weights.toStr).toOption = some c.weights ∧ OneMode c name ∧
  ((c.decided.filter (·.1 == name) = [] ∧ c.statedOn.filter (·.1 == name) = [] ∧
    (b = true ↔ name ∈ c.stated)) ∨
    ∃ failed allowed, Scoped c name failed allowed ∧
      rayKey c.weights ∉ failed ∧ (b = true ↔ rayKey c.weights ∈ allowed))

/-- The check is exact, in particular a disjoint failure cannot veto a stated projection. -/
theorem memberStatus_iff (c : Cert) (name : String) (b : Bool) :
    memberStatus c name = some b ↔ MemberAt c name b := by
  simp only [memberStatus, MemberAt, singleMode_iff, bind, Option.bind_eq_some_iff, Option.guard_eq_some',
    Bool.and_eq_true, beq_iff_eq, exists_const_iff, show Nonempty Unit from ⟨()⟩,
    true_and, List.isEmpty_iff, and_assoc]
  apply and_congr_right
  intro _
  apply and_congr_right
  intro _
  split
  · rename_i h
    cases b <;> simp [Scoped, h.1, h.2]
  · rename_i h
    rw [← and_assoc, iff_false_intro h, false_and, false_or]
    cases b <;> simp [Option.bind_eq_some_iff, scopedRecord_iff]

/-- Binding checks the declared key, not whether a call on this projection succeeds. -/
def BoundMember (c : Cert) (n : String) : Prop :=
  let ds := (Protocol.str c.assume "ds" "-").splitOn "|"
  ∃ g ∈ c.ops,
    ("non_lazy" ∈ ds ∧ g.stream = none ∧ n = nonLazyPremise g) ∨
    ("nondegenerate" ∈ ds ∧ ∃ op, (Protocol.opInfo g.fields).toOption = some op ∧
      ∃ rs, (Gen.forwardRules op.kind = some rs ∧ rs.forward.has (declaresRead g op n)) ∨
        (Gen.deltaRules op.kind = some rs ∧ rs.delta.has (declaresRead g op n)))

def RecordsValid (c : Cert) : Prop :=
  (∀ n ∈ memberNames c, OneMode c n) ∧
  ∀ n, ((∃ rates, (n, rates) ∈ c.statedOn) ∨ (∃ how, (n, how) ∈ c.decided ∧ how.startsWith "failed:")) →
    OneMode c n ∧ (∃ failed allowed, Scoped c n failed allowed) ∧ BoundMember c n

theorem validRecords_sound {c : Cert} (h : validRecords c) : RecordsValid c := by
  simp only [validRecords, Bool.and_eq_true, List.all_eq_true] at h
  refine ⟨fun n hn => (singleMode_iff ..).mp (h.1 n hn), ?_⟩
  intro n hn
  have key : n ∈ scopedNames c := by
    rcases hn with ⟨rates, hr⟩ | ⟨how, hd, hh⟩
    · exact List.mem_append_left _ (List.mem_map.mpr ⟨_, hr, rfl⟩)
    · exact List.mem_append_right _ (List.mem_filterMap.mpr ⟨_, hd, by simp [hh]⟩)
  obtain ⟨⟨mode, recd⟩, bound⟩ := h.2 n key
  obtain ⟨⟨fs, ps⟩, hr⟩ := Option.isSome_iff_exists.mp recd
  refine ⟨(singleMode_iff ..).mp mode, ⟨fs, ps, (scopedRecord_iff ..).mp hr⟩, ?_⟩
  simp only [scopedMember, List.any_eq_true, Bool.or_eq_true, Bool.and_eq_true,
    List.contains_iff_mem, beq_iff_eq, Option.any_eq_true] at bound
  obtain ⟨g, hg, hm⟩ := bound
  refine ⟨g, hg, ?_⟩
  rcases hm with hl | ⟨⟨hen, _⟩, op, hp, hs⟩
  · exact Or.inl ⟨hl.1.1, Option.isNone_iff_eq_none.mp hl.1.2, hl.2⟩
  · refine Or.inr ⟨hen, op, hp, ?_⟩
    rcases hs with ⟨rs, h⟩ | ⟨rs, h⟩
    · exact ⟨rs, Or.inl h⟩
    · exact ⟨rs, Or.inr h⟩

/-- The premise is licensed here and carried by every certified step and upper bound. -/
def Named (c : Cert) (rs : List Replay) (name : String) : Prop :=
  MemberAt c name true ∧ name ∈ (solvePremises c rs).map (·.premise)

def ForwardAt (c : Cert) (rs : List Replay) (r : RegimeRead) (t : String) (q : ℚ) : Prop :=
  if r.input.isNone then ∃ i, varOf c "sigma" t = some i ∧ q = c.lp.at i
  else if produced c t then ScaleAt c (witnessed c rs) (exacts c) t q else q = 0

/-- The selected change arm is from the exact LP choice, rebuilt at this read's gain
    from the init and own forms. It meets x* but lacks an update path: not a witness. -/
def TrainedChoice (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (r : RegimeRead)
    (t : String) (xs : List Exp) (alt : Row) : Prop :=
  r.input.isSome ∧ ∃ j g l own initial changes,
    producerOf c t = some (j, g) ∧ lazyData c rs ex j g = .ok [l] ∧
    ownPaths c l = none ∧ uncovered c rs g l false = none ∧ affine l.own = .ok own ∧
    xs.mapM (nondegenerateRow c r) = some initial ∧ own.mapM (nondegenerateRow c r) = some changes ∧
    (initial ++ changes) ∈ c.disjs ∧ alt ∈ changes ∧ Solver.eval alt.form c.lp.at ≤ alt.bound ∧
    ∀ p ∈ alt.form, ∃ kind owner, c.vars[p.1]? = some (kind, owner) ∧ free kind ∧ kind ≠ "M"

theorem conditionalRow_sound {c : Cert} {rs : List Replay} {ex : List (String × Exact)}
    {r : RegimeRead} {t name : String} {xs : List Exp} {row alt : Row}
    (h : conditionalRow c rs ex r t name xs row = some alt) :
    MemberAt c name true ∧ TrainedChoice c rs ex r t xs alt := by
  simp only [conditionalRow, bind, Option.bind_eq_some_iff, Option.guard_eq_some', Bool.and_eq_true] at h
  obtain ⟨_, ⟨⟨_, hi⟩, hs⟩, ⟨j, g⟩, hg, h⟩ := h
  split at h
  · rename_i l hl
    simp only [Option.bind_eq_some_iff, Option.guard_eq_some'] at h
    obtain ⟨_, ⟨hn, hu⟩, own, ho, initial, ha, changes, hb, _, hv, _, hd, hf⟩ := h
    have hm := List.mem_of_find?_eq_some hf
    refine ⟨(memberStatus_iff ..).mp (beq_iff_eq.mp hs), hi, j, g, l, own, initial, changes, hg, hl,
      Option.isNone_iff_eq_none.mp hn, Option.isNone_iff_eq_none.mp hu, ?_, ha, hb,
      List.contains_iff_mem.mp hd, hm, by simpa using List.find?_some hf, ?_⟩
    · cases hown : affine l.own <;> simp [hown, Except.toOption] at ho
      exact congrArg Except.ok ho
    · intro p hp
      have hv' := List.all_eq_true.mp (List.all_eq_true.mp hv alt hm) p hp
      simp only [Option.any_eq_true] at hv'
      obtain ⟨⟨kind, owner⟩, hv, hg⟩ := hv'
      exact ⟨kind, owner, hv, by simpa using hg⟩
  · cases h

/-- Exact operands contribute their row or a met rebuilt trained arm with its licensed premise.
    Only without exact forms may a point check or a premise alone suffice. -/
def RegimeMember (c : Cert) (rs : List Replay) (rows : List Row) (g : GOp) (rp : Replayed) (r : RegimeRead) : Prop :=
  ∃ t, r.tensor g = some t ∧ (∃ b, MemberAt c (regimePremise g r t) b) ∧
    ((∃ xs ps x row, regimeExact c rs (exacts c) rp r t = .ok (some (xs, ps)) ∧ x ∈ xs ∧
        nondegenerateRow c r x = some row ∧
        (row ∈ rows ∨ ∃ alt ∈ rows, TrainedChoice c rs (exacts c) r t xs alt ∧ Named c rs (regimePremise g r t)) ∧
        ∀ p ∈ ps, p ∈ (solvePremises c rs).map (·.premise)) ∨
      (regimeExact c rs (exacts c) rp r t = .ok none ∧
        ((∃ q, ForwardAt c rs r t q ∧ 0 ≤ q + r.gain) ∨ Named c rs (regimePremise g r t))))

/-- Each op has a forward call. Every recipe call for its regime reads replays and accounts for every member. -/
def Nondegenerate (c : Cert) (rs : List Replay) (rows : List Row) : Prop :=
  "nondegenerate" ∈ (Protocol.str c.assume "ds" "-").splitOn "|" →
  ∀ j g, c.ops[j]? = some g → recipeCalls c "F" j "forward" ≠ [] ∧
    ∀ k ∈ regimeCalls c j g, ∃ rp, rs.getD k (.error (.other s!"no call {k}")) = .ok rp ∧
      ∀ r ∈ rp.regimes, RegimeMember c rs rows g rp r

/-- A failed member cannot pass, even with no alternatives. An empty choice set is legitimate
    only for an op with no change: no own terms and no dropped, inherited or carried change.
    The op has one `Lazy` per exact-scale choice: some one uncovered (with the premise), or every one's rows imposed. -/
def LazyMember (c : Cert) (rs : List Replay) (rows : List Row) (j : Nat) (g : GOp) : Prop :=
  (∃ b, MemberAt c (nonLazyPremise g) b) ∧
  match lazyOf c rs (exacts c) j g with
  | .error _ => Named c rs (nonLazyPremise g)
  | .ok ls => ((∃ l ∈ ls, uncovered c rs g l ≠ none) ∧ Named c rs (nonLazyPremise g)) ∨
    ∀ l ∈ ls, ∀ a ∈ lazyRows c g l, ∃ alts, a = some alts ∧
      ((alts = [] ∧ l.own = [] ∧ l.reruns.any (·.dropped) = false ∧ noChange c rs j g l = .ok ()) ∨
        ∃ choice ∈ alts, ∀ r ∈ choice, r ∈ rows)

def Desired (c : Cert) (rs : List Replay) (rows : List Row) : Prop :=
  "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|" →
    ∀ j g, c.ops[j]? = some g → g.stream.isNone = true →
    (c.whatIf = [] → LazyMember c rs rows j g) ∧
    ∀ ls, lazyOf c rs (exacts c) j g = .ok ls → (∀ l ∈ ls, uncovered c rs g l = none) → ∀ l ∈ ls,
      ∀ alts, some alts ∈ lazyRows c g l → alts ≠ [] → ∃ choice ∈ alts, ∀ r ∈ choice, r ∈ rows

/-- No missing families in the strict check. A what-if can bypass only the families it accepts. -/
def Rebuilt (c : Cert) (rs : List Replay) (rows : List Row) : Prop :=
  (c.whatIf = [] → Nondegenerate c rs rows) ∧
  (∀ m, Except.error m ∈ desideratumEntries c rs → c.accepts m.family = true) ∧
    (∀ g ∈ c.ops, refusedOp c g = none) ∧
      ∀ (i : Nat) (kind o : String), c.vars[i]? = some (kind, o) →
        capped kind = true ∨ free kind = true ∨ c.accepts s!"kind {kind}" = true


theorem mem_entries_var {c : Cert} {rs : List Replay} {i : Nat} {kind o : String} {e : Entry}
    (hv : c.vars[i]? = some (kind, o)) (hc : capped kind = true)
    (he : e ∈ varEntries (lowerCall c) c rs (scales c rs (exacts c)) i kind) :
    e ∈ entries c rs := by
  have hi : i < c.vars.size := (Array.getElem?_eq_some_iff.mp hv).1
  simp only [entries, List.mem_append]
  refine Or.inl (Or.inr (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ?_⟩))
  simpa [hv, hc] using he

theorem mem_varEntries_slot {c : Cert} {rs : List Replay} {i : Nat} {kind : String} {j : Nat} {g : GOp}
    {channel : String} {e : Entry} (hg : c.ops[j]? = some g) (ho : ownedBy c g i = true)
    (hch : channel ∈ callChannels kind) (he : e ∈ slotEntries (lowerCall c) c rs (scales c rs (exacts c)) i kind j channel) :
    e ∈ varEntries (lowerCall c) c rs (scales c rs (exacts c)) i kind := by
  refine List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨(g, j), List.mem_zipIdx_iff_getElem?.mpr hg, ?_⟩)
  simp only [ho, ite_true]
  exact List.mem_flatMap.mpr ⟨channel, hch, he⟩

private def Imposes (rows : List Row) (es : List Entry) : Prop :=
  ∀ e ∈ es, ∃ w r, e = .ok (w, r) ∧ r ∈ rows

private theorem assumed_solve {c : Cert} {rs : List Replay} {s : Source} {a : Assessment} (ha : a ∈ assessments c rs)
    (hs : s ∈ a.assumed) : s.premise ∈ (solvePremises c rs).map (·.premise) :=
  List.mem_map_of_mem (List.mem_eraseDups.mpr
    (List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.mpr ⟨a, ha, hs⟩))))

private theorem fallback_sound {c : Cert} {rs : List Replay} {name : String} {es : List Entry} {rows : List Row}
    {used : List String} (hm : fallback c name es used ∈ assessments c rs)
    (h : Imposes rows (fallback c name es used).rows) : Named c rs name ∨ Imposes rows es := by
  unfold fallback at hm h
  dsimp only at hm h
  split at hm
  · rename_i ht
    have hs := (Bool.and_eq_true _ _).mp ht |>.2
    exact Or.inl ⟨(memberStatus_iff ..).mp (beq_iff_eq.mp hs), assumed_solve hm (List.mem_cons_self ..)⟩
  · rename_i hf
    rw [ite_eq_right hf] at h
    right
    intro e he
    obtain ⟨w, r, hr, hw⟩ := h _ (List.mem_map.mpr ⟨e, he, rfl⟩)
    cases e with
    | ok => exact ⟨w, r, hr, hw⟩
    | error => cases hr

private theorem fallback_error {c : Cert} {rs : List Replay} {name : String} {e : Rejection} {rows : List Row}
    (hm : fallback c name [.error e] ∈ assessments c rs)
    (h : Imposes rows (fallback c name [.error e]).rows) : Named c rs name := by
  rcases fallback_sound hm h with hn | hi
  · exact hn
  · obtain ⟨_, _, he, _⟩ := hi _ (List.mem_singleton_self _)
    cases he

private theorem foldl_pick_aux {α : Type} [LT α] [DecidableRel (α := α) (· < ·)] (v : Exp → α) :
    ∀ (xs : List Exp) (m : Exp), xs.foldl (fun m x => if v m < v x then x else m) m = m ∨
      xs.foldl (fun m x => if v m < v x then x else m) m ∈ xs
  | [], m => Or.inl rfl
  | x :: xs, m => by
    simp only [List.foldl_cons]
    rcases foldl_pick_aux v xs (if v m < v x then x else m) with h | h
    · rw [h]
      by_cases hlt : v m < v x <;> simp [hlt]
    · exact Or.inr (List.mem_cons_of_mem _ h)

/-- The checker's pick of the largest form of a nonempty list lies in it. -/
private theorem foldl_pick_mem {α : Type} [LT α] [DecidableRel (α := α) (· < ·)] (v : Exp → α) {xs : List Exp}
    (hxs : xs ≠ []) : xs.foldl (fun m x => if v m < v x then x else m) (xs.headD Exp.one) ∈ xs := by
  cases xs with
  | nil => exact absurd rfl hxs
  | cons a xs =>
    rcases foldl_pick_aux v (a :: xs) a with h | h
    · simpa only [List.headD_cons, h] using List.mem_cons_self ..
    · exact h

private theorem clear_member {c : Cert} {name : String} (h : failedHere c name ≠ true) :
    ∃ b, MemberAt c name b := by
  cases he : memberStatus c name with
  | none => exact absurd (by simp [failedHere, he]) h
  | some b => exact ⟨b, (memberStatus_iff ..).mp he⟩

private theorem regime_sound {c : Cert} {rs : List Replay} {g : GOp} {r : RegimeRead} {rp : Replayed}
    {rows : List Row} (hm : regimeAssessment c rs (exacts c) (scales c (witnessed c rs) (exacts c)) g rp r ∈ assessments c rs)
    (valid : ∀ a ∈ assessments c rs, Imposes rows a.rows) : RegimeMember c rs rows g rp r := by
  unfold regimeAssessment at hm
  split at hm
  · obtain ⟨_, _, he, _⟩ := valid _ hm _ (List.mem_singleton_self _)
    cases he
  · rename_i t ht
    split at hm
    · obtain ⟨_, _, he, _⟩ := valid _ hm _ (List.mem_singleton_self _)
      cases he
    rename_i hf
    refine ⟨t, ht, clear_member hf, ?_⟩
    dsimp only at hm
    split at hm
    · obtain ⟨_, _, he, _⟩ := valid _ hm _ (List.mem_singleton_self _)
      cases he
    · obtain ⟨_, _, he, _⟩ := valid _ hm _ (List.mem_singleton_self _)
      cases he
    · rename_i xs ps hne hex
      split at hm
      · rename_i row hr
        refine Or.inl ⟨xs, ps, _, row, hex, foldl_pick_mem _ (fun h => hne h), hr, ?_⟩
        split at hm
        · rename_i alt ha
          obtain ⟨hs, hc⟩ := conditionalRow_sound ha
          obtain ⟨_, _, he, hrow⟩ := valid _ hm _ (List.mem_singleton_self _)
          cases he
          exact ⟨Or.inr ⟨alt, hrow, hc, hs, assumed_solve hm (List.mem_cons_self ..)⟩, fun p hp =>
            assumed_solve hm (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨p, hp, rfl⟩))⟩
        · obtain ⟨_, _, he, hrow⟩ := valid _ hm _ (List.mem_singleton_self _)
          cases he
          exact ⟨Or.inl hrow, fun p hp => assumed_solve hm (List.mem_map.mpr ⟨p, hp, rfl⟩)⟩
      · obtain ⟨_, _, he, _⟩ := valid _ hm _ (List.mem_singleton_self _)
        cases he
    · rename_i hex
      refine Or.inr ⟨hex, ?_⟩
      split at hm
      · rename_i h
        simp only [Option.any_eq_true, decide_eq_true_eq] at h
        obtain ⟨q, hq, hg⟩ := h
        refine Or.inl ⟨q, ?_, hg⟩
        unfold regimeScale at hq
        unfold ForwardAt
        split at hq
        · rename_i hp
          obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp hq
          rw [ite_eq_left hp]
          exact ⟨i, hi, rfl⟩
        · rename_i hp
          rw [ite_eq_right hp]
          split at hq
          · rename_i hprod
            rw [ite_eq_left hprod]
            obtain ⟨v, hv, he⟩ := Option.bind_eq_some_iff.mp hq
            cases v with
            | error => cases he
            | ok =>
              cases he
              exact scales_sound hv
          · rename_i hprod
            rw [ite_eq_right hprod]
            exact (Option.some.inj hq).symm
      · exact Or.inr (fallback_error hm (valid _ hm))

private theorem nondegenerate_of_valid {c : Cert} {rs : List Replay} {rows : List Row}
    (valid : ∀ a ∈ assessments c rs, Imposes rows a.rows) : Nondegenerate c rs rows := by
  intro enabled j g hg
  have mem : ∀ a ∈ nondegenerateRows c rs (exacts c) (scales c (witnessed c rs) (exacts c)) j g, a ∈ assessments c rs := by
    intro a ha
    refine List.mem_flatMap.mpr ⟨"nondegenerate", enabled, ?_⟩
    have hj := (List.getElem?_eq_some_iff.mp hg).1
    refine List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj, ?_⟩
    rw [hg]
    exact ha
  unfold nondegenerateRows at mem
  split at mem
  · obtain ⟨_, _, he, _⟩ := valid _ (mem _ (List.mem_singleton_self _)) _ (List.mem_singleton_self _)
    cases he
  · rename_i hne
    refine ⟨by simpa using hne, fun k hk => ?_⟩
    cases he : rs.getD k (.error (.other s!"no call {k}")) with
    | error e =>
      have hm := mem _ (List.mem_flatMap.mpr ⟨k, hk, by
        rw [he]
        exact List.mem_singleton_self _⟩)
      obtain ⟨_, _, hbad, _⟩ := valid _ hm _ (List.mem_singleton_self _)
      cases hbad
    | ok rp =>
      refine ⟨rp, rfl, fun r hr => regime_sound ?_ valid⟩
      refine mem _ (List.mem_flatMap.mpr ⟨k, hk, ?_⟩)
      rw [he]
      exact List.mem_map.mpr ⟨r, hr, rfl⟩

private theorem complete_choice {c : Cert} {g : GOp} {why : Option Rejection}
    {a : Option (List (List Row))} {rows : List Row} {dropped : Bool} (h : Imposes rows (lazyChoice c g why dropped a)) :
    ∃ alts, a = some alts ∧ (alts = [] → dropped = false) ∧
      (alts ≠ [] → ∃ choice ∈ alts, ∀ r ∈ choice, r ∈ rows) := by
  cases a with
  | none =>
    obtain ⟨_, _, he, _⟩ := h _ (List.mem_singleton_self _)
    cases he
  | some alts =>
    refine ⟨alts, rfl, ?_, fun hne => ?_⟩
    · rintro rfl
      cases dropped with
      | false => rfl
      | true =>
        obtain ⟨_, _, he, _⟩ := h _ (List.mem_singleton_self _)
        cases he
    obtain ⟨first, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
    simp only [lazyChoice] at h
    split at h
    · rename_i ys hf
      refine ⟨ys, List.mem_of_find?_eq_some hf, fun r hr => ?_⟩
      obtain ⟨_, _, he, hmem⟩ := h _ (List.mem_map.mpr ⟨r, hr, rfl⟩)
      cases he
      exact hmem
    · split at h
      · obtain ⟨_, _, he, _⟩ := h _ (List.mem_singleton_self _)
        cases he
      · refine ⟨first, by simp, fun r hr => ?_⟩
        obtain ⟨_, _, he, hmem⟩ := h _ (List.mem_map.mpr ⟨r, hr, rfl⟩)
        cases he
        exact hmem

private theorem loop_noChange {c : Cert} {rs : List Replay} {j : Nat} {g : GOp} :
    ∀ ls : List Lazy, (forIn ls PUnit.unit fun l _ => if (l.own.isEmpty && !l.reruns.any (·.dropped)) = true then
          match noChange c rs j g l with
          | Except.error err => Except.error err
          | Except.ok _ => (pure (ForInStep.yield PUnit.unit) : Checked (ForInStep PUnit))
        else pure (ForInStep.yield PUnit.unit)) = .ok v →
      ∀ l ∈ ls, (l.own.isEmpty && !l.reruns.any (·.dropped)) = true → noChange c rs j g l = .ok ()
  | [] => fun _ l hl => absurd hl List.not_mem_nil
  | a :: ls => fun h l hl ho => by
    simp only [List.forIn_cons] at h
    by_cases ha : (a.own.isEmpty && !a.reruns.any (·.dropped)) = true
    · simp only [ha, ite_true] at h
      cases hn : noChange c rs j g a with
      | error e => simp [hn, bind, Except.bind] at h
      | ok u =>
        simp only [hn, pure, Except.pure] at h
        rcases List.mem_cons.mp hl with rfl | hl
        · exact hn
        · exact loop_noChange ls h l hl ho
    · simp only [ha, ite_false, pure, Except.pure] at h
      rcases List.mem_cons.mp hl with rfl | hl
      · exact absurd ho ha
      · exact loop_noChange ls h l hl ho

/-- Every `Lazy` the op yields is checked: each with no own change and no dropped part has no change at all. -/
private theorem lazyOf_valid {c : Cert} {rs : List Replay} {j : Nat} {g : GOp} {ls : List Lazy}
    (h : lazyOf c rs (exacts c) j g = .ok ls) :
    failedHere c (nonLazyPremise g) = false ∧
      ∀ l ∈ ls, (l.own.isEmpty && !l.reruns.any (·.dropped)) = true → noChange c rs j g l = .ok () := by
  cases hf : failedHere c (nonLazyPremise g) with
  | true => simp [lazyOf, hf, throw, bind, Except.bind] at h
  | false =>
    refine ⟨rfl, ?_⟩
    cases hd : lazyData c rs (exacts c) j g with
    | error => simp [lazyOf, hf, hd, bind, Except.bind] at h
    | ok data =>
      simp only [lazyOf, hf, hd, bind, Except.bind, Bool.false_eq_true, ite_false] at h
      split at h
      · cases h
      · rename_i heq
        cases h
        exact loop_noChange _ (by convert heq; cases noChange c rs j g ‹Lazy› <;> rfl)

private theorem empty_own {c : Cert} {g : GOp} {l : Lazy} (ha : some [] ∈ lazyRows c g l) : l.own = [] := by
  obtain ⟨_, _, he⟩ := List.mem_map.mp ha
  cases h : l.own with
  | nil => rfl
  | cons => simp [h, List.mapM_cons, Option.bind_eq_some_iff] at he

private theorem lazyMember_of_valid {c : Cert} {rs : List Replay} {rows : List Row} {j : Nat} {g : GOp}
    (hm : lazyAssessment c rs (exacts c) j g ∈ assessments c rs)
    (valid : ∀ a ∈ assessments c rs, Imposes rows a.rows) : LazyMember c rs rows j g := by
  unfold lazyAssessment at hm
  unfold LazyMember
  cases h : lazyOf c rs (exacts c) j g with
  | error =>
    simp only [h] at hm
    have hn := fallback_error hm (valid _ hm)
    exact ⟨⟨true, hn.1⟩, hn⟩
  | ok ls =>
    obtain ⟨hf, hc⟩ := lazyOf_valid h
    refine ⟨clear_member (by simp [hf]), ?_⟩
    simp only [h] at hm
    have raw : ((∃ l ∈ ls, uncovered c rs g l ≠ none) ∧ Named c rs (nonLazyPremise g)) ∨
        Imposes rows (ls.flatMap fun l => (lazyRows c g l).flatMap
          (lazyChoice c g (ls.findSome? (uncovered c rs g)) (l.reruns.any (·.dropped)))) := by
      split at hm
      · exact Or.inr (valid _ hm)
      · rename_i hsome
        refine (fallback_sound hm (valid _ hm)).imp_left fun hn => ⟨?_, hn⟩
        obtain ⟨l, hl, hw⟩ : ∃ x ∈ ls, ¬uncovered c rs g x = none := by simpa using hsome
        exact ⟨l, hl, hw⟩
    refine raw.imp_right fun himp l hl a ha => ?_
    obtain ⟨alts, rfl, kept, choose⟩ := complete_choice fun e he =>
      himp e (List.mem_flatMap.mpr ⟨l, hl, List.mem_flatMap.mpr ⟨a, ha, he⟩⟩)
    refine ⟨alts, rfl, ?_⟩
    by_cases empty : alts = []
    · subst alts
      have ho := empty_own ha
      have hd := kept rfl
      exact Or.inl ⟨rfl, ho, hd, hc l hl (by simp [ho, hd])⟩
    · exact Or.inr (choose empty)

private theorem lazy_mem {c : Cert} {rs : List Replay} {j : Nat} {g : GOp}
    (hn : "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|") (hg : c.ops[j]? = some g)
    (hs : g.stream.isNone = true) : lazyAssessment c rs (exacts c) j g ∈ assessments c rs := by
  have hj : j < c.ops.length := (List.getElem?_eq_some_iff.mp hg).1
  refine List.mem_flatMap.mpr ⟨"non_lazy", hn, ?_⟩
  exact List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj, by simp [hg, hs]⟩

/-- Where every choice of the op is covered, the selected alternative contributes every row of its conjunction. -/
theorem lazyEntries_covered {c : Cert} {rs : List Replay} {ex : List (String × Exact)} {j : Nat} {g : GOp}
    {ls : List Lazy} {l : Lazy} (hl : lazyOf c rs ex j g = .ok ls) (hu : ∀ l ∈ ls, uncovered c rs g l = none)
    (hmem : l ∈ ls) {alts : List (List Row)} (ha : some alts ∈ lazyRows c g l) (hne : alts ≠ []) :
    ∃ choice ∈ alts, ∀ r ∈ choice, ∃ w, Except.ok (w, r) ∈ (lazyAssessment c rs ex j g).rows := by
  obtain ⟨first, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
  have hw : ls.findSome? (uncovered c rs g) = none := List.findSome?_eq_none_iff.mpr hu
  simp only [lazyAssessment, hl, hw, Option.isNone_none, ite_true]
  suffices ∃ choice ∈ first :: rest, ∀ r ∈ choice, ∃ w, Except.ok (w, r) ∈
      lazyChoice c g none (l.reruns.any (·.dropped)) (some (first :: rest)) by
    obtain ⟨ys, hy, he⟩ := this
    refine ⟨ys, hy, fun r hr => ?_⟩
    obtain ⟨w, hw⟩ := he r hr
    exact ⟨w, List.mem_flatMap.mpr ⟨l, hmem, List.mem_flatMap.mpr ⟨_, ha, hw⟩⟩⟩
  simp only [lazyChoice]
  split
  · rename_i ys hf
    exact ⟨ys, List.mem_of_find?_eq_some hf, fun r hr => ⟨_, List.mem_map.mpr ⟨r, hr, rfl⟩⟩⟩
  · exact ⟨first, by simp, fun r hr => ⟨_, List.mem_map.mpr ⟨r, hr, rfl⟩⟩⟩

/-- Every entry `ok` and held in `rows`: the recipe's rows are all in `rows`, and what it refuses is absent. -/
theorem imposed (c : Cert) (rs : List Replay) (rows : List (String × Row))
    (h : ∀ e ∈ entries c rs, ∃ w r, e = .ok (w, r) ∧ (w, r) ∈ rows) :
    Imposed c rs (rows.map (·.2)) ∧ Desired c rs (rows.map (·.2)) ∧ Rebuilt c rs (rows.map (·.2)) := by
  have held : ∀ e ∈ entries c rs, ∃ w r, e = .ok (w, r) ∧ r ∈ rows.map (·.2) := fun e he => by
    obtain ⟨w, r, rfl, hr⟩ := h e he
    exact ⟨w, r, rfl, List.mem_map.mpr ⟨(w, r), hr, rfl⟩⟩
  have noError : ∀ m, Except.error m ∉ entries c rs := fun m hm => by
    obtain ⟨_, _, he, _⟩ := held _ hm
    cases he
  have desired : ∀ e ∈ desideratumEntries c rs, (∃ w r, e = .ok (w, r)) → e ∈ entries c rs := fun e he hok => by
    obtain ⟨w, r, rfl⟩ := hok
    simp only [entries, List.mem_append]
    exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inr (List.mem_filter.mpr ⟨he, rfl⟩)))))
  have valid : c.whatIf = [] → ∀ a ∈ assessments c rs, Imposes (rows.map (·.2)) a.rows := by
    intro strict a ha e he
    apply held
    simp only [entries, List.mem_append]
    refine Or.inl (Or.inl (Or.inl (Or.inl (Or.inr (List.mem_filter.mpr ⟨List.mem_flatMap.mpr ⟨a, ha, he⟩, ?_⟩)))))
    cases e <;> simp [Cert.accepts, strict]
  refine ⟨⟨fun i kind o hv hc => ?_, fun g hg hm e he => held e ?_⟩, fun hn j g hg hs =>
    ⟨fun strict => lazyMember_of_valid (lazy_mem hn hg hs) (valid strict), fun ls hl hu l hmem alts ha hne => ?_⟩,
    ⟨fun strict => nondegenerate_of_valid (valid strict), fun m hm => ?_, fun g hg => ?_, fun i kind o hv => ?_⟩⟩
  · have hvar : ∀ e ∈ varEntries (lowerCall c) c rs (scales c rs (exacts c)) i kind, ∃ w r, e = .ok (w, r) ∧ r ∈ rows.map (·.2) :=
      fun e he => held e (mem_entries_var hv hc he)
    refine ⟨?_, fun j g hg ho channel hch => ?_⟩
    · obtain ⟨w, r, he, hr⟩ := hvar _ (List.mem_cons_self ..)
      cases he
      exact hr
    · have hslot : ∀ e ∈ slotEntries (lowerCall c) c rs (scales c rs (exacts c)) i kind j channel,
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
  · obtain ⟨choice, hc, he⟩ := lazyEntries_covered hl hu hmem ha hne
    refine ⟨choice, hc, fun r hr => ?_⟩
    obtain ⟨w, he⟩ := he r hr
    obtain ⟨_, _, hok, hr'⟩ := held _ (desired _ (List.mem_flatMap.mpr ⟨_, lazy_mem hn hg hs, he⟩) ⟨w, r, rfl⟩)
    cases hok
    exact hr'
  · by_contra hne
    apply noError m
    simp only [entries, List.mem_append]
    exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inr (List.mem_filter.mpr ⟨hm, by simpa using hne⟩)))))
  · cases hr : refusedOp c g with
    | none => rfl
    | some m =>
      exfalso
      apply noError m
      simp only [entries, List.mem_append]
      exact Or.inl (Or.inl (Or.inr (List.mem_filterMap.mpr ⟨g, hg, by simp [hr]⟩)))
  · have hi : i < c.vars.size := (Array.getElem?_eq_some_iff.mp hv).1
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
    simp only [Option.orElse_eq_or, Option.or_eq_none_iff] at h
    replace h := h.2
    obtain ⟨⟨w, r'⟩, hm, rfl⟩ := List.mem_map.mp hr'
    have hle := List.find?_eq_none.mp (Option.map_eq_none_iff.mp h) _ hm
    rw [evalR_cast]
    exact_mod_cast (by simpa using hle)

/-- Empty alternatives after a drop cannot pass as absence of change. Even if no row of
    this member enters the dual, the strict recipe needs its licensed, reported premise. -/
theorem dropped_named {c : Cert} {j : Nat} {g : GOp} {ls : List Lazy} {l : Lazy}
    (h : unmet c = none) (strict : c.whatIf = [])
    (enabled : "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|")
    (hg : c.ops[j]? = some g) (hs : g.stream.isNone)
    (hlazy : lazyOf c (replays c) (exacts c) j g = .ok ls) (hl : l ∈ ls)
    (hempty : some [] ∈ lazyRows c g l) (hd : l.reruns.any (·.dropped)) :
    Named c (replays c) (nonLazyPremise g) := by
  obtain ⟨rows, hreq, _⟩ := unmet_none c h
  have des := (imposed c (replays c) rows (required_ok c (replays c) rows hreq)).2.1
  have member := ((des enabled j g hg hs).1 strict).2
  rw [hlazy] at member
  rcases member with hname | imposedRows
  · exact hname.2
  · obtain ⟨alts, eq, covered⟩ := imposedRows l hl _ hempty
    cases eq
    simp [hd] at covered

/-- `unmet` none: every lookup-led average read from both sides has a lookup reaching its normed sum's replayed
    forward scale (`ledFault_sound`), not only its `F` at `x*`; definitional. -/
theorem unmet_led (c : Cert) (h : unmet c = none) :
    ledFault c (replays c) (scales c (replays c) (exacts c)) = none := by
  unfold unmet at h
  split at h
  · simp at h
  · simp only [Option.orElse_eq_or, Option.or_eq_none_iff] at h
    exact h.1

theorem nondegenerate_met {c : Cert} (h : unmet c = none) (strict : c.whatIf = []) :
    ∃ rows, required c (replays c) = .ok rows ∧ Nondegenerate c (replays c) (rows.map (·.2)) ∧
      Feasible (rows.map (·.2)) (fun i => ((c.lp.at i : ℚ) : ℝ)) := by
  obtain ⟨rows, hreq, hf⟩ := unmet_none c h
  exact ⟨rows, hreq, (imposed c (replays c) rows (required_ok c (replays c) rows hreq)).2.2.1 strict, hf⟩

theorem named_reported {c : Cert} {rs : List Replay} {name : String} (h : Named c rs name) (k : Nat) :
    name ∈ (readsOf c rs (solvePremises c rs) k).2.1.map (·.premise) :=
  let ⟨s, hs, he⟩ := List.mem_map.mp h.2
  List.mem_map.mpr ⟨s, List.mem_eraseDups.mpr (List.mem_append_left _ hs), he⟩

/-- The premises a bound's reads carry are the same ones the solve's: a premise the solve names is reported with every
    certified upper bound, whichever rows its multipliers weigh, so a read of the bound rests on it. -/
theorem named_reported_ub {c : Cert} {rs : List Replay} {name : String} (h : Named c rs name) (j : Nat) :
    name ∈ (readsOfUb c rs (solvePremises c rs) j).2.1.map (·.premise) :=
  let ⟨s, hs, he⟩ := List.mem_map.mp h.2
  List.mem_map.mpr ⟨s, List.mem_eraseDups.mpr (List.mem_append_left _ hs), he⟩

/-- The strict check (`cert`, no families) accepts no family: every gate a what-if relaxes holds. -/
theorem accepts_strict {c : Cert} (h : c.whatIf = []) (family : String) :
    c.accepts family = false ∧ c.acceptsDecided family = false := by
  simp [Cert.accepts, Cert.acceptsDecided, h]

/-- What the two LP checks establish with `pins` held at the reported point. -/
def Certified (c : Cert) (k : Nat) (pins : List Nat) : Prop :=
    let ds := splitsOf c (replays c)
    let lp := sub c ds (masked c.lp.rows (errors c)) k
    (∃ t, c.lp.steps[k]? = some t ∧ t.target ∈ lp.order) ∧
    ∃ rows : List (String × Row), required c (replays c) = .ok rows ∧ Imposed c (replays c) (rows.map (·.2)) ∧
      Desired c (replays c) (rows.map (·.2)) ∧ Rebuilt c (replays c) (rows.map (·.2)) ∧
      LexMaxU ds (c.lp.rows ++ rows.map (·.2)) pins lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMaxU ds lp.rows pins lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      ∀ (i : Nat) (r : Row), lp.rows[i]? = some r → r = ⟨[], 0⟩ ∨
        (c.lp.rows[i]? = some r ∧ ∃ w, c.whys[i]? = some w ∧ rowError c (replays c) r w = none)

/-- The headline: a coefficient the report certifies (`verdict` none over `errors` and `unmet`) is lexicographically
    maximal, in closure order holding the pins read, over the listed rows together with the checker's rebuild of the
    rows the recipe imposes on the bound graph (`required`, holding every `Imposed` row, none of the families it
    refuses present: `Rebuilt`). In the strict check every enabled read is clear of applicable failures
    (`MemberAt`); a premise needs permission at these weights and is reported (`Named`). The LP its bound rests on has only `0 ≤ 0` rows and listed rows whose
    justification checked (`accepts_strict`: in the strict check). In a what-if (`whatIf ≠ []`) the rows, recipe rows,
    refusals, decided reads and call fields of the families it accepts are taken as given unchecked: a what-if, never
    a verdict. -/
theorem certified (c : Cert) (k : Nat) {why : Nat → Option Rejection}
    (h : verdict c (splitsOf c (replays c)) (errors c) (unmet c) why k = none) :
    (∀ p ∈ pinReads c (splitsOf c (replays c)) k, why p = none) ∧
      Certified c k (pinReads c (splitsOf c (replays c)) k) := by
  obtain ⟨hall, hmask, hunmet, hp, ht⟩ := verdict_none_lexMax c (splitsOf c (replays c)) (errors c) (unmet c) k h
  refine ⟨hp, ?_⟩
  unfold Certified
  intro lp
  obtain ⟨rows, hreq, hfeas⟩ := unmet_none c hunmet
  obtain ⟨himp, hdes, hreb⟩ := imposed c (replays c) rows (required_ok c (replays c) rows hreq)
  refine ⟨ht, rows, hreq, himp, hdes, hreb, lexMaxU_append _ _ _ _ _ _ hall hfeas, hmask, fun i r hr => ?_⟩
  rcases masked_row c.lp.rows (errors c) i r hr with h0 | ⟨hr', he⟩
  · exact Or.inl h0
  · obtain ⟨r', w, hr'', hw, hok⟩ := errors_none c i he
    rw [hr''] at hr'
    cases hr'
    exact Or.inr ⟨hr'', w, hw, hok⟩

/-- Recipe feasibility with actual divisor reads: the calls' facts (lower replay for attained changes; a change whose
    update the core does not show attained is no fact, imposed on the solved point only), each capped bound, and one
    alternative of each covered non-lazy row. -/
def Holds (c : Cert) (rs : List Replay) (s y : ℕ → ℝ) : Prop :=
  Satisfies (lowerCall c) (fun _ => lazyOf c rs (exacts c)) c rs s y

/-- The lazy table reads as `lazyOf` at every op. -/
theorem tableRead_eq (c : Cert) (rs : List Replay) {j : Nat} {g : GOp} (hg : c.ops[j]? = some g) :
    tableRead c rs (lazyThunk c rs) () j g = lazyOf c rs (exacts c) j g := by
  have h : (lazyTable c rs (exacts c))[j]? = some (lazyOf c rs (exacts c) j g) := by
    simp [lazyTable, List.getElem?_mapIdx, hg]
  simp only [tableRead, lazyThunk, Thunk.get, h]

/-- The checker's disjunctions are those of `lazyOf`. -/
theorem splitsOf_eq (c : Cert) (rs : List Replay) :
    splitsOf c rs = splits (fun _ => lazyOf c rs (exacts c)) c rs :=
  splits_congr fun _ _ hg => tableRead_eq c rs hg

/-- `checkRow` is its definition with `lazyOf` in place of the table. -/
theorem checkRow_eq (c : Cert) (rs : List Replay) (r : Row) (w : Why) :
    checkRow c rs r w =
      if readsMinimum c r.form then throw (Rejection.other "a row reads an exact minimum, which no justification may")
      else rowCheck (lowerCall c) (fun _ => lazyOf c rs (exacts c)) c rs r w := by
  rw [checkRow, rowCheck_congr (b := fun _ => lazyOf c rs (exacts c)) fun _ _ hg => tableRead_eq c rs hg]

/-- A justified row reads no exact minimum, and its check is the recipe's. -/
theorem checkRow_ok {c : Cert} {rs : List Replay} {r : Row} {w : Why} {read : Read}
    (h : checkRow c rs r w = .ok read) :
    readsMinimum c r.form = false ∧
      rowCheck (lowerCall c) (fun _ => lazyOf c rs (exacts c)) c rs r w = .ok read := by
  rw [checkRow_eq] at h
  split at h
  · cases h
  · rename_i hn
    exact ⟨by simpa using hn, h⟩

theorem justified_holds {c : Cert} {rs : List Replay} {s y : ℕ → ℝ} {r : Row} {w : Why}
    (hcap : CappedScales c s) (hy : Holds c rs s y) (h : rowError c rs r w = none)
    (hstrict : c.whatIf = []) : evalR r.form y ≤ r.bound := by
  unfold rowError at h
  split at h
  · rename_i read he
    exact rowCheck_implied hcap hy (checkRow_ok he).2
  · rename_i e _
    simp [(accepts_strict hstrict e.family).1] at h

/-- At the solved point every recipe entry is checked, in particular both operands have exact
    divisors even if just one operand supplies the row. -/
theorem imposed_holds {c : Cert} {rs : List Replay} {rows : List Row} (hstrict : c.whatIf = [])
    (hi : Imposed c rs rows) (hd : Desired c rs rows) (hf : Feasible rows (solved c)) :
    Holds c rs (exactPoint c (scales c rs (exacts c))) (solved c) := by
  refine ⟨fun i k o hv hc => ?_, fun i kind o hv hc j g hg ho ch hch k hk d hm _ => ?_,
    fun hn j g ls hg hs hl hu l hmem alts ha hne => ?_⟩
  · simpa [evalR] using hf _ (hi.1 i k o hv hc).1
  · have he : entry c (scales c rs (exacts c)) d ∈ callRows (lowerCall c) c rs (scales c rs (exacts c)) i kind k := by
      apply List.mem_filter.mpr
      refine ⟨List.mem_map.mpr ⟨.ok d, hm, rfl⟩, ?_⟩
      split
      · rename_i e _
        simp [(accepts_strict hstrict e.family).1]
      · rfl
    obtain ⟨w, r, hr, hmem⟩ := ((hi.1 i kind o hv hc).2 j g hg ho ch hch).2 k hk _ he
    exact (entry_spec hr).mp (hf r hmem)
  · obtain ⟨r, hr, hr'⟩ := (hd hn j g hg hs).2 ls hl hu l hmem alts ha hne
    exact ⟨r, hr, fun t ht => hf t (hr' t ht)⟩

/-- A covered op's every choice is covered. -/
theorem lazyCovers_covered {c : Cert} {rs : List Replay} {j : Nat} {g : GOp} {l : Lazy} {ls : List Lazy}
    {read : Read} (h : lazyCovers c rs j g l ls = .ok read) : ∀ l ∈ ls, uncovered c rs g l = none := by
  simp only [lazyCovers, bind, Except.bind] at h
  split at h
  · cases h
  · rename_i hu
    exact List.findSome?_eq_none_iff.mp (Option.eq_none_iff_forall_ne_some.mpr hu)

/-- In the strict check, a point meeting the recipe meets some alternative of every disjunction a proof may split on:
    the valid row, or a rebuilt non-laziness disjunction (the first row of the alternative the recipe's choice
    holds). -/
theorem splits_disjOk {c : Cert} {rs : List Replay} {s y : ℕ → ℝ} (hstrict : c.whatIf = [])
    (hy : Holds c rs s y) : DisjOk (splitsOf c rs) y := by
  rw [splitsOf_eq]
  intro d hd
  obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hd
  cases m with
  | none => exact ⟨⟨[], 0⟩, by simp, by simp [evalR]⟩
  | some m =>
    obtain ⟨e, read⟩ := m
    obtain ⟨d', -, hfind⟩ := List.mem_map.mp hm
    have hmem := List.mem_of_find?_eq_some hfind
    simp only [Option.elim]
    unfold unions at hmem
    split at hmem
    · simp at hmem
    · rename_i hn
      have hn' : "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|" := by
        simpa using hn
      obtain ⟨j, -, hj⟩ := List.mem_flatMap.mp hmem
      cases hg : c.ops[j]? with
      | none => simp [hg] at hj
      | some g =>
        simp only [hg] at hj
        by_cases hs : g.stream.isNone = true
        · simp only [hs, if_true] at hj
          cases hls : lazyOf c rs (exacts c) j g with
          | error _ => simp [hls] at hj
          | ok ls =>
            simp only [hls] at hj
            obtain ⟨l, hl, hl2⟩ := List.mem_flatMap.mp hj
            cases hcov : lazyCovers c rs j g l ls with
            | error err =>
              simp only [hcov, (accepts_strict hstrict err.family).1] at hl2
              simp at hl2
            | ok rd =>
              simp only [hcov] at hl2
              obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hl2
              cases o with
              | none => simp at hoe
              | some alts =>
                by_cases hemp : alts.isEmpty = true
                · simp [hemp] at hoe
                · simp only [hemp, Bool.false_eq_true, if_false, Option.some.injEq, Prod.mk.injEq] at hoe
                  obtain ⟨rfl, -⟩ := hoe
                  have hne : alts ≠ [] := by simpa using hemp
                  obtain ⟨choice, hc, hall'⟩ := (show Satisfies (lowerCall c) (fun _ => lazyOf c rs (exacts c)) c rs s y
                    from hy).desired hn' j g ls hg hs hls (lazyCovers_covered hcov) l hl alts ho hne
                  refine ⟨choice.headD ⟨[], 0⟩, List.mem_map.mpr ⟨choice, hc, rfl⟩, ?_⟩
                  cases choice with
                  | nil => simp [evalR]
                  | cons t ts => exact hall' t (by simp)
        · simp [hs] at hj

/-- A point meeting the recipe satisfies the masked rows: each is `0 ≤ 0` or a row whose justification checked. -/
theorem masked_holds (c : Cert) {s y : ℕ → ℝ} (hs : CappedScales c s) (hy : Holds c (replays c) s y)
    (hstrict : c.whatIf = []) : Feasible (masked c.lp.rows (errors c)) y := by
  intro r hr
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hr
  rcases masked_row c.lp.rows (errors c) i r hi with rfl | ⟨hr', he⟩
  · simp [evalR]
  · obtain ⟨r', w, hr'', hw, hok⟩ := errors_none c i he
    rw [hr''] at hr'
    cases hr'
    exact justified_holds hs hy hok hstrict

/-- A fold that keeps or appends each element keeps only elements of its start and its list. -/
theorem mem_foldl_kept {α : Type} (f : List α → α → List α) (hf : ∀ k p, ∀ x ∈ f k p, x ∈ k ∨ x = p) :
    ∀ (l k : List α) (x : α), x ∈ l.foldl f k → x ∈ k ∨ x ∈ l
  | [], _, _, h => .inl h
  | p :: ps, k, x, h => by
    rcases mem_foldl_kept f hf ps (f k p) x h with h | h
    · rcases hf k p x h with h | rfl
      · exact .inl h
      · exact .inr (List.mem_cons_self ..)
    · exact .inr (List.mem_cons_of_mem _ h)

/-- Strict check only. Every row `relaxedRows` proposes holds at every point meeting the recipe at capped divisor
    scales: it checks as a listed row with its justification (`rowError` none), so listing it adds no constraint the
    recipe does not imply. The decider's own soundness; the certificate listing it is re-checked regardless. -/
theorem relaxedRows_holds {c : Cert} {s y : ℕ → ℝ} (hs : CappedScales c s) (hy : Holds c (replays c) s y)
    (hstrict : c.whatIf = []) {p : Row × Why} (hp : p ∈ relaxedRows c) : evalR p.1.form y ≤ p.1.bound := by
  unfold relaxedRows at hp
  rcases mem_foldl_kept _ (fun k q x hx => by split at hx <;> simp_all) _ [] p hp with h | h
  · simp at h
  obtain ⟨⟨⟨_, w⟩, e⟩, -, hm⟩ := List.mem_flatMap.mp h
  rcases e with _ | e <;> cases w <;> simp only [List.mem_map, List.mem_filter, List.not_mem_nil] at hm
  all_goals
    obtain ⟨r, ⟨-, hf⟩, rfl⟩ := hm
    simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hf
    exact justified_holds hs hy hf.1.1 hstrict

/-- Strict check only. No competitor at any capped divisor scales improves the target while preserving
    its closure's earlier targets and pins. The solved point meets the recipe at its own scales. `exactPoint` defaults
    unavailable scales to 0; `entry_scales` shows every divisor read by a checked entry is available. -/
theorem certified_maximal (c : Cert) (k : ℕ) {step : Step} (hk : c.lp.steps[k]? = some step)
    {why : Nat → Option Rejection} (h : verdict c (splitsOf c (replays c)) (errors c) (unmet c) why k = none)
    (hstrict : c.whatIf = []) :
    let rs := replays c
    let lp := sub c (splitsOf c rs) (masked c.lp.rows (errors c)) k
    Holds c rs (exactPoint c (scales c rs (exacts c))) (solved c) ∧ CappedScales c (exactPoint c (scales c rs (exacts c))) ∧
      ∀ s y, CappedScales c s → Holds c rs s y →
        (∀ j ∈ lp.pins ++ lp.order.take (lp.order.idxOf step.target), y j = solved c j) →
        y step.target ≤ solved c step.target := by
  intro rs lp
  obtain ⟨_, ⟨t, ht, hm⟩, rows, _, hi, hd, _, hfull, hmax, -⟩ := certified c k h
  have hstar := imposed_holds hstrict hi hd (fun r hr => hfull.1 r (List.mem_append_right _ hr))
  refine ⟨hstar, scales_capped hstar, ?_⟩
  intro s y hs hy hfix
  have feasible : Feasible lp.rows y := masked_holds c hs hy hstrict
  have eq := Option.some.inj (ht.symm.trans hk)
  subst t
  have hb := hmax.2 _ (List.idxOf_lt_length_of_mem hm) y feasible (splits_disjOk hstrict hy) hfix
  simpa only [List.getElem_idxOf] using! hb

/-- Strict check only. **The certified values are the unique lex maximum.** A point that meets the recipe at any capped
    divisor scales, agrees with the solved point on the justified pins (an unjustified one stays a lex objective, `heldPins`), and at no lex step up to `k` falls below it where it
    agrees on every earlier step, agrees with it on every lex step up to `k`. The lex order is the certificate's steps,
    which a certified coefficient has as the graph's (`verdict_none`, `Cert.objective`). -/
theorem certified_unique (c : Cert) (k : ℕ) {why : Nat → Option Rejection}
    (h : verdict c (splitsOf c (replays c)) (errors c) (unmet c) why k = none) (hstrict : c.whatIf = [])
    {s y : ℕ → ℝ} (hs : CappedScales c s) (hy : Holds c (replays c) s y) (hpins : ∀ p ∈ c.lp.pins, why p = none → y p = solved c p)
    (hge : ∀ j ≤ k, ∀ t, c.lp.steps[j]? = some t →
      (∀ i < j, ∀ u, c.lp.steps[i]? = some u → y u.target = solved c u.target) → solved c t.target ≤ y t.target) :
    ∀ j ≤ k, ∀ t, c.lp.steps[j]? = some t → y t.target = solved c t.target := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj t ht
    have hprev : ∀ i < j, ∀ u, c.lp.steps[i]? = some u → y u.target = solved c u.target :=
      fun i hi u hu => ih i hi (by omega) u hu
    refine le_antisymm ?_ (hge j hj t ht hprev)
    refine (certified_maximal c j ht (verdict_prefix h hj) hstrict).2.2 s y hs hy fun v hv => ?_
    rcases List.mem_append.mp hv with hp | ho
    · exact hpins v (List.mem_filter.mp hp).1 (stepVerdict_pins ((verdict_none h).2 j hj) v hp)
    · obtain ⟨i, hi, u, hu, rfl⟩ := sub_order_before c _ _ ht v ho
      exact hprev i hi u hu

/-- Strict check only. **A certified bound** (`ubVerdict` none): at every capped divisor scales that meet the recipe,
    the form is at most its value at the solved point, wherever the pins it holds fixed agree with it. -/
theorem certified_ub (c : Cert) (j : ℕ) {why : Nat → Option Rejection}
    (h : ubVerdict c (splitsOf c (replays c)) (errors c) (unmet c) why j = none) (hstrict : c.whatIf = []) :
    let rs := replays c
    Holds c rs (exactPoint c (scales c rs (exacts c))) (solved c) ∧ CappedScales c (exactPoint c (scales c rs (exacts c))) ∧
      ∃ form, (c.ubs[j]?).map (·.1) = some form ∧ ∀ s y, CappedScales c s → Holds c rs s y →
        (∀ k ∈ c.ubPins (splitsOf c rs) j, y k = solved c k) → evalR form y ≤ evalR form (solved c) := by
  intro rs
  obtain ⟨hrec, hfeas, -, form, hform, hb⟩ := ubVerdict_none_bound c (splitsOf c rs) (errors c) (unmet c) h
  obtain ⟨rows, hreq, hrows⟩ := unmet_none c hrec
  obtain ⟨hi, hd, -⟩ := imposed c rs rows (required_ok c rs rows hreq)
  have hstar := imposed_holds hstrict hi hd hrows
  refine ⟨hstar, scales_capped hstar, form, hform, fun s y hs hy hfix => ?_⟩
  exact hb y (masked_holds c hs hy hstrict) (splits_disjOk hstrict hy) hfix

/-- For a two-sided candidate, `exactOf` takes the values operand's exact forms.
    This describes replay, not the physical lower bound. -/
theorem exactOf_average (c : Cert) (known : List (String × Exact)) (j : Nat) (g : GOp) (hp : g.passes = none)
    (ha : c.coreAverage j = some true) (hs : g.split = false) (hz : (g.node c).zero = false) :
    exactOf c known j g = (g.overlap.valueInput g.ins).elim (pure Option.none) (exactInput known) := by
  simp [exactOf, hp, ha, hs, hz]

private theorem addsParam_spec {e : Expr} {i : Nat} (h : addsParam e = some i) :
    ∃ c grown present, e = .claim c (.cons "a" (.input i) (.cons "b" (.orElse (.var .sigma)
      (.need (.var .grown) grown)) .nil)) present ∧ c.name = "add_forward" := by
  unfold addsParam at h
  split at h
  · rename_i c j w pr
    split at h
    · rename_i hn
      cases h
      exact ⟨c, w, pr, rfl, by simpa using hn⟩
    · cases h
  · cases h

/-- A decided `passes` is its term's copy (`Scalar.atInit`, sound by `Scalar.Sample.atInit_passes`) with no input known
    zero, at an op starting no stream; or, without a term, an op whose kind's forward rule (`Rules.Gen`) is
    `add_forward` of that input and the parameter's own scale, with a parameter declared exactly zero (`law=zero`) and
    read through no value map. Trusted: the
    emitted `kind` links that rule shape to the value `x + b`, and the program is the op's term. -/
theorem passes_spec {g : GOp} {i : Nat} (h : g.passes = some i) :
    (g.prog.isSome = true ∧ g.stream ≠ some g.out ∧
      ∃ r, g.atInit (g.ins.map fun _ => false) = some r ∧ r.passes = some i) ∨
    (g.prog = none ∧ g.param.isSome = true ∧ g.mapped = false ∧ Protocol.str g.fields "law" "-" = "zero" ∧
      ∃ rs c grown present, Gen.forwardRules (Protocol.str g.fields "kind" "") = some rs ∧
        rs.forward = .claim c (.cons "a" (.input i) (.cons "b" (.orElse (.var .sigma) (.need (.var .grown) grown)) .nil))
          present ∧ c.name = "add_forward") := by
  unfold GOp.passes at h
  split at h
  · rename_i hp
    split at h
    · cases h
    · rename_i hs
      refine .inl ⟨hp, fun e => hs (by simp [e]), ?_⟩
      cases e : g.atInit (g.ins.map fun _ => false) with
      | none => rw [e] at h; cases h
      | some r => rw [e] at h; exact ⟨r, rfl, h⟩
  · rename_i hp
    split at h
    · rename_i hg
      simp only [GOp.paramZero, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hg
      obtain ⟨⟨hq, hm⟩, hl⟩ := hg
      refine .inr ⟨by simpa using hp, hq, hm, hl, ?_⟩
      generalize hr : Gen.forwardRules (Protocol.str g.fields "kind" "") = r at h
      cases r with
      | none => simp only [Option.bind_none] at h; cases h
      | some rs =>
        simp only [Option.bind_some] at h
        obtain ⟨c, w, pr, he, hn⟩ := addsParam_spec h
        exact ⟨rs, c, w, pr, rfl, he, hn⟩
    · cases h

/-- A decided `zero`: with a term, its jet at init is `now` (`Scalar.atInit`, sound by `Scalar.Sample.jet_sound` under
    the divisor guard), with each input zero only where an op before it was decided zero, and at a stream start every
    op updating the stream was zero in the sweep read (`held`); without one, the sent field. -/
theorem decideZero_spec {g : GOp} {done : List GOp} {prev : List ZeroKey} (h : g.decideZero done prev = true) :
    (g.atInit (g.ins.map fun t => (done.find? (·.out == t)).any (·.zero)) = none ∧ g.zero = true) ∨
      ∃ r, g.atInit (g.ins.map fun t => (done.find? (·.out == t)).any (·.zero)) = some r ∧ r.zero = true ∧
        g.held prev = true := by
  unfold GOp.decideZero at h
  split at h
  · rename_i e
    exact .inl ⟨e, h⟩
  · rename_i r e
    exact .inr ⟨r, e, (Bool.and_eq_true_iff.mp h).1, (Bool.and_eq_true_iff.mp h).2⟩

theorem zeroSweep_append (pre : List GOp) (o : GOp) (prev : List ZeroKey) :
    zeroSweep (pre ++ [o]) prev = zeroSweep pre prev ++ [{ o with zero := o.decideZero (zeroSweep pre prev) prev }] := by
  simp [zeroSweep, List.foldl_append]

theorem zeroSweep_length (ops : List GOp) (prev : List ZeroKey) : (zeroSweep ops prev).length = ops.length := by
  induction ops using List.reverseRecOn with
  | nil => simp [zeroSweep]
  | append_singleton pre o ih => simp [zeroSweep_append, ih]

/-- A sweep's op `j` is op `j` with its `zero` decided over the sweep's ops before it. -/
theorem zeroSweep_spec {ops : List GOp} {prev : List ZeroKey} {j : Nat} {g : GOp}
    (h : (zeroSweep ops prev)[j]? = some g) :
    ∃ o, ops[j]? = some o ∧ g = { o with zero := o.decideZero ((zeroSweep ops prev).take j) prev } := by
  induction ops using List.reverseRecOn generalizing j g with
  | nil => simp [zeroSweep] at h
  | append_singleton pre o ih =>
    have hl := zeroSweep_length pre prev
    rw [zeroSweep_append] at h ⊢
    rcases Nat.lt_or_ge j pre.length with hj | hj
    · rw [List.getElem?_append_left (by omega)] at h
      obtain ⟨o', ho, rfl⟩ := ih h
      refine ⟨o', by rw [List.getElem?_append_left hj]; exact ho, ?_⟩
      rw [List.take_append_of_le_length (by omega)]
    · rcases Nat.eq_or_lt_of_le hj with e | e
      · subst e
        rw [List.getElem?_append_right (by omega)] at h
        simp only [hl, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at h
        refine ⟨o, by simp, ?_⟩
        rw [← h, ← hl, List.take_left]
      · rw [List.getElem?_eq_none (by simp [hl]; omega)] at h
        cases h

/-- `decideZeros` is a fixed point of the sweep (each op's `zero` is `decideZero` over the ops before it, reading
    the result as the previous sweep, `zeroSweep_spec`), or the fallback, where no term decides a zero. -/
theorem zeroFix_spec (ops : List GOp) (n : Nat) (prev : List ZeroKey) :
    zeroFix ops n prev = zeroSweep ops ((zeroFix ops n prev).map zeroKey) ∨
      zeroFix ops n prev = zeroFallback ops := by
  induction n generalizing prev with
  | zero => exact .inr rfl
  | succ n ih =>
    simp only [zeroFix]
    split
    · rename_i e
      rw [eq_of_beq e]
      exact .inl rfl
    · exact ih _

theorem decideZeros_spec (ops : List GOp) :
    decideZeros ops = zeroSweep ops ((decideZeros ops).map zeroKey) ∨ decideZeros ops = zeroFallback ops :=
  zeroFix_spec ops _ _

/-- A decided `sends` and `live`: with a term, each is its output `reached` from the ops after it and the slot read by
    its term's tangent (`GOp.liveSlots`, whose dead slots have a zero tangent: `liveSlots_dead_input`,
    `liveSlots_dead_param`), not `cut`; without one, the sent fields. A `true` is a may-reach, trusted as reach. -/
theorem decideLive_spec (g : GOp) (later : List GOp) :
    (g.liveSlots = none ∧ g.decideLive later = g) ∨
      ∃ ins own, g.liveSlots = some (ins, own) ∧
        g.decideLive later = { g with sends := ins.mapIdx fun i b => g.reached later && b && !g.cut.contains (some i),
                                      live := g.reached later && own && !g.cut.contains none } := by
  unfold GOp.decideLive
  split
  · rename_i e
    exact .inl ⟨e, rfl⟩
  · rename_i ins own e
    exact .inr ⟨ins, own, e, rfl⟩

/-- The step `GOp.liveSlots` reads: no slot assumed zero, none moved. -/
def liveStep (g : GOp) (p : Scalar.Program) : Scalar.Step :=
  let start := List.replicate (p.arity + (g.param.map fun _ => 1).getD 0) false
  ⟨start, start, start⟩

/-- An input slot `GOp.liveSlots` calls dead has a zero tangent on any execution of its term's program in that slot's
    direction (`Scalar.Sample.liveSlots_dead`). -/
theorem liveSlots_dead_input {A : Type} [AddCommGroup A] {g : GOp} {p : Scalar.Program} {masked empty : Bool}
    {ins : List Bool} {own : Bool} {i : Nat} {o : Scalar.Sample A}
    (hp : g.program = some (p, masked, empty)) (hl : g.liveSlots = some (ins, own)) (hi : ins[i]? = some false)
    (run : Scalar.Sample.Execution (liveStep g p) i p.nodes o) : o.d = 0 := by
  unfold GOp.liveSlots at hl
  rw [hp] at hl
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hl
  rw [← hl.1, List.getElem?_take] at hi
  split at hi
  · exact Scalar.Sample.liveSlots_dead run hi
  · cases hi

/-- Its parameter's slot, where `GOp.liveSlots` calls it dead, has a zero tangent likewise. -/
theorem liveSlots_dead_param {A : Type} [AddCommGroup A] {g : GOp} {p : Scalar.Program} {masked empty : Bool}
    {ins : List Bool} {o : Scalar.Sample A} (hp : g.program = some (p, masked, empty))
    (hl : g.liveSlots = some (ins, false)) (hq : g.param.isSome = true)
    (run : Scalar.Sample.Execution (liveStep g p) p.arity p.nodes o) : o.d = 0 := by
  unfold GOp.liveSlots at hl
  rw [hp] at hl
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq, hq, Bool.true_and] at hl
  have hn : (g.param.map fun _ => 1).getD 0 = 1 := by
    cases e : g.param with
    | none => simp [e] at hq
    | some _ => rfl
  refine Scalar.Sample.liveSlots_dead (masked := masked) (empty := empty) run ?_
  rw [List.getD_eq_getElem?_getD] at hl
  rw [hn] at hl ⊢
  have hlen : p.arity < (Scalar.liveSlots p (p.arity + 1) masked empty).length := by
    simp [Scalar.liveSlots]
  rw [List.getElem?_eq_getElem hlen] at hl ⊢
  simpa using hl.2

/-- `decideLives`' op `j` is op `j` decided over the decided ops after it. -/
theorem decideLives_spec (ops : List GOp) (j : Nat) :
    (decideLives ops)[j]? = ops[j]?.map (·.decideLive ((decideLives ops).drop (j + 1))) := by
  induction ops generalizing j with
  | nil => simp [decideLives]
  | cons g gs ih =>
    have step : decideLives (g :: gs) = g.decideLive (decideLives gs) :: decideLives gs := rfl
    cases j with
    | zero => simp [step]
    | succ j => simpa [step] using ih j

/-- A decided `sums`: with a term, `Scalar.summedSlots` of its program and labelling, an input of a lookup encoding no
    op produces reading one entry (`GOp.lookup`; what it lists: `Scalar.summedSlots_spec`); without one, `[[]]`. -/
theorem decideSums_spec (g : GOp) (produced : String → Bool) :
    (g.term = none ∧ g.decideSums produced = { g with sums := [[]] }) ∨
      ∃ p lab, g.term = some (p, lab) ∧
        g.decideSums produced = { g with sums := Scalar.summedSlots p.1 lab (g.lookup produced) } := by
  unfold GOp.decideSums
  cases e : g.term with
  | none => exact .inl ⟨rfl, rfl⟩
  | some t => exact .inr ⟨t.1, t.2, rfl, rfl⟩

/-- A decided `odd`: with a term, `Scalar.oddSlots` of its program (`Scalar.mem_oddSlots_some`, `_none`); without
    one, none. -/
theorem decideOdd_spec (g : GOp) :
    (g.program = none ∧ g.decideOdd = { g with odd := [] }) ∨
      ∃ p, g.program = some p ∧ g.decideOdd = { g with odd := Scalar.oddSlots p.1 g.param.isSome } := by
  unfold GOp.decideOdd
  cases e : g.program with
  | none => exact .inl ⟨rfl, rfl⟩
  | some t => exact .inr ⟨t, rfl, rfl⟩

/-- Where the core decides an op equals its input at init (`passes_spec`), it has that input's exact scale, no replay. -/
theorem exactOf_passes (c : Cert) (known : List (String × Exact)) (j : Nat) (g : GOp) {i : Nat}
    (hp : g.passes = some i) (hz : g.zero = false) (hs : g.split = false)
    (hv : g.param.any (fun p => !c.vars.contains ("sigma", p)) = true) :
    exactOf c known j g = (g.ins[i]?).elim (pure Option.none) (exactInput known) := by
  have hv' := hv
  simp at hv'
  simp [exactOf, hp, hz, hs, hv']

/-- A two-sided candidate passes the structural test and, where lookup-led, the LP-coordinate
    comparison. The separate replay check is `ledFault_sound`. -/
theorem coreAverage_true {c : Cert} {j : Nat} (h : c.coreAverage j = some true) :
    c.averages.getD j none = some true ∧ c.ledTied j = true := by
  unfold Cert.coreAverage at h
  generalize c.averages.getD j none = a at h ⊢
  cases a <;> simp_all

end TensorEngine.Core.Cert
