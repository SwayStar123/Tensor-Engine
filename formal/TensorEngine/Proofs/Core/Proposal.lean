/- Soundness statements of the Proposal schema (`Core/Proposal.lean`). A design: every proof is `sorry`, nothing was
   compiled; every definition here is real.

   Scope. These bound the rule model's LP, not the executed network: `Recipe` is what the generated rules state at
   the sites' Affine runs (`run`), never what `emit` returns. The network link is each rule's Lean credit and the
   stated premises a verdict lists. Trusted, pinned by no theorem: `vars`, `order`, the binder, and `instantiate`
   beyond `instantiate_rules`, `instantiate_inputs`, `instantiate_sound` and `bind_minVar`.

   What each verifies in the shipped engine (all on `tensor_engine.certificate.check`'s path, called from `tools/`
   and tests only; `derive` does not ask the core for its coefficients):
   - `emit_*`: the rows replacing `Cert.required` are the rule model's, each key's or a named gap.
   - `check_*`, `bounded_prefix`, `verdict_reads`: the verdict replacing `Cert.verdict`: prefix-closed (G02's hole),
     pins at the Problem's values, premises and givens complete over what the bounds weigh.
   - `attains_feasible`, `bounded_max`, `certified_lexMax`, `certified_unique`: what the four verdict kinds mean; the
     last deletes `certificate.py`'s comparison with the engine's value (718-721).
   - `instantiate_sound`, `bind_minVar`: the composition with design A. They are the hypotheses `hs`, `hp`, `hinj`,
     `hfresh` of `evalG_subst_tail`, `rows_eval` and `eval_rows` (`Proofs/Core/AffineEval.lean`) at each run of a
     site, so a site's rows are `Rules.eval`'s statement at every rational point (the real-valued link: Open 3).
   Python deleted: counted in `Core/Proposal.lean`'s header.

   Which statement fails a trivial implementation:
   - `emit := []`: `emit_total`, `emit_cap`. Every item a gap: `emit_cap`. A row the rule model does not state:
     `emit_sound`; a row weaker than its statement: `emit_complete`; a row where the run refused: `emit_stated`.
   - `checkStep := rejected`: `check_certifies`. `checkStep := certified`: `check_pins`, `certified_lexMax`,
     `certified_unique`. (`checkStep` is a definition: these are its specification.)
   - `Recipe := True`: `recipe_capped`. `Recipe := False`: `check_certifies` with `certified_lexMax`'s first part.
   - `instantiate := .ok []` or other rules: `instantiate_rules`; other inputs: `instantiate_inputs`; a size left
     off the axis, or a rule with an unknown gain, kept: `instantiate_sound`; an input read at an `M` variable of the
     site: `bind_minVar`.
   - Not failed by any statement: `scalesAt := 0` (Open 1) and an empty `vars` or `order` (trusted).

   Open (no statement here, with the reason):
   1. `exactOf_sound` (if_ab L6; sv_b's `scalesAt_exact`, the old `minimum_sound`): the exact forms `instantiate`
      reads and `scalesAt` are the network's scales from both sides. A network fact, not an LP one: it is
      `certified_attained`'s hypothesis `hexact`. `minimum_sound` is deleted: on the LP it is `emit_sound` at
      `Key.minimum`. Until L6 `emit` gives every `.attained` part `Gap.unattained` (referee F9).
   2. The desiderata from the rule model: `Desired` reads `emit` (their rows need the ops' exact scales, item 1).
      No statement verifies a `nonLazy` or `nondegenerate` row.
   3. `Recipe` as `Rules.eval`'s statement. Stated: each run meets A's premises (`instantiate_sound`, `bind_minVar`:
      if_ab L3). Not stated: that a run's changes, parameter scales and context are the recipe's (only `xs` is
      pinned, `instantiate_inputs`); `run`'s join of a site's runs = `Rules.forward` / `Rules.delta` (L4; A's
      statements are per expression); and A's rational one-point statements (`evalG_subst_tail`, `rows_eval`,
      `eval_rows`, `Aff.term_row_iff`) at the real two-point reading of a row (`readAt_mixed`: L1, and L2).
   4. `order` and `vars` against the engine: definitions, no theorem possible (synth gap 3.2).
   5. `emit` unchanged under the flags `Problem.cert` recomputes (sv_b M4): needs `decideZeros` / `decideLives`
      idempotent, not checked.
   6. That no LP row is built with `Assumptions.earliest` set (referee F9); `Site` has no layer. Read from
      `solve.earliest_layer` (a reading taken after the solve), not executed.
   7. The premises of desideratum entries; bounds on linear forms (`Cert.ubs`); the wire's digest. -/
import TensorEngine.Core.Proposal
import TensorEngine.Proofs.Core.AffineEval
import TensorEngine.Proofs.Core.Divisor

namespace TensorEngine.Core.Proposal

/-! ### The specification -/

def CappedScales (P : Problem) (s : ℕ → ℝ) : Prop := Cert.CappedScales P.cert s

def CappedPoint (P : Problem) (y : ℕ → ℝ) : Prop := Cert.CappedPoint P.cert y

/-- `y` meets one alternative of an entry, its divisors read at `s`. -/
def Met (P : Problem) (e : Rows) (s y : ℕ → ℝ) : Prop :=
  ∃ r ∈ e.alts, Cert.readAt P.cert e.own s y r ≤ (r.bound : ℝ)

/-- `y` meets what the rule model states at a call key, at divisor scales `s`. Vacuous where it states no row
    (`stated` an error): `emit` then has a gap there (`emit_stated`) and nothing is certified. -/
def KeyHolds (P : Problem) (key : Key) (s y : ℕ → ℝ) : Prop :=
  ∀ own alts, stated P key = .ok (own, alts) → ∃ r ∈ alts, Cert.readAt P.cert own s y r ≤ (r.bound : ℝ)

/-- `y` meets the recipe at divisor scales `s`, desiderata apart. -/
def Recipe (P : Problem) (s y : ℕ → ℝ) : Prop := ∀ key ∈ callKeys P, KeyHolds P key s y

/-- The desiderata as the core emits them. Definitional (Open 2): a hypothesis on a competitor, checked of x*. -/
def Desired (P : Problem) (s y : ℕ → ℝ) : Prop :=
  ∀ key e, key.desideratum = true → (key, Except.ok e) ∈ emit P → Met P e s y

/-- The point a row is read at: `s` at its divisor entries, `y` elsewhere (if_ab L1). -/
noncomputable def mixed (P : Problem) (own : Option Nat) (r : Solver.Row) (s y : ℕ → ℝ) : ℕ → ℝ :=
  fun i => if (Solver.clean r.form).any (fun e => e.1 == i && Cert.divisor P.cert own e) then s i else y i

/-- The mixed-point reading: a row read at two points is its form at the one point `mixed` (design A's theorems
    speak at one point, a rational one: Open 3). -/
theorem readAt_mixed (P : Problem) (own : Option Nat) (r : Solver.Row) (s y : ℕ → ℝ) :
    Cert.readAt P.cert own s y r = Solver.evalR r.form (mixed P own r s y) := by
  sorry

/-- The checker's rational reading is the specification's. -/
theorem readQ_cast (P : Problem) (own : Option Nat) (s x : Nat → Rat) (r : Solver.Row) :
    ((readQ P own s x r : Rat) : ℝ) = Cert.readAt P.cert own (fun i => (s i : ℝ)) (fun i => (x i : ℝ)) r := by
  sorry

/-- A recipe point has its capped unknowns nonpositive: design A's hypothesis on the point. -/
theorem recipe_capped (P : Problem) (s y : ℕ → ℝ) (h : Recipe P s y) : CappedPoint P y := by
  sorry

/-- Input `t` as the recipe reads it (`Cert.forwardRead`): its forward variable, a graph input at scale 1; `none`
    for a produced tensor with no forward variable. -/
def inputRead (P : Problem) (t : String) : Option Rules.Aff :=
  match (vars P).idxOf? ("F", t) with
  | some i => some (Rules.Aff.var i)
  | none => if Cert.produced P.cert t then none else some (Core.Affine.ofExp Rules.Exp.one)

/-- A site's runs evaluate the op's generated rules, as `Cert.replay` does. Up to `erase`, which is all the Affine
    run reads of a rule (`AffM` runs no `readUnder`) and all design A's statements read. -/
theorem instantiate_rules (P : Problem) (site : Site) (g : Cert.GOp)
    (runs : List (Rules.EnvG Rules.Aff × Rules.RExpr)) (h : instantiate P site = .ok runs)
    (hg : P.cert.ops[site.op]? = some g) (hl : site.lower = false) :
    match site.fn with
    | .forward => ∃ rs, Rules.Gen.forwardRules (Rules.Protocol.str g.fields "kind") = some rs ∧
        (runs.map (·.2.erase) = [rs.forward] ∨
          ∃ ds, Rules.Gen.deltaRules (Rules.Protocol.str g.fields "kind") = some ds ∧
            runs.map (·.2.erase) = [rs.forward, ds.delta])
    | .delta => ∃ rs, Rules.Gen.deltaRules (Rules.Protocol.str g.fields "kind") = some rs ∧
        runs.map (·.2.erase) = [rs.delta] := by
  sorry

/-- Off an exact choice, every run reads each input at its forward variable. -/
theorem instantiate_inputs (P : Problem) (site : Site) (g : Cert.GOp)
    (runs : List (Rules.EnvG Rules.Aff × Rules.RExpr)) (h : instantiate P site = .ok runs)
    (hg : P.cert.ops[site.op]? = some g) (he : site.exact = none) :
    ∀ r ∈ runs, r.1.xs.map some = g.ins.map (inputRead P) := by
  sorry

/-- Composition (a). Every run `instantiate` returns meets design A's checked premises (`Rules.Sound`: the axis no
    `$` name; the call's scales and every size of the op, read by the rule or not, on the axis; no gain and no
    factor branch reading an unknown) at every point with the capped unknowns nonpositive, and its data prunes are
    at the result: `hs` and `hp` of `evalG_subst_tail`, `rows_eval` and `eval_rows`. `b`: the site's bind, or a
    later run's renumbering of it (`run`). -/
theorem instantiate_sound (P : Problem) (site : Site) (runs : List (Rules.EnvG Rules.Aff × Rules.RExpr))
    (h : instantiate P site = .ok runs) (b : Rules.AffBind) (hb : b.capped = (bind P site).capped)
    (x : Nat → Rat) (hx : ∀ i, b.capped i = true → x i ≤ 0) :
    ∀ r ∈ runs, Rules.Sound P.axis b r.1 r.2 x ∧ r.2.erase.pruneTail = true := by
  sorry

/-- Composition (b). A run's exact-minimum variables are distinct, uncapped and named by no scale of the site's
    runs: `hinj` and `hfresh` of `eval_rows`. `n`: the minimums of the site's earlier runs (`run`); 0 at the
    first. -/
theorem bind_minVar (P : Problem) (site : Site) (runs : List (Rules.EnvG Rules.Aff × Rules.RExpr))
    (h : instantiate P site = .ok runs) (b : Rules.AffBind) (hb : b.capped = (bind P site).capped) (n : Nat)
    (hm : ∀ k, b.minVar k = (bind P site).minVar (n + k)) :
    (∀ j k v, b.minVar j = some v → b.minVar k = some v → j = k) ∧
      ∀ k v, b.minVar k = some v →
        b.capped v = false ∧ ∀ r ∈ runs, ∀ t ∈ r.1.data, Rules.Aff.mentions v t = false := by
  sorry

/-! ### The emission -/

theorem keys_nodup (P : Problem) : ((emit P).map (·.1)).Nodup := by
  sorry

theorem emit_keys (P : Problem) (key : Key) (e : Except Gap Rows) (h : (key, e) ∈ emit P) :
    key ∈ callKeys P ∨ key.desideratum = true := by
  sorry

/-- Total: every call key has its entry or its gap. -/
theorem emit_total (P : Problem) (key : Key) (h : key ∈ callKeys P) : ∃ e, (key, e) ∈ emit P := by
  sorry

/-- A cap is never a gap. -/
theorem emit_cap (P : Problem) (v : Nat) (kind owner : String) (hv : (vars P)[v]? = some (kind, owner))
    (hc : Cert.capped kind = true) :
    ∃ e, (Key.cap v, Except.ok e) ∈ emit P ∧ e.alts = [⟨[(v, 1)], 0⟩] ∧ e.strict = false := by
  sorry

/-- No entry where the rule model states no row. -/
theorem emit_stated (P : Problem) (key : Key) (e : Rows) (h : (key, Except.ok e) ∈ emit P)
    (hk : key ∈ callKeys P) : ∃ rows, stated P key = .ok rows := by
  sorry

/-- A point meeting a call key's statement meets one alternative of its entry, and that alternative's own
    relaxation (`Cert.relax_implied`). -/
theorem emit_sound (P : Problem) (key : Key) (e : Rows) (h : (key, Except.ok e) ∈ emit P)
    (hk : key ∈ callKeys P) (hstrict : e.strict = false) (s y : ℕ → ℝ) (hs : CappedScales P s)
    (hy : KeyHolds P key s y) :
    ∃ r ∈ e.alts, Cert.readAt P.cert e.own s y r ≤ (r.bound : ℝ) ∧
      Solver.evalR (Cert.relax P.cert e.own r).form y ≤ ((Cert.relax P.cert e.own r).bound : ℝ) := by
  sorry

/-- Per key, so a gap elsewhere does not matter: a point meeting an entry meets its key's statement. -/
theorem emit_complete (P : Problem) (key : Key) (e : Rows) (h : (key, Except.ok e) ∈ emit P)
    (hk : key ∈ callKeys P) (s y : ℕ → ℝ) (hm : Met P e s y) : KeyHolds P key s y := by
  sorry

/-- Every premise the claims read at the entry's site rest on, where no core decider discharges it at that op
    (`Cert.restsOn`), is stated for the op and listed by the entry. -/
theorem emit_premises_complete (P : Problem) (key : Key) (e : Rows) (h : (key, Except.ok e) ∈ emit P)
    (hk : key ∈ callKeys P) (site : Site) (hsite : key.site? = some site) (o : Rules.Emitted)
    (ho : run P site = .ok o) (g : Cert.GOp) (hg : P.cert.ops[site.op]? = some g) (claim premise : String)
    (hr : (claim, premise) ∈ Cert.restsOn P.cert site.op key.pass o.effects.reads) :
    P.cert.statedFor g.out premise = true ∧ ∃ i ∈ e.premises, ∃ out, P.stated[i]? = some (premise, out) := by
  sorry

/-- Every given variable an entry's rows read is listed by the entry. -/
theorem emit_givens_complete (P : Problem) (key : Key) (e : Rows) (h : (key, Except.ok e) ∈ emit P)
    (given : List (Nat × Rat)) (hg : pins P = some given) :
    ∀ r ∈ e.alts, ∀ t ∈ r.form, ∀ q, (t.1, q) ∈ given → t.1 ∈ e.givens := by
  sorry

/-! ### The check -/

/-- The positive half: a well-formed proposal whose point meets every entry, with no gap, bounds that check and no
    strict entry weighed, is certified. -/
theorem check_certifies (P : Problem) (p : Proposal) (k : Nat) (o : List Nat) (given : List (Nat × Rat))
    (ho : order P = .ok o) (hg : pins P = some given)
    (hfit : p.point.length = (vars P).length ∧ p.steps.length = o.length ∧ k < o.length)
    (hpins : ∀ iq ∈ given, p.at iq.1 = iq.2) (hmeets : meetsAll P p = true)
    (hsteps : ∀ j ≤ k, stepChecks P p (given.map (·.1)) o j = true)
    (hgap : ∀ item ∈ emit P, ∃ e, item.2 = Except.ok e)
    (hstrict : ∀ j ≤ k, ∀ b, p.steps[j]? = some b → ∀ key ∈ b.weighs (fuel P), ∀ e, entryAt P key = some e →
      e.strict = false) :
    (checkStep P p k).isCertified = true := by
  sorry

/-- A certified step has a certified prefix (G02's hole). -/
theorem check_prefix (P : Problem) (p : Proposal) (k j : Nat) (hj : j < k)
    (h : (checkStep P p k).isCertified = true) : (checkStep P p j).isCertified = true := by
  sorry

/-- Referee F8: `bounded` only over a certified prefix. With feasibility global this is step 0. -/
theorem bounded_prefix (P : Problem) (p : Proposal) (k : Nat) (ps gs : List Nat) (gaps : List (Key × Gap))
    (h : checkStep P p k = .bounded ps gs gaps) : ∀ j < k, (checkStep P p j).isCertified = true := by
  sorry

/-- A verdict that is not a rejection holds the givens at the Problem's values. -/
theorem check_pins (P : Problem) (p : Proposal) (k : Nat) (given : List (Nat × Rat))
    (h : (checkStep P p k).reads.isSome = true) (hg : pins P = some given) : ∀ iq ∈ given, p.at iq.1 = iq.2 := by
  sorry

/-- A verdict lists the premises and givens of every entry a bound of its prefix weighs or splits on. -/
theorem verdict_reads (P : Problem) (p : Proposal) (k : Nat) (ps gs : List Nat)
    (h : (checkStep P p k).reads = some (ps, gs)) (j : Nat) (hj : j ≤ k) (b : BoundProof)
    (hb : p.steps[j]? = some b) (key : Key) (hkey : key ∈ b.weighs (fuel P)) (e : Rows)
    (he : entryAt P key = some e) : (∀ i ∈ e.premises, i ∈ ps) ∧ ∀ i ∈ e.givens, i ∈ gs := by
  sorry

/-! ### What the verdicts mean (over the rule model's LP) -/

noncomputable def pointR (p : Proposal) : ℕ → ℝ := fun i => (p.at i : ℝ)

noncomputable def scalesR (P : Problem) (p : Proposal) : ℕ → ℝ := fun i => (scalesAt P p.at i : ℝ)

/-- No recipe point, at any capped divisor scales, holding the givens and agreeing with x* on the earlier targets
    exceeds x* at step `j`'s target. -/
def MaxAt (P : Problem) (p : Proposal) (o : List Nat) (given : List (Nat × Rat)) (j : Nat) : Prop :=
  ∀ t, o[j]? = some t → ∀ s y, CappedScales P s → Recipe P s y → Desired P s y →
    (∀ iq ∈ given, y iq.1 = (iq.2 : ℝ)) → (∀ i ∈ o.take j, y i = pointR p i) → y t ≤ pointR p t

/-- `certified` and `sufficient` (referee F4): x* is a recipe point at its own scales, and those are capped. -/
theorem attains_feasible (P : Problem) (p : Proposal) (k : Nat) (h : (checkStep P p k).attains = true) :
    CappedScales P (scalesR P p) ∧ Recipe P (scalesR P p) (pointR p) ∧ Desired P (scalesR P p) (pointR p) := by
  sorry

/-- `bounded`: an upper bound whatever the emission left out; x* itself is not shown a recipe point. -/
theorem bounded_max (P : Problem) (p : Proposal) (k : Nat) (o : List Nat) (given : List (Nat × Rat))
    (ho : order P = .ok o) (hg : pins P = some given) (ps gs : List Nat) (gaps : List (Key × Gap))
    (h : checkStep P p k = .bounded ps gs gaps) : MaxAt P p o given k := by
  sorry

/-- `certified`: x* is a recipe point and the lexicographic maximum through step `k`, in the order `order P`,
    holding the givens. -/
theorem certified_lexMax (P : Problem) (p : Proposal) (k : Nat) (o : List Nat) (given : List (Nat × Rat))
    (ho : order P = .ok o) (hg : pins P = some given) (h : (checkStep P p k).isCertified = true) :
    CappedScales P (scalesR P p) ∧ Recipe P (scalesR P p) (pointR p) ∧ Desired P (scalesR P p) (pointR p) ∧
      ∀ j ≤ k, MaxAt P p o given j := by
  sorry

/-- Two certified proposals of one problem agree on the targets through step `k`: a wrong rounding is a
    rejection. A coefficient read off another variable of x* is not covered. -/
theorem certified_unique (P : Problem) (p q : Proposal) (k : Nat) (o : List Nat) (ho : order P = .ok o)
    (hp : (checkStep P p k).isCertified = true) (hq : (checkStep P q k).isCertified = true) :
    ∀ j ≤ k, ∀ t, o[j]? = some t → p.at t = q.at t := by
  sorry

/-- What exactness buys (Open 1): if the divisor scales are a function `σ` of the point, capped, and `scalesAt` is
    `σ` at x* on the forward variables, x* is the lexicographic maximum of the recipe with its divisors at `σ`. -/
theorem certified_attained (P : Problem) (p : Proposal) (k : Nat) (o : List Nat) (given : List (Nat × Rat))
    (ho : order P = .ok o) (hg : pins P = some given) (h : (checkStep P p k).isCertified = true)
    (σ : (ℕ → ℝ) → ℕ → ℝ) (hσ : ∀ y, CappedScales P (σ y))
    (hexact : ∀ i owner, (vars P)[i]? = some ("F", owner) → σ (pointR p) i = scalesR P p i) :
    Recipe P (σ (pointR p)) (pointR p) ∧ Desired P (σ (pointR p)) (pointR p) ∧
      ∀ j ≤ k, ∀ t, o[j]? = some t → ∀ y, Recipe P (σ y) y → Desired P (σ y) y →
        (∀ iq ∈ given, y iq.1 = (iq.2 : ℝ)) → (∀ i ∈ o.take j, y i = pointR p i) → y t ≤ pointR p t := by
  sorry

end TensorEngine.Core.Proposal
