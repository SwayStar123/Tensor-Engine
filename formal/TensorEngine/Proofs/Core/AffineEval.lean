/- DESIGN (statements only: every proof is `sorry`; read, never compiled). The emitter's soundness: one Affine run of a
   rule (`runAff` of `Generic.evalG`, `Core/Affine.lean`) against the shipped rule model (`Rules.eval`) at every
   rational point of the LP's unknowns. Revises `Core/ScaleAlg.lean` (cl-design-scalealg) against sv_a / if_ab, on top
   of cl-r10-generic-eval: no second evaluator, no second Affine.

   What each statement verifies
   - `Aff.atPoint_den`: the value the rows read is `Core.Affine.den` on the axis ray. No statement here reads it:
     it is the bridge by which the proofs of the evaluation theorems use the per-operation laws already proved
     (`ExactScaleAlg Affine`, `Proofs/Core/Affine.lean`).
   - `Aff.row_exists`, `Aff.row_eval`, `Aff.term_row_iff`, `ExactMin.rows_iff`: `Aff.row`, `ExactMin.below`,
     `ExactMin.attained` exist where they should and state their term (today `termRow`, `operandRows`,
     `matchesDemand` in `Core/CertData.lean`, `Core/Divisor.lean`).
   - `EnvG.sizesAlong_sound`: the checked `Bool` is the size premise. It covers every size of the op, read by the
     rule or not: the binder projects them all onto the axis.
   - `evalG_known`: what no unknown can reach holds none. Read only through the proof of `evalG_subst` (its prune
     and comparison cases).
   - `evalG_subst`: the Affine terms and effects at a point are `Rules.eval`'s on the substituted call, term for
     term. Covers what `eval_subst` (`Proofs/Core/Replay.lean`, the comparison-free `substFrag` only) does not:
     comparisons of sizes, and `saturate` anywhere. It replaces `eval_subst` only where the Affine run succeeds:
     `eval_subst` is an equation including errors, and nothing here forces `runAff` to succeed.
   - `evalG_subst_tail`: the same with a data prune at the result (attend.forward, pool.forward): same max.
   - `rows_eval` (M1), `eval_rows` (M2): a point satisfying a call's rows is one `Rules.eval` accepts with every term
     bounded, and every point of `Rules.eval` extends to the minimum variables so that the rows describe it.

   Already proved on cl-r10-generic-eval, not restated: `Generic.evalG_exp` and `RRuleSet.run*_exp` (the design's
   `evalOf_exp`, over every `Env`), the `LawfulScaleAlg` / `ExactScaleAlg` laws for `Exp` and `Core.Affine`
   (real-valued, `Valid` = well-formed: sv_a's corrected form), `maxList_bound`, `maxList_exact`. None of its
   statements disagrees with sv_a. This design changes it in one place: `saturate` at the evaluator is the context's
   (`RuleMonad.saturated`), since the solver context's mints a variable. `evalG_exp`'s saturate case now closes by
   `saturated_ruleM` in place of the deleted `saturate_exp`: edited, not rebuilt.

   Deleted from the design: `evalOf`, `ScaleCtx`, `EnvOf`, the second `Aff` (the branch's `evalG`, `RuleMonad`,
   `EnvG`, `Core.Affine`); `LawfulScaleAlg` over `Rat` (9 fields false, unread); `Sim`, `evalOf_sim`,
   `substSim_lawful`, `PruneExact` (false at their one instance; with one instance pair the relation is proof
   structure, and its content is `evalG_subst`); the Envelope instance (below); `Emitted.rows`, `RowEntry`.

   Python deleted (del_a.md, measured on master): 0 by this file or any single step. The Affine step alone is 59
   candidate lines of `solve._LPContext` against 60-90 added. `rulelang/semantics.py` (631) and up to ~250 of
   `rulelang/vocabulary.py` go only as one bundle with four prerequisites, none designed here: P1 stated premises,
   branch arms and regime reads as effects (the branch's `RExpr` and `ReadM` model them, tied to nothing; `AffM`
   logs claim reads only), P2 the 18 rule sets instantiated per op at run time reaching the core, P3 attainment's
   symbolic carrier, P4 the 22 op-only call sites (`quantity`, `condition`, `regime_reads`).

   Open
   - Envelope: dropped, with the `semantics.py` claim. A `Core.Affine` without unknowns is the envelope carrier; on
     one axis `evalG_subst` is its tie to `eval`. Per ray on several axes (sizes projected, not equal) is unstated.
   - Tightness: nothing says the Affine run succeeds where `eval` does (`Scale.le`'s search may refuse; `max`, `le`
     refuse scales with different unknowns where Python's `MaxOf` takes `a.max(b)`).
   - `Aff.saturate` / `Aff.nonpos` are not compared with `_LPContext.saturate`, `_proof`, `sound` (swept axes,
     `frozen`): each difference is a row difference on the goldens.
   - A rule branching on `factor_unknown` with an unknown factor (dropout) is outside `flagFree`: its extra require
     is Python's, not `eval`'s. A gain reading an unknown count is outside `gainsKnown`: Python skips K_eff >= 1.
   - Rational points only; the proposal's real-valued `Recipe` needs if_ab's L1, L2. One expression per statement:
     a call's several runs (L4) and one minimum shared across calls are the proposal side's.
   - `EnvG.along` must be established by `Proposal.instantiate` (L3). -/
import TensorEngine.Core.AffineGuard
import TensorEngine.Proofs.Core.Affine

namespace TensorEngine.Rules

/-! ### Values at a point -/

namespace Aff

/-- The unknowns' part of `a` at `x`, one summand per key (a key that is no unknown reads 0). -/
def lin (x : Nat → Rat) (a : Aff) : Rat :=
  ((Exp.sortAxes a.coeffs.axes).map fun k => a.coeffs.get k * ((unknownOf k).map x).getD 0).sum

/-- The exponent along `axis` at the point `x` of the unknowns. -/
def atPoint (axis : String) (x : Nat → Rat) (a : Aff) : Rat := Core.Scale.atOn [axis] [(axis, 1)] a.const + lin x a

/-- The monomial at `x` (`Exp.subst`, `Proofs/Core/Replay.lean`). -/
def subst (axis : String) (x : Nat → Rat) (a : Aff) : Exp := Exp.build [axis] fun _ => atPoint axis x a

end Aff

/-- `atPoint` is the proved denotation on the axis ray. Holds for every `a` (no well-formedness is read). -/
theorem Aff.atPoint_den (axis : String) (x : Nat → Rat) (a : Aff) :
    ((Aff.atPoint axis x a : Rat) : ℝ) =
      Core.Affine.den {axis} (fun k => if k = axis then 1 else 0) a.coeffs.axes.toFinset
        (fun k => ((((Aff.unknownOf k).map x).getD 0 : Rat) : ℝ)) a := by
  sorry

/-! ### Rows -/

def rowHolds (y : Nat → Rat) (r : Solver.Row) : Prop := Solver.eval r.form y ≤ r.bound

/-- The row exists for a one-monomial constant on the axis whose `coeffs` keys are all unknowns, whatever `sub` is
    (so `Aff.row := none` does not satisfy the statements below). -/
theorem Aff.row_exists {axis : String} {a : Aff} {e : Exp} (sub : Solver.Form) (hc : a.const = [[e]])
    (hk : ∀ k ∈ a.coeffs.axes, (Aff.unknownOf k).isSome = true) (he : Exp.onAxis axis e = true) :
    ∃ r, Aff.row axis a sub = some r := by
  sorry

/-- A row states its term: its residual at any point is the term's exponent there.
    checked: duplicate and zero `coeffs` entries (`form` and `lin` both read `get` once per key). -/
theorem Aff.row_eval {axis : String} {a : Aff} {sub : Solver.Form} {r : Solver.Row}
    (h : Aff.row axis a sub = some r) (y : Nat → Rat) :
    Solver.eval r.form y - r.bound = Aff.atPoint axis y a + Solver.eval sub y := by
  sorry

/-- A term's row under variable `v` holds at `y` exactly where `y v` bounds the term at `y`. -/
theorem Aff.term_row_iff {axis : String} {t : Aff} {v : Nat} {r : Solver.Row}
    (h : Aff.row axis (Core.Affine.sub t (Aff.var v)) = some r) (y : Nat → Rat) :
    rowHolds y r ↔ Aff.atPoint axis y t ≤ y v := by
  sorry

/-- `y` gives the minimum's variable the lesser of its pieces. -/
def ExactMin.holds (axis : String) (y : Nat → Rat) (d : ExactMin) : Prop :=
  y d.var = min (Aff.atPoint axis y d.left) (Aff.atPoint axis y d.right)

/-- The minimum's rows exist and hold at `y`: below both pieces, and one attained alternative. -/
def ExactMin.RowsHold (axis : String) (y : Nat → Rat) (d : ExactMin) : Prop :=
  ∃ r₁ r₂ alts, d.below axis = some (r₁, r₂) ∧ d.attained axis = some alts ∧
    rowHolds y r₁ ∧ rowHolds y r₂ ∧ ∃ r ∈ alts, rowHolds y r

/-- The exported rows of a minimum are the minimum, both ways (if_ab's L5 and its converse); no point is read to
    choose the attained piece. -/
theorem ExactMin.rows_iff {axis : String} {d : ExactMin} {r₁ r₂ : Solver.Row} {alts : List Solver.Row}
    (hb : d.below axis = some (r₁, r₂)) (ha : d.attained axis = some alts) (y : Nat → Rat) :
    (rowHolds y r₁ ∧ rowHolds y r₂ ∧ ∃ r ∈ alts, rowHolds y r) ↔ d.holds axis y := by
  sorry

/-! ### The call at a point -/

def AffEffects.append (s w : AffEffects) : AffEffects :=
  { requires := s.requires ++ w.requires, emits := s.emits ++ w.emits, minimums := s.minimums ++ w.minimums,
    reads := s.reads ++ w.reads }

def Effects.append (s w : Effects) : Effects := ⟨s.requires ++ w.requires, s.emits ++ w.emits⟩

def AffEffects.subst (axis : String) (x : Nat → Rat) (w : AffEffects) : Effects :=
  { requires := w.requires.map (fun p => (Aff.subst axis x p.1, Aff.subst axis x p.2)),
    emits := w.emits.map (fun p => (p.1, Aff.subst axis x p.2)) }

/-- Every term the effects hold is on `axis`. -/
def AffEffects.Along (axis : String) (w : AffEffects) : Prop :=
  (∀ p ∈ w.requires, Aff.onAxis axis p.1 = true ∧ Aff.onAxis axis p.2 = true) ∧
    (∀ p ∈ w.emits, Aff.onAxis axis p.2 = true) ∧
    ∀ d ∈ w.minimums, Aff.onAxis axis d.left = true ∧ Aff.onAxis axis d.right = true

/-- The call `Rules.eval` runs at the point `x`: every scale substituted, the op and assumptions as they are. -/
def EnvG.subst (axis : String) (x : Nat → Rat) (env : EnvG Aff) : Env :=
  let f := Aff.subst axis x
  { op := env.op
    xs := env.xs.map f
    dxs := env.dxs.map (fun d => d.map f)
    g := env.g.map f
    p := env.p.map (fun q => ⟨q.sigma.map f, q.mu.map f, q.grown.map f⟩)
    ctx :=
      { assumptions := env.ctx.assumptions
        channel := env.ctx.channel
        factor := env.ctx.factor.map f
        exact := env.ctx.exact.map f
        deviationAxis := env.ctx.deviationAxis
        deviations := env.ctx.deviations.map (fun d => d.map (fun o => o.map f)) }
    bound := env.bound.map (fun nb => (nb.1, nb.2.map f))
    item := env.item }

/-- Every size `evalG` embeds is on `axis` (`EnvG.sizesAlong`, as a proposition). -/
structure EnvG.SizesAlong (axis : String) (env : EnvG Aff) : Prop where
  var : ∀ v : Var, v.unknown = false → ∀ ts, ((Generic.base env).var v).run' {} = .ok ts →
    ∀ t ∈ ts, Exp.onAxis axis t = true
  attr : ∀ a : Attr, ∀ t ∈ (Generic.base env).attr a, Exp.onAxis axis t = true
  sizes : ∀ t ∈ env.op.inputSizes, Exp.onAxis axis t = true
  features : ∀ o ∈ env.op.inFeatures, ∀ t ∈ o, Exp.onAxis axis t = true
  collision : ∀ t ∈ env.op.meanCollision, Exp.onAxis axis t = true
  rank : ∀ r, (rankOf env.op env.ctx.assumptions).run' {} = .ok (some r) →
    Exp.onAxis axis (match r with
      | .cap R => R
      | .exact q => q) = true

/-- The check establishes the premise (it lists every size `Var` and every `Attr`). -/
theorem EnvG.sizesAlong_sound {axis : String} {env : EnvG Aff} (h : env.sizesAlong axis = true) :
    env.SizesAlong axis := by
  sorry

/-- The checked premises of one call at a point. `plain`: `rules._prune` reads a `$` key as an unknown, so an axis
    named like one would not be pruned by `eval`. -/
structure Sound (axis : String) (b : AffBind) (env : EnvG Aff) (e : RExpr) (x : Nat → Rat) : Prop where
  plain : axis.startsWith "$" = false
  along : env.along axis = true
  gains : e.erase.gainsKnown = true
  flag : flagFree env e.erase = true
  capped : ∀ i, b.capped i = true → x i ≤ 0

/-! ### The Affine run against `Rules.eval` -/

/-- An expression no unknown can reach evaluates to scales without one, in any environment: such lists are pruned
    and compared exactly (`Core.Affine.comparable`). -/
theorem evalG_known (b : AffBind) (env : EnvG Aff) (e : RExpr) (he : e.erase.mayHoldUnknown = false)
    {s s' : AffEffects} {ts : List Aff}
    (h : ((Generic.evalG env e : AffM (List Aff)).run b).run s = .ok (ts, s')) :
    ∀ t ∈ ts, Core.Affine.unknown t = false := by
  sorry

/-- THE SOUNDNESS THEOREM. A successful Affine run only appends effects (`w`), all on the axis; at every point
    meeting the minima it recorded, `Rules.eval` of the erased rule on the substituted call succeeds from any
    effects, with the substituted terms and the substituted effects appended. Refusals of the Affine run are not
    constrained.
    checked: sv_a's `[("w",0)]` and off-axis `positions` fail `along`; `[Aff.var 0, {}]` at `x 0 = -1` under
    `prune` fails `hp`; dropout with an unknown factor fails `flag`; `effectiveCount (input 0) "1/2"` at
    `x 0 = -1` fails `gains`; axis `"$0"` fails `plain`; the append frame is a conclusion, not a law to assume. -/
theorem evalG_subst {axis : String} {b : AffBind} {env : EnvG Aff} {e : RExpr} {x : Nat → Rat}
    (hs : Sound axis b env e x) (hp : e.erase.dataPrune = false) {s s' : AffEffects} {ts : List Aff}
    (h : ((Generic.evalG env e : AffM (List Aff)).run b).run s = .ok (ts, s')) :
    ∃ w : AffEffects, s' = s.append w ∧ w.Along axis ∧ (∀ t ∈ ts, Aff.onAxis axis t = true) ∧
      ((∀ d ∈ w.minimums, d.holds axis x) → ∀ s₂ : Effects,
        (eval (env.subst axis x) e.erase).run s₂ =
          .ok (ts.map (Aff.subst axis x), s₂.append (w.subst axis x))) := by
  sorry

/-- With the data prune at the result (`Expr.pruneTail`, which `dataPrune = false` implies): the Affine run keeps
    every term no known gap dominates, `eval` prunes at the point, so `eval`'s terms are among the substituted ones,
    with the same max and empty together. Effects as in `evalG_subst`. -/
theorem evalG_subst_tail {axis : String} {b : AffBind} {env : EnvG Aff} {e : RExpr} {x : Nat → Rat}
    (hs : Sound axis b env e x) (hp : e.erase.pruneTail = true) {s s' : AffEffects} {ts : List Aff}
    (h : ((Generic.evalG env e : AffM (List Aff)).run b).run s = .ok (ts, s')) :
    ∃ w : AffEffects, s' = s.append w ∧ w.Along axis ∧ (∀ t ∈ ts, Aff.onAxis axis t = true) ∧
      ((∀ d ∈ w.minimums, d.holds axis x) → ∀ s₂ : Effects, ∃ es : List Exp,
        (eval (env.subst axis x) e.erase).run s₂ = .ok (es, s₂.append (w.subst axis x)) ∧
        es.isEmpty = ts.isEmpty ∧ (∀ t ∈ es, t ∈ ts.map (Aff.subst axis x)) ∧
        Exp.maxList es = Exp.maxList (ts.map (Aff.subst axis x))) := by
  sorry

/-! ### Rows and the evaluator, both ways -/

/-- M1, rows ⇒ evaluator. At a point where the call's rows hold (each minimum's, each require's, and each term's
    in `channels` under the variable `v`), `Rules.eval` succeeds with the substituted effects, every require holds
    in its own order, and every term it gives those channels is at most `y v`. -/
theorem rows_eval {axis : String} {b : AffBind} {env : EnvG Aff} {e : RExpr} {y : Nat → Rat}
    (hs : Sound axis b env e y) (hp : e.erase.pruneTail = true) {o : Emitted}
    (ho : runAff b (Generic.evalG env e) = .ok o)
    (hmin : ∀ d ∈ o.effects.minimums, d.RowsHold axis y)
    (hreq : ∀ p ∈ o.effects.requires, ∃ r, Aff.row axis (Core.Affine.sub p.1 p.2) = some r ∧ rowHolds y r)
    (channels : List String) (channel : String) (v : Nat)
    (hterm : ∀ t ∈ o.inChannels channels channel,
      ∃ r, Aff.row axis (Core.Affine.sub t (Aff.var v)) = some r ∧ rowHolds y r) :
    ∃ es : List Exp, (eval (env.subst axis y) e.erase).run {} = .ok (es, o.effects.subst axis y) ∧
      (∀ p ∈ (o.effects.subst axis y).requires, Exp.le p.1 p.2 = true) ∧
      (channels.contains channel = true → ∀ t ∈ es, Exp.get t axis ≤ y v) ∧
      ∀ p ∈ (o.effects.subst axis y).emits, channels.contains p.1 = true → Exp.get p.2 axis ≤ y v := by
  sorry

/-- M2, evaluator ⇒ rows. With the minimum variables distinct, uncapped and named nowhere in the call, every point
    `y` extends to them (`y'`, equal to `y` elsewhere) so that every minimum holds, hence its rows where they exist
    (`ExactMin.rows_iff`), and `Rules.eval` at `y` is the Affine run at `y'`. The last three conjuncts are the rows:
    at `y'` every existing minimum row holds, every existing require row holds where `eval`'s require does, and
    every existing term row under `v` holds where `eval`'s terms in `channels` are at most `y' v`. So the rows cut
    no point of `eval`.
    checked: a constant `minVar` fails `hinj`; a minimum variable that is an input's unknown fails `hfresh`; on
    `saturate (saturate x₀ x₁) x₂` (minima `⟨m₀, x₀, x₁⟩`, `⟨m₁, m₀, x₂⟩`) `y'` is set in minting order. -/
theorem eval_rows {axis : String} {b : AffBind} {env : EnvG Aff} {e : RExpr} {y : Nat → Rat}
    (hs : Sound axis b env e y) (hp : e.erase.pruneTail = true)
    (hinj : ∀ m n v, b.minVar m = some v → b.minVar n = some v → m = n)
    (hfresh : ∀ n v, b.minVar n = some v → b.capped v = false ∧ ∀ t ∈ env.data, Aff.mentions v t = false)
    {o : Emitted} (ho : runAff b (Generic.evalG env e) = .ok o) :
    ∃ (y' : Nat → Rat) (es : List Exp), (∀ i, (∀ d ∈ o.effects.minimums, d.var ≠ i) → y' i = y i) ∧
      (∀ d ∈ o.effects.minimums, d.holds axis y') ∧
      (eval (env.subst axis y) e.erase).run {} = .ok (es, o.effects.subst axis y') ∧
      es.isEmpty = o.terms.isEmpty ∧ (∀ t ∈ es, t ∈ o.terms.map (Aff.subst axis y')) ∧
      Exp.maxList es = Exp.maxList (o.terms.map (Aff.subst axis y')) ∧
      (∀ d ∈ o.effects.minimums, ∀ r₁ r₂ alts, d.below axis = some (r₁, r₂) → d.attained axis = some alts →
        rowHolds y' r₁ ∧ rowHolds y' r₂ ∧ ∃ r ∈ alts, rowHolds y' r) ∧
      (∀ p ∈ o.effects.requires, Exp.le (Aff.subst axis y' p.1) (Aff.subst axis y' p.2) = true →
        ∀ r, Aff.row axis (Core.Affine.sub p.1 p.2) = some r → rowHolds y' r) ∧
      ∀ (channels : List String) (channel : String) (v : Nat),
        (channels.contains channel = true → ∀ t ∈ es, Exp.get t axis ≤ y' v) →
        (∀ p ∈ (o.effects.subst axis y').emits, channels.contains p.1 = true → Exp.get p.2 axis ≤ y' v) →
        ∀ t ∈ o.inChannels channels channel,
          ∀ r, Aff.row axis (Core.Affine.sub t (Aff.var v)) = some r → rowHolds y' r := by
  sorry

end TensorEngine.Rules
