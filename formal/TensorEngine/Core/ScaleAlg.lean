/- DESIGN (not built, statements `sorry`): one rule evaluator generic over a scale algebra (todo R10; fleet200 T2).

   Today the rule language has three hand-written walks: `Rules/Lang.lean`'s `eval` on `Exp`, Python's evaluation on
   `Envelope` (`rulelang/semantics.py`), and the LP build on `Affine` (`solve._LPContext`). The certificate checker
   gets the third by running the first on `Exp`s whose keys include the unknowns (`$i`), and repairs the mismatch
   with a syntactic guard (`Expr.tainted`, `Expr.linear`, `Expr.specialize`), a `$`-aware order (`Exp.knownGap`,
   `pruneBelow`, `termsBelow`), a second evaluator for minima (`projectMin`, `pairedTerms`, `saturateExact`,
   `minimumReads`), `termRow`, and an 880-line commuting proof on a hand-listed fragment
   (`Proofs/Core/Replay.lean`, `substFrag`, `eval_subst`).

   This file: `evalOf`, one evaluator over `ScaleAlg` (a Q-module of data terms acted on by sizes) and `ScaleCtx`
   (the operations that are not module operations), with three instances.

   Decisions
   1. Two sorts, one syntax. Sizes are `Exp` and never hold an unknown; data is `α`. `Expr` stays untyped: a size
      enters data by `const`, and every size read (gains, effective count, `Cond.le`, ranks) leaves it by
      `known : α → Option Exp`, refusing where the term holds an unknown: `Expr.linear`, made semantic.
   2. `ScaleAlg` is total and has no order: `const`, `add`, `smul`, `sub`, `known`. Laws (`LawfulScaleAlg`) are stated
      through a denotation `den : α → Pt → Rat`, linear in the term: a module homomorphism into functions on
      points, so the module identities hold up to `den` and no canonical form is assumed.
   3. Everything G33 found non-homomorphic is a `ScaleCtx` field: `join` (`maxOf`, the backward root), `prune`,
      `saturate`, `requireLe`, `emit`. They have no algebraic laws; their only obligations are `Sim.Lawful`'s.
      `factor_unknown` is environment data (`EnvOf.factorUnknown`, set by the binder), not a test of the instance.
   4. Soundness is one logical-relations theorem, `evalOf_sim`: operations related pairwise give related evaluations,
      for every `Expr` (no fragment). `eval_subst` is its instance `substSim` (Affine to Exp at a point).
   5. Instances. Exp: today's functions, so `Rules.eval` becomes `evalOf` at `Exp` and the equation is definitional
      (`evalOf_exp` states it while both exist). Envelope: `Core/Scale.lean`, exact on every ray. Affine: `Aff`, an
      `Exp` constant plus a `Solver.Form`; its order operations decide on known gaps and refuse otherwise.
   6. The emitter is `runAff` + `Emitted.rows`: each term, emitted term, require and exact minimum of a call as
      `Solver.Row`s. `Cert.entries` keeps its shape; `Divisor.demands` takes its rows from here (section 6).

   The five rule sets needing more than the module (G33)
   - attend.forward, pool.forward (`prune` of data): `ScaleCtx.prune`. Affine prunes on known gaps only, as
     `rules._prune` does, so its list is longer than Exp's at a point and list equality fails. Both prunes are the
     rule's result (`Expr.pruneTail`), where only the max is read: `evalOf_subst_tail` (max equality).
   - norm.delta, route.delta (`saturate`): `ScaleCtx.saturate`. Affine returns the operand where the cap is proved
     (`Aff.nonpos`), else the exact minimum's own variable (the binder's kind `M`) and records its two pieces. The
     minimum is then an ordinary term in any position, and the rows the checker refuses today (`readsMinimum`) are
     emitted. Sound at every point meeting the recorded minima (`Aff.Refines`).
   - concat.backward (a negated `maxOf`): no new operation. It needs `join` exact, not an upper bound: true for
     Envelope, and for Exp on one axis. Affine's `join` refuses unknowns, and no backward runs on Affine.

   Deleted on landing (each replaced by the line named): `Expr.tainted`, `linear`, `specialize`'s comparison
   guard, `substFrag` (`known`); `knownGap`, `pruneBelow`, `termsBelow` (`Aff`'s `prune`); `projectMin`,
   `pairedTerms`, `saturateExact`, `minimumReads`, `Divisor.entry`'s lesser-residual pick (`Aff.saturate`); `termRow`,
   `single`, `unknowns`, `hasDollar`, `Exp.subst` (`Aff.row`, `Aff.subst`); `Proofs/Core/Replay.lean`'s case analysis
   (`evalOf_sim`); `rulelang/semantics.py` once the Envelope instance is called in-process.

   Landing order: (a) `ScaleAlg`, `ScaleCtx`, `EffectsOf` below `Rules/Claim.lean`, `Rules/Lang.lean` generic,
   `Env := EnvOf Exp` (here `EnvOf.sizes` borrows the old `Env` for everything no unknown enters, and `liftR` runs the
   size helpers, which become `Except String`); (b) `Aff` and the row export under `Core/CertData.lean`;
   (c) `evalOf_sim` in `Proofs/Core/`.

   Open
   - `Aff.nonpos` has not been compared with `solve._proof`; where they differ the rows differ (T2's row diff).
   - An exact minimum's case row (`Emitted.rows`) picks the piece attained at x*; that the other case is covered is
     the retained case search's (`Solver.Certificate.infeasible`), not shown here.
   - Negative reads of forward scales (`_LPContext.sound`) stay a row transformation (`Core/Divisor.lean`).
   - Sizes stay `Exp`: `min(fi, fo)` is componentwise on several axes, where Python keeps an `Envelope`.
   - `substSim` needs constants along the certificate's axis and in canonical form (`Aff.Along`).
   Lean core only. -/
import TensorEngine.Core.Linear
import TensorEngine.Core.Lp
import TensorEngine.Core.Scale

namespace TensorEngine.Rules

/-! ## 1. The algebra -/

/-- Data terms: a Q-module that sizes map into, and the partial way back (`none`: the term holds an unknown). -/
class ScaleAlg (α : Type) where
  const : Exp → α
  add : α → α → α
  smul : Rat → α → α
  sub : α → α → α := fun a b => add a (smul (-1) b)
  known : α → Option Exp

/-- The exponent of a size on a ray. -/
def Exp.at (w : Core.Ray) (e : Exp) : Rat := Core.Scale.dotOn e.axes w e

/-- The laws: a denotation at each point, linear in the term, that `const` and `known` agree with. -/
class LawfulScaleAlg (α : Type) (Pt : outParam Type) [ScaleAlg α] where
  den : α → Pt → Rat
  rates : Pt → Core.Ray
  den_const : ∀ s p, den (ScaleAlg.const s) p = s.at (rates p)
  den_add : ∀ a b p, den (ScaleAlg.add a b) p = den a p + den b p
  den_smul : ∀ k a p, den (ScaleAlg.smul k a) p = k * den a p
  den_sub : ∀ a b p, den (ScaleAlg.sub a b) p = den a p - den b p
  den_known : ∀ a s p, ScaleAlg.known a = some s → den a p = s.at (rates p)
  known_const : ∀ s, ∃ t, ScaleAlg.known (ScaleAlg.const (α := α) s) = some t ∧ ∀ w, t.at w = s.at w

/-- `Rules.Effects` over any term type. -/
structure EffectsOf (α : Type) where
  requires : List (α × α) := []
  emits : List (String × α) := []

/-- What is not a module operation; each instance decides or refuses it. -/
class ScaleCtx (m : Type → Type) (α : outParam Type) [Monad m] [MonadExceptOf String m] [ScaleAlg α] where
  /-- The max of two terms (`maxOf`, the backward root). -/
  join : α → α → m α
  /-- Drop terms another dominates; read only where a term holds an unknown (`evalOf`). -/
  prune : List α → m (List α)
  /-- `min(x, cap)`. -/
  saturate : α → α → m α
  requireLe : α → α → m Unit
  emit : String → α → m Unit

/-! ## 2. The evaluator -/

/-- `Rules.ParamScales` over `α`. -/
structure ParamsOf (α : Type) where
  sigma : Option α
  mu : Option α
  grown : Option α := Option.none

/-- `Rules.Env` over `α`. `sizes` is the old `Env`, read only for what no unknown enters (the op, the assumptions,
    the channel, the item); its `Exp`-valued data fields are unused. -/
structure EnvOf (α : Type) where
  sizes : Env
  xs : List α
  dxs : List (Option α) := []
  g : Option α := Option.none
  p : Option (ParamsOf α) := Option.none
  factor : Option α := Option.none
  /-- The factor is one of the solver's unknowns (`rulelang.FLAGS["factor_unknown"]`): set by the binder. -/
  factorUnknown : Bool := false
  exact : Option α := Option.none
  deviations : List (Option (Option α)) := []
  bound : List (String × List α) := []

section Base

variable {m : Type → Type} {α : Type} [Monad m] [MonadExceptOf String m] [ScaleAlg α]

def liftE {β : Type} : Except String β → m β
  | .ok b => pure b
  | .error e => throw e

/-- A size helper's result: the helpers have no effects (`Proofs/Core/Replay.lean`'s `Lifted`). -/
def liftR {β : Type} (x : RuleM β) : m β := liftE (x.run' {})

def needOf {β : Type} (x : Option β) (what : String) : m β :=
  match x with
  | some v => pure v
  | Option.none => throw s!"missing {what}"

def one1 (ts : List α) : m α :=
  match ts with
  | [t] => pure t
  | _ => throw s!"expected one term, got {ts.length}"

/-- The one term as a size: refused where it holds an unknown. -/
def asSize (ts : List α) : m Exp := do
  match ScaleAlg.known (← one1 ts) with
  | some s => pure s
  | Option.none => throw "a size read holds an unknown"

def optSize (ts : List α) : m (Option Exp) :=
  match ts with
  | [] => pure Option.none
  | ts => some <$> asSize ts

def consts (ss : List Exp) : List α := ss.map ScaleAlg.const

/-- `rules._prune` over a decided dominance (of two equal terms the first is kept). -/
def pruneByM (below : α → α → m Bool) (ts : List α) : m (List α) := do
  let idx := (List.range ts.length).zip ts
  idx.filterMapM fun (i, t) => do
    let dominated ← idx.anyM fun (j, u) => do
      if j == i then return false
      if !(← below t u) then return false
      return decide (j < i) || !(← below u t)
    return if dominated then Option.none else some t

/-- `Claim.termValue`. -/
def Claim.termValueOf (c : Claim) (env : List (String × α)) (term : List (String × Rat)) : Except String α :=
  term.foldlM (init := ScaleAlg.const Exp.one) fun acc (name, coef) =>
    if coef == 0 then pure acc
    else match env.find? (fun p => p.1 == name) with
      | some (_, v) => pure (ScaleAlg.add acc (if coef == 1 then v else ScaleAlg.smul coef v))
      | Option.none => throw s!"claim {c.name}: no value for input {name}"

/-- `Claim.exponent`. -/
def Claim.exponentOf (c : Claim) (env : List (String × α)) : Except String (List α) :=
  c.terms.mapM (c.termValueOf env)

/-- `Claim.present`. -/
def Claim.presentOf (c : Claim) (inputs : List (String × Option α)) : Except String (List α) :=
  let env := inputs.filterMap fun (n, v) => v.map fun x => (n, x)
  let kept := c.terms.filter fun term => term.all fun (n, _) => env.any (·.1 == n)
  ({ c with terms := kept } : Claim).exponentOf env

/-- `Rules.combinations`. -/
def combos : List (String × List α) → List (List (String × α))
  | [] => [[]]
  | (_, []) :: rest => combos rest
  | (name, ts) :: rest => ts.flatMap fun t => (combos rest).map ((name, t) :: ·)

/-- `Rules.claimTerms`. -/
def claimTermsOf (c : Claim) (args : List (String × List α)) (present : Bool) : m (List α) :=
  (combos args).foldlM (init := []) fun acc env => do
    let ts ← liftE (if present then c.presentOf (env.map fun (n, v) => (n, some v)) else c.exponentOf env)
    return acc ++ ts

/-- `Rules.claimComponents`. -/
def claimComponentsOf (c : Claim) (args : List (String × List α)) : m (List (Nat × List α)) :=
  (combos args).foldlM (init := []) fun acc env => do
    let inputs := env.map fun (n, v) => (n, some v)
    let parts ← liftE (c.terms.zipIdx.mapM fun (t, i) => do
      pure (i, ← ({ c with terms := [t] } : Claim).presentOf inputs))
    return acc ++ parts

end Base

section Generic

variable {m : Type → Type} {α : Type} [Monad m] [MonadExceptOf String m] [ScaleAlg α] [ScaleCtx m α]

/-- `maxOf`: the join of the terms, none for none. -/
def joinAll : List α → m (List α)
  | [] => pure []
  | t :: ts => do return [← ts.foldlM ScaleCtx.join t]

/-- `Rules.actOn`. -/
def actOnOf (channel : String) (init grown : List Nat) (decorrelates : Bool) (components : List (Nat × List α)) :
    m (List α) := do
  let (toInit, toGrown) := actingRoutes channel decorrelates
  components.foldlM (init := []) fun out (i, ts) => do
    match if init.contains i then toInit else if grown.contains i then toGrown else Option.none with
    | Option.none => return out ++ ts
    | some ch =>
      ts.forM (ScaleCtx.emit ch)
      return out

namespace EnvOf

def atItem (env : EnvOf α) (i : Nat) : EnvOf α := { env with sizes := { env.sizes with item := some i } }

/-- `Rules.Env.atExact`. -/
def atExact (env : EnvOf α) : EnvOf α :=
  match env.exact, env.xs with
  | some e, _ :: rest => { env with xs := e :: rest }
  | _, _ => env

/-- `Rules.Env.var`: the parameter's scales, the gradient and the factor are data; every other quantity is a size. -/
def var (env : EnvOf α) : Var → m (List α)
  | .sigma => do return (← needOf env.p "op.param").sigma.toList
  | .mu => do return (← needOf env.p "op.param").mu.toList
  | .grown => do return (← needOf env.p "op.param").grown.toList
  | .grad => do return [← needOf env.g "grad"]
  | .factor => do return [← needOf env.factor "factor"]
  | v => do return consts (← liftR (env.sizes.var v))

/-- `Rules.Env.itemRead`. -/
def itemRead (env : EnvOf α) (i : Nat) : ItemRead → m (List α)
  | .input => do return [← needOf env.xs[i]? "xs[i]"]
  | .change => do return (← needOf env.dxs[i]? "dxs[i]").toList
  | r => do return consts (← liftR (env.sizes.itemRead i r))

def flag (env : EnvOf α) : Flag → Bool
  | .hasParam => env.p.isSome
  | .factorUnknown => env.factorUnknown
  | f => env.sizes.flag f

/-- `Rules.Env.copyDeviation`. -/
def copyDeviation (env : EnvOf α) (input : Nat) (axis : String) : m (Option (List α)) := do
  if axis != "copy_axis" then
    throw s!"deviation along attrs[{axis}]: the protocol carries attrs[copy_axis] only"
  if env.sizes.op.copyAxis.isEmpty then throw "attrs[copy_axis]"
  return (← needOf env.deviations[input]? "the input's copy deviation").map Option.toList

end EnvOf

mutual
/-- `rulelang.evaluate` over any scale algebra: `Rules.eval` with `Exp`'s operations abstracted. -/
def evalOf (env : EnvOf α) : Expr → m (List α)
  | .input i => do return [← needOf env.xs[i]? "xs[i]"]
  | .change i => do return (← needOf env.dxs[i]? "dxs[i]").toList
  | .var v => env.var v
  | .item r none => do env.itemRead (← liftR env.sizes.currentItem) r
  | .item r (some name) => match env.sizes.op.slots.findIdx? (· == name) with
    | some i => env.itemRead i r
    | Option.none => pure []
  | .each first body => do
    let inputs := env.sizes.op.inputSizes.length
    (List.range' first (inputs - first)).foldlM (init := []) fun acc i => do
      return acc ++ (← evalOf (env.atItem i) body)
  | .attr a => pure (consts (env.sizes.attr a))
  | .unit => pure [ScaleAlg.const Exp.one]
  | .none => pure []
  | .sum a b => do
    let xs ← evalOf env a
    let ys ← evalOf env b
    return xs.flatMap fun x => ys.map (ScaleAlg.add x)
  | .sub a b => do
    let xs ← evalOf env a
    let y ← one1 (← evalOf env b)
    return xs.map (ScaleAlg.sub · y)
  | .scale c name term e => do
    let ts ← evalOf env e
    let k ← match term with
      | Option.none => liftR (c.value name)
      | some i => pure (c.coef i name)
    if k < 0 && ts.length > 1 then throw s!"a negative scale of {ts.length} terms"
    return ts.map (ScaleAlg.smul k)
  | .times e r => do
    let ts ← evalOf env e
    let k ← needOf (parseRat (← liftR (env.sizes.str r))) "a rational multiplier"
    if k ≤ 0 then throw s!"times by {k}: a positive fraction"
    return ts.map (ScaleAlg.smul k)
  | .cat a b => do
    let xs ← evalOf env a
    let ys ← evalOf env b
    return xs ++ ys
  | .maxOf e => do joinAll (← evalOf env e)
  -- sizes are pruned as sizes, whatever the instance; only a list holding an unknown reaches the instance's prune
  | .prune e => do
    let ts ← evalOf env e
    match ts.mapM ScaleAlg.known with
    | some ss => pure (consts (prune ss))
    | Option.none => ScaleCtx.prune ts
  | .effectiveCount size how => do
    let s ← asSize (← evalOf env size)
    let how ← liftR (env.sizes.str how)
    return [ScaleAlg.const (← liftR (effectiveCount s how))]
  | .saturate a b => do
    let x ← one1 (← evalOf env.atExact a)
    let y ← one1 (← evalOf env b)
    return [← ScaleCtx.saturate x y]
  | .orElse a b => do
    let xs ← evalOf env a
    if xs.isEmpty then evalOf env b else pure xs
  | .claim c args present => do claimTermsOf c (← evalArgsOf env args) present
  | .term e i count => do
    let ts ← evalOf env e
    if let some n := count then
      if ts.length != n then throw s!"term {i}: {ts.length} terms, expected {n}"
    return [← needOf ts[i]? s!"term {i}"]
  | .ite c a b => do if (← holdsOf env c) then evalOf env a else evalOf env b
  | .case s cases => do evalCaseOf env (← liftR (env.sizes.str s)) cases
  | .need e what => do
    let ts ← evalOf env e
    if ts.isEmpty then throw s!"missing {what}"
    return ts
  | .letE name value body => do
    let v ← evalOf env value
    evalOf { env with bound := (name, v) :: env.bound } body
  | .ref name => needOf ((env.bound.find? (·.1 == name)).map (·.2)) s!"bound {name}"
  | .require e bound => do
    let ts ← evalOf env e
    if !ts.isEmpty then
      let b ← one1 (← evalOf env bound)
      ts.forM (ScaleCtx.requireLe · b)
    return []
  | .fail what => throw what
  | .regime operand gain saturates _ => do
    let x ← one1 (← evalOf env operand)
    let g ← one1 (← evalOf env gain)
    if saturates then ScaleCtx.requireLe (ScaleAlg.add x g) (ScaleAlg.const Exp.one)
    return []
  | .emit channel e => do
    let ts ← evalOf env e
    ts.forM (ScaleCtx.emit channel)
    return []
  | .deviation input axis otherwise => do
    match ← env.copyDeviation input axis with
    | some seen => return seen
    | Option.none => evalOf env otherwise
  | .acting parts init grown decorrelates => do
    actOnOf env.sizes.ctx.channel init grown decorrelates (← evalPartsOf env 0 parts)
  | .actingClaim c args init grown decorrelates => do
    actOnOf env.sizes.ctx.channel init grown decorrelates (← claimComponentsOf c (← evalArgsOf env args))
  | .seq effect next => do
    let _ ← evalOf env effect
    evalOf env next
  | .updateGains fi fo how positions rank part => do
    let fi ← asSize (← evalOf env fi)
    let fo ← asSize (← evalOf env fo)
    let how ← liftR (env.sizes.str how)
    let positions ← asSize (← evalOf env positions)
    let rank ← if rank.readsRank then liftR (rankOf env.sizes.op env.sizes.ctx.assumptions)
      else do pure ((← optSize (← evalOf env rank)).map RankSetting.cap)
    return consts (← liftR (updateGainsPart fi fo how positions rank part))
  | .sumGains size how => do
    let s ← asSize (← evalOf env size)
    let how ← liftR (env.sizes.str how)
    return consts (← liftR (sumGains s how))
  | .propagationGain fi fo share part => do
    let fi ← asSize (← evalOf env fi)
    let fo ← asSize (← evalOf env fo)
    let share ← optSize (← evalOf env share)
    return consts (← liftR (propagationGainPart fi fo share part))

def evalArgsOf (env : EnvOf α) : Args → m (List (String × List α))
  | .nil => pure []
  | .cons name e rest => do
    let ts ← evalOf env e
    return (name, ts) :: (← evalArgsOf env rest)

def evalPartsOf (env : EnvOf α) (i : Nat) : Parts → m (List (Nat × List α))
  | .nil => pure []
  | .cons e rest => do
    let ts ← evalOf env e
    return (i, ts) :: (← evalPartsOf env (i + 1) rest)

def evalCaseOf (env : EnvOf α) (v : String) : Cases → m (List α)
  | .nil => throw s!"no rule for '{v}'"
  | .cons values e rest => if values.contains v then evalOf env e else evalCaseOf env v rest

def holdsOf (env : EnvOf α) : Cond → m Bool
  | .absent e => do return (← evalOf env e).isEmpty
  | .flag f => pure (env.flag f)
  | .strIn s values => do return values.contains (← liftR (env.sizes.str s))
  | .deviatingAlong axis => liftR (env.sizes.deviatingAlong axis)
  | .onCopies input axis => do return (← env.copyDeviation input axis).isSome
  | .fixedSums input axis => liftR (env.sizes.fixedSums input axis)
  | .le a b => do
    let x ← asSize (← evalOf env a)
    let y ← asSize (← evalOf env b)
    return x.le y
  | .not c => do return !(← holdsOf env c)
  | .and a b => do if (← holdsOf env a) then holdsOf env b else pure false
  | .or a b => do if (← holdsOf env a) then pure true else holdsOf env b
end

/-- `RuleSet.runBackward`'s read: the join of an input's terms (the only join every backward takes). -/
def backwardOf (env : EnvOf α) (e : Expr) : m (Option α) := do
  return (← joinAll (← evalOf env e)).head?

end Generic

/-! ## 3. Soundness: operation-wise related gives evaluation-wise related -/

section Simulation

variable {m₁ m₂ : Type → Type} {α₁ α₂ : Type}
  [Monad m₁] [MonadExceptOf String m₁] [ScaleAlg α₁] [ScaleCtx m₁ α₁]
  [Monad m₂] [MonadExceptOf String m₂] [ScaleAlg α₂] [ScaleCtx m₂ α₂]

/-- A relation between two instances: on terms, and lifted to their computations. -/
structure Sim (m₁ : Type → Type) (α₁ : Type) (m₂ : Type → Type) (α₂ : Type) where
  R : α₁ → α₂ → Prop
  C : {β₁ β₂ : Type} → (β₁ → β₂ → Prop) → m₁ β₁ → m₂ β₂ → Prop

/-- The operation-wise obligations, all but `prune`'s. A refusal on the left relates to anything: the abstract
    instance may refuse what the concrete one decides. -/
structure Sim.Lawful (S : Sim m₁ α₁ m₂ α₂) : Prop where
  ret : ∀ {β₁ β₂ : Type} {Q : β₁ → β₂ → Prop} {a : β₁} {b : β₂}, Q a b → S.C Q (pure a) (pure b)
  seq : ∀ {β₁ β₂ γ₁ γ₂ : Type} {P : β₁ → β₂ → Prop} {Q : γ₁ → γ₂ → Prop} {x : m₁ β₁} {y : m₂ β₂}
    {f : β₁ → m₁ γ₁} {g : β₂ → m₂ γ₂},
    S.C P x y → (∀ a b, P a b → S.C Q (f a) (g b)) → S.C Q (x >>= f) (y >>= g)
  refuse : ∀ {β₁ β₂ : Type} {Q : β₁ → β₂ → Prop} (e : String) (y : m₂ β₂), S.C Q (throw e) y
  const : ∀ s, S.R (ScaleAlg.const s) (ScaleAlg.const s)
  add : ∀ {a a' b b'}, S.R a b → S.R a' b' → S.R (ScaleAlg.add a a') (ScaleAlg.add b b')
  smul : ∀ k {a b}, S.R a b → S.R (ScaleAlg.smul k a) (ScaleAlg.smul k b)
  sub : ∀ {a a' b b'}, S.R a b → S.R a' b' → S.R (ScaleAlg.sub a a') (ScaleAlg.sub b b')
  /-- What the left reads as a size, the right reads as the same size (so every size branch agrees). -/
  known : ∀ {a b s}, S.R a b → ScaleAlg.known a = some s → ScaleAlg.known b = some s
  join : ∀ {a a' b b'}, S.R a b → S.R a' b' → S.C S.R (ScaleCtx.join a a') (ScaleCtx.join b b')
  saturate : ∀ {a a' b b'}, S.R a b → S.R a' b' → S.C S.R (ScaleCtx.saturate a a') (ScaleCtx.saturate b b')
  requireLe : ∀ {a a' b b'}, S.R a b → S.R a' b' →
    S.C (fun _ _ => True) (ScaleCtx.requireLe a a') (ScaleCtx.requireLe b b')
  emit : ∀ ch {a b}, S.R a b → S.C (fun _ _ => True) (ScaleCtx.emit ch a) (ScaleCtx.emit ch b)

/-- `prune`'s obligation where it keeps the list's shape; the right's list is all sizes where the left's is not. -/
def Sim.PruneExact (S : Sim m₁ α₁ m₂ α₂) : Prop :=
  ∀ {xs : List α₁} {ys : List α₂}, List.Forall₂ S.R xs ys → xs.mapM ScaleAlg.known = Option.none →
    S.C (List.Forall₂ S.R) (ScaleCtx.prune xs)
      (match ys.mapM ScaleAlg.known with
        | some ss => pure (consts (prune ss))
        | Option.none => ScaleCtx.prune ys)

def optRel {β₁ β₂ : Type} (R : β₁ → β₂ → Prop) : Option β₁ → Option β₂ → Prop
  | some a, some b => R a b
  | Option.none, Option.none => True
  | _, _ => False

/-- Environments with the same sizes and related data. -/
structure EnvOf.Rel (R : α₁ → α₂ → Prop) (a : EnvOf α₁) (b : EnvOf α₂) : Prop where
  sizes : a.sizes = b.sizes
  factorUnknown : a.factorUnknown = b.factorUnknown
  xs : List.Forall₂ R a.xs b.xs
  dxs : List.Forall₂ (optRel R) a.dxs b.dxs
  g : optRel R a.g b.g
  p : optRel (fun p q => optRel R p.sigma q.sigma ∧ optRel R p.mu q.mu ∧ optRel R p.grown q.grown) a.p b.p
  factor : optRel R a.factor b.factor
  exact : optRel R a.exact b.exact
  deviations : List.Forall₂ (optRel (optRel R)) a.deviations b.deviations
  bound : List.Forall₂ (fun u v => u.1 = v.1 ∧ List.Forall₂ R u.2 v.2) a.bound b.bound

/-- THE SOUNDNESS THEOREM. Related operations give related evaluations, term for term, on every expression.
    Proof: one mutual induction on `Expr` / `Args` / `Parts` / `Cases` / `Cond`; every case is `seq` and `ret` around
    the operation's own field. Verifies: the emitter (`substSim`) and any further instance against `Rules.eval`. -/
theorem evalOf_sim (S : Sim m₁ α₁ m₂ α₂) (hS : S.Lawful) (hP : S.PruneExact) {env₁ : EnvOf α₁}
    {env₂ : EnvOf α₂} (h : EnvOf.Rel S.R env₁ env₂) (e : Expr) :
    S.C (List.Forall₂ S.R) (evalOf env₁ e) (evalOf env₂ e) := by
  sorry

/-- Conditions agree (the `Cond` half of the same induction). -/
theorem holdsOf_sim (S : Sim m₁ α₁ m₂ α₂) (hS : S.Lawful) (hP : S.PruneExact) {env₁ : EnvOf α₁}
    {env₂ : EnvOf α₂} (h : EnvOf.Rel S.R env₁ env₂) (c : Cond) :
    S.C (· = ·) (holdsOf env₁ c) (holdsOf env₂ c) := by
  sorry

end Simulation

def Expr.isRef : Expr → Bool
  | .ref _ => true
  | _ => false

def Expr.isPrune : Expr → Bool
  | .prune _ => true
  | _ => false

/-- A `prune` of terms that may hold an unknown (a let-bound value is read as one). -/
def Expr.isDataPrune : Expr → Bool
  | .prune b => b.tainted [] || b.has Expr.isRef
  | _ => false

def Expr.dataPrune (e : Expr) : Bool := e.has Expr.isDataPrune

/-- Every such `prune` is the rule's result, reached through `seq`, a `letE` body or an `ite` branch: nothing reads
    its list but the max of the result. attend.forward and pool.forward (to be checked by `decide` on `Gen`). -/
def Expr.pruneTail : Expr → Bool
  | .prune e => !e.dataPrune
  | .seq a b => !a.dataPrune && b.pruneTail
  | .letE _ v b => !v.dataPrune && b.pruneTail
  | .ite c a b => !c.has Expr.isPrune && a.pruneTail && b.pruneTail
  | e => !e.dataPrune

/-! ## 4. Instance: Exp (today's evaluator) -/

instance : ScaleAlg Exp where
  const := id
  add := Exp.add
  smul := Exp.smul
  sub := Exp.sub
  known := some

instance : ScaleCtx RuleM Exp where
  join a b := pure (a.max b)
  prune ts := pure (prune ts)
  saturate x y := pure (if x.le y then x else y)
  requireLe := requireLe
  emit := emit

/-- `den` is the exponent on the ray. The order operations are exact on one axis only (`Rules/Exp.lean`). -/
instance : LawfulScaleAlg Exp Core.Ray where
  den e w := e.at w
  rates w := w
  den_const := sorry
  den_add := sorry
  den_smul := sorry
  den_sub := sorry
  den_known := sorry
  known_const := sorry

def Env.gen (env : Env) : EnvOf Exp :=
  { sizes := env, xs := env.xs, dxs := env.dxs, g := env.g, p := env.p.map fun q => ⟨q.sigma, q.mu, q.grown⟩,
    factor := env.ctx.factor, exact := env.ctx.exact, deviations := env.ctx.deviations, bound := env.bound }

/-- At `Exp` the generic evaluator is today's. On landing `Rules.eval` is defined as this left side and the theorem
    is `rfl`; while both exist it is one induction whose cases are `rfl` up to `liftR` of an effect-free helper. -/
theorem evalOf_exp (env : Env) (e : Expr) : evalOf (m := RuleM) env.gen e = eval env e := by
  sorry

/-! ## 5. Instance: Envelope (exact on every ray) -/

/-- `exponents.Envelope`: `Core.Scale`, wrapped so its instance is not `Exp`'s. -/
structure Envelope where
  groups : Core.Scale

abbrev EnvelopeM := StateT (EffectsOf Envelope) (Except String)

instance : ScaleAlg Envelope where
  const s := ⟨[[s]]⟩
  add a b := ⟨Core.Scale.add a.groups b.groups⟩
  smul k a := ⟨Core.Scale.smul k a.groups⟩
  sub a b := ⟨Core.Scale.sub a.groups b.groups⟩
  known
    | ⟨[[s]]⟩ => some s
    | _ => Option.none

instance : ScaleCtx EnvelopeM Envelope where
  join a b := pure ⟨Core.Scale.max a.groups b.groups⟩
  prune := pruneByM fun a b => liftE (Core.Scale.le a.groups b.groups)
  saturate x cap := pure ⟨Core.Scale.min x.groups cap.groups⟩
  requireLe e b := modify fun s => { s with requires := s.requires ++ [(e, b)] }
  emit ch t := modify fun s => { s with emits := s.emits ++ [(ch, t)] }

instance : LawfulScaleAlg Envelope Core.Ray where
  den a w := Core.Scale.atOn (Core.Scale.axes a.groups ++ w.axes) w a.groups
  rates w := w
  den_const := sorry
  den_add := sorry
  den_smul := sorry
  den_sub := sorry
  den_known := sorry
  known_const := sorry

/-! ## 6. Instance: Affine (the emitter) -/

/-- `exponents.Affine`: a size plus a linear form of the LP's unknowns. -/
structure Aff where
  const : Exp := Exp.one
  form : Solver.Form := []

/-- Canonical, stated in Lean core (`Proofs/Core/Replay.lean`'s `Canon` implies it). -/
def Exp.Normal (e : Exp) : Prop := e.add Exp.one = e

namespace Aff

def var (i : Nat) : Aff := { form := [(i, 1)] }
def add (a b : Aff) : Aff := ⟨a.const.add b.const, Solver.clean (a.form ++ b.form)⟩
def smul (k : Rat) (a : Aff) : Aff := ⟨a.const.smul k, Solver.clean (a.form.map fun e => (e.1, k * e.2))⟩
def sub (a b : Aff) : Aff := a.add (b.smul (-1))
def known (a : Aff) : Option Exp := if (Solver.clean a.form).isEmpty then some a.const else Option.none

/-- The exponent along `axis` at the point `x` of the unknowns. -/
def atPoint (axis : String) (x : Nat → Rat) (a : Aff) : Rat := a.const.get axis + Solver.eval a.form x

/-- The monomial at `x`: the unknowns' value joins the `axis` coordinate (`Exp.subst`). -/
def subst (axis : String) (x : Nat → Rat) (a : Aff) : Exp :=
  a.const.add (Exp.build [axis] fun _ => Solver.eval a.form x)

/-- The constant is canonical and along `axis`: what a row can state (`termRow`'s refusal). -/
def Along (axis : String) (a : Aff) : Prop := a.const.Normal ∧ ∀ k, k ≠ axis → a.const.get k = 0

/-- `a + sub ≤ 0` along `axis` (`termRow`); none for a constant off the axis. -/
def row (axis : String) (a : Aff) (sub : Solver.Form := []) : Option Solver.Row :=
  if a.const.all (·.1 == axis) then some ⟨a.form ++ sub, -(a.const.get axis)⟩ else Option.none

/-- `a ≤ 0` at every point whose capped unknowns are nonpositive: a nonpositive constant and nonnegative
    coefficients on capped unknowns only. -/
def nonpos (capped : Nat → Bool) (a : Aff) : Bool :=
  a.const.le Exp.one && (Solver.clean a.form).all fun e => capped e.1 && decide (0 ≤ e.2)

end Aff

instance : ScaleAlg Aff where
  const s := { const := s }
  add := Aff.add
  smul := Aff.smul
  sub := Aff.sub
  known := Aff.known

/-- An exact minimum the build could not decide: its LP variable and its two pieces. -/
structure Minimum where
  var : Nat
  left : Aff
  right : Aff

structure AffEffects extends EffectsOf Aff where
  minimums : List Minimum := []

/-- What the binder gives a call: the unknowns with a row `x ≤ 0`, and the variable of its k-th exact minimum. -/
structure AffBind where
  capped : Nat → Bool
  minVar : Nat → Option Nat

abbrev AffM := ReaderT AffBind (StateT AffEffects (Except String))

/-- `_LPContext.saturate`: `x` where `x ≤ cap` is proved, else the exact minimum's variable. -/
def Aff.saturate (x cap : Aff) : AffM Aff := do
  let b ← read
  if (x.sub cap).nonpos b.capped then return x
  let s ← get
  match b.minVar s.minimums.length with
  | some v =>
    set { s with minimums := s.minimums ++ [⟨v, x, cap⟩] }
    return Aff.var v
  | Option.none => throw "an exact minimum with no variable bound to it"

instance : ScaleCtx AffM Aff where
  join a b := match a.known, b.known with
    | some s, some t => pure { const := s.max t }
    | _, _ => throw "a max reads an unknown"
  prune := pruneByM fun a b => pure (((b.sub a).known).any (Exp.one.le ·))
  saturate := Aff.saturate
  requireLe e b := modify fun s => { s with requires := s.requires ++ [(e, b)] }
  emit ch t := modify fun s => { s with emits := s.emits ++ [(ch, t)] }

instance : LawfulScaleAlg Aff (Core.Ray × (Nat → Rat)) where
  den a p := a.const.at p.1 + Solver.eval a.form p.2
  rates p := p.1
  den_const := sorry
  den_add := sorry
  den_smul := sorry
  den_sub := sorry
  den_known := sorry
  known_const := sorry

/-! ### Affine against Exp at a point -/

def EnvOf.map {α β : Type} (h : α → β) (e : EnvOf α) : EnvOf β :=
  { sizes := e.sizes, factorUnknown := e.factorUnknown, xs := e.xs.map h, dxs := e.dxs.map (·.map h), g := e.g.map h,
    p := e.p.map fun q => ⟨q.sigma.map h, q.mu.map h, q.grown.map h⟩, factor := e.factor.map h,
    exact := e.exact.map h, deviations := e.deviations.map (·.map (·.map h)),
    bound := e.bound.map fun (n, ts) => (n, ts.map h) }

def AffEffects.subst (axis : String) (x : Nat → Rat) (s : AffEffects) : Effects :=
  { requires := s.requires.map fun (e, b) => (e.subst axis x, b.subst axis x),
    emits := s.emits.map fun (c, t) => (c, t.subst axis x) }

/-- `x` gives the minimum's variable the lesser of its pieces. -/
def Minimum.holds (axis : String) (x : Nat → Rat) (d : Minimum) : Prop :=
  x d.var = min (d.left.atPoint axis x) (d.right.atPoint axis x)

/-- The Affine run refines the Exp run at `x`: where it succeeds and `x` meets the minima it recorded (which only
    grow), the Exp run from the substituted effects succeeds with related results and the substituted effects. -/
def Aff.Refines (axis : String) (x : Nat → Rat) (b : AffBind) {β₁ β₂ : Type} (Q : β₁ → β₂ → Prop)
    (m₁ : AffM β₁) (m₂ : RuleM β₂) : Prop :=
  ∀ s a s', (m₁.run b).run s = .ok (a, s') → s.minimums <+: s'.minimums ∧
    ((∀ d ∈ s'.minimums, d.holds axis x) →
      ∃ a', m₂.run (s.subst axis x) = .ok (a', s'.subst axis x) ∧ Q a a')

/-- Substitution of a point, as a relation between the two instances. -/
def substSim (axis : String) (x : Nat → Rat) (b : AffBind) : Sim AffM Aff RuleM Exp where
  R a e := a.Along axis ∧ e = a.subst axis x
  C Q m₁ m₂ := Aff.Refines axis x b Q m₁ m₂

/-- Substitution is operation-wise sound at every point feasible on the capped unknowns. Replaces
    `Proofs/Core/Replay.lean` (`subst_add`, `subst_sub`, `subst_smul`, the `Commutes` lemmas, `pairedTerms_min`). -/
theorem substSim_lawful (axis : String) (x : Nat → Rat) (b : AffBind) (hx : ∀ i, b.capped i = true → x i ≤ 0) :
    (substSim axis x b).Lawful := by
  sorry

/-- `eval_subst`, on every expression with no data prune (`evalOf_sim`, with `PruneExact` vacuous: an untainted
    list is all sizes): the emitter's terms and effects at `x` are the evaluator's on the substituted inputs.
    Verifies `Cert`'s replay against `Rules.eval` (G02's `rowOf_pointwise`). -/
theorem evalOf_subst (axis : String) (x : Nat → Rat) (b : AffBind) (hx : ∀ i, b.capped i = true → x i ≤ 0)
    {env : EnvOf Aff} (henv : EnvOf.Rel (substSim axis x b).R env (env.map (Aff.subst axis x))) (e : Expr)
    (he : e.dataPrune = false) :
    Aff.Refines axis x b (fun ts es => es = ts.map (Aff.subst axis x))
      (evalOf env e) (evalOf (m := RuleM) (env.map (Aff.subst axis x)) e) := by
  sorry

/-- attend.forward, pool.forward: with the data prune at the result, the two results have the same max and are
    empty together. Affine keeps the terms no known gap dominates, each a valid lower bound of the output's row. -/
theorem evalOf_subst_tail (axis : String) (x : Nat → Rat) (b : AffBind) (hx : ∀ i, b.capped i = true → x i ≤ 0)
    {env : EnvOf Aff} (henv : EnvOf.Rel (substSim axis x b).R env (env.map (Aff.subst axis x))) (e : Expr)
    (he : e.pruneTail = true) :
    Aff.Refines axis x b
      (fun ts es => es.isEmpty = ts.isEmpty ∧ Exp.maxList es = Exp.maxList (ts.map (Aff.subst axis x)))
      (evalOf env e) (evalOf (m := RuleM) (env.map (Aff.subst axis x)) e) := by
  sorry

/-! ### The export: `Cert.entries` from the Affine instance

`Cert.replay` builds a call's `(Env, Expr)` runs as today and runs them with `runAff` in place of `eval` on `$`-keyed
`Exp`s; `Replayed.terms` becomes `List Aff`. `Divisor.demands` takes `Demand.left` / `right` from `Emitted.rows` in
place of `operandRows` (a term's two rows are equal; the minimum has its own). `Cert.entries` is unchanged above
that: desiderata, refusals, each capped variable's `callRows`, the mapped step bounds. A kind `M` variable is no longer
skipped as free: its rows are its minimum's. Python reads the result through one `te_core_call` request (`rows`,
beside `cert`) and stops building these families in `solve._build_rows`. -/

/-- One call's Affine run. -/
structure Emitted where
  terms : List Aff
  effects : AffEffects

def runAff (b : AffBind) (x : AffM (List Aff)) : Except String Emitted :=
  ((x.run b).run {}).map fun (ts, eff) => ⟨ts, eff⟩

abbrev RowEntry := Except String (String × Solver.Row)

def rowEntry (axis what : String) (a : Aff) : RowEntry :=
  match a.row axis with
  | some r => .ok (what, r)
  | Option.none => .error s!"{what} is not along {axis}"

/-- The rows a call imposes: each term below the variable bounding its channel (`bounds`; none: not this call's),
    each emitted term below its channel's, each require, and each exact minimum below its pieces and at the piece
    attained at `xstar`. -/
def Emitted.rows (axis : String) (xstar : Nat → Rat) (bounds : String → Option Nat) (channel what : String)
    (o : Emitted) : List RowEntry :=
  let term := fun (ch : String) (t : Aff) => (bounds ch).toList.map fun v =>
    rowEntry axis s!"a term of {what} bounding variable {v}" (t.sub (Aff.var v))
  let minimum := fun (d : Minimum) =>
    let piece := if d.left.atPoint axis xstar ≤ d.right.atPoint axis xstar then d.left else d.right
    [rowEntry axis s!"exact minimum {d.var} of {what} below its left piece" ((Aff.var d.var).sub d.left),
     rowEntry axis s!"exact minimum {d.var} of {what} below its right piece" ((Aff.var d.var).sub d.right),
     rowEntry axis s!"exact minimum {d.var} of {what} at its attained piece" (piece.sub (Aff.var d.var))]
  o.terms.flatMap (term channel) ++ o.effects.emits.flatMap (fun (ch, t) => term ch t) ++
    o.effects.requires.map (fun (e, b) => rowEntry axis s!"a require of {what}" (e.sub b)) ++
    o.effects.minimums.flatMap minimum

/-- A row states its term: its residual at any point is the term's exponent there. -/
theorem Aff.row_eval {axis : String} {a : Aff} {sub : Solver.Form} {r : Solver.Row} (h : a.row axis sub = some r)
    (y : Nat → Rat) : Solver.eval r.form y - r.bound = a.atPoint axis y + Solver.eval sub y := by
  sorry

/-- A term row holds at `y` exactly where `y`'s variable bounds the evaluator's term at `y` (with `evalOf_subst`:
    the rows are the recipe's statement about `Rules.eval`, at every point, not only at x*). -/
theorem Aff.term_row_iff {axis : String} {t : Aff} {v : Nat} {r : Solver.Row} (ht : t.Along axis)
    (h : (t.sub (Aff.var v)).row axis = some r) (y : Nat → Rat) :
    Solver.eval r.form y ≤ r.bound ↔ (t.subst axis y).get axis ≤ y v := by
  sorry

/-- The three rows of a minimum hold at `y` only where its variable is the lesser piece (`Minimum.holds`), which is
    `Aff.Refines`'s premise: a point satisfying the emitted rows is one the evaluator agrees at. -/
theorem Minimum.rows_holds {axis : String} {d : Minimum} {y : Nat → Rat} (hl : d.left.Along axis)
    (hr : d.right.Along axis)
    (below : y d.var ≤ min (d.left.atPoint axis y) (d.right.atPoint axis y))
    (attained : d.left.atPoint axis y ≤ y d.var ∨ d.right.atPoint axis y ≤ y d.var) : d.holds axis y := by
  sorry

end TensorEngine.Rules
