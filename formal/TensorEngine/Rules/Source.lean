/- The rule language as the primitives write it (`tensor_engine/rulelang`), its lowering to the model's `Expr` (what
   `python -m tensor_engine.rulelang --write` emits into `Rules/Gen.lean`) and its denotation.

   `Src` has one constructor per Python class and the fields Lean reads (`walk(lean=True)`), n-ary where Python is.
   `Src.lower` is `rulelang/lean.py`'s lowering, total (lean.py refuses an empty `Sum`, `Var("rank")` outside an
   `UpdateGains` rank, and copy reads along an attribute other than `copy_axis`): left-nested `Sum` and `Cat`, `Under`
   and `OnTestedInput` dropped, a regime's operand spelled as an expression, an `Acting`'s components.
   `Src.denote` is the model's semantics (`Lang.lean` `eval`, clause for clause, with its readers, gains, claims and
   single refusal) read on the source. `Proofs/RuleCheck/Lowering.lean` proves lowering commutes with `eval`;
   `Proofs/RuleCheck/GenSource.lean` ties each generated rule set to its source by `rfl`. Unverified: `rulelang.lean.src`
   (it prints most constructors through code shared with the lowering), and every way the model differs from
   `semantics.py`, which the rulecheck corpus checks on samples. Known differences:
   * Python-only bookkeeping: the premises and readings `Derivation.stated` records (`Under`, `OnTestedInput`,
     `held_readings` in Sum / Sub / Let / Ref, `effect_regimes`, `requiring`, `constant_read`, `gradient_of`), a regime's
     declaration and its `divisor` / `desideratum`, branch recording, the refusals' kinds and messages;
   * `Saturate`: Python calls `ctx.saturate`; the model reads `a` at `ctx.exact` and takes the ordered choice;
   * `Regime`: Python reads the gain first; on a parameter with neither random nor grown part it skips a
     non-saturating read and refuses a saturating one only with an update, where the model refuses;
   * the rank: Python reads `Var("rank")` anywhere as the rank setting, an `ExactRank` included (the model refuses an
     exact one outside `readsRank`); lean.py refuses those reads;
   * refusals Python adds: a claim argument with several terms and a negative coefficient, an acting claim that declares
     counts, its Python-only fields' evaluation;
   * the rule runners (`semantics.forward` ... `param_activation`, `RuleSet.run*`) and Gen's dispatch tables.
   Lean core only. -/
import TensorEngine.Rules.Lang

namespace TensorEngine.Rules

/-- `rulelang.Regime.input_index`: the parameter (None), an input, or the input the op names so. -/
inductive RegimeInput
  | param
  | input (i : Nat)
  | slot (name : String)

mutual
/-- `rulelang.Expr`, one constructor per class, with the fields Lean reads. -/
inductive Src
  | input (i : Nat)
  | change (i : Nat)
  | var (v : Var)
  | item (r : ItemRead) (slot : Option String)
  | attr (a : Attr)
  | unit
  | sum (parts : Srcs)
  | sub (a b : Src)
  | scale (c : Claim) (name : String) (term : Option Nat) (e : Src)
  | times (e : Src) (by_ : Str)
  | cat (parts : Srcs)
  | each (first : Nat) (body : Src)
  | maxOf (e : Src)
  | prune (e : Src)
  | effectiveCount (size : Src) (how : Str)
  | saturate (a b : Src)
  | orElse (a b : Src)
  | claim (c : Claim) (args : SrcArgs) (present : Bool)
  | term (e : Src) (index : Nat) (count : Option Nat)
  | ite (c : SrcCond) (a b : Src)
  | case (s : Str) (cases : SrcCases)
  | need (e : Src) (what : String)
  | letE (name : String) (value body : Src)
  | ref (name : String)
  | fail (what : String)
  | deviation (input : Nat) (axis : String) (otherwise : Src)
  | require (e bound : Src)
  | regime (input : RegimeInput) (what : String) (saturates : Bool) (gain : Src)
  | emit (channel : String) (e : Src)
  | acting (e : Src) (init grown : List Nat) (decorrelates : Bool)
  | seq (effect next : Src)
  | under (e : Src)
  | onTestedInput (e : Src)
  | updateGains (fanIn fanOut : Src) (how : Str) (positions rank : Src) (part : String)
  | sumGains (size : Src) (how : Str)
  | propagationGain (fanIn fanOut share : Src) (part : String)

/-- A `Sum`'s or `Cat`'s parts, in order. -/
inductive Srcs
  | nil
  | cons (e : Src) (rest : Srcs)

inductive SrcArgs
  | nil
  | cons (name : String) (e : Src) (rest : SrcArgs)

inductive SrcCases
  | nil
  | cons (values : List String) (e : Src) (rest : SrcCases)

inductive SrcCond
  | absent (e : Src)
  | flag (f : Flag)
  | strIn (s : Str) (values : List String)
  | deviatingAlong (axis : String)
  | onCopies (input : Nat) (axis : String)
  | fixedSums (input : Nat) (axis : String)
  | le (a b : Src)
  | not (c : SrcCond)
  | and (a b : SrcCond)
  | or (a b : SrcCond)
end

/-- The generator's operand of a regime read (`lean.py`): the parameter's random part, else its grown part. -/
def RegimeInput.lower : RegimeInput → Expr
  | .param => .orElse (.var .sigma) (.var .grown)
  | .input i => .input i
  | .slot name => .item .input (some name)

/-- An `UpdateGains` rank argument read as the rank setting whole (an `ExactRank` included): `Var("rank")`, also
    under the wrappers that lower to it (`Under`, `OnTestedInput`, a one-part `Sum` or `Cat`), which lean.py refuses. -/
def Src.readsRank : Src → Bool
  | .var .rank => true
  | .under e | .onTestedInput e => e.readsRank
  | .sum (.cons e .nil) | .cat (.cons e .nil) => e.readsRank
  | _ => false

mutual
/-- The generator's lowering (`lean.py` `expr`). An empty sum, which `lean.py` refuses, is a failing rule. -/
def Src.lower : Src → Expr
  | .input i => .input i
  | .change i => .change i
  | .var v => .var v
  | .item r s => .item r s
  | .attr a => .attr a
  | .unit => .unit
  | .sum .nil => .fail "Sum of no parts"
  | .sum (.cons p rest) => Srcs.sumFold p.lower rest
  | .sub a b => .sub a.lower b.lower
  | .scale c name term e => .scale c name term e.lower
  | .times e r => .times e.lower r
  | .cat .nil => .none
  | .cat (.cons p rest) => Srcs.catFold p.lower rest
  | .each first body => .each first body.lower
  | .maxOf e => .maxOf e.lower
  | .prune e => .prune e.lower
  | .effectiveCount size how => .effectiveCount size.lower how
  | .saturate a b => .saturate a.lower b.lower
  | .orElse a b => .orElse a.lower b.lower
  | .claim c args present => .claim c args.lower present
  | .term e i count => .term e.lower i count
  | .ite c a b => .ite c.lower a.lower b.lower
  | .case s cases => .case s cases.lower
  | .need e what => .need e.lower what
  | .letE name value body => .letE name value.lower body.lower
  | .ref name => .ref name
  | .fail what => .fail what
  | .deviation input axis otherwise => .deviation input axis otherwise.lower
  | .require e bound => .require e.lower bound.lower
  | .regime input what saturates gain => .regime input.lower gain.lower saturates what
  | .emit channel e => .emit channel e.lower
  | .acting (.cat parts) init grown d => .acting parts.lowerParts init grown d
  | .acting (.claim c args true) init grown d => .actingClaim c args.lower init grown d
  | .acting _ _ _ _ => .fail "Acting over neither a Cat nor a present Claim"
  | .seq effect next => .seq effect.lower next.lower
  | .under e => e.lower
  | .onTestedInput e => e.lower
  | .updateGains fi fo how positions rank part =>
    .updateGains fi.lower fo.lower how positions.lower rank.lower part
  | .sumGains size how => .sumGains size.lower how
  | .propagationGain fi fo share part => .propagationGain fi.lower fo.lower share.lower part

/-- `_fold("sum", ...)`: `acc` summed with each part in turn. -/
def Srcs.sumFold (acc : Expr) : Srcs → Expr
  | .nil => acc
  | .cons p rest => Srcs.sumFold (.sum acc p.lower) rest

/-- `_fold("cat", ...)`: `acc` concatenated with each part in turn. -/
def Srcs.catFold (acc : Expr) : Srcs → Expr
  | .nil => acc
  | .cons p rest => Srcs.catFold (.cat acc p.lower) rest

/-- An `Acting`'s `Cat` parts, each its own component. -/
def Srcs.lowerParts : Srcs → Parts
  | .nil => .nil
  | .cons p rest => .cons p.lower rest.lowerParts

def SrcArgs.lower : SrcArgs → Args
  | .nil => .nil
  | .cons name e rest => .cons name e.lower rest.lower

def SrcCases.lower : SrcCases → Cases
  | .nil => .nil
  | .cons values e rest => .cons values e.lower rest.lower

def SrcCond.lower : SrcCond → Cond
  | .absent e => .absent e.lower
  | .flag f => .flag f
  | .strIn s values => .strIn s values
  | .deviatingAlong axis => .deviatingAlong axis
  | .onCopies input axis => .onCopies input axis
  | .fixedSums input axis => .fixedSums input axis
  | .le a b => .le a.lower b.lower
  | .not c => .not c.lower
  | .and a b => .and a.lower b.lower
  | .or a b => .or a.lower b.lower
end

/-- `rulelang.RuleSet` as written: a backward `Each` is its body. -/
inductive SrcBackward
  | inputs (es : List Src)
  | each (body : Src)

structure SrcRuleSet where
  forward : Src
  delta : Src
  backward : SrcBackward
  paramActivation : Option Src := none

def SrcRuleSet.lower (rs : SrcRuleSet) : RuleSet where
  forward := rs.forward.lower
  delta := rs.delta.lower
  backward := match rs.backward with
    | .inputs es => .inputs (es.map Src.lower)
    | .each body => .each body.lower
  paramActivation := rs.paramActivation.map Src.lower

/-- A regime's operand: the parameter's random part, else its grown part, an input, or the input the op names so
    (none: no terms, refused by the regime). -/
def RegimeInput.read (env : Env) : RegimeInput → RuleM (List Exp)
  | .param => do
    let sigma ← env.var .sigma
    if sigma.isEmpty then env.var .grown else pure sigma
  | .input i => do return [← nth env.xs i "xs[i]"]
  | .slot name => match env.op.slots.findIdx? (· == name) with
    | some i => env.itemRead i .input
    | none => pure []

mutual
/-- The model's evaluation (`eval`) read on the source: the terms of an expression (their max is its value). -/
def Src.denote (env : Env) : Src → RuleM (List Exp)
  | .input i => do return [← nth env.xs i "xs[i]"]
  | .change i => do return (← nth env.dxs i "dxs[i]").toList
  | .var v => env.var v
  | .item r none => do env.itemRead (← env.currentItem) r
  | .item r (some name) => match env.op.slots.findIdx? (· == name) with
    | some i => env.itemRead i r
    | none => pure []
  | .attr a => pure (env.attr a)
  | .unit => pure [Exp.one]
  | .sum .nil => throw "Sum of no parts"
  | .sum (.cons p rest) => do Srcs.denoteSum env (← p.denote env) rest
  | .sub a b => do
    let xs ← a.denote env
    let y ← oneTerm (← b.denote env)
    return xs.map (·.sub y)
  | .scale c name term e => do
    let ts ← e.denote env
    let k ← match term with
      | Option.none => c.value name
      | some i => pure (c.coef i name)
    if k < 0 && ts.length > 1 then throw s!"a negative scale of {ts.length} terms"
    return ts.map (·.smul k)
  | .times e r => do
    let ts ← e.denote env
    let k ← need (parseRat (← env.str r)) "a rational multiplier"
    if k ≤ 0 then throw s!"times by {k}: a positive fraction"
    return ts.map (·.smul k)
  | .cat .nil => pure []
  | .cat (.cons p rest) => do Srcs.denoteCat env (← p.denote env) rest
  | .each first body => do
    let inputs := env.op.inputSizes.length
    (List.range' first (inputs - first)).foldlM (init := []) fun acc i => do
      return acc ++ (← body.denote { env with item := some i })
  | .maxOf e => do return (Exp.maxList (← e.denote env)).toList
  | .prune e => do return prune (← e.denote env)
  | .effectiveCount size how => do return [← effectiveCount (← oneTerm (← size.denote env)) (← env.str how)]
  | .saturate a b => do
    let x ← oneTerm (← a.denote env.atExact)
    let y ← oneTerm (← b.denote env)
    return [if x.le y then x else y]
  | .orElse a b => do
    let xs ← a.denote env
    if xs.isEmpty then b.denote env else pure xs
  | .claim c args present => do claimTerms c (← args.denote env) present
  | .term e i count => do
    let ts ← e.denote env
    if let some n := count then
      if ts.length != n then throw s!"term {i}: {ts.length} terms, expected {n}"
    return [← nth ts i s!"term {i}"]
  | .ite c a b => do if (← c.denote env) then a.denote env else b.denote env
  | .case s cases => do cases.denote env (← env.str s)
  | .need e what => do
    let ts ← e.denote env
    if ts.isEmpty then throw s!"missing {what}"
    return ts
  | .letE name value body => do
    let v ← value.denote env
    body.denote { env with bound := (name, v) :: env.bound }
  | .ref name => need ((env.bound.find? (·.1 == name)).map (·.2)) s!"bound {name}"
  | .fail what => throw what
  | .deviation input axis otherwise => do
    match ← env.copyDeviation input axis with
    | some seen => return seen
    | Option.none => otherwise.denote env
  | .require e bound => do
    let ts ← e.denote env
    if !ts.isEmpty then requireAll (← oneTerm (← bound.denote env)) ts
    return []
  | .regime input _ saturates gain => do
    let x ← oneTerm (← input.read env)
    let g ← oneTerm (← gain.denote env)
    if saturates then requireLe (x.add g) Exp.one
    return []
  | .emit channel e => do emitAll channel (← e.denote env); return []
  | .acting (.cat parts) init grown d => do actOn env.ctx.channel init grown d (← parts.components env 0)
  | .acting (.claim c args true) init grown d => do
    actOn env.ctx.channel init grown d (← claimComponents c (← args.denote env))
  | .acting _ _ _ _ => throw "Acting over neither a Cat nor a present Claim"
  | .seq effect next => do
    let _ ← effect.denote env
    next.denote env
  | .under e => e.denote env
  | .onTestedInput e => e.denote env
  | .updateGains fi fo how positions rank part => do
    let fi ← oneTerm (← fi.denote env)
    let fo ← oneTerm (← fo.denote env)
    let how ← env.str how
    let positions ← oneTerm (← positions.denote env)
    let rank ← if rank.readsRank then rankOf env.op env.ctx.assumptions
      else do pure ((← optTerm (← rank.denote env)).map RankSetting.cap)
    updateGainsPart fi fo how positions rank part
  | .sumGains size how => do sumGains (← oneTerm (← size.denote env)) (← env.str how)
  | .propagationGain fi fo share part => do
    let fi ← oneTerm (← fi.denote env)
    let fo ← oneTerm (← fo.denote env)
    let share ← optTerm (← share.denote env)
    propagationGainPart fi fo share part

/-- `_eval_Sum` after its first part: every combination of a term so far and one of the next part. -/
def Srcs.denoteSum (env : Env) (out : List Exp) : Srcs → RuleM (List Exp)
  | .nil => pure out
  | .cons p rest => do
    let ys ← p.denote env
    Srcs.denoteSum env (out.flatMap fun x => ys.map x.add) rest

/-- `_eval_Cat` after its first part: the terms so far, then each part's. -/
def Srcs.denoteCat (env : Env) (out : List Exp) : Srcs → RuleM (List Exp)
  | .nil => pure out
  | .cons p rest => do
    let ys ← p.denote env
    Srcs.denoteCat env (out ++ ys) rest

/-- `semantics._components` of a `Cat`: each part's index (from `i`) and terms, all evaluated before any is routed. -/
def Srcs.components (env : Env) (i : Nat) : Srcs → RuleM (List (Nat × List Exp))
  | .nil => pure []
  | .cons p rest => do
    let ts ← p.denote env
    return (i, ts) :: (← Srcs.components env (i + 1) rest)

def SrcArgs.denote (env : Env) : SrcArgs → RuleM (List (String × List Exp))
  | .nil => pure []
  | .cons name e rest => do
    let ts ← e.denote env
    return (name, ts) :: (← rest.denote env)

/-- `_eval_Case`: the first alternative listing `v`. -/
def SrcCases.denote (env : Env) (v : String) : SrcCases → RuleM (List Exp)
  | .nil => throw s!"no rule for '{v}'"
  | .cons values e rest => if values.contains v then e.denote env else rest.denote env v

/-- `semantics.holds`. -/
def SrcCond.denote (env : Env) : SrcCond → RuleM Bool
  | .absent e => do return (← e.denote env).isEmpty
  | .flag f => pure (env.flag f)
  | .strIn s values => do return values.contains (← env.str s)
  | .deviatingAlong axis => env.deviatingAlong axis
  | .onCopies input axis => do return (← env.copyDeviation input axis).isSome
  | .fixedSums input axis => env.fixedSums input axis
  | .le a b => do
    let x ← oneTerm (← a.denote env)
    let y ← oneTerm (← b.denote env)
    return x.le y
  | .not c => do return !(← c.denote env)
  | .and a b => do if (← a.denote env) then b.denote env else pure false
  | .or a b => do if (← a.denote env) then pure true else b.denote env
end

end TensorEngine.Rules
