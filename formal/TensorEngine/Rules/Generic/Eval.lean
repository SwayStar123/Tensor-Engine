/- The rule evaluator on any scale algebra (`ScaleAlg`), with the reads `Rules/Lang.lean`'s `eval` leaves out
   (`RExpr`, `RuleMonad`): the Lean counterpart of `tensor_engine/rulelang/semantics.py`'s `evaluate` over `Mono`,
   `Envelope` and `Affine`. At `Exp` in `RuleM` it is `eval` of the erased expression
   (`Proofs/RuleCheck/Generic.lean`). Not modelled: the solver context's `saturate` and `regime`, `Mono.max`'s hook,
   swept axes, `attributing`, the branch arms `semantics.record_branches` records. Lean core only. -/
import TensorEngine.Rules.Generic.Expr
import TensorEngine.Rules.Generic.Gains

namespace TensorEngine.Rules

/-- `rules.ParamScales` on the scales `S`. -/
structure ParamScalesG (S : Type) where
  sigma : Option S
  mu : Option S
  grown : Option S := none

/-- `Ctx` on the scales `S`; `tied`: `ctx.tied`, a tied parameter's update read as its own copy deviation. -/
structure CtxG (S : Type) where
  assumptions : Assumptions := {}
  channel : String := "shared"
  factor : Option S := none
  exact : Option S := none
  deviationAxis : String := ""
  deviations : List (Option (Option S)) := []
  tied : Bool := false

/-- `Env` on the scales `S`. -/
structure EnvG (S : Type) where
  op : OpInfo
  xs : List S
  dxs : List (Option S) := []
  g : Option S := none
  p : Option (ParamScalesG S)
  ctx : CtxG S
  bound : List (String × List S) := []
  item : Option Nat := none

def ParamScales.toG (p : ParamScales) : ParamScalesG Exp := ⟨p.sigma, p.mu, p.grown⟩

def Ctx.toG (c : Ctx) : CtxG Exp :=
  { assumptions := c.assumptions, channel := c.channel, factor := c.factor, exact := c.exact,
    deviationAxis := c.deviationAxis, deviations := c.deviations }

def Env.toG (env : Env) : EnvG Exp :=
  { op := env.op, xs := env.xs, dxs := env.dxs, g := env.g, p := env.p.map ParamScales.toG, ctx := env.ctx.toG,
    bound := env.bound, item := env.item }

namespace Generic

open ScaleAlg RuleMonad

variable {S : Type} {m : Type → Type} [ScaleAlg S] [RuleMonad S m]

def emb (x : Option Exp) : List S := (x.map ofExp).toList

/-- What of the environment reads no scale, as the `Env` the readers of `Rules/Lang.lean` take. -/
def base (env : EnvG S) : Env :=
  { op := env.op, xs := [], p := env.p.map fun _ => ⟨none, none, none⟩,
    ctx := { assumptions := env.ctx.assumptions, channel := env.ctx.channel, deviationAxis := env.ctx.deviationAxis },
    item := env.item }

/-- `rules.across_effective_count`'s read, capped by the shared lookup's collision floor. -/
def acrossEffectiveCount (op : OpInfo) (a : Assumptions) (keys : Exp) : m S := do
  let eff ← effectiveCount (ofExp keys) a.valueIndependence
  match op.meanCollision with
  | none => pure eff
  | some pi => lift (ScaleAlg.min eff (ofExp pi.neg))

/-- `Env.var`. -/
def var (env : EnvG S) : Var → m (List S)
  | .sigma => do return (← need env.p "op.param").sigma.toList
  | .mu => do return (← need env.p "op.param").mu.toList
  | .grown => do return (← need env.p "op.param").grown.toList
  | .grad => do return [← need env.g "grad"]
  | .factor => do return [← need env.ctx.factor "factor"]
  | .paramFanIn => pure [ofExp env.op.paramFanIn]
  | .paramFanOut => pure [ofExp env.op.paramFanOut]
  | .outputSize => pure [ofExp env.op.outputSize]
  | .inputSize => do return [ofExp (← nth env.op.inputSizes 0 "inputs[0]")]
  | .overSize => do return [ofExp (← need env.op.over "attrs[over]")]
  | .blockSize => do return [ofExp (← need env.op.block "attrs[block].size")]
  | .kernelSize => do return [ofExp (← need env.op.kernel "attrs[kernel]")]
  | .routedOutput => pure (emb env.op.routedOutput)
  | .supportOverSize => pure (emb env.op.supportOver)
  | .group => pure (emb env.op.group)
  | .activeMembers => match env.op.routedGroup with
    | 0 => pure (emb env.op.group)
    | 1 => pure (emb env.op.support)
    | _ => throw "invalid grouped routing"
  | .rank => do match ← reader (rankOf env.op env.ctx.assumptions) with
    | some (.cap R) => return [ofExp R]
    | some (.exact _) => throw "an exact update rank outside updateGains"
    | none => return []
  | .share => pure (emb (shareOf env.op env.ctx.assumptions))
  | .broadcastMean => do return emb (← reader (broadcastMeanOf env.op env.ctx.assumptions))
  | .acrossOverlap => pure (emb (acrossOverlapOf env.op env.ctx.assumptions))
  | .acrossEffectiveCount => do
    return [← acrossEffectiveCount env.op env.ctx.assumptions (← need env.op.keys "attrs[keys]")]
  | .dominantInputSize => do return [ofExp (← reader (dominantInputSize env.op))]
  | .stackDepth => pure (emb env.op.stackDepth)
  | .rowsSize => do return [ofExp (← need env.op.rows "attrs[rows].size")]
  | .copyAxisSize => do return [ofExp (← need env.op.copyAxisSize "attrs[copy_axis].size")]
  | .targetsSize => pure [ofExp (env.op.targets.getD Exp.one)]
  | .readShare => pure (emb env.op.readShare)
  | .coherentSize => pure [ofExp (coherentSizeOf env.op env.ctx.assumptions)]
  | .hiddenDiagonal => pure (emb env.op.hiddenDiagonal)

/-- `Env.copyDeviation`. -/
def copyDeviation (env : EnvG S) (input : Nat) (axis : String) : m (Option (List S)) := do
  if axis != "copy_axis" then
    throw s!"deviation along attrs[{axis}]: the protocol carries attrs[copy_axis] only"
  if env.op.copyAxis.isEmpty then throw "attrs[copy_axis]"
  return (← nth env.ctx.deviations input "the input's copy deviation").map Option.toList

def currentItem (env : EnvG S) : m Nat := need env.item "an item read outside an each"

/-- `Env.itemRead`. -/
def itemRead (env : EnvG S) (i : Nat) : ItemRead → m (List S)
  | .input => do return [← nth env.xs i "xs[i]"]
  | .change => do return (← nth env.dxs i "dxs[i]").toList
  | .size => do return [ofExp (← nth env.op.inputSizes i "inputs[i].size")]
  | .featureSize => do return emb (← nth env.op.inFeatures i "inputs[i].dims[-1].size")

/-- `Env.flag`; `factorUnknown`: the factor is no monomial (`vocabulary.FLAGS`). -/
def flag (env : EnvG S) : Flag → Bool
  | .factorUnknown => (env.ctx.factor.map (!isMono ·)).getD false
  | f => (base env).flag f

/-- `Env.atExact`. -/
def atExact (env : EnvG S) : EnvG S :=
  match env.ctx.exact, env.xs with
  | some e, _ :: rest => { env with xs := e :: rest }
  | _, _ => env

/-- `combinations`. -/
def combinations : List (String × List S) → List (List (String × S))
  | [] => [[]]
  | (_, []) :: rest => combinations rest
  | (name, ts) :: rest => ts.flatMap fun t => (combinations rest).map ((name, t) :: ·)

/-- `claimTerms`. -/
def claimTerms (c : Claim) (args : List (String × List S)) (isPresent : Bool) : m (List S) :=
  (combinations args).foldlM (init := []) fun acc env => do
    let ts ← if isPresent then present c (env.map fun (n, v) => (n, some v)) else exponent c env
    return acc ++ ts

/-- `presentEach`: each claim term read as a single-term claim (`rules._present_terms`). -/
def presentEach (c : Claim) (inputs : List (String × Option S)) : Nat → List (List (String × Rat)) →
    m (List (Nat × List S))
  | _, [] => pure []
  | i, t :: ts => do
    let v ← presentTerms c [(i, t)] inputs
    return (i, v) :: (← presentEach c inputs (i + 1) ts)

/-- `claimComponents`. -/
def claimComponents (c : Claim) (args : List (String × List S)) : m (List (Nat × List S)) :=
  (combinations args).foldlM (init := []) fun acc env => do
    return acc ++ (← presentEach c (env.map fun (n, v) => (n, some v)) 0 c.terms)

/-- `route`. -/
def route (to : Option String) (terms : List S) : m (List S) :=
  match to with
  | none => pure terms
  | some c => do emitAll c terms; return []

/-- `actOn`. -/
def actOn (channel : String) (init grown : List Nat) (decorrelates : Bool) (components : List (Nat × List S)) :
    m (List S) := do
  let (toInit, toGrown) := actingRoutes channel decorrelates
  components.foldlM (init := []) fun out (i, ts) => do
    return out ++ (← route (if init.contains i then toInit else if grown.contains i then toGrown else none) ts)

/-- `OnTestedInput`'s `tied`: a tied parameter's update read as its own copy deviation. -/
def tiedUse (env : EnvG S) : Bool := env.ctx.channel == "deviation" && env.ctx.tied

mutual
/-- `rulelang.evaluate`: the terms of an expression (their max is its value). -/
def evalG (env : EnvG S) : RExpr → m (List S)
  | .input i => do return [← nth env.xs i "xs[i]"]
  | .change i => do return (← nth env.dxs i "dxs[i]").toList
  | .var v => var env v
  | .item r none => do itemRead env (← currentItem env) r
  | .item r (some name) => match env.op.slots.findIdx? (· == name) with
    | some i => itemRead env i r
    | none => pure []
  | .each first body => do
    let inputs := env.op.inputSizes.length
    (List.range' first (inputs - first)).foldlM (init := []) fun acc i => do
      return acc ++ (← evalG { env with item := some i } body)
  | .attr a => pure (((base env).attr a).map ofExp)
  | .unit => pure [one]
  | .none => pure []
  | .sum a b => used (!·.isEmpty) do
    let xs ← evalG env a
    let ys ← evalG env b
    return xs.flatMap fun x => ys.map (add x)
  | .sub a b => used (!·.isEmpty) do
    let xs ← evalG env a
    let y ← oneTerm (← evalG env b)
    return xs.map (sub · y)
  | .scale c name term e => do
    let ts ← evalG env e
    let k ← match term with
      | Option.none => value c name
      | some i => coef c i name
    if k < 0 && ts.length > 1 then throw s!"a negative scale of {ts.length} terms"
    return ts.map (smul k)
  | .times e r => do
    let ts ← evalG env e
    let k ← need (parseRat (← reader ((base env).str r))) "a rational multiplier"
    if k ≤ 0 then throw s!"times by {k}: a positive fraction"
    return ts.map (smul k)
  | .cat a b => do
    let xs ← evalG env a
    let ys ← evalG env b
    return xs ++ ys
  | .maxOf e => do return (← lift (maxList (← evalG env e))).toList
  | .prune e => do prune (← evalG env e)
  | .effectiveCount size how => do
    return [← effectiveCount (← oneTerm (← evalG env size)) (← reader ((base env).str how))]
  | .saturate a b => do
    let x ← oneTerm (← evalG (atExact env) a)
    let y ← oneTerm (← evalG env b)
    return [← lift (saturate x y)]
  | .orElse a b => do
    let xs ← evalG env a
    if xs.isEmpty then evalG env b else pure xs
  | .claim c args isPresent => do claimTerms c (← evalArgsG env args) isPresent
  | .term e i count => do
    let ts ← evalG env e
    if let some n := count then
      if ts.length != n then throw s!"term {i}: {ts.length} terms, expected {n}"
    return [← nth ts i s!"term {i}"]
  | .ite c a b => do if (← holdsG env c) then evalG env a else evalG env b
  | .case s cases => do evalCaseG env (← reader ((base env).str s)) cases
  | .need e what => do
    let ts ← evalG env e
    if ts.isEmpty then throw s!"missing {what}"
    return ts
  | .letE name value body => letScope do
    let v ← letValue name (evalG env value)
    evalG { env with bound := (name, v) :: env.bound } body
  | .ref name => do
    refHeld name
    need ((env.bound.find? (·.1 == name)).map (·.2)) s!"bound {name}"
  | .require e bound => effect do
    let ts ← requiring (evalG env e)
    if !ts.isEmpty then requireAll (← oneTerm (← evalG env bound)) ts
    return []
  | .fail what => throw what
  | .regime operand gain saturates _ => effect do
    let x ← oneTerm (← evalG env operand)
    let g ← oneTerm (← evalG env gain)
    if saturates then RuleMonad.requireLe (add x g) one
    return []
  | .emit channel e => effect do emitAll channel (← evalG env e); return []
  | .deviation input axis otherwise => do
    match ← copyDeviation env input axis with
    | some seen => return seen
    | Option.none => evalG env otherwise
  | .acting parts init grown decorrelates => effect do
    actOn env.ctx.channel init grown decorrelates (← evalPartsG env 0 parts)
  | .actingClaim c args init grown decorrelates => effect do
    actOn env.ctx.channel init grown decorrelates (← claimComponents c (← evalArgsG env args))
  | .seq eff next => do
    let _ ← evalG env eff
    evalG env next
  | .updateGains fi fo how positions rank part => do
    let fi ← oneTerm (← evalG env fi)
    let fo ← oneTerm (← evalG env fo)
    let how ← reader ((base env).str how)
    let positions ← oneTerm (← evalG env positions)
    let rank ← if rank.readsRank then do pure ((← reader (rankOf env.op env.ctx.assumptions)).map Rank.of)
      else do pure ((← optTerm (← evalG env rank)).map Rank.cap)
    updateGainsPart fi fo how positions rank part
  | .sumGains size how => do sumGains (← oneTerm (← evalG env size)) (← reader ((base env).str how))
  | .propagationGain fi fo share part => do
    let fi ← oneTerm (← evalG env fi)
    let fo ← oneTerm (← evalG env fo)
    let share ← optTerm (← evalG env share)
    propagationGainPart fi fo share part
  | .under stated initOnly over e => do
    if !(initOnly && env.ctx.assumptions.gradientScale == "training") then
      readUnder do return (stated, ← evalOptG env over)
    evalG env e
  | .onTested (.updateGains fi fo how positions rank part) routed .none _ => do
    let fi ← oneTerm (← evalG env fi)
    let fo ← oneTerm (← evalG env fo)
    let how ← reader ((base env).str how)
    let positions ← oneTerm (← evalG env positions)
    let rank ← if rank.readsRank then do pure ((← reader (rankOf env.op env.ctx.assumptions)).map Rank.of)
      else do pure ((← optTerm (← evalG env rank)).map Rank.cap)
    readUnder do
      return (testedUseStated how positions fi (← holdsOptG env routed) (tiedUse env), Option.none)
    updateGainsPart fi fo how positions rank part
  | .onTested _ _ .none _ => throw "OnTestedInput over a reading that is no UpdateGains, and no fan_in"
  | .onTested e routed (.some fanIn) positions => do
    readUnder do
      let fanIn ← oneTerm (← evalG env fanIn)
      let positions ← match ← evalOptG env positions with
        | some p => pure p
        | Option.none => pure one
      let routed ← holdsOptG env routed
      let how ← reader (structureOf env.op env.ctx.assumptions)
      return (testedUseStated how positions fanIn routed (tiedUse env), Option.none)
    evalG env e

/-- An optional single term (`Under.over`, `OnTestedInput.positions`). -/
def evalOptG (env : EnvG S) : ROpt → m (Option S)
  | .none => pure Option.none
  | .some e => do return some (← oneTerm (← evalG env e))

def holdsOptG (env : EnvG S) : RCondOpt → m Bool
  | .none => pure false
  | .some c => holdsG env c

def evalArgsG (env : EnvG S) : RArgs → m (List (String × List S))
  | .nil => pure []
  | .cons name e rest => do
    let ts ← evalG env e
    return (name, ts) :: (← evalArgsG env rest)

def evalPartsG (env : EnvG S) (i : Nat) : RParts → m (List (Nat × List S))
  | .nil => pure []
  | .cons e rest => do
    let ts ← evalG env e
    return (i, ts) :: (← evalPartsG env (i + 1) rest)

def evalCaseG (env : EnvG S) (v : String) : RCases → m (List S)
  | .nil => throw s!"no rule for '{v}'"
  | .cons values e rest => if values.contains v then evalG env e else evalCaseG env v rest

def holdsG (env : EnvG S) : RCond → m Bool
  | .absent e => do return (← evalG env e).isEmpty
  | .flag f => pure (flag env f)
  | .strIn s values => do return values.contains (← reader ((base env).str s))
  | .deviatingAlong axis => reader ((base env).deviatingAlong axis)
  | .onCopies input axis => do return (← copyDeviation env input axis).isSome
  | .fixedSums input axis => reader ((base env).fixedSums input axis)
  | .le a b => do
    let x ← oneTerm (← evalG env a)
    let y ← oneTerm (← evalG env b)
    lift (le x y)
  | .not c => do return !(← holdsG env c)
  | .and a b => do if (← holdsG env a) then holdsG env b else pure false
  | .or a b => do if (← holdsG env a) then pure true else holdsG env b
end

end Generic

namespace RRuleSet

open Generic RuleMonad

variable {S : Type} {m : Type → Type} [ScaleAlg S] [RuleMonad S m]

def runForward (rs : RRuleSet) (op : OpInfo) (xs : List S) (p : Option (ParamScalesG S)) (ctx : CtxG S) :
    m (List S) :=
  evalG { op, xs, p, ctx } rs.forward

def runDelta (rs : RRuleSet) (op : OpInfo) (xs : List S) (dxs : List (Option S)) (p : Option (ParamScalesG S))
    (ctx : CtxG S) : m (List S) :=
  evalG { op, xs, dxs, p, ctx } rs.delta

/-- Input `index`'s gradient: the max of `e`'s terms, read under `gradient_of(index)`. -/
def gradient (op : OpInfo) (xs : List S) (g : S) (p : Option (ParamScalesG S)) (factor : Option S)
    (a : Assumptions) (item : Option Nat) (index : Nat) (e : RExpr) : m (Option S) :=
  gradientOf index do
    lift (ScaleAlg.maxList (← evalG { op, xs, g := some g, p, ctx := { assumptions := a, factor }, item } e))

/-- The gradients of the inputs from `index` on, one expression each. -/
def gradients (op : OpInfo) (xs : List S) (g : S) (p : Option (ParamScalesG S)) (factor : Option S)
    (a : Assumptions) : Nat → List RExpr → m (List (Option S))
  | _, [] => pure []
  | index, e :: es => do
    let first ← gradient op xs g p factor a Option.none index e
    return first :: (← gradients op xs g p factor a (index + 1) es)

def runBackward (rs : RRuleSet) (op : OpInfo) (xs : List S) (g : S) (p : Option (ParamScalesG S))
    (factor : Option S) (a : Assumptions) : m (List (Option S)) :=
  match rs.backward with
  | .each e => (List.range op.inputSizes.length).mapM fun i => gradient op xs g p factor a (some i) i e
  | .inputs es => gradients op xs g p factor a 0 es

def runParamActivation (rs : RRuleSet) (op : OpInfo) (xs : List S) (a : Assumptions) (factor : S) : m S := do
  let e ← Generic.need rs.paramActivation "a parameter rule"
  Generic.oneTerm (← evalG { op, xs, p := Option.none, ctx := { assumptions := a, factor := some factor } } e)

end RRuleSet

end TensorEngine.Rules
