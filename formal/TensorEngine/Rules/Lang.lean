/- The rule language's semantics: the Lean counterpart of `tensor_engine/rulelang` (its evaluator `evaluate`).

   A primitive's rules are written once, as data, in `tensor_engine/primitives` (`Primitive.rule_set`); the generator
   (`python -m tensor_engine.rulelang --write`) emits them into `Rules/Gen.lean` as `RuleSet` values, and `eval` below
   runs them. A value is the list of terms whose max is the scale: `sum` adds every pair of terms (first operand
   outermost), `cat` concatenates, and an absent quantity is the empty list. Effects (`require`, `emit`, `acting`'s
   routing) go through `RuleM` in evaluation order. Only `Mono` evaluation is modelled (the solver's symbolic pass is not:
   a factor that is one of its unknowns, `factorUnknown`, is never true here). `saturate` reads its operand at xs[0] =
   `ctx.exact` (every Mono caller passes the exact input scale). A rule's own refusal (`fail`, a `case` with no
   alternative: Python's `DerivationError`) throws `refused: ...`. `Regime.divisor` and `Regime.desideratum` are
   Python-only (they mark a regime read as a division and as a nondegeneracy desideratum, not an exponent).
   The vocabulary (`Var`, `Attr`, `StrVar`, `Flag`) reads `OpInfo`, `ParamScales`, `Ctx` and `Assumptions` as the
   Python resolvers (`rulelang.VARS`, ...) read the op; `tests/test_rulelang.py` checks the two lists agree.
   Lean core only (linked into the `rulecheck` executable). -/
import TensorEngine.Rules.Read

namespace TensorEngine.Rules

/-- `rulelang.VARS`: monomial quantities of the op, its parameter, context and assumptions (absent: no terms). -/
inductive Var
  | sigma | mu | grown | grad | factor | paramFanIn | paramFanOut | outputSize | inputSize | overSize | kernelSize
  | routedOutput | supportOverSize | group | activeMembers | rank | share | broadcastMean | dominantInputSize
  | stackDepth | blockSize | rowsSize | copyAxisSize | targetsSize | readShare | acrossOverlap | acrossEffectiveCount
  | coherentSize
  | hiddenDiagonal

/-- `rulelang.ATTRS`: monomial attributes of the op (absent if not set). -/
inductive Attr
  | positions | actionPositions | backwardActionPositions | depth | support | keys | queries | size | top | memory
  | defect

/-- `rulelang.STRS`: string quantities. -/
inductive StrVar
  | structure | depthHow | gradientScale | gradientCoherence | activationAlignment | valueIndependence | channel | fn | normKind
  | per | slot | routeMarginExponent | chartMode | chartValue | chartSlope | chartValueOuter | chartSlopeOuter | moment

/-- `rulelang.FLAGS`: boolean quantities. -/
inductive Flag
  | hasParam | zeroGain | factorUnknown | initCoherent | depthTied | selects | transpose | normalized | normalize
  | nearIdentity
  | erase | batched | copyCommon | insertsConstant | ownsParam | sameInputs | coherentAverage | privateInput
  | memberValues | heldSelection | selectsAll | subgaussianInput | coherentMembers | nonpositiveInput | floorBound
  | selectsEntries

/-- `rulelang.ITEMS`: what an `item` reads of an input. -/
inductive ItemRead
  | input | change | size | featureSize | broadcastCopies

inductive Str
  | var (v : StrVar)
  | lit (s : String)

mutual
/-- `rulelang.Expr`; n-ary Python nodes are emitted as left-nested binary ones (`Sum(a, b, c)` is
    `sum (sum a b) c`, `Cat()` is `none`), except an `Acting`'s `Cat`, whose part indices it names (`Parts`). -/
inductive Expr
  | input (i : Nat)
  | change (i : Nat)
  | var (v : Var)
  | item (r : ItemRead) (slot : Option String)   -- of the input the op names `slot`, or the one an `each` is at
  | each (first : Nat) (body : Expr)     -- `body` at every input from `first` on, their terms concatenated
  | attr (a : Attr)
  | unit
  | none
  | sum (a b : Expr)
  | sub (a b : Expr)
  | scale (c : Claim) (name : String) (term : Option Nat) (e : Expr)   -- e's terms times a claim's named constant, or
                                                                       -- the coefficient of an input in a term
  | times (e : Expr) (r : Str)                    -- e's terms times the positive rational `r` reads
  | cat (a b : Expr)
  | maxOf (e : Expr)
  | prune (e : Expr)
  | effectiveCount (size : Expr) (how : Str)
  | saturate (a b : Expr)
  | orElse (a b : Expr)
  | claim (c : Claim) (args : Args) (present : Bool)
  | term (e : Expr) (i : Nat) (count : Option Nat)
  | ite (c : Cond) (a b : Expr)
  | case (s : Str) (cases : Cases)
  | need (e : Expr) (what : String)
  | letE (name : String) (value body : Expr)
  | ref (name : String)
  | require (e bound : Expr)                      -- `require_le(t, bound)` for every term t of e (bound: one term)
  | fail (what : String)
  | regime (operand gain : Expr) (saturates : Bool) (what : String)
  | emit (channel : String) (e : Expr)
  | deviation (input : Nat) (axis : String) (otherwise : Expr)   -- the context's copy deviation, else `otherwise`
  -- `rulelang.Acting` over a `Cat`'s parts or a present claim's terms: the components listed in `init` / `grown` are
  -- a parameter map's init / grown parts acting on an input change, routed by `actingRoutes`
  | acting (parts : Parts) (init grown : List Nat) (decorrelates : Bool)
  | actingClaim (c : Claim) (args : Args) (init grown : List Nat) (decorrelates : Bool)
  | seq (effect next : Expr)
  | updateGains (fanIn fanOut : Expr) (how : Str) (positions rank : Expr) (part : String)
  | sumGains (size : Expr) (how : Str)
  | propagationGain (fanIn fanOut share : Expr) (part : String)
  -- `rulelang.Under`: `e`, read resting on the named premises about a sum over `over` (`.none`: no count); `initOnly`:
  -- at init only. The premises are no exponent: `Core/Attained.lean`'s `helperClaims` reads them for the checker
  | under (premises : List String) (over : Expr) (initOnly : Bool) (e : Expr)
  -- `rulelang.OnTestedInput`: `e`, an update of structure `how` acting on its tested input over `fanIn` (`positions`),
  -- resting on what `rules.tested_use_stated` names (`Core.Linear.testedUsePremises`; `routed`: a routed member's positions)
  | testedUse (how : Str) (fanIn positions : Expr) (routed : Cond) (e : Expr)

/-- A claim's named arguments, in order. -/
inductive Args
  | nil
  | cons (name : String) (e : Expr) (rest : Args)

/-- The parts of an `acting` `Cat`, in order (their indices are the components `init` and `grown` name). -/
inductive Parts
  | nil
  | cons (e : Expr) (rest : Parts)

/-- A `case`'s alternatives: the strings each one lists and its expression. -/
inductive Cases
  | nil
  | cons (values : List String) (e : Expr) (rest : Cases)

inductive Cond
  | absent (e : Expr)
  | flag (f : Flag)
  | strIn (s : Str) (values : List String)
  | deviatingAlong (axis : String)                 -- the context's deviation axis is the recorded one
  | onCopies (input : Nat) (axis : String)         -- the context has the input's copy deviation
  | fixedSums (input : Nat) (axis : String)        -- the input's producer fixes its sums over the copy axis
  | le (a b : Expr)
  | not (c : Cond)
  | and (a b : Cond)
  | or (a b : Cond)
end

/-- A `RuleSet`'s backward rule: one expression per input, or the one expression every input has (`rulelang.Each` as a
    `backward`); each is read as the max of its terms. -/
inductive Backward
  | inputs (es : List Expr)
  | each (e : Expr)

/-- `rulelang.RuleSet`. -/
structure RuleSet where
  forward : Expr
  delta : Expr
  backward : Backward
  paramActivation : Option Expr := none

/-- What a rule reads (`rulelang._Env`): for backward and param_activation, `ctx` carries the assumptions and the
    `factor` argument. -/
structure Env where
  op : OpInfo
  xs : List Exp
  dxs : List (Option Exp) := []
  g : Option Exp := Option.none
  p : Option ParamScales
  ctx : Ctx
  bound : List (String × List Exp) := []
  item : Option Nat := Option.none      -- the input an `each` is at

def oneTerm (terms : List Exp) : RuleM Exp :=
  match terms with
  | [t] => pure t
  | _ => throw s!"expected one term, got {terms.length}"

def optTerm (terms : List Exp) : RuleM (Option Exp) :=
  match terms with
  | [] => pure Option.none
  | ts => some <$> oneTerm ts

def Env.var (env : Env) : Var → RuleM (List Exp)
  | .sigma => do return (← need env.p "op.param").sigma.toList
  | .mu => do return (← need env.p "op.param").mu.toList
  | .grown => do return (← need env.p "op.param").grown.toList
  | .grad => do return [← need env.g "grad"]
  | .factor => do return [← need env.ctx.factor "factor"]
  | .paramFanIn => pure [env.op.paramFanIn]
  | .paramFanOut => pure [env.op.paramFanOut]
  | .outputSize => pure [env.op.outputSize]
  | .inputSize => do return [← nth env.op.inputSizes 0 "inputs[0]"]
  | .overSize => do return [← need env.op.over "attrs[over]"]
  | .blockSize => do return [← need env.op.block "attrs[block].size"]
  | .kernelSize => do return [← need env.op.kernel "attrs[kernel]"]
  | .routedOutput => pure env.op.routedOutput.toList
  | .supportOverSize => pure env.op.supportOver.toList
  | .group => pure env.op.group.toList
  | .activeMembers => match env.op.routedGroup with
    | 0 => pure env.op.group.toList
    | 1 => pure env.op.support.toList
    | _ => throw "invalid grouped routing"
  | .rank => do match ← rankOf env.op env.ctx.assumptions with    -- a cap; an exact rank only `updateGains` reads
    | some (.cap R) => return [R]
    | some (.exact _) => throw "an exact update rank outside updateGains"
    | none => return []
  | .share => pure (shareOf env.op env.ctx.assumptions).toList
  | .broadcastMean => do return (← broadcastMeanOf env.op env.ctx.assumptions).toList
  | .acrossOverlap => pure (acrossOverlapOf env.op env.ctx.assumptions).toList
  | .acrossEffectiveCount => do
    return [← acrossEffectiveCount env.op env.ctx.assumptions (← need env.op.keys "attrs[keys]")]
  | .dominantInputSize => do return [← dominantInputSize env.op]
  | .stackDepth => pure env.op.stackDepth.toList
  | .rowsSize => do return [← need env.op.rows "attrs[rows].size"]
  | .copyAxisSize => do return [← need env.op.copyAxisSize "attrs[copy_axis].size"]
  | .targetsSize => do return [← need env.op.targets "attrs[targets]"]
  | .readShare => pure env.op.readShare.toList
  | .coherentSize => pure [coherentSizeOf env.op env.ctx.assumptions]
  | .hiddenDiagonal => pure env.op.hiddenDiagonal.toList

/-- `Context.deviation(inputs[input], attrs[axis])` as the protocol carries it (`Rules/Query.lean`): the context's
    copy deviation of each input along the op's recorded `copy_axis` (`OpInfo.copyAxis`) in every channel; `none`
    absent, `some []` exact copies. Another attribute is not carried, and an op without a copy axis has none: errors. -/
def Env.copyDeviation (env : Env) (input : Nat) (axis : String) : RuleM (Option (List Exp)) := do
  if axis != "copy_axis" then
    throw s!"deviation along attrs[{axis}]: the protocol carries attrs[copy_axis] only"
  if env.op.copyAxis.isEmpty then throw "attrs[copy_axis]"
  return (← nth env.ctx.deviations input "the input's copy deviation").map Option.toList

/-- `FixedSums`: input `input`'s producer fixes its sums over the recorded `copy_axis` (`OpInfo.fixedSums`); false for
    an op without a copy axis. -/
def Env.fixedSums (env : Env) (input : Nat) (axis : String) : RuleM Bool := do
  if axis != "copy_axis" then
    throw s!"fixed sums along attrs[{axis}]: the protocol carries attrs[copy_axis] only"
  if env.op.copyAxis.isEmpty then return false
  nth env.op.fixedSums input "the input's fixed sums"

/-- `DeviatingAlong`: the context's deviation axis (`Ctx.deviationAxis`, the channel `deviation`'s) is the op's recorded
    `copy_axis` (`attrs[axis]`, as `copyDeviation`). -/
def Env.deviatingAlong (env : Env) (axis : String) : RuleM Bool := do
  if axis != "copy_axis" then throw s!"attrs[{axis}] is not carried by the protocol (only attrs[copy_axis])"
  if env.op.copyAxis.isEmpty then throw "attrs[copy_axis]"
  return env.ctx.deviationAxis == env.op.copyAxis

def Env.currentItem (env : Env) : RuleM Nat := need env.item "an item read outside an each"

/-- `rulelang.ITEMS`: what input `i` reads as. -/
def Env.itemRead (env : Env) (i : Nat) : ItemRead → RuleM (List Exp)
  | .input => do return [← nth env.xs i "xs[i]"]
  | .change => do return (← nth env.dxs i "dxs[i]").toList
  | .size => do return [← nth env.op.inputSizes i "inputs[i].size"]
  | .featureSize => do return (← nth env.op.inFeatures i "inputs[i].dims[-1].size").toList
  | .broadcastCopies => do
    if env.op.broadcastUnbound then throw "a bound extent for the peer broadcast"
    return (env.op.broadcastCopies[i]?).join.toList

def Env.attr (env : Env) : Attr → List Exp
  | .positions => env.op.positions.toList
  | .actionPositions => env.op.actionPositions.toList
  | .backwardActionPositions => env.op.backwardActionPositions.toList
  | .depth => env.op.depth.toList
  | .support => env.op.support.toList
  | .keys => env.op.keys.toList
  | .queries => env.op.queries.toList
  | .size => env.op.size.toList
  | .top => env.op.top.toList
  | .memory => env.op.memory.toList
  | .defect => env.op.defect.toList

def Env.str (env : Env) : Str → RuleM String
  | .lit s => pure s
  | .var .structure => structureOf env.op env.ctx.assumptions
  | .var .depthHow => pure (opDepthCoherencePolicy env.op env.ctx.assumptions env.ctx.channel)
  | .var .gradientScale => pure env.ctx.assumptions.gradientScale
  | .var .gradientCoherence => pure (if env.ctx.assumptions.gradientScale == "training" then "aligned" else "independent")
  | .var .channel => pure env.ctx.channel
  | .var .fn => pure env.op.fn
  | .var .normKind => pure env.op.normKind
  | .var .activationAlignment => pure env.ctx.assumptions.activationAlignment
  | .var .valueIndependence => pure env.ctx.assumptions.valueIndependence
  | .var .per => pure env.op.per
  | .var .slot => do need (env.op.slots[← env.currentItem]?) "slot"
  | .var .chartMode => pure env.op.chartMode
  | .var .chartValue => pure env.op.chartValue
  | .var .chartSlope => pure env.op.chartSlope
  | .var .chartValueOuter => pure env.op.chartValueOuter
  | .var .chartSlopeOuter => pure env.op.chartSlopeOuter
  | .var .routeMarginExponent => pure env.ctx.assumptions.routeMarginExponent
  | .var .moment => pure env.ctx.moment

def Env.flag (env : Env) : Flag → Bool
  | .hasParam => env.p.isSome
  | .zeroGain => env.op.zeroGain
  | .factorUnknown => false    -- true only for an LP variable, which the Mono model never has
  | .initCoherent => initCoherent env.op env.ctx.assumptions
  | .depthTied => env.ctx.assumptions.depthTied.contains env.op.outputName
  | .selects => env.op.selects
  | .transpose => env.op.transpose
  | .normalized => env.op.normalized
  | .normalize => env.op.normalize
  | .erase => env.op.erase
  | .batched => env.op.batched
  | .copyCommon => copyCommonAt env.ctx.assumptions env.op.outputName
  | .insertsConstant => env.op.insertsConstant
  | .ownsParam => env.op.paramName.isSome
  | .sameInputs => env.op.sameInputs
  | .coherentAverage => averageCoherence env.op env.ctx.assumptions "independent" == "aligned"
  | .privateInput => env.op.privateInput
  | .memberValues => env.op.memberValues
  | .heldSelection => env.ctx.assumptions.heldSelection
  | .selectsAll => env.op.selectsAll
  | .subgaussianInput => env.op.subgaussianInput
  | .coherentMembers => env.op.coherentMembers
  | .nonpositiveInput => env.op.nonpositiveInput
  | .nearIdentity => env.op.nearIdentity
  | .floorBound => env.op.floorBound
  | .selectsEntries => env.op.selectsEntries

/-- Every combination of one term per argument (first argument outermost); arguments without terms are left out. -/
def combinations : List (String × List Exp) → List (List (String × Exp))
  | [] => [[]]
  | (_, []) :: rest => combinations rest
  | (name, ts) :: rest => ts.flatMap fun t => (combinations rest).map ((name, t) :: ·)

/-- `rulelang._claim_combinations`' refusal: an argument of several terms that `c` reads negatively (term by term is
    then no max). -/
@[simp] def refuseNegated (c : Claim) : List (String × List Exp) → RuleM Unit
  | [] => pure ()
  | (name, _ :: _ :: _) :: rest =>
    if c.terms.any (·.any fun (n, k) => n == name && decide (k < 0)) then
      throw s!"claim {c.name}: argument {name} has several terms and a negative coefficient"
    else refuseNegated c rest
  | _ :: rest => refuseNegated c rest

/-- A claim's terms for every combination of its arguments' terms (`rulelang._claim`). -/
def claimTerms (c : Claim) (args : List (String × List Exp)) (present : Bool) : RuleM (List Exp) := do
  refuseNegated c args
  (combinations args).foldlM (init := []) fun acc env => do
    let ts ← if present then c.present (env.map fun (n, v) => (n, some v)) else c.exponent env
    return acc ++ ts

def requireAll (bound : Exp) : List Exp → RuleM Unit
  | [] => pure ()
  | t :: ts => do requireLe t bound; requireAll bound ts

/-- Each of `terms`' index (from `i`) and its value if its inputs are all present (`rules._present_terms`). -/
def presentEach (c : Claim) (inputs : List (String × Option Exp)) : Nat → List (List (String × Rat)) →
    RuleM (List (Nat × List Exp))
  | _, [] => pure []
  | i, t :: ts => do
    let v ← ({ c with terms := [t] } : Claim).present inputs
    return (i, v) :: (← presentEach c inputs (i + 1) ts)

/-- `semantics._components` of a present claim: for every combination of its arguments' terms (first argument
    outermost), each claim term's index and its value if its inputs are all present. -/
def claimComponents (c : Claim) (args : List (String × List Exp)) : RuleM (List (Nat × List Exp)) := do
  refuseNegated c args
  (combinations args).foldlM (init := []) fun acc env => do
    return acc ++ (← presentEach c (env.map fun (n, v) => (n, some v)) 0 c.terms)

/-- The environment `ctx.saturate` reads its operand in: the first input at its exact scale (`ctx.exact`, as the
    solver's context substitutes the exact scale of a negatively read input), where the context gives one. -/
def Env.atExact (env : Env) : Env :=
  match env.ctx.exact, env.xs with
  | some e, _ :: rest => { env with xs := e :: rest }
  | _, _ => env

/-- The parameter's rank setting itself (`rulelang.VARS["rank"]`: a cap or an `ExactRank`), which `updateGains` reads
    whole; any other rank argument is a cap. -/
def Expr.readsRank : Expr → Bool
  | .var .rank => true
  | _ => false

/-- A `regime`'s operand when it is the parameter's (`rulelang.lean.PARAM_OPERAND`; an input's is `input` or `item`). -/
def Expr.readsParam : Expr → Bool
  | .orElse (.var .sigma) (.var .grown) => true
  | _ => false

mutual
/-- `rulelang.evaluate`: the terms of an expression (their max is its value). -/
def eval (env : Env) : Expr → RuleM (List Exp)
  | .input i => do return [← nth env.xs i "xs[i]"]
  | .change i => do return (← nth env.dxs i "dxs[i]").toList
  | .var v => env.var v
  | .item r none => do env.itemRead (← env.currentItem) r
  | .item r (some name) => match env.op.slots.findIdx? (· == name) with
    | some i => env.itemRead i r
    | none => pure []
  | .each first body => do
    let inputs := env.op.inputSizes.length
    (List.range' first (inputs - first)).foldlM (init := []) fun acc i => do
      return acc ++ (← eval { env with item := some i } body)
  | .attr a => pure (env.attr a)
  | .unit => pure [Exp.one]
  | .none => pure []
  | .sum a b => do
    let xs ← eval env a
    let ys ← eval env b
    return xs.flatMap fun x => ys.map x.add
  | .sub a b => do
    let xs ← eval env a
    let y ← oneTerm (← eval env b)
    return xs.map (·.sub y)
  | .scale c name term e => do
    let ts ← eval env e
    let k ← match term with
      | Option.none => c.value name
      | some i => pure (c.coef i name)
    if k < 0 && ts.length > 1 then throw s!"a negative scale of {ts.length} terms"
    return ts.map (·.smul k)
  | .times e r => do
    let ts ← eval env e
    let k ← need (parseRat (← env.str r)) "a rational multiplier"
    if k ≤ 0 then throw s!"times by {k}: a positive fraction"
    return ts.map (·.smul k)
  | .cat a b => do
    let xs ← eval env a
    let ys ← eval env b
    return xs ++ ys
  | .maxOf e => do return (Exp.maxList (← eval env e)).toList
  | .prune e => do return prune (← eval env e)
  | .effectiveCount size how => do return [← effectiveCount (← oneTerm (← eval env size)) (← env.str how)]
  | .saturate a b => do
    let x ← oneTerm (← eval env.atExact a)
    let y ← oneTerm (← eval env b)
    return [if x.le y then x else y]
  | .orElse a b => do
    let xs ← eval env a
    if xs.isEmpty then eval env b else pure xs
  | .claim c args present => do claimTerms c (← evalArgs env args) present
  | .term e i count => do
    let ts ← eval env e
    if let some n := count then
      if ts.length != n then throw s!"term {i}: {ts.length} terms, expected {n}"
    return [← nth ts i s!"term {i}"]
  | .ite c a b => do if (← holds env c) then eval env a else eval env b
  | .case s cases => do evalCase env (← env.str s) cases
  | .need e what => do
    let ts ← eval env e
    if ts.isEmpty then throw s!"missing {what}"
    return ts
  | .letE name value body => do
    let v ← eval env value
    eval { env with bound := (name, v) :: env.bound } body
  | .ref name => need ((env.bound.find? (·.1 == name)).map (·.2)) s!"bound {name}"
  | .require e bound => do
    let ts ← eval env e
    if !ts.isEmpty then requireAll (← oneTerm (← eval env bound)) ts
    return []
  | .fail what => throw s!"refused: {what}"
  | .regime operand gain saturates _ => do
    let xs ← eval env operand
    let g ← oneTerm (← eval env gain)
    -- no init, accumulated value or live update to constrain (`semantics._eval_Regime`)
    if operand.readsParam && xs.isEmpty && (!saturates || (env.p.bind (·.mu)).isNone) then return []
    let x ← oneTerm xs
    if saturates then requireLe (x.add g) Exp.one
    return []
  | .emit channel e => do emitAll channel (← eval env e); return []
  | .deviation input axis otherwise => do
    match ← env.copyDeviation input axis with
    | some seen => return seen
    | Option.none => eval env otherwise
  | .acting parts init grown decorrelates => do actOn env.ctx.channel init grown decorrelates (← evalParts env 0 parts)
  | .actingClaim c args init grown decorrelates => do
    actOn env.ctx.channel init grown decorrelates (← claimComponents c (← evalArgs env args))
  | .seq effect next => do
    let _ ← eval env effect
    eval env next
  | .updateGains fi fo how positions rank part => do
    let fi ← oneTerm (← eval env fi)
    let fo ← oneTerm (← eval env fo)
    let how ← env.str how
    let positions ← oneTerm (← eval env positions)
    let rank ← if rank.readsRank then rankOf env.op env.ctx.assumptions
      else do pure ((← optTerm (← eval env rank)).map RankSetting.cap)
    updateGainsPart fi fo how positions rank part
  | .sumGains size how => do sumGains (← oneTerm (← eval env size)) (← env.str how)
  | .propagationGain fi fo share part => do
    let fi ← oneTerm (← eval env fi)
    let fo ← oneTerm (← eval env fo)
    let share ← optTerm (← eval env share)
    propagationGainPart fi fo share part
  | .under _ _ _ e => eval env e
  | .testedUse _ _ _ _ e => eval env e

def evalArgs (env : Env) : Args → RuleM (List (String × List Exp))
  | .nil => pure []
  | .cons name e rest => do
    let ts ← eval env e
    return (name, ts) :: (← evalArgs env rest)

/-- Each part's index (from `i`) and terms, all evaluated before any is routed (`semantics._components`). -/
def evalParts (env : Env) (i : Nat) : Parts → RuleM (List (Nat × List Exp))
  | .nil => pure []
  | .cons e rest => do
    let ts ← eval env e
    return (i, ts) :: (← evalParts env (i + 1) rest)

/-- The first alternative listing `v` (`rulelang.Case`). -/
def evalCase (env : Env) (v : String) : Cases → RuleM (List Exp)
  | .nil => throw s!"refused: no rule for '{v}'"
  | .cons values e rest => if values.contains v then eval env e else evalCase env v rest

def holds (env : Env) : Cond → RuleM Bool
  | .absent e => do return (← eval env e).isEmpty
  | .flag f => pure (env.flag f)
  | .strIn s values => do return values.contains (← env.str s)
  | .deviatingAlong axis => env.deviatingAlong axis
  | .onCopies input axis => do return (← env.copyDeviation input axis).isSome
  | .fixedSums input axis => env.fixedSums input axis
  | .le a b => do
    let x ← oneTerm (← eval env a)
    let y ← oneTerm (← eval env b)
    return x.le y
  | .not c => do return !(← holds env c)
  | .and a b => do if (← holds env a) then holds env b else pure false
  | .or a b => do if (← holds env a) then pure true else holds env b
end

namespace RuleSet

def runForward (rs : RuleSet) (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) :
    RuleM (List Exp) :=
  eval { op, xs, p, ctx } rs.forward

def runDelta (rs : RuleSet) (op : OpInfo) (xs : List Exp) (dxs : List (Option Exp)) (p : Option ParamScales)
    (ctx : Ctx) : RuleM (List Exp) :=
  eval { op, xs, dxs, p, ctx } rs.delta

def runBackward (rs : RuleSet) (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales)
    (factor : Option Exp) (a : Assumptions) : RuleM (List (Option Exp)) :=
  let read (item : Option Nat) (e : Expr) : RuleM (Option Exp) := do
    return Exp.maxList (← eval { op, xs, g := some g, p, ctx := { assumptions := a, factor }, item } e)
  match rs.backward with
  | .each e => (List.range op.inputSizes.length).mapM fun i => read (some i) e
  | .inputs es => es.mapM (read Option.none)

def runParamActivation (rs : RuleSet) (op : OpInfo) (xs : List Exp) (a : Assumptions) (factor : Exp) :
    RuleM Exp := do
  let e ← need rs.paramActivation "a parameter rule"
  oneTerm (← eval { op, xs, p := Option.none, ctx := { assumptions := a, factor := some factor } } e)

end RuleSet

end TensorEngine.Rules
