/- The rule language with the reads `Rules/Lang.lean`'s `Expr` leaves out: `rulelang.Under` and
   `rulelang.OnTestedInput`, with the fields only they read. `erase` drops them, giving the `Expr` `eval` runs.
   Lean core only. -/
import TensorEngine.Rules.Lang

namespace TensorEngine.Rules

mutual
/-- `rulelang.Expr` (`Expr`'s constructors, and the two reads). -/
inductive RExpr
  | input (i : Nat)
  | change (i : Nat)
  | var (v : Var)
  | item (r : ItemRead) (slot : Option String)
  | each (first : Nat) (body : RExpr)
  | attr (a : Attr)
  | unit
  | none
  | sum (a b : RExpr)
  | sub (a b : RExpr)
  | scale (c : Claim) (name : String) (term : Option Nat) (e : RExpr)
  | times (e : RExpr) (r : Str)
  | cat (a b : RExpr)
  | maxOf (e : RExpr)
  | prune (e : RExpr)
  | effectiveCount (size : RExpr) (how : Str)
  | saturate (a b : RExpr)
  | orElse (a b : RExpr)
  | claim (c : Claim) (args : RArgs) (present : Bool)
  | term (e : RExpr) (i : Nat) (count : Option Nat)
  | ite (c : RCond) (a b : RExpr)
  | case (s : Str) (cases : RCases)
  | need (e : RExpr) (what : String)
  | letE (name : String) (value body : RExpr)
  | ref (name : String)
  | require (e bound : RExpr)
  | fail (what : String)
  | regime (operand gain : RExpr) (saturates : Bool) (what : String)
  | emit (channel : String) (e : RExpr)
  | deviation (input : Nat) (axis : String) (otherwise : RExpr)
  | acting (parts : RParts) (init grown : List Nat) (decorrelates : Bool)
  | actingClaim (c : Claim) (args : RArgs) (init grown : List Nat) (decorrelates : Bool)
  | seq (effect next : RExpr)
  | updateGains (fanIn fanOut : RExpr) (how : Str) (positions rank : RExpr) (part : String)
  | sumGains (size : RExpr) (how : Str)
  | propagationGain (fanIn fanOut share : RExpr) (part : String)
  -- `rulelang.Under`: `e`, resting on the regimes `stated` about a sum over `over` (`initOnly`: at init only)
  | under (stated : List String) (initOnly : Bool) (over : ROpt) (e : RExpr)
  -- `rulelang.OnTestedInput` given `fanIn`: `e` acting on its tested input over `fanIn` (`positions`: default 1),
  -- `routed` where its positions are a routed member's
  | onTested (e : RExpr) (routed : RCondOpt) (fanIn : RExpr) (positions : ROpt)
  -- `rulelang.OnTestedInput` of an `UpdateGains`, whose arguments it reads
  | onTestedGains (fanIn fanOut : RExpr) (how : Str) (positions rank : RExpr) (part : String) (routed : RCondOpt)

inductive ROpt
  | none
  | some (e : RExpr)

inductive RCondOpt
  | none
  | some (c : RCond)

inductive RArgs
  | nil
  | cons (name : String) (e : RExpr) (rest : RArgs)

inductive RParts
  | nil
  | cons (e : RExpr) (rest : RParts)

inductive RCases
  | nil
  | cons (values : List String) (e : RExpr) (rest : RCases)

inductive RCond
  | absent (e : RExpr)
  | flag (f : Flag)
  | strIn (s : Str) (values : List String)
  | deviatingAlong (axis : String)
  | onCopies (input : Nat) (axis : String)
  | fixedSums (input : Nat) (axis : String)
  | le (a b : RExpr)
  | not (c : RCond)
  | and (a b : RCond)
  | or (a b : RCond)
end

mutual
/-- The `Expr` the Lean rule model runs: the reads dropped (as `rulelang.lean` emits `Rules/Gen.lean`). -/
def RExpr.erase : RExpr → Expr
  | .input i => .input i
  | .change i => .change i
  | .var v => .var v
  | .item r slot => .item r slot
  | .each first body => .each first body.erase
  | .attr a => .attr a
  | .unit => .unit
  | .none => .none
  | .sum a b => .sum a.erase b.erase
  | .sub a b => .sub a.erase b.erase
  | .scale c name term e => .scale c name term e.erase
  | .times e r => .times e.erase r
  | .cat a b => .cat a.erase b.erase
  | .maxOf e => .maxOf e.erase
  | .prune e => .prune e.erase
  | .effectiveCount size how => .effectiveCount size.erase how
  | .saturate a b => .saturate a.erase b.erase
  | .orElse a b => .orElse a.erase b.erase
  | .claim c args present => .claim c args.erase present
  | .term e i count => .term e.erase i count
  | .ite c a b => .ite c.erase a.erase b.erase
  | .case s cases => .case s cases.erase
  | .need e what => .need e.erase what
  | .letE name value body => .letE name value.erase body.erase
  | .ref name => .ref name
  | .require e bound => .require e.erase bound.erase
  | .fail what => .fail what
  | .regime operand gain saturates what => .regime operand.erase gain.erase saturates what
  | .emit channel e => .emit channel e.erase
  | .deviation input axis otherwise => .deviation input axis otherwise.erase
  | .acting parts init grown decorrelates => .acting parts.erase init grown decorrelates
  | .actingClaim c args init grown decorrelates => .actingClaim c args.erase init grown decorrelates
  | .seq effect next => .seq effect.erase next.erase
  | .updateGains fi fo how positions rank part => .updateGains fi.erase fo.erase how positions.erase rank.erase part
  | .sumGains size how => .sumGains size.erase how
  | .propagationGain fi fo share part => .propagationGain fi.erase fo.erase share.erase part
  | .under _ _ _ e => e.erase
  | .onTested e _ _ _ => e.erase
  | .onTestedGains fi fo how positions rank part _ =>
    .updateGains fi.erase fo.erase how positions.erase rank.erase part

def RArgs.erase : RArgs → Args
  | .nil => .nil
  | .cons name e rest => .cons name e.erase rest.erase

def RParts.erase : RParts → Parts
  | .nil => .nil
  | .cons e rest => .cons e.erase rest.erase

def RCases.erase : RCases → Cases
  | .nil => .nil
  | .cons values e rest => .cons values e.erase rest.erase

def RCond.erase : RCond → Cond
  | .absent e => .absent e.erase
  | .flag f => .flag f
  | .strIn s values => .strIn s values
  | .deviatingAlong axis => .deviatingAlong axis
  | .onCopies input axis => .onCopies input axis
  | .fixedSums input axis => .fixedSums input axis
  | .le a b => .le a.erase b.erase
  | .not c => .not c.erase
  | .and a b => .and a.erase b.erase
  | .or a b => .or a.erase b.erase
end

/-- `Expr.readsRank` of what `eval` runs. -/
def RExpr.readsRank (e : RExpr) : Bool := e.erase.readsRank

/-- `Backward` over `RExpr`. -/
inductive RBackward
  | inputs (es : List RExpr)
  | each (e : RExpr)

def RBackward.erase : RBackward → Backward
  | .inputs es => .inputs (es.map RExpr.erase)
  | .each e => .each e.erase

/-- `rulelang.RuleSet`, its reads kept. -/
structure RRuleSet where
  forward : RExpr
  delta : RExpr
  backward : RBackward
  paramActivation : Option RExpr := none

def RRuleSet.erase (rs : RRuleSet) : RuleSet where
  forward := rs.forward.erase
  delta := rs.delta.erase
  backward := rs.backward.erase
  paramActivation := rs.paramActivation.map RExpr.erase

end TensorEngine.Rules
