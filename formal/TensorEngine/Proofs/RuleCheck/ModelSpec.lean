/- Proof-side specifications the per-op theorems state the generated rules' results through: helpers the hand-written
   rule model had (the model runs the generated rule sets only, `Rules/Model.lean`), each shown equal to what the
   generated rule computes where it is used. Not part of the model. Lean core only. -/
import TensorEngine.Rules.Claims.MulDelta
import TensorEngine.Rules.Read

namespace TensorEngine.Rules

open Claims

/-- The single term of `sumGains` (`rulelang.aligned_gain`). -/
def alignedGain (size : Exp) (how : String) : RuleM Exp := do
  match ← sumGains size how with
  | [g] => pure g
  | ts => throw s!"aligned_gain: {ts.length} terms"

/-- The positions a linear use's weight gradient sums over (`primitives.linear`'s positions part): claims.
    ROUTED_EFFECTIVE_POSITIONS' terms written out (term 0 constant); `GenRules.eval_linearPositions` proves the
    generated rule equal to this. -/
def positionsOf (op : OpInfo) : Exp :=
  match op.actionPositions, op.support, op.supportOver with
  | some p, _, _ => p
  | none, some k, some n => Exp.one.max
      (((Exp.one.add ((op.positions.getD Exp.one).add (op.positionRatio.getD Exp.one))).add k).add (n.smul (-1)))
  | none, _, _ => (op.positions.getD Exp.one).add (op.positionRatio.getD Exp.one)

def backwardPositionsOf (op : OpInfo) : Exp := op.backwardActionPositions.getD (positionsOf op)

/-- A sum of exponents, `none` if any is absent. -/
def sumOpt (parts : List (Option Exp)) : Option Exp :=
  match parts with
  | [] => none
  | p :: ps => ps.foldl (fun acc x => match acc, x with
      | some a, some b => some (a.add b)
      | _, _ => none) p

/-- The present terms. -/
def keep (terms : List (Option Exp)) : List Exp := terms.filterMap id

/-- The change of a bilinear product, each term shifted by `gain` (claims.MUL_DELTA, as a present claim). -/
def productDelta (a da b db : Option Exp) (gain : Exp) : RuleM (List Exp) := do
  let ts ← MUL_DELTA.present [("a", a), ("da", da), ("b", b), ("db", db)]
  return ts.map (·.add gain)

/-- The change of a normalised average (`rulelang.averaged_product_delta`): the weights' changes `dws` on the values
    and on their change with the alignment gain, the weights `w` on the values' change with `valueChangeGains`
    (claims.MUL_DELTA). -/
def averagedProductDelta (w : Exp) (dws : List (Option Exp)) (v : Exp) (dv : Option Exp) (size : Exp)
    (a : Assumptions) : RuleM (List Exp) := do
  let gain ← alignedGain size a.activationAlignment
  let gains ← valueChangeGains size a
  let moved ← dws.mapM fun dw => productDelta none dw (some v) none gain
  let averaged ← MUL_DELTA.present [("a", some w), ("da", none), ("b", some v), ("db", dv)]
  let second ← dws.mapM fun dw => productDelta none dw none dv gain
  return moved.flatten ++ averaged.flatMap (fun t => gains.map t.add) ++ second.flatten

def ctxFactor (ctx : Ctx) : RuleM Exp := need ctx.factor "attrs[factor]"

/-- A pretrained frozen weight (`Param.pretrained`) with a random part: `ParamScales(sigma, None, grown)`, a random part,
    a grown part and no update (the case `Rules.forward` adds the grown part's change for). -/
def pretrainedShape : Option ParamScales → Bool
  | some ⟨some _, none, some _⟩ => true
  | _ => false

end TensorEngine.Rules
