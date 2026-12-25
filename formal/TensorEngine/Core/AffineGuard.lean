/- DESIGN (not built). The checked premises of the emitter's soundness (`Proofs/Core/AffineEval.lean`): what the
   checker must run on a call before its rows are read as the rule model's.
   - `EnvG.along`: every scale and size of the call is on the certificate's axis, in canonical form. Excludes
     sv_a's size counterexamples (`[("w",0)]`, an off-axis `positions`). It asks every size `Var` and `Attr` of the
     op, whether or not the rule reads it: the binder (`Proposal.instantiate`) must project all of them onto the
     axis. Replaces `Env.Fixed` (`Proofs/Core/Replay.lean`), which nothing checks.
   - `Expr.gainsKnown`, `Expr.dataPrune`, `Expr.pruneTail`, `flagFree`: where the Affine carrier decides without
     refusing (a gain's count check and prune, `rules._prune` on terms with different unknowns, the
     `factor_unknown` flag). Read from the erased rule through `Expr.tainted` and `Expr.has` (`Core/Linear.lean`),
     which therefore stay. Conservative: a let-bound value counts as holding an unknown.
   Lean core only. -/
import TensorEngine.Core.Affine
import TensorEngine.Core.Linear
import TensorEngine.Rules.Generic.Eval

namespace TensorEngine.Rules

/-- Canonical and on `axis` alone: empty, or the one pair `(axis, q)` with `q ≠ 0`. -/
def Exp.onAxis (axis : String) (e : Exp) : Bool := e == Exp.build [axis] fun _ => e.get axis

/-- Well-formed, every monomial of the constant on `axis`. -/
def Aff.onAxis (axis : String) (a : Aff) : Bool := a.const.wf && a.const.all fun g => g.all (Exp.onAxis axis)

/-- `v` is among the unknowns `a` names. -/
def Aff.mentions (v : Nat) (a : Aff) : Bool := a.coeffs.any fun p => Aff.unknownOf p.1 == some v

/-- Every scale an environment carries (what may hold an unknown). -/
def EnvG.data {S : Type} (env : EnvG S) : List S :=
  env.xs ++ env.dxs.filterMap id ++ env.g.toList ++
    (env.p.toList.flatMap fun q => q.sigma.toList ++ q.mu.toList ++ q.grown.toList) ++
    env.ctx.factor.toList ++ env.ctx.exact.toList ++ env.ctx.deviations.filterMap (fun d => d.bind id) ++
    env.bound.flatMap (·.2)

/-- The `Var`s that are sizes (`Var.unknown = false`), all of them. -/
def sizeVars : List Var :=
  [.paramFanIn, .paramFanOut, .outputSize, .inputSize, .overSize, .kernelSize, .routedOutput, .supportOverSize,
   .group, .activeMembers, .rank, .share, .broadcastMean, .dominantInputSize, .stackDepth, .blockSize, .rowsSize,
   .copyAxisSize, .targetsSize, .readShare, .acrossOverlap, .acrossEffectiveCount, .coherentSize, .hiddenDiagonal]

def sizeAttrs : List Attr :=
  [.positions, .actionPositions, .backwardActionPositions, .depth, .support, .keys, .queries, .size, .top, .memory,
   .defect]

/-- Every size `evalG` embeds by `ofExp` is on `axis`: the size variables, attributes, input and feature sizes,
    the collision floor and the update rank (an exact one too, which `Env.var` refuses). -/
def EnvG.sizesAlong (axis : String) (env : EnvG Aff) : Bool :=
  let ok := fun (ts : List Exp) => ts.all (Exp.onAxis axis)
  let base := Generic.base env
  sizeVars.all (fun v => match (base.var v).run' {} with
    | .ok ts => ok ts
    | .error _ => true) &&
  sizeAttrs.all (fun a => ok (base.attr a)) && ok env.op.inputSizes &&
  env.op.inFeatures.all (fun o => ok o.toList) && ok env.op.meanCollision.toList &&
  match (rankOf env.op env.ctx.assumptions).run' {} with
  | .ok (some (.cap R)) => Exp.onAxis axis R
  | .ok (some (.exact r)) => Exp.onAxis axis r
  | _ => true

/-- The call is on `axis`. -/
def EnvG.along (axis : String) (env : EnvG Aff) : Bool :=
  env.data.all (Aff.onAxis axis) && env.sizesAlong axis

def Expr.isRef : Expr → Bool
  | .ref _ => true
  | _ => false

/-- `e`'s terms may hold an unknown (a let-bound value is read as holding one). -/
def Expr.mayHoldUnknown (e : Expr) : Bool := e.tainted [] || e.has Expr.isRef

/-- A gain whose count check and prune would read an unknown (`rules._effective_count` skips the check on one). -/
def Expr.isUnknownGain : Expr → Bool
  | .effectiveCount s _ | .sumGains s _ => s.mayHoldUnknown
  | .updateGains fi fo _ pos rank _ =>
    fi.mayHoldUnknown || fo.mayHoldUnknown || pos.mayHoldUnknown || rank.mayHoldUnknown
  | _ => false

def Expr.gainsKnown (e : Expr) : Bool := !e.has Expr.isUnknownGain

/-- A `prune` of terms that may hold an unknown: the Affine carrier keeps terms the point's order drops. -/
def Expr.isDataPrune : Expr → Bool
  | .prune b => b.mayHoldUnknown
  | _ => false

def Expr.dataPrune (e : Expr) : Bool := e.has Expr.isDataPrune

/-- Every data prune is the rule's result, reached through `seq`, a `letE` body or an `ite` branch: nothing reads
    its list but the max of the result (attend.forward, pool.forward). -/
def Expr.pruneTail : Expr → Bool
  | .prune b => !b.dataPrune
  | .seq a b => !a.dataPrune && b.pruneTail
  | .letE _ v b => !v.dataPrune && b.pruneTail
  | .ite c a b => !c.has Expr.isDataPrune && a.pruneTail && b.pruneTail
  | e => !e.dataPrune

def Cond.factorFlag : Cond → Bool
  | .flag .factorUnknown => true
  | .not c => c.factorFlag
  | .and a b | .or a b => a.factorFlag || b.factorFlag
  | _ => false

/-- A branch on `Flag.factorUnknown`, which `Rules.eval` never takes. -/
def Expr.isFactorBranch : Expr → Bool
  | .ite c _ _ => c.factorFlag
  | _ => false

/-- The call takes no branch `Rules.eval` cannot: its factor is a monomial, or the rule never reads the flag. -/
def flagFree (env : EnvG Aff) (e : Expr) : Bool :=
  !Generic.flag env .factorUnknown || !e.has Expr.isFactorBranch

end TensorEngine.Rules
