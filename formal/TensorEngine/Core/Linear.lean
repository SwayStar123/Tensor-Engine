/- The linearity guard of a derivation certificate's rule replay (`Core/Cert.lean`). The rule model (`Rules/Lang.lean`)
   is run there on exponent vectors whose keys are the scaling axis and the LP's unknowns (`$i`): sums, differences,
   rational multiples, concatenations, claims and routes then compute each term as an affine form of the unknowns, but
   a comparison (`Exp.le`, `max`, `min`, pruning, the gains' caps) would compare unknowns coefficient by coefficient,
   which is not their order. `linear` holds where no comparison reads a value that may hold an unknown: decided from the
   syntax of the branches an evaluation takes (`specialize`), every branch of an `each` body. Lean core only. -/
import TensorEngine.Rules.Lang

namespace TensorEngine.Rules

/-- A `Var` that is an LP unknown in the solver's symbolic pass: the parameter's scales, the gradient, the
    multiplier. -/
def Var.unknown : Var → Bool
  | .sigma | .mu | .grown | .grad | .factor => true
  | _ => false

def ItemRead.unknown : ItemRead → Bool
  | .input | .change => true
  | .size | .featureSize => false

mutual
/-- `e`'s terms may hold an unknown (`bound`: the let-names bound to such values). -/
def Expr.tainted (bound : List String) : Expr → Bool
  | .input _ | .change _ | .deviation _ _ _ => true
  | .var v => v.unknown
  | .item r _ => r.unknown
  | .attr _ | .unit | .none | .fail _ | .require _ _ | .regime _ _ _ | .emit _ _ => false
  | .each _ b | .scale _ _ _ b | .times b _ | .maxOf b | .prune b | .term b _ _ | .need b _ | .seq _ b =>
    b.tainted bound
  | .effectiveCount s _ | .sumGains s _ => s.tainted bound
  | .sum a b | .sub a b | .cat a b | .orElse a b | .saturate a b | .ite _ a b => a.tainted bound || b.tainted bound
  | .claim _ args _ | .actingClaim _ args _ _ _ => args.tainted bound
  | .case _ cs => cs.tainted bound
  | .letE n v b => b.tainted (if v.tainted bound then n :: bound else bound)
  | .ref n => bound.contains n
  | .acting parts _ _ _ => parts.tainted bound
  | .updateGains fi fo _ pos rank _ => fi.tainted bound || fo.tainted bound || pos.tainted bound || rank.tainted bound
  | .propagationGain fi fo share _ => fi.tainted bound || fo.tainted bound || share.tainted bound

def Args.tainted (bound : List String) : Args → Bool
  | .nil => false
  | .cons _ e rest => e.tainted bound || rest.tainted bound

def Parts.tainted (bound : List String) : Parts → Bool
  | .nil => false
  | .cons e rest => e.tainted bound || rest.tainted bound

def Cases.tainted (bound : List String) : Cases → Bool
  | .nil => false
  | .cons _ e rest => e.tainted bound || rest.tainted bound
end

mutual
/-- No comparison in `e` (any branch) reads a value that may hold an unknown. -/
def Expr.linear (bound : List String) : Expr → Bool
  | .input _ | .change _ | .var _ | .item _ _ | .attr _ | .unit | .none | .fail _ | .ref _ => true
  | .deviation _ _ o => o.linear bound
  | .each _ b | .scale _ _ _ b | .times b _ | .term b _ _ | .need b _ | .emit _ b => b.linear bound
  | .maxOf b | .prune b => !b.tainted bound && b.linear bound
  | .effectiveCount s _ | .sumGains s _ => !s.tainted bound && s.linear bound
  | .saturate a b => !a.tainted bound && !b.tainted bound && a.linear bound && b.linear bound
  | .sum a b | .sub a b | .cat a b | .orElse a b | .require a b | .seq a b | .regime a b _ =>
    a.linear bound && b.linear bound
  | .ite c a b => c.linear bound && a.linear bound && b.linear bound
  | .claim _ args _ | .actingClaim _ args _ _ _ => args.linear bound
  | .case _ cs => cs.linear bound
  | .letE n v b => v.linear bound && b.linear (if v.tainted bound then n :: bound else bound)
  | .acting parts _ _ _ => parts.linear bound
  | .updateGains fi fo _ pos rank _ =>
    !(fi.tainted bound || fo.tainted bound || pos.tainted bound || rank.tainted bound) &&
      fi.linear bound && fo.linear bound && pos.linear bound && rank.linear bound
  | .propagationGain fi fo share _ =>
    !(fi.tainted bound || fo.tainted bound || share.tainted bound) &&
      fi.linear bound && fo.linear bound && share.linear bound

def Args.linear (bound : List String) : Args → Bool
  | .nil => true
  | .cons _ e rest => e.linear bound && rest.linear bound

def Parts.linear (bound : List String) : Parts → Bool
  | .nil => true
  | .cons e rest => e.linear bound && rest.linear bound

def Cases.linear (bound : List String) : Cases → Bool
  | .nil => true
  | .cons _ e rest => e.linear bound && rest.linear bound

def Cond.linear (bound : List String) : Cond → Bool
  | .flag _ | .strIn _ _ | .deviatingAlong _ | .onCopies _ _ | .fixedSums _ _ => true
  | .absent e => e.linear bound
  | .le a b => !a.tainted bound && !b.tainted bound && a.linear bound && b.linear bound
  | .not c => c.linear bound
  | .and a b | .or a b => a.linear bound && b.linear bound
end

mutual
/-- The claims `e` reads (any branch): the readings whose stated premises a replay of it rests on. -/
def Expr.claims : Expr → List String
  | .input _ | .change _ | .var _ | .item _ _ | .attr _ | .unit | .none | .fail _ | .ref _ => []
  | .deviation _ _ b | .each _ b | .times b _ | .term b _ _ | .need b _ | .emit _ b | .maxOf b | .prune b
  | .effectiveCount b _ | .sumGains b _ => b.claims
  | .scale c _ _ b => c.name :: b.claims
  | .sum a b | .sub a b | .cat a b | .orElse a b | .require a b | .seq a b | .saturate a b | .regime a b _
  | .letE _ a b => a.claims ++ b.claims
  | .ite c a b => c.claims ++ a.claims ++ b.claims
  | .claim c args _ | .actingClaim c args _ _ _ => c.name :: args.claims
  | .case _ cs => cs.claims
  | .acting parts _ _ _ => parts.claims
  | .updateGains fi fo _ pos rank _ => fi.claims ++ fo.claims ++ pos.claims ++ rank.claims
  | .propagationGain fi fo share _ => fi.claims ++ fo.claims ++ share.claims

def Args.claims : Args → List String
  | .nil => []
  | .cons _ e rest => e.claims ++ rest.claims

def Parts.claims : Parts → List String
  | .nil => []
  | .cons e rest => e.claims ++ rest.claims

def Cases.claims : Cases → List String
  | .nil => []
  | .cons _ e rest => e.claims ++ rest.claims

def Cond.claims : Cond → List String
  | .flag _ | .strIn _ _ | .deviatingAlong _ | .onCopies _ _ | .fixedSums _ _ => []
  | .absent e => e.claims
  | .le a b => a.claims ++ b.claims
  | .not c => c.claims
  | .and a b | .or a b => a.claims ++ b.claims
end

/-- The first alternative listing `v` (`evalCase`'s choice; `fail` where none does, as `evalCase` throws). -/
def Cases.pick (v : String) : Cases → Expr
  | .nil => .fail s!"no rule for '{v}'"
  | .cons values e rest => if values.contains v then e else Cases.pick v rest

mutual
/-- `e` with each branch an evaluation in `env` takes chosen (`ite`, `case`, `orElse`), decided by the model's own
    `holds`, `eval` and `Env.str`, so that `linear` and `claims` see only what that evaluation reads. A condition that
    compares an unknown is refused (`tainted`: the let-names bound to values that may hold one). An `each` is kept
    whole: its body runs once per input. -/
partial def Expr.specialize (env : Env) (tainted : List String) : Expr → RuleM Expr
  | .ite c a b => do
    if !c.linear tainted then throw "a branch condition compares an unknown"
    if ← holds env c then a.specialize env tainted else b.specialize env tainted
  | .case s cs => do Cases.pick (← env.str s) cs |>.specialize env tainted
  | .orElse a b => do
    if (← eval env a).isEmpty then b.specialize env tainted else a.specialize env tainted
  | .letE n v b => do
    let v' ← v.specialize env tainted
    let inner := { env with bound := (n, ← eval env v) :: env.bound }
    return .letE n v' (← b.specialize inner (if v.tainted tainted then n :: tainted else tainted))
  | .sum a b => return .sum (← a.specialize env tainted) (← b.specialize env tainted)
  | .sub a b => return .sub (← a.specialize env tainted) (← b.specialize env tainted)
  | .cat a b => return .cat (← a.specialize env tainted) (← b.specialize env tainted)
  | .saturate a b => return .saturate (← a.specialize env.atExact tainted) (← b.specialize env tainted)
  | .require a b => return .require (← a.specialize env tainted) (← b.specialize env tainted)
  | .seq a b => return .seq (← a.specialize env tainted) (← b.specialize env tainted)
  | .regime a b s => return .regime (← a.specialize env tainted) (← b.specialize env tainted) s
  | .scale c n t b => return .scale c n t (← b.specialize env tainted)
  | .times b r => return .times (← b.specialize env tainted) r
  | .maxOf b => return .maxOf (← b.specialize env tainted)
  | .prune b => return .prune (← b.specialize env tainted)
  | .term b i n => return .term (← b.specialize env tainted) i n
  | .need b w => return .need (← b.specialize env tainted) w
  | .emit ch b => return .emit ch (← b.specialize env tainted)
  | .deviation i ax o => return .deviation i ax (← o.specialize env tainted)
  | .effectiveCount s how => return .effectiveCount (← s.specialize env tainted) how
  | .sumGains s how => return .sumGains (← s.specialize env tainted) how
  | .claim c args p => return .claim c (← args.specialize env tainted) p
  | .actingClaim c args i g d => return .actingClaim c (← args.specialize env tainted) i g d
  | .acting parts i g d => return .acting (← parts.specialize env tainted) i g d
  | .updateGains fi fo how pos rank part =>
    return .updateGains (← fi.specialize env tainted) (← fo.specialize env tainted) how
      (← pos.specialize env tainted)
      (← rank.specialize env tainted) part
  | .propagationGain fi fo share part =>
    return .propagationGain (← fi.specialize env tainted) (← fo.specialize env tainted)
      (← share.specialize env tainted)
      part
  | e => pure e

partial def Args.specialize (env : Env) (tainted : List String) : Args → RuleM Args
  | .nil => pure .nil
  | .cons n e rest => return .cons n (← e.specialize env tainted) (← rest.specialize env tainted)

partial def Parts.specialize (env : Env) (tainted : List String) : Parts → RuleM Parts
  | .nil => pure .nil
  | .cons e rest => return .cons (← e.specialize env tainted) (← rest.specialize env tainted)
end

end TensorEngine.Rules
