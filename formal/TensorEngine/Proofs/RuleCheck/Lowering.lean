/- Generator soundness for what the generator restructures: evaluating a lowering (`Rules/Gen.lean`, each rule set the
   lowering of its source, `GenSource.lean`) is the source's denotation (`Src.denote`) for every source and environment.
   Verifies `rulelang/lean.py`'s handling of `Sum` and `Cat` (left folds), `Under` and `OnTestedInput` (dropped), a
   regime's operand, `Acting`'s components and the literal rank read; the other constructors are printed by code
   shared with the source printer, and `denote` is the model's semantics, not `semantics.py`'s (`Rules/Source.lean`). -/
import TensorEngine.Rules.Source

namespace TensorEngine.Rules

theorem Srcs.sumFold_readsRank : ∀ (rest : Srcs) (acc : Expr), rest ≠ .nil → (Srcs.sumFold acc rest).readsRank = false
  | .nil, _, h => absurd rfl h
  | .cons _ .nil, _, _ => by simp [Srcs.sumFold, Expr.readsRank]
  | .cons _ (.cons p rest), _, _ => Srcs.sumFold_readsRank (.cons p rest) _ (by simp)

theorem Srcs.catFold_readsRank : ∀ (rest : Srcs) (acc : Expr), rest ≠ .nil → (Srcs.catFold acc rest).readsRank = false
  | .nil, _, h => absurd rfl h
  | .cons _ .nil, _, _ => by simp [Srcs.catFold, Expr.readsRank]
  | .cons _ (.cons p rest), _, _ => Srcs.catFold_readsRank (.cons p rest) _ (by simp)

/-- The model's literal rank read (`Expr.readsRank`) of a lowered argument is the source's. -/
theorem Src.readsRank_lower : ∀ s : Src, s.lower.readsRank = s.readsRank
  | .var v => by cases v <;> rfl
  | .under e => by simp only [Src.lower, Src.readsRank]; exact Src.readsRank_lower e
  | .onTestedInput e => by simp only [Src.lower, Src.readsRank]; exact Src.readsRank_lower e
  | .sum .nil | .cat .nil => rfl
  | .sum (.cons e .nil) => by simp only [Src.lower, Srcs.sumFold, Src.readsRank]; exact Src.readsRank_lower e
  | .cat (.cons e .nil) => by simp only [Src.lower, Srcs.catFold, Src.readsRank]; exact Src.readsRank_lower e
  | .sum (.cons _ (.cons _ _)) => by
    simp only [Src.lower, Src.readsRank]; exact Srcs.sumFold_readsRank _ _ (by simp)
  | .cat (.cons _ (.cons _ _)) => by
    simp only [Src.lower, Src.readsRank]; exact Srcs.catFold_readsRank _ _ (by simp)
  | .acting e _ _ _ => by
    cases e <;> try rfl
    case claim _ _ present => cases present <;> rfl
  | .input _ | .change _ | .item _ _ | .attr _ | .unit | .sub _ _ | .scale _ _ _ _ | .times _ _ | .each _ _
  | .maxOf _ | .prune _ | .effectiveCount _ _ | .saturate _ _ | .orElse _ _ | .claim _ _ _ | .term _ _ _
  | .ite _ _ _ | .case _ _ | .need _ _ | .letE _ _ _ | .ref _ | .fail _ | .deviation _ _ _ | .require _ _
  | .regime _ _ _ _ | .emit _ _ | .seq _ _ | .updateGains _ _ _ _ _ _ | .sumGains _ _
  | .propagationGain _ _ _ _ => rfl

mutual
theorem Src.eval_lower : ∀ (s : Src) (env : Env), eval env s.lower = s.denote env
  | .input _, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .change _, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .var _, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .item _ none, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .item _ (some _), _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .attr _, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .unit, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .sum .nil, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .sum (.cons p rest), env => by
    simp only [Src.lower, Src.denote, Srcs.eval_sumFold rest, Src.eval_lower p] <;> rfl
  | .sub a b, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower a, Src.eval_lower b] <;> rfl
  | .scale _ _ _ e, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .times e _, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .cat .nil, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .cat (.cons p rest), env => by
    simp only [Src.lower, Src.denote, Srcs.eval_catFold rest, Src.eval_lower p] <;> rfl
  | .each _ body, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower body] <;> rfl
  | .maxOf e, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .prune e, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .effectiveCount e _, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .saturate a b, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower a, Src.eval_lower b] <;> rfl
  | .orElse a b, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower a, Src.eval_lower b] <;> rfl
  | .claim _ args _, env => by simp only [Src.lower, Src.denote, eval, SrcArgs.evalArgs_lower args] <;> rfl
  | .term e _ _, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .ite c a b, env => by
    simp only [Src.lower, Src.denote, eval, SrcCond.holds_lower c, Src.eval_lower a, Src.eval_lower b] <;> rfl
  | .case _ cases, env => by simp only [Src.lower, Src.denote, eval, SrcCases.evalCase_lower cases] <;> rfl
  | .need e _, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .letE _ v b, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower v, Src.eval_lower b] <;> rfl
  | .ref _, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .fail _, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .deviation _ _ o, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower o] <;> rfl
  | .require e b, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e, Src.eval_lower b] <;> rfl
  | .regime input _ _ g, env => by
    cases input <;> simp only [Src.lower, Src.denote, eval, RegimeInput.lower, RegimeInput.read, Src.eval_lower g] <;> rfl
  | .emit _ e, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .acting (.cat parts) _ _ _, env => by
    simp only [Src.lower, Src.denote, eval, Srcs.evalParts_lowerParts parts] <;> rfl
  | .acting (.claim _ args true) _ _ _, env => by
    simp only [Src.lower, Src.denote, eval, SrcArgs.evalArgs_lower args] <;> rfl
  | .acting (.claim _ _ false) _ _ _, _ => by simp only [Src.lower, Src.denote, eval] <;> rfl
  | .acting (.input _) _ _ _, _ | .acting (.change _) _ _ _, _ | .acting (.var _) _ _ _, _
  | .acting (.item _ _) _ _ _, _ | .acting (.attr _) _ _ _, _ | .acting .unit _ _ _, _
  | .acting (.sum _) _ _ _, _ | .acting (.sub _ _) _ _ _, _ | .acting (.scale _ _ _ _) _ _ _, _
  | .acting (.times _ _) _ _ _, _ | .acting (.each _ _) _ _ _, _ | .acting (.maxOf _) _ _ _, _
  | .acting (.prune _) _ _ _, _ | .acting (.effectiveCount _ _) _ _ _, _ | .acting (.saturate _ _) _ _ _, _
  | .acting (.orElse _ _) _ _ _, _ | .acting (.term _ _ _) _ _ _, _ | .acting (.ite _ _ _) _ _ _, _
  | .acting (.case _ _) _ _ _, _ | .acting (.need _ _) _ _ _, _ | .acting (.letE _ _ _) _ _ _, _
  | .acting (.ref _) _ _ _, _ | .acting (.fail _) _ _ _, _ | .acting (.deviation _ _ _) _ _ _, _
  | .acting (.require _ _) _ _ _, _ | .acting (.regime _ _ _ _) _ _ _, _ | .acting (.emit _ _) _ _ _, _
  | .acting (.acting _ _ _ _) _ _ _, _ | .acting (.seq _ _) _ _ _, _ | .acting (.under _) _ _ _, _
  | .acting (.onTestedInput _) _ _ _, _ | .acting (.updateGains _ _ _ _ _ _) _ _ _, _
  | .acting (.sumGains _ _) _ _ _, _ | .acting (.propagationGain _ _ _ _) _ _ _, _ => by
    simp only [Src.lower, Src.denote, eval] <;> rfl
  | .seq e n, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e, Src.eval_lower n] <;> rfl
  | .under e, env => by simp only [Src.lower, Src.denote, Src.eval_lower e] <;> rfl
  | .onTestedInput e, env => by simp only [Src.lower, Src.denote, Src.eval_lower e] <;> rfl
  | .updateGains fi fo _ pos rank _, env => by
    simp only [Src.lower, Src.denote, eval, Src.readsRank_lower, Src.eval_lower fi, Src.eval_lower fo,
      Src.eval_lower pos, Src.eval_lower rank]
  | .sumGains e _, env => by simp only [Src.lower, Src.denote, eval, Src.eval_lower e] <;> rfl
  | .propagationGain fi fo sh _, env => by
    simp only [Src.lower, Src.denote, eval, Src.eval_lower fi, Src.eval_lower fo, Src.eval_lower sh] <;> rfl

theorem Srcs.eval_sumFold : ∀ (rest : Srcs) (env : Env) (acc : Expr),
    eval env (Srcs.sumFold acc rest) = (do Srcs.denoteSum env (← eval env acc) rest)
  | .nil, _, _ => by simp [Srcs.sumFold, Srcs.denoteSum]
  | .cons p rest, env, acc => by
    simp [Srcs.sumFold, Srcs.denoteSum, Srcs.eval_sumFold rest, eval, Src.eval_lower p]

theorem Srcs.eval_catFold : ∀ (rest : Srcs) (env : Env) (acc : Expr),
    eval env (Srcs.catFold acc rest) = (do Srcs.denoteCat env (← eval env acc) rest)
  | .nil, _, _ => by simp [Srcs.catFold, Srcs.denoteCat]
  | .cons p rest, env, acc => by
    simp [Srcs.catFold, Srcs.denoteCat, Srcs.eval_catFold rest, eval, Src.eval_lower p]

theorem Srcs.evalParts_lowerParts : ∀ (ps : Srcs) (env : Env) (i : Nat),
    evalParts env i ps.lowerParts = ps.components env i
  | .nil, _, _ => by simp only [Srcs.lowerParts, Srcs.components, evalParts] <;> rfl
  | .cons p rest, env, i => by
    simp only [Srcs.lowerParts, Srcs.components, evalParts, Src.eval_lower p, Srcs.evalParts_lowerParts rest] <;> rfl

theorem SrcArgs.evalArgs_lower : ∀ (args : SrcArgs) (env : Env), evalArgs env args.lower = args.denote env
  | .nil, _ => by simp only [SrcArgs.lower, SrcArgs.denote, evalArgs] <;> rfl
  | .cons _ e rest, env => by
    simp only [SrcArgs.lower, SrcArgs.denote, evalArgs, Src.eval_lower e, SrcArgs.evalArgs_lower rest] <;> rfl

theorem SrcCases.evalCase_lower : ∀ (cases : SrcCases) (env : Env) (v : String),
    evalCase env v cases.lower = cases.denote env v
  | .nil, _, _ => by simp only [SrcCases.lower, SrcCases.denote, evalCase] <;> rfl
  | .cons _ e rest, env, v => by
    simp only [SrcCases.lower, SrcCases.denote, evalCase, Src.eval_lower e, SrcCases.evalCase_lower rest] <;> rfl

theorem SrcCond.holds_lower : ∀ (c : SrcCond) (env : Env), holds env c.lower = c.denote env
  | .absent e, env => by simp only [SrcCond.lower, SrcCond.denote, holds, Src.eval_lower e] <;> rfl
  | .flag _, _ => by simp only [SrcCond.lower, SrcCond.denote, holds] <;> rfl
  | .strIn _ _, _ => by simp only [SrcCond.lower, SrcCond.denote, holds] <;> rfl
  | .deviatingAlong _, _ => by simp only [SrcCond.lower, SrcCond.denote, holds] <;> rfl
  | .onCopies _ _, _ => by simp only [SrcCond.lower, SrcCond.denote, holds] <;> rfl
  | .fixedSums _ _, _ => by simp only [SrcCond.lower, SrcCond.denote, holds] <;> rfl
  | .le a b, env => by simp only [SrcCond.lower, SrcCond.denote, holds, Src.eval_lower a, Src.eval_lower b] <;> rfl
  | .not c, env => by simp only [SrcCond.lower, SrcCond.denote, holds, SrcCond.holds_lower c] <;> rfl
  | .and a b, env => by
    simp only [SrcCond.lower, SrcCond.denote, holds, SrcCond.holds_lower a, SrcCond.holds_lower b] <;> rfl
  | .or a b, env => by
    simp only [SrcCond.lower, SrcCond.denote, holds, SrcCond.holds_lower a, SrcCond.holds_lower b] <;> rfl
end

end TensorEngine.Rules
