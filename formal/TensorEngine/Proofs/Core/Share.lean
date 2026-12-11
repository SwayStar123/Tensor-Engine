/- The propagation share the checker reads (`Linear.Expr.decided`, `Cert.boundRead`). A replay reads the stated shares
   and default unchanged (`shareOf_replay`); a share read is decided but for a whole gain's share at its bound 1 in a
   position its terms reach the rule's unchanged or summed (`decided_share`, `decided_whole_share`), whose replay's
   terms bound no lower-bound row (`boundRead`). There the bound over-states nothing: `propagationGain_le_whole`, the
   whole gain at share 1 is at least the gain at any share at most 1 or none. That bound covers the whole upper-bound
   gain only; its hypothesis (the true share at most 1) is the engine's listing, trusted; that the positions are
   monotone is the evaluator's syntax, not proved; and the gain is claims.PROPAGATION_SPLIT's, conditional on Gaussian
   entries and its operator-norm event, within its constant 130. -/
import TensorEngine.Proofs.Core.Rank
import TensorEngine.Proofs.TrainedRules.Gain

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Rules.Exp

/-- A replay reads the stated shares and default (`replay`'s assumptions differ in structures and ranks only). -/
theorem shareOf_replay (c : Cert) (op : OpInfo) (a : Assumptions) :
    shareOf op (c.withRanks (c.withStructures a)) = shareOf op a := rfl

/-- A share read on its own is decided, whatever its value. -/
theorem decided_share (env : Env) (own : Own) : Var.decided env own .share = some env.shareDecided := rfl

/-- The one share read not decided: a whole gain's share at the bound 1 in a monotone position. -/
theorem decided_whole_share (env : Env) (own : Own) (fi fo : Expr)
    (h : shareOf env.op env.ctx.assumptions = some Exp.one) :
    Expr.decided env own true (.propagationGain fi fo (.var .share) "whole") =
      fi.decided env own ++ fo.decided env own := by
  simp [Expr.decided, Expr.isShare, h]

/-- The gain at the bound 1 is at least the gain at any share `s` at most 1 on every axis, or none (nothing built): the
    whole gain only, `hs` (`get t x ≤ 0`: the share's exponent, so the share at most 1) taken from the engine. -/
theorem propagationGain_le_whole {fi fo pg pw : Exp} {s : Option Exp} (hs : ∀ t, s = some t → ∀ x, get t x ≤ 0)
    (h : propagationGain fi fo s = pure pg) (hw : propagationGain fi fo (some Exp.one) = pure pw) :
    ∀ x, get pg x ≤ get pw x := by
  have hl : ∀ L : List Exp, (StateT.lift (Except.ok L) : RuleM (List Exp)) = pure L := fun L => rfl
  have hw' := hw
  unfold propagationGain at hw'
  simp only [] at hw'
  rw [Trained.transpose_exponent_eq, hl] at hw'
  simp only [pure_bind, maxOf, need, maxList, List.foldl] at hw'
  have hw2 := congrFun hw' {}
  simp only [pure, StateT.pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, and_true] at hw2
  subst hw2
  intro x
  cases s with
  | none =>
    obtain ⟨-, -, h3⟩ := Trained.propagationGain_ge h
    rw [h3 rfl]
    simp only [get_max, get_add, get_one, get_smul]
    exact le_max_of_le_right (by simp)
  | some t =>
    unfold propagationGain at h
    simp only [] at h
    rw [Trained.transpose_exponent_eq, hl] at h
    simp only [pure_bind, maxOf, need, maxList, List.foldl] at h
    have h2 := congrFun h {}
    simp only [pure, StateT.pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, and_true] at h2
    subst h2
    have ht := hs t rfl x
    simp only [get_max, get_add, get_one, get_smul]
    exact max_le_max (by linarith) le_rfl

end TensorEngine.Core.Cert
