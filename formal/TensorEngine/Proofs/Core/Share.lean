/- The propagation-share reading (`Cert.withShares`, `Env.shareDecided`): a replay reads every use the shares do not
   list at the bound 1, the whole change built (`shareOf_withShares`), and only another value is a decided read
   (`decided_share_iff`). That the bound over-states no gain is the fact `propagationGain_le_whole`: the gain at the
   bound is at least the gain at any share at most 1, or none. The gain at the bound is claims.PROPAGATION_SPLIT's
   coherent term at share 1, the operator-norm bound (`Proofs/TrainedRules/Gain.lean`, `OpNorm.lean`); the claim has
   no `Rests` premise. The other rules reading a share (a built term, a short conv's built input) read it additively,
   monotone by their syntax, not proved here. -/
import TensorEngine.Proofs.Core.Rank
import TensorEngine.Proofs.TrainedRules.Gain

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Rules.Exp

/-- A use the shares do not list reads the bound 1 under `withShares`, whatever the `prd` default says. -/
theorem shareOf_withShares (op : OpInfo) (a : Assumptions)
    (h : a.propagation.shares.find? (·.1 == op.outputName) = none) : shareOf op (withShares a) = some Exp.one := by
  simp [shareOf, withShares, h]

/-- The share read is decided exactly where it is not the bound. -/
theorem decided_share_iff (env : Env) (own : Own) :
    Var.decided env own .share = none ↔ shareOf env.op env.ctx.assumptions = some Exp.one := by
  simp only [Var.decided, Env.shareDecided]
  split <;> simp_all

/-- The gain at the bound is at least the gain at any share `s` at most 1 on every axis, or none (nothing built). -/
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
