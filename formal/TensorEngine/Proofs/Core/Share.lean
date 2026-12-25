/- The propagation share in the core (`Linear.Expr.decided`, `Env.shareFree`, `Expr.overstated`). Off a contraction
   (fan-in at most fan-out on every axis, decided from the evaluated fans) no read depends on the share: every part but
   the built one is fi/2 at every share at most 1 or none (`propagationGainPart_share_free`), so nothing about it is
   trusted there but PROPAGATION_SPLIT and the true share at most 1 (its premise). On a contraction a whole gain's share
   at its bound 1 is not decided and its replay is marked bound (`decided_whole_share`, `whole_share_bound`); the bound
   over-states nothing (`propagationGain_le_whole`); a lower-bound row reads it at none instead (`lower_share_le`).
   Trusted there: the parsed `pr`/`prd`, `hs`, the positions' monotonicity, PROPAGATION_SPLIT. -/
import TensorEngine.Proofs.Core.Floor
import TensorEngine.Proofs.Core.Rank
import TensorEngine.Proofs.TrainedRules.Gain

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Rules.Exp

/-- A replay reads the stated shares and default (`replay`'s assumptions differ in structures and ranks only). -/
theorem shareOf_replay (c : Cert) (op : OpInfo) (a : Assumptions) :
    shareOf op (c.withRanks (c.withStructures a)) = shareOf op a := rfl

/-- The one share read not decided: a whole gain's share at the bound 1, no cotangent peak raising it, in a monotone
    position. -/
theorem decided_whole_share (env : Env) (own : Own) (fi fo : Expr)
    (h : shareOf env.op env.ctx.assumptions = some Exp.one) (hp : env.op.cotangentPeak = none) :
    Expr.decided env own true (.propagationGain fi fo (.var .share) "whole") =
      fi.decided env own ++ fo.decided env own := by
  by_cases hf : env.shareFree fi fo "whole" <;> simp [Expr.decided, Expr.isShare, h, hf, hp]

/-- A covered read is over-stated, so its replay bounds no lower-bound row (`Cert.boundRead`). -/
theorem whole_share_bound (env : Env) (own : Own) (fi fo : Expr)
    (h : shareOf env.op env.ctx.assumptions = some Exp.one) (hp : env.op.cotangentPeak = none)
    (hf : env.shareFree fi fo "whole" = false) (hn : env.shareDecided ∉ fi.decided env own ++ fo.decided env own) :
    label env.shareDecided ∈ (Expr.propagationGain fi fo (.var .share) "whole").overstated env own := by
  refine Expr.mem_overstated env own _ _ ?_ ?_
  · simp [Expr.decided, Expr.isShare, Var.decided, h, hf]
  · rw [decided_whole_share env own fi fo h hp]
    exact hn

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

/-- The core's lower reading (`Own.lower`, share none) of a whole gain is at most the gain at every share or none, the
    true one included: its replay's terms bound a lower-bound row in a monotone position. -/
theorem lower_share_le {fi fo pn pg : Exp} {s : Option Exp} (hn : propagationGain fi fo none = pure pn)
    (h : propagationGain fi fo s = pure pg) : ∀ x, get pn x ≤ get pg x := by
  rw [(Trained.propagationGain_ge hn).2.2 rfl]
  exact (Trained.propagationGain_ge h).1

private theorem coef_half : Claims.LINEAR_INIT_FORWARD.coef 0 "fan_in" = 1 / 2 := by rfl

private theorem lift_pure (L : List Exp) : (StateT.lift (Except.ok L) : RuleM (List Exp)) = pure L := rfl

private theorem part_whole (fi fo : Exp) (s : Option Exp) :
    propagationGainPart fi fo s "whole" = (do return [← propagationGain fi fo s]) := by
  simp [propagationGainPart]

private theorem part_clt (fi fo : Exp) (s : Option Exp) :
    ∃ e, propagationGainPart fi fo s "clt" = pure [e] ∧ ∀ x, get e x = get (fi.smul (1 / 2)) x := by
  cases s with
  | none => exact ⟨_, by simp [propagationGainPart, coef_half], fun _ => rfl⟩
  | some t =>
    refine ⟨(((Exp.one.add Exp.one).add (fi.smul (1 / 2))).add Exp.one).add Exp.one, ?_, fun x => by simp⟩
    simp only [propagationGainPart]
    rw [Trained.transpose_exponent_eq]
    simp
    rfl

private theorem part_other (fi fo : Exp) (s : Option Exp) {part : String} (h1 : part ≠ "whole")
    (h2 : part ≠ "built") (h3 : part ≠ "clt") (r : List Exp) : propagationGainPart fi fo s part ≠ pure r := by
  intro h
  have h' := congrFun h {}
  simp [propagationGainPart, h1, h2, h3, throw, throwThe, MonadExceptOf.throw, StateT.lift, bind, StateT.bind,
    Except.bind, pure, StateT.pure, Except.pure] at h'

/-- Not a contraction (fan-in at most fan-out on every axis, `Env.shareFree`): every part of the gain but the built one
    is the share-none gain fi/2 at every share at most 1 or none, so the replay reads the same gain whatever the parsed
    share and the true one are. -/
theorem propagationGainPart_share_free {fi fo : Exp} {s : Option Exp} {part : String} {r : List Exp}
    (hf : fi.le fo = true) (hs : ∀ t, s = some t → t.le Exp.one = true) (hp : part ≠ "built")
    (h : propagationGainPart fi fo s part = pure r) : ∃ e, r = [e] ∧ ∀ x, get e x = get (fi.smul (1 / 2)) x := by
  have hpure : ∀ {a b : List Exp}, (pure a : RuleM (List Exp)) = pure b → a = b := fun {a b} h => by
    have := congrFun h {}
    simpa [pure, StateT.pure, Except.pure] using this
  by_cases hw : part = "whole"
  · subst hw
    rw [part_whole] at h
    cases s with
    | none =>
      unfold propagationGain at h
      simp only [coef_half, pure_bind] at h
      exact ⟨_, (hpure h).symm, fun _ => rfl⟩
    | some t =>
      unfold propagationGain at h
      simp only [] at h
      rw [Trained.transpose_exponent_eq, lift_pure] at h
      simp only [pure_bind, maxOf, need, maxList, List.foldl] at h
      refine ⟨_, (hpure h).symm, fun x => ?_⟩
      have ht := (le_true_iff t Exp.one).1 (hs t rfl) x
      have hfx := (le_true_iff fi fo).1 hf x
      simp only [get_max, get_add, get_one, get_smul] at ht hfx ⊢
      rw [max_eq_right (by linarith)]
      ring
  · by_cases hc : part = "clt"
    · subst hc
      obtain ⟨e, he, hx⟩ := part_clt fi fo s
      rw [he] at h
      exact ⟨e, (hpure h).symm, hx⟩
    · exact absurd h (part_other fi fo s hw hp hc r)

end TensorEngine.Core.Cert
