/- The model's propagation gain (`propagationGain`, the engine's `rules.propagation_gain`): for ANY fan-in fi, fan-out fo
   and share s of the change built through W^T, the value pg it returns satisfies pg >= fi/2 and pg >= fi - fo/2 + s on
   every axis (it is their componentwise max); with share 0 (the whole change built) this is the operator-norm gain's
   exponent (`OpNorm.lean`: an upper bound for the action of a random init matrix on any vector, however it was built,
   e.g. by backpropagation through the matrix itself); with no built part it is fi/2 exactly. -/
import TensorEngine.Proofs.RuleCheck.Exp
import TensorEngine.Rules.Gains

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

/-- The exponent reading of claims.PROPAGATION_ZDOT at the arguments `propagationGain` passes. -/
theorem zdot_exponent_eq (fi fo t : Exp) :
    PROPAGATION_ZDOT.exponent [("sigma", Exp.one), ("fan_in", fi), ("fan_out", fo), ("dx", Exp.one),
      ("factor", Exp.one), ("share", t)]
      = StateT.lift (Except.ok [(((((Exp.one.add Exp.one).add fi).add (fo.smul (-1 / 2))).add Exp.one).add Exp.one).add t]) := by
  have e : (if (-1 / 2 : Rat) = 1 then fo else smul (-1 / 2) fo) = smul (-1 / 2) fo := by
    rw [if_neg (by norm_num)]
  simp only [PROPAGATION_ZDOT, Claim.exponent, List.mapM_cons, List.mapM_nil]
  simp [Claim.termValue, List.foldlM, e]
  rfl

/-- The exponent reading of claims.LINEAR_INIT_FORWARD at the arguments `propagationGain` passes. -/
theorem clt_exponent_eq (fi : Exp) :
    LINEAR_INIT_FORWARD.exponent [("sigma", Exp.one), ("fan_in", fi), ("x", Exp.one), ("factor", Exp.one)]
      = StateT.lift (Except.ok [(((Exp.one.add Exp.one).add (fi.smul (1 / 2))).add Exp.one).add Exp.one]) := by
  simp only [LINEAR_INIT_FORWARD, Claim.exponent, List.mapM_cons, List.mapM_nil]
  simp [Claim.termValue, List.foldlM]
  rfl

/-- The model's propagation gain pg is at least fi/2 on every axis (the CLT term of the part independent of W), at least
    fi - fo/2 + t when the share of the change built through W^T is t (the coherent term), and exactly fi/2 when no part is
    built. -/
theorem propagationGain_ge {fi fo pg : Exp} {s : Option Exp} (h : propagationGain fi fo s = pure pg) :
    (∀ x, get (fi.smul (1 / 2)) x ≤ get pg x) ∧
    (∀ t, s = some t → ∀ x, get ((fi.sub (fo.smul (1 / 2))).add t) x ≤ get pg x) ∧
    (s = none → pg = fi.smul (1 / 2)) := by
  cases s with
  | none =>
    unfold propagationGain at h
    have h' := congrFun h {}
    simp only [pure, StateT.pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, and_true] at h'
    have e : (LINEAR_INIT_FORWARD.coef 0 "fan_in") = 1 / 2 := by rfl
    simp only [e] at h'
    subst h'
    refine ⟨fun x => le_rfl, fun t ht => (by cases ht), fun _ => rfl⟩
  | some t0 =>
    unfold propagationGain at h
    simp only [] at h
    rw [zdot_exponent_eq, clt_exponent_eq] at h
    have hl : ∀ L : List Exp, (StateT.lift (Except.ok L) : RuleM (List Exp)) = pure L := fun L => rfl
    simp only [hl] at h
    simp only [pure_bind, maxOf, need, maxList, List.cons_append, List.nil_append, List.foldl] at h
    have h' := congrFun h {}
    simp only [pure, StateT.pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, and_true] at h'
    subst h'
    refine ⟨fun x => ?_, fun t ht x => ?_, fun h => (by cases h)⟩
    · simp only [get_max, get_add, get_one, get_smul]
      refine le_max_of_le_right ?_
      simp
    · cases ht
      simp only [get_max, get_add, get_one, get_smul, get_sub]
      refine le_max_of_le_left ?_
      simp
      linarith

/-- With the whole change built (share 0: `Exp.one`, the operator-norm bound's reading) pg is at least both fi/2 and
    fi - fo/2. -/
theorem propagationGain_ge_one {fi fo pg : Exp} (h : propagationGain fi fo (some Exp.one) = pure pg) :
    (∀ x, get (fi.smul (1 / 2)) x ≤ get pg x) ∧ (∀ x, get (fi.sub (fo.smul (1 / 2))) x ≤ get pg x) := by
  obtain ⟨h1, h2, -⟩ := propagationGain_ge h
  refine ⟨h1, fun x => ?_⟩
  have := h2 Exp.one rfl x
  simpa [get_add, get_one] using this

end TensorEngine.Rules.Trained
