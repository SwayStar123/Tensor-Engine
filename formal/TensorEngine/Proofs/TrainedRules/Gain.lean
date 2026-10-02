/- The model's propagation gain (`propagationGain`, the engine's `rules.propagation_gain`) under every assumption but
   'independent' dominates the operator-norm gain's exponent: for ANY fan-in fi and fan-out fo, the value pg it
   returns satisfies pg >= fi/2 and pg >= fi - fo/2 on every axis (it is their componentwise max). With
   `OpNorm.lean` this says the spectral reading is an upper bound for the action of a random init matrix on any
   vector, however it was built (e.g. by backpropagation through the matrix itself). Under 'independent' the model
   returns fi/2 only, which falls below fi - fo/2 exactly when fi > fo. -/
import TensorEngine.Proofs.RuleCheck.LinkMlp2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

/-- The exponent reading of claims.TRANSPOSE_REUSE_ACTION at the arguments `propagationGain` passes. -/
theorem transpose_exponent_eq (fi fo : Exp) :
    TRANSPOSE_REUSE_ACTION.exponent [("sigma", Exp.one), ("fan_in", fi), ("fan_out", fo), ("dx", Exp.one),
      ("factor", Exp.one)]
      = StateT.lift (Except.ok [((((Exp.one.add Exp.one).add fi).add (fo.smul (-1 / 2))).add Exp.one).add Exp.one,
        (((Exp.one.add Exp.one).add (fi.smul (1 / 2))).add Exp.one).add Exp.one]) := by
  have e : (if (-1 / 2 : Rat) = 1 then fo else smul (-1 / 2) fo) = smul (-1 / 2) fo := by
    rw [if_neg (by norm_num)]
  simp only [TRANSPOSE_REUSE_ACTION, Claim.exponent, List.mapM_cons, List.mapM_nil]
  simp [Claim.termValue, List.foldlM, e]
  rfl

/-- Under any assumption but `delta_propagation = "independent"`, the model's propagation gain pg is at least fi/2 and at
    least fi - fo/2 on every axis. -/
theorem propagationGain_ge {fi fo pg : Exp} {a : Assumptions} (ha : (a.deltaPropagation == "independent") = false)
    (h : propagationGain fi fo a = pure pg) :
    (∀ x, get (fi.smul (1 / 2)) x ≤ get pg x) ∧ (∀ x, get (fi.sub (fo.smul (1 / 2))) x ≤ get pg x) := by
  unfold propagationGain at h
  rw [ha, transpose_exponent_eq] at h
  have hl : ∀ L : List Exp, (StateT.lift (Except.ok L) : RuleM (List Exp)) = pure L := fun L => rfl
  rw [hl] at h
  simp only [Bool.false_eq_true, ite_false, pure_bind, maxOf, need, maxList, List.foldl] at h
  have h' := congrFun h {}
  simp only [pure, StateT.pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, and_true] at h'
  subst h'
  refine ⟨fun x => ?_, fun x => ?_⟩
  · simp only [get_max, get_add, get_one, get_smul]
    refine le_max_of_le_right ?_
    simp
  · simp only [get_max, get_add, get_one, get_smul, get_sub]
    refine le_max_of_le_left ?_
    simp
    linarith
end TensorEngine.Rules.Trained
