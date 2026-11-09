/- What `splitForward` (`Rules/SplitForward.lean`, `solve._forward`) needs of the real quantities (`SplitHyp`); its
   soundness is `SplitBasic.lean`. -/
import TensorEngine.Proofs.RuleCheck.BridgeHyp
import TensorEngine.Rules.SplitForward

namespace TensorEngine.Rules

open Exp Claims

/-- With no split, `splitForward` is `forward`. -/
theorem splitForward_nil (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) :
    splitForward {} op xs p ctx = forward op xs p ctx := by
  simp [splitForward, readings, Reading.inputs]

/-- `qIn` with a reading's substituted inputs at the quantities `qs` (one per substitution, in order). -/
def substQ (subst : List (Nat × Exp)) (qs : List (ℝ → ℝ)) (qIn : List (ℝ → ℝ)) : List (ℝ → ℝ) :=
  (subst.zip qs).foldl (fun ys iq => ys.set iq.1.1 iq.2) qIn

/-- What `splitForward` needs: with no split, the op's forward hypotheses (`FwdHyp`); with one, per reading the real
    quantities its substituted inputs stand for (each bounded by solve's scale for it: an own component's, a write's
    identical part's), the op's forward hypotheses at those inputs in the reading's context, and the output at most a
    constant times the readings' outputs' sum: the split's decomposition (claims.LINEAR_INIT_COHERENT for an own
    component, claims.SUM_OF_MEAN_PLUS_NOISE for writes; `SplitClaims.lean`). -/
def SplitHyp (A : Finset String) (r : String → ℝ) (sp : Split) (op : OpInfo) (p : Option ParamScales) (ctx : Ctx)
    (qIn : List (ℝ → ℝ)) (qy : ℝ → ℝ) : Prop :=
  match sp.own, sp.means with
  | none, none => FwdHyp A r op p ctx qIn qy
  | _, _ => ∃ (qs : List (List (ℝ → ℝ) × (ℝ → ℝ))) (K : ℝ),
      List.Forall₂ (fun (rd : Reading) (q : List (ℝ → ℝ) × (ℝ → ℝ)) =>
        List.Forall₂ (fun qi (im : Nat × Exp) => Upper A r qi im.2) q.1 rd.subst ∧
          FwdHyp A r op p rd.ctx (substQ rd.subst q.1 qIn) q.2 ∧ Nonneg q.2) (readings sp op ctx) qs ∧
      ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qs.map fun q => q.2 N).sum

end TensorEngine.Rules
