/- Soundness of `splitForward` (`Rules/Split.lean`, `solve._forward`): the op's forward hypotheses per reading of the
   split (`SplitHyp`) give the split's terms' max as an upper bound of the output. -/
import TensorEngine.Proofs.RuleCheck.BridgeGraph
import TensorEngine.Rules.Split

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- With no split, `splitForward` is `forward`. -/
theorem splitForward_nil (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) :
    splitForward {} op xs p ctx = forward op xs p ctx := by
  sorry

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

/-- `splitForward` on sound inputs: when its checks hold, its terms' max bounds the output (`SplitHyp`). -/
theorem splitForward_sound (hr : ∀ a, 0 ≤ r a) {sp : Split} {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hyp : SplitHyp A r sp op p ctx qIn qy) {xs : List Exp}
    (hxs : List.Forall₂ (fun q e => Upper A r q e) qIn xs) {ts : List Exp} {eff : Effects}
    (h : (splitForward sp op xs p ctx).run {} = .ok (ts, eff)) (hreq : ∀ b ∈ eff.requires, b.1.le b.2 = true)
    {m : Exp} (hm : maxList ts = some m) : Upper A r qy m := by
  sorry

end TensorEngine.Rules
