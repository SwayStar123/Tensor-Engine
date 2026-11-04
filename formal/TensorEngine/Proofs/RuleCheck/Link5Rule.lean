/- The part of `Proofs/RuleCheck/Link5.lean` with the results about the rule model's records and helpers. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.ChannelBridgeRule
import TensorEngine.Proofs.RuleCheck.Link5Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

section Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

theorem EQ_stepIn (n : ℝ → ℕ) (step : ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 4) :
    EQ Ω n (stepIn step c) = muQ (EQ Ω n step) c := by
  match c with
  | 0 => rfl
  | 1 => exact EQ_zero n
  | 2 => exact EQ_zero n
  | 3 => exact EQ_zero n

end Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- An offset: its change is the input's (claims.ADD_BOUND, b = c fixed). -/
theorem deltaHyp_offset_of_claim {op : OpInfo} (hk : op.kind = "offset") {p : Option ParamScales} {ctx : Ctx}
    {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ)
    (cst : ℝ) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => Ops.offsetBy (X N ω i) cst) fun c N ω i =>
        Ops.offsetBy (X N ω i + DX c N ω i) cst - Ops.offsetBy (X N ω i) cst) :=
  DeltaHyp.passthrough (Or.inr (Or.inr (Or.inr hk))) (fun c => CQ_nonneg n X DX c) 1 (fun c N _ => by
    simp only [chq_CQ, one_mul]
    have he : (fun N (ω : Ω N) (i : Fin (n N)) => Ops.offsetBy (X N ω i + DX c N ω i) cst
        - Ops.offsetBy (X N ω i) cst) = DX c := by
      funext N ω i; simp [Ops.offsetBy]
    rw [he])

end TensorEngine.Rules
