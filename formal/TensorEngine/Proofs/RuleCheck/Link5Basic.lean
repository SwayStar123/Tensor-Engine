/- The part of `Proofs/RuleCheck/Link5.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Ops.ElementwiseVjp
import TensorEngine.Ops.GeluTanh
import TensorEngine.OpsReal.Gates
import TensorEngine.OpsReal.Gelu
import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic
import TensorEngine.Proofs.RuleCheck.Link3Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

section Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- The change quantities of a random tensor X with channel changes D: forward E ms X, then E ms D c per channel. -/
noncomputable def CQ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (D : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) : ChangeQ :=
  (EQ Ω n X, EQ Ω n (D 0), EQ Ω n (D 1), EQ Ω n (D 2), EQ Ω n (D 3))

theorem chq_CQ (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 4) :
    chq (CQ Ω n X D) c = EQ Ω n (D c) := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | 3 => rfl

theorem CQ_fst (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) :
    (CQ Ω n X D).1 = EQ Ω n X := rfl

theorem CQ_nonneg (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 4) :
    Nonneg (chq (CQ Ω n X D) c) := by
  rw [chq_CQ]; exact EQ_nonneg n (D c)

/-- The parameter's step in channel c: the step in the shared channel, none (zero) in the others. -/
def stepIn {β : Type} [Zero β] (step : β) : Fin 4 → β
  | 0 => step
  | _ => 0

theorem EQ_zero (n : ℝ → ℕ) : EQ Ω n (fun _ _ _ => (0 : ℝ)) = fun _ => 0 := by
  funext N; unfold EQ; simp [Ops.meanSquare_eq]

end Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- The executed activation (`Ops`, over ℝ) of each covered `fn`. -/
@[simp] noncomputable def actOp : String → Option (ℝ → ℝ)
  | "relu" => some Ops.relu
  | "tanh" => some Ops.tanhAct
  | "sigmoid" => some Ops.sigmoid
  | "hardsigmoid" => some Ops.hardSigmoid
  | "silu" => some Ops.silu
  | "gelu" => some Ops.gelu
  | "gelu_tanh" => some Ops.geluTanh
  | "hardswish" => some Ops.hardswish
  | "relu6" => some Ops.relu6
  | "sin" => some Ops.Scalar.sin
  | "softplus" => some Ops.softplus
  | "sqrt_softplus" => some Ops.sqrtSoftplus
  | "bounded_decay" => some Ops.boundedDecay
  | "abs" => some Ops.absAct
  | "exp" => some Ops.Scalar.exp
  | "sqrt" => some Ops.sqrtAct
  | "identity" => some id
  | _ => none

/-- The executed activation named `f` (`actOp`), the identity for an uncovered `f`. -/
noncomputable def actFn (f : String) : ℝ → ℝ := (actOp f).getD id

end TensorEngine.Rules
