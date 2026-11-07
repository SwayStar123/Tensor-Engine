/- The part of `Proofs/RuleCheck/LinkBundles.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal.Elementwise
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.OpsReal.GeluTanh
import TensorEngine.Proofs.RuleCheck.ConcreteDeepBasic
import TensorEngine.Proofs.RuleCheck.Link5Basic
import TensorEngine.Proofs.RuleCheck.Link7

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

theorem CQ_nonneg_all {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) :
    Nonneg (CQ Ω n X D).1 ∧ ∀ c, Nonneg (chq (CQ Ω n X D) c) :=
  ⟨EQ_nonneg n X, CQ_nonneg n X D⟩

/-- The activations claims.ACT_LIPSCHITZ covers that vanish at zero. -/
theorem actFn_zero (f : String)
    (hf : f = "relu" ∨ f = "tanh" ∨ f = "silu" ∨ f = "gelu" ∨ f = "identity" ∨ f = "relu6" ∨ f = "hardswish" ∨
      f = "gelu_tanh" ∨ f = "sin" ∨ f = "abs") : actFn f 0 = 0 := by
  rcases hf with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> unfold actFn <;>
    simp [Ops.relu, Ops.tanhAct, Ops.silu, Ops.gelu_real, Ops.geluTanh_real, Ops.absAct_real]

/-- The stream's change, as `solve._propagate` routes it: the input's prop change through the init maps (prop), its
    prop_grown, shared and local changes through the grown maps (prop_grown); none in shared and local. -/
def streamChg {n : ℝ → ℕ} (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ
  | 2 => DX 2
  | 3 => fun N ω i => DX 3 N ω i + DX 0 N ω i + DX 1 N ω i
  | _ => fun _ _ _ => 0

/-- `StreamClaims` for the stream's start (the identity on the embedding): its forward value is its input, and its
    real change, the sum of the input's channel changes, is carried in the propagated channels: the prop change as is,
    the others' sum at most 3 times their mean squares (ms of a sum of three). -/
theorem streamClaims_of_real {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hDX : ∀ c, MsInt Ω n (DX c)) :
    StreamClaims A r (CQ Ω n X DX) (CQ Ω n X (streamChg DX)) := by
  have hz : ∀ N, EQ Ω n (fun _ _ _ => (0 : ℝ)) N = 0 := fun N => by unfold EQ; simp [Ops.meanSquare_eq]
  refine ⟨CQ Ω n X DX, 3, fun N _ => rfl, fun c N _ => le_rfl, ⟨CQ_nonneg n X DX, EQ_nonneg n _, EQ_nonneg n _⟩,
    fun N _ => ⟨hz N, hz N⟩, fun N hN => ?_, fun N _ => ?_⟩
  · have := EQ_nonneg n (DX 2) N hN
    change EQ Ω n (DX 2) N ≤ 3 * EQ Ω n (DX 2) N
    linarith
  · exact EQ_add3_le (DX 3) (DX 0) (DX 1) (hDX 3) (hDX 0) (hDX 1) N

end TensorEngine.Rules
