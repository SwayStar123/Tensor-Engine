/- The part of `Proofs/RuleCheck/LinkBundles.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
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

theorem CQ_nonneg4 {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) :
    Nonneg (CQ Ω n X D).1 ∧ Nonneg (CQ Ω n X D).2.1 ∧ Nonneg (CQ Ω n X D).2.2.1 ∧ Nonneg (CQ Ω n X D).2.2.2 :=
  ⟨EQ_nonneg n X, EQ_nonneg n (D 0), EQ_nonneg n (D 1), EQ_nonneg n (D 2)⟩

theorem actFn_zero (f : String) (hf : f = "relu" ∨ f = "tanh" ∨ f = "silu" ∨ f = "gelu") : actFn f 0 = 0 := by
  rcases hf with rfl | rfl | rfl | rfl <;> unfold actFn <;> simp [Ops.relu, Ops.tanhAct, Ops.silu, Ops.gelu_real]

/-- The stream's change: all of it in the prop channel, the sum of its input's channel changes. -/
def streamChg {n : ℝ → ℕ} (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ
  | 2 => fun N ω i => DX 0 N ω i + DX 1 N ω i + DX 2 N ω i
  | _ => fun _ _ _ => 0

/-- `StreamClaims` for the stream's start (the identity on the embedding): its forward value is its input, and its
    real change, the sum of the input's channel changes, is carried in the prop channel, at most 3 times the sum of
    the channels' mean squares (ms of a sum of three). -/
theorem streamClaims_of_real {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hDX : ∀ c, MsInt Ω n (DX c)) :
    StreamClaims A r (CQ Ω n X DX) (CQ Ω n X (streamChg DX)) := by
  have hz : ∀ N, EQ Ω n (fun _ _ _ => (0 : ℝ)) N = 0 := fun N => by unfold EQ; simp [Ops.meanSquare_eq]
  refine ⟨CQ Ω n X DX, 3, fun N _ => rfl, fun c N _ => le_rfl, ⟨EQ_nonneg n _, EQ_nonneg n _, EQ_nonneg n _,
    EQ_nonneg n _⟩, fun N _ => ⟨hz N, hz N⟩, fun N _ => ?_⟩
  exact EQ_add3_le (DX 0) (DX 1) (DX 2) (hDX 0) (hDX 1) (hDX 2) N

end TensorEngine.Rules
