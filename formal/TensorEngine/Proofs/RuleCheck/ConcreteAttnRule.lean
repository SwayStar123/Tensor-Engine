/- The part of `Proofs/RuleCheck/ConcreteAttn.lean` with the results about the rule model's records and helpers. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.ChannelBridgeRule
import TensorEngine.Proofs.RuleCheck.ConcreteRule

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem pureLike_alignedGain (size : Exp) (how : String) : PureLike (alignedGain size how) := by
  unfold alignedGain
  have := pureLike_sumGains
  pl_tac
  all_goals exact this _ _ _

theorem pureLike_valueChangeGains (size : Exp) (a : Assumptions) : PureLike (valueChangeGains size a) := by
  unfold valueChangeGains
  have := pureLike_sumGains
  pl_tac
  all_goals exact this _ _ _

/-! ### per op kind: the claims on the real quantities -/

/-- An RMS norm with a gain (scale σ, step μ): claims.RMS_NORM_OUTPUT (forward); its change per channel: the
    relative change of the input through the gain (`qrel c`, the claim's two readings: relative, `hrel1`, or
    saturated, `hrel2`), plus the gain's step (shared channel). -/
def NormClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) (σ μ : Exp) : Prop :=
  ∃ (qg qmu : ℝ → ℝ) (qrel : Fin 4 → ℝ → ℝ) (K K1 K2 : ℝ), Upper A r qg σ ∧ Upper A r qmu μ ∧
    (Nonneg qg ∧ Nonneg qmu ∧ ∀ c, Nonneg (qrel c) ∧ Nonneg (chq qx c)) ∧
    (Nonneg qy.2.1 ∧ Nonneg qy.2.2.1 ∧ Nonneg qy.2.2.2.1 ∧ Nonneg qy.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N ≤ K * qg N) ∧
    (∀ c (N : ℝ), 1 ≤ N → qrel c N * qx.1 N ≤ K1 * (qg N * chq qx c N)) ∧
    (∀ c (N : ℝ), 1 ≤ N → qrel c N ≤ K2 * qg N) ∧
    ∀ c (N : ℝ), 1 ≤ N → chq qy c N ≤ qrel c N + muQ qmu c N

end TensorEngine.Rules
