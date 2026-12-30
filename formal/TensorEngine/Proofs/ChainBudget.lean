/- Two corollaries of the chain's regimes (`ChainBound.lean`): the contractive bound as an invariant, and the
   near-identity bound under a budget on the per-step excess. -/
import TensorEngine.Proofs.ChainBound

namespace TensorEngine.Chain

open Finset

variable {ρ a : ℕ → ℝ} {T : ℕ}

/-- Contractive, as an invariant: a property monotone in its bound that holds at A and passes from d to r d + A holds
    at A / (1 - r) at every step. -/
theorem contractive_invariant {P : ℕ → ℝ → Prop} {r A : ℝ} (hr : 0 ≤ r) (hr1 : r < 1) (hA : 0 ≤ A)
    (hmono : ∀ t d d', d ≤ d' → P t d → P t d') (h0 : P 0 A) (hs : ∀ t d, P t d → P (t + 1) (r * d + A)) (t : ℕ) :
    P t (A / (1 - r)) := by
  have hresp : ∀ t, P t (response (fun _ => r) (fun _ => A) t) := fun t => by
    induction t with
    | zero => simpa [response_zero] using h0
    | succ t ih => simpa only [response_succ] using hs t _ ih
  exact hmono t _ _ (contractive (fun _ => ⟨hr, le_rfl⟩) hr1 (fun _ => ⟨hA, le_rfl⟩)) (hresp t)

/-- Near-identity with a budget (‖A_t‖ ≤ 1 + q_t, Σ_{t<T} q_t ≤ c): at most e^c times the marginal bound. -/
theorem near_identity_budget {q : ℕ → ℝ} {c : ℝ} (hq : ∀ t, 0 ≤ q t) (hρ : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ 1 + q t)
    (hc : ∑ t ∈ range T, q t ≤ c) (ha : ∀ t, 0 ≤ a t) :
    response ρ a T ≤ Real.exp c * ∑ t ∈ range (T + 1), a t :=
  (near_identity hq hρ ha).trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 hc) (sum_nonneg fun t _ => ha t))

end TensorEngine.Chain
