-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderStep

open MeasureTheory
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Row fit with the additional normalized estimates needed by output comparisons. -/
structure Fitted (n : C → ℕ) (x : P.Sample n) (p : ℕ) (K : P.Radii R) (B δ Y β : ℝ)
    extends P.RawFit n x p K B Y P.T where
  g_normalized : ∀ t : Fin P.T,
    ‖P.gError n x θ t‖ / Real.sqrt (n (P.spec.outputClass t)) ≤ δ
  g_moment : ∀ (r : ℕ), 2 ≤ r → ∀ t : Fin P.T,
    (r : ℝ) * ((p+1 : ℕ) ^ (P.rank t / 2) : ℝ) * β ≤ 2 →
    lpAvg r (fun i => (P.gError n x θ t).ofLp ⟨P.spec.outputClass t, i⟩) ≤ δ
  h_normalized : ∀ t : Fin P.T, ‖P.hError n x θ t‖ / Real.sqrt (n (P.spec.inputClass t)) ≤ δ

/-- Pick the small constant in the width scale to obtain all normalized errors. -/
theorem normalized_fit_cutoff (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (K : P.Radii R) (B : ℝ) (hB : 0 < B) (δ : ℝ) (hδ : 0 < δ) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ c₀ > (0 : ℝ), c₀ ≤ 1 ∧ ∃ N : ℕ, ∀ (n : C → ℕ),
      Balanced n R (minDim n) → N ≤ minDim n →
      let Y := c₀ * (minDim n : ℝ) ^ β
      1 ≤ Y ∧ ∀ (x : P.Sample n), P.RawFit n x p K B Y P.T → Nonempty (P.Fitted n x p K B δ Y β) := by
  have hn := @lpAvg_le_euclidean
  sorry

/-- The inductive row fit before the final population comparisons. -/
theorem fit_remainder (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) :
    ∃ B > (0 : ℝ), ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
    ∃ c₀ > (0 : ℝ), c₀ ≤ 1 ∧ ∃ N : ℕ, ∀ n, Balanced n R (minDim n) → N ≤ minDim n →
    ∀ x, let Y := c₀ * (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q)
    P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.Fitted n x p K B δ Y (exponent P.depth p (P.outDegree p q))) := by
  obtain ⟨B, hB, hraw⟩ := P.fit_raw p q hp hD R hR K M hM
  refine ⟨B, hB, ?_⟩
  intro δ hδ hδ1
  obtain ⟨c₀, hc₀, hc₁, N, hcut⟩ := P.normalized_fit_cutoff p q hp hD R K B hB δ hδ
  refine ⟨c₀, hc₀, hc₁, N, ?_⟩
  intro n hn hN x
  dsimp only
  intro hg
  obtain ⟨hY, h⟩ := hcut n hn hN
  obtain ⟨J⟩ := hraw n hn x δ _ hδ hδ1 hY
    (mul_le_of_le_one_left (Real.rpow_nonneg (by positivity) _) hc₁) hg
  exact h x J

end TensorEngine.VardimReal.BetaStar.Program
