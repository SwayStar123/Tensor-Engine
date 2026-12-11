-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderControl

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Uniform comparison after the remainder induction. -/
theorem remainder_compare (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (K : P.Radii R) (M : ℝ) :
    ∃ A > (0 : ℝ), ∀ (n : C → ℕ), Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (B δ Y : ℝ), 0 < δ → δ ≤ 1 →
      P.Good n x p q (K.radius P.T) M δ Y →
      ∀ J : P.Fitted n x p K B δ Y (exponent P.depth p (P.outDegree p q)),
        P.ApproxEquations (VardimRate.minimumRatios n) J.θ (A * δ) ∧
        |P.average n x.1 - P.rowMean P.testClass (P.rowTest J.θ)| ≤ A * δ := by
  have hpl : MomentTransfer := pl_average_error
  sorry

/-- The deterministic conclusions of Lemma 5 (first error zero; output and Gram anchoring). -/
structure Decomposition (n : C → ℕ) (x : P.Sample n) (p : ℕ) (K : P.Radii R) (B δ Y : ℝ)
    (β : ℝ) where
  fitConstant : ℝ
  fit : P.Fitted n x p K fitConstant δ Y β
  equations : P.ApproxEquations (VardimRate.minimumRatios n) fit.θ (B * δ)
  test_error : |P.average n x.1 - P.rowMean P.testClass (P.rowTest fit.θ)| ≤ B * δ

/-- The remainder induction (2.4)–(2.10), applied pointwise on the good event. -/
theorem decompose (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) :
    ∃ B > (0 : ℝ), ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
    ∃ c₀ > (0 : ℝ), c₀ ≤ 1 ∧ ∃ N : ℕ, ∀ n, Balanced n R (minDim n) → N ≤ minDim n →
    ∀ x, let Y := c₀ * (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q)
    P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.Decomposition n x p K B δ Y
      (exponent P.depth p (P.outDegree p q))) := by
  obtain ⟨B, _, hfit⟩ := P.fit_remainder p q hp hD R hR K M hM
  obtain ⟨A, hA, hcompare⟩ := P.remainder_compare p q hp R K M
  refine ⟨A, hA, ?_⟩
  intro δ hδ hδ1
  obtain ⟨c₀, hc₀, hc₁, N, h⟩ := hfit δ hδ hδ1
  refine ⟨c₀, hc₀, hc₁, N, ?_⟩
  intro n hn hN x
  dsimp only
  intro hg
  obtain ⟨J⟩ := h n hn hN x hg
  obtain ⟨heq, htest⟩ := hcompare n hn x _ δ _ hδ hδ1 hg J
  exact ⟨⟨B, J, heq, htest⟩⟩

end TensorEngine.VardimReal.BetaStar.Program
