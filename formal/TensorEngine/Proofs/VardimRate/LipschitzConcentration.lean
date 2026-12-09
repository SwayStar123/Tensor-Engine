/- P444 §4 item 5 (A Thm 1.1(1), Thm 1.5; B Thm T1.A1(1), T1.B1): Lipschitz programs (degree 0) with transposes and
   moment feedback and a Lipschitz test. At `p = pf = 0` the clipped surrogate's Lipschitz constant `H (1 + U)^e / √ν`
   has `e = 0`, so the unclipped average composed with the spectral projection is `H / √ν`-Lipschitz; Gaussian
   concentration gives `exp (-a ν ε²)` around its mean, the operator tail `exp (-2ν)` covers the projection, and
   `feedback_balanced_mean_bias` anchors the mean at the moving limit. -/
import TensorEngine.Proofs.Poincare.Concentration
import TensorEngine.Proofs.VardimRate.BalancedBias
import TensorEngine.Proofs.VardimRate.StretchedWitness

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal ProgramsModes

variable {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ}

omit [DecidableEq C] in
/-- Gaussian concentration on the raw weight space of a profile. -/
theorem gaussian_seed_concentration (n : C → ℕ) {F : (WIdx S n → ℝ) → ℝ} {D u : ℝ} (hD : 0 < D) (hu : 0 ≤ u)
    (hF : ∀ W W', |F W - F W'| ≤ D * Real.sqrt (∑ i, (W i - W' i) ^ 2)) :
    law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * u ^ 2 / (Real.pi ^ 2 * D ^ 2)))) := by
  sorry

variable [Fintype C] [Nonempty C] {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ}

/-- For a Lipschitz program the average composed with the spectral projection is `H / √ν`-Lipschitz throughout a
    balanced box. -/
theorem projectedAverage_lipschitz (P : FeedbackPLProgram S T L 0) (hf : Limits.PseudoLipschitz f Lf 0) (c : C) :
    ∃ H : ℝ, 0 < H ∧ ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ W W',
      |classAverage S T c N f (projectedWeights S N R W) - classAverage S T c N f (projectedWeights S N R W')| ≤
        H / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  sorry

/-- P444 §4 item 5, Lipschitz programs with transposes and feedback and a Lipschitz test: on a balanced box the
    deviation from the moving limit has probability `K exp (-a ν min(ε², 1))` for `ν ≥ N₀(ε)`, `a` and `K`
    independent of `ε`. -/
theorem vardim_lipschitz_balanced_rate (P : FeedbackPLProgram S T L 0) (hf : Limits.PseudoLipschitz f Lf 0)
    (hR : 1 ≤ R) (c : C) :
    ∃ a > (0 : ℝ), ∃ K : ℝ, 0 ≤ K ∧ ∀ ε, 0 < ε → ∃ N₀ : ℕ, ∀ n : C → ℕ,
      Balanced n R (minDim n) → N₀ ≤ minDim n →
      law S n {W | ε ≤ |classAverage S T c n f W - S.classRowLimit T (minimumRatios n) c f|} ≤
        ENNReal.ofReal (K * Real.exp (-(a * minDim n * min (ε ^ 2) 1))) := by
  sorry

/-- P444 §4 item 5, the iff (A Thm 1.5, B Thm T1.B1): on a ratio schedule, every Lipschitz program with transposes
    and feedback, under every Lipschitz test and every coupling, converges a.s. to its class-row limit at `ρ` iff
    `Σ exp (-a w) < ∞` for every `a > 0`. Necessity is W1 (`g = A 1`, test `x`) under the product coupling. -/
theorem vardim_lipschitz_stretched_iff {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    (∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m))) ↔
      ∀ (S : Spec C) (T : ℕ) (L : ℝ), FeedbackPLProgram S T L 0 →
        ∀ (f : (Fin (T + T) → ℝ) → ℝ) (Lf : ℝ), Limits.PseudoLipschitz f Lf 0 → ∀ (c : C)
        {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ),
        (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = law S (n m)) →
        ∀ᵐ ω ∂μ, Tendsto (fun m => classAverage S T c (n m) f (W m ω)) atTop (𝓝 (S.classRowLimit T ρ c f)) := by
  sorry

end TensorEngine.VardimRate
