/- P444 Cor 1.4 / Cor T1.9: a stretched rate gives complete convergence, hence a.s. convergence under every coupling,
   on every ratio schedule with `Σ exp (-a w^β) < ∞` for every `a > 0`. -/
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.Stretched

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [Fintype C] [Nonempty C]

/-- Along a ratio schedule `n / w → ρ > 0` the stretched rate at the minimum width is summable when every
    `exp (-a w^β)` is. Bounded masses cover the profiles before every class is positive. -/
theorem StretchedBound.tsum_ne_top_of_ratio {β : ℝ} (hβ : 0 < β) {bad : (C → ℕ) → ℝ≥0∞}
    (hb : StretchedBound β bad) (hbad : ∀ n, bad n ≤ 1) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ)
    {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ β))) :
    (∑' m, bad (n m)) ≠ ∞ := by
  sorry

variable [DecidableEq C] (S : Spec C) {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}

/-- P444 §4 item 4, sufficiency: forward moment-free programs converge a.s. under every coupling on every ratio
    schedule with `Σ exp (-a w^β) < ∞` for every `a > 0`, `β` the sharp forward exponent. -/
theorem vardim_forward_stretched_as_of_ratio (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ forwardExponent T p pψ)))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage S (n m) (execute S (n m) (W m ω) T) c ψ)
      atTop (𝓝 (S.realLimit (fun _ => 1) c ψ)) := by
  sorry

end TensorEngine.VardimReal
