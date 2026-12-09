/- P444 Cor 1.4 / Cor T1.9: a stretched rate gives complete convergence, hence a.s. convergence under every coupling,
   on every profile sequence with `Σ exp (-a (min n)^β) < ∞` for every `a > 0`; on a ratio schedule this is
   `Σ exp (-a w^β) < ∞` for every `a > 0`. -/
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.Stretched

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [Fintype C] [Nonempty C]

/-- A stretched rate is summable along positive profiles whose `exp (-a (min n)^β)` are summable for every `a > 0`. -/
theorem StretchedBound.tsum_ne_top {β : ℝ} {bad : (C → ℕ) → ℝ≥0∞} (hb : StretchedBound β bad) (n : ℕ → C → ℕ)
    (hpos : ∀ m c, 0 < n m c) (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * (minDim (n m) : ℝ) ^ β))) :
    (∑' m, bad (n m)) ≠ ∞ := by
  sorry

/-- On a ratio schedule `n / w → ρ > 0`, summable `exp (-a w^β)` for every `a > 0` give summable
    `exp (-a (min n)^β)` for every `a > 0` along the eventually positive tail of the schedule. -/
theorem summable_minDim_of_ratio {β : ℝ} (hβ : 0 < β) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ)
    {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ β))) :
    ∃ N : ℕ, (∀ m c, 0 < n (m + N) c) ∧
      ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * (minDim (n (m + N)) : ℝ) ^ β)) := by
  sorry

variable [DecidableEq C] (S : Spec C) {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}

/-- P444 §4 item 4, sufficiency on any profile sequence: forward moment-free programs converge a.s. under every
    coupling when `Σ exp (-a (min n)^β) < ∞` for every `a > 0`, `β` the class-sharp forward exponent. -/
theorem vardim_forward_stretched_as (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (n : ℕ → C → ℕ) (hpos : ∀ m b, 0 < n m b)
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * (minDim (n m) : ℝ) ^ forwardExponent T p pψ)))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage S (n m) (execute S (n m) (W m ω) T) c ψ)
      atTop (𝓝 (S.realLimit (fun _ => 1) c ψ)) := by
  sorry

/-- The ratio-schedule form: `Σ exp (-a w^β) < ∞` for every `a > 0`, no monotonicity. -/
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
