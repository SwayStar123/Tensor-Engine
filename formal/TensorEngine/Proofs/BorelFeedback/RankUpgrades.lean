-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Cutoff
import TensorEngine.Proofs.BorelFeedback.Step
import TensorEngine.Proofs.BorelFeedback.Terminal
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded limLaw zRow)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Tail, probability, and almost-sure upgrades from a rate restricted to a prefix event. -/
def RankUpgrades (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  (P.badRate k (fun _ => P.rankEventᶜ) → TestRate P (fun _ => Set.univ) F ∧ ASLimit.{u} P F) ∧
  (Tendsto (fun n => matsLaw M n (P.run n k ⁻¹' P.rankEventᶜ)) atTop (𝓝 0) →
    ∀ ε > 0, Tendsto (fun n => matsLaw M n (P.run n k ⁻¹' {G | ε ≤ |P.stat F G - P.center F|}))
      atTop (𝓝 0)) ∧
  ∀ {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ), Coupled μ W →
    (∀ᵐ w ∂μ, ∀ᶠ n in atTop, P.run n k (W n w) ∈ P.rankEvent) →
    ∀ᵐ w ∂μ, Tendsto (fun n => P.stat F (P.run n k (W n w))) atTop (𝓝 (P.center F))

lemma rank_quantitative_upgrade (h : Standing P K) {F : Row K × Row L → ℝ} (hmF : Measurable F)
    (hr : TestRate P (fun _ => P.rankEvent) F) (hs : ScalarRate (k := K) P (fun _ => P.rankEvent))
    (he : P.badRate K (fun _ => P.rankEventᶜ)) :
    TestRate P (fun _ => Set.univ) F ∧ ASLimit.{u} P F := by
  sorry

lemma rank_probability_upgrade {F : Row K × Row L → ℝ}
    (hr : TestRate P (fun _ => P.rankEvent) F)
    (he : Tendsto (fun n => matsLaw M n (P.run n K ⁻¹' P.rankEventᶜ)) atTop (𝓝 0)) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n (P.run n K ⁻¹' {G | ε ≤ |P.stat F G - P.center F|}))
      atTop (𝓝 0) := by
  sorry

lemma rank_eventual_upgrade {F : Row K × Row L → ℝ}
    (hr : TestRate P (fun _ => P.rankEvent) F)
    {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W)
    (he : ∀ᵐ w ∂μ, ∀ᶠ n in atTop, P.run n K (W n w) ∈ P.rankEvent) :
    ∀ᵐ w ∂μ, Tendsto (fun n => P.stat F (P.run n K (W n w))) atTop (𝓝 (P.center F)) := by
  sorry

lemma prefix_rank_upgrades (h : Standing P K) {F : Row K × Row L → ℝ} (hmF : Measurable F)
    (hr : TestRate P (fun _ => P.rankEvent) F) (hs : ScalarRate (k := K) P (fun _ => P.rankEvent)) :
    RankUpgrades.{u} P F :=
  ⟨rank_quantitative_upgrade h hmF hr hs, rank_probability_upgrade hr, rank_eventual_upgrade hr⟩

end TensorEngine.BorelFeedback
