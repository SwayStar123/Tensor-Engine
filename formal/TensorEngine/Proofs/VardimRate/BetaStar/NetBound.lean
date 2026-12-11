-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Rows

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} (P : Program C)

/-- Uniform deviation on a parameter ball follows from pointwise tails on an internal net. -/
theorem measure_uniform_of_net {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (F : Ω → P.Params → ℝ) (E : Set Ω) (S : Finset P.Params) {K ε L δ u : ℝ}
    (hL : 0 ≤ L) (hδ : L*ε+u ≤ δ)
    (hbound : ∀ ψ ∈ S, ψ.Bounded K)
    (hcover : ∀ θ : P.Params, θ.Bounded K → ∃ ψ ∈ S, θ.gap ψ < ε)
    (hlip : ∀ x ∉ E, ∀ θ ψ : P.Params, θ.Bounded K → ψ.Bounded K → |F x θ-F x ψ| ≤ L*θ.gap ψ)
    (b : ℝ≥0∞) (htail : ∀ ψ ∈ S, μ {x | u ≤ |F x ψ|} ≤ b) :
    μ {x | ∃ θ : P.Params, θ.Bounded K ∧ δ < |F x θ|} ≤ μ E + S.card*b := by
  classical
  have hsub : {x | ∃ θ : P.Params, θ.Bounded K ∧ δ < |F x θ|} ⊆
      E ∪ ⋃ ψ ∈ S, {x | u ≤ |F x ψ|} := by
    intro x hx
    by_cases hE : x ∈ E
    · exact Or.inl hE
    · obtain ⟨θ,hθ,hF⟩ := hx
      obtain ⟨ψ,hψ,hε⟩ := hcover θ hθ
      have hDiff := (hlip x hE θ ψ hθ (hbound ψ hψ)).trans
        (mul_le_mul_of_nonneg_left hε.le hL)
      have htri : |F x θ| ≤ |F x θ-F x ψ| +|F x ψ| := by
        simpa only [sub_add_cancel] using abs_add_le (F x θ-F x ψ) (F x ψ)
      have hb : u ≤ |F x ψ| := by linarith only [hDiff,htri,hF,hδ]
      exact Or.inr (Set.mem_iUnion.2 ⟨ψ,Set.mem_iUnion.2 ⟨hψ,hb⟩⟩)
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add le_rfl ?_))
  refine (measure_biUnion_finset_le S _).trans ?_
  calc
    _ ≤ ∑ _ψ ∈ S, b := sum_le_sum htail
    _ = _ := by rw [sum_const,nsmul_eq_mul]

end TensorEngine.VardimReal.BetaStar.Program
