/- The exact cumulative-product limit for positive decoupled-decay factors. -/
import TensorEngine.Generated.Schedules

open Filter Finset

namespace TensorEngine.SchedDecay

theorem identity : decoupled_decay_product_limit_identity := by
  intro c K a hc ha
  dsimp only
  let mass := fun n ↦ ∑ k ∈ range (K n), -Real.log (1 - c * a n k)
  let shrink := fun n ↦ ∏ k ∈ range (K n), (1 - c * a n k)
  have hfactor : ∀ n k, k ∈ range (K n) → 0 < 1 - c * a n k := by
    intro n k hk
    exact sub_pos.mpr (ha n k (mem_range.mp hk)).2
  have hexact : ∀ n, shrink n = Real.exp (-mass n) := by
    intro n
    simp only [shrink, mass]
    rw [← Finset.sum_neg_distrib]
    simp only [neg_neg]
    rw [Real.exp_sum]
    exact Finset.prod_congr rfl fun k hk ↦ (Real.exp_log (hfactor n k hk)).symm
  refine ⟨hexact, ?_, ?_, ?_⟩
  · intro hmass
    change Tendsto shrink atTop (nhds 1)
    rw [show shrink = fun n ↦ Real.exp (-mass n) by funext n; exact hexact n]
    change Tendsto (fun n ↦ Real.exp (-(∑ k ∈ range (K n), -Real.log (1 - c * a n k)))) atTop (nhds 1)
    have ht : Tendsto (Real.exp ∘ fun n ↦ -(∑ k ∈ range (K n), -Real.log (1 - c * a n k)))
        atTop (nhds 1) := by
      simpa using (Real.continuous_exp.tendsto _).comp hmass.neg
    exact ht.congr' (Eventually.of_forall fun _ ↦ rfl)
  · intro L hL hmass
    refine ⟨?_, Real.exp_pos _, ?_⟩
    · change Tendsto shrink atTop (nhds (Real.exp (-L)))
      rw [show shrink = fun n ↦ Real.exp (-mass n) by funext n; exact hexact n]
      exact (Real.continuous_exp.tendsto _).comp hmass.neg
    · rw [Real.exp_lt_one_iff]
      linarith
  · intro hmass
    change Tendsto shrink atTop (nhds 0)
    rw [show shrink = fun n ↦ Real.exp (-mass n) by funext n; exact hexact n]
    exact Real.tendsto_exp_atBot.comp (Filter.tendsto_neg_atTop_atBot.comp hmass)

end TensorEngine.SchedDecay
