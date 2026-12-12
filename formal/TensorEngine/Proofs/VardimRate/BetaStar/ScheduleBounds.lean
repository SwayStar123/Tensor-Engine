import TensorEngine.Proofs.VardimRate.StretchedSchedule
import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses
import TensorEngine.Proofs.VardimRate.BalancedTracking

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- An eventual balanced-box estimate makes the tail summable along the ratio schedule. -/
theorem box_tail_summable {β : ℝ} (hβ : 0 < β) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ β)))
    (bad : (C → ℕ) → ℝ≥0∞) (hf : ∀ k, bad k ≠ ∞)
    (hb : ∀ R ≥ (1 : ℝ), ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ k,
      Balanced k R (minDim k) → N ≤ minDim k →
      bad k ≤ ENNReal.ofReal (K * Real.exp (-(a * (minDim k : ℝ) ^ β)))) :
    (∑' m, bad (n m)) ≠ ∞ := by
  obtain ⟨R, _, _, he⟩ := eventually_balanced_minDim hρ hn
  have hR : 1 ≤ R := by
    obtain ⟨m, hm⟩ := he.exists
    exact hm.1.R_one_le
  obtain ⟨K, hK, a, ha, N, htail⟩ := hb R hR
  obtain ⟨j, _, hshift⟩ := summable_minDim_of_ratio hβ hρ n hn hw
  have hs : Summable (fun m => Real.exp (-(a * (minDim (n m) : ℝ) ^ β))) :=
    (summable_nat_add_iff j).mp (hshift a ha)
  have hsmall := hs.tendsto_atTop_zero.eventually
    (Iio_mem_nhds (Real.exp_pos (-(a * (N : ℝ) ^ β))))
  refine tsum_ne_top_of_eventually_le (b := fun m =>
    ENNReal.ofReal (K * Real.exp (-(a * (minDim (n m) : ℝ) ^ β)))) (fun m => hf (n m)) ?_ ?_
  · filter_upwards [he, hsmall] with m hm h
    apply htail _ hm.1
    by_contra! hlt
    exact (not_le_of_gt (Real.exp_lt_exp.mp h)) (neg_le_neg (mul_le_mul_of_nonneg_left
      (Real.rpow_le_rpow (Nat.cast_nonneg _) (Nat.cast_le.mpr hlt.le) hβ.le) ha.le))
  · exact (hs.mul_left K).tsum_ofReal_ne_top

end TensorEngine.VardimReal.BetaStar
