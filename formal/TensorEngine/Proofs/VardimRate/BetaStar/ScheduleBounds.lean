import TensorEngine.Proofs.VardimRate.StretchedSchedule

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C]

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
  exact complete_of_upper (width := fun m => minDim (n m)) (K := K) N (fun x => a * (x : ℝ) ^ β)
    (fun _ _ h => mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (Nat.cast_nonneg _) (Nat.cast_le.mpr h) hβ.le) ha.le)
    (fun m => hf (n m)) ((summable_nat_add_iff j).mp (hshift a ha))
    (he.mono fun m hm => htail (n m) hm.1)

end TensorEngine.VardimReal.BetaStar
