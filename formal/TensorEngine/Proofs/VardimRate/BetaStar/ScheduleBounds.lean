-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses
import TensorEngine.Proofs.VardimRate.BalancedTracking

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Specialize the existing ratio-summation machinery to an eventual balanced-box bound. -/
theorem box_tail_summable {β : ℝ} (hβ : 0 < β) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ β)))
    (bad : (C → ℕ) → ℝ≥0∞) (hf : ∀ k, bad k ≠ ∞)
    (hb : ∀ R ≥ (1 : ℝ), ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ k,
      Balanced k R (minDim k) → N ≤ minDim k →
      bad k ≤ ENNReal.ofReal (K * Real.exp (-(a * (minDim k : ℝ) ^ β)))) :
    (∑' m, bad (n m)) ≠ ∞ := by
  obtain ⟨R, κ, hκ, he⟩ := eventually_balanced_minDim hρ hn
  have hR : 1 ≤ R := by
    obtain ⟨m, hm⟩ := he.exists
    exact hm.1.R_one_le
  obtain ⟨K, hK, a, ha, N, htail⟩ := hb R hR
  let c := a * κ ^ β
  have hc : 0 < c := mul_pos ha (Real.rpow_pos_of_pos hκ _)
  have hsmall : ∀ᶠ m in atTop, Real.exp (-(1 * w m ^ β)) < Real.exp (-((N / κ : ℝ)^β)) :=
    (hw 1 zero_lt_one).tendsto_atTop_zero.eventually (Iio_mem_nhds (Real.exp_pos _))
  refine tsum_ne_top_of_eventually_le (b := fun m =>
    ENNReal.ofReal (K * Real.exp (-(c * w m ^ β)))) (fun m => hf (n m)) ?_ ?_
  · filter_upwards [he, hsmall] with m hm hs
    obtain ⟨hbox, hwm, hmin⟩ := hm
    have hN : N ≤ minDim (n m) := by
      by_contra! hlt
      have hcast : (minDim (n m) : ℝ) < N := Nat.cast_lt.mpr hlt
      have hwN : w m ≤ (N : ℝ) / κ :=
        (le_div_iff₀ hκ).2 (by linarith [hmin])
      have hpow := Real.rpow_le_rpow hwm.le hwN hβ.le
      have := Real.exp_lt_exp.mp hs
      linarith
    refine (htail _ hbox hN).trans (ENNReal.ofReal_le_ofReal ?_)
    apply mul_le_mul_of_nonneg_left _ hK.le
    apply Real.exp_le_exp.mpr
    apply neg_le_neg
    change a * κ ^ β * w m ^ β ≤ a * (minDim (n m) : ℝ) ^ β
    rw [mul_assoc, ← Real.mul_rpow hκ.le hwm.le]
    exact mul_le_mul_of_nonneg_left
      (Real.rpow_le_rpow (mul_nonneg hκ.le hwm.le) hmin hβ.le) ha.le
  · change (∑' m, ENNReal.ofReal (K * Real.exp (-(c * w m ^ β)))) ≠ ∞
    simp_rw [ENNReal.ofReal_mul hK.le]
    rw [ENNReal.tsum_mul_left]
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top ((hw c hc).tsum_ofReal_ne_top)

/-- Normalize a local lower bound to the unit-prefactor interface of the existing converse. -/
theorem normalize_lower (P : Program C) {ε β a : ℝ} (n : ℕ → C → ℕ)
    (h : LocalLower P β a ε) (hf : (∑' m, P.tail ε (n m)) ≠ ∞) :
    ∃ (bad : (C → ℕ) → ℝ≥0∞) (N : ℕ), (∑' m, bad (n m)) ≠ ∞ ∧
      ∀ k, (∀ c, 0 < k c) → N ≤ k P.testClass →
        ENNReal.ofReal (Real.exp (-(a * (k P.testClass : ℝ) ^ β))) ≤ bad k := by
  obtain ⟨k, hk, N, ht⟩ := h
  let c := ENNReal.ofReal k
  have hc : c ≠ 0 := (ENNReal.ofReal_pos.mpr hk).ne'
  have hct : c ≠ ∞ := ENNReal.ofReal_ne_top
  refine ⟨fun w => c⁻¹ * P.tail ε w, N, ?_, ?_⟩
  · rw [ENNReal.tsum_mul_left]
    exact ENNReal.mul_ne_top (ENNReal.inv_ne_top.mpr hc) hf
  · intro w hw hN
    let v := Real.exp (-(a * (w P.testClass : ℝ) ^ β))
    have hv : c * ENNReal.ofReal v ≤ P.tail ε w := by
      rw [← ENNReal.ofReal_mul hk.le]
      exact ht w hw hN
    calc
      ENNReal.ofReal v = c⁻¹ * (c * ENNReal.ofReal v) := by
        exact (ENNReal.inv_mul_cancel_left hc hct).symm
      _ ≤ _ := mul_le_mul' le_rfl hv

end TensorEngine.VardimReal.BetaStar
