import TensorEngine.Proofs.VardimPL.Master
import TensorEngine.Proofs.VardimRate.BalancedProfile

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [Fintype C] [Nonempty C]

/-- Fill unused width indices so the real-ratio theorem can be applied with its own index as denominator. -/
theorem extend_profiles_at_minima {n : ℕ → C → ℕ} {ρ : C → ℝ}
    (hN : StrictMono fun j => profileMinimum (n j)) (hρ : ∀ c, 0 < ρ c)
    (hr : Tendsto (fun j => minimumRatios (n j)) atTop (𝓝 ρ)) :
    ∃ a : ℕ → C → ℕ, (∀ j, a (profileMinimum (n j)) = n j) ∧
      ∀ c, Tendsto (fun m => (a m c : ℝ) / m) atTop (𝓝 (ρ c)) := by
  sorry

/-- Compactness tests uniformity on subsequences with increasing minima and a positive ratio limit (P72 R1). -/
theorem uniform_of_balanced_subsequences {R : ℝ} (hR : 1 ≤ R) (g : (C → ℕ) → ℝ)
    (h : ∀ (n : ℕ → C → ℕ) (ρ : C → ℝ), (∀ j, Balanced (n j) R (profileMinimum (n j))) →
      StrictMono (fun j => profileMinimum (n j)) → (∀ c, 0 < ρ c) →
      Tendsto (fun j => minimumRatios (n j)) atTop (𝓝 ρ) →
      Tendsto (fun j => g (n j)) atTop (𝓝 0)) {ε : ℝ} (hε : 0 < ε) :
    ∃ N₀ : ℕ, ∀ n : C → ℕ, Balanced n R (profileMinimum n) → N₀ ≤ profileMinimum n → |g n| < ε := by
  sorry

variable [DecidableEq C] (S : Spec C) {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}

/-- The L¹ clause of the real-ratio theorem controls the signed finite-width means along the extracted profiles. -/
theorem mean_tendsto_at_minima (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (c : C) {n : ℕ → C → ℕ} {ρ : C → ℝ} (hN : StrictMono fun j => profileMinimum (n j))
    (hρ : ∀ c, 0 < ρ c) (hr : Tendsto (fun j => minimumRatios (n j)) atTop (𝓝 ρ)) :
    Tendsto (fun j => ∫ W, executedAverage S (n j) c ψ W ∂law S (n j)) atTop
      (𝓝 (S.realLimit ρ c ψ)) := by
  -- Fill the unused indices so the real-ratio theorem uses the minimum as denominator at each insertion.
  obtain ⟨a, ha, har⟩ := extend_profiles_at_minima hN hρ hr
  let A (m : ℕ) := executedAverage S (a m) c ψ
  let ℓ := S.realLimit ρ c ψ
  obtain ⟨hint, hL1⟩ := (netsor_master_vardim_real_pl S P c ψ hψ ρ hρ a har).2.2 1 le_rfl
  simp only [pow_one] at hint hL1
  have hmean : Tendsto (fun m => ∫ W, A m W ∂law S (a m)) atTop (𝓝 ℓ) := by
    refine Metric.tendsto_nhds.2 fun ε hε => ?_
    filter_upwards [hint, (tendsto_order.1 hL1).2 ε hε] with m hm hsmall
    -- The integrable absolute deviation from the constant gives integrability of the average.
    have hc : Continuous (A m) := continuous_empiricalAverage S (N := a m) P hψ.continuous c
    have hA : Integrable (A m) (law S (a m)) := by
      refine integrable_of_norm_sub_le hc.aestronglyMeasurable (integrable_const ℓ) hm ?_
      exact Eventually.of_forall fun W => by
        simpa only [Real.norm_eq_abs] using (abs_sub_comm ℓ (A m W)).le
    -- Center inside the probability integral to bound the mean error by the L¹ error.
    have hsub : (∫ W, A m W - ℓ ∂law S (a m)) = (∫ W, A m W ∂law S (a m)) - ℓ := by
      rw [integral_sub hA (integrable_const ℓ), integral_const, probReal_univ, one_smul]
    rw [Real.dist_eq, ← hsub]
    exact abs_integral_le_integral_abs.trans_lt hsmall
  -- Restrict the extended sequence of means to the prescribed minima.
  exact (hmean.comp hN.tendsto_atTop).congr fun j =>
    congrArg (fun b : C → ℕ => ∫ W, executedAverage S b c ψ W ∂law S b) (ha j)

/-- P72 R1 gives a qualitative onset for (45), uniform even at ratios where a regression rank changes. -/
theorem balanced_mean_bias (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) :
    ∃ N₀ : ℕ, ∀ n : C → ℕ, Balanced n R (profileMinimum n) → N₀ ≤ profileMinimum n →
      |(∫ W, executedAverage S n c ψ W ∂law S n) - S.realLimit (minimumRatios n) c ψ| < ε := by
  refine uniform_of_balanced_subsequences hR
    (fun n => (∫ W, executedAverage S n c ψ W ∂law S n) - S.realLimit (minimumRatios n) c ψ) ?_ hε
  intro n ρ _ hN hρ hr
  have hmean := mean_tendsto_at_minima S P hψ c hN hρ hr
  have hlim := (S.realLimit_pl_continuousAt P c ψ hψ ρ hρ).tendsto.comp hr
  simpa only [Function.comp_apply, sub_self] using hmean.sub hlim

end TensorEngine.VardimRate
