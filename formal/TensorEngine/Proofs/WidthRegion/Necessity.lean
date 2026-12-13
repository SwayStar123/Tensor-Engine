import TensorEngine.Proofs.WidthRegion.NecCore

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.WidthRegion

lemma missB_anti {a b : ℕ} (h v : ℝ → ℝ) {ε ε' : ℝ} (hε : ε ≤ ε') : missB a b h v ε' ≤ missB a b h v ε :=
  measure_mono fun _ hω => le_trans hε hω

/-- The ratio log(1+γ)/log ν of the width-region condition. -/
def regionRatio (a b : ℕ) : ℝ := Real.log (1 + √((a : ℝ) / b)) / Real.log (min a b : ℕ)

lemma regionRatio_nonneg {a b : ℕ} (ha : 0 < a) (hb : 0 < b) : 0 ≤ regionRatio a b := by
  unfold regionRatio
  refine div_nonneg (Real.log_nonneg ?_) (Real.log_nonneg ?_)
  · have : (0 : ℝ) ≤ √((a : ℝ) / b) := Real.sqrt_nonneg _
    linarith
  · exact_mod_cast Nat.le_min.2 ⟨ha, hb⟩

/-- Tracking in probability of the sign-gate monomials forces the width region. -/
theorem width_necessity {a b : ℕ → ℕ} (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j)
    (hν : Tendsto (fun j => min (a j) (b j)) atTop atTop)
    (h : ∀ n : ℕ, Tendsto (fun j => missB (a j) (b j) hSign (fun x => x ^ (n + 2)) 1) atTop (𝓝 0)) :
    Tendsto (fun j => regionRatio (a j) (b j)) atTop (𝓝 0) := by
  by_contra hnot
  rw [Metric.tendsto_nhds] at hnot
  push_neg at hnot
  obtain ⟨δ, hδ, hfreq⟩ := hnot
  let νr : ℕ → ℝ := fun j => ((min (a j) (b j) : ℕ) : ℝ)
  have hν' : Tendsto νr atTop atTop := tendsto_natCast_atTop_atTop.comp hν
  obtain ⟨c₀, κ, γ₀, B, hc₀, hκ, hcore⟩ := nec_core ⌈1 / δ⌉₊
  set n := ⌈1 / δ⌉₊ with hn
  have hnδ : 1 ≤ δ * ((n : ℝ) + 1) := by
    have : 1 / δ ≤ (n : ℝ) := Nat.le_ceil _
    rw [div_le_iff₀ hδ] at this
    nlinarith
  have hev : ∀ᶠ j in atTop, (B : ℝ) ≤ νr j ∧ max 4 (2 * γ₀) ≤ νr j ^ δ ∧
      2 ^ (n + 1) / κ ≤ √(νr j) ∧ 1 ≤ νr j := by
    have h1 := hν'.eventually_ge_atTop (B : ℝ)
    have h2 := ((tendsto_rpow_atTop hδ).comp hν').eventually_ge_atTop (max 4 (2 * γ₀))
    have h3 := (Real.tendsto_sqrt_atTop.comp hν').eventually_ge_atTop (2 ^ (n + 1) / κ)
    have h4 := hν'.eventually_ge_atTop (1 : ℝ)
    exact (h1.and (h2.and (h3.and h4)))
  have hbad : ∃ᶠ j in atTop, c₀ ≤ (missB (a j) (b j) hSign (fun x => x ^ (n + 2)) 1).toReal := by
    refine (hfreq.and_eventually hev).mono ?_
    rintro j ⟨hj, hB, h4, hsq, h1⟩
    sorry
  have hlim := (ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp (h n)
  have hev2 := (tendsto_order.1 hlim).2 c₀ (by simpa using hc₀)
  obtain ⟨j, hj1, hj2⟩ := (hbad.and_eventually hev2).exists
  simp only [Function.comp_apply] at hj2
  linarith

end TensorEngine.WidthRegion
