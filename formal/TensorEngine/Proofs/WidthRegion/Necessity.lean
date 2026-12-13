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
    have haj := ha j
    have hbj := hb j
    set ν := νr j with hνdef
    have hratio : δ ≤ regionRatio (a j) (b j) := by
      rw [Real.dist_eq, sub_zero, abs_of_nonneg (regionRatio_nonneg haj hbj)] at hj
      exact hj
    have hν4 : 4 ≤ ν ^ δ := (le_max_left _ _).trans h4
    have hν1 : 1 < ν := by
      by_contra hle
      have := Real.rpow_le_one (by linarith) (not_lt.1 hle) hδ.le
      linarith
    have hlogν : 0 < Real.log ν := Real.log_pos hν1
    set γ := √((a j : ℝ) / b j) with hγdef
    have hγ0 : 0 ≤ γ := Real.sqrt_nonneg _
    have hlog : δ * Real.log ν ≤ Real.log (1 + γ) := by
      have := (le_div_iff₀ hlogν).1 hratio
      exact this
    have hpow : ν ^ δ ≤ 1 + γ := by
      rw [Real.rpow_def_of_pos (by linarith)]
      calc Real.exp (Real.log ν * δ) ≤ Real.exp (Real.log (1 + γ)) := by
            apply Real.exp_le_exp.2
            linarith
        _ = 1 + γ := Real.exp_log (by linarith)
    have hγ2 : ν ^ δ / 2 ≤ γ := by linarith
    have hγ3 : 2 ≤ γ := by linarith
    have hγ₀ : γ₀ ≤ γ := by
      have : 2 * γ₀ ≤ ν ^ δ := (le_max_right _ _).trans h4
      linarith
    have hbj' : (0 : ℝ) < b j := Nat.cast_pos.2 hbj
    have hab : 4 * (b j : ℝ) ≤ a j := by
      have : (4 : ℝ) ≤ (a j : ℝ) / b j := by
        have : γ ^ 2 = (a j : ℝ) / b j := Real.sq_sqrt (by positivity)
        nlinarith
      rwa [le_div_iff₀ hbj'] at this
    have hba : b j ≤ a j := by
      have : (b j : ℝ) ≤ a j := by linarith
      exact_mod_cast this
    have hmin : min (a j) (b j) = b j := Nat.min_eq_right hba
    have hνb : ν = (b j : ℝ) := by
      rw [hνdef]
      simp only [νr, hmin]
    have hBb : B ≤ b j := by
      have : (B : ℝ) ≤ b j := hνb ▸ hB
      exact_mod_cast this
    have hc := hcore (a j) (b j) hBb hba hγ₀
    have hε1 : 1 ≤ κ * γ ^ (n + 1) / √(b j : ℝ) := by
      have hsqν : 0 < √ν := Real.sqrt_pos.2 (by linarith)
      have h1 : (ν ^ δ / 2) ^ (n + 1) ≤ γ ^ (n + 1) := pow_le_pow_left₀ (by positivity) hγ2 _
      have h2 : ν ≤ (ν ^ δ) ^ (n + 1) := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
        calc ν = ν ^ (1 : ℝ) := (Real.rpow_one ν).symm
          _ ≤ ν ^ (δ * ((n + 1 : ℕ) : ℝ)) :=
            Real.rpow_le_rpow_of_exponent_le hν1.le (by
              push_cast
              exact hnδ)
      have h3 : ν / 2 ^ (n + 1) ≤ γ ^ (n + 1) := by
        refine le_trans ?_ h1
        rw [div_pow]
        exact div_le_div_of_nonneg_right h2 (by positivity)
      have h4' : 1 ≤ κ * √ν / 2 ^ (n + 1) := by
        rw [le_div_iff₀ (by positivity)]
        have := (div_le_iff₀ hκ).1 hsq
        linarith
      rw [hνb] at hsqν h3 h4'
      calc (1 : ℝ) ≤ κ * √(b j : ℝ) / 2 ^ (n + 1) := h4'
        _ = κ * ((b j : ℝ) / 2 ^ (n + 1)) / √(b j : ℝ) := by
            field_simp
            rw [Real.sq_sqrt hbj'.le]
        _ ≤ κ * γ ^ (n + 1) / √(b j : ℝ) := by
            gcongr
    exact hc.trans (ENNReal.toReal_mono (measure_ne_top _ _) (missB_anti _ _ hε1))
  have hlim := (ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp (h n)
  have hev2 := (tendsto_order.1 hlim).2 c₀ (by simpa using hc₀)
  obtain ⟨j, hj1, hj2⟩ := (hbad.and_eventually hev2).exists
  simp only [Function.comp_apply] at hj2
  linarith

end TensorEngine.WidthRegion
