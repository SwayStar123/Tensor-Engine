/- Arithmetic of p8's constants (1.1)–(1.4): what the learning-rate bound η ≤ η₀ buys (Lemma 6, (8.4)–(8.11)). -/
import TensorEngine.Proofs.UniformInTime.Adam.Defs

noncomputable section

namespace TensorEngine.UniformInTime.Adam

variable {ε β₁ Y η : ℝ}

private theorem ds_pos (hε : 0 < ε) (hY : 1 ≤ Y) : 0 < Ds ε Y := by
  unfold Ds Rc
  linarith

private theorem alpha_pos (hε : 0 < ε) (hY : 1 ≤ Y) : 0 < alpha ε Y := by
  have := ds_pos hε hY
  unfold alpha
  positivity

private theorem alpha_le (hε : 0 < ε) (hY : 1 ≤ Y) : alpha ε Y ≤ (2 ^ 40 : ℝ)⁻¹ := by
  have hD := ds_pos hε hY
  have : ε ≤ Ds ε Y := by
    unfold Ds Rc
    linarith
  unfold alpha
  rw [mul_div_assoc]
  calc (2 ^ 40 : ℝ)⁻¹ * (ε / Ds ε Y) ≤ (2 ^ 40 : ℝ)⁻¹ * 1 := by
        gcongr
        exact (div_le_one hD).2 this
    _ = _ := mul_one _

private theorem mc_ge (hε : 0 < ε) (hY : 1 ≤ Y) : 4 ≤ Mc ε Y := by
  have h1 := alpha_pos hε hY
  have h2 := alpha_le hε hY
  have : 1 ≤ Y / alpha ε Y := by
    rw [le_div_iff₀ h1]
    have : (2 ^ 40 : ℝ)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (one_le_pow₀ (by norm_num))
    linarith
  unfold Mc
  have := one_le_pow₀ (n := mstar ε Y) this
  linarith

private theorem nu_pos (hε : 0 < ε) (hY : 1 ≤ Y) : 0 < nu ε Y := by
  have := alpha_pos hε hY
  have := mc_ge hε hY
  unfold nu
  apply div_pos <;> linarith

private theorem nu_le (hε : 0 < ε) (hY : 1 ≤ Y) : nu ε Y ≤ (2 ^ 8 : ℝ)⁻¹ := by
  have h1 := alpha_pos hε hY
  have h2 := alpha_le hε hY
  have h3 := mc_ge hε hY
  have : nu ε Y ≤ alpha ε Y / 4 := by
    unfold nu
    exact div_le_div_of_nonneg_left h1.le (by norm_num) h3
  have : (2 ^ 40 : ℝ)⁻¹ ≤ (2 ^ 8 : ℝ)⁻¹ := by norm_num
  linarith

private theorem sbar_pos (hε : 0 < ε) (hY : 1 ≤ Y) : 0 < Sbar ε Y := by
  have := ds_pos hε hY
  have := nu_pos hε hY
  unfold Sbar
  positivity

private theorem lc_ge (hε : 0 < ε) (hY : 1 ≤ Y) : 4 ≤ Lc ε Y := by
  have := sbar_pos hε hY
  unfold Lc
  have : 0 ≤ 2 * Sbar ε Y / ε := by positivity
  linarith

private theorem pc_ge (hε : 0 < ε) (hY : 1 ≤ Y) : 16 ≤ Pc ε Y := by
  have := sbar_pos hε hY
  have := mc_ge hε hY
  unfold Pc
  have : 0 ≤ 2 * Mc ε Y * Sbar ε Y / ε := by positivity
  linarith

private theorem bc_ge (hε : 0 < ε) (hY : 1 ≤ Y) : 1 ≤ Bc ε Y := by
  have := mc_ge hε hY
  have := pc_ge hε hY
  unfold Bc Bf
  nlinarith

private theorem cc_pos (hε : 0 < ε) (hY : 1 ≤ Y) : 0 < Cc ε Y := by
  have hM := mc_ge hε hY
  have hL := lc_ge hε hY
  have hP := pc_ge hε hY
  unfold Cc Cf
  have : 0 ≤ 4 * Pc ε Y ^ 2 * Mc ε Y * Lc ε Y * (Pc ε Y + 1) := by positivity
  have : 0 ≤ Pc ε Y * Mc ε Y * (Mc ε Y + Pc ε Y) := by positivity
  nlinarith [sq_nonneg (Mc ε Y)]

private theorem deltas_pos (hε : 0 < ε) (hY : 1 ≤ Y) : 0 < Deltas ε Y := by
  have := ds_pos hε hY
  have := nu_pos hε hY
  have := cc_pos hε hY
  have := pc_ge hε hY
  unfold Deltas
  refine lt_min one_pos (lt_min ?_ ?_) <;> positivity

/-- Sign and size facts of the constants. -/
theorem consts_pos (hε : 0 < ε) (hY : 1 ≤ Y) :
    0 < Ds ε Y ∧ 0 < alpha ε Y ∧ alpha ε Y ≤ (2 ^ 40 : ℝ)⁻¹ ∧ 4 ≤ Mc ε Y ∧ 0 < nu ε Y ∧ nu ε Y ≤ (2 ^ 8 : ℝ)⁻¹ ∧
      0 < Sbar ε Y ∧ 4 ≤ Lc ε Y ∧ 16 ≤ Pc ε Y ∧ 1 ≤ Bc ε Y ∧ 0 ≤ Cc ε Y ∧ 0 < Deltas ε Y ∧
      Deltas ε Y ≤ 1 ∧ 4 * Ds ε Y / ε ≤ mstar ε Y :=
  ⟨ds_pos hε hY, alpha_pos hε hY, alpha_le hε hY, mc_ge hε hY, nu_pos hε hY, nu_le hε hY, sbar_pos hε hY,
    lc_ge hε hY, pc_ge hε hY, bc_ge hε hY, (cc_pos hε hY).le, deltas_pos hε hY, min_le_left _ _, Nat.le_ceil _⟩

theorem eta0_pos (hε : 0 < ε) (hβ₁ : β₁ < 1) (hY : 1 ≤ Y) : 0 < eta0 ε β₁ Y := by
  have hB := bc_ge hε hY
  have hD := deltas_pos hε hY
  have hb : 0 < b1 β₁ := by
    unfold b1
    linarith
  have hR : 0 < Rc Y := by
    unfold Rc
    linarith
  unfold eta0
  refine lt_min (by positivity) (lt_min ?_ ?_) <;> positivity

/-- p8 Lemma 6's arithmetic: d_* ≤ Δ_* ≤ 1, the secant error is at most ν²/(2D_*), (P + 1) d_* ≤ ν,
    4 η B²/(3 ε) ≤ (1 − β₁)/6, η R ≤ ε 2⁻²⁵, and 0 < λ < 1. -/
theorem eta_consequences (hε : 0 < ε) (hβ₁ : β₁ < 1) (hY : 1 ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y) :
    4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁)) ≤ 1 ∧
    Cc ε Y / ε * Real.sqrt (4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁))) ≤ nu ε Y ^ 2 / (2 * Ds ε Y) ∧
    (Pc ε Y + 1) * (4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁))) ≤ nu ε Y ∧
    4 * η * Bc ε Y ^ 2 / (3 * ε) ≤ (1 - β₁) / 6 ∧
    η * Rc Y ≤ ε * (2 ^ 25 : ℝ)⁻¹ ∧
    0 < lam ε Y η ∧ lam ε Y η < 1 := by
  have hB := bc_ge hε hY
  have hD := deltas_pos hε hY
  have hDs := ds_pos hε hY
  have hC := cc_pos hε hY
  have hν := nu_pos hε hY
  have hP := pc_ge hε hY
  have hb : 0 < 1 - β₁ := by linarith
  have hR : 0 < Rc Y := by
    unfold Rc
    linarith
  have h1 : η ≤ ε * (2 ^ 25 : ℝ)⁻¹ / Rc Y := hη0.trans (min_le_left _ _)
  have h2 : η ≤ ε * b1 β₁ / (8 * Bc ε Y ^ 2) := hη0.trans ((min_le_right _ _).trans (min_le_left _ _))
  have h3 : η ≤ ε * b1 β₁ * Deltas ε Y / (4 * Rc Y * Bc ε Y) :=
    hη0.trans ((min_le_right _ _).trans (min_le_right _ _))
  have hb1 : b1 β₁ = 1 - β₁ := rfl
  rw [hb1] at h2 h3
  have hd : 4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁)) ≤ Deltas ε Y := by
    rw [div_le_iff₀ (by positivity)]
    rw [le_div_iff₀ (by positivity)] at h3
    nlinarith
  have hΔ1 : Deltas ε Y ≤ 1 := min_le_left _ _
  have hΔ2 : Deltas ε Y ≤ (ε * nu ε Y ^ 2 / (2 * Ds ε Y * Cc ε Y)) ^ 2 :=
    (min_le_right _ _).trans (min_le_left _ _)
  have hΔ3 : Deltas ε Y ≤ nu ε Y / (Pc ε Y + 1) :=
    (min_le_right _ _).trans (min_le_right _ _)
  have hR25 : η * Rc Y ≤ ε * (2 ^ 25 : ℝ)⁻¹ := by
    rwa [le_div_iff₀ hR] at h1
  refine ⟨hd.trans hΔ1, ?_, ?_, ?_, hR25, ?_, ?_⟩
  · have hs : Real.sqrt (4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁))) ≤ ε * nu ε Y ^ 2 / (2 * Ds ε Y * Cc ε Y) := by
      calc _ ≤ Real.sqrt (Deltas ε Y) := Real.sqrt_le_sqrt hd
        _ ≤ Real.sqrt ((ε * nu ε Y ^ 2 / (2 * Ds ε Y * Cc ε Y)) ^ 2) := Real.sqrt_le_sqrt hΔ2
        _ = _ := Real.sqrt_sq (by positivity)
    calc Cc ε Y / ε * Real.sqrt _ ≤ Cc ε Y / ε * (ε * nu ε Y ^ 2 / (2 * Ds ε Y * Cc ε Y)) := by gcongr
      _ = _ := by field_simp
  · calc _ ≤ (Pc ε Y + 1) * (nu ε Y / (Pc ε Y + 1)) := mul_le_mul_of_nonneg_left (hd.trans hΔ3) (by positivity)
      _ = _ := by field_simp
  · calc 4 * η * Bc ε Y ^ 2 / (3 * ε) ≤ 4 * (ε * (1 - β₁) / (8 * Bc ε Y ^ 2)) * Bc ε Y ^ 2 / (3 * ε) := by
          gcongr
      _ = (1 - β₁) / 6 := by field_simp; ring
  · unfold lam
    have hν1 : nu ε Y ≤ 1 := (nu_le hε hY).trans (by norm_num)
    have hεD : ε < Ds ε Y := by
      unfold Ds Rc
      linarith
    have hη1 : η ≤ ε := by
      have : η * 1 ≤ η * Rc Y := by
        gcongr
        unfold Rc
        linarith
      have : ε * (2 ^ 25 : ℝ)⁻¹ ≤ ε * 1 := by
        gcongr
        exact inv_le_one_of_one_le₀ (one_le_pow₀ (by norm_num))
      linarith
    have : η * nu ε Y ^ 2 / (2 * Ds ε Y) < 1 := by
      rw [div_lt_one (by positivity)]
      have : nu ε Y ^ 2 ≤ 1 := pow_le_one₀ hν.le hν1
      nlinarith
    linarith
  · unfold lam
    have : 0 < η * nu ε Y ^ 2 / (2 * Ds ε Y) := by positivity
    linarith

/-- The envelope arithmetic of the two phases: (8.4), (8.9)–(8.11). -/
theorem phase_arith (hε : 0 < ε) (hY : 1 ≤ Y) :
    (2 ^ 17 : ℝ) * Ds ε Y * (5 / 4 * alpha ε Y) = 10 * ε * (2 ^ 26 : ℝ)⁻¹ ∧
    Mc ε Y / 2 = 2 * (Y / alpha ε Y) ^ mstar ε Y ∧
    ε * (2 ^ 20 : ℝ)⁻¹ + 2 * Ds ε Y * Y / nu ε Y ^ 2 < Sbar ε Y / 2 ∧
    2 + Sbar ε Y / (2 * ε) < Lc ε Y ∧
    8 + Mc ε Y * Sbar ε Y / (2 * ε) < Pc ε Y := by
  have hDs := ds_pos hε hY
  have hν := nu_pos hε hY
  have hM := mc_ge hε hY
  have hS := sbar_pos hε hY
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold alpha
    field_simp
    norm_num
  · unfold Mc
    ring
  · have : 0 < 2 * Ds ε Y * Y / nu ε Y ^ 2 := by positivity
    have e : Sbar ε Y / 2 = ε / 2 + 2 * Ds ε Y * Y / nu ε Y ^ 2 := by
      unfold Sbar
      field_simp
      ring
    have : ε * (2 ^ 20 : ℝ)⁻¹ < ε / 2 := by
      have : (2 ^ 20 : ℝ)⁻¹ < 1 / 2 := by norm_num
      nlinarith
    linarith
  · unfold Lc
    have : 2 * Sbar ε Y / ε = 4 * (Sbar ε Y / (2 * ε)) := by
      field_simp
      ring
    have : 0 < Sbar ε Y / (2 * ε) := by positivity
    linarith
  · unfold Pc
    have : 2 * Mc ε Y * Sbar ε Y / ε = 4 * (Mc ε Y * Sbar ε Y / (2 * ε)) := by
      field_simp
      ring
    have : 0 < Mc ε Y * Sbar ε Y / (2 * ε) := by positivity
    linarith

end TensorEngine.UniformInTime.Adam
