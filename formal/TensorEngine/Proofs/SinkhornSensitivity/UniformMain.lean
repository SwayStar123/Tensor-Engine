/- Epsilon-independent constants for column-sum sensitivity. -/
import TensorEngine.Proofs.SinkhornSensitivity.Main
import TensorEngine.Proofs.SinkhornSensitivity.Uniform

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

/-- Uniform upper bound for the second-derivative span. -/
noncomputable def sinkSpanBar (H : ℝ) : ℝ :=
  4 + 8 / (2 / (sinkR (H + 1) + 1) ^ 5)

/-- Uniform upper bound for the second-derivative forcing. -/
noncomputable def sinkForceBar (H : ℝ) : ℝ := 2 + sinkSpanBar H ^ 2 / 4

/-- Uniform upper bound for the second-potential oscillation. -/
noncomputable def sinkVBar (H : ℝ) : ℝ :=
  4 * sinkForceBar H / (2 / (sinkR (H + 1) + 1) ^ 5)

/-- Epsilon-independent prefactor for column sensitivity. -/
noncomputable def sinkC1Bar (H : ℝ) : ℝ :=
  max (2 * sinkR H)
    ((2 * Real.log (sinkR (H + 1) * (sinkR (H + 1) + 2)) +
      (sinkVBar H + 2 * sinkForceBar H) / 2) *
      (4 * sinkR H * (sinkR H + 2)))

/-- The epsilon-dependent sensitivity prefactor is uniformly bounded. -/
theorem sinkC1_le_bar {ε H : ℝ} (hH : 0 ≤ H) (hε : 0 < ε) (hε2 : ε ≤ 1 / 2) :
    sinkC1 ε H ≤ sinkC1Bar H := by
  have hHp : 0 ≤ H + 1 := by linarith
  have hg : 0 < 2 / (sinkR (H + 1) + 1) ^ 5 := by
    have hb : 0 < sinkR (H + 1) + 1 := by rw [sinkR]; positivity
    exact div_pos (by norm_num) (pow_pos hb _)
  have hgap := (sinkGap_ge hHp hε hε2).1
  have hgap0 : 0 < sinkGap ε (H + 1) := lt_of_lt_of_le hg hgap
  have hspan : sinkSecondSpan ε (H + 1) ≤ sinkSpanBar H := by
    rw [sinkSecondSpan, sinkSpanBar]
    simpa [add_comm] using add_le_add_left
      (div_le_div_of_nonneg_left (by norm_num : (0 : ℝ) ≤ 8) hg hgap) 4
  have hspan0 : 0 ≤ sinkSecondSpan ε (H + 1) := by rw [sinkSecondSpan]; positivity
  have hbarspan0 : 0 ≤ sinkSpanBar H := le_trans hspan0 hspan
  have hforce : sinkSecondForce ε (H + 1) ≤ sinkForceBar H := by
    rw [sinkSecondForce, sinkForceBar]
    nlinarith [sq_nonneg (sinkSpanBar H - sinkSecondSpan ε (H + 1))]
  have hforce0 := (sinkV_nonneg ε (H + 1) hgap0).1
  have hbarforce0 : 0 ≤ sinkForceBar H := le_trans hforce0 hforce
  have hv : sinkV ε (H + 1) ≤ sinkVBar H := by
    rw [sinkV, sinkVBar]
    exact div_le_div₀ (mul_nonneg (by norm_num) hbarforce0)
      (mul_le_mul_of_nonneg_left hforce (by norm_num)) hg hgap
  have hD := sinkD_le hHp hε hε2
  have hf := (sinkFloor_ge hH hε hε2).1
  have hR := sinkR_ge_one hH
  have hden1 : 1 / (2 * sinkR H * (sinkR H + 2)) ≤ sinkFloor ε H + ε :=
    le_trans hf (le_add_of_nonneg_right hε.le)
  have hfac : 1 / 2 ≤ 1 - sinkGap ε (H + 1) / 2 := by
    linarith [(sinkGap_ge hHp hε hε2).2]
  have hbasepos : 0 < (1 / (2 * sinkR H * (sinkR H + 2))) * (1 / 2) := by positivity
  have hfloorbase0 : 0 ≤ 1 / (2 * sinkR H * (sinkR H + 2)) := by positivity
  have hflooradd0 : 0 ≤ sinkFloor ε H + ε := le_trans hfloorbase0 hden1
  have hden : (1 / (2 * sinkR H * (sinkR H + 2))) * (1 / 2) ≤
      (sinkFloor ε H + ε) * (1 - sinkGap ε (H + 1) / 2) :=
    mul_le_mul hden1 hfac (by norm_num) hflooradd0
  have hnum : 2 * sinkD ε (H + 1) + sinkM ε H / 2 ≤
      2 * Real.log (sinkR (H + 1) * (sinkR (H + 1) + 2)) +
        (sinkVBar H + 2 * sinkForceBar H) / 2 := by
    dsimp [sinkM]
    linarith
  have hnum0 : 0 ≤ 2 * sinkD ε (H + 1) + sinkM ε H / 2 := by
    have hv0 := (sinkV_nonneg ε (H + 1) hgap0).2
    dsimp [sinkM]
    linarith
  have hbarnum0 : 0 ≤ 2 * Real.log (sinkR (H + 1) * (sinkR (H + 1) + 2)) +
      (sinkVBar H + 2 * sinkForceBar H) / 2 := le_trans hnum0 hnum
  apply max_le_max (le_refl _)
  calc
    (2 * sinkD ε (H + 1) + sinkM ε H / 2) /
        ((sinkFloor ε H + ε) * (1 - sinkGap ε (H + 1) / 2))
        ≤ (2 * Real.log (sinkR (H + 1) * (sinkR (H + 1) + 2)) +
          (sinkVBar H + 2 * sinkForceBar H) / 2) /
          ((1 / (2 * sinkR H * (sinkR H + 2))) * (1 / 2)) :=
      div_le_div₀ hbarnum0 hnum hbasepos hden
    _ = (2 * Real.log (sinkR (H + 1) * (sinkR (H + 1) + 2)) +
          (sinkVBar H + 2 * sinkForceBar H) / 2) *
          (4 * sinkR H * (sinkR H + 2)) := by field_simp; ring

/-- Column sensitivity with a constant independent of epsilon. -/
theorem sinkhorn_column_sensitivity_uniform :
    ∀ H, 0 ≤ H → ∃ C, 0 ≤ C ∧ ∀ (n : ℕ) (ε : ℝ) (K : ℕ)
      (Z E : Fin n → Fin n → ℝ) (j : Fin n), 1 ≤ n → 0 < ε → ε ≤ 1 / 2 →
      1 ≤ K → (∀ a b, |Z a b| ≤ H) → (∀ a b, |E a b| ≤ 1) →
      ∃ d : ℝ, HasDerivAt (fun s : ℝ => ∑ i, Ops.sinkhorn K ε
        (fun a b => Z a b + s * E a b) i j) d 0 ∧
        |d| ≤ ε * C * (1 - 1 / (sinkR (H + 1) + 1) ^ 5) ^ (K - 1) := by
  intro H hH
  refine ⟨sinkC1Bar H, ?_, ?_⟩
  · rw [sinkC1Bar]
    exact le_max_of_le_left (mul_nonneg (by norm_num) (Real.exp_pos _).le)
  intro n ε K Z E j hn hε hε2 hK hZ hE
  obtain ⟨d, hd, hb⟩ := sinkhorn_column_sensitivity hn hε (by linarith) hH hZ hE K hK j
  refine ⟨d, hd, le_trans hb ?_⟩
  have hc := sinkC1_le_bar hH hε hε2
  have hg := (sinkGap_ge (by linarith : 0 ≤ H + 1) hε hε2).1
  have hgap1 := (sinkGap_ge (by linarith : 0 ≤ H + 1) hε hε2).2
  have hleft : 0 ≤ 1 - sinkGap ε (H + 1) / 2 := by linarith
  have hfactor : 1 - sinkGap ε (H + 1) / 2 ≤
      1 - 1 / (sinkR (H + 1) + 1) ^ 5 := by
    have heq : (2 / (sinkR (H + 1) + 1) ^ 5) / 2 =
        1 / (sinkR (H + 1) + 1) ^ 5 := by ring
    linarith
  have hpow := pow_le_pow_left₀ hleft hfactor (K - 1)
  have hC0 : 0 ≤ sinkC1Bar H := by
    rw [sinkC1Bar]
    exact le_max_of_le_left (mul_nonneg (by norm_num) (Real.exp_pos _).le)
  exact mul_le_mul (mul_le_mul_of_nonneg_left hc hε.le) hpow
    (pow_nonneg hleft _) (mul_nonneg hε.le hC0)

#print axioms sinkC1_le_bar
#print axioms sinkhorn_column_sensitivity_uniform

end TensorEngine.SinkhornSensitivity
