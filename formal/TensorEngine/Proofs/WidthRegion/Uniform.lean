import TensorEngine.Proofs.WidthRegion.Rates

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

/-- Schedule-free rates: class a for all widths, class b once (1 + γ)^m ≤ ν, with ν = min(a, b). -/
def TwoUseUniform : Prop :=
  ∀ h f v : ℝ → ℝ, PolyBdd h → PolyBdd f → PolyBdd v → ∀ ε : ℝ, 0 < ε → ∀ t : ℕ, 1 ≤ t →
    (∃ K : ℝ, 0 ≤ K ∧ ∀ a b : ℕ, 0 < a → 0 < b →
      missA a b f ε ≤ ENNReal.ofReal (K / ((min a b : ℕ) : ℝ) ^ t)) ∧
    ∃ (K : ℝ) (m N₀ : ℕ), 0 ≤ K ∧ ∀ a b : ℕ, N₀ ≤ min a b →
      (1 + √((a : ℝ) / b)) ^ m ≤ ((min a b : ℕ) : ℝ) →
      missB a b h v ε ≤ ENNReal.ofReal (K / ((min a b : ℕ) : ℝ) ^ t)

lemma twoUseUniform : TwoUseUniform := by
  intro h f v hh hf hv ε hε t ht
  refine ⟨?_, ?_⟩
  · obtain ⟨hfm, C, p, hC⟩ := hf
    have hC0 := nonneg_of_growth hC
    refine ⟨((4 * (t : ℝ)) ^ (2 * t) * ((2 * C) ^ (2 * t) * 2 ^ (p * (2 * t)) * kap (p * (2 * t)))) /
      ε ^ (2 * t), ?_, fun a b ha hb => ?_⟩
    · have := kap_nonneg (p * (2 * t))
      positivity
    rw [missA_eq hb hfm]
    refine (class_tail (s := t) hfm hC (by omega) hε ha).trans (ENNReal.ofReal_le_ofReal ?_)
    have hν : (0 : ℝ) < ((min a b : ℕ) : ℝ) := Nat.cast_pos.2 (lt_min ha hb)
    have hνa : ((min a b : ℕ) : ℝ) ≤ (a : ℝ) := Nat.cast_le.2 (min_le_left _ _)
    have hK : 0 ≤ (4 * (t : ℝ)) ^ (2 * t) * ((2 * C) ^ (2 * t) * 2 ^ (p * (2 * t)) * kap (p * (2 * t))) := by
      have := kap_nonneg (p * (2 * t))
      positivity
    rw [div_div]
    exact div_le_div_of_nonneg_left hK (by positivity)
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hν.le hνa t) (by positivity))
  · obtain ⟨hhm, Ch, ph, hhC⟩ := hh
    obtain ⟨hvm, Cv, pv, hvC⟩ := hv
    rcases (varCoeff_nonneg h).eq_or_lt with h0 | hpos
    · refine ⟨0, 0, 1, le_rfl, fun a b hN _ => ?_⟩
      rw [missB_zero_var (lt_of_lt_of_le one_pos (hN.trans (min_le_left _ _)))
        (lt_of_lt_of_le one_pos (hN.trans (min_le_right _ _))) hhm hvm hhC h0.symm hε]
      exact bot_le
    · exact classB_rate hhm hvm hhC hvC hpos hε ht

end TensorEngine.WidthRegion
