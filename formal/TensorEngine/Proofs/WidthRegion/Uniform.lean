import TensorEngine.Proofs.WidthRegion.ProgramMiss

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi)
open TensorEngine.VardimReal.Forward (PosProfile)

noncomputable section

namespace TensorEngine.WidthRegion

/-- Schedule-free rates on the program: class a for all widths, class b once (1 + γ)^m ≤ ν, with ν = min(a, b). -/
def TwoUseUniform : Prop :=
  ∀ h f v : ℝ → ℝ, PolyBdd h → PolyBdd f → PolyBdd v → ∀ ε : ℝ, 0 < ε → ∀ t : ℕ, 1 ≤ t →
    (∃ K : ℝ, 0 ≤ K ∧ ∀ n : PosProfile (Fin 2),
      programMiss h n 0 f ε ≤ ENNReal.ofReal (K / ((min (n.1 0) (n.1 1) : ℕ) : ℝ) ^ t)) ∧
    ∃ (K : ℝ) (m N₀ : ℕ), 0 ≤ K ∧ ∀ n : PosProfile (Fin 2), N₀ ≤ min (n.1 0) (n.1 1) →
      (1 + √((n.1 0 : ℝ) / n.1 1)) ^ m ≤ ((min (n.1 0) (n.1 1) : ℕ) : ℝ) →
      programMiss h n 1 v ε ≤ ENNReal.ofReal (K / ((min (n.1 0) (n.1 1) : ℕ) : ℝ) ^ t)

lemma twoUseUniform : TwoUseUniform := by
  intro h f v hh hf hv ε hε t ht
  refine ⟨?_, ?_⟩
  · obtain ⟨hfm, C, p, hC⟩ := hf
    have hC0 := nonneg_of_growth hC
    refine ⟨((4 * (t : ℝ)) ^ (2 * t) * ((2 * C) ^ (2 * t) * 2 ^ (p * (2 * t)) * kap (p * (2 * t)))) /
      ε ^ (2 * t), ?_, fun n => ?_⟩
    · have := kap_nonneg (p * (2 * t))
      positivity
    have ha := n.2 0
    have hb := n.2 1
    rw [programMiss_zero n hh.1 hfm, missA_eq hb hfm]
    refine (class_tail (s := t) hfm hC (by omega) hε ha).trans (ENNReal.ofReal_le_ofReal ?_)
    have hν : (0 : ℝ) < ((min (n.1 0) (n.1 1) : ℕ) : ℝ) := Nat.cast_pos.2 (lt_min ha hb)
    have hνa : ((min (n.1 0) (n.1 1) : ℕ) : ℝ) ≤ (n.1 0 : ℝ) := Nat.cast_le.2 (min_le_left _ _)
    have hK : 0 ≤ (4 * (t : ℝ)) ^ (2 * t) * ((2 * C) ^ (2 * t) * 2 ^ (p * (2 * t)) * kap (p * (2 * t))) := by
      have := kap_nonneg (p * (2 * t))
      positivity
    rw [div_div]
    exact div_le_div_of_nonneg_left hK (by positivity)
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hν.le hνa t) (by positivity))
  · have hh' := hh
    obtain ⟨hhm, Ch, ph, hhC⟩ := hh
    obtain ⟨hvm, Cv, pv, hvC⟩ := hv
    rcases (varCoeff_nonneg h).eq_or_lt with h0 | hpos
    · refine ⟨0, 0, 1, le_rfl, fun n hN _ => ?_⟩
      rw [programMiss_one n hh' hvm, missB_zero_var (lt_of_lt_of_le one_pos (hN.trans (min_le_left _ _)))
        (lt_of_lt_of_le one_pos (hN.trans (min_le_right _ _))) hhm hvm hhC h0.symm hε]
      exact bot_le
    · obtain ⟨K, m, N₀, hK, hmain⟩ := classB_rate hhm hvm hhC hvC hpos hε ht
      exact ⟨K, m, N₀, hK, fun n hN hm => by
        rw [programMiss_one n hh' hvm]
        exact hmain (n.1 0) (n.1 1) hN hm⟩

end TensorEngine.WidthRegion
