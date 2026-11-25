import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.BalancedBias
import TensorEngine.Proofs.VardimRate.BalancedConcentration
import TensorEngine.Proofs.VardimRate.RateSummability

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C)
    {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}

/-- P72 Theorem 1(1) uniformly tracks the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ,
      Balanced n R (minDim n) →
      law S n {W | ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨K, hK, htail⟩ := balanced_centered_rate S P hψ hR c (half_pos hε) s
  obtain ⟨N₀, hbias⟩ := balanced_mean_bias S P hψ hR c (half_pos hε)
  let D : ℝ := (max 1 N₀ : ℕ)
  have hD : 0 ≤ D := Nat.cast_nonneg _
  refine ⟨K + D ^ s, add_nonneg hK (pow_nonneg hD s), fun n hbox => ?_⟩
  let a := (minDim n : ℝ) ^ (-(s : ℤ))
  have ha : 0 ≤ a := zpow_nonneg (Nat.cast_nonneg _) _
  by_cases hlarge : N₀ ≤ minDim n
  · have hb := hbias n hbox hlarge
    refine (measure_mono ?_).trans ((htail n (minDim n) hbox).trans ?_)
    · intro W hW
      let m := ∫ W', executedAverage S n c ψ W' ∂law S n
      change ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ| at hW
      change ε / 2 ≤ |executedAverage S n c ψ W - m|
      change |m - S.realLimit (minimumRatios n) c ψ| < ε / 2 at hb
      linarith [abs_sub_le (executedAverage S n c ψ W) m (S.realLimit (minimumRatios n) c ψ)]
    · apply ENNReal.ofReal_le_ofReal
      exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (pow_nonneg hD s)) ha
  · have hND : (minDim n : ℝ) ≤ D := by
      change (minDim n : ℝ) ≤ ((max 1 N₀ : ℕ) : ℝ)
      exact_mod_cast (le_trans (lt_of_not_ge hlarge).le (le_max_right 1 N₀))
    have hNpos : (0 : ℝ) < minDim n := zero_lt_one.trans_le hbox.one_le
    have hinv : a = ((minDim n : ℝ) ^ s)⁻¹ := by
      dsimp only [a]
      rw [zpow_neg, zpow_natCast]
    refine prob_le_one.trans (ENNReal.one_le_ofReal.mpr ?_)
    calc
      1 = (minDim n : ℝ) ^ s * a := by
        rw [hinv, mul_inv_cancel₀ (pow_pos hNpos s).ne']
      _ ≤ D ^ s * a := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hNpos.le hND s) ha
      _ ≤ (K + D ^ s) * a := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hK) ha

/-- P72 Theorem 1(3) gives complete convergence to the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_complete (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m)
      {W | ε ≤ |executedAverage S (n m) c ψ W - S.realLimit (minimumRatios (n m)) c ψ|}) ≠ ⊤ := by
  obtain ⟨K, hK, htail⟩ := vardim_balanced_rate S P hψ hR c hε s
  refine tsum_ne_top_of_mul_bound (K := ENNReal.ofReal K) ENNReal.ofReal_ne_top hs (fun m => ?_)
  have hpos : (0 : ℝ) < minDim (n m) := zero_lt_one.trans_le (hbox m).one_le
  simpa only [ENNReal.ofReal_mul hK, zpow_neg, zpow_natCast, ← inv_pow,
    ENNReal.ofReal_pow (inv_nonneg.mpr hpos.le), ENNReal.ofReal_inv_of_pos hpos,
    ENNReal.ofReal_natCast] using htail (n m) (hbox m)

/-- P72 Theorem 1(3) gives a.s. tracking of the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_as_of_summable (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m))) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => executedAverage S (n m) c ψ (W m ω) -
      S.realLimit (minimumRatios (n m)) c ψ) atTop (𝓝 0) := by
  refine ProgramsAS.ae_tendsto_of_summable (μ := fun m => law S (n m))
    (X := fun m w => executedAverage S (n m) c ψ w - S.realLimit (minimumRatios (n m)) c ψ)
    (c := 0) ?_ μ W hW hlaw
  intro ε hε
  simpa only [sub_zero] using vardim_balanced_complete S P hψ hR c n hbox hs hε

#print axioms vardim_balanced_rate
#print axioms vardim_balanced_complete
#print axioms vardim_balanced_as_of_summable

end TensorEngine.VardimReal
