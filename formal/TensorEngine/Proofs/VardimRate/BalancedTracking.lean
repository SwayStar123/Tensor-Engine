import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.BalancedBias
import TensorEngine.Proofs.VardimRate.BalancedConcentration

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [Fintype C] [Nonempty C]

/-- Taking a minimizing class converts the pairwise balance condition into the evaluator's box. -/
theorem balanced_at_profileMinimum {n : C → ℕ} {R : ℝ} (hR : 1 ≤ R)
    (hN : 1 ≤ profileMinimum n) (hbox : ∀ c c', (n c : ℝ) ≤ R * n c') :
    Balanced n R (profileMinimum n) := by
  obtain ⟨b, _, hb⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty n
  change profileMinimum n = n b at hb
  refine ⟨by exact_mod_cast hN, hR, fun c => ?_, fun c => ?_⟩
  · exact_mod_cast (Finset.inf'_le n (Finset.mem_univ c) : profileMinimum n ≤ n c)
  · rw [hb]
    exact hbox c b

/-- Summable inverse powers dominate the bad-event series. -/
theorem tsum_ne_top_of_width_rate {N : ℕ → ℕ} {s : ℕ}
    (hs : Summable fun m => (N m : ℝ) ^ (-(s : ℤ))) {b : ℕ → ENNReal}
    {K : ℝ} (hK : 0 ≤ K)
    (hrate : ∀ m, b m ≤ ENNReal.ofReal (K * (N m : ℝ) ^ (-(s : ℤ)))) :
    ∑' m, b m ≠ ⊤ := by
  refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum hrate)
  have hnonneg (m : ℕ) : 0 ≤ K * (N m : ℝ) ^ (-(s : ℤ)) :=
    mul_nonneg hK (zpow_nonneg (Nat.cast_nonneg _) _)
  rw [← ENNReal.ofReal_tsum_of_nonneg hnonneg (hs.mul_left K)]
  exact ENNReal.ofReal_ne_top

end TensorEngine.VardimRate

namespace TensorEngine.VardimReal

open VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C)
    {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}

/-- P72 Theorem 1(1) uniformly tracks the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ,
      (∀ a b, (n a : ℝ) ≤ R * n b) → 1 ≤ profileMinimum n →
      law S n {W | ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ|} ≤
        ENNReal.ofReal (K * (profileMinimum n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨K, hK, htail⟩ := balanced_centered_rate S P hψ hR c (half_pos hε) s
  obtain ⟨N₀, hbias⟩ := balanced_mean_bias S P hψ hR c (half_pos hε)
  let D : ℝ := (max 1 N₀ : ℕ)
  have hD : 0 ≤ D := Nat.cast_nonneg _
  refine ⟨K + D ^ s, add_nonneg hK (pow_nonneg hD s), fun n hpair hn => ?_⟩
  let a := (profileMinimum n : ℝ) ^ (-(s : ℤ))
  have ha : 0 ≤ a := zpow_nonneg (Nat.cast_nonneg _) _
  by_cases hlarge : N₀ ≤ profileMinimum n
  · have hbox := balanced_at_profileMinimum hR hn hpair
    have hb := hbias n hbox hlarge
    refine (measure_mono ?_).trans ((htail n (profileMinimum n) hbox).trans ?_)
    · intro W hW
      let m := ∫ W', executedAverage S n c ψ W' ∂law S n
      change ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ| at hW
      change ε / 2 ≤ |executedAverage S n c ψ W - m|
      change |m - S.realLimit (minimumRatios n) c ψ| < ε / 2 at hb
      linarith [abs_sub_le (executedAverage S n c ψ W) m (S.realLimit (minimumRatios n) c ψ)]
    · apply ENNReal.ofReal_le_ofReal
      exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (pow_nonneg hD s)) ha
  · have hND : (profileMinimum n : ℝ) ≤ D := by
      change (profileMinimum n : ℝ) ≤ ((max 1 N₀ : ℕ) : ℝ)
      exact_mod_cast (le_trans (lt_of_not_ge hlarge).le (le_max_right 1 N₀))
    have hNpos : (0 : ℝ) < profileMinimum n := by
      exact_mod_cast (show 0 < profileMinimum n from lt_of_lt_of_le Nat.zero_lt_one hn)
    have hinv : a = ((profileMinimum n : ℝ) ^ s)⁻¹ := by
      dsimp only [a]
      rw [zpow_neg, zpow_natCast]
    refine prob_le_one.trans (ENNReal.one_le_ofReal.mpr ?_)
    calc
      1 = (profileMinimum n : ℝ) ^ s * a := by
        rw [hinv, mul_inv_cancel₀ (pow_pos hNpos s).ne']
      _ ≤ D ^ s * a := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hNpos.le hND s) ha
      _ ≤ (K + D ^ s) * a := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hK) ha

/-- P72 Theorem 1(3) gives complete convergence to the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_complete (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hN : ∀ m, 0 < profileMinimum (n m))
    (hbox : ∀ m a b, (n m a : ℝ) ≤ R * n m b) {s : ℕ}
    (hs : Summable fun m => (profileMinimum (n m) : ℝ) ^ (-(s : ℤ))) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m)
      {W | ε ≤ |executedAverage S (n m) c ψ W - S.realLimit (minimumRatios (n m)) c ψ|}) ≠ ⊤ := by
  obtain ⟨K, hK, htail⟩ := vardim_balanced_rate S P hψ hR c hε s
  exact tsum_ne_top_of_width_rate hs hK (fun m => htail (n m) (hbox m) (Nat.succ_le_of_lt (hN m)))

/-- P72 Theorem 1(3) gives a.s. tracking of the moving expectation of a fixed same-class pseudo-Lipschitz test. -/
theorem vardim_balanced_as_of_summable (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hN : ∀ m, 0 < profileMinimum (n m))
    (hbox : ∀ m a b, (n m a : ℝ) ≤ R * n m b) {s : ℕ}
    (hs : Summable fun m => (profileMinimum (n m) : ℝ) ^ (-(s : ℤ)))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => executedAverage S (n m) c ψ (W m ω) -
      S.realLimit (minimumRatios (n m)) c ψ) atTop (𝓝 0) := by
  refine ProgramsAS.ae_tendsto_of_summable (μ := fun m => law S (n m))
    (X := fun m w => executedAverage S (n m) c ψ w - S.realLimit (minimumRatios (n m)) c ψ)
    (c := 0) ?_ μ W hW hlaw
  intro ε hε
  simpa only [sub_zero] using vardim_balanced_complete S P hψ hR c n hN hbox hs hε

#print axioms vardim_balanced_rate
#print axioms vardim_balanced_complete
#print axioms vardim_balanced_as_of_summable

end TensorEngine.VardimReal
