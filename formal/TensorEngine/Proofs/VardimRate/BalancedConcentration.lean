import TensorEngine.Proofs.VardimPL.Master
import TensorEngine.Proofs.VardimRate.BalancedLocalization

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

/-- P72 Proposition 11 chooses the clipping height after fixing the Lipschitz degree. -/
def clippingHeight (d N : ℕ) : ℝ := (N : ℝ) ^ (1 / (4 * ((d : ℝ) + 1)))

variable {C : Type} [DecidableEq C] (S : Spec C) {T p pψ : ℕ} {L Lψ R : ℝ}
    {ψ : (Fin T → ℝ) → ℝ}

/-- The spectral tail in P72 (27) and empirical moments control the full exceptional set in (34). -/
theorem localization_failure_rate (P : PLProgram S T L p) (hR : 1 ≤ R) (d s : ℕ) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      law S n (localizationEvent S n R (clippingHeight d N) T)ᶜ ≤
        ENNReal.ofReal (D * (N : ℝ) ^ (-(s : ℤ))) := by
  sorry

/-- The original class average has a common second-moment budget throughout the box, P72 (35). -/
theorem balanced_average_second_moment (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) :
    ∃ V : ℝ, 0 ≤ V ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      Integrable (fun W => (executedAverage S n c ψ W) ^ 2) (law S n) ∧
        (∫ W, (executedAverage S n c ψ W) ^ 2 ∂law S n) ≤ V := by
  sorry

/-- P72 (36) compares the two finite-width means by integrating on the exceptional set. -/
theorem localization_mean_error (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (s : ℕ) :
    ∃ E : ℝ, 0 ≤ E ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      |(∫ W, executedAverage S n c ψ W ∂law S n) -
        ∫ W, localizedAverage S n R (clippingHeight (p * T + pψ) N) c ψ W ∂law S n| ≤
        E * (N : ℝ) ^ (-(s : ℤ)) := by
  sorry

/-- Markov's inequality applied to P72 Lemma 10 on the Euclidean raw weight space. -/
theorem gaussian_seed_lipschitz_tail (n : C → ℕ) {F : (WIdx S n → ℝ) → ℝ} {D u : ℝ}
    (hD : 0 ≤ D) (hu : 0 < u)
    (hF : ∀ W W', |F W - F W'| ≤ D * Real.sqrt (∑ i, (W i - W' i) ^ 2))
    (k : ℕ) (hk : 1 ≤ k) :
    law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} ≤
      ENNReal.ofReal (((k : ℝ) * D / u) ^ (2 * k)) := by
  let e := MeasurableEquiv.toLp 2 (WIdx S n → ℝ)
  let μ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (WIdx S n))
  let G := F ∘ e.symm
  have hμ : (law S n).map e = μ := map_law_toLp S
  -- In Euclidean coordinates the raw seed distance gives a global Lipschitz bound.
  have hG : LipschitzWith ⟨D, hD⟩ G := by
    simpa only [Set.preimage_univ, lipschitzOnWith_univ] using
      (lipschitzOnWith_ofLp S (A := Set.univ) (f := F) hD (fun W _ W' _ => hF W W'))
  let m := ∫ x, G x ∂μ
  have hm : m = ∫ W, F W ∂law S n := by
    simp only [m, ← hμ, integral_map_equiv, G, Function.comp_apply, e.symm_apply_apply]
  -- The even power removes the absolute value in the Gaussian moment estimate.
  have hmoment : (∫ x, |G x - m| ^ (2 * k) ∂μ) ≤ ((k : ℝ) * D) ^ (2 * k) := by
    simpa only [(even_two_mul k).pow_abs] using
      Poincare.integral_centered_pow_le_of_lipschitzWith hG k hk
  calc
    law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} = μ {x | u ≤ |G x - m|} := by
      simp only [hm, ← hμ, e.map_apply, Set.preimage_ofPred_eq, G, Function.comp_apply,
        e.symm_apply_apply]
    _ ≤ μ {x | u ^ (2 * k) ≤ |G x - m| ^ (2 * k)} :=
      measure_mono fun x hx => pow_le_pow_left₀ hu.le hx _
    -- Apply Markov at the powered threshold.
    _ ≤ ENNReal.ofReal ((∫ x, |G x - m| ^ (2 * k) ∂μ) / u ^ (2 * k)) :=
      Programs.Univ.meas_ge_le_ofReal_integral (Poincare.integrable_abs_pow hG m (2 * k))
        (fun x => pow_nonneg (abs_nonneg _) _) (pow_pos hu _)
    _ ≤ _ := by
      rw [div_pow]
      exact ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hmoment (pow_pos hu _).le)

/-- The clipping height in P72 (34) makes the Gaussian moment of order (4s) sufficient in (37). -/
theorem localized_centered_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {u : ℝ} (hu : 0 < u) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      let F := localizedAverage S n R (clippingHeight (p * T + pψ) N) c ψ
      law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} ≤
        ENNReal.ofReal (K * (N : ℝ) ^ (-(s : ℤ))) := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · refine ⟨1, zero_le_one, fun n N _ => ?_⟩
    simp only [Nat.cast_zero, neg_zero, zpow_zero, mul_one, ENNReal.ofReal_one]
    exact prob_le_one
  obtain ⟨H, hH, hLip⟩ := localizedAverage_lipschitz S P hψ hR c
  let d := p * T + pψ
  let k := 2 * s
  have hk : 1 ≤ k := by
    change 1 ≤ 2 * s
    omega
  refine ⟨((k : ℝ) * H / u) ^ (2 * k), by positivity, fun n N hn => ?_⟩
  let B := clippingHeight d N
  let a := (N : ℝ) ^ (-(1 / 4) : ℝ)
  have hN : 0 < (N : ℝ) := lt_of_lt_of_le zero_lt_one hn.one_le
  have hB : 1 ≤ B :=
    Real.one_le_rpow hn.one_le (show 0 ≤ 1 / (4 * ((d : ℝ) + 1)) by positivity)
  -- The clipping cost has exponent d / (4(d + 1)), at most one quarter.
  have hBpow : B ^ d ≤ (N : ℝ) ^ (1 / 4 : ℝ) := by
    dsimp only [B, clippingHeight]
    rw [← Real.rpow_mul_natCast hN.le]
    apply Real.rpow_le_rpow_of_exponent_le hn.one_le
    rw [div_mul_eq_mul_div₀, div_le_iff₀ (by positivity : (0 : ℝ) < 4 * ((d : ℝ) + 1))]
    linarith
  have hfactor : H * B ^ d / Real.sqrt N ≤ H * a := by
    calc
      H * B ^ d / Real.sqrt N ≤ H * (N : ℝ) ^ (1 / 4 : ℝ) / Real.sqrt N :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hBpow hH) (Real.sqrt_nonneg _)
      _ = H * a := by
        rw [Real.sqrt_eq_rpow, mul_div_assoc, ← Real.rpow_sub hN,
          show (1 / 4 : ℝ) - 1 / 2 = -(1 / 4) by norm_num]
  -- Averaging leaves a factor N^(-1/4) in the Lipschitz constant.
  have htail := gaussian_seed_lipschitz_tail S n (F := localizedAverage S n R B c ψ)
    (mul_nonneg hH (show 0 ≤ a from Real.rpow_nonneg hN.le _)) hu
    (fun W W' => (hLip n N hn B hB W W').trans
      (mul_le_mul_of_nonneg_right hfactor (Real.sqrt_nonneg _))) k hk
  -- Raising the width factor to the Gaussian moment order 2k = 4s gives N^(-s).
  have ha : a ^ (2 * k) = (N : ℝ) ^ (-(s : ℤ)) := by
    have he : (-(1 / 4) : ℝ) * ((2 * k : ℕ) : ℝ) = ((-(s : ℤ)) : ℝ) := by
      simp only [k, Nat.cast_mul, Nat.cast_ofNat, Int.cast_neg, Int.cast_natCast]
      ring
    dsimp only [a]
    rw [← Real.rpow_mul_natCast hN.le, he, Real.rpow_intCast]
  refine htail.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  rw [show (k : ℝ) * (H * a) / u = ((k : ℝ) * H / u) * a by ring, mul_pow, ha]

/-- P72 Proposition 11 (37) controls deviations from the finite-width mean at every positive balanced width. -/
theorem balanced_centered_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      law S n {W | ε ≤ |executedAverage S n c ψ W - ∫ W', executedAverage S n c ψ W' ∂law S n|} ≤
        ENNReal.ofReal (K * (N : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨D, hD, hbad⟩ := localization_failure_rate S P hR (p * T + pψ) s
  obtain ⟨E, hE, hmean⟩ := localization_mean_error S P hψ hR c s
  obtain ⟨K, hK, htail⟩ := localized_centered_rate S P hψ hR c (half_pos hε) s
  refine ⟨D + K + 2 * E / ε, by positivity, fun n N hn => ?_⟩
  let a := (N : ℝ) ^ (-(s : ℤ))
  let B := clippingHeight (p * T + pψ) N
  let A := executedAverage S n c ψ
  let F := localizedAverage S n R B c ψ
  let G := localizationEvent S n R B T
  have ha : 0 ≤ a := by
    dsimp [a]
    positivity
  have hB : 0 ≤ B := Real.rpow_nonneg (Nat.cast_nonneg _) _
  by_cases h : |(∫ W, A W ∂law S n) - ∫ W, F W ∂law S n| < ε / 2
  · have hin : {W | ε ≤ |A W - ∫ W', A W' ∂law S n|} ⊆
        Gᶜ ∪ {W | ε / 2 ≤ |F W - ∫ W', F W' ∂law S n|} := by
      intro W hW
      by_cases hg : W ∈ G
      · right
        have he : F W = A W := localizedAverage_eq_on S P n c R hB hg
        have ht := abs_sub_le (A W) (∫ W', F W' ∂law S n) (∫ W', A W' ∂law S n)
        rw [abs_sub_comm (∫ W', F W' ∂law S n) (∫ W', A W' ∂law S n)] at ht
        change ε ≤ |A W - ∫ W', A W' ∂law S n| at hW
        change ε / 2 ≤ |F W - ∫ W', F W' ∂law S n|
        rw [he]
        linarith
      · exact Or.inl hg
    refine (measure_mono hin).trans ((measure_union_le _ _).trans ?_)
    refine (add_le_add (hbad n N hn) (htail n N hn)).trans ?_
    change ENNReal.ofReal (D * a) + ENNReal.ofReal (K * a) ≤ _
    rw [← ENNReal.ofReal_add (mul_nonneg hD ha) (mul_nonneg hK ha)]
    apply ENNReal.ofReal_le_ofReal
    change D * a + K * a ≤ (D + K + 2 * E / ε) * a
    rw [← add_mul]
    exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (by positivity)) ha
  · have he : ε / 2 ≤ E * a := (le_of_not_gt h).trans (hmean n N hn)
    have hone : 1 ≤ (2 * E / ε) * a := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hε]
      linarith
    refine (prob_le_one).trans (ENNReal.one_le_ofReal.mpr (hone.trans ?_))
    exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_left (add_nonneg hD hK)) ha

end TensorEngine.VardimRate
