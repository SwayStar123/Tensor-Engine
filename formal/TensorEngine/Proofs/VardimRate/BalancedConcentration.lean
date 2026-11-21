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
  obtain ⟨M, hM⟩ := uniform_moments_pl (R := R) S P
  let e := pψ * 2 + 1
  let G := (|ψ 0| + |Lψ|) ^ 2 * ((T : ℝ) + 1) ^ e
  have hG : 0 ≤ G := by
    dsimp [G]
    positivity
  refine ⟨max 0 (G * (1 + ∑ j : Fin T, M j (e + 1))), le_max_left _ _, ?_⟩
  intro n N hn
  -- The square needs empirical moments of order 2pψ + 2 in every instruction.
  have hpt (W : WIdx S n → ℝ) : (executedAverage S n c ψ W) ^ 2 ≤
      G * (1 + ∑ j : Fin T, empMoment S n W j (e + 1)) := by
    simpa only [sub_zero, one_add_one_eq_two, sq_abs] using
      pow_abs_empiricalAverage_sub_le S hψ 0 (hn.pos c) 1 W
  have hmom (j : Fin T) := hM n N hn j j.isLt (e + 1)
  have hsum : Integrable (fun W => ∑ j : Fin T, empMoment S n W j (e + 1)) (law S n) :=
    integrable_finsetSum _ fun j _ => (hmom j).1
  have hI : Integrable (fun W => G * (1 + ∑ j : Fin T, empMoment S n W j (e + 1))) (law S n) :=
    ((integrable_const 1).add hsum).const_mul G
  -- Continuity gives measurability, and the integrable sum dominates the square.
  have hc : Continuous (executedAverage S n c ψ) := continuous_empiricalAverage S P hψ.continuous c
  have hi : Integrable (fun W => (executedAverage S n c ψ W) ^ 2) (law S n) :=
    hI.mono' (hc.pow 2).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact hpt W)
  refine ⟨hi, (integral_mono hi hI hpt).trans ?_⟩
  apply le_trans ?_ (le_max_right _ _)
  -- Integrate the finite sum and use each instruction's uniform moment bound.
  rw [integral_const_mul, integral_add (integrable_const 1) hsum,
    integral_finsetSum _ fun j _ => (hmom j).1, integral_const, probReal_univ, one_smul]
  gcongr with j
  exact (hmom j).2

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
  sorry

/-- The clipping height in P72 (34) makes the Gaussian moment of order (4s) sufficient in (37). -/
theorem localized_centered_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {u : ℝ} (hu : 0 < u) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      let F := localizedAverage S n R (clippingHeight (p * T + pψ) N) c ψ
      law S n {W | u ≤ |F W - ∫ W', F W' ∂law S n|} ≤
        ENNReal.ofReal (K * (N : ℝ) ^ (-(s : ℤ))) := by
  sorry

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
