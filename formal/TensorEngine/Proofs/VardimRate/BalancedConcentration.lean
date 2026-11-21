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

private lemma coordinate_pow_le_prefix_moments {n : C → ℕ} {N : ℕ} (hn : Balanced n R N)
    (q : ℕ) (W : WIdx S n → ℝ) (k : Fin T) (i : Fin (n (S.outputClass k))) :
    |outVec S n W k i| ^ q ≤ (R * N) * ∑ j : Fin T, empMoment S n W j q := by
  have hc : (0 : ℝ) < n (S.outputClass k) := Nat.cast_pos.mpr (hn.pos _)
  -- Undo the class average before bounding its width by R times the minimum width.
  calc
    |outVec S n W k i| ^ q ≤ ∑ a, |outVec S n W k a| ^ q :=
      Finset.single_le_sum (f := fun a => |outVec S n W k a| ^ q)
        (fun a _ => pow_nonneg (abs_nonneg _) q) (Finset.mem_univ i)
    _ = (n (S.outputClass k) : ℝ) * empMoment S n W k q := by
      rw [empMoment, mul_div_cancel₀ _ hc.ne']
    _ ≤ (R * N) * ∑ j : Fin T, empMoment S n W j q :=
      mul_le_mul (hn.upper _) (Finset.single_le_sum (f := fun j : Fin T => empMoment S n W j q)
        (fun j _ => empMoment_nonneg n W j q) (Finset.mem_univ k)) (empMoment_nonneg n W k q)
        (mul_nonneg (zero_le_one.trans hn.R_one_le) (Nat.cast_nonneg N))

/-- The spectral tail in P72 (27) and empirical moments control the full exceptional set in (34). -/
theorem localization_failure_rate (P : PLProgram S T L p) (hR : 1 ≤ R) (d s : ℕ) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N →
      law S n (localizationEvent S n R (clippingHeight d N) T)ᶜ ≤
        ENNReal.ofReal (D * (N : ℝ) ^ (-(s : ℤ))) := by
  classical
  let q := 4 * (d + 1) * (s + 1)
  obtain ⟨M, hM⟩ := uniform_moments_pl (R := R) S P
  let V := R * ∑ k : Fin T, |M k q|
  have hR0 : 0 ≤ R := zero_le_one.trans hR
  have hV : 0 ≤ V := mul_nonneg hR0 (Finset.sum_nonneg fun k _ => abs_nonneg _)
  refine ⟨(s : ℝ) ^ s + V, add_nonneg (pow_nonneg (Nat.cast_nonneg s) s) hV, ?_⟩
  intro n N hn
  have hN : (0 : ℝ) < N := lt_of_lt_of_le zero_lt_one hn.one_le
  have hNs : 0 < (N : ℝ) ^ s := pow_pos hN s
  -- This moment order pays for the width factor even at s = 0.
  have hheight : clippingHeight d N ^ q = (N : ℝ) ^ (s + 1) := by
    have hd : 4 * ((d : ℝ) + 1) ≠ 0 := by positivity
    have he : 1 / (4 * ((d : ℝ) + 1)) * (q : ℝ) = ((s + 1 : ℕ) : ℝ) := by
      simp only [q, Nat.cast_mul, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat]
      rw [← mul_assoc, div_mul_cancel₀ _ hd, one_mul]
    rw [clippingHeight, ← Real.rpow_mul_natCast (Nat.cast_nonneg N), he, Real.rpow_natCast]
  let F := fun W : WIdx S n → ℝ => R * ∑ k : Fin T, empMoment S n W k q
  have hF0 (W : WIdx S n → ℝ) : 0 ≤ F W :=
    mul_nonneg hR0 (Finset.sum_nonneg fun k _ => empMoment_nonneg n W k q)
  have hm (k : Fin T) := hM n N hn k k.isLt q
  have hI : Integrable F (law S n) :=
    (integrable_finsetSum Finset.univ fun k _ => (hm k).1).const_mul R
  -- The expected sum has a width-independent bound, so one Markov bound covers the prefix.
  have hmean : (∫ W, F W ∂law S n) ≤ V := by
    dsimp only [F, V]
    rw [integral_const_mul, integral_finsetSum _ fun k _ => (hm k).1]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ =>
      (hm k).2.trans (le_abs_self _)) hR0
  have hmark : law S n {W | (N : ℝ) ^ s ≤ F W} ≤ ENNReal.ofReal (V / (N : ℝ) ^ s) :=
    (Programs.Univ.meas_ge_le_ofReal_integral hI hF0 hNs).trans
      (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hmean hNs.le))
  let A := operatorEvent S n (Kstar R ((S.M : ℝ) + 1))
  have hsub : (localizationEvent S n R (clippingHeight d N) T)ᶜ ⊆
      Aᶜ ∪ {W | (N : ℝ) ^ s ≤ F W} := by
    intro W hW
    by_cases ha : W ∈ A
    · right
      have hbad : ¬ ∀ k : Fin T, ∀ i : Fin (n (S.outputClass k)),
          |outVec S n W k i| ≤ clippingHeight d N := fun h => hW ⟨ha, h⟩
      push_neg at hbad
      obtain ⟨k, i, hi⟩ := hbad
      -- A single coordinate above the clipping height forces F to exceed the Markov threshold.
      refine le_of_mul_le_mul_left ?_ hN
      calc
        (N : ℝ) * (N : ℝ) ^ s = clippingHeight d N ^ q := by rw [hheight, pow_succ, mul_comm]
        _ ≤ |outVec S n W k i| ^ q :=
          pow_le_pow_left₀ (Real.rpow_nonneg (Nat.cast_nonneg N) _) hi.le q
        _ ≤ (R * N) * ∑ j : Fin T, empMoment S n W j q := coordinate_pow_le_prefix_moments S hn q W k i
        _ = (N : ℝ) * F W := by rw [mul_comm R (N : ℝ), mul_assoc]
    · exact Or.inl ha
  -- Absorb the exponential operator tail into the same inverse power of N.
  have hexp : 1 / 2 * Real.exp (-(2 * (N : ℝ))) ≤ (s : ℝ) ^ s / (N : ℝ) ^ s := calc
    _ ≤ Real.exp (-(2 * (N : ℝ))) := by linarith [Real.exp_pos (-(2 * (N : ℝ)))]
    _ ≤ Real.exp (-(N : ℝ)) := Real.exp_le_exp.mpr (by linarith)
    _ ≤ (s : ℝ) ^ s / (N : ℝ) ^ s := (le_div_iff₀ hNs).mpr (by
      rw [mul_comm]
      exact pow_mul_exp_neg_le_pow s hN.le)
  have hop : law S n Aᶜ ≤ ENNReal.ofReal ((s : ℝ) ^ s / (N : ℝ) ^ s) :=
    (operatorEvent_compl_Kstar S n hn (J := (S.M : ℝ) + 1) (le_add_of_nonneg_right zero_le_one)
      (le_add_of_nonneg_left (Nat.cast_nonneg S.M))).trans (ENNReal.ofReal_le_ofReal hexp)
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add hop hmark).trans ?_))
  rw [← ENNReal.ofReal_add (div_nonneg (pow_nonneg (Nat.cast_nonneg s) s) hNs.le)
    (div_nonneg hV hNs.le), ← add_div, zpow_neg, zpow_natCast, div_eq_mul_inv]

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
