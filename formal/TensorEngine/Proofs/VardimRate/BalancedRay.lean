import Mathlib.Algebra.Order.Monoid.Unbundled.MinMax
import TensorEngine.Proofs.BlockDepthTwo.EventMean
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.VardimRate.BalancedTracking

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C)
    {T p pψ : ℕ} {L Lψ : ℝ} {ψ : (Fin T → ℝ) → ℝ}

/-- The balanced tracking rate gives P72 (41) along every positive integer ray. -/
theorem commensurate_average_invSq (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (c : C) (q : C → ℕ) (hq : ∀ a, 0 < q a) {t : ℝ} (ht : 0 < t) :
    Rate.InvSqRate fun ℓ =>
      let n := fun a => ℓ * q a
      law S n {W | t ≤ |executedAverage S n c ψ W - S.realLimit (fun a => (q a : ℝ)) c ψ|} := by
  letI : Nonempty C := ⟨c⟩
  have hR : (1 : ℝ) ≤ channels q := by
    exact_mod_cast (Nat.succ_le_of_lt (channels_pos q))
  obtain ⟨K, _, htail⟩ := vardim_balanced_rate S P hψ hR c ht 2
  refine ⟨ENNReal.ofReal (K / (profileMinimum q : ℝ) ^ 2), ENNReal.ofReal_ne_top, fun ℓ hℓ => ?_⟩
  let n : C → ℕ := fun a => ℓ * q a
  have hmin : profileMinimum n = ℓ * profileMinimum q :=
    (Finset.apply_inf'_eq_inf'_comp Finset.univ_nonempty (f := q) (fun i => ℓ * i)
      (fun i j => (min_mul_mul_left ℓ i j).symm)).symm
  have hqmin : 1 ≤ profileMinimum q :=
    Finset.le_inf' Finset.univ_nonempty q fun a _ => Nat.succ_le_of_lt (hq a)
  have hN : 1 ≤ profileMinimum n := by
    rw [hmin]
    exact one_le_mul_of_one_le_of_one_le hℓ hqmin
  have hbox (a b : C) : (n a : ℝ) ≤ (channels q : ℝ) * (n b : ℝ) := by
    have hab : q a ≤ channels q * q b :=
      (le_channels q a).trans (Nat.le_mul_of_pos_right _ (hq b))
    change ((ℓ * q a : ℕ) : ℝ) ≤ (channels q : ℝ) * ((ℓ * q b : ℕ) : ℝ)
    exact_mod_cast ((Nat.mul_le_mul_left ℓ hab).trans_eq (Nat.mul_left_comm ℓ (channels q) (q b)))
  have hℓne : ℓ ≠ 0 := Nat.one_le_iff_ne_zero.1 hℓ
  have hℓreal : (ℓ : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hℓne
  have hqreal : (profileMinimum q : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.one_le_iff_ne_zero.1 hqmin)
  have hr : minimumRatios n = fun a => (profileMinimum q : ℝ)⁻¹ * (q a : ℝ) := by
    funext a
    change ((ℓ * q a : ℕ) : ℝ) / (profileMinimum n : ℝ) = _
    rw [hmin]
    simp only [Nat.cast_mul]
    rw [mul_div_mul_left _ _ hℓreal, div_eq_inv_mul]
  have hprediction :
      S.realLimit (minimumRatios n) c ψ = S.realLimit (fun a => (q a : ℝ)) c ψ := by
    rw [hr]
    exact S.realLimit_smul (fun a => (q a : ℝ)) (inv_ne_zero hqreal) c ψ
  have hscale :
      K * (profileMinimum n : ℝ) ^ (-((2 : ℕ) : ℤ)) =
        (K / (profileMinimum q : ℝ) ^ 2) / (ℓ : ℝ) ^ 2 := by
    rw [hmin, Nat.cast_mul, zpow_neg, zpow_natCast, mul_pow, ← div_eq_mul_inv, div_div,
      mul_comm ((ℓ : ℝ) ^ 2) ((profileMinimum q : ℝ) ^ 2)]
  calc
    law S n {W | t ≤ |executedAverage S n c ψ W - S.realLimit (fun a => (q a : ℝ)) c ψ|} ≤
        ENNReal.ofReal (K * (profileMinimum n : ℝ) ^ (-((2 : ℕ) : ℤ))) := by
      simpa only [hprediction] using htail n hbox hN
    _ = ENNReal.ofReal ((K / (profileMinimum q : ℝ) ^ 2) / (ℓ : ℝ) ^ 2) :=
      congrArg ENNReal.ofReal hscale
    _ = ENNReal.ofReal (K / (profileMinimum q : ℝ) ^ 2) / (ℓ : ℝ≥0∞) ^ 2 :=
      Rate.ofReal_div_sq _ hℓne

private lemma abs_integral_le_threshold_add_tail {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} [IsProbabilityMeasure μ] {D : Ω → ℝ} (hD : MemLp D 2 μ)
    {t : ℝ} (ht : 0 ≤ t) (hE : MeasurableSet {ω | t ≤ |D ω|}) :
    |∫ ω, D ω ∂μ| ≤ t + Real.sqrt (∫ ω, D ω ^ 2 ∂μ) * Real.sqrt (μ.real {ω | t ≤ |D ω|}) := by
  let E := {ω | t ≤ |D ω|}
  have hi : Integrable (fun ω => |D ω|) μ := (hD.integrable (by norm_num)).abs
  have hind : Integrable (E.indicator (fun ω => |D ω|)) μ := hi.indicator hE
  calc
    |∫ ω, D ω ∂μ| ≤ ∫ ω, |D ω| ∂μ := abs_integral_le_integral_abs
    _ ≤ ∫ ω, t + E.indicator (fun x => |D x|) ω ∂μ := by
      -- Outside the tail the threshold alone bounds the deviation.
      apply integral_mono hi ((integrable_const t).add hind)
      intro ω
      change |D ω| ≤ t + E.indicator (fun x => |D x|) ω
      by_cases hω : ω ∈ E
      · rw [Set.indicator_of_mem hω]
        exact le_add_of_nonneg_left ht
      · rw [Set.indicator_of_notMem hω, add_zero]
        exact (lt_of_not_ge (show ¬ t ≤ |D ω| from hω)).le
    _ = t + ∫ ω, E.indicator (fun x => |D x|) ω ∂μ := by
      rw [integral_add (integrable_const t) hind, integral_const, probReal_univ, one_smul]
    -- Cauchy–Schwarz on the tail supplies the square root of its probability.
    _ ≤ _ := add_le_add le_rfl (BlockDepthTwo.integral_abs_indicator_le hD hE)

/-- P72 Lemma 13 (42) uses the same ray-specific tail constant to bound the error of the mean. -/
theorem commensurate_average_mean_bound (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (c : C) (q : C → ℕ) (hq : ∀ a, 0 < q a) :
    let f := S.realLimit (fun a => (q a : ℝ)) c ψ
    ∃ V : ℝ, 0 ≤ V ∧ ∀ t : ℝ, 0 < t → ∃ K : ℝ, 0 ≤ K ∧ ∀ ℓ : ℕ, 1 ≤ ℓ →
      let n := fun a => ℓ * q a
      let A := executedAverage S n c ψ
      (∫ W, (A W) ^ 2 ∂law S n) ≤ V ∧
        law S n {W | t ≤ |A W - f|} ≤ ENNReal.ofReal (K / (ℓ : ℝ) ^ 2) ∧
        |(∫ W, A W ∂law S n) - f| ≤ t + 2 * Real.sqrt (V * K) / ℓ := by
  let f := S.realLimit (fun a => (q a : ℝ)) c ψ
  have hR : (1 : ℝ) ≤ channels q := by
    exact_mod_cast (Nat.succ_le_of_lt (channels_pos q))
  obtain ⟨M, hM, hmom⟩ := balanced_average_second_moment S P hψ hR c
  -- Fix a single budget for both the raw second moment and the squared prediction.
  let V := max M (f ^ 2)
  have hV : 0 ≤ V := hM.trans (le_max_left _ _)
  refine ⟨V, hV, fun t ht => ?_⟩
  obtain ⟨K, hK, hray⟩ := commensurate_average_invSq S P hψ c q hq ht
  refine ⟨K.toReal, ENNReal.toReal_nonneg, fun ℓ hℓ => ?_⟩
  let n := fun a => ℓ * q a
  let μ := law S n
  let A := executedAverage S n c ψ
  let D := fun W : WIdx S n → ℝ => A W - f
  let E := {W | t ≤ |D W|}
  -- Each class on this ray has width between ℓ and channels(q) · ℓ.
  have hbox : Balanced n (channels q : ℝ) ℓ := by
    refine ⟨by exact_mod_cast hℓ, hR, fun a => ?_, fun a => ?_⟩
    · change (ℓ : ℝ) ≤ ((ℓ * q a : ℕ) : ℝ)
      exact_mod_cast (Nat.le_mul_of_pos_right ℓ (hq a))
    · change ((ℓ * q a : ℕ) : ℝ) ≤ (channels q : ℝ) * (ℓ : ℝ)
      exact_mod_cast ((Nat.mul_le_mul_left ℓ (le_channels q a)).trans_eq (Nat.mul_comm ℓ (channels q)))
  obtain ⟨hi, hAM⟩ : Integrable (fun W => A W ^ 2) μ ∧ (∫ W, A W ^ 2 ∂μ) ≤ M := hmom n ℓ hbox
  have hAV : (∫ W, A W ^ 2 ∂μ) ≤ V := hAM.trans (le_max_left _ _)
  have htail : μ E ≤ ENNReal.ofReal (K.toReal / (ℓ : ℝ) ^ 2) :=
    (hray ℓ hℓ).trans_eq (Rate.div_sq_eq hK (Nat.one_le_iff_ne_zero.1 hℓ))
  refine ⟨hAV, htail, ?_⟩
  have hcont : Continuous A := continuous_empiricalAverage S (N := n) P hψ.continuous c
  have hA : MemLp A 2 μ := (memLp_two_iff_integrable_sq hcont.aestronglyMeasurable).2 hi
  have hD : MemLp D 2 μ := hA.sub (memLp_const f)
  have hE : MeasurableSet E :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp (hcont.sub continuous_const).measurable)
  -- The pointwise squared-difference bound gives the budget 4V in (42).
  have hDsq : (∫ W, D W ^ 2 ∂μ) ≤ 4 * V := by
    calc
      _ ≤ ∫ W, 2 * A W ^ 2 + 2 * f ^ 2 ∂μ := by
        apply integral_mono hD.integrable_sq ((hi.const_mul 2).add (integrable_const (2 * f ^ 2)))
        intro W
        change (A W - f) ^ 2 ≤ 2 * A W ^ 2 + 2 * f ^ 2
        nlinarith only [sq_nonneg (A W + f)]
      _ = 2 * (∫ W, A W ^ 2 ∂μ) + 2 * f ^ 2 := by
        rw [integral_add (hi.const_mul 2) (integrable_const (2 * f ^ 2)), integral_const_mul,
          integral_const, probReal_univ, one_smul]
      _ ≤ 4 * V := by linarith only [hAV, (le_max_right M (f ^ 2) : f ^ 2 ≤ V)]
  -- Pass the finite tail bound to real probabilities before taking square roots.
  have hprob : μ.real E ≤ K.toReal / (ℓ : ℝ) ^ 2 :=
    (ENNReal.toReal_mono ENNReal.ofReal_ne_top htail).trans_eq
      (ENNReal.toReal_ofReal (div_nonneg ENNReal.toReal_nonneg (sq_nonneg _)))
  calc
    |(∫ W, A W ∂μ) - f| = |∫ W, D W ∂μ| := by
      simp only [D, integral_sub (hA.integrable (by norm_num)) (integrable_const f),
        integral_const, probReal_univ, one_smul]
    _ ≤ t + Real.sqrt (∫ W, D W ^ 2 ∂μ) * Real.sqrt (μ.real E) :=
      abs_integral_le_threshold_add_tail hD ht.le hE
    _ ≤ t + Real.sqrt (4 * V) * Real.sqrt (K.toReal / (ℓ : ℝ) ^ 2) :=
      add_le_add le_rfl (mul_le_mul (Real.sqrt_le_sqrt hDsq) (Real.sqrt_le_sqrt hprob)
        (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    _ = t + 2 * Real.sqrt (V * K.toReal) / ℓ := by
      rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), show (4 : ℝ) = 2 ^ 2 by norm_num,
        Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2),
        Real.sqrt_div ENNReal.toReal_nonneg, Real.sqrt_sq (Nat.cast_nonneg ℓ), Real.sqrt_mul hV]
      ring

end TensorEngine.VardimRate
