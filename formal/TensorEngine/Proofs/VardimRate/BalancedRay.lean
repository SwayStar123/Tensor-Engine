import Mathlib.Algebra.Order.Monoid.Unbundled.MinMax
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
  sorry

end TensorEngine.VardimRate
