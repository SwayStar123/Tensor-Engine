-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessReadout
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessValidity

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A rescaling of the threshold permits any prescribed exponential cost. -/
private theorem small_threshold {a b γ : ℝ} (ha : 0 < a) (hb : 0 < b) (hγ : 0 < γ) :
    ∃ L > (0 : ℝ), b * L ^ γ = a := by
  refine ⟨(a / b) ^ (1 / γ), Real.rpow_pos_of_pos (div_pos ha hb) _, ?_⟩
  rw [← Real.rpow_mul (div_nonneg ha.le hb.le), one_div_mul_cancel hγ.ne', Real.rpow_one]
  field_simp

/-- Polynomial width thresholds turn into the matching power in the exponential. -/
private theorem threshold_cost {b L γ η a : ℝ} (hL : 0 < L)
    (h : b * L ^ γ = a) (N : ℕ) :
    b * (L * (N : ℝ) ^ η) ^ γ = a * (N : ℝ) ^ (η * γ) := by
  rw [Real.mul_rpow hL.le (Real.rpow_nonneg (Nat.cast_nonneg N) _),
    ← Real.rpow_mul (Nat.cast_nonneg N), ← mul_assoc, h]

/-- The initial Gaussian spike and round trips in the variance family. -/
theorem variance_spike_tail (c : C) (D p q out : ℕ) (hD : 2 ≤ D) {a : ℝ} (ha : 0 < a)
    (hβ : exponent D p out = 1 / ((p : ℝ)+1) ^ (D/2)) :
    ∃ T : ℝ, 1 ≤ T ∧ ∃ ε > (0 : ℝ), ε ≤ 1 ∧
      LocalLower (varianceWitness c D p T (out != q)) (exponent D p out) a ε := by
  obtain ⟨k, hk, b, hb, N, hchain⟩ := variance_coordinate_tail c D p hD
  let γ : ℝ := 2 / ((p : ℝ)+1)^(D/2-1)
  let η : ℝ := 1 / (2 * ((p : ℝ)+1))
  obtain ⟨L, hL, hcost⟩ := small_threshold ha hb (show 0 < γ by dsimp [γ]; positivity)
  obtain ⟨T, hT, ε, hε, hε1, l, hl, M, hreadout⟩ :=
    variance_spike_readout c D p hD (out != q) L hL
  refine ⟨T, hT, ε, hε, hε1, k*l, mul_pos hk hl, max N M, ?_⟩
  intro n hn hN
  change max N M ≤ n c at hN
  have hs := hchain T (out != q) n hn ((le_max_left _ _).trans hN)
    (L * (n c : ℝ) ^ η) (mul_nonneg hL.le (Real.rpow_nonneg (by positivity) _))
  have hExp : η * γ = exponent D p out := by
    rw [hβ]
    have hD' : D / 2 - 1 + 1 = D / 2 := by omega
    dsimp [η, γ]
    have hpow : ((p : ℝ)+1)^(D/2) = ((p : ℝ)+1)^(D/2-1) * ((p : ℝ)+1) := by
      conv_lhs => rw [← hD', pow_succ]
    rw [hpow]
    field_simp
  have hc := threshold_cost (η := η) hL hcost (n c)
  rw [hExp] at hc
  change ENNReal.ofReal (k * Real.exp (-(b * (L * (n c : ℝ)^η)^γ))) ≤ _ at hs
  rw [hc] at hs
  calc
    _ = ENNReal.ofReal l * ENNReal.ofReal (k * Real.exp (-(a * (n c : ℝ)^exponent D p out))) := by
      rw [← ENNReal.ofReal_mul hl.le]
      congr 1
      change k * l * Real.exp (-(a * (n c : ℝ)^exponent D p out)) =
        l * (k * Real.exp (-(a * (n c : ℝ)^exponent D p out)))
      ring
    _ ≤ _ := (mul_le_mul' (le_refl (ENNReal.ofReal l)) hs).trans (hreadout n hn ((le_max_right _ _).trans hN))

/-- The initial Gaussian spike and round trips in the power family. -/
theorem power_spike_tail (c : C) (D p q out : ℕ) (hD : 1 ≤ D)
    {a : ℝ} (ha : 0 < a)
    (hβ : exponent D p out = 2 / (((out : ℝ)+1) * ((p : ℝ)+1)^((D-1)/2))) :
    ∃ T : ℝ, 1 ≤ T ∧ LocalLower (powerWitness c D p out T (out != q)) (exponent D p out) a 1 := by
  obtain ⟨k, hk, b, hb, N, hchain⟩ := chain_coordinate_tail c D p hD
  let γ : ℝ := 2 / ((p : ℝ)+1)^((D-1)/2)
  let η : ℝ := 1 / ((out : ℝ)+1)
  obtain ⟨L, hL, hcost⟩ := small_threshold ha hb (show 0 < γ by dsimp [γ]; positivity)
  obtain ⟨T, hT, M, hreadout⟩ := power_spike_readout c D p out hD (out != q) L hL
  refine ⟨T, hT, k, hk, max N M, ?_⟩
  intro n hn hN
  change max N M ≤ n c at hN
  let base := chain c D p (reluPow out T) false id
  let κ := (base.center (fun _ => 1))⁻¹
  have hs := hchain (fun x => κ * reluPow out T x) (out != q) (fun x => min x 2) n hn
    ((le_max_left _ _).trans hN) (L * (n c : ℝ)^η)
    (mul_nonneg hL.le (Real.rpow_nonneg (by positivity) _))
  have hExp : η * γ = exponent D p out := by
    rw [hβ]
    dsimp [η, γ]
    field_simp
  have hc := threshold_cost (η := η) hL hcost (n c)
  rw [hExp] at hc
  change ENNReal.ofReal (k * Real.exp (-(b * (L * (n c : ℝ)^η)^γ))) ≤ _ at hs
  rw [hc] at hs
  exact hs.trans (measure_mono (hreadout n hn ((le_max_right _ _).trans hN)))

/-- Family B, including the odd-depth clipped readout in §3. -/
theorem variance_lower (c : C) (D p q out : ℕ) (hD : 2 ≤ D) (hp : 1 ≤ p)
    (hout : OutputLabel p q out) {a : ℝ} (ha : 0 < a)
    (hβ : exponent D p out = 1 / ((p : ℝ)+1) ^ (D/2)) :
    ∃ T : ℝ, 1 ≤ T ∧
      let P := varianceWitness c D p T (out != q)
      P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
        ∃ ε > (0 : ℝ), ε ≤ 1 ∧ LocalLower P (exponent D p out) a ε := by
  obtain ⟨T, hT, ε, hε, hε1, ht⟩ := variance_spike_tail c D p q out hD ha hβ
  obtain ⟨hv, hd, ho⟩ := variance_valid c D p q out hD hp hout T
  exact ⟨T, hT, hv, hd, ho, ε, hε, hε1, ht⟩

/-- Family C through the test or through a terminal moment, with cost made small by the threshold. -/
theorem power_lower (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out)
    {a : ℝ} (ha : 0 < a)
    (hβ : exponent D p out = 2 / (((out : ℝ)+1) * ((p : ℝ)+1)^((D-1)/2))) :
    ∃ T : ℝ, 1 ≤ T ∧
      let P := powerWitness c D p out T (out != q)
      P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧ LocalLower P (exponent D p out) a 1 := by
  obtain ⟨T, hT, ht⟩ := power_spike_tail c D p q out hD ha hβ
  obtain ⟨hv, hd, ho⟩ := power_valid c D p q out hD hout T
  exact ⟨T, hT, hv, hd, ho, ht⟩


end TensorEngine.VardimReal.BetaStar
