/- Both sides of the SDE filter claims of area Schedules (`tensor_engine/claims/schedules.py`): the moment laws behind
   the exponent readings `core.schedule` computes from `sde_moment_candidate`, `sde_filtered_noise`,
   `sde_fixed_mean_response` and `sde_fixed_integrated_covariance`. Imported by `Proofs/Schedules.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace SchedSides

/-- The bias-corrected EMA weights sum to 1 and their squares to Θ(max(1/k, 1 - β)). -/
theorem ema_weights (β : ℝ) (k : ℕ) (h0 : 0 ≤ β) (h1 : β < 1) (hk : 0 < k) :
    ∑ j ∈ Finset.range k, (1 - β) * β ^ j / (1 - β ^ k) = 1 ∧
    max (1 / (k : ℝ)) ((1 - β) / 2) ≤ ∑ j ∈ Finset.range k, ((1 - β) * β ^ j / (1 - β ^ k)) ^ 2 ∧
    ∑ j ∈ Finset.range k, ((1 - β) * β ^ j / (1 - β ^ k)) ^ 2 ≤ 2 * max (1 / (k : ℝ)) (1 - β) := by
  have hbk : β ^ k < 1 := pow_lt_one₀ h0 h1 hk.ne'
  have hS : 0 < 1 - β ^ k := by linarith
  have hb : 0 < 1 - β := by linarith
  -- G (1 - β) = 1 - β^k for the geometric sum G
  have hG : (∑ j ∈ Finset.range k, β ^ j) * (1 - β) = 1 - β ^ k := by
    have := geom_sum_mul β k
    linarith
  have hG2 : (∑ j ∈ Finset.range k, (β ^ 2) ^ j) * (1 - β ^ 2) = (1 - β ^ k) * (1 + β ^ k) := by
    have := geom_sum_mul (β ^ 2) k
    rw [← pow_mul, mul_comm 2 k, pow_mul] at this
    nlinarith [this]
  have hGpos : 0 < ∑ j ∈ Finset.range k, β ^ j := by
    have := hG
    nlinarith
  set w : ℕ → ℝ := fun j => (1 - β) * β ^ j / (1 - β ^ k) with hw
  have hsum : ∑ j ∈ Finset.range k, w j = 1 := by
    simp only [hw, ← Finset.sum_div, ← Finset.mul_sum]
    rw [div_eq_one_iff_eq hS.ne', mul_comm, hG]
  have hsq : ∑ j ∈ Finset.range k, w j ^ 2
      = (1 - β) * (1 + β ^ k) / ((1 + β) * (1 - β ^ k)) := by
    have h : ∀ j, w j ^ 2 = (1 - β) ^ 2 / (1 - β ^ k) ^ 2 * (β ^ 2) ^ j := by
      intro j
      simp only [hw]
      rw [div_pow, mul_pow, ← pow_mul, ← pow_mul, mul_comm j 2]
      ring
    simp only [h, ← Finset.mul_sum]
    have h1b : 0 < 1 + β := by linarith
    have hden : (1 - β ^ 2) = (1 - β) * (1 + β) := by ring
    have hH : ∑ j ∈ Finset.range k, (β ^ 2) ^ j = (1 - β ^ k) * (1 + β ^ k) / ((1 - β) * (1 + β)) := by
      rw [eq_div_iff (by positivity), ← hden, hG2]
    rw [hH]
    field_simp
  have hw0 : ∀ j ∈ Finset.range k, 0 ≤ w j ∧ w j ≤ (1 - β) / (1 - β ^ k) := by
    intro j _
    simp only [hw]
    refine ⟨by positivity, ?_⟩
    apply div_le_div_of_nonneg_right _ hS.le
    exact mul_le_of_le_one_right hb.le (pow_le_one₀ h0 h1.le)
  refine ⟨hsum, ?_, ?_⟩
  · apply max_le
    · -- Cauchy–Schwarz: 1 = (∑ w)^2 ≤ k ∑ w^2
      have cs := sq_sum_le_card_mul_sum_sq (s := Finset.range k) (f := w)
      rw [hsum, Finset.card_range] at cs
      have hk' : (0 : ℝ) < k := by exact_mod_cast hk
      rw [div_le_iff₀ hk']
      linarith
    · rw [hsq]
      have h1b : 0 < 1 + β := by linarith
      rw [le_div_iff₀ (by positivity)]
      nlinarith [pow_nonneg h0 k, mul_pos hb hS]
  · -- ∑ w^2 ≤ (max w) ∑ w = (1 - β) / (1 - β^k) = 1 / G ≤ 2 max (1/k) (1 - β)
    have hle : ∑ j ∈ Finset.range k, w j ^ 2 ≤ (1 - β) / (1 - β ^ k) := by
      calc ∑ j ∈ Finset.range k, w j ^ 2 ≤ ∑ j ∈ Finset.range k, (1 - β) / (1 - β ^ k) * w j := by
            apply Finset.sum_le_sum
            intro j hj
            obtain ⟨a, b⟩ := hw0 j hj
            nlinarith
        _ = (1 - β) / (1 - β ^ k) := by rw [← Finset.mul_sum, hsum, mul_one]
    refine hle.trans ?_
    rcases le_or_gt (1 / 2) (β ^ k) with hbig | hsmall
    · -- every β^j ≥ β^k ≥ 1/2, so G ≥ k/2
      have hGk : (k : ℝ) / 2 ≤ ∑ j ∈ Finset.range k, β ^ j := by
        have : ∀ j ∈ Finset.range k, (1 : ℝ) / 2 ≤ β ^ j := by
          intro j hj
          exact hbig.trans (pow_le_pow_of_le_one h0 h1.le (Finset.mem_range.mp hj).le)
        have := Finset.card_nsmul_le_sum (Finset.range k) (fun j => β ^ j) (1 / 2) this
        simp only [Finset.card_range, nsmul_eq_mul] at this
        linarith
      have hk' : (0 : ℝ) < k := by exact_mod_cast hk
      have : (1 - β) / (1 - β ^ k) = 1 / ∑ j ∈ Finset.range k, β ^ j := by
        rw [← hG]
        field_simp
      rw [this]
      calc 1 / ∑ j ∈ Finset.range k, β ^ j ≤ 1 / ((k : ℝ) / 2) :=
            one_div_le_one_div_of_le (by positivity) hGk
        _ = 2 * (1 / (k : ℝ)) := by ring
        _ ≤ 2 * max (1 / (k : ℝ)) (1 - β) := by gcongr; exact le_max_left _ _
    · have : (1 - β) / (1 - β ^ k) ≤ 2 * (1 - β) := by
        rw [div_le_iff₀ hS]
        nlinarith
      exact this.trans (by gcongr; exact le_max_right _ _)

section Moments

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The mean of n independent centred terms of second moment s² has root second moment |s| / √n. -/
theorem mean_rms (n : ℕ) (s : ℝ) (ξ : Fin n → Ω → ℝ) (hn : 0 < n) (hL2 : ∀ j, MemLp (ξ j) 2 volume)
    (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0) (hvar : ∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) :
    Real.sqrt (∫ ω, (((n : ℝ))⁻¹ * ∑ j, ξ j ω) ^ 2) = |s| / Real.sqrt n := by
  have h := second_moment_weighted n s ξ (fun _ => ((n : ℝ))⁻¹) hL2 hind hmean hvar
  have hint : ∀ ω, (((n : ℝ))⁻¹ * ∑ j, ξ j ω) ^ 2 = (∑ j, ξ j ω * ((n : ℝ))⁻¹) ^ 2 := by
    intro ω
    rw [← Finset.sum_mul, mul_comm]
  simp_rw [hint]
  rw [h]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn' : (n : ℝ) ≠ 0 := by positivity
  rw [show s ^ 2 * ((n : ℝ) * ((n : ℝ))⁻¹ ^ 2) = s ^ 2 / n by field_simp,
    Real.sqrt_div (sq_nonneg s), Real.sqrt_sq_eq_abs]

/-- A filter of unit weight sum applied to mean plus independent centred noise: second moment A² + s² ∑ w². -/
theorem filtered_second_moment (n : ℕ) (A s : ℝ) (w : Fin n → ℝ) (ξ : Fin n → Ω → ℝ) (hw : ∑ j, w j = 1)
    (hL2 : ∀ j, MemLp (ξ j) 2 volume) (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0)
    (hvar : ∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, w j * (A + ξ j ω)) ^ 2 = A ^ 2 + s ^ 2 * ∑ j, w j ^ 2 := by
  set Y : Ω → ℝ := fun ω => ∑ j, ξ j ω * w j with hY
  have hY2 : MemLp Y 2 volume := memLp_finsetSum _ fun j _ => (hL2 j).mul_const (w j)
  have hYi : Integrable Y volume := hY2.integrable one_le_two
  have hYsq : Integrable (fun ω => Y ω ^ 2) volume := hY2.integrable_sq
  have hYmean : ∫ ω, Y ω = 0 := by
    simp only [hY]
    rw [integral_finsetSum _ fun j _ => ((hL2 j).integrable one_le_two).mul_const (w j)]
    exact Finset.sum_eq_zero fun j _ => by rw [integral_mul_const, hmean j, zero_mul]
  have hexp : ∀ ω, (∑ j, w j * (A + ξ j ω)) ^ 2 = A ^ 2 + (2 * A) * Y ω + Y ω ^ 2 := by
    intro ω
    have : ∑ j, w j * (A + ξ j ω) = A + Y ω := by
      simp only [hY, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hw, one_mul]
      congr 1
      exact Finset.sum_congr rfl fun j _ => mul_comm _ _
    rw [this]
    ring
  have hlin : Integrable (fun ω => 2 * A * Y ω) volume := hYi.const_mul _
  have haff : Integrable (fun ω => A ^ 2 + 2 * A * Y ω) volume := (integrable_const _).add hlin
  simp_rw [hexp]
  rw [integral_add haff hYsq, integral_add (integrable_const _) hlin, integral_const_mul, hYmean,
    second_moment_weighted n s ξ w hL2 hind hmean hvar]
  simp

/-- The bias-corrected EMA of mean plus independent centred per-step noise: RMS² = mean² + s² Θ(max(1/k, 1 - β)). -/
theorem filtered_noise (β A s : ℝ) (k : ℕ) (ξ : Fin k → Ω → ℝ) (h0 : 0 ≤ β) (h1 : β < 1) (hk : 0 < k)
    (hL2 : ∀ j, MemLp (ξ j) 2 volume) (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0)
    (hvar : ∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) :
    A ^ 2 + s ^ 2 * max (1 / (k : ℝ)) ((1 - β) / 2) ≤
        ∫ ω, (∑ j : Fin k, (1 - β) * β ^ (j : ℕ) / (1 - β ^ k) * (A + ξ j ω)) ^ 2 ∧
      ∫ ω, (∑ j : Fin k, (1 - β) * β ^ (j : ℕ) / (1 - β ^ k) * (A + ξ j ω)) ^ 2 ≤
        A ^ 2 + 2 * s ^ 2 * max (1 / (k : ℝ)) (1 - β) := by
  obtain ⟨hsum, hlo, hhi⟩ := ema_weights β k h0 h1 hk
  rw [← Fin.sum_univ_eq_sum_range (fun j => (1 - β) * β ^ j / (1 - β ^ k)) k] at hsum
  rw [← Fin.sum_univ_eq_sum_range (fun j => ((1 - β) * β ^ j / (1 - β ^ k)) ^ 2) k] at hlo hhi
  rw [filtered_second_moment k A s (fun j => (1 - β) * β ^ (j : ℕ) / (1 - β ^ k)) ξ hsum hL2 hind hmean hvar]
  have hs := sq_nonneg s
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left hlo hs]
  · nlinarith [mul_le_mul_of_nonneg_left hhi hs]

/-- A linear filter passes the mean with exactly its DC gain, the noise means adding linearly. -/
theorem mean_response (k : ℕ) (A : ℝ) (w : Fin k → ℝ) (ξ : Fin k → Ω → ℝ)
    (hint : ∀ j, Integrable (ξ j) volume) :
    ∫ ω, ∑ j, w j * (A + ξ j ω) = (∑ j, w j) * A + ∑ j, w j * ∫ ω, ξ j ω := by
  have hterm : ∀ j, Integrable (fun ω => w j * (A + ξ j ω)) volume := fun j =>
    ((integrable_const A).add (hint j)).const_mul (w j)
  rw [integral_finsetSum _ fun j _ => hterm j, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_const_mul, integral_add (integrable_const A) (hint j)]
  simp [mul_add]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- Integrated covariance of a linear filter of uncorrelated noise: the cross moments of its output summed over
    every lag are the DC gain squared times the per-step second moment. -/
theorem integrated_covariance (k : ℕ) (s : ℝ) (w : ℕ → ℝ) (ξ : ℤ → Ω → ℝ)
    (hint : ∀ a b, Integrable (fun ω => ξ a ω * ξ b ω) volume)
    (hcross : ∀ a b, ∫ ω, ξ a ω * ξ b ω = if a = b then s ^ 2 else 0) :
    ∑ τ ∈ Finset.Icc (-(k : ℤ)) k,
        ∫ ω, (∑ i ∈ Finset.range k, w i * ξ (-(i : ℤ)) ω) * (∑ j ∈ Finset.range k, w j * ξ (τ - j) ω) =
      s ^ 2 * (∑ j ∈ Finset.range k, w j) ^ 2 := by
  have hlag : ∀ τ : ℤ,
      ∫ ω, (∑ i ∈ Finset.range k, w i * ξ (-(i : ℤ)) ω) * (∑ j ∈ Finset.range k, w j * ξ (τ - j) ω) =
        ∑ i ∈ Finset.range k, ∑ j ∈ Finset.range k,
          w i * w j * (if -(i : ℤ) = τ - j then s ^ 2 else 0) := by
    intro τ
    have hterm : ∀ i j : ℕ, Integrable (fun ω => w i * ξ (-(i : ℤ)) ω * (w j * ξ (τ - j) ω)) volume := by
      intro i j
      have := (hint (-(i : ℤ)) (τ - j)).const_mul (w i * w j)
      refine this.congr (Filter.Eventually.of_forall fun ω => ?_)
      show w i * w j * (ξ (-(i : ℤ)) ω * ξ (τ - j) ω) = _
      ring
    simp_rw [Finset.sum_mul_sum]
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hterm i j]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum _ fun j _ => hterm i j]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hcross, ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show w i * ξ (-(i : ℤ)) ω * (w j * ξ (τ - j) ω) = w i * w j * (ξ (-(i : ℤ)) ω * ξ (τ - j) ω)
    ring
  simp_rw [hlag]
  rw [Finset.sum_comm]
  have hinner : ∀ i ∈ Finset.range k, ∑ τ ∈ Finset.Icc (-(k : ℤ)) k, ∑ j ∈ Finset.range k,
      w i * w j * (if -(i : ℤ) = τ - j then s ^ 2 else 0) = ∑ j ∈ Finset.range k, w i * w j * s ^ 2 := by
    intro i hi
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hi' := Finset.mem_range.mp hi
    have hj' := Finset.mem_range.mp hj
    rw [Finset.sum_eq_single ((j : ℤ) - i)]
    · simp
    · intro τ _ hτ
      simp [show ¬(-(i : ℤ) = τ - j) from fun h => hτ (by linarith)]
    · intro hmem
      exact absurd (Finset.mem_Icc.mpr ⟨by omega, by omega⟩) hmem
  rw [Finset.sum_congr rfl hinner]
  simp only [← Finset.sum_mul, ← Finset.mul_sum]
  ring

end Moments

end SchedSides
end TensorEngine
