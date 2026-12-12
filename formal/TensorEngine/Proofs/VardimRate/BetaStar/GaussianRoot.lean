import TensorEngine.Proofs.VardimRate.BetaStar.GaussianAverage

open MeasureTheory ProbabilityTheory Finset Set Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Root-N Gaussian fluctuation bound on the admissible Y window. -/
def RootLaw (d r : ℕ) (A : ℝ) : Prop :=
    ∃ K > (0 : ℝ), ∃ C₂ > (0 : ℝ), ∀ (N : ℕ), 16 ≤ N → ∀ (Y : ℝ),
    4 * Real.log N + C₂ ≤ Y → Y ≤ (N : ℝ) ^ (1 / ((r : ℝ) - 1)) →
    ∀ (f : (Fin d → ℝ) → ℝ), Measurable f → (∀ z, |f z| ≤ A * (1 + ‖z‖ ^ r)) →
      (Measure.pi fun _ : Fin N => Programs.stdPi d)
        {z | K * Real.sqrt Y ≤ |(∑ i, (f (z i) - ∫ x, f x ∂Programs.stdPi d)) / Real.sqrt N|} ≤
        ENNReal.ofReal (C₂ * Real.exp (-(Y/2)))

/-- Root-N fluctuations of polynomially bounded Gaussian observables. -/
theorem gaussian_root_fluctuation (d r : ℕ) (hr : 2 ≤ r) (A : ℝ) :
    RootLaw d r A := by
  obtain ⟨K,hK,c,hc,hgauss⟩ := gaussian_sum_bound d r (by omega) A
  let α : ℝ := 2/(r : ℝ)
  let B := truncB K c α
  let C₁ := truncBias K c α
  let L := max 4 (max (Real.sqrt (8*B)) (4 * (1/c)^(1/α)))
  let C₂ := max 1 (max (4*|C₁|) (2*K+2))
  have hr' : (2:ℝ) ≤ r := by exact_mod_cast hr
  have hr0 : (0:ℝ) < r := by linarith
  have hα : 0 < α := div_pos zero_lt_two hr0
  have hα' : α ≤ 1 := (div_le_iff₀ hr0).mpr (by linarith)
  have hB : 0 < B := truncB_pos (zero_lt_one.trans_le hK) hc hα
  have hL : 0 < L := lt_of_lt_of_le (by norm_num : (0:ℝ) < 4) (le_max_left _ _)
  have hC : 0 < C₂ := zero_lt_one.trans_le (le_max_left _ _)
  refine ⟨L, hL, C₂, hC, ?_⟩
  intro N hN Y hlow hhigh f hf hG
  have hn₁ : (1:ℝ) ≤ N := by exact_mod_cast (show 1 ≤ N by omega)
  have hn := zero_lt_one.trans_le hn₁
  have hlog : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg hn₁
  have hY₁ : 1 ≤ Y := by linarith [le_max_left (1:ℝ) (max (4*|C₁|) (2*K+2))]
  have hY := zero_lt_one.trans_le hY₁
  have hrm : 0 < (r:ℝ)-1 := by linarith
  have hYN : Y ≤ (N:ℝ) := by
    refine hhigh.trans ?_
    calc
      _ ≤ (N:ℝ)^(1:ℝ) := Real.rpow_le_rpow_of_exponent_le hn₁
        ((div_le_iff₀ hrm).mpr (by linarith))
      _ = _ := Real.rpow_one _
  have hNp : (N : ℝ) * Real.exp (-Y/2) ≤ 1 := by
    rw [← Real.exp_log hn, ← Real.exp_add, ← Real.exp_zero]
    apply Real.exp_le_exp.mpr
    linarith
  let t := L*Real.sqrt (Y*N)
  have ht : 0 < t := mul_pos hL (Real.sqrt_pos.2 (mul_pos hY hn))
  have hsqrtY : Y ≤ Real.sqrt (Y*N) := by
    have hsq : Y^2 ≤ Y*N := by
      rw [sq]
      exact mul_le_mul_of_nonneg_left hYN hY.le
    simpa only [Real.sqrt_sq hY.le] using Real.sqrt_le_sqrt hsq
  have hCost : Y ≤ c*(t/4)^α := by
    have hpow1 : Y^((r:ℝ)-1) ≤ N := by
      have hh := Real.rpow_le_rpow hY.le hhigh hrm.le
      rwa [one_div, Real.rpow_inv_rpow hn.le hrm.ne'] at hh
    have hpow2 : Y^(r:ℝ) ≤ Y*N := by
      rw [show (r:ℝ) = ((r:ℝ)-1)+1 by ring, Real.rpow_add hY, Real.rpow_one]
      rw [mul_comm Y]
      exact mul_le_mul_of_nonneg_right hpow1 hY.le
    have hpow3 : Y ≤ (Real.sqrt (Y*N))^α := by
      have hh := Real.rpow_le_rpow (Real.rpow_nonneg hY.le _) hpow2 (by positivity : 0 ≤ 1/(r:ℝ))
      rw [one_div, Real.rpow_rpow_inv hY.le hr0.ne'] at hh
      rw [Real.sqrt_eq_rpow, ← Real.rpow_mul (by positivity)]
      convert hh using 1
      unfold α
      ring
    have hl : 4*(1/c)^(1/α) ≤ L := (le_max_right _ _).trans (le_max_right _ _)
    have hl4 : (1/c)^(1/α) ≤ L/4 := by linarith only [hl]
    have hp : 1/c ≤ (L/4)^α := by
      have hh := Real.rpow_le_rpow (Real.rpow_nonneg (by positivity) _) hl4 hα.le
      rwa [one_div α, Real.rpow_inv_rpow (by positivity) hα.ne'] at hh
    have hcoef : 1 ≤ c*(L/4)^α := by
      have hh := mul_le_mul_of_nonneg_left hp hc.le
      rwa [mul_one_div_cancel hc.ne'] at hh
    unfold t
    rw [show L*Real.sqrt (Y*N)/4 = (L/4)*Real.sqrt (Y*N) by ring,
      Real.mul_rpow (by positivity) (Real.sqrt_nonneg _), ← mul_assoc]
    exact hpow3.trans (le_mul_of_one_le_left (Real.rpow_nonneg (Real.sqrt_nonneg _) _) hcoef)
  have hQuad : Y ≤ t^2/(8*B*N) := by
    have hl : Real.sqrt (8*B) ≤ L := (le_max_left _ _).trans (le_max_right _ _)
    have hl2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) hl 2
    rw [Real.sq_sqrt (by positivity)] at hl2
    apply (le_div_iff₀ (by positivity)).2
    unfold t
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    have hle := mul_le_mul_of_nonneg_right hl2 (show 0 ≤ Y*(N:ℝ) by positivity)
    linarith only [hle]
  have hC₁ : 4*|C₁| ≤ C₂ := (le_max_left _ _).trans (le_max_right _ _)
  have hCY : C₂ ≤ Y := by linarith
  have hbias : truncBias K c α * N * Real.exp (-(c/2 * (t/4)^α)) ≤ t/4 := by
    change C₁ * N * Real.exp (-(c/2 * (t/4)^α)) ≤ t/4
    have he : Real.exp (-(c/2*(t/4)^α)) ≤ Real.exp (-Y/2) :=
      Real.exp_le_exp.mpr (by linarith only [hCost])
    have hL4 : 4 ≤ L := le_max_left _ _
    have hty : 4*Y ≤ t :=
      (mul_le_mul_of_nonneg_left hsqrtY (by norm_num)).trans
        (mul_le_mul_of_nonneg_right hL4 (Real.sqrt_nonneg _))
    calc
      _ ≤ |C₁| * N * Real.exp (-(c/2*(t/4)^α)) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self _) hn.le) (Real.exp_pos _).le
      _ ≤ |C₁| * (N * Real.exp (-Y/2)) := by
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left he hn.le) (abs_nonneg _)
      _ ≤ |C₁| := by simpa using mul_le_mul_of_nonneg_left hNp (abs_nonneg C₁)
      _ ≤ t/4 := by linarith only [hC₁, hCY, hty,abs_nonneg C₁]
  have hαeq : min (1:ℝ) (2/(r:ℝ)) = α := min_eq_right hα'
  have hg := hgauss N (by omega) t ht (by simpa only [hαeq] using hbias) f hf hG
  rw [hαeq] at hg
  refine (measure_mono ?_).trans (hg.trans (ENNReal.ofReal_le_ofReal ?_))
  · intro z hz
    change L * Real.sqrt Y ≤ |(∑ i, (f (z i) - ∫ x, f x ∂Programs.stdPi d)) / Real.sqrt N| at hz
    rw [abs_div, abs_of_pos (Real.sqrt_pos.2 hn)] at hz
    have h := (le_div_iff₀ (Real.sqrt_pos.2 hn)).mp hz
    change t ≤ |∑ i, (f (z i) - ∫ x, f x ∂Programs.stdPi d)|
    simpa only [t, Real.sqrt_mul hY.le, mul_assoc] using h
  · have hmin := le_min hCost hQuad
    have he : Real.exp (-Y) = Real.exp (-Y/2)*Real.exp (-Y/2) := by
      rw [← Real.exp_add]
      congr 1
      ring
    calc
      _ ≤ 2*N*K*Real.exp (-Y) + 2*Real.exp (-Y) := add_le_add
        (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg hCost)) (by positivity))
        (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg hmin)) (by positivity))
      _ = 2*K*((N:ℝ)*Real.exp (-Y/2))*Real.exp (-Y/2) + 2*Real.exp (-Y) := by
        rw [he]
        ring
      _ ≤ 2*K*Real.exp (-Y/2) + 2*Real.exp (-Y/2) := by
        refine add_le_add ?_ (mul_le_mul_of_nonneg_left
          (Real.exp_le_exp.mpr (by linarith only [hY])) (by positivity))
        have h := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hNp (by positivity : 0 ≤ 2*K))
          (Real.exp_pos (-Y/2)).le
        simpa only [mul_one] using h
      _ ≤ C₂*Real.exp (-Y/2) := by
        rw [← add_mul]
        simpa only [neg_div] using mul_le_mul_of_nonneg_right
          ((le_max_right _ _).trans (le_max_right _ _) : 2*K+2 ≤ C₂) (Real.exp_pos (-Y/2)).le
      _ = C₂*Real.exp (-(Y/2)) := by rw [neg_div]

end TensorEngine.VardimReal.BetaStar
