import TensorEngine.Proofs.WidthRegion.ClassTail

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.WidthRegion

lemma exp_sub_one_le {u : ℝ} (h0 : 0 ≤ u) (h1 : u ≤ 1 / 2) : Real.exp u - 1 ≤ 2 * u := by
  have h := Real.add_one_le_exp (-u)
  have hpos : 0 < Real.exp (-u) := Real.exp_pos _
  have e : Real.exp u * Real.exp (-u) = 1 := by rw [← Real.exp_add]; simp
  have h2 : 1 - u ≤ Real.exp (-u) := by linarith
  have h3 : Real.exp u * (1 - u) ≤ 1 := by
    calc Real.exp u * (1 - u) ≤ Real.exp u * Real.exp (-u) :=
          mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le
      _ = 1 := e
  nlinarith [Real.exp_pos u]

section
variable {v : ℝ → ℝ} {C : ℝ} {p : ℕ}

/-- The constant of the closeness estimate. -/
def closeConst (C : ℝ) (p : ℕ) (d v₀ : ℝ) : ℝ :=
  √((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2)) * (2 / √v₀ + 2 * √(3 / 2) / v₀)

lemma closeConst_nonneg (C : ℝ) (p : ℕ) (d : ℝ) {v₀ : ℝ} (hv₀ : 0 < v₀) : 0 ≤ closeConst C p d v₀ := by
  unfold closeConst
  have := kap_nonneg (p * 2)
  positivity

/-- Gaussian averages at the empirical mean and variance are close to those at the limit. -/
lemma psi_close_empirical (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) {d v₀ : ℝ}
    (hv₀ : 0 < v₀) {γ θ D V : ℝ} (hγ : 0 ≤ γ) (hθ0 : 0 < θ) (hθ1 : θ ≤ 1) (hθv : θ ≤ v₀ / 2)
    (hγθ : γ * θ ≤ √v₀ / 2) (hD : |D - d| < θ) (hV : |V - v₀| < θ) :
    |Psi v (γ * D) V.toNNReal - Psi v (γ * d) v₀.toNNReal| ≤
      closeConst C p d v₀ * ((1 + γ) ^ (p + 1) * θ) := by
  have hC := nonneg_of_growth hv
  have hVlow : v₀ / 2 ≤ V := by linarith [(abs_lt.1 hV).1]
  have hVpos : 0 < V := by linarith
  have hV0 : V.toNNReal ≠ 0 := by
    rw [Ne, Real.toNNReal_eq_zero, not_le]
    exact hVpos
  have hv0 : v₀.toNNReal ≠ 0 := by
    rw [Ne, Real.toNNReal_eq_zero, not_le]
    exact hv₀
  have hcl := psi_close hvm hv hC (γ * D) (γ * d) hV0 hv0
  refine hcl.trans ?_
  have hVn : ((V.toNNReal : ℝ≥0) : ℝ) = V := Real.coe_toNNReal _ hVpos.le
  have hV'n : ((v₀.toNNReal : ℝ≥0) : ℝ) = v₀ := Real.coe_toNNReal _ hv₀.le
  have hmax : (((max V.toNNReal v₀.toNNReal : ℝ≥0)) : ℝ) = max V v₀ := by
    rw [NNReal.coe_max, hVn, hV'n]
  have hmin : (((min V.toNNReal v₀.toNNReal : ℝ≥0)) : ℝ) = min V v₀ := by
    rw [NNReal.coe_min, hVn, hV'n]
  have hmaxle : max V v₀ ≤ v₀ + 1 := by
    rw [max_le_iff]
    constructor
    · linarith [(abs_lt.1 hV).2]
    · linarith
  have hminge : v₀ / 2 ≤ min V v₀ := le_min hVlow (by linarith)
  have hminpos : 0 < min V v₀ := by linarith
  -- the second moment envelope
  have hsec : √(secEnv C p (γ * d) (max V.toNNReal v₀.toNNReal)) ≤
      √((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2)) * (1 + γ) ^ p := by
    have hsq : (NNReal.sqrt (max V.toNNReal v₀.toNNReal) : ℝ) ≤ 1 + v₀ := by
      rw [Real.coe_sqrt, hmax]
      have h1 : √(max V v₀) ≤ (1 + max V v₀) / 2 := by
        nlinarith [Real.sq_sqrt (le_trans hminpos.le (min_le_max)), sq_nonneg (√(max V v₀) - 1)]
      linarith
    have hbase : 1 + |γ * d| + (NNReal.sqrt (max V.toNNReal v₀.toNNReal) : ℝ) ≤ (2 + |d| + v₀) * (1 + γ) := by
      rw [abs_mul, abs_of_nonneg hγ]
      nlinarith [abs_nonneg d, mul_nonneg hγ (abs_nonneg d)]
    have h2 : secEnv C p (γ * d) (max V.toNNReal v₀.toNNReal) ≤
        (2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2) * ((1 + γ) ^ p) ^ 2 := by
      unfold secEnv
      have hk := kap_nonneg (p * 2)
      have hpow : (1 + |γ * d| + (NNReal.sqrt (max V.toNNReal v₀.toNNReal) : ℝ)) ^ (p * 2) ≤
          ((2 + |d| + v₀) * (1 + γ)) ^ (p * 2) :=
        pow_le_pow_left₀ (by positivity) hbase _
      calc (2 * C) ^ 2 * (1 + |γ * d| + (NNReal.sqrt (max V.toNNReal v₀.toNNReal) : ℝ)) ^ (p * 2) * kap (p * 2)
          ≤ (2 * C) ^ 2 * ((2 + |d| + v₀) * (1 + γ)) ^ (p * 2) * kap (p * 2) := by gcongr
        _ = _ := by rw [mul_pow, ← pow_mul, mul_comm p 2, pow_mul]; ring
    calc √(secEnv C p (γ * d) (max V.toNNReal v₀.toNNReal))
        ≤ √((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2) * ((1 + γ) ^ p) ^ 2) :=
          Real.sqrt_le_sqrt h2
      _ = _ := by
          rw [Real.sqrt_mul (by have := kap_nonneg (p * 2); positivity), Real.sqrt_sq (by positivity)]
  sorry

end

end TensorEngine.WidthRegion
