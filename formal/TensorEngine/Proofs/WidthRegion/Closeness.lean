import TensorEngine.Proofs.WidthRegion.PsiClose
import TensorEngine.Proofs.WidthRegion.ClassTail

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.WidthRegion

lemma exp_sub_one_le {u : ℝ} (h0 : 0 ≤ u) (h1 : u ≤ 1 / 2) : Real.exp u - 1 ≤ 2 * u := by
  have h := Real.add_one_le_exp (-u)
  have hpos : 0 < Real.exp (-u) := Real.exp_pos _
  have e : Real.exp u * Real.exp (-u) = 1 := by
    rw [← Real.exp_add]
    simp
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

/-- The mean-shift factor of the closeness estimate. -/
lemma sqrt_exp_le {γ θ D V d v₀ : ℝ} (hv₀ : 0 < v₀) (hγ : 0 ≤ γ) (hθ0 : 0 < θ) (hγθ : γ * θ ≤ √v₀ / 2)
    (hD : |D - d| < θ) (hVpos : 0 < V) (hVlow : v₀ / 2 ≤ V) :
    √(Real.exp ((γ * D - γ * d) ^ 2 / V) - 1) ≤ 2 * (γ * θ) / √v₀ := by
  have hsq : (γ * D - γ * d) ^ 2 ≤ (γ * θ) ^ 2 := by
    rw [← mul_sub, mul_pow]
    have : (D - d) ^ 2 ≤ θ ^ 2 := by nlinarith [abs_lt.1 hD, sq_abs (D - d)]
    nlinarith [sq_nonneg γ]
  have hu : (γ * D - γ * d) ^ 2 / V ≤ 1 / 2 := by
    have h2 : (γ * θ) ^ 2 ≤ v₀ / 4 := by
      have := Real.sq_sqrt hv₀.le
      nlinarith [mul_nonneg hγ hθ0.le, Real.sqrt_nonneg v₀]
    rw [div_le_iff₀ hVpos]
    nlinarith
  have hu0 : 0 ≤ (γ * D - γ * d) ^ 2 / V := by positivity
  have h1 := exp_sub_one_le hu0 hu
  have h2 : (γ * D - γ * d) ^ 2 / V ≤ 2 * (γ * θ) ^ 2 / v₀ := by
    rw [div_le_div_iff₀ hVpos hv₀]
    nlinarith [sq_nonneg (γ * θ)]
  calc √(Real.exp ((γ * D - γ * d) ^ 2 / V) - 1) ≤ √(4 * (γ * θ) ^ 2 / v₀) :=
        Real.sqrt_le_sqrt (by
          have : 4 * (γ * θ) ^ 2 / v₀ = 2 * (2 * (γ * θ) ^ 2 / v₀) := by ring
          rw [this]
          linarith)
    _ = 2 * (γ * θ) / √v₀ := by
        rw [Real.sqrt_div (by positivity), Real.sqrt_mul (by norm_num), Real.sqrt_sq (by positivity)]
        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

/-- The variance-ratio factor of the closeness estimate. -/
lemma ratio_le {θ V v₀ : ℝ} (hv₀ : 0 < v₀) (hV : |V - v₀| < θ) (hVlow : v₀ / 2 ≤ V) :
    max V v₀ / min V v₀ - 1 ≤ 2 * θ / v₀ := by
  have hminge : v₀ / 2 ≤ min V v₀ := le_min hVlow (by linarith)
  have hminpos : 0 < min V v₀ := by linarith
  have h1 : max V v₀ - min V v₀ = |V - v₀| := by
    rcases le_total V v₀ with h | h
    · rw [max_eq_right h, min_eq_left h, abs_of_nonpos (by linarith)]
      ring
    · rw [max_eq_left h, min_eq_right h, abs_of_nonneg (by linarith)]
  rw [div_sub_one hminpos.ne', h1, div_le_div_iff₀ hminpos hv₀]
  nlinarith [abs_nonneg (V - v₀)]

/-- The second-moment envelope at the limit mean is polynomial in 1 + γ. -/
lemma sqrt_secEnv_le (C : ℝ) (p : ℕ) (d : ℝ) {v₀ γ : ℝ} (hv₀ : 0 < v₀) (hγ : 0 ≤ γ) (W : ℝ≥0)
    (hW : (W : ℝ) ≤ v₀ + 1) :
    √(secEnv C p (γ * d) W) ≤
      √((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2)) * (1 + γ) ^ p := by
  have hsq : (NNReal.sqrt W : ℝ) ≤ 1 + v₀ := by
    rw [Real.coe_sqrt]
    have h1 : √(W : ℝ) ≤ (1 + (W : ℝ)) / 2 := by
      nlinarith [Real.sq_sqrt (NNReal.coe_nonneg W), sq_nonneg (√(W : ℝ) - 1)]
    linarith
  have hbase : 1 + |γ * d| + (NNReal.sqrt W : ℝ) ≤ (2 + |d| + v₀) * (1 + γ) := by
    rw [abs_mul, abs_of_nonneg hγ]
    nlinarith [abs_nonneg d, mul_nonneg hγ (abs_nonneg d)]
  have hk := kap_nonneg (p * 2)
  have h2 : secEnv C p (γ * d) W ≤
      (2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2) * ((1 + γ) ^ p) ^ 2 := by
    unfold secEnv
    have hpow : (1 + |γ * d| + (NNReal.sqrt W : ℝ)) ^ (p * 2) ≤ ((2 + |d| + v₀) * (1 + γ)) ^ (p * 2) :=
      pow_le_pow_left₀ (by positivity) hbase _
    calc (2 * C) ^ 2 * (1 + |γ * d| + (NNReal.sqrt W : ℝ)) ^ (p * 2) * kap (p * 2)
        ≤ (2 * C) ^ 2 * ((2 + |d| + v₀) * (1 + γ)) ^ (p * 2) * kap (p * 2) := by gcongr
      _ = _ := by
        rw [mul_pow (2 + |d| + v₀) (1 + γ) (p * 2), pow_mul (1 + γ) p 2]
        ring
  calc √(secEnv C p (γ * d) W)
      ≤ √((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2) * ((1 + γ) ^ p) ^ 2) :=
        Real.sqrt_le_sqrt h2
    _ = _ := by rw [Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]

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
  have hsec := sqrt_secEnv_le C p d hv₀ hγ (max V.toNNReal v₀.toNNReal) (by
    rw [hmax]
    exact hmaxle)
  -- the mean-shift term
  have hexp : √(Real.exp ((γ * D - γ * d) ^ 2 / ((V.toNNReal : ℝ≥0) : ℝ)) - 1) ≤ 2 * (γ * θ) / √v₀ := by
    rw [hVn]
    exact sqrt_exp_le hv₀ hγ hθ0 hγθ hD hVpos hVlow
  -- the variance-ratio term
  -- the variance-ratio term
  have hratio : ((max V.toNNReal v₀.toNNReal : ℝ≥0) : ℝ) / ((min V.toNNReal v₀.toNNReal : ℝ≥0) : ℝ) - 1 ≤
      2 * θ / v₀ := by
    rw [hmax, hmin]
    exact ratio_le hv₀ hV hVlow
  have hratio0 : 0 ≤ ((max V.toNNReal v₀.toNNReal : ℝ≥0) : ℝ) / ((min V.toNNReal v₀.toNNReal : ℝ≥0) : ℝ) - 1 := by
    rw [hmax, hmin, sub_nonneg, le_div_iff₀ hminpos, one_mul]
    exact min_le_max
  have hsq0 : 0 ≤ √(3 / 2 : ℝ) := Real.sqrt_nonneg _
  have hγθ' : γ * θ ≤ (1 + γ) * θ := by nlinarith
  have hsv : 0 < √v₀ := Real.sqrt_pos.2 hv₀
  have hBnn : 0 ≤ √((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2)) * (1 + γ) ^ p := by
    have := kap_nonneg (p * 2)
    positivity
  have hstep1 : √(secEnv C p (γ * d) (max V.toNNReal v₀.toNNReal)) * (√(Real.exp ((γ * D - γ * d) ^ 2 /
        ((V.toNNReal : ℝ≥0) : ℝ)) - 1) + √(3 / 2) * (((max V.toNNReal v₀.toNNReal : ℝ≥0) : ℝ) /
        ((min V.toNNReal v₀.toNNReal : ℝ≥0) : ℝ) - 1)) ≤
      (√((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2)) * (1 + γ) ^ p) *
        (2 * (γ * θ) / √v₀ + √(3 / 2) * (2 * θ / v₀)) :=
    mul_le_mul hsec (add_le_add hexp (mul_le_mul_of_nonneg_left hratio hsq0))
      (add_nonneg (Real.sqrt_nonneg _) (mul_nonneg hsq0 hratio0)) hBnn
  have hinner : 2 * (γ * θ) / √v₀ + √(3 / 2) * (2 * θ / v₀) ≤
      (2 / √v₀ + 2 * √(3 / 2) / v₀) * ((1 + γ) * θ) := by
    have e : 2 * (γ * θ) / √v₀ + √(3 / 2) * (2 * θ / v₀) =
        (2 / √v₀) * (γ * θ) + (2 * √(3 / 2) / v₀) * θ := by ring
    have e2 : (2 / √v₀ + 2 * √(3 / 2) / v₀) * ((1 + γ) * θ) =
        (2 / √v₀) * ((1 + γ) * θ) + (2 * √(3 / 2) / v₀) * ((1 + γ) * θ) := by ring
    rw [e, e2]
    have h3 : θ ≤ (1 + γ) * θ := by nlinarith
    have h4 : 0 ≤ 2 / √v₀ := by positivity
    have h5 : 0 ≤ 2 * √(3 / 2) / v₀ := by positivity
    exact add_le_add (mul_le_mul_of_nonneg_left hγθ' h4) (mul_le_mul_of_nonneg_left h3 h5)
  refine hstep1.trans ?_
  calc (√((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2)) * (1 + γ) ^ p) *
        (2 * (γ * θ) / √v₀ + √(3 / 2) * (2 * θ / v₀))
      ≤ (√((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2)) * (1 + γ) ^ p) *
        ((2 / √v₀ + 2 * √(3 / 2) / v₀) * ((1 + γ) * θ)) := mul_le_mul_of_nonneg_left hinner hBnn
    _ = closeConst C p d v₀ * ((1 + γ) ^ (p + 1) * θ) := by
        unfold closeConst
        ring

end

end TensorEngine.WidthRegion
