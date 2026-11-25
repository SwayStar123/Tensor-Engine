import Mathlib

/-! Arithmetic of the pathwise constants of the second-order majorant (reference D = 64).
`kcalc` Theorem 6: a₀ = 2c₄ + b₄, a₁ = 4c₄ + 4b₄ with k₃ = 2/√64, t₄ = 63/64; on G (R₂² ≤ 4).
`qcalc` Q6: c_QQ = (2 + √(63/64))², a₂ = 767/32, a₃ = 407/8; on G (p ≤ 2, R*² ≤ 4). -/

theorem k_consts :
    let k3 : ℚ := 1 / 4
    let t4 : ℚ := 63 / 64
    let c4 : ℚ := 13 + 8 * k3 + t4
    let b4 : ℚ := 31 + 14 * k3 + t4
    2 * c4 + b4 = 4317 / 64 ∧ 4 * c4 + 4 * b4 = 1647 / 8 := by
  norm_num

theorem q_consts :
    (20 + 16 * (1 / 8) + 2 * (63 / 64) : ℚ) = 767 / 32 ∧
    (38 + 40 * (1 / 8) + 8 * (63 / 64) : ℚ) = 407 / 8 := by
  norm_num

/-- `c_QQ = (2 + √(63/64))² ≤ 8.953003`. -/
theorem cQQ_le : (2 + Real.sqrt (63 / 64)) ^ 2 ≤ 8.953003 := by
  have h : Real.sqrt (63 / 64) ≤ 0.9921568 := by
    rw [show (0.9921568 : ℝ) = Real.sqrt (0.9921568 ^ 2) from
      (Real.sqrt_sq (by norm_num)).symm]
    exact Real.sqrt_le_sqrt (by norm_num)
  have h0 : 0 ≤ Real.sqrt (63 / 64) := Real.sqrt_nonneg _
  nlinarith

/-- Key part on G: with `R = R₂² ≤ 4`, `ρ² R² (a₀ + a₁ρ) + 16 ρ² R ≤ 1143.25 ρ² + 3294 ρ³`. -/
theorem k_pathwise_on_G (ρ R : ℝ) (hρ : 0 ≤ ρ) (hR0 : 0 ≤ R) (hR : R ≤ 4) :
    ρ ^ 2 * R ^ 2 * (4317 / 64 + 1647 / 8 * ρ) + 16 * ρ ^ 2 * R
      ≤ 4573 / 4 * ρ ^ 2 + 3294 * ρ ^ 3 := by
  have h1 : R ^ 2 ≤ 16 := by nlinarith
  have hpos : 0 ≤ ρ ^ 2 * (4317 / 64 + 1647 / 8 * ρ) := by positivity
  have h2 : ρ ^ 2 * R ^ 2 * (4317 / 64 + 1647 / 8 * ρ)
      ≤ ρ ^ 2 * 16 * (4317 / 64 + 1647 / 8 * ρ) := by nlinarith
  have h3 : 16 * ρ ^ 2 * R ≤ 16 * ρ ^ 2 * 4 := by
    have : 0 ≤ ρ ^ 2 := by positivity
    nlinarith
  nlinarith

/-- Query part on G: with `p_u, p_v ≤ 2`, `R = R*² ≤ 4`, `c = c_QQ ≤ 8.953003`. -/
theorem q_pathwise_on_G (ρ pu pv R c : ℝ) (hρ : 0 ≤ ρ) (hpu0 : 0 ≤ pu) (hpu : pu ≤ 2)
    (hpv0 : 0 ≤ pv) (hpv : pv ≤ 2) (hR0 : 0 ≤ R) (hR : R ≤ 4) (hc0 : 0 ≤ c)
    (hc : c ≤ 8.953003) :
    ρ ^ 2 * (c * (1 + ρ) * pu ^ 2 * pv ^ 2 + (767 / 32 + 407 / 8 * ρ) * R * pu * pv + 2 * pu * pv)
      ≤ ρ ^ 2 * (2139 / 4 + 3829 / 4 * ρ) := by
  have hpp : pu * pv ≤ 4 := by nlinarith
  have hpp0 : 0 ≤ pu * pv := mul_nonneg hpu0 hpv0
  have hsq : pu ^ 2 * pv ^ 2 ≤ 16 := by
    have : pu ^ 2 * pv ^ 2 = (pu * pv) ^ 2 := by ring
    nlinarith
  have hsq0 : 0 ≤ pu ^ 2 * pv ^ 2 := by positivity
  have hRp : R * (pu * pv) ≤ 16 := by nlinarith
  have hRp0 : 0 ≤ R * (pu * pv) := mul_nonneg hR0 hpp0
  have hcr : 0 ≤ c * (1 + ρ) := by positivity
  have hcr' : c * (1 + ρ) ≤ 8.953003 * (1 + ρ) := by nlinarith
  have hA : 0 ≤ 767 / 32 + 407 / 8 * ρ := by positivity
  have t1 : c * (1 + ρ) * (pu ^ 2 * pv ^ 2) ≤ 8.953003 * (1 + ρ) * 16 := by
    have h1ρ : 0 ≤ 8.953003 * (1 + ρ) := by positivity
    calc c * (1 + ρ) * (pu ^ 2 * pv ^ 2) ≤ 8.953003 * (1 + ρ) * (pu ^ 2 * pv ^ 2) :=
          mul_le_mul_of_nonneg_right hcr' hsq0
      _ ≤ 8.953003 * (1 + ρ) * 16 := mul_le_mul_of_nonneg_left hsq h1ρ
  have t2 : (767 / 32 + 407 / 8 * ρ) * (R * (pu * pv)) ≤ (767 / 32 + 407 / 8 * ρ) * 16 :=
    mul_le_mul_of_nonneg_left hRp hA
  have inner : c * (1 + ρ) * pu ^ 2 * pv ^ 2 + (767 / 32 + 407 / 8 * ρ) * R * pu * pv + 2 * pu * pv
      ≤ 2139 / 4 + 3829 / 4 * ρ := by
    have e1 : c * (1 + ρ) * pu ^ 2 * pv ^ 2 = c * (1 + ρ) * (pu ^ 2 * pv ^ 2) := by ring
    have e2 : (767 / 32 + 407 / 8 * ρ) * R * pu * pv = (767 / 32 + 407 / 8 * ρ) * (R * (pu * pv)) := by
      ring
    rw [e1, e2]
    nlinarith
  exact mul_le_mul_of_nonneg_left inner (by positivity)

/-- Total on G: `Z2 ≤ 1678 ρ² + 4251.25 ρ³ ≤ 4252 ρ² (1 + ρ)`. -/
theorem total_on_G (ρ : ℝ) (hρ : 0 ≤ ρ) :
    (4573 / 4 * ρ ^ 2 + 3294 * ρ ^ 3) + ρ ^ 2 * (2139 / 4 + 3829 / 4 * ρ)
      = 1678 * ρ ^ 2 + 17005 / 4 * ρ ^ 3 ∧
    1678 * ρ ^ 2 + 17005 / 4 * ρ ^ 3 ≤ 4252 * ρ ^ 2 * (1 + ρ) := by
  refine ⟨by ring, ?_⟩
  have h2 : 0 ≤ ρ ^ 2 := by positivity
  have h3 : 0 ≤ ρ ^ 3 := by positivity
  nlinarith

#print axioms k_consts
#print axioms q_consts
#print axioms cQQ_le
#print axioms k_pathwise_on_G
#print axioms q_pathwise_on_G
#print axioms total_on_G
