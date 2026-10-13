/- The executable exact GELU and its backward (`Ops.gelu`, `Ops.geluVjp`) evaluated over ℝ with the algorithm's erf
   (`realErf`: Maclaurin / continued fraction / ±1, exact arithmetic) in place of the true erf, against
   x Φ(x) and dy (Φ(x) + x φ(x)). The same generic `Ops.gelu` / `Ops.geluVjp` are used, with the `ScalarErf ℝ`
   instance replaced locally (`geluWith`, `geluVjpWith`); the difference is x/2 (e s − erf s), s = x √(1/2). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.ErfBridge.Total

namespace TensorEngine.ErfBridge

open TensorEngine.Ops Gelu

/-- `Ops.gelu` over ℝ with the erf function e. -/
noncomputable def geluWith (e : ℝ → ℝ) (x : ℝ) : ℝ :=
  letI : ScalarErf ℝ := ⟨Real.pi, e⟩
  Ops.gelu x

/-- `Ops.geluVjp` over ℝ with the erf function e. -/
noncomputable def geluVjpWith (e : ℝ → ℝ) (dy x : ℝ) : ℝ :=
  letI : ScalarErf ℝ := ⟨Real.pi, e⟩
  Ops.geluVjp dy x

theorem geluWith_eq (e : ℝ → ℝ) (x : ℝ) :
    geluWith e x = x * (1 / 2) * (1 + e (x * Real.sqrt (1 / 2))) := by
  simp only [geluWith, Ops.gelu, ofNat_real, sqrt_real, Nat.cast_ofNat]

theorem geluVjpWith_eq (e : ℝ → ℝ) (dy x : ℝ) :
    geluVjpWith e dy x = dy * ((1 / 2) * (1 + e (x * Real.sqrt (1 / 2))) +
      x * (2 / Real.sqrt Real.pi * Real.sqrt (1 / 2) * (1 / 2) * Real.exp (x * x * -(1 / 2)))) := by
  simp only [geluVjpWith, Ops.geluVjp, ofNat_real, sqrt_real, exp_real, Nat.cast_ofNat]

/-- With the true erf these are the shipped ℝ ops. -/
theorem geluWith_erf (x : ℝ) : geluWith (fun s => (ScalarErf.erf s : ℝ)) x = Ops.gelu x := rfl

theorem geluVjpWith_erf (dy x : ℝ) : geluVjpWith (fun s => (ScalarErf.erf s : ℝ)) dy x = Ops.geluVjp dy x := rfl

lemma arg_bound (x : ℝ) : |x * Real.sqrt (1 / 2)| ≤ |x| := by
  have h : Real.sqrt (1 / 2) ≤ 1 := by
    rw [Real.sqrt_le_one]; norm_num
  rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
  nlinarith [abs_nonneg x]

lemma arg_bound' (x : ℝ) (hx : |x| < 8) : |x * Real.sqrt (1 / 2)| < 6 := by
  have h : Real.sqrt (1 / 2) ≤ 3 / 4 := by
    rw [Real.sqrt_le_left (by norm_num)]; norm_num
  rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
  nlinarith [abs_nonneg x, Real.sqrt_nonneg (1 / 2)]

/-- |gelu with the algorithm's erf − x Φ(x)| ≤ (|x|/2) δ, δ = 1/(2·10^16); for |x| < 8 the bound is
    4 · 10^{-18} (every erf evaluation has |s| < 6). -/
theorem gelu_alg_bound (x : ℝ) :
    |geluWith realErf x - x * normCdf x| ≤ |x| / 2 * (1 / (2 * 10 ^ 16)) ∧
      (|x| < 8 → |geluWith realErf x - x * normCdf x| ≤ 4 / 10 ^ 18) := by
  have hg : x * normCdf x = geluWith (fun s => (ScalarErf.erf s : ℝ)) x := by
    rw [geluWith_erf, gelu_real]
  rw [hg, geluWith_eq, geluWith_eq]
  have e : x * (1 / 2) * (1 + realErf (x * Real.sqrt (1 / 2))) - x * (1 / 2) * (1 + ScalarErf.erf (x * Real.sqrt (1 / 2)))
      = x / 2 * (realErf (x * Real.sqrt (1 / 2)) - ScalarErf.erf (x * Real.sqrt (1 / 2))) := by ring
  rw [e, abs_mul, abs_div, abs_two]
  obtain ⟨h1, h2⟩ := realErf_sub_erf (x * Real.sqrt (1 / 2))
  constructor
  · exact mul_le_mul_of_nonneg_left h1 (by positivity)
  · intro hx
    have := h2 (arg_bound' x hx)
    calc |x| / 2 * |realErf (x * Real.sqrt (1 / 2)) - ScalarErf.erf (x * Real.sqrt (1 / 2))|
        ≤ 4 * (1 / 10 ^ 18) := by
          apply mul_le_mul (by linarith) this (abs_nonneg _) (by norm_num)
      _ = 4 / 10 ^ 18 := by ring

/-- |backward with the algorithm's erf − dy (Φ(x) + x φ(x))| ≤ |dy| δ / 2. -/
theorem geluVjp_alg_bound (dy x : ℝ) :
    |geluVjpWith realErf dy x - dy * (normCdf x + x * normPdf x)| ≤ |dy| / 2 * (1 / (2 * 10 ^ 16)) := by
  have hg : dy * (normCdf x + x * normPdf x) = geluVjpWith (fun s => (ScalarErf.erf s : ℝ)) dy x := by
    rw [geluVjpWith_erf, geluVjp_real]
  rw [hg, geluVjpWith_eq, geluVjpWith_eq]
  have e : dy * ((1 / 2) * (1 + realErf (x * Real.sqrt (1 / 2))) +
        x * (2 / Real.sqrt Real.pi * Real.sqrt (1 / 2) * (1 / 2) * Real.exp (x * x * -(1 / 2)))) -
      dy * ((1 / 2) * (1 + ScalarErf.erf (x * Real.sqrt (1 / 2))) +
        x * (2 / Real.sqrt Real.pi * Real.sqrt (1 / 2) * (1 / 2) * Real.exp (x * x * -(1 / 2))))
      = dy / 2 * (realErf (x * Real.sqrt (1 / 2)) - ScalarErf.erf (x * Real.sqrt (1 / 2))) := by ring
  rw [e, abs_mul, abs_div, abs_two]
  exact mul_le_mul_of_nonneg_left (realErf_sub_erf _).1 (by positivity)

end TensorEngine.ErfBridge
