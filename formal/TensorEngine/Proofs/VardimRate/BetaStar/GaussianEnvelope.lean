import TensorEngine.Proofs.Programs.GaussianGrowth
import TensorEngine.Proofs.VardimRate.SubWeibull

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The centered observable has a uniform Weibull tail over the given polynomial envelope. -/
theorem centered_gaussian_tail (d r : ℕ) (hr : 0 < r) (A : ℝ) :
    let α := min (1 : ℝ) (2/(r : ℝ))
    ∃ K ≥ (1 : ℝ), ∃ c > (0 : ℝ), ∀ f : (Fin d → ℝ) → ℝ,
      Measurable f → (∀ z, |f z| ≤ A * (1 + ‖z‖^r)) →
      Integrable f (Programs.stdPi d) ∧ ∀ u ≥ (0 : ℝ),
        (Programs.stdPi d) {z | u ≤ |f z - ∫ v, f v ∂Programs.stdPi d|} ≤
          ENNReal.ofReal (K * Real.exp (-(c*u^α))) := by
  let μ := Programs.stdPi d
  let α := min (1 : ℝ) (2/(r : ℝ))
  have hα : 0 < α := lt_min zero_lt_one (div_pos zero_lt_two (by exact_mod_cast hr))
  let a := 2 * max A 0
  let H (z : Fin d → ℝ) := a * (1+‖z‖)^r
  have hH : Integrable H μ := (Programs.integrable_one_add_norm_pow_stdPi d r).const_mul a
  have hnH (z) : 0 ≤ H z := by
    unfold H a
    positivity
  let M := ∫ z, H z ∂μ
  have hM : 0 ≤ M := integral_nonneg hnH
  let J (z : Fin d → ℝ) := H z + M
  have hJm : Measurable J := by
    unfold J H
    fun_prop
  have hJn (z) : 0 ≤ J z := add_nonneg (hnH z) hM
  have hJbound (z) : |J z| ≤ (a+M) * (1+‖z‖)^(r-1+1) := by
    rw [abs_of_nonneg (hJn z), Nat.sub_add_cancel (by omega : 1 ≤ r)]
    unfold J H
    rw [add_mul]
    have hp : 1 ≤ (1+‖z‖)^r := one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg _))
    linarith [mul_le_mul_of_nonneg_left hp hM]
  obtain ⟨c, hc, hint⟩ :=
    VardimReal.Forward.integrable_exp_rpow_of_growth (q := r-1) hJm hJbound
  have hInt : Integrable (fun z => Real.exp (c * |J z|^α)) μ := by
    simpa only [α, μ, show ((r-1 : ℕ) : ℝ) + 1 = r by
      exact_mod_cast (Nat.sub_add_cancel (by omega : 1 ≤ r))] using hint
  let K := max 1 (∫ z, Real.exp (c * |J z|^α) ∂μ)
  refine ⟨K, le_max_left _ _, c, hc, ?_⟩
  intro f hf hfG
  have hG (z) : |f z| ≤ H z := by
    refine (hfG z).trans ?_
    have h1 : 1 ≤ (1+‖z‖)^r := one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg _))
    have h2 : ‖z‖^r ≤ (1+‖z‖)^r :=
      pow_le_pow_left₀ (norm_nonneg _) (by linarith) _
    unfold H a
    have hA : 0 ≤ max A 0 := le_max_right _ _
    calc
      _ ≤ max A 0 * (1+‖z‖^r) := mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity)
      _ ≤ max A 0 * ((1+‖z‖)^r+(1+‖z‖)^r) :=
        mul_le_mul_of_nonneg_left (add_le_add h1 h2) hA
      _ = _ := by ring
  have hfi : Integrable f μ := hH.mono' hf.aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by simpa only [Real.norm_eq_abs] using hG z)
  have hmu : |∫ z, f z ∂μ| ≤ M := by
    unfold M
    exact abs_integral_le_integral_abs.trans (integral_mono hfi.abs hH hG)
  let X (z : Fin d → ℝ) := |f z - ∫ v, f v ∂μ| ^ α
  have hXm : Measurable X := by
    unfold X
    fun_prop (disch := positivity)
  have hXbound (z) : X z ≤ |J z|^α := by
    apply Real.rpow_le_rpow (abs_nonneg _) _ hα.le
    rw [abs_of_nonneg (hJn z)]
    exact (abs_sub _ _).trans (add_le_add (hG z) hmu)
  have hXint : Integrable (fun z => Real.exp (c * X z)) μ := hInt.mono'
    (Real.measurable_exp.comp (hXm.const_mul c)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hXbound z) hc.le))
  refine ⟨hfi, fun u hu => ?_⟩
  have hmgf : mgf X μ c ≤ K :=
    (integral_mono hXint hInt (fun z => Real.exp_le_exp.mpr
      (mul_le_mul_of_nonneg_left (hXbound z) hc.le))).trans (le_max_right _ _)
  have hsubset : {z | u ≤ |f z - ∫ v, f v ∂μ|} ⊆ {z | u ^ α ≤ X z} :=
    fun z hz => Real.rpow_le_rpow hu hz hα.le
  refine (measure_mono hsubset).trans ?_
  rw [← ofReal_measureReal (measure_ne_top _ _)]
  apply ENNReal.ofReal_le_ofReal
  have hb := (measure_ge_le_exp_mul_mgf (X := X) (u^α) hc.le hXint).trans
    (mul_le_mul_of_nonneg_left hmgf (Real.exp_pos _).le)
  simpa only [neg_mul, mul_comm (Real.exp _)] using hb

end TensorEngine.VardimReal.BetaStar
