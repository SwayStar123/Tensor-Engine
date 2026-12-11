-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Truncation
import Mathlib.Probability.Moments.Basic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Remove values strictly outside the truncation interval. -/
def truncate {Ω : Type} (M : ℝ) (X : Ω → ℝ) : Ω → ℝ :=
  {x | |X x| ≤ M}.indicator X

/-- The mean lost by truncation is exponentially small. -/
theorem trunc_mean_bound {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : Ω → ℝ) (hX : Measurable X) (hXi : Integrable X μ) (hmean : ∫ x, X x ∂μ = 0)
    {K c α M : ℝ} (hM : 0 ≤ M) (hK : 0 ≤ K) (hc : 0 < c) (hα : 0 < α)
    (htail : ∀ u ≥ (0 : ℝ), μ {x | u ≤ |X x|} ≤ ENNReal.ofReal (K * Real.exp (-(c*u^α)))) :
    |∫ x, truncate M X x ∂μ| ≤ truncBias K c α * Real.exp (-(c/2*M^α)) := by
  let A := {x | |X x| ≤ M}
  have hAm : MeasurableSet A := measurableSet_le (continuous_abs.measurable.comp hX) measurable_const
  let Y := truncate M X
  let Z := Aᶜ.indicator X
  have hY : Integrable Y μ := hXi.indicator hAm
  have hZ : Integrable Z μ := hXi.indicator hAm.compl
  have hsplit : Y + Z = X := by
    funext x
    by_cases hx : x ∈ A <;> simp [Y, Z, truncate, A, hx]
  have hsum := integral_add hY hZ
  change (∫ x, (Y + Z) x ∂μ) = _ at hsum
  rw [hsplit, hmean] at hsum
  have heq : (∫ x, Y x ∂μ) = -(∫ x, Z x ∂μ) := by linarith
  obtain ⟨hi, h⟩ := tail_exponential_moment μ X hX hK hc hα (j := 1) le_rfl htail
  have hb : (∫ x, |X x| * Real.exp (c/2*|X x|^α) ∂μ) ≤ truncBias K c α := by
    simpa only [truncBias, tailWeight, show c/2*α = c*α/2 by ring, sub_self, Real.rpow_zero, Real.rpow_one, one_mul, zero_add] using h
  have hp (x) : |Z x| ≤ Real.exp (-(c/2*M^α)) * (|X x| * Real.exp (c/2*|X x|^α)) := by
    by_cases hx : x ∈ A
    · change |Aᶜ.indicator X x| ≤ _
      rw [indicator_of_notMem (by simpa using hx), abs_zero]
      positivity
    · change |Aᶜ.indicator X x| ≤ _
      rw [indicator_of_mem (show x ∈ Aᶜ from hx)]
      have hlt : M ≤ |X x| := (not_le.mp hx).le
      have hexp : 1 ≤ Real.exp (-(c/2*M^α)) * Real.exp (c/2*|X x|^α) := by
        rw [← Real.exp_add, ← Real.exp_zero]
        apply Real.exp_le_exp.mpr
        have hpow : M ^ α ≤ |X x| ^ α := Real.rpow_le_rpow hM hlt hα.le
        linarith [mul_le_mul_of_nonneg_left hpow (half_pos hc).le]
      calc
        |X x| = |X x| * 1 := (mul_one _).symm
        _ ≤ |X x| * (Real.exp (-(c/2*M^α)) * Real.exp (c/2*|X x|^α)) :=
          mul_le_mul_of_nonneg_left hexp (abs_nonneg _)
        _ = _ := by ring
  change |∫ x, Y x ∂μ| ≤ _
  rw [heq, abs_neg]
  refine abs_integral_le_integral_abs.trans ?_
  have hi' : Integrable (fun x => |X x| * Real.exp (c/2*|X x|^α)) μ := by
    simpa only [Real.rpow_one] using hi
  refine (integral_mono hZ.abs (hi'.const_mul _) hp).trans ?_
  rw [integral_const_mul, mul_comm]
  exact mul_le_mul_of_nonneg_right hb (Real.exp_pos _).le

/-- Truncation preserves the admissible pointwise exponential weight. -/
theorem truncate_mul_abs_le {Ω : Type} (X : Ω → ℝ) {M c α lam : ℝ}
    (hM : 0 < M) (hc : 0 < c) (hα : 0 < α) (hα1 : α ≤ 1)
    (hlam : lam ≤ c/2*M^(α-1)) (x : Ω) :
    lam * |truncate M X x| ≤ c/2 * |X x|^α := by
  unfold truncate
  by_cases hx : |X x| ≤ M
  · rw [indicator_of_mem (show x ∈ {z | |X z| ≤ M} from hx)]
    rcases (abs_nonneg (X x)).eq_or_lt with hzero | hpos
    · rw [← hzero, mul_zero, Real.zero_rpow hα.ne', mul_zero]
    · have hpow := Real.rpow_le_rpow_of_nonpos hpos hx (sub_nonpos.mpr hα1)
      calc
        _ ≤ c/2*M^(α-1)*|X x| := mul_le_mul_of_nonneg_right hlam (abs_nonneg _)
        _ ≤ c/2*|X x|^(α-1)*|X x| :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpow (half_pos hc).le)
            (abs_nonneg _)
        _ = _ := by
          rw [mul_assoc, ← Real.rpow_add_one hpos.ne', sub_add_cancel]
  · rw [indicator_of_notMem (show x ∉ {z | |X z| ≤ M} from hx), abs_zero, mul_zero]
    positivity


/-- A one-variable truncated MGF bound with the exact coefficients in the Nagaev estimate. -/
theorem truncated_mgf_bound {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : Measurable X) (hXi : Integrable X μ) (hmean : ∫ x, X x ∂μ = 0)
    {K c α M lam : ℝ} (hK : 0 ≤ K) (hc : 0 < c) (hα : 0 < α) (hα1 : α ≤ 1)
    (hM : 0 < M) (hlam : 0 ≤ lam) (hlam' : lam ≤ c/2*M^(α-1))
    (htail : ∀ u ≥ (0 : ℝ), μ {x | u ≤ |X x|} ≤ ENNReal.ofReal (K * Real.exp (-(c*u^α)))) :
    Integrable (fun x => Real.exp (lam * truncate M X x)) μ ∧
      mgf (truncate M X) μ lam ≤
        Real.exp (lam * (truncBias K c α * Real.exp (-(c/2*M^α))) + lam^2 * truncB K c α) := by
  let A := {x | |X x| ≤ M}
  let Y := truncate M X
  let V (x : Ω) := |X x|^2 * Real.exp (c/2*|X x|^α)
  have hAm : MeasurableSet A := measurableSet_le (continuous_abs.measurable.comp hX) measurable_const
  have hYm : Measurable Y := hX.indicator hAm
  have hYi : Integrable Y μ := hXi.indicator hAm
  have hyabs (x) : |Y x| ≤ |X x| ∧ |Y x| ≤ M := by
    by_cases hx : x ∈ A
    · change |A.indicator X x| ≤ |X x| ∧ |A.indicator X x| ≤ M
      rw [indicator_of_mem hx]
      exact ⟨le_rfl, hx⟩
    · change |A.indicator X x| ≤ |X x| ∧ |A.indicator X x| ≤ M
      rw [indicator_of_notMem hx, abs_zero]
      exact ⟨abs_nonneg _, hM.le⟩
  have hExp : Integrable (fun x => Real.exp (lam*Y x)) μ :=
    (integrable_const (Real.exp (lam*M))).mono'
      (Real.measurable_exp.comp (hYm.const_mul lam)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
        exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left
          ((le_abs_self _).trans (hyabs x).2) hlam))
  obtain ⟨hV, hVb⟩ := tail_exponential_moment μ X hX hK hc hα (j := 2) (by norm_num) htail
  have hVi : Integrable V μ := by simpa only [V, Real.rpow_two] using hV
  have hVle : (∫ x, V x ∂μ) ≤ 2 * truncB K c α := by
    unfold truncB
    rw [show 2 * (K/2 * ∫ u in Ioi (0 : ℝ),
      (2*u + c*α/2 * u ^ (α+1)) * Real.exp (-(c/2*u^α))) =
      K * ∫ u in Ioi (0 : ℝ),
      (2*u + c*α/2 * u ^ (α+1)) * Real.exp (-(c/2*u^α)) by ring]
    simpa only [V, Real.rpow_two, tailWeight, show (2:ℝ)-1 = 1 by norm_num,
      Real.rpow_one, show c/2*α = c*α/2 by ring, add_comm 1 α] using hVb
  have hpt (x) : Real.exp (lam*Y x) ≤ 1 + lam*Y x + (lam^2 / 2)*V x := by
    refine (exp_quadratic (lam*Y x)).trans ?_
    have hw := truncate_mul_abs_le X hM hc hα hα1 hlam' x
    have hw' : Real.exp (lam*|Y x|) ≤ Real.exp (c/2*|X x|^α) := Real.exp_le_exp.mpr hw
    have hs : |Y x|^2 ≤ |X x|^2 :=
      pow_le_pow_left₀ (abs_nonneg _) (hyabs x).1 _
    rw [abs_mul, abs_of_nonneg hlam, mul_pow, ← sq_abs (Y x)]
    have hprod := mul_le_mul hs hw' (Real.exp_pos _).le (sq_nonneg _)
    calc
      _ ≤ 1 + lam*Y x + (lam^2/2) * (|X x|^2 * Real.exp (c/2*|X x|^α)) := by
        have hb := mul_le_mul_of_nonneg_left hprod (by positivity : 0 ≤ lam^2/2)
        linarith
      _ = _ := rfl
  have hI := ((integrable_const (1 : ℝ)).fun_add (hYi.const_mul lam)).fun_add
    (hVi.const_mul (lam^2/2))
  have hbound := integral_mono hExp hI hpt
  rw [integral_add ((integrable_const (1 : ℝ)).fun_add (hYi.const_mul lam)) (hVi.const_mul (lam^2/2)),
      integral_add (integrable_const (1 : ℝ)) (hYi.const_mul lam), integral_const, probReal_univ,
      smul_eq_mul, mul_one, integral_const_mul, integral_const_mul] at hbound
  have hmu : (∫ x, Y x ∂μ) ≤ truncBias K c α * Real.exp (-(c/2*M^α)) :=
    (le_abs_self _).trans (trunc_mean_bound μ X hX hXi hmean hM.le hK hc hα htail)
  refine ⟨hExp, ?_⟩
  calc
    mgf Y μ lam ≤ 1 + lam*(∫ x, Y x ∂μ) + (lam^2/2)*(∫ x, V x ∂μ) := hbound
    _ ≤ (lam*(truncBias K c α * Real.exp (-(c/2*M^α))) + lam^2*truncB K c α) + 1 := by
      have h₁ := mul_le_mul_of_nonneg_left hmu hlam
      have h₂ := mul_le_mul_of_nonneg_left hVle (by positivity : 0 ≤ lam^2/2)
      linarith
    _ ≤ _ := Real.add_one_le_exp _

end TensorEngine.VardimReal.BetaStar
