import TensorEngine.Proofs.VardimRate.BetaStar.TruncatedMGF
import TensorEngine.Proofs.Programs.Univ.Markov

open Filter MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {a β : ℝ}

/-- Weight for the quadratic Taylor remainder of a truncated tilt. -/
def trialWeight (a β x : ℝ) : ℝ := x^2 * Real.exp (a * |x|^β)

lemma trialWeight_nonneg (a β x : ℝ) : 0 ≤ trialWeight a β x := by
  unfold trialWeight
  positivity

lemma trialWeight_int (ha : 0 < a) (hβ : 0 < β) {H : Ω → ℝ} (hm : Measurable H)
    (h₀ : ∀ x, 0 ≤ H x) (hi : Integrable (fun x => Real.exp (a * H x ^ β)) μ) :
    Integrable (fun x => trialWeight (a/2) β (H x)) μ := by
  let K := ∫ x, Real.exp (a * H x ^ β) ∂μ
  have hk : 0 ≤ K := integral_nonneg fun _ => (Real.exp_pos _).le
  have ht (u : ℝ) (hu : 0 ≤ u) : μ {x | u ≤ |H x|} ≤ ENNReal.ofReal (K * Real.exp (-(a*u^β))) := by
    rw [Real.exp_neg, ← div_eq_mul_inv]
    refine le_trans (measure_mono ?_) (Programs.Univ.meas_ge_le_ofReal_integral hi
      (fun _ => (Real.exp_pos _).le) (Real.exp_pos _))
    intro x hx
    change u ≤ |H x| at hx
    rw [abs_of_nonneg (h₀ x)] at hx
    exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hu hx hβ.le) ha.le)
  simpa only [Real.rpow_two, sq_abs, trialWeight] using
    (BetaStar.tail_exponential_moment μ H hm hk ha hβ (j := 2) one_le_two ht).1

private lemma weight_shift {c u y z : ℝ} (hc : 0 < c) (hβ : 0 < β)
    (hu : 0 ≤ u) (hy : 0 ≤ y) (hz : |z| ≤ y+u) :
    trialWeight (c/4^β) β z ≤ 4 * trialWeight c β y +
      4 * (u^2 * Real.exp (c * (u/2)^β)) := by
  have h (v : ℝ) (hv : 0 ≤ v) (hvz : |z| ≤ 2*v) :
      trialWeight (c/4^β) β z ≤ 4 * (v^2 * Real.exp (c*(v/2)^β)) := by
    have hh : c/4^β * |z|^β ≤ c*(v/2)^β := by
      have hpow := Real.rpow_le_rpow (abs_nonneg z)
        (show |z| ≤ 4*(v/2) by linarith) hβ.le
      rw [Real.mul_rpow (by norm_num) (by positivity)] at hpow
      refine (mul_le_mul_of_nonneg_left hpow (by positivity : 0 ≤ c/4^β)).trans_eq ?_
      rw [← mul_assoc, div_mul_cancel₀ _ (by positivity)]
    unfold trialWeight
    rw [← mul_assoc]
    exact mul_le_mul (by nlinarith [sq_abs z, abs_nonneg z]) (Real.exp_le_exp.2 hh)
      (Real.exp_pos _).le (by positivity)
  rcases le_total u y with hle | hle
  · refine (h y hy (by linarith)).trans (le_add_of_le_of_nonneg ?_ (by positivity))
    unfold trialWeight
    rw [abs_of_nonneg hy]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (by positivity) (by linarith) hβ.le)
        hc.le)) (sq_nonneg _)) (by norm_num)
  exact (h u hu (by linarith)).trans (le_add_of_nonneg_left
    (mul_nonneg (by norm_num) (trialWeight_nonneg _ _ _)))

/-- The conditional mean can be absorbed into the same row moment with a smaller exponent. -/
lemma centered_trial_moment {c : ℝ} (hc : 0 < c) (hβ : 0 < β) {H X : Ω → ℝ}
    (hH : Measurable H) (hX : Measurable X) (hdom : ∀ y, |X y| ≤ H y)
    (hi : Integrable (fun y => trialWeight c β (H y)) μ) :
    let Z := fun y => X y - ∫ x, X x ∂μ
    Integrable Z μ ∧ (∫ y, Z y ∂μ) = 0 ∧
      Integrable (fun y => trialWeight (c/4^β) β (Z y)) μ ∧
      (∫ y, trialWeight (c/4^β) β (Z y) ∂μ) ≤ 20 * ∫ y, trialWeight c β (H y) ∂μ := by
  let W := fun y => trialWeight c β (H y)
  have hn (y) := (abs_nonneg _).trans (hdom y)
  have hw (y) : H y ^ 2 ≤ W y := le_mul_of_one_le_right (sq_nonneg _)
    (Real.one_le_exp_iff.2 (by positivity))
  have hiH : Integrable H μ := ((integrable_const 1).add hi).mono'
    hH.aestronglyMeasurable (ae_of_all _ fun y => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hn y)]
      change H y ≤ 1 + W y
      nlinarith [hw y])
  have hiX : Integrable X μ := hiH.mono' hX.aestronglyMeasurable
    (ae_of_all _ fun y => by simpa only [Real.norm_eq_abs] using hdom y)
  let u := ∫ y, H y ∂μ
  let z := ∫ y, X y ∂μ
  have hu : 0 ≤ u := integral_nonneg hn
  have hz : |z| ≤ u := abs_integral_le_integral_abs.trans (integral_mono hiX.abs hiH hdom)
  let L := Real.exp (c * (u/2)^β)
  have hL : u^2*L ≤ 4 * ∫ y, W y ∂μ := by
    have hpt (y) : (u*H y - u^2/2)*L ≤ 2 * W y := by
      by_cases hy : u/2 ≤ H y
      · have he : L ≤ Real.exp (c*|H y|^β) := Real.exp_le_exp.2
          (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (by positivity) (hy.trans (le_abs_self _))
            hβ.le) hc.le)
        change _ ≤ 2 * (H y ^ 2 * Real.exp _)
        rw [← mul_assoc 2]
        refine (mul_le_mul_of_nonneg_right (show u*H y - u^2/2 ≤ 2*H y^2 by nlinarith)
          (Real.exp_pos _).le).trans (mul_le_mul_of_nonneg_left he (by positivity))
      · exact le_trans (mul_nonpos_of_nonpos_of_nonneg
          (by nlinarith) (Real.exp_pos _).le) (mul_nonneg (by norm_num) (trialWeight_nonneg _ _ _))
    have hh := integral_mono (((hiH.const_mul u).sub (integrable_const (u^2/2))).mul_const L)
      (hi.const_mul 2) hpt
    simp only [Pi.sub_apply, integral_mul_const, integral_sub (hiH.const_mul u)
      (integrable_const (u^2/2)), integral_const_mul, integral_const, probReal_univ, one_smul] at hh
    change (u*u-u^2/2)*L ≤ 2 * ∫ y, W y ∂μ at hh
    linarith
  let Z := fun y => X y - z
  have hl (y) : trialWeight (c/4^β) β (Z y) ≤ 4 * W y + 4*(u^2*L) :=
    weight_shift hc hβ hu (hn y) ((abs_sub _ _).trans (add_le_add (hdom y) hz))
  have hZ : Integrable (fun y => trialWeight (c/4^β) β (Z y)) μ := by
    refine ((hi.const_mul 4).add (integrable_const (4*(u^2*L)))).mono' ?_ (ae_of_all _ fun y => ?_)
    · unfold trialWeight Z
      apply Measurable.aestronglyMeasurable
      fun_prop
    rw [Real.norm_eq_abs, abs_of_nonneg (trialWeight_nonneg _ _ _)]
    exact hl y
  refine ⟨hiX.sub (integrable_const z), ?_, hZ, ?_⟩
  · simp [integral_sub hiX (integrable_const _)]
  have he := integral_mono hZ ((hi.const_mul 4).fun_add (integrable_const (4*(u^2*L)))) hl
  rw [integral_add (hi.const_mul 4) (integrable_const _), integral_const_mul, integral_const,
    probReal_univ, one_smul] at he
  refine he.trans ?_
  unfold W at hL
  linarith

end TensorEngine.VardimReal.BorelTails
