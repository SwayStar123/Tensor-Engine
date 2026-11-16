/- damped_sign_gap: the damped step's pointwise and Gaussian mean-square gap from sign, and the Cauchy-Schwarz step. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import Mathlib.Basic.Real.Sign
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.MeasureTheory.Function.L1Space.Integrable
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Measure.Lebesgue.Integral
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open MeasureTheory ProbabilityTheory Filter

namespace TensorEngine
namespace AdamKernel

lemma signgap_abs_eq {ε y : ℝ} (hε : 0 < ε) (hy : y ≠ 0) :
    |y / (|y| + ε) - Real.sign y| = ε / (|y| + ε) := by
  rcases lt_or_gt_of_ne hy with hn | hp
  · have hd : 0 < -y + ε := by linarith
    rw [Real.sign_of_neg hn, abs_of_neg hn, sub_neg_eq_add, div_add_one hd.ne']
    rw [show y + (-y + ε) = ε by ring, abs_of_pos (div_pos hε hd)]
  · have hd : 0 < y + ε := add_pos hp hε
    rw [Real.sign_of_pos hp, abs_of_pos hp, div_sub_one hd.ne']
    rw [show y - (y + ε) = -ε by ring, neg_div, abs_neg,
      abs_of_pos (div_pos hε hd)]

lemma signgap_pointwise {ε : ℝ} (hε : 0 < ε) (y : ℝ) :
    |y / (|y| + ε) - Real.sign y| ≤ min 1 (ε / |y|) := by
  by_cases hy : y = 0
  · subst y
    norm_num
  · rw [signgap_abs_eq hε hy]
    have hd : 0 < |y| + ε := add_pos_of_nonneg_of_pos (abs_nonneg y) hε
    refine le_min ((div_le_one hd).2 ?_) ?_
    · linarith [abs_nonneg y]
    · exact div_le_div_of_nonneg_left hε.le (abs_pos.mpr hy) (by linarith)

lemma signgap_sq_le {ε : ℝ} (hε : 0 < ε) (y : ℝ) :
    (y / (|y| + ε) - Real.sign y) ^ 2 ≤ ε ^ 2 / (|y| + ε) ^ 2 := by
  by_cases hy : y = 0
  · subst y
    have h0 : (0 / (|(0 : ℝ)| + ε) - Real.sign 0) ^ 2 = 0 := by simp
    rw [h0]
    positivity
  · apply le_of_eq
    rw [← sq_abs (y / (|y| + ε) - Real.sign y), signgap_abs_eq hε hy, div_pow]

-- The nonnegative derivative also supplies integrability on the half-line.
lemma signgap_envelope_integral {ε : ℝ} (hε : 0 < ε) :
    (∫ y : ℝ, ε ^ 2 / (|y| + ε) ^ 2) = 2 * ε := by
  have hd : ∀ x ∈ Set.Ici (0 : ℝ),
      HasDerivAt (fun t : ℝ => -(ε ^ 2) / (t + ε)) (ε ^ 2 / (x + ε) ^ 2) x := by
    intro x hx
    have hxε : x + ε ≠ 0 := (add_pos_of_nonneg_of_pos hx hε).ne'
    simpa only [zero_mul, mul_one, zero_sub, neg_neg] using
      (hasDerivAt_const x (-(ε ^ 2))).fun_div ((hasDerivAt_id' x).add_const ε) hxε
  have ht : Filter.Tendsto (fun x : ℝ => -(ε ^ 2) / (x + ε))
      Filter.atTop (nhds 0) :=
    (tendsto_atTop_add_const_right Filter.atTop ε Filter.tendsto_id).const_div_atTop _
  have hi : (∫ x in Set.Ioi (0 : ℝ), ε ^ 2 / (x + ε) ^ 2) = ε := by
    calc
      _ = 0 - (-(ε ^ 2) / (0 + ε)) :=
        integral_Ioi_of_hasDerivAt_of_nonneg' (a := 0)
          (g := fun x : ℝ => -(ε ^ 2) / (x + ε))
          (g' := fun x : ℝ => ε ^ 2 / (x + ε) ^ 2) (l := 0)
          hd (fun x _ => by positivity) ht
      _ = ε := by
        rw [zero_add, neg_div, sub_neg_eq_add, zero_add, pow_two,
          mul_div_cancel_right₀ ε hε.ne']
  rw [integral_comp_abs (f := fun x : ℝ => ε ^ 2 / (x + ε) ^ 2), hi]

lemma signgap_gaussian_mean_square {ε : ℝ} (hε : 0 < ε) {v : NNReal} (hv : v ≠ 0) :
    (∫ y, (y / (|y| + ε) - Real.sign y) ^ 2 ∂(gaussianReal 0 v))
      ≤ 4 * ε / (Real.sqrt (2 * Real.pi) * Real.sqrt v) := by
  let C : ℝ := (Real.sqrt (2 * Real.pi * v))⁻¹
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  have hpdf : ∀ y : ℝ, gaussianPDFReal 0 v y ≤ C := by
    intro y
    have he : Real.exp (-(y - 0) ^ 2 / (2 * (v : ℝ))) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg _)) (by positivity)
    exact (mul_le_mul_of_nonneg_left he hC).trans_eq (mul_one C)
  have henv : Integrable (fun y : ℝ => ε ^ 2 / (|y| + ε) ^ 2) := by
    apply Integrable.of_integral_ne_zero
    rw [signgap_envelope_integral hε]
    exact (mul_pos (by norm_num : (0 : ℝ) < 2) hε).ne'
  rw [integral_gaussianReal_eq_integral_smul hv]
  simp only [smul_eq_mul]
  calc
    _ ≤ ∫ y : ℝ, C * (ε ^ 2 / (|y| + ε) ^ 2) := by
      refine integral_mono_of_nonneg (ae_of_all _ fun y =>
        mul_nonneg (gaussianPDFReal_nonneg 0 v y) (sq_nonneg _))
        (henv.const_mul C) (ae_of_all _ fun y => ?_)
      calc
        _ ≤ gaussianPDFReal 0 v y * (ε ^ 2 / (|y| + ε) ^ 2) :=
          mul_le_mul_of_nonneg_left (signgap_sq_le hε y) (gaussianPDFReal_nonneg 0 v y)
        _ ≤ C * (ε ^ 2 / (|y| + ε) ^ 2) :=
          mul_le_mul_of_nonneg_right (hpdf y) (by positivity)
    _ = C * (2 * ε) := by rw [integral_const_mul, signgap_envelope_integral hε]
    _ = 2 * ε / (Real.sqrt (2 * Real.pi) * Real.sqrt v) := by
      dsimp [C]
      rw [Real.sqrt_mul (by positivity : 0 ≤ 2 * Real.pi)]
      ring
    _ ≤ 4 * ε / (Real.sqrt (2 * Real.pi) * Real.sqrt v) :=
      div_le_div_of_nonneg_right (by linarith) (by positivity)

lemma signgap_measurable_sign : Measurable Real.sign := by
  unfold Real.sign
  exact Measurable.ite measurableSet_Iio measurable_const
    (Measurable.ite measurableSet_Ioi measurable_const measurable_const)

lemma signgap_abs_sign_le_one (y : ℝ) : |Real.sign y| ≤ 1 := by
  rcases Real.sign_apply_eq y with hn | hz | hp
  · rw [hn]
    norm_num
  · rw [hz]
    norm_num
  · rw [hp]
    norm_num

lemma signgap_abs_step_le_one {ε : ℝ} (hε : 0 < ε) (y : ℝ) :
    |y / (|y| + ε)| ≤ 1 := by
  have hd : 0 < |y| + ε := add_pos_of_nonneg_of_pos (abs_nonneg y) hε
  rw [abs_div, abs_of_pos hd]
  exact (div_le_one hd).2 (by linarith)

lemma signgap_cauchy_schwarz {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (X Y : Ω → ℝ) {ε : ℝ}
    (hε : 0 < ε) (hX : MemLp X 2) (hY : Measurable Y) :
    |(∫ ω, X ω * (Y ω / (|Y ω| + ε))) - ∫ ω, X ω * Real.sign (Y ω)|
      ≤ Real.sqrt (∫ ω, X ω ^ 2) *
        Real.sqrt (∫ ω, (Y ω / (|Y ω| + ε) - Real.sign (Y ω)) ^ 2) := by
  have hYm : Measurable (fun ω => |Y ω|) := by
    simpa only [Real.norm_eq_abs] using hY.norm
  have hψm : Measurable (fun ω => Y ω / (|Y ω| + ε)) := hY.div (hYm.add_const ε)
  have hsm : Measurable (fun ω => Real.sign (Y ω)) := signgap_measurable_sign.comp hY
  have hψ : MemLp (fun ω => Y ω / (|Y ω| + ε)) 2 :=
    MemLp.of_bound hψm.aestronglyMeasurable 1 (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs]
      exact signgap_abs_step_le_one hε (Y ω))
  have hs : MemLp (fun ω => Real.sign (Y ω)) 2 :=
    MemLp.of_bound hsm.aestronglyMeasurable 1 (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs]
      exact signgap_abs_sign_le_one (Y ω))
  have hD : MemLp (fun ω => Y ω / (|Y ω| + ε) - Real.sign (Y ω)) 2 := hψ.sub hs
  have hdiff : (∫ ω, X ω * (Y ω / (|Y ω| + ε))) - (∫ ω, X ω * Real.sign (Y ω)) =
      ∫ ω, X ω * (Y ω / (|Y ω| + ε) - Real.sign (Y ω)) := by
    rw [← integral_sub (f := fun ω => X ω * (Y ω / (|Y ω| + ε)))
      (g := fun ω => X ω * Real.sign (Y ω))
      (hX.integrable_mul hψ) (hX.integrable_mul hs)]
    exact integral_congr_ae (ae_of_all _ fun ω => (mul_sub _ _ _).symm)
  rw [hdiff]
  calc
    _ ≤ ∫ ω, |X ω * (Y ω / (|Y ω| + ε) - Real.sign (Y ω))| :=
      abs_integral_le_integral_abs
    _ = ∫ ω, ‖X ω‖ * ‖Y ω / (|Y ω| + ε) - Real.sign (Y ω)‖ := by
      simp only [abs_mul, Real.norm_eq_abs]
    _ ≤ _ := by
      have hX' : MemLp X (ENNReal.ofReal (2 : ℝ)) := by
        simpa only [ENNReal.ofReal_ofNat] using hX
      have hD' : MemLp (fun ω => Y ω / (|Y ω| + ε) - Real.sign (Y ω))
          (ENNReal.ofReal (2 : ℝ)) := by
        simpa only [ENNReal.ofReal_ofNat] using hD
      have hh := integral_mul_norm_le_Lp_mul_Lq Real.HolderConjugate.two_two hX' hD'
      simpa only [Real.norm_eq_abs, Real.rpow_two, sq_abs, ← Real.sqrt_eq_rpow] using hh

theorem damped_sign_gap :
  (∀ ε y : ℝ, 0 < ε → |y / (|y| + ε) - Real.sign y| ≤ min 1 (ε / |y|)) ∧
  (∀ ε : ℝ, 0 < ε → ∀ v : NNReal, v ≠ 0 →
    ∫ y, (y / (|y| + ε) - Real.sign y) ^ 2 ∂(gaussianReal 0 v)
      ≤ 4 * ε / (Real.sqrt (2 * Real.pi) * Real.sqrt v)) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (X Y : Ω → ℝ) (ε : ℝ), 0 < ε → MemLp X 2 → Measurable Y →
    |(∫ ω, X ω * (Y ω / (|Y ω| + ε))) - ∫ ω, X ω * Real.sign (Y ω)|
      ≤ Real.sqrt (∫ ω, X ω ^ 2) * Real.sqrt (∫ ω, (Y ω / (|Y ω| + ε) - Real.sign (Y ω)) ^ 2)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ε y hε
    exact signgap_pointwise hε y
  · intro ε hε v hv
    exact signgap_gaussian_mean_square hε hv
  · intro Ω _ _ X Y ε hε hX hY
    exact signgap_cauchy_schwarz X Y hε hX hY

end AdamKernel
end TensorEngine
