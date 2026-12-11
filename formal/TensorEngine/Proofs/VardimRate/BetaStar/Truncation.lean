-- owner: S-G9
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.MeasureTheory.Integral.Layercake

open MeasureTheory Set
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Quadratic truncated MGF coefficient in Lemma 1. -/
def truncB (K c α : ℝ) : ℝ :=
  K / 2 * ∫ u in Set.Ioi (0 : ℝ),
    (2*u + c*α/2 * u ^ (α+1)) * Real.exp (-(c/2 * u ^ α))

/-- Truncation bias coefficient in Lemma 1. -/
def truncBias (K c α : ℝ) : ℝ :=
  K * ∫ u in Set.Ioi (0 : ℝ),
    (1 + c*α/2 * u ^ α) * Real.exp (-(c/2 * u ^ α))

/-- The quadratic remainder in the exponential Taylor expansion. -/
theorem exp_quadratic (x : ℝ) :
    Real.exp x ≤ 1 + x + (1/2 : ℝ) * x^2 * Real.exp |x| := by
  by_cases hx : x = 0
  · simp [hx]
  have hu := uniqueDiffOn_uIcc (Ne.symm hx)
  have hzero : (0 : ℝ) ∈ uIcc 0 x := left_mem_uIcc
  have hd : derivWithin Real.exp (uIcc 0 x) 0 = 1 := by
    rw [Real.hasDerivAt_exp 0 |>.hasDerivWithinAt.derivWithin (hu 0 hzero), Real.exp_zero]
  obtain ⟨y, hy, he⟩ := taylor_mean_remainder_lagrange_iteratedDeriv
    (f := Real.exp) (n := 1) (x₀ := 0) (x := x) (Ne.symm hx) Real.contDiff_exp.contDiffOn
  simp only [taylorWithinEval_succ, taylor_within_zero_eval, iteratedDerivWithin_one, hd,
    Real.exp_zero, sub_zero, Nat.cast_one, Nat.factorial_one, mul_one, inv_one, pow_one,
    smul_eq_mul, iteratedDeriv_eq_iterate, Real.iter_deriv_exp] at he
  rw [show (1+1 : ℕ).factorial = 2 by decide] at he
  norm_num [iteratedDerivWithin_one, hd] at he
  have hyx : y ≤ |x| := hy.2.le.trans (max_le (abs_nonneg x) (le_abs_self x))
  have hle := mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr hyx) (sq_nonneg x)
  linarith

/-- Weighted layer cake: an integrable bound on the tail integrand bounds the moment. -/
theorem moment_le_of_tail {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (f : Ω → ℝ) (hf : Measurable f) (hfn : ∀ x, 0 ≤ f x)
    (F g H : ℝ → ℝ) (hF : Measurable F) (hFn : ∀ s ≥ 0, 0 ≤ F s)
    (hprim : ∀ s ≥ 0, (∫ t in 0..s, g t) = F s)
    (hg : ∀ s > 0, IntervalIntegrable g volume 0 s) (hgn : ∀ s > 0, 0 ≤ g s)
    (hH : IntegrableOn H (Ioi 0)) (hHn : ∀ s > 0, 0 ≤ H s)
    (hdom : ∀ s > 0, μ {x | s ≤ f x} * ENNReal.ofReal (g s) ≤ ENNReal.ofReal (H s)) :
    Integrable (F ∘ f) μ ∧ (∫ x, F (f x) ∂μ) ≤ ∫ s in Ioi (0 : ℝ), H s := by
  have hnn : 0 ≤ᵐ[μ] F ∘ f := Filter.Eventually.of_forall fun x => hFn _ (hfn x)
  have hgn' : 0 ≤ᵐ[volume.restrict (Ioi 0)] g :=
    (ae_restrict_iff' measurableSet_Ioi).mpr (Filter.Eventually.of_forall hgn)
  have hHn' : 0 ≤ᵐ[volume.restrict (Ioi 0)] H :=
    (ae_restrict_iff' measurableSet_Ioi).mpr (Filter.Eventually.of_forall hHn)
  have hbound : (∫⁻ x, ENNReal.ofReal (F (f x)) ∂μ) ≤ ENNReal.ofReal (∫ s in Ioi (0 : ℝ), H s) := by
    rw [ofReal_integral_eq_lintegral_ofReal hH hHn']
    calc
      _ = ∫⁻ s in Ioi (0 : ℝ), μ {x | s ≤ f x} * ENNReal.ofReal (g s) := by
        simpa only [fun x => hprim (f x) (hfn x)] using
          lintegral_comp_eq_lintegral_meas_le_mul μ (Filter.Eventually.of_forall hfn)
            hf.aemeasurable hg hgn'
      _ ≤ _ := lintegral_mono_ae
        ((ae_restrict_iff' measurableSet_Ioi).mpr (Filter.Eventually.of_forall hdom))
  have hint : Integrable (F ∘ f) μ := ⟨(hF.comp hf).aestronglyMeasurable,
    (hasFiniteIntegral_iff_ofReal hnn).mpr (hbound.trans_lt ENNReal.ofReal_lt_top)⟩
  refine ⟨hint, (ENNReal.ofReal_le_ofReal_iff ?_).mp ?_⟩
  · exact integral_nonneg_of_ae hHn'
  · change ENNReal.ofReal (∫ x, (F ∘ f) x ∂μ) ≤ _
    rw [ofReal_integral_eq_lintegral_ofReal hint hnn]
    exact hbound

/-- The polynomial factor left by the layer-cake calculation. -/
def tailWeight (j c α u : ℝ) : ℝ :=
  j*u^(j-1) + c/2*α*u^(j-1+α)

/-- The tail-weight integrals exist under every positive stretch exponent. -/
theorem integrable_tailWeight {j c α : ℝ} (hj : 1 ≤ j) (hc : 0 < c) (hα : 0 < α) :
    IntegrableOn (fun u => tailWeight j c α u * Real.exp (-(c/2*u^α))) (Ioi 0) := by
  have h₁ := (integrableOn_rpow_mul_exp_neg_mul_rpow (s := j-1)
    (by linarith) hα (show 0 < c/2 by positivity)).const_mul j
  have h₂ := (integrableOn_rpow_mul_exp_neg_mul_rpow (s := j-1+α)
    (by linarith) hα (show 0 < c/2 by positivity)).const_mul (c/2*α)
  refine (h₁.add h₂).congr (Filter.Eventually.of_forall fun u => ?_)
  simp only [Pi.add_apply, tailWeight, neg_mul]
  ring

/-- The quadratic MGF coefficient is strictly positive. -/
theorem truncB_pos {K c α : ℝ} (hK : 0 < K) (hc : 0 < c) (hα : 0 < α) :
    0 < truncB K c α := by
  let g (u : ℝ) := tailWeight 2 c α u * Real.exp (-(c/2*u^α))
  have hg (u : ℝ) (hu : u ∈ Ioi (0 : ℝ)) : 0 < g u := by
    unfold g tailWeight
    have hu' : 0 < u := hu
    exact mul_pos (add_pos_of_pos_of_nonneg
      (mul_pos two_pos (Real.rpow_pos_of_pos hu' _)) (by positivity)) (Real.exp_pos _)
  have hgint : IntegrableOn g (Ioi 0) := integrable_tailWeight (by norm_num) hc hα
  have hpos : 0 < ∫ u in Ioi (0 : ℝ), g u := by
    apply (setIntegral_pos_iff_support_of_nonneg_ae
      ((ae_restrict_iff' measurableSet_Ioi).mpr
        (Filter.Eventually.of_forall fun u hu => (hg u hu).le)) hgint).2
    have hs : Function.support g ∩ Ioi 0 = Ioi 0 := by
      ext u
      exact ⟨fun h => h.2, fun hu => ⟨(hg u hu).ne', hu⟩⟩
    simp [hs, Real.volume_Ioi]
  unfold truncB
  apply mul_pos (by positivity)
  convert hpos using 1
  unfold g tailWeight
  simp only [show (2:ℝ)-1 = 1 by norm_num, Real.rpow_one, add_comm 1 α]
  congr 1
  ext u
  ring

/-- Weighted moments of order j ≥ 1 under a sub-Weibull tail. -/
theorem tail_exponential_moment {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : Ω → ℝ) (hX : Measurable X) {K c α j : ℝ}
    (hK : 0 ≤ K) (hc : 0 < c) (hα : 0 < α) (hj : 1 ≤ j)
    (htail : ∀ u ≥ (0 : ℝ), μ {ω | u ≤ |X ω|} ≤ ENNReal.ofReal (K * Real.exp (-(c*u^α)))) :
    Integrable (fun x => |X x|^j * Real.exp (c/2 * |X x|^α)) μ ∧
      (∫ x, |X x|^j * Real.exp (c/2 * |X x|^α) ∂μ) ≤
        K * ∫ u in Ioi (0 : ℝ), tailWeight j c α u * Real.exp (-(c/2*u^α)) := by
  let F (u : ℝ) : ℝ := u^j * Real.exp (c/2*u^α)
  let g (u : ℝ) : ℝ := tailWeight j c α u * Real.exp (c/2*u^α)
  let H (u : ℝ) : ℝ := tailWeight j c α u * Real.exp (-(c/2*u^α))
  have hw (u : ℝ) (hu : 0 < u) : 0 ≤ tailWeight j c α u := by
    unfold tailWeight
    exact add_nonneg (mul_nonneg (by linarith) (Real.rpow_nonneg hu.le _))
      (mul_nonneg (by positivity) (Real.rpow_nonneg hu.le _))
  have hF : Continuous F := by
    unfold F
    fun_prop (disch := first | positivity | linarith)
  have hg : Continuous g := by
    unfold g tailWeight
    fun_prop (disch := first | positivity | linarith)
  have hprim (u : ℝ) (hu : 0 ≤ u) : (∫ v in 0..u, g v) = F u := by
    have Hder (x : ℝ) (hx : x ∈ Ioo (0 : ℝ) u) : HasDerivAt F (g x) x := by
      have hx' := hx.1
      have hdJ := Real.hasDerivAt_rpow_const (x := x) (p := j) (.inl hx'.ne')
      have hdA := Real.hasDerivAt_rpow_const (x := x) (p := α) (.inl hx'.ne')
      have hd := hdJ.mul (hdA.const_mul (c / 2)).exp
      convert hd using 1
      unfold g tailWeight
      rw [show j-1+α = j+(α-1) by ring, Real.rpow_add hx']
      ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hu hF.continuousOn Hder
      (hg.intervalIntegrable _ _)]
    have hF0 : F 0 = 0 := by
      unfold F
      rw [Real.zero_rpow (by linarith : j ≠ 0), zero_mul]
    rw [hF0, sub_zero]
  have hH : IntegrableOn H (Ioi 0) := integrable_tailWeight hj hc hα
  have h := moment_le_of_tail μ (fun x => |X x|) (continuous_abs.measurable.comp hX) (fun _ => abs_nonneg _)
    F g (fun u => K * H u) hF.measurable (fun u hu => mul_nonneg (Real.rpow_nonneg hu _) (Real.exp_pos _).le)
    hprim (fun u _ => hg.intervalIntegrable _ _) (fun u hu => mul_nonneg (hw u hu) (Real.exp_pos _).le)
    (hH.const_mul K) (fun u hu => mul_nonneg hK (mul_nonneg (hw u hu) (Real.exp_pos _).le))
  have hdom : ∀ u > (0 : ℝ), μ {x | u ≤ |X x|} * ENNReal.ofReal (g u) ≤
      ENNReal.ofReal (K * H u) := by
    intro u hu
    have hgn : 0 ≤ g u := mul_nonneg (hw u hu) (Real.exp_pos _).le
    refine (mul_le_mul' (htail u hu.le) le_rfl).trans_eq ?_
    rw [← ENNReal.ofReal_mul (mul_nonneg hK (Real.exp_pos _).le)]
    congr 1
    unfold g H
    rw [show K * Real.exp (-(c*u^α)) * (tailWeight j c α u * Real.exp (c/2*u^α)) =
      K * (tailWeight j c α u * (Real.exp (-(c*u^α)) * Real.exp (c/2*u^α))) by ring,
      ← Real.exp_add, show -(c*u^α) + c/2*u^α = -(c/2*u^α) by ring]

  refine ⟨(h hdom).1, ?_⟩
  have hb := (h hdom).2
  rw [integral_const_mul] at hb
  exact hb

end TensorEngine.VardimReal.BetaStar
