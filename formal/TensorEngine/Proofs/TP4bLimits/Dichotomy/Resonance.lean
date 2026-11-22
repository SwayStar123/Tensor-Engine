import TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.ProgramsAS.Coupling
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.SpecialFunctions.Sigmoid

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits

def shiftedSoftplus (b x : ℝ) : ℝ := Programs.GenX.logistic (-(x + b))

/-- One hidden unit's contribution averaged over its two independent Gaussian coordinates. -/
def frozenReadoutStep (b η : ℝ) : ℝ :=
  ∫ u, ∫ v, v * shiftedSoftplus b (u + η * v * Real.sigmoid (u + b))
    ∂gaussianReal 0 1 ∂gaussianReal 0 1

/-- The shifted derivative is the sigmoid at the same shift. -/
private theorem shiftedSoftplus_hasDerivAt (b x : ℝ) :
    HasDerivAt (shiftedSoftplus b) (Real.sigmoid (x + b)) x := by
  have h := (Programs.GenX.hasDerivAt_logistic (-(x + b))).comp x
    (((hasDerivAt_id x).add_const b).neg)
  refine h.congr_deriv ?_
  simp [Programs.GenX.dlogistic, Real.sigmoid_def]

/-- Softplus is globally Lipschitz. -/
private theorem shiftedSoftplus_lip (b : ℝ) : Programs.GenX.Lip (shiftedSoftplus b) :=
  Programs.GenX.lip_of_deriv (shiftedSoftplus_hasDerivAt b) zero_le_one fun x => by
    rw [abs_of_nonneg (Real.sigmoid_nonneg _)]
    exact Real.sigmoid_le_one _

private theorem shiftedSoftplus_def (b x : ℝ) :
    shiftedSoftplus b x = Real.log (1 + Real.exp (x + b)) := by
  simp [shiftedSoftplus, Programs.GenX.logistic]

/-- Softplus separates into its positive part and a bounded correction. -/
private theorem shiftedSoftplus_eq (b x : ℝ) :
    shiftedSoftplus b x = max (x + b) 0 + Real.log (1 + Real.exp (-|x + b|)) := by
  rw [shiftedSoftplus_def]
  by_cases hx : 0 ≤ x + b
  · rw [max_eq_left hx, abs_of_nonneg hx]
    have hfactor : 1 + Real.exp (x + b) =
        Real.exp (x + b) * (1 + Real.exp (-(x + b))) := by
      rw [mul_add, mul_one, ← Real.exp_add, add_neg_cancel, Real.exp_zero, add_comm]
    have hne : 1 + Real.exp (-(x + b)) ≠ 0 := by positivity
    rw [hfactor, Real.log_mul (Real.exp_pos (x + b)).ne' hne, Real.log_exp]
  · rw [max_eq_right (le_of_not_ge hx), abs_of_neg (lt_of_not_ge hx), neg_neg, zero_add]

/-- The approximation error is uniform in the activation argument. -/
private theorem shiftedSoftplus_error (b x : ℝ) :
    |shiftedSoftplus b x - max x 0| ≤ |b| + Real.log 2 := by
  have hmax : |max (x + b) 0 - max x 0| ≤ |b| := by
    have h₁ : max x 0 ≤ max (x + b) 0 + |b| := max_le
      (by linarith [le_max_left (x + b) 0, neg_abs_le b])
      (by linarith [le_max_right (x + b) 0, abs_nonneg b])
    have h₂ : max (x + b) 0 ≤ max x 0 + |b| := max_le
      (by linarith [le_max_left x 0, le_abs_self b])
      (by linarith [le_max_right x 0, abs_nonneg b])
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hlog : 0 ≤ Real.log (1 + Real.exp (-|x + b|)) :=
    Real.log_nonneg (by linarith [Real.exp_pos (-|x + b|)])
  have hlog₂ : Real.log (1 + Real.exp (-|x + b|)) ≤ Real.log 2 := by
    apply Real.log_le_log (by positivity)
    have he := Real.exp_le_exp.mpr (neg_nonpos.mpr (abs_nonneg (x + b)))
    rw [Real.exp_zero] at he
    linarith
  rw [shiftedSoftplus_eq, add_sub_right_comm]
  calc
    |max (x + b) 0 - max x 0 + Real.log (1 + Real.exp (-|x + b|))| ≤
        |max (x + b) 0 - max x 0| + |Real.log (1 + Real.exp (-|x + b|))| := abs_add_le _ _
    _ ≤ |b| + Real.log 2 := by rw [abs_of_nonneg hlog]; exact add_le_add hmax hlog₂

/-- Half of the standard Gaussian second moment lies on the positive half-line. -/
private theorem integral_mul_posPart :
    (∫ v : ℝ, v * max v 0 ∂gaussianReal 0 1) = 1 / 2 := by
  let γ := gaussianReal 0 1
  let f : ℝ → ℝ := fun v => v * max v 0
  have hi : Integrable (fun v : ℝ => v ^ 2) γ := (memLp_id_gaussianReal 2).integrable_sq
  have hb (v : ℝ) : ‖f v‖ ≤ v ^ 2 := by
    by_cases hv : 0 ≤ v
    · simp [f, max_eq_left hv, ← sq, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg v)]
    · simp [f, max_eq_right (le_of_not_ge hv), sq_nonneg]
  have hf : Integrable f γ :=
    hi.mono' (by dsimp [f]; fun_prop) (Eventually.of_forall hb)
  have hn : Integrable (fun v => f (-v)) γ := by
    refine hi.mono' (by dsimp [f]; fun_prop) (Eventually.of_forall fun v => ?_)
    simpa only [neg_sq] using hb (-v)
  have hsym : (∫ v, f (-v) ∂γ) = ∫ v, f v ∂γ := by
    have hm := integral_map (μ := γ) (φ := fun v : ℝ => -v) (f := f)
      measurable_neg.aemeasurable (by dsimp [f]; fun_prop)
    rw [show γ.map (fun v : ℝ => -v) = γ by
      simp [γ, gaussianReal_map_neg]] at hm
    exact hm.symm
  have hsum : (fun v : ℝ => f v + f (-v)) = fun v => v ^ 2 := by
    funext v
    rcases le_total 0 v with h | h
    · simp [f, max_eq_left h, max_eq_right (neg_nonpos.mpr h), pow_two]
    · simp [f, max_eq_right h, max_eq_left (neg_nonneg.mpr h), pow_two]
  have h := integral_add hf hn
  rw [hsum, hsym] at h
  change (∫ v : ℝ, v ^ 2 ∂gaussianReal 0 1) = (∫ v, f v ∂γ) + ∫ v, f v ∂γ at h
  rw [integral_sq_gaussianReal_zero] at h
  change (∫ v, f v ∂γ) = 1 / 2
  norm_num at h
  linarith

/-- After subtracting the linear part, each row retains its shift only for positive readout noise. -/
private theorem shiftedSoftplus_residual (b u v : ℝ) :
    Tendsto (fun η : ℝ => v * (shiftedSoftplus b (u + η * v * Real.sigmoid (u + b)) -
      η * Real.sigmoid (u + b) * max v 0)) atTop (𝓝 ((u + b) * max v 0)) := by
  have hlog (g : ℝ → ℝ) (hg : Tendsto g atTop atBot) :
      Tendsto (fun η => Real.log (1 + Real.exp (g η))) atTop (𝓝 0) := by
    have hc : Tendsto (fun _ : ℝ => (1 : ℝ)) atTop (𝓝 1) := tendsto_const_nhds
    have h := hc.add (Real.tendsto_exp_atBot.comp hg)
    rw [add_zero] at h
    have h' := (Real.continuousAt_log (by norm_num : (1 : ℝ) ≠ 0)).tendsto.comp h
    simpa only [Function.comp_def, Real.log_one] using h'
  let p := Real.sigmoid (u + b)
  change Tendsto (fun η : ℝ => v * (shiftedSoftplus b (u + η * v * p) -
    η * p * max v 0)) atTop (𝓝 ((u + b) * max v 0))
  rcases lt_trichotomy v 0 with hv | hv | hv
  · have hneg : v * p < 0 := mul_neg_of_neg_of_pos hv (Real.sigmoid_pos _)
    have hz : Tendsto (fun η : ℝ => (u + η * v * p) + b) atTop atBot := by
      refine tendsto_atBot.mpr fun c => (eventually_ge_atTop ((c - (u + b)) / (v * p))).mono ?_
      intro η hη
      have h := (div_le_iff_of_neg hneg).mp hη
      nlinarith only [h]
    simpa only [max_eq_right hv.le, mul_zero, sub_zero, shiftedSoftplus, Programs.GenX.logistic,
      neg_neg] using (hlog _ hz).const_mul v
  · subst v
    simpa only [max_self, zero_mul, mul_zero] using
      (tendsto_const_nhds : Tendsto (fun _ : ℝ => (0 : ℝ)) atTop (𝓝 0))
  · have hpos : 0 < v * p := mul_pos hv (Real.sigmoid_pos _)
    have hz : Tendsto (fun η : ℝ => (u + η * v * p) + b) atTop atTop := by
      refine tendsto_atTop.mpr fun c => (eventually_ge_atTop ((c - (u + b)) / (v * p))).mono ?_
      intro η hη
      have h := (div_le_iff₀ hpos).mp hη
      nlinarith only [h]
    have hc : Tendsto (fun _ : ℝ => u + b) atTop (𝓝 (u + b)) := tendsto_const_nhds
    have hh := (hc.add (hlog _ (tendsto_neg_atTop_atBot.comp hz))).const_mul v
    have hmean : v * (u + b) = (u + b) * max v 0 := by rw [max_eq_left hv.le, mul_comm]
    rw [add_zero, hmean] at hh
    apply hh.congr'
    filter_upwards [(tendsto_atTop.mp hz) 0] with η hη
    change v * (u + b + Real.log (1 + Real.exp (-((u + η * v * p) + b)))) =
      v * (shiftedSoftplus b (u + η * v * p) - η * p * max v 0)
    rw [shiftedSoftplus_eq, max_eq_left hη, abs_of_nonneg hη, max_eq_left hv.le]
    ring

/-- The large-rate intercept also detects nonlinearity when the endpoint slopes agree. -/
theorem softplus_slopes (b : ℝ) :
    let slope := (∫ u, Real.sigmoid (u + b) ∂gaussianReal 0 1) / 2
    HasDerivAt (frozenReadoutStep b) (∫ u, Real.sigmoid (u + b) ^ 2 ∂gaussianReal 0 1) 0 ∧
    Tendsto (fun η => frozenReadoutStep b η / η) atTop (𝓝 slope) ∧
    Tendsto (fun η => frozenReadoutStep b η - η * slope) atTop
      (𝓝 (b * ∫ v : ℝ, max v 0 ∂gaussianReal 0 1)) := by
  let γ := gaussianReal 0 1
  let p := fun u : ℝ => Real.sigmoid (u + b)
  let F := fun (η : ℝ) (z : ℝ × ℝ) =>
    z.2 * shiftedSoftplus b (z.1 + η * z.2 * p z.1)
  let L := fun z : ℝ × ℝ => p z.1 * (z.2 * max z.2 0)
  let R := fun (η : ℝ) (z : ℝ × ℝ) =>
    z.2 * (shiftedSoftplus b (z.1 + η * z.2 * p z.1) - η * p z.1 * max z.2 0)
  have hdiff : Differentiable ℝ (shiftedSoftplus b) := fun x =>
    (shiftedSoftplus_hasDerivAt b x).differentiableAt
  have hφ : Continuous (shiftedSoftplus b) := hdiff.continuous
  have hp : Continuous p := continuous_sigmoid.comp (continuous_id.add continuous_const)
  have hi : Integrable (fun v : ℝ => v) γ := (memLp_id_gaussianReal 1).integrable le_rfl
  have hsq : Integrable (fun v : ℝ => v ^ 2) γ := (memLp_id_gaussianReal 2).integrable_sq
  have hpi : Integrable p γ :=
    (integrable_const (1 : ℝ)).mono' hp.aestronglyMeasurable
      (Eventually.of_forall fun u => by
        rw [Real.norm_eq_abs, abs_of_nonneg (Real.sigmoid_nonneg _)]
        exact Real.sigmoid_le_one _)
  have hg : Integrable (fun v : ℝ => v * max v 0) γ :=
    hsq.mono' (by fun_prop) (Eventually.of_forall fun v => by
      rcases le_total 0 v with h | h
      · simp [max_eq_left h, ← sq, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg v)]
      · simp [max_eq_right h, sq_nonneg])
  have hLi : Integrable L (γ.prod γ) := hpi.mul_prod hg
  have hL : (∫ z, L z ∂γ.prod γ) = (∫ u, p u ∂γ) / 2 := by
    change (∫ z : ℝ × ℝ, p z.1 * (z.2 * max z.2 0) ∂γ.prod γ) = _
    rw [integral_prod_mul p (fun v : ℝ => v * max v 0), integral_mul_posPart]
    ring
  have hdom : Integrable (fun z : ℝ × ℝ => (|z.1 + b| + Real.log 2) * |z.2|) (γ.prod γ) :=
    ((hi.add (integrable_const b)).abs.add (integrable_const (Real.log 2))).mul_prod hi.abs
  have hRm (η : ℝ) : AEStronglyMeasurable (R η) (γ.prod γ) := by
    dsimp [R]
    fun_prop
  have hbound (η : ℝ) (hη : 0 ≤ η) (z : ℝ × ℝ) :
      ‖R η z‖ ≤ (|z.1 + b| + Real.log 2) * |z.2| := by
    have hm : η * p z.1 * max z.2 0 = max (η * z.2 * p z.1) 0 := by
      rcases le_total 0 z.2 with hz | hz
      · rw [max_eq_left hz, max_eq_left (mul_nonneg (mul_nonneg hη hz)
          (Real.sigmoid_nonneg _))]
        ring
      · rw [max_eq_right hz, max_eq_right (mul_nonpos_of_nonpos_of_nonneg
          (mul_nonpos_of_nonneg_of_nonpos hη hz) (Real.sigmoid_nonneg _)), mul_zero]
    have hs : shiftedSoftplus b (z.1 + η * z.2 * p z.1) =
        shiftedSoftplus (z.1 + b) (η * z.2 * p z.1) := by
      unfold shiftedSoftplus
      congr 2
      ring
    change ‖z.2 * (shiftedSoftplus b (z.1 + η * z.2 * p z.1) - η * p z.1 * max z.2 0)‖ ≤ _
    rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, hm, hs, mul_comm |z.2|]
    exact mul_le_mul_of_nonneg_right (shiftedSoftplus_error _ _) (abs_nonneg _)
  have hRi (η : ℝ) (hη : 0 ≤ η) : Integrable (R η) (γ.prod γ) :=
    hdom.mono' (hRm η) (Eventually.of_forall (hbound η hη))
  have hdecomp (η : ℝ) : F η = fun z => R η z + η * L z := by
    funext z
    dsimp [F, R, L]
    ring
  have hFi (η : ℝ) (hη : 0 ≤ η) : Integrable (F η) (γ.prod γ) := by
    rw [hdecomp]
    exact (hRi η hη).add (hLi.const_mul η)
  have hread (η : ℝ) (hη : 0 ≤ η) :
      frozenReadoutStep b η = ∫ z, F η z ∂γ.prod γ :=
    (integral_prod _ (hFi η hη)).symm
  have hD (η : ℝ) (z : ℝ × ℝ) :
      HasDerivAt (fun t => F t z)
        (z.2 ^ 2 * p z.1 * p (z.1 + η * z.2 * p z.1)) η := by
    have hinner : HasDerivAt (fun t : ℝ => z.1 + t * z.2 * p z.1) (z.2 * p z.1) η := by
      simpa only [one_mul] using
        (((hasDerivAt_id' η).mul_const z.2).mul_const (p z.1)).const_add z.1
    refine ((shiftedSoftplus_hasDerivAt b _).comp η hinner).const_mul z.2 |>.congr_deriv ?_
    simp only [p]
    ring
  have hFi_all (η : ℝ) : Integrable (F η) (γ.prod γ) := by
    obtain ⟨C, hC, hLip⟩ := shiftedSoftplus_lip b
    have hm : AEStronglyMeasurable (fun z => F η z - F 0 z) (γ.prod γ) := by
      dsimp [F]
      fun_prop
    have hI : Integrable (fun z : ℝ × ℝ => (C * |η|) * z.2 ^ 2) (γ.prod γ) :=
      (integrable_const (C * |η|) : Integrable (fun _ : ℝ => C * |η|) γ).mul_prod hsq
    have hdiff : Integrable (fun z => F η z - F 0 z) (γ.prod γ) := by
      refine hI.mono' hm (Eventually.of_forall fun z => ?_)
      have h := hLip (z.1 + η * z.2 * p z.1) z.1
      rw [add_sub_cancel_left, abs_mul, abs_mul,
        abs_of_nonneg (Real.sigmoid_nonneg (z.1 + b))] at h
      simp only [F, zero_mul, add_zero, ← mul_sub, norm_mul, Real.norm_eq_abs]
      calc
        |z.2| * |shiftedSoftplus b (z.1 + η * z.2 * p z.1) - shiftedSoftplus b z.1| ≤
            |z.2| * (C * (|η| * |z.2| * p z.1)) := mul_le_mul_of_nonneg_left h (abs_nonneg _)
        _ ≤ (C * |η|) * z.2 ^ 2 := by
          calc
            |z.2| * (C * (|η| * |z.2| * p z.1)) = ((C * |η|) * z.2 ^ 2) * p z.1 := by
              rw [← sq_abs z.2]
              ring
            _ ≤ _ := mul_le_of_le_one_right (by positivity) (Real.sigmoid_le_one _)
    convert hdiff.add (hFi 0 le_rfl) using 1
    funext z
    simp only [Pi.add_apply]
    ring
  change HasDerivAt (frozenReadoutStep b) (∫ u, p u ^ 2 ∂γ) 0 ∧
    Tendsto (fun η => frozenReadoutStep b η / η) atTop (𝓝 ((∫ u, p u ∂γ) / 2)) ∧
    Tendsto (fun η => frozenReadoutStep b η - η * ((∫ u, p u ∂γ) / 2)) atTop
      (𝓝 (b * ∫ v : ℝ, max v 0 ∂γ))
  have hd : HasDerivAt (frozenReadoutStep b) (∫ u, p u ^ 2 ∂γ) 0 := by
    let D := fun (η : ℝ) (z : ℝ × ℝ) => z.2 ^ 2 * p z.1 * p (z.1 + η * z.2 * p z.1)
    have hI : Integrable (fun z : ℝ × ℝ => z.2 ^ 2) (γ.prod γ) := by
      simpa only [one_mul] using (integrable_const (1 : ℝ) (μ := γ)).mul_prod hsq
    have hm : ∀ᶠ η : ℝ in 𝓝 0, AEStronglyMeasurable (F η) (γ.prod γ) :=
      Eventually.of_forall fun η => (hFi_all η).aestronglyMeasurable
    have hmD : AEStronglyMeasurable (D 0) (γ.prod γ) := by
      dsimp [D]
      fun_prop
    have hb : ∀ᵐ z ∂γ.prod γ, ∀ η : ℝ, η ∈ (Set.univ : Set ℝ) → ‖D η z‖ ≤ z.2 ^ 2 :=
      Eventually.of_forall fun z η _ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg
          (mul_nonneg (sq_nonneg _) (Real.sigmoid_nonneg _)) (Real.sigmoid_nonneg _))]
        exact (mul_le_of_le_one_right
          (mul_nonneg (sq_nonneg _) (Real.sigmoid_nonneg _)) (Real.sigmoid_le_one _)).trans
          (mul_le_of_le_one_right (sq_nonneg _) (Real.sigmoid_le_one _))
    have h := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
      (F' := D) Filter.univ_mem hm (hFi_all 0) hmD hb hI
      (Eventually.of_forall fun z η _ => hD η z)).2
    have hmean : (∫ z, D 0 z ∂γ.prod γ) = ∫ u, p u ^ 2 ∂γ := by
      have hEq : D 0 = fun z => p z.1 ^ 2 * z.2 ^ 2 := by
        funext z
        simp only [D, zero_mul, add_zero]
        ring
      rw [hEq, integral_prod_mul (fun u : ℝ => p u ^ 2) (fun v : ℝ => v ^ 2)]
      change (∫ u, p u ^ 2 ∂γ) * (∫ v : ℝ, v ^ 2 ∂gaussianReal 0 1) = _
      rw [integral_sq_gaussianReal_zero]
      norm_num
    rw [hmean] at h
    convert h using 1
    funext η
    exact (integral_prod _ (hFi_all η)).symm
  let m := (∫ u, p u ∂γ) / 2
  have hlimit : Tendsto (fun η => frozenReadoutStep b η - η * m) atTop
      (𝓝 (b * ∫ v : ℝ, max v 0 ∂γ)) := by
    have h := tendsto_integral_filter_of_dominated_convergence
      (μ := γ.prod γ) (l := atTop)
      (f := fun z : ℝ × ℝ => (z.1 + b) * max z.2 0)
      _ (Eventually.of_forall hRm)
      ((eventually_ge_atTop (0 : ℝ)).mono fun η hη => Eventually.of_forall (hbound η hη))
      hdom (Eventually.of_forall fun z => shiftedSoftplus_residual b z.1 z.2)
    rw [integral_prod_mul (fun u : ℝ => u + b) (fun v : ℝ => max v 0),
      integral_add hi (integrable_const b)] at h
    change Tendsto _ atTop (𝓝 (((∫ u : ℝ, u ∂gaussianReal 0 1) +
      ∫ _ : ℝ, b ∂γ) * ∫ v : ℝ, max v 0 ∂γ)) at h
    rw [integral_id_gaussianReal, integral_const, probReal_univ, one_smul, zero_add] at h
    apply h.congr'
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with η hη
    rw [hread η hη, hdecomp, integral_add (hRi η hη) (hLi.const_mul η), integral_const_mul, hL]
    exact (add_sub_cancel_right _ _).symm
  refine ⟨hd, ?_, hlimit⟩
  have hc : Tendsto (fun _ : ℝ => m) atTop (𝓝 m) := tendsto_const_nhds
  have hinv : Tendsto (fun η : ℝ => η⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero
  have hratio := hc.add (hlimit.mul hinv)
  rw [mul_zero, add_zero] at hratio
  apply hratio.congr'
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
  field_simp [hη.ne'] <;> ring

def resonanceParam : AbcdParam 1 := ⟨![0, 1], 0, ![0, 1], 1⟩

def resonanceExperiment (b : ℝ) (hφ : ReluLike (shiftedSoftplus b)) : Experiment 0 1 1 where
  φ := shiftedSoftplus b
  data := fun _ _ => 1
  Q := fun _ t g => g (Fin.last t)
  activation := hφ
  optimizer := ⟨fun _ t => Blocks.PLx.coord (Fin.last t), fun _ _ => rfl⟩
  nonzero := ⟨0, 0, one_ne_zero⟩

/-- A scalar Lipschitz map preserves pseudo-Lipschitz dependence on a row. -/
private theorem scalar_comp_pl {k : ℕ} {f : ℝ → ℝ} {g : Rows k → ℝ}
    (hf : Programs.GenX.Lip f) (hg : Blocks.PLx g) : Blocks.PLx (fun z => f (g z)) := by
  obtain ⟨C, hC, hLip⟩ := hf
  refine Blocks.PLx.comp_lip (g := fun u : Rows 1 => f (u 0)) C ?_
    (s := fun _ => g) (fun _ => hg)
  intro u v
  apply (hLip (u 0) (v 0)).trans
  apply mul_le_mul_of_nonneg_left _ hC
  simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (u - v) 0

/-- The shifted derivative is globally Lipschitz. -/
private theorem shiftedSigmoid_lip (b : ℝ) : Programs.GenX.Lip (fun x => Real.sigmoid (x + b)) :=
  Programs.GenX.lip_of_deriv
    (fun x => by
      simpa only [Function.comp_def, id, one_mul, mul_one] using
        (Real.hasDerivAt_sigmoid (x + b)).comp x ((hasDerivAt_id x).add_const b))
    zero_le_one fun x => by
      have h₁ := Real.sigmoid_nonneg (x + b)
      have h₂ := Real.sigmoid_le_one (x + b)
      rw [abs_of_nonneg (mul_nonneg h₁ (sub_nonneg.mpr h₂))]
      exact (mul_le_of_le_one_right h₁ (by linarith)).trans h₂

/-- Rescaling the uniform error gives the degree-one ReLU asymptote. -/
private theorem shiftedSoftplus_asymptote (b : ℝ) : ReluAsymptote (shiftedSoftplus b) 1 := by
  let C := |b| + Real.log 2
  have hC : 0 ≤ C := add_nonneg (abs_nonneg _) (Real.log_nonneg (by norm_num))
  refine ⟨one_pos, fun ε hε => ⟨ε / (C + 1), by positivity, ?_⟩⟩
  intro t ht htb x
  have hmax : t * max (x / t) 0 = max x 0 := by
    rcases le_total 0 x with hx | hx
    · rw [max_eq_left (div_nonneg hx ht.le), max_eq_left hx]
      field_simp [ht.ne'] <;> ring
    · rw [max_eq_right (div_nonpos_of_nonpos_of_nonneg hx ht.le), max_eq_right hx, mul_zero]
  simp only [Real.rpow_one]
  rw [← hmax, ← mul_sub, abs_mul, abs_of_pos ht]
  refine (mul_le_mul_of_nonneg_left (shiftedSoftplus_error b (x / t)) ht.le).trans_lt ?_
  have h := (lt_div_iff₀ (show 0 < C + 1 by positivity)).mp htb
  change t * C < ε
  nlinarith only [h, ht]

/-- Shifted softplus and its derivative satisfy the classification's activation assumptions. -/
private theorem shiftedSoftplus_reluLike (b : ℝ) : ReluLike (shiftedSoftplus b) := by
  have hd (x : ℝ) : deriv (shiftedSoftplus b) x = Real.sigmoid (x + b) :=
    (shiftedSoftplus_hasDerivAt b x).deriv
  have hpos (x : ℝ) : 0 < shiftedSoftplus b x := by
    rw [shiftedSoftplus_def]
    exact Real.log_pos (by linarith [Real.exp_pos (x + b)])
  refine ⟨fun x => (shiftedSoftplus_hasDerivAt b x).differentiableAt,
    scalar_comp_pl (shiftedSoftplus_lip b) (Blocks.PLx.coord 0), ?_,
    fun x => ⟨(hpos x).le, by rw [hd]; exact Real.sigmoid_nonneg _⟩,
    fun x _ => hpos x, ⟨1, shiftedSoftplus_asymptote b⟩⟩
  simpa only [hd] using scalar_comp_pl (shiftedSigmoid_lip b) (Blocks.PLx.coord (0 : Fin 1))

/-- The positive half-line has positive standard Gaussian mass, as does every open interval. -/
private theorem standardGaussian_openPos : (gaussianReal 0 1).IsOpenPosMeasure :=
  ⟨fun U hU hne h0 =>
    (hU.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩

/-- A negative shift balances the sigmoid's first and second moments at the required ratio. -/
private theorem sigmoid_slope_root : ∃ b : ℝ, b < 0 ∧
    (∫ x, Real.sigmoid (x + b) ^ 2 ∂gaussianReal 0 1) =
      (∫ x, Real.sigmoid (x + b) ∂gaussianReal 0 1) / 2 := by
  let γ := gaussianReal 0 1
  letI : γ.IsOpenPosMeasure := standardGaussian_openPos
  let p (b x : ℝ) := Real.sigmoid (x + b)
  let g (b x : ℝ) := p b x ^ 2 - p b x / 2
  have hp (b : ℝ) : Continuous (p b) := continuous_sigmoid.comp (continuous_id.add continuous_const)
  have hgb (b x : ℝ) : ‖g b x‖ ≤ 1 := by
    have h₁ : 0 ≤ p b x := Real.sigmoid_nonneg _
    have h₂ : p b x ≤ 1 := Real.sigmoid_le_one _
    have h₃ : p b x ^ 2 ≤ p b x := by
      simpa only [pow_two] using mul_le_of_le_one_right h₁ h₂
    rw [Real.norm_eq_abs]
    exact abs_le.mpr ⟨by dsimp [g]; nlinarith only [h₂, sq_nonneg (p b x)],
      by dsimp [g]; linarith only [h₁, h₂, h₃]⟩
  have hgm (b : ℝ) : AEStronglyMeasurable (g b) γ :=
    (((hp b).pow 2).sub ((hp b).div_const 2)).aestronglyMeasurable
  have hcont : Continuous (fun b => ∫ x, g b x ∂γ) := by
    refine continuous_iff_continuousAt.mpr fun b =>
      tendsto_integral_filter_of_dominated_convergence (fun _ => 1) (Eventually.of_forall hgm)
        (Eventually.of_forall fun c => Eventually.of_forall (hgb c)) (integrable_const _) ?_
    refine Eventually.of_forall fun x => ?_
    have hc : Continuous (fun c => p c x) :=
      continuous_sigmoid.comp (continuous_const.add continuous_id)
    exact ((hc.pow 2).sub (hc.div_const 2)).continuousAt
  have hpi (b : ℝ) : Integrable (p b) γ :=
    (integrable_const (1 : ℝ)).mono' (hp b).aestronglyMeasurable
      (Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_of_nonneg (Real.sigmoid_nonneg _)]
        exact Real.sigmoid_le_one _)
  have hσ : Integrable Real.sigmoid γ := by simpa only [p, add_zero] using hpi 0
  have hhalf : (∫ x, Real.sigmoid x ∂γ) = 1 / 2 := by
    have hn : Integrable (fun x : ℝ => Real.sigmoid (-x)) γ := by
      simp only [Real.sigmoid_neg]
      exact (integrable_const (1 : ℝ)).sub hσ
    have hsym : (∫ x : ℝ, Real.sigmoid (-x) ∂γ) = ∫ x, Real.sigmoid x ∂γ := by
      have hm := integral_map (μ := γ) (φ := fun x : ℝ => -x) (f := Real.sigmoid)
        measurable_neg.aemeasurable continuous_sigmoid.aestronglyMeasurable
      rw [show γ.map (fun x : ℝ => -x) = γ by simp [γ, gaussianReal_map_neg]] at hm
      exact hm.symm
    have h := integral_add hσ hn
    have hsum : (fun x : ℝ => Real.sigmoid x + Real.sigmoid (-x)) = fun _ => 1 := by
      funext x
      rw [Real.sigmoid_neg]
      ring
    rw [hsum, hsym, integral_const, probReal_univ, one_smul] at h
    linarith
  have hcenter : Integrable (fun x => Real.sigmoid x - 1 / 2) γ := by
    exact hσ.sub (integrable_const (1 / 2 : ℝ))
  have hsq : Integrable (fun x => (Real.sigmoid x - 1 / 2) ^ 2) γ := by
    refine (integrable_const (1 : ℝ)).mono'
      ((continuous_sigmoid.sub continuous_const).pow 2).aestronglyMeasurable
      (Eventually.of_forall fun x => ?_)
    have hb : |Real.sigmoid x - 1 / 2| ≤ 1 := abs_le.mpr
      ⟨by linarith [Real.sigmoid_nonneg x], by linarith [Real.sigmoid_le_one x]⟩
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← sq_abs (Real.sigmoid x - 1 / 2)]
    exact (pow_le_pow_left₀ (abs_nonneg _) hb 2).trans_eq (one_pow 2)
  have hzero : 0 < ∫ x, g 0 x ∂γ := by
    have heq : g 0 = fun x => (Real.sigmoid x - 1/2)^2 + (Real.sigmoid x - 1/2) / 2 := by
      funext x
      simp only [g, p, add_zero]
      ring
    have hcenter₀ : (∫ x, Real.sigmoid x - 1 / 2 ∂γ) = 0 := by
      rw [integral_sub (by simpa only [p, add_zero] using hpi 0) (integrable_const _),
        hhalf, integral_const, probReal_univ, one_smul, sub_self]
    rw [heq, integral_add hsq (hcenter.div_const 2), integral_div, hcenter₀, zero_div, add_zero]
    refine integral_pos_of_integrable_nonneg_nonzero (x := 1)
      ((continuous_sigmoid.sub continuous_const).pow 2) hsq (fun _ => sq_nonneg _) ?_
    have hh := Real.sigmoid_lt (show (0 : ℝ) < 1 by norm_num)
    rw [Real.sigmoid_zero, ← one_div] at hh
    exact pow_ne_zero _ (sub_ne_zero.mpr hh.ne')
  let gs (b x : ℝ) := Real.exp x * (1 - p b x) * (p b x - 1/2)
  have hscale (b x : ℝ) : Real.exp (-b) * g b x = gs b x := by
    have he : Real.exp (-b) = Real.exp x * Real.exp (-(x + b)) := by
      rw [← Real.exp_add]
      congr 1
      ring
    calc
      Real.exp (-b) * g b x =
          Real.exp x * (p b x * Real.exp (-(x + b))) * (p b x - 1/2) := by
        rw [he]
        dsimp [g]
        ring
      _ = gs b x := by
        dsimp [gs, p]
        rw [Real.sigmoid_mul_rexp_neg, Real.sigmoid_neg]
  have he : Integrable Real.exp γ := by
    simpa only [one_mul] using (integrable_exp_mul_gaussianReal (μ := 0) (v := 1) 1)
  have hgsb (b x : ℝ) : ‖gs b x‖ ≤ Real.exp x := by
    have h₁ : 0 ≤ p b x := Real.sigmoid_nonneg _
    have h₂ : p b x ≤ 1 := Real.sigmoid_le_one _
    have hh : |p b x - 1/2| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
    rw [Real.norm_eq_abs]
    dsimp only [gs]
    rw [abs_mul, abs_mul, abs_of_pos (Real.exp_pos _), abs_of_nonneg (sub_nonneg.mpr h₂)]
    exact (mul_le_of_le_one_right (mul_nonneg (Real.exp_pos _).le (sub_nonneg.mpr h₂)) hh).trans
      (mul_le_of_le_one_right (Real.exp_pos _).le (by linarith))
  have hs : Tendsto (fun b => ∫ x, gs b x ∂γ) atBot
      (𝓝 (∫ x, Real.exp x * (-(1/2) : ℝ) ∂γ)) := by
    refine tendsto_integral_filter_of_dominated_convergence Real.exp ?_
      (Eventually.of_forall fun b => Eventually.of_forall (hgsb b)) he ?_
    · exact Eventually.of_forall fun b =>
        ((Real.continuous_exp.mul (continuous_const.sub (hp b))).mul ((hp b).sub continuous_const)).aestronglyMeasurable
    · refine Eventually.of_forall fun x => ?_
      have hx : Tendsto (fun b : ℝ => x + b) atBot atBot :=
        tendsto_atBot.mpr fun c => (eventually_le_atBot (c - x)).mono fun b hb => by linarith
      have hσ := Real.tendsto_sigmoid_atBot.comp hx
      simpa only [Function.comp_apply, sub_zero, zero_sub, mul_one] using
        ((hσ.const_sub 1).const_mul (Real.exp x)).mul (hσ.sub_const (1 / 2))
  have hexp : 0 < ∫ x, Real.exp x ∂γ :=
    integral_pos_of_integrable_nonneg_nonzero (x := 0)
      Real.continuous_exp he (fun x => (Real.exp_pos x).le) (Real.exp_pos 0).ne'
  have hlim : (∫ x, Real.exp x * (-(1/2) : ℝ) ∂γ) < 0 := by
    rw [integral_mul_const]
    nlinarith only [hexp]
  obtain ⟨a, ha, hna⟩ := ((eventually_lt_atBot (0 : ℝ)).and
    ((tendsto_order.1 hs).2 0 hlim)).exists
  have hna' : (∫ x, g a x ∂γ) < 0 := by
    simp_rw [← hscale, integral_const_mul] at hna
    by_contra! h
    exact (not_lt_of_ge (mul_nonneg (Real.exp_pos (-a)).le h)) hna
  obtain ⟨b, hb, hroot⟩ := intermediate_value_Icc ha.le hcont.continuousOn
    (show (0 : ℝ) ∈ Set.Icc (∫ x, g a x ∂γ) (∫ x, g 0 x ∂γ) from ⟨hna'.le, hzero.le⟩)
  have hb' : b < 0 := lt_of_le_of_ne hb.2 (fun h => by subst b; exact hzero.ne' hroot)
  have hpi₂ : Integrable (fun x => p b x ^ 2) γ := by
    refine (integrable_const (1 : ℝ)).mono' ((hp b).pow 2).aestronglyMeasurable
      (Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact (pow_le_pow_left₀ (Real.sigmoid_nonneg _) (Real.sigmoid_le_one _) 2).trans_eq (one_pow 2)
  change (∫ x, p b x ^ 2 - p b x / 2 ∂γ) = 0 at hroot
  rw [integral_sub hpi₂ ((hpi b).div_const 2), integral_div] at hroot
  exact ⟨b, hb', sub_eq_zero.mp hroot⟩

/-- The two coordinates are iid standard Gaussian rows at each width. -/
private theorem resonance_rows_ae {g : Rows 2 → ℝ} (hg : Blocks.PLx g) :
    ∀ᵐ z ∂widthLaw 0 1, Tendsto (fun n : ℕ => (∑ i, g ((z n).1 i)) / (n : ℝ)) atTop
      (𝓝 (∫ u, g u ∂Programs.stdPi 2)) := by
  obtain ⟨_, _, hp⟩ := hg
  let W (n : ℕ) (z : ∀ n, Draw 0 1 n) := (z n).1
  have hW (n : ℕ) : MeasurePreserving (W n) (widthLaw 0 1) (Limits.weightLaw n 2) :=
    measurePreserving_fst.comp
      (measurePreserving_eval_infinitePi (fun n => Programs.OuterAS.primitiveLaw 0 2 n) n)
  exact ProgramsAS.ae_tendsto_of_summable (Rate.lln_rows_I Rate.rateIdeal_summableRate hp)
    (widthLaw 0 1) W (fun n => (hW n).measurable) (fun n => (hW n).map_eq)

/-- The first step shifts the hidden argument at order one and the readout weight at order n⁻². -/
private theorem resonance_first_step (b η : ℝ) (hφ : ReluLike (shiftedSoftplus b))
    (n : ℕ) (hn : 0 < n) (z : Draw 0 1 n) :
    let E := resonanceExperiment b hφ
    let S := Experiment.singleProbe (0 : Fin 1) η
    let x := fun i : Fin n => shiftedSoftplus b (z.1 i 0)
    let y := fun i : Fin n => shiftedSoftplus b (z.1 i 0 +
      η * z.1 i 1 * Real.sigmoid (z.1 i 0 + b))
    E.f resonanceParam S 1 z 0 - E.f resonanceParam S 0 z 0 =
      (∑ i, z.1 i 1 * y i) / (n : ℝ) - (∑ i, z.1 i 1 * x i) / (n : ℝ) +
        (η / (n : ℝ)) * ((∑ i, x i * y i) / (n : ℝ)) := by
  let E := resonanceExperiment b hφ
  let S := Experiment.singleProbe (0 : Fin 1) η
  let x := fun i : Fin n => shiftedSoftplus b (z.1 i 0)
  let y := fun i : Fin n => shiftedSoftplus b (z.1 i 0 +
    η * z.1 i 1 * Real.sigmoid (z.1 i 0 + b))
  let W := initial resonanceParam z
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hni : ∀ i, W (.input i 0) = z.1 i 0 := by
    intro i
    norm_num [W, initial, Edge.layer, Edge.noise, resonanceParam, Fin.castSucc]
  have hno : ∀ i, W (.output i) = (n : ℝ)⁻¹ * z.1 i 1 := by
    intro i
    norm_num [W, initial, Edge.layer, Edge.noise, resonanceParam, Fin.last, Real.rpow_neg_one]
  have hp (w : Weights 0 1 n) (i : Fin n) : preact E.φ E.data w 0 0 i = w (.input i 0) := by
    simp [E, resonanceExperiment, preact, Ops.linear_apply, Fin.sum_univ_one]
  have hdi (i : Fin n) :
      jacobian E.φ E.data W 0 (.input i 0) =
        ((n : ℝ)⁻¹ * z.1 i 1) * Real.sigmoid (z.1 i 0 + b) := by
    simp only [jacobian, sensitivity, Nat.sub_zero, upstream, hp, hni, hno]
    change _ * deriv (shiftedSoftplus b) _ * 1 = _
    rw [(shiftedSoftplus_hasDerivAt b _).deriv, mul_one]
  have hdo (i : Fin n) : jacobian E.φ E.data W 0 (.output i) = x i := by
    simp only [jacobian, hp, hni] <;> rfl
  have hw (e : Edge 0 1 n) :
      E.weights resonanceParam S 1 z e = W e +
        η * (n : ℝ) ^ (-(resonanceParam.a e.layer + resonanceParam.c e.layer)) *
          ((n : ℝ) ^ (resonanceParam.d e.layer - resonanceParam.a e.layer) *
            jacobian E.φ E.data W 0 e) := by
    simp only [Experiment.weights, trained, history, Fin.snoc_last, plain, div_one, sub_zero, one_mul,
      rawUpdate, Experiment.routine, E, resonanceExperiment, S, Experiment.singleProbe,
      optimizerInput, Fin.sum_univ_one, ↓reduceIte, neg_one_mul, mul_neg, sub_neg_eq_add] <;> rfl
  have hwi (i : Fin n) :
      E.weights resonanceParam S 1 z (.input i 0) =
        z.1 i 0 + η * z.1 i 1 * Real.sigmoid (z.1 i 0 + b) := by
    rw [hw, hni, hdi]
    norm_num [resonanceParam, Edge.layer]
    field_simp [hn'] <;> ring
  have hwo (i : Fin n) :
      E.weights resonanceParam S 1 z (.output i) =
        (n : ℝ)⁻¹ * z.1 i 1 + η * ((n : ℝ) ^ 2)⁻¹ * x i := by
    rw [hw, hno, hdo]
    norm_num [resonanceParam, Edge.layer, Fin.last, Real.rpow_neg (Nat.cast_nonneg n), Real.rpow_two]
  have hf (t : ℕ) :
      E.f resonanceParam S t z 0 =
        ∑ i, E.weights resonanceParam S t z (.output i) *
          shiftedSoftplus b (E.weights resonanceParam S t z (.input i 0)) := by
    simp only [Experiment.f, logits, Ops.linear_apply, one_mul, mul_one, hp] <;> rfl
  have hw₀ : E.weights resonanceParam S 0 z = W := rfl
  change E.f resonanceParam S 1 z 0 - E.f resonanceParam S 0 z 0 = _
  simp only [hf, hw₀, hwi, hwo, hni, hno]
  change (∑ i, ((n : ℝ)⁻¹ * z.1 i 1 + η * ((n : ℝ)^2)⁻¹ * x i) * y i) -
    (∑ i, (n : ℝ)⁻¹ * z.1 i 1 * x i) = _
  simp only [add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum]
  field_simp [hn'] <;> ring

/-- At a fixed rate the executed logit increment tends to its frozen Gaussian mean. -/
private theorem resonance_step_ae (b η : ℝ) (hφ : ReluLike (shiftedSoftplus b)) :
    Vanishes (fun _ z => (resonanceExperiment b hφ).f resonanceParam (Experiment.singleProbe 0 η) 1 z 0 -
      (resonanceExperiment b hφ).f resonanceParam (Experiment.singleProbe 0 η) 0 z 0 -
      frozenReadoutStep b η) := by
  let γ := gaussianReal 0 1
  let x := fun u : Rows 2 => shiftedSoftplus b (u 0)
  let y := fun u : Rows 2 => shiftedSoftplus b (u 0 + η * u 1 * Real.sigmoid (u 0 + b))
  let pre := fun u : Rows 2 => u 1 * x u
  let post := fun u : Rows 2 => u 1 * y u
  let extra := fun u : Rows 2 => x u * y u
  have hx : Blocks.PLx x := scalar_comp_pl (shiftedSoftplus_lip b) (Blocks.PLx.coord 0)
  have hy : Blocks.PLx y := scalar_comp_pl (shiftedSoftplus_lip b)
    ((Blocks.PLx.coord 0).add (((Blocks.PLx.coord 1).const_mul η).mul
      (scalar_comp_pl (f := fun x => Real.sigmoid (x + b)) (shiftedSigmoid_lip b)
        (Blocks.PLx.coord 0))))
  have hpre : Blocks.PLx pre := (Blocks.PLx.coord 1).mul hx
  have hpost : Blocks.PLx post := (Blocks.PLx.coord 1).mul hy
  let pairToRow : (ℝ × ℝ) ≃ᵐ Rows 2 := MeasurableEquiv.finTwoArrow.symm
  have hmp : MeasurePreserving pairToRow (γ.prod γ) (Programs.stdPi 2) :=
    (measurePreserving_finTwoArrow γ).symm
  have hm₀ : (∫ u, pre u ∂Programs.stdPi 2) = 0 := by
    have heq (z : ℝ × ℝ) : pre (pairToRow z) =
        shiftedSoftplus b z.1 * z.2 := by
      change z.2 * shiftedSoftplus b z.1 = _
      exact mul_comm _ _
    rw [← hmp.integral_comp']
    simp_rw [heq]
    rw [integral_prod_mul (shiftedSoftplus b) (fun v : ℝ => v)]
    simp [γ, integral_id_gaussianReal]
  have hm₁ : (∫ u, post u ∂Programs.stdPi 2) = frozenReadoutStep b η := by
    obtain ⟨_, _, hp⟩ := hpost
    let G := fun z : ℝ × ℝ => z.2 * shiftedSoftplus b (z.1 + η * z.2 * Real.sigmoid (z.1 + b))
    have hi : Integrable G (γ.prod γ) := by
      change Integrable (post ∘ pairToRow) (γ.prod γ)
      exact hmp.integrable_comp_of_integrable ((Rate.memLp_four_of_pl hp).integrable (by norm_num))
    rw [← hmp.integral_comp']
    exact integral_prod _ hi
  have ha₀ := resonance_rows_ae hpre
  have ha₁ := resonance_rows_ae hpost
  have ha₂ := resonance_rows_ae (show Blocks.PLx extra from hx.mul hy)
  rw [hm₀] at ha₀
  rw [hm₁] at ha₁
  have hη : Tendsto (fun n : ℕ => η / (n : ℝ)) atTop (𝓝 0) := by
    have h := (tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop).const_mul η
    simpa only [Function.comp_def, div_eq_mul_inv, mul_zero] using h
  unfold Vanishes
  filter_upwards [ha₀, ha₁, ha₂] with z hz₀ hz₁ hz₂
  have h := ((hz₁.sub hz₀).add (hη.mul hz₂)).sub
    (tendsto_const_nhds : Tendsto (fun _ : ℕ => frozenReadoutStep b η) atTop
      (𝓝 (frozenReadoutStep b η)))
  rw [sub_zero, zero_mul, add_zero, sub_self] at h
  apply h.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact congrArg (fun t => t - frozenReadoutStep b η) (resonance_first_step b η hφ n hn (z n)).symm

/- [TP4b:3259–3264]
  If the last layer update is not maximal and $\delta$ takes one of such values (such as $\delta=1$ when $r_l = 0$ for exactly one $l$), then one can calculate
  \begin{equation}
    \braket{\widehat{W}_{0}^{L+1}}{\tilde{x}_{1}^{L}} \ne
    \partial_\eta \braket{\widehat{W}_{0}^{L+1}}{{x}_{1}^{L}}|_{\eta=0}.
  \end{equation}
  which means that $\mathring f_1$ is not perfectly linear in $\eta$.

  Independent Gaussian input and readout entries, L=d=B=1, input 1, SGD and error −1.
  The hidden step sends U to U+ηVφ′(U). The trained readout is V/n+ηφ(U)/n².
  The second summand vanishes in the width limit for each fixed η. The uniform
  scaled ReLU error is at most t(|b|+log 2), and φ′ is the positive sigmoid. -/
/-- In this executed resonant MLP the slopes agree, but its nonzero intercept excludes an operator. -/
theorem resonant_slopes_can_agree :
    ∃ (b : ℝ) (hφ : ReluLike (shiftedSoftplus b)),
      let E := resonanceExperiment b hφ
      let p := resonanceParam
      b < 0 ∧ ReluAsymptote E.φ 1 ∧ p.InitStable ∧ p.InitFaithful ∧ p.TrainBounds ∧
        p.ActiveOutput ∧ p.r = 0 ∧ E.Resonant p ∧
        (∀ η : ℝ, 0 < η → Vanishes (fun _ z =>
          E.f p (Experiment.singleProbe 0 η) 1 z 0 - E.f p (Experiment.singleProbe 0 η) 0 z 0 -
            frozenReadoutStep b η)) ∧
        Tendsto (fun η => frozenReadoutStep b η / η) atTop (𝓝 (deriv (frozenReadoutStep b) 0)) ∧
        ¬ E.OperatorRegime p := by
  obtain ⟨b, hb, hroot⟩ := sigmoid_slope_root
  let hφ := shiftedSoftplus_reluLike b
  let E := resonanceExperiment b hφ
  let p := resonanceParam
  let m := (∫ u, Real.sigmoid (u + b) ∂gaussianReal 0 1) / 2
  have hrad₀ : p.radius 0 = 0 := by norm_num [p, resonanceParam, AbcdParam.radius]
  have hrad₁ : p.radius (Fin.last 1) = 1 := by
    norm_num [p, resonanceParam, AbcdParam.radius, Fin.last]
  have hout : p.outInit = 1 := by norm_num [p, resonanceParam, AbcdParam.outInit, Fin.last]
  have hr : p.r = 0 := by
    refine le_antisymm ?_ ((Finset.le_inf'_iff _ _).2 fun i _ => ?_)
    · have hh := Finset.inf'_le (fun i : Fin 1 => p.radius i.castSucc) (Finset.mem_univ (0 : Fin 1))
      exact hh.trans_eq hrad₀
    · fin_cases i
      exact hrad₀.ge
  have hi : p.InitStable := by
    refine ⟨fun i => ?_, by rw [hout]; norm_num⟩
    fin_cases i
    norm_num [p, resonanceParam, Fin.castSucc]
  have hg : p.InitFaithful := by
    unfold AbcdParam.InitFaithful
    rw [hout]
    constructor
    · intro i
      fin_cases i
      norm_num [p, resonanceParam, Fin.castSucc]
    · norm_num [p, resonanceParam, Fin.last]
  have ht : p.TrainBounds := by
    refine ⟨fun i => ?_, by rw [hout, hr, add_zero], ?_⟩
    · fin_cases i
      · exact hrad₀.ge
      · change 0 ≤ p.radius (Fin.last 1)
        rw [hrad₁]
        exact zero_le_one
    · norm_num [p, resonanceParam, Fin.last]
  have ha : p.ActiveOutput := Or.inr (by rw [hout, hr, add_zero])
  have hδ : ReluAsymptote E.φ 1 := shiftedSoftplus_asymptote b
  have hres : E.Resonant p := by
    refine ⟨by rw [hrad₁]; exact one_ne_zero, 1, hδ, ?_⟩
    norm_num [Experiment.featurePower, Fin.sum_univ_one,
      show (0 : Fin 1).castSucc = (0 : Fin 2) from rfl, hrad₀]
    rw [Finset.filter_true_of_mem fun x _ => by fin_cases x; exact hrad₀]
    simp
  have hstep (η : ℝ) := resonance_step_ae b η hφ
  obtain ⟨hd, hlarge, hintercept⟩ := softplus_slopes b
  have hderiv : deriv (frozenReadoutStep b) 0 = m := hd.deriv.trans hroot
  refine ⟨b, hφ, hb, hδ, hi, hg, ht, ha, hr, hres, fun η _ => hstep η, ?_, ?_⟩
  · rw [hderiv]
    exact hlarge
  rintro ⟨K, _, hK⟩
  let c : ℝ := K 0 (fun _ _ => -1) 0
  have hlinear (η : ℝ) (hη : 0 < η) : frozenReadoutStep b η = -(η * c) := by
    let S := Experiment.singleProbe (0 : Fin 1) η
    have hop := hK S 0
    letI : IsProbabilityMeasure (widthLaw 0 1) := by unfold widthLaw; infer_instance
    obtain ⟨z, hz₁, hz₂⟩ := ((hstep η).and hop).exists
    have hχ (n : ℕ) : (fun u : Fin 1 => S.error u.val
        ((resonanceExperiment b hφ).f resonanceParam S u.val (z n))) = fun _ _ => -1 := by
      funext u a
      have ha : a = 0 := Subsingleton.elim _ _
      change (if a = 0 then (-1 : ℝ) else 0) = -1
      simp [ha]
    simp_rw [hχ] at hz₂
    have hv := tendsto_zero_iff_norm_tendsto_zero.mpr hz₂
    have hcoord := ((continuous_apply (0 : Fin 1)).continuousAt.tendsto.comp hv)
    have h := hcoord.sub hz₁
    have hconst : Tendsto (fun _ : ℕ => frozenReadoutStep b η + η * c) atTop (𝓝 0) := by
      rw [sub_zero] at h
      apply h.congr
      intro n
      change (E.f p S 1 (z n) 0 - E.f p S 0 (z n) 0 + η * c) -
        (E.f p S 1 (z n) 0 - E.f p S 0 (z n) 0 - frozenReadoutStep b η) = _
      ring
    have hzero : frozenReadoutStep b η + η * c = 0 :=
      tendsto_nhds_unique tendsto_const_nhds hconst
    linarith only [hzero]
  have hratio : Tendsto (fun η => frozenReadoutStep b η / η) atTop (𝓝 (-c)) := by
    apply tendsto_const_nhds.congr'
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    rw [hlinear η hη]
    field_simp [hη.ne'] <;> ring
  have hmc : m = -c := tendsto_nhds_unique hlarge hratio
  have hz : Tendsto (fun η => frozenReadoutStep b η - η * m) atTop (𝓝 0) := by
    apply tendsto_const_nhds.congr'
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    rw [hlinear η hη, hmc]
    ring
  letI := standardGaussian_openPos
  have hpos : 0 < ∫ v : ℝ, max v 0 ∂gaussianReal 0 1 := by
    have hi : Integrable (fun v : ℝ => max v 0) (gaussianReal 0 1) := by
      refine ((memLp_id_gaussianReal 1).integrable le_rfl).abs.mono' (by fun_prop)
        (Eventually.of_forall fun v => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (le_max_right v 0)]
      exact max_le (le_abs_self _) (abs_nonneg _)
    refine integral_pos_of_integrable_nonneg_nonzero (x := 1) (by fun_prop) hi
      (fun v => le_max_right v 0) ?_
    norm_num
  exact (mul_neg_of_neg_of_pos hb hpos).ne (tendsto_nhds_unique hintercept hz)

end TensorEngine.TP4bLimits
