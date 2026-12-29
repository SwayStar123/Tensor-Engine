/- Densities of the completed hats and uniform rapid decay under bounded changes of
   coordinates with bounded inverses. -/
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import TensorEngine.Proofs.DyckTracking.PathDecay
import TensorEngine.Proofs.StepConstants.ChiMean

open MeasureTheory ProbabilityTheory Finset Real Filter
open scoped ENNReal ContDiff

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback Programs PathJet

variable {k : ℕ} {ι : Type}

def baseWeight (k : ℕ) := ((√(2 * π))⁻¹ ^ k)
def white (k : ℕ) := gaussian (ContinuousLinearEquiv.refl ℝ _) (baseWeight k)
  (K := k)

lemma raw_pos (k : ℕ) (x : Row k) : 0 < white k x := by
  unfold white gaussian baseWeight
  positivity

lemma std_weight (k : ℕ) : stdPi k =
    (volume : Measure (Row k)).withDensity (fun x => ENNReal.ofReal (white k x)) := by
  unfold stdPi
  rw [StepConstants.pi_gaussian_withDensity, ← volume_pi]
  congr 1
  funext x
  simp only [gaussianPDF_def]
  rw [← ENNReal.ofReal_prod_of_nonneg (f := fun i => gaussianPDFReal 0 1 (x i))
    (fun i _ => gaussianPDFReal_nonneg _ _ _)]
  simp only [gaussianPDFReal, white, gaussian, baseWeight, ContinuousLinearEquiv.refl_apply,
    NNReal.coe_one, mul_one, sub_zero, prod_mul_distrib, prod_const, card_univ, Fintype.card_fin, ← exp_sum]
  rw [mul_sum]
  congr 3
  exact sum_congr rfl fun _ _ => by ring

lemma density_map {X : Type} [MeasurableSpace X] (μ : Measure X) {f : X → X} (hf : Measurable f)
    {w : X → ℝ≥0∞} (hw : Measurable w) :
    (μ.withDensity (w ∘ f)).map f = (μ.map f).withDensity w := by
  ext s hs
  rw [Measure.map_apply hf hs, withDensity_apply _ (hf hs), withDensity_apply _ hs, setLIntegral_map hs hw hf]
  rfl

def jac (W : Row k ≃L[ℝ] Row k) := |(LinearMap.det W.toLinearEquiv.toLinearMap)⁻¹|

def density (W : Row k ≃L[ℝ] Row k) (x : Row k) := jac W * white k (W.symm x)

lemma jac_pos (W : Row k ≃L[ℝ] Row k) : 0 < jac W :=
  abs_pos.mpr (inv_ne_zero W.toLinearEquiv.isUnit_det'.ne_zero)

lemma density_pos (W : Row k ≃L[ℝ] Row k) (x : Row k) : 0 < density W x :=
  mul_pos (jac_pos _) (raw_pos _ _)

lemma smooth_white (k : ℕ) : ContDiff ℝ ∞ (white k) :=
  (rapid_gaussian (ContinuousLinearEquiv.refl ℝ _) (baseWeight k)).smooth ()

lemma density_meas (W : Row k ≃L[ℝ] Row k) : Measurable (density W) :=
  measurable_const.mul ((smooth_white k).continuous.measurable.comp W.symm.continuous.measurable)

lemma density_law (W : Row k ≃L[ℝ] Row k) :
    (stdPi k).map W = (volume : Measure (Row k)).withDensity (fun x => ENNReal.ofReal (density W x)) := by
  let w := fun x => ENNReal.ofReal (white k (W.symm x))
  have hw : Measurable w := ((smooth_white k).continuous.measurable.comp W.symm.continuous.measurable).ennreal_ofReal
  have he : (fun x => ENNReal.ofReal (white k x)) = w ∘ W := by
    ext
    simp [w]
  have hW : (volume : Measure (Row k)).map W = ENNReal.ofReal (jac W) • volume :=
    Measure.map_linearMap_addHaar_eq_smul_addHaar volume W.toLinearEquiv.isUnit_det'.ne_zero
  rw [std_weight, he, density_map _ W.continuous.measurable hw, hW, withDensity_smul_measure, ← withDensity_smul _ hw]
  congr 1
  funext x
  exact (ENNReal.ofReal_mul (jac_pos W).le).symm

lemma integral_density (W : Row k ≃L[ℝ] Row k) {F : Row k → ℝ} (h : Measurable F) :
    (∫ x, F x * density W x) = ∫ x, F (W x) ∂stdPi k := by
  rw [← integral_map W.continuous.measurable.aemeasurable h.aestronglyMeasurable, density_law,
    integral_withDensity_eq_integral_toReal_smul (density_meas _).ennreal_ofReal
      (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
  exact integral_congr_ae (ae_of_all _ fun x => by
    simp [ENNReal.toReal_ofReal (density_pos _ _).le, mul_comm])

private lemma rapid_change {q : Row k → ℝ} (hq : Rapid (fun _ : Unit => q))
    {W : ι → Row k ≃L[ℝ] Row k} {A : ℝ} (hA : 0 ≤ A)
    (hu : ∀ i x, ‖W i x‖ ≤ A * ‖x‖) (hv : ∀ i x, ‖(W i).symm x‖ ≤ A * ‖x‖)
    {c : ι → ℝ} (hc : ∀ i, |c i| ≤ A) : Rapid (fun i x => q ((W i).symm x) * c i) := by
  refine ⟨fun i => ((hq.smooth ()).comp (W i).symm.contDiff).mul contDiff_const, fun vs n => ?_⟩
  induction vs generalizing q with
  | nil =>
    obtain ⟨T, ht, hb⟩ := hq.bound [] n
    refine ⟨T * (1 + A)^n * A, by positivity, fun i x => ?_⟩
    have hu' := hu i ((W i).symm x)
    rw [ContinuousLinearEquiv.apply_symm_apply] at hu'
    have hle : 1 + ‖x‖ ≤ (1 + A) * (1 + ‖(W i).symm x‖) := by linarith [norm_nonneg ((W i).symm x)]
    rw [mixed, abs_mul, mul_right_comm]
    refine mul_le_mul ?_ (hc i) (abs_nonneg _) (by positivity)
    refine (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hle n) (abs_nonneg _)).trans ?_
    rw [mul_pow, mul_left_comm]
    exact (mul_le_mul_of_nonneg_left (hb () _) (by positivity)).trans_eq (mul_comm _ _)
  | cons v vs ih =>
    let F (i : ι) (j : Fin k) (x : Row k) := D (Pi.single j 1) q ((W i).symm x) * c i
    have hF (i j) : ContDiff ℝ ∞ (F i j) :=
      ((smooth_D (hq.smooth ()) _).comp (W i).symm.contDiff).mul contDiff_const
    have he (i) : D v (fun x => q ((W i).symm x) * c i) = fun x =>
        ∑ j : Fin k, F i j x * (W i).symm v j := by
      have hh := hq.smooth ()
      have hh' : ContDiff ℝ ∞ (fun x => q ((W i).symm x)) := hh.comp (W i).symm.contDiff
      rw [D_mul hh' contDiff_const, show D v (fun _ => c i) = fun _ => 0 by
        ext
        simp [D, lineDeriv]]
      funext x
      simp only [mul_zero, zero_add]
      change D v (q ∘ (W i).symm) x * c i = _
      rw [D_eq (hh.comp (W i).symm.contDiff), fderiv_comp _ (hh.differentiable (by simp) _)
        ((W i).symm.differentiable _),
        ContinuousLinearEquiv.fderiv, ContinuousLinearMap.comp_apply, congrFun (Training.dual_eq_sum _) _, sum_mul]
      exact sum_congr rfl fun j _ => by
        unfold F
        rw [D_eq hh, mul_right_comm]
        rfl
    choose T ht hb using fun j : Fin k => ih (hq.deriv (Pi.single j 1))
    refine ⟨∑ j, T j * (A * ‖v‖), sum_nonneg fun j _ => mul_nonneg (ht _) (by positivity), fun i x => ?_⟩
    rw [mixed, he, mixed_sum (fun j _ => (hF i j).mul contDiff_const)]
    refine (mul_le_mul_of_nonneg_right (abs_sum_le_sum_abs _ _) (by positivity)).trans ?_
    rw [sum_mul]
    exact sum_le_sum fun j _ => by
      rw [mixed_mul_const (hF i j), abs_mul, mul_right_comm]
      exact mul_le_mul (hb j i x) ((norm_le_pi_norm ((W i).symm v) j).trans (hv _ _)) (abs_nonneg _) (ht j)

structure Envelope (W : ι → Row k ≃L[ℝ] Row k) (A : ℝ) : Prop where
  pos : 0 < A
  upper : ∀ i x, ‖W i x‖ ≤ A * ‖x‖
  inv : ∀ i x, ‖(W i).symm x‖ ≤ A * ‖x‖
  scale : ∀ i, (A⁻¹ ≤ jac (W i)) ∧ jac (W i) ≤ A

lemma Envelope.rapid {W : ι → Row k ≃L[ℝ] Row k} {A : ℝ} (h : Envelope W A) :
    Rapid (fun i => density (W i)) := by
  have he : (fun i => density (W i)) = fun i x => white k ((W i).symm x) * jac (W i) := by
    funext i x
    exact mul_comm _ _
  rw [he]
  exact rapid_change (rapid_gaussian (ContinuousLinearEquiv.refl ℝ _) _) h.pos.le h.upper h.inv
    fun i => (abs_of_pos (jac_pos _)).trans_le (h.scale i).2

end TensorEngine.DyckTracking.AllRoots
