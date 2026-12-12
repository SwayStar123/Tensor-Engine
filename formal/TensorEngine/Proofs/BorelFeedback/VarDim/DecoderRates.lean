import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.UpdatesBasic
import TensorEngine.Proofs.BorelFeedback.VarDim.SineDecoder
import TensorEngine.Proofs.Programs.Measurable.Design

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

def logScale (n : ℕ) := Real.log ((n:ℝ)+2)

lemma logScale_pos (n : ℕ) : 0 < logScale n := Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])

lemma logScale_top : Tendsto logScale atTop atTop :=
  Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_right _ 2 tendsto_natCast_atTop_atTop)

private lemma logScale_small {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ n in atTop, logScale n ^ 2 ≤ δ * ((n:ℝ)+2)^(1/4:ℝ) := by
  have ht := (isLittleO_log_rpow_rpow_atTop 2 (show (0:ℝ) < 1/4 by norm_num)).bound hδ
  filter_upwards [(tendsto_atTop_add_const_right _ 2 tendsto_natCast_atTop_atTop).eventually ht] with n hn
  change ‖Real.log ((n:ℝ)+2)^(2:ℝ)‖ ≤ _ at hn
  simpa only [logScale,Real.rpow_two,Real.norm_of_nonneg (sq_nonneg _),Real.norm_of_nonneg
    (Real.rpow_nonneg (by positivity : 0 ≤ (n:ℝ)+2) _)] using hn

private lemma logScale_ratio : Tendsto (fun n => logScale n ^ 2 / (n:ℝ)) atTop (𝓝 0) := by
  apply Metric.tendsto_nhds.2
  intro ε hε
  filter_upwards [eventually_ge_atTop 1,logScale_small (show 0 < ε/6 by positivity)] with n hn hh
  have hn' : 1 ≤ (n:ℝ) := by exact_mod_cast hn
  have hp := Real.rpow_le_rpow_of_exponent_le (show 1 ≤ (n:ℝ)+2 by linarith)
    (show (1/4:ℝ) ≤ 1 by norm_num)
  rw [Real.rpow_one] at hp
  rw [Real.dist_eq,sub_zero,abs_of_nonneg (by positivity),div_lt_iff₀ (by linarith : 0 < (n:ℝ))]
  nlinarith [mul_le_mul_of_nonneg_left hp hε.le]

lemma logScale_drift {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ m : ℕ in atTop, 12 * logScale (m^2) ≤ √(m:ℝ) * (δ / logScale (m^2)) := by
  filter_upwards [(tendsto_pow_atTop (by decide : 2 ≠ 0)).eventually
    (logScale_small (show 0 < δ/24 by positivity)),eventually_ge_atTop 1] with m hm h1
  have h1' : 1 ≤ (m:ℝ) := by exact_mod_cast h1
  have he : (((m^2:ℕ):ℝ)+2)^(1/4:ℝ) ≤ 2*√(m:ℝ) := by
    have hh : ((m^2:ℕ):ℝ)+2 ≤ (2*√(m:ℝ))^4 := by
      push_cast
      rw [show (4:ℕ) = 2*2 from rfl,pow_mul,mul_pow,Real.sq_sqrt (by positivity)]
      nlinarith
    refine (Real.rpow_le_rpow (by positivity) hh (by norm_num : (0:ℝ) ≤ 1/4)).trans_eq ?_
    rw [← Real.rpow_natCast_mul (by positivity)]
    norm_num
  rw [← mul_div_assoc,le_div_iff₀ (logScale_pos _)]
  nlinarith [hm.trans (mul_le_mul_of_nonneg_left he (by positivity : 0 ≤ δ/24))]

private abbrev Z := gaussianReal 0 1

/-- Gaussian anti-concentration at the decoder's exponentially small switch. -/
lemma decoder_switch :
    Tendsto (fun n : ℕ => stdPi n {u | |winAvg n u| ≤ (2:ℝ)⁻¹ ^ n}) atTop (𝓝 0) := by
  have hz : Tendsto (fun n : ℕ => (n:ℝ) * (2:ℝ)⁻¹ ^ n) atTop (𝓝 0) := by
    simpa using tendsto_pow_const_mul_const_pow_of_lt_one 1 (by norm_num : (0:ℝ) ≤ 2⁻¹) (by norm_num)
  have : NullSingletonClass Z := nullSingletonClass_gaussianReal one_ne_zero
  apply ENNReal.tendsto_nhds_zero.2
  intro ε hε
  obtain ⟨U,hU,ho,hle⟩ := ({0} : Set ℝ).exists_isOpen_lt_of_lt (μ := Z) ε
    (by simpa using hε)
  obtain ⟨r,hr,hball⟩ := Metric.mem_nhds_iff.1 (ho.mem_nhds (hU (Set.mem_singleton _)))
  filter_upwards [eventually_ge_atTop 1,hz.eventually (gt_mem_nhds hr)] with n hn hs
  have hp := Nat.cast_pos (α := ℝ) |>.2 (show 0 < n from hn)
  let Y (u : Row n) := (∑ i, u i * 1) * (1/√(n:ℝ))
  have hm : Measurable Y := by unfold Y; fun_prop
  have hl : (stdPi n).map Y = Z := by
    have h := Limits.map_row_gaussian (1/√(n:ℝ)) (fun _ : Fin n => (1:ℝ))
    have he : (1/√(n:ℝ))^2 * (∑ _ : Fin n, (1:ℝ)^2) = 1 := by
      simp [Real.sq_sqrt hp.le,hp.ne']
    rw [he,Real.toNNReal_one] at h
    exact h
  refine le_trans (measure_mono ?_) ((Measure.le_map_apply hm.aemeasurable U).trans ?_)
  · intro u hu
    change |winAvg n u| ≤ _ at hu
    apply hball
    change dist (Y u) 0 < r
    have he : Y u = √(n:ℝ) * winAvg n u := by
      simp only [Y,mul_one,winAvg_self]
      field_simp [Real.sqrt_ne_zero'.2 hp]
      simp [Real.sq_sqrt hp.le]
    have hn' : 1 ≤ (n:ℝ) := by exact_mod_cast hn
    rw [Real.dist_eq,sub_zero,he,abs_mul,abs_of_nonneg (Real.sqrt_nonneg _)]
    exact lt_of_le_of_lt (mul_le_mul (Real.sqrt_le_iff.2 ⟨hp.le,by nlinarith⟩) hu (abs_nonneg _) hp.le) hs
  · rw [hl]
    exact hle.le

def driftBase := √(2/Real.pi)/4

lemma driftBase_pos : 0 < driftBase := by unfold driftBase; positivity

lemma decoder_abs_lln :
    Tendsto (fun n : ℕ => stdPi n {u | winAvg n (fun i => |u i|) < 4*driftBase/2})
      atTop (𝓝 0) := by
  let ψ := fun x : ℝ => |x|
  have hm : MemLp ψ 2 Z := (memLp_id_gaussianReal' 2 (by simp)).abs
  have hμ : ∫ z, ψ z ∂Z = 4*driftBase := by
    unfold ψ Z driftBase
    rw [Updates.integral_abs_gaussianReal one_ne_zero]
    norm_num
    ring
  have hδ := driftBase_pos
  have ht := ENNReal.tendsto_ofReal
    (tendsto_const_div_atTop_nhds_zero_nat (variance ψ Z / (2*driftBase)^2))
  rw [ENNReal.ofReal_zero] at ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have h := Limits.lln_pi Z hm hn (show 0 < 2*driftBase by positivity)
  rw [hμ] at h
  refine (measure_mono ?_).trans (h.trans_eq (congrArg ENNReal.ofReal (by ring)))
  intro u hu
  change winAvg n (fun i => |u i|) < _ at hu
  rw [winAvg_self,← div_eq_inv_mul] at hu
  change 2*driftBase ≤ |(∑ i, |u i|)/(n:ℝ) - 4*driftBase|
  exact le_abs.mpr (Or.inr (by linarith))

lemma decoder_mean_lln :
    Tendsto (fun n : ℕ => stdPi n {u | (driftBase/2)/logScale n ≤ |winAvg n u|})
      atTop (𝓝 0) := by
  let ψ := fun x : ℝ => x
  have hm : MemLp ψ 2 Z := memLp_id_gaussianReal' 2 (by simp)
  have hμ : ∫ z, ψ z ∂Z = 0 := integral_id_gaussianReal
  have hδ := driftBase_pos
  have ht := ENNReal.tendsto_ofReal (logScale_ratio.const_mul (variance ψ Z / (driftBase/2)^2))
  rw [mul_zero,ENNReal.ofReal_zero] at ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hs := logScale_pos n
  have h := Limits.lln_pi Z hm hn (show 0 < (driftBase/2) / logScale n by positivity)
  rw [hμ] at h
  simp only [winAvg_self,← div_eq_inv_mul,sub_zero]
  simp only [sub_zero] at h
  refine h.trans_eq (congrArg ENNReal.ofReal ?_)
  rw [div_pow,← mul_div_assoc,div_div_eq_mul_div]
  ring

lemma decoder_gaussian_bound (n m : ℕ) (hm : m ≤ n) (hn : 1 ≤ n) :
    (m:ℝ≥0∞) * ENNReal.ofReal (Real.exp (-((4*logScale n)^2)/2)) ≤
      ENNReal.ofReal (1/(n:ℝ)) := by
  have hn' : 1 ≤ (n:ℝ) := by exact_mod_cast hn
  have hm' : (m:ℝ) ≤ n := by exact_mod_cast hm
  have hs : 1 ≤ logScale n := (Real.le_log_iff_exp_le (by positivity)).2
    (Real.exp_one_lt_three.le.trans (by linarith))
  have he : Real.exp (-((4*logScale n)^2)/2) ≤ 1 / ((n:ℝ)+2)^2 := by
    refine (Real.exp_le_exp.2 (show -((4*logScale n)^2)/2 ≤ -(2*logScale n) by nlinarith)).trans_eq ?_
    rw [Real.exp_neg,two_mul,Real.exp_add,logScale,Real.exp_log (by positivity),sq,one_div]
  rw [← ENNReal.ofReal_natCast,← ENNReal.ofReal_mul (by positivity)]
  apply ENNReal.ofReal_le_ofReal
  refine (mul_le_mul hm' he (Real.exp_pos _).le (by positivity)).trans ?_
  field_simp
  nlinarith

end TensorEngine.BorelFeedback.VarDim
