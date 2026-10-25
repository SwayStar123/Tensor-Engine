/- Tail regularity of the shipped activations (ReLU, SiLU, exact GELU) used by the Adam every-step movement theorem:
   φ continuous, φ(z)/z → 1 and φ' → 1 at +∞, φ' continuous on (0, ∞), φ strictly increasing on (0, ∞). It verifies
   the engine's assumption that Adam hidden-layer features keep moving at every step (feature learning) for these
   activations, with the forward/derivative pairs `adamU` is run with (`Ops.relu`/`reluVjp 1`, `Ops.silu`/`siluVjp 1`,
   `Ops.gelu`/`geluD`). -/
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import TensorEngine.Proofs.Gelu.Pointwise
import TensorEngine.Proofs.ActLower.Compose

open Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

/-- The tail hypotheses on an activation φ with derivative φ'. -/
structure TailAct (φ φ' : ℝ → ℝ) : Prop where
  cont : Continuous φ
  ratio : Tendsto (fun z => φ z / z) atTop (𝓝 1)
  deriv : Tendsto φ' atTop (𝓝 1)
  derivCont : ContinuousOn φ' (Set.Ioi 0)
  mono : StrictMonoOn φ (Set.Ioi 0)

/-- `z e^{-z²/2} → 0` at +∞. -/
lemma tendsto_mul_exp_neg_sq_div_two : Tendsto (fun z : ℝ => z * Real.exp (-z ^ 2 / 2)) atTop (𝓝 0) := by
  have h := by simpa using Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 1
  refine squeeze_zero' ?_ ?_ h
  · filter_upwards [eventually_ge_atTop (0 : ℝ)] with z hz
    positivity
  filter_upwards [eventually_ge_atTop (2 : ℝ)] with z hz
  exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by nlinarith)) (by linarith)

/-- ReLU with its shipped derivative. -/
theorem tailAct_relu : TailAct Ops.relu (Ops.reluVjp 1) := by
  have hfun : (Ops.relu : ℝ → ℝ) = fun x => max x 0 := funext Ops.relu_real
  have hD : ∀ᶠ z : ℝ in atTop, Ops.reluVjp 1 z = 1 := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with z hz
    simp [Ops.reluVjp, hz]
  refine ⟨by rw [hfun]; fun_prop, ?_, tendsto_const_nhds.congr' (hD.mono fun z h => h.symm), ?_, ?_⟩
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with z hz
    rw [Ops.relu_real, max_eq_left hz.le, div_self hz.ne']
  · refine (continuousOn_const (c := (1 : ℝ))).congr fun z hz => ?_
    simp [Ops.reluVjp, Set.mem_Ioi.1 hz]
  · intro a ha b hb hab
    simp only [Ops.relu_real, max_eq_left (Set.mem_Ioi.1 ha).le, max_eq_left (Set.mem_Ioi.1 hb).le]
    exact hab

/-- SiLU with its shipped derivative. -/
theorem tailAct_silu : TailAct Ops.silu (Ops.siluVjp 1) := by
  have hfun : (Ops.silu : ℝ → ℝ) = fun x => x * Real.sigmoid x := funext Ops.silu_real
  have hD : Ops.siluVjp 1 = fun z => Real.sigmoid z * (1 + z * (1 - Real.sigmoid z)) :=
    funext ActLower.siluVjp_one
  refine ⟨by rw [hfun]; exact continuous_id.mul continuous_sigmoid, ?_, ?_, ?_, ?_⟩
  · refine Real.tendsto_sigmoid_atTop.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with z hz
    rw [Ops.silu_real, mul_div_cancel_left₀ _ hz.ne']
  · have h1 : Tendsto (fun z : ℝ => z * (1 - Real.sigmoid z)) atTop (𝓝 0) := by
      have h := by simpa using
        (Real.tendsto_sigmoid_atTop.mul (by simpa using Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 1))
      refine h.congr fun z => ?_
      rw [← Real.sigmoid_neg, ← Real.sigmoid_mul_rexp_neg]
      ring
    rw [hD]
    simpa using Real.tendsto_sigmoid_atTop.mul (tendsto_const_nhds.add h1)
  · rw [hD]
    exact (continuous_sigmoid.mul (continuous_const.add (continuous_id.mul
      (continuous_const.sub continuous_sigmoid)))).continuousOn
  · intro a ha b hb hab
    simp only [hfun]
    exact mul_lt_mul'' hab (Real.sigmoid_lt hab) (Set.mem_Ioi.1 ha).le (Real.sigmoid_pos a).le

/-- Exact GELU with its derivative `geluD`. -/
theorem tailAct_gelu : TailAct Ops.gelu Gelu.geluD := by
  have hfun : (Ops.gelu : ℝ → ℝ) = fun x => x * Ops.normCdf x := funext Gelu.gelu_eq
  refine ⟨Gelu.continuous_gelu, ?_, ?_, Gelu.continuous_geluD.continuousOn, ?_⟩
  · refine Gelu.tendsto_normCdf_atTop.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with z hz
    rw [Gelu.gelu_eq, mul_div_cancel_left₀ _ hz.ne']
  · have h1 : Tendsto (fun z : ℝ => z * Ops.normPdf z) atTop (𝓝 0) := by
      have h := (tendsto_mul_exp_neg_sq_div_two.const_mul (Real.sqrt (2 * Real.pi))⁻¹)
      rw [mul_zero] at h
      refine h.congr fun z => ?_
      simp only [Ops.normPdf]
      ring
    have h := Gelu.tendsto_normCdf_atTop.add h1
    rw [add_zero] at h
    exact h
  · intro a ha b hb hab
    simp only [hfun]
    exact mul_lt_mul'' hab (Gelu.strictMono_normCdf hab) (Set.mem_Ioi.1 ha).le (Gelu.normCdf_pos a).le

end TensorEngine.Programs.Training
