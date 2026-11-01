/- The first executed hidden-matrix update has a nonvanishing operator norm
   at Gaussian initialization, with a target and learning rate fixed in width. -/
import TensorEngine.Proofs.LongTraining.GaussianLinearExec

open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.LongTraining
open Programs Programs.GenX Programs.Stab GaussianLinear

/-- The change in the normalized hidden matrix under the actual first SGD step. -/
def gaussianMatrixIncrement (η y : ℝ) {n : ℕ} (θ : GaussianNetwork n) : Fin n → Fin n → ℝ :=
  fun i j => (netStepW id (fun _ => 1) (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0] i j
    - θ.2.1 i j) / Real.sqrt n

lemma gaussianMatrixIncrement_eq {n : ℕ} (hn : 0 < n) (θ : GaussianNetwork n) (η y : ℝ) :
    gaussianMatrixIncrement η y θ = fun i j =>
      -η * (out (ofNetwork θ) - y) * outer (ofNetwork θ).v (ofNetwork θ).u i j := by
  have h := congrArg (fun s : State n => s.A) (ofNetwork_step hn θ y η)
  funext i j
  have hij := congrFun (congrFun h i) j
  dsimp [ofNetwork, step, shift] at hij
  dsimp [gaussianMatrixIncrement, ofNetwork]
  rw [sub_div]
  linarith

lemma gaussianMatrixIncrement_action {n : ℕ} (hn : 0 < n) (θ : GaussianNetwork n)
    {η : ℝ} (hη : 0 ≤ η) (y : ℝ) :
    rms (GaussianLinear.mv (gaussianMatrixIncrement η y θ) (ofNetwork θ).u) =
      η * |out (ofNetwork θ) - y| * ms (ofNetwork θ).u * rms (ofNetwork θ).v := by
  rw [gaussianMatrixIncrement_eq hn, mv_mat_smul, mv_outer, avgDot_self]
  rw [rms_smul, rms_smul, abs_mul, abs_neg, abs_of_nonneg hη, abs_of_nonneg (ms_nonneg _)]
  ring

/-- Every operator-norm upper bound on the first matrix update is at least a
    positive constant independent of width on this Gaussian initialization event. -/
theorem gaussianMatrixIncrement_norm_lower {n : ℕ} (hn : 0 < n)
    {θ : GaussianNetwork n} {η y C : ℝ} (hη : 0 < η) (_hy : 0 < y)
    (h : GaussianLinearInit (y / 2) θ) (hC : 0 ≤ C)
    (hbound : OpNormLe (gaussianMatrixIncrement η y θ) C) :
    9 * η * y / 32 ≤ C := by
  have hu0 := rms_nonneg (ofNetwork θ).u
  have hv0 := rms_nonneg (ofNetwork θ).v
  have husq := rms_sq (ofNetwork θ).u
  have hvsq := rms_sq (ofNetwork θ).v
  have hu : 3 / 4 ≤ rms (ofNetwork θ).u := by
    have hm := h.1
    change 9 / 16 ≤ ms (ofNetwork θ).u at hm
    nlinarith
  have hv : 3 / 4 ≤ rms (ofNetwork θ).v := by
    have hm := h.2.2.1
    change 9 / 16 ≤ ms (ofNetwork θ).v at hm
    nlinarith
  have hr : y / 2 ≤ |out (ofNetwork θ) - y| := by
    have hf := h.2.2.2.2.2
    rw [← out_ofNetwork] at hf
    have ha := le_abs_self (out (ofNetwork θ))
    have hb := neg_le_abs (out (ofNetwork θ) - y)
    linarith
  have hmv := rms_mv_le hC hbound (ofNetwork θ).u
  rw [gaussianMatrixIncrement_action hn θ hη.le y] at hmv
  have hcancel : η * |out (ofNetwork θ) - y| * rms (ofNetwork θ).u * rms (ofNetwork θ).v ≤ C := by
    apply (mul_le_mul_iff_left₀ (show 0 < rms (ofNetwork θ).u by linarith)).mp
    rw [← husq] at hmv
    nlinarith only [hmv]
  have huv : (9 / 16 : ℝ) ≤ rms (ofNetwork θ).u * rms (ofNetwork θ).v := by
    nlinarith
  have hr0 := abs_nonneg (out (ofNetwork θ) - y)
  have h1 := mul_le_mul_of_nonneg_left huv (mul_nonneg hη.le hr0)
  have h2 := mul_le_mul_of_nonneg_left hr (show 0 ≤ η * (9 / 16) by positivity)
  nlinarith

/-- With probability tending to one, the first executed hidden-matrix update
    has operator norm greater than ηy/4. Thus its size does not vanish with width. -/
theorem gaussianMatrixIncrement_nonvanishing {η y : ℝ} (hη : 0 < η) (hy : 0 < y) :
    Tendsto (fun n => netLawD 2 n {θ | OpNormLe (gaussianMatrixIncrement η y θ) (η * y / 4)})
      atTop (𝓝 0) := by
  have hG := gaussianLinearInit_high_probability (δ := y / 2) (by positivity : 0 < y / 2)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hG
    (Filter.Eventually.of_forall fun _ => zero_le)
  filter_upwards [eventually_gt_atTop 0] with n hn
  apply measure_mono
  intro θ hθ hinit
  have h := gaussianMatrixIncrement_norm_lower hn hη hy hinit (by positivity) hθ
  have hp : 0 < η * y := mul_pos hη hy
  nlinarith

#print axioms gaussianMatrixIncrement_norm_lower
#print axioms gaussianMatrixIncrement_nonvanishing

end TensorEngine.LongTraining
