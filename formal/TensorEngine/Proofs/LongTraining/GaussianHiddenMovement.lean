/- The actual hidden activations move at order one in width in the positive-target
   Gaussian linear MLP. This measures the simultaneous update of both hidden weights. -/
import TensorEngine.Proofs.LongTraining.GaussianLongTraining

open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.LongTraining.GaussianLinear
open Programs.Stab

def hiddenIncrement {n : ℕ} (y η : ℝ) (s : State n) : Fin n → ℝ :=
  fun i => mv (step y η s).A (step y η s).u i - mv s.A s.u i

lemma hidden_shift {n : ℕ} (c : ℝ) (s : State n) :
    mv (shift c s).A (shift c s).u = fun i =>
      mv s.A s.u i + c * mv s.A (mv (tr s.A) s.v) i +
        c * (ms s.u + c * out s) * s.v i := by
  have h : avgDot s.u (mv (tr s.A) s.v) = out s := by
    rw [avgDot_comm, ← avgDot_mv]
    rfl
  simp only [shift, mv_mat_add, mv_mat_smul, mv_add, mv_smul, mv_outer,
    avgDot_self, h]
  funext i
  ring

lemma hiddenIncrement_projection {n : ℕ} (y η : ℝ) (s : State n) :
    let c := -η * (out s - y)
    avgDot s.v (hiddenIncrement y η s) =
      c * ms (mv (tr s.A) s.v) + c * (ms s.u + c * out s) * ms s.v := by
  intro c
  have h : hiddenIncrement y η s = fun i =>
      c * mv s.A (mv (tr s.A) s.v) i + c * (ms s.u + c * out s) * s.v i := by
    unfold hiddenIncrement step
    rw [hidden_shift]
    funext i
    dsimp [c]
    ring
  rw [h, avgDot_add_right, avgDot_smul_right, avgDot_smul_right, avgDot_self,
    avgDot_mv, avgDot_self]

/-- A deterministic lower bound on the actual hidden-feature change. No
    alignment or rank-one condition is imposed on the initial matrix. -/
theorem hiddenIncrement_rms_lower {n : ℕ} {s : State n} {y η : ℝ}
    (hη : 0 < η) (hη' : η ≤ 1) (hy : 0 < y) (hy' : y ≤ 1 / 4)
    (hu : 9 / 16 ≤ ms s.u) (hv : 9 / 16 ≤ ms s.v)
    (hf : |out s| ≤ y / 2) :
    3 * η * y / 16 ≤ rms (hiddenIncrement y η s) := by
  let c := -η * (out s - y)
  have hf' := abs_le.mp hf
  have hc : η * y / 2 ≤ c := by dsimp [c]; nlinarith
  have hc' : c ≤ 3 * η * y / 2 := by dsimp [c]; nlinarith
  have hc0 : 0 ≤ c := by nlinarith [mul_pos hη hy]
  have hcf : -(1 / 16 : ℝ) ≤ c * out s := by
    have hcy : c * (y / 2) ≤ 3 * η * y ^ 2 / 4 := by nlinarith
    have hy2 : y ^ 2 ≤ 1 / 16 := by nlinarith
    have heta : η * y ^ 2 ≤ y ^ 2 := mul_le_of_le_one_left (sq_nonneg y) hη'
    have hmul := mul_le_mul_of_nonneg_left hf'.1 hc0
    nlinarith
  have hu' : 1 / 2 ≤ ms s.u + c * out s := by linarith
  have hv0 := rms_nonneg s.v
  have hvsq := rms_sq s.v
  have hv' : 3 / 4 ≤ rms s.v := by nlinarith
  have hp := hiddenIncrement_projection y η s
  change avgDot s.v (hiddenIncrement y η s) =
    c * ms (mv (tr s.A) s.v) + c * (ms s.u + c * out s) * ms s.v at hp
  have hprod : c * (ms s.u + c * out s) * ms s.v ≤
      avgDot s.v (hiddenIncrement y η s) := by
    rw [hp]
    exact le_add_of_nonneg_left (mul_nonneg hc0 (ms_nonneg _))
  have hcs := (le_abs_self (avgDot s.v (hiddenIncrement y η s))).trans
    (avgDot_bound s.v (hiddenIncrement y η s))
  have hcancel : c * (ms s.u + c * out s) * rms s.v ≤ rms (hiddenIncrement y η s) := by
    apply (mul_le_mul_iff_left₀ (show 0 < rms s.v by linarith)).mp
    rw [← hvsq] at hprod
    nlinarith only [hprod, hcs]
  have hl1 := mul_le_mul_of_nonneg_left hu' hc0
  have hl2 := mul_le_mul_of_nonneg_right hl1 hv0
  have hl3 := mul_le_mul_of_nonneg_left hv' (show 0 ≤ c * (1 / 2) by positivity)
  nlinarith

end TensorEngine.LongTraining.GaussianLinear

namespace TensorEngine.LongTraining
open Programs Programs.GenX Programs.Stab GaussianLinear

/-- The second hidden preactivation after one simultaneous SGD step minus its
    initial value, using the repository's executed network operations. -/
def gaussianHiddenIncrement (η y : ℝ) {n : ℕ} (θ : GaussianNetwork n) : Fin n → ℝ :=
  let θ' := sgdRun id (fun _ => 1) (fun f => f - y) η θ 1
  fun i => netH2 id θ'.2.1 θ'.1 ![1, 0] i - netH2 id θ.2.1 θ.1 ![1, 0] i

lemma gaussianHiddenIncrement_eq {n : ℕ} (hn : 0 < n) (θ : GaussianNetwork n) (η y : ℝ) :
    gaussianHiddenIncrement η y θ = hiddenIncrement y η (ofNetwork θ) := by
  unfold gaussianHiddenIncrement hiddenIncrement
  rw [← ofNetwork_step hn θ y η]
  simp only [mv_ofNetwork, sgdRun]

/-- On the same Gaussian initialization event, the actual hidden activation
    changes by at least a fixed positive RMS amount independent of width. -/
theorem gaussianHiddenIncrement_rms_lower {n : ℕ} (hn : 0 < n)
    {θ : GaussianNetwork n} {η y : ℝ} (hη : 0 < η) (hη' : η ≤ 1)
    (hy : 0 < y) (hy' : y ≤ 1 / 4) (h : GaussianLinearInit (y / 2) θ) :
    3 * η * y / 16 ≤ rms (gaussianHiddenIncrement η y θ) := by
  rw [gaussianHiddenIncrement_eq hn]
  apply hiddenIncrement_rms_lower hη hη' hy hy' h.1 h.2.2.1
  rw [out_ofNetwork]
  exact h.2.2.2.2.2

/-- For fixed positive target and learning rate in the stated range, actual
    hidden-feature movement remains positive with probability tending to one. -/
theorem gaussianHiddenIncrement_nonvanishing {η y : ℝ}
    (hη : 0 < η) (hη' : η ≤ 1) (hy : 0 < y) (hy' : y ≤ 1 / 4) :
    Tendsto (fun n => netLawD 2 n {θ |
      rms (gaussianHiddenIncrement η y θ) ≤ η * y / 8}) atTop (𝓝 0) := by
  have hG := gaussianLinearInit_high_probability (δ := y / 2) (by positivity : 0 < y / 2)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hG
    (Filter.Eventually.of_forall fun _ => zero_le)
  filter_upwards [eventually_gt_atTop 0] with n hn
  apply measure_mono
  intro θ hθ hinit
  change rms (gaussianHiddenIncrement η y θ) ≤ η * y / 8 at hθ
  have h := gaussianHiddenIncrement_rms_lower hn hη hη' hy hy' hinit
  have hp : 0 < η * y := mul_pos hη hy
  nlinarith

#print axioms gaussianHiddenIncrement_rms_lower
#print axioms gaussianHiddenIncrement_nonvanishing

end TensorEngine.LongTraining
