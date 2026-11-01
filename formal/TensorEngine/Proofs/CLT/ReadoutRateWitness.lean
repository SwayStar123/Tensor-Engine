import TensorEngine.Proofs.CLT.ReadoutRate
import TensorEngine.Proofs.Rates.Hom

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.CLT

open Limits Rates Programs

/-- The two-matrix linear MLP has a useful Gaussian readout bound at every positive width. -/
theorem linear_mlp_readout_test_bound {n : ℕ} (hn : 0 < n)
    (H : ℝ → ℝ) {B L : ℝ} (hB : ∀ z, |H z| ≤ B)
    (hH : ∀ x y, |H x - H y| ≤ L * |x - y|) :
    ((∫ p : Space 1 n 1 × (Fin n → ℝ),
      H (Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2)
        (pre 1 n 1 id (fun _ => 1) 0 p.1) 0) ∂((law 1 n 1).prod (stdPi n))) -
      gaussAvg H 1) ^ 2 ≤ 2 * L ^ 2 / n := by
  have hm : Measurable (pre 1 n 1 id (fun _ => 1) 0) := by
    change Measurable (post 1 n 1 id (fun _ => 1) 1)
    exact measurable_post 1 n 1 measurable_id (fun _ => 1) 1
  have hmse : ∫⁻ ω, ENNReal.ofReal
      (((∑ i : Fin n, pre 1 n 1 id (fun _ => 1) 0 ω i ^ 2) / n - (1 : NNReal)) ^ 2)
        ∂law 1 n 1 ≤ ENNReal.ofReal (2 / (n : ℝ)) := by
    simpa [Ops.meanSquare_eq, kernel] using first_layer_rate 1 (fun _ => 1) 1 id n hn
  have h := gaussian_readout_test_bound (law 1 n 1) (pre 1 n 1 id (fun _ => 1) 0) hm
    1 (by norm_num) H hB hH (C := 2 / (n : ℝ)) (by positivity) hmse
  have heq : ∀ p : Space 1 n 1 × (Fin n → ℝ),
      Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2)
        (pre 1 n 1 id (fun _ => 1) 0 p.1) 0 =
      readout (pre 1 n 1 id (fun _ => 1) 0 p.1) p.2 := by
    intro p
    simp only [Ops.linear_apply, readout, div_eq_mul_inv, one_mul]
  simp_rw [heq]
  refine h.trans_eq ?_
  norm_num
  ring

#print axioms linear_mlp_readout_test_bound

end TensorEngine.CLT
