/- Strong convexity of the output loss does not give a global contraction of the trained MLP. -/
import TensorEngine.Proofs.LongTraining.BalancedExec

noncomputable section

namespace TensorEngine.LongTraining

open Programs.GenX

private lemma balancedStep_square_expands {η w : ℝ} (hw : 2 ≤ w) (hηw : 3 ≤ η * w ^ 2) :
    |w ^ 3 - 1| < |(balancedStep (fun f => f - 1) η w) ^ 3 - 1| := by
  have hw0 : 0 ≤ w := by linarith
  have hw2 : 4 ≤ w ^ 2 := by nlinarith
  have hw3 : 4 * w ≤ w ^ 3 := by nlinarith [mul_nonneg hw0 (sub_nonneg.mpr hw2)]
  have hprod := mul_le_mul_of_nonneg_right hηw (show 0 ≤ w ^ 3 - 1 by linarith)
  have hs : balancedStep (fun f => f - 1) η w < -w := by
    unfold balancedStep
    nlinarith [hprod]
  have hc := pow_lt_pow_left₀ (show w < -balancedStep (fun f => f - 1) η w by linarith) hw0
    (show (3 : ℕ) ≠ 0 by decide)
  have hneg : (-balancedStep (fun f => f - 1) η w) ^ 3 =
      -((balancedStep (fun f => f - 1) η w) ^ 3) := by ring
  rw [hneg] at hc
  have hc' : (balancedStep (fun f => f - 1) η w) ^ 3 < -(w ^ 3) := by
    linarith
  rw [abs_of_nonneg (show 0 ≤ w ^ 3 - 1 by linarith),
    abs_of_nonpos (show (balancedStep (fun f => f - 1) η w) ^ 3 - 1 ≤ 0 by linarith)]
  linarith

/-- At every positive learning rate and width, a genuine executed linear MLP with
    squared loss expands its error in one step. The separate contraction result uses a
    bounded invariant region; strong convexity in the output alone is insufficient. -/
theorem squared_loss_no_global_contraction {n : ℕ} (hn : 0 < n) {η : ℝ} (hη : 0 < η) (T : ℕ) :
    ∃ w : ℝ, 2 ≤ w ∧
      |netOut id (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) 0).2.1
          (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) 0).1
          (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) 0).2.2 ![1, 0] - 1| <
      |netOut id (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) 1).2.1
          (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) 1).1
          (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) 1).2.2 ![1, 0] - 1| := by
  let w := max 2 (3 / η)
  have hw : 2 ≤ w := le_max_left _ _
  have heta : 3 ≤ η * w := by
    have := (div_le_iff₀ hη).mp (le_max_right 2 (3 / η))
    nlinarith
  have hηw : 3 ≤ η * w ^ 2 := by
    have hw2 : w ≤ w ^ 2 := by nlinarith
    exact heta.trans (mul_le_mul_of_nonneg_left hw2 hη.le)
  refine ⟨w, hw, ?_⟩
  simp only [tState_balanced_out hn, balancedOrbit]
  exact balancedStep_square_expands hw hηw

#print axioms squared_loss_no_global_contraction

end TensorEngine.LongTraining
