/- Growing broadcast heads with fixed head dimension, the same nonlinear MLP and down-projection
   cotangent as CDCBackprop. Exact reshape identities transfer its VarDim master theorem. -/
import TensorEngine.Proofs.Blocks.CDCBackpropForward
import TensorEngine.Proofs.Blocks.StackedMLP

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC.Backprop.Stacked

open Programs

variable (d : ℕ) (hd : 0 < d)

/-- There are m growing heads, each with d output coordinates and the same m-dimensional input. -/
def up (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) : Fin m → Fin d → Fin (m * 1) → ℝ :=
  fun h a i => wblk W 0 (finProdFinEquiv (h, a)) i

/-- The growing head stack consists of independent standard Gaussian entries before fan-in scaling. -/
theorem up_law (m : ℕ) :
    (denseLaw (spec d hd).blocks m).map (fun W (x : Fin m × Fin d × Fin (m * 1)) =>
      up d hd m W x.1 x.2.1 x.2.2) = stdG (Fin m × Fin d × Fin (m * 1)) := by
  apply stdG_map_comp (g := fun x : Fin m × Fin d × Fin (m * 1) =>
    (⟨0, finProdFinEquiv (x.1, x.2.1), x.2.2⟩ : DIdx (spec d hd).blocks m))
  intro a b h
  have hpair := eq_of_heq (Sigma.mk.inj_iff.1 h).2
  have hrow := finProdFinEquiv.injective (Prod.mk.inj hpair).1
  exact Prod.ext (Prod.mk.inj hrow).1 (Prod.ext (Prod.mk.inj hrow).2 (Prod.mk.inj hpair).2)

def forward (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) : Fin (m * 1) → ℝ :=
  Ops.linear (1 / Real.sqrt (m * d : ℕ)) (wblk W 1)
    (flatIn m d (fun h a => Ops.relu
      (StackedMLP.broadcast (1 / Real.sqrt (m * 1 : ℕ)) (up d hd m W) (fun _ => 1) h a)))

/-- Each head receives the columns of the down-projection cotangent belonging to that head. -/
def backward (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) : Fin m → Fin d → ℝ :=
  fun h => Ops.linearT (1 / Real.sqrt (m * d : ℕ))
    (fun i a => wblk W 1 i (finProdFinEquiv (h, a))) (fun _ => 1)

/-- The broadcast projections, ReLU and merged down projection are exactly the CDC forward program. -/
theorem forward_eq_dense (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) :
    forward d hd m W = Backprop.forward d hd m W := by
  unfold forward
  rw [StackedMLP.flatten_broadcast]
  have hW : StackedMLP.flattenWeights (up d hd m W) = wblk W 0 := by
    funext p i
    exact congrArg (fun q : Fin (m * d) => wblk W 0 q i) (finProdFinEquiv.apply_symm_apply p)
  rw [hW]
  rfl

/-- Reshaping the actual headwise cotangent gives exactly the executed dense transpose. -/
theorem backward_eq_dense (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) :
    flatIn m d (backward d hd m W) = Backprop.backward d hd m W := by
  funext p
  obtain ⟨⟨h, a⟩, rfl⟩ := finProdFinEquiv.surjective p
  rw [flatIn_flat le_rfl]
  rfl

theorem executed_forward (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) (j : Fin m) :
    bvars (spec d hd).blocks m W 2 j 1 ⟨0, hd⟩ =
      forward d hd m W (finProdFinEquiv (j, (0 : Fin 1))) := by
  rw [forward_eq_dense]
  exact Backprop.executed_forward d hd m W j

theorem executed_backward (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) (j : Fin m) (a : Fin d) :
    bvars (spec d hd).blocks m W 3 j 2 a = backward d hd m W j a := by
  rw [Backprop.executed_backward]
  rfl

/-- The nonlinear headwise forward program has energy one half by the CDC master theorem. -/
theorem master_forward_executed : CvP (fun m => denseLaw (spec d hd).blocks m)
    (fun m W => Ops.meanSquare (m * 1) (forward d hd m W)) (1 / 2 : ℝ) := by
  simpa only [forward_eq_dense] using Backprop.master_forward_executed d hd

/-- Growing heads, fixed d: the actual headwise backward energy tends to 1/d by the CDC master theorem. -/
theorem master_executed : CvP (fun m => denseLaw (spec d hd).blocks m)
    (fun m W => Ops.meanSquare (m * d) (flatIn m d (backward d hd m W))) (1 / (d : ℝ)) := by
  simpa only [backward_eq_dense] using Backprop.master_executed d hd

theorem master_scaled : CvP (fun m => denseLaw (spec d hd).blocks m)
    (fun m W => (d : ℝ) * Ops.meanSquare (m * d) (flatIn m d (backward d hd m W))) 1 := by
  simpa only [backward_eq_dense] using Backprop.master_scaled d hd

#print axioms forward_eq_dense
#print axioms up_law
#print axioms backward_eq_dense
#print axioms executed_forward
#print axioms executed_backward
#print axioms master_forward_executed
#print axioms master_executed
#print axioms master_scaled

end TensorEngine.Blocks.CDC.Backprop.Stacked
