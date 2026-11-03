/- A fixed Gaussian matrix preserves uniform mean-square equicontinuity. -/
import TensorEngine.Proofs.LearningRateTransfer.Equicontinuity
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory Filter Topology Finset Set

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.Stab

/-- Both the forward and transposed normalized Gaussian matrix uses preserve the
same compact equicontinuity notion. No independence of the input is required. -/
theorem MsEquicont.matrix {M : ℕ} {I : Set ℝ}
    {F : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ}
    (hF : MsEquicont I F) (w : Fin M) (b : Bool) :
    MsEquicont I (fun n Ws η =>
      if b then Ops.linearT (1 / Real.sqrt n) (blk Ws w) (F n Ws η)
      else Ops.linear (1 / Real.sqrt n) (blk Ws w) (F n Ws η)) := by
  intro ε hε
  obtain ⟨δ, hδ, hmod⟩ := hF (ε / 64) (by positivity)
  refine ⟨δ, hδ, ?_⟩
  apply tendsto_measure_zero_of_subset (hA := opNormBoundC_eight M w) (hB := hmod)
  rintro n Ws ⟨η, hη, ζ, hζ, hdist, hbad⟩
  by_cases hW : OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8
  · right
    refine ⟨η, hη, ζ, hζ, hdist, ?_⟩
    have hb := ms_op_sub_le b (blk Ws w) (F n Ws η) (F n Ws ζ) hW
    norm_num only [show (8 : ℝ) ^ 2 = 64 by norm_num] at hb
    change _ ≤ 64 * ms (fun i => F n Ws η i - F n Ws ζ i) at hb
    dsimp only at hbad
    linarith
  · exact Or.inl hW

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.MsEquicont.matrix
