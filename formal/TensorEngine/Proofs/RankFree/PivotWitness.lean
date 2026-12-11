import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.SpikeWitness
import TensorEngine.Proofs.RankFree.LocalPL

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- T2-H replaces the moving gate by one that vanishes on the limiting diagonal. -/
def diagonalWitness : Program 1 4 1 where
  mat := fun _ => 0
  tr := fun k => k == 3
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) =>
    if k = 0 then 1
    else if k = 1 then 1 + eg θ 0
    else if k = 2 then if eg u 1 = eg u 0 then 0 else movingGate (eg u 0) (eg θ 0)
    else Real.sign (eg u 2) * |eg u 2| ^ (1 / 4 : ℝ)
  scalar := fun _ => .inl fun (u, _) => eg u 0

/-- T2-H refutes a full-row a.e. identity, not a reduced-space identity. -/
lemma diagonal_witness :
    diagonalWitness.Mixed Set.univ ∧ diagonalWitness.exactInput 1 ∧
      diagonalWitness.pivot 2 = 0 ∧
      (∀ᵐ u ∂diagonalWitness.law 2, ∀ θ, diagonalWitness.φ 2 (u, θ) = 0) ∧
      ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 1 n {W |
        mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3) ≤ B} := by
  sorry

/-- T2-A combines a Lipschitz inexact pivot with a bounded polynomial-threshold gate. -/
def thresholdWitness : Program 2 4 1 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun k => k == 3
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) =>
    if k < 2 then 1
    else if k = 2 then 1 + max (|eg θ 0| - |eg u 1|) 0
    else if 0 < eg u 2 - eg u 1 + (eg u 1) ^ 7 then 1 else 0
  scalar := fun _ => .inl fun (u, _) => eg u 0

lemma threshold_witness :
    thresholdWitness.gateCont (fun _ => 0) ∧ thresholdWitness.scalarCont (fun _ => 1) ∧
      thresholdWitness.pivot 2 = 0 ∧
      LocalPL 0 (thresholdWitness.φ 2) (fun l => thresholdWitness.star 2 l) ∧
      (∀ᵐ u ∂thresholdWitness.law 3, eg u 2 - eg u 1 + (eg u 1) ^ 7 ≠ 0) ∧
      ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
        mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} := by
  sorry

end TensorEngine.Programs.RankFree
