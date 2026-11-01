/- A rectangular CDC program with random empirical mean-square feedback into its final input. -/
import TensorEngine.Proofs.Blocks.CDCMasterFrozen
import TensorEngine.Proofs.Blocks.SingleUse

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC.MomentWitness

open Programs Programs.GenX

/-- Three distinct matrices; the last input reads the empirical square of the first output.
    The first hidden vector supplies the empirical moment, the second supplies the final input;
    both have dimension 2m and the final output has dimension m. -/
def spec : CDC.Spec Bool 2 where
  M := 3
  size c := if c then 2 else 1
  source w := decide (w = 2)
  target w := decide (w ≠ 2)
  mat k := if k = 0 then 0 else if k = 1 then 1 else 2
  tr _ := false
  σ _ := 1
  φ k μ u := if k < 2 then 1 else if k = 2 then (1 + rd μ 1) * rd u 1 else 0
  ψ k _ u := if k = 1 then (rd u 0) ^ 2 else 0
  momentClass _ := true
  hD := by decide
  size_pos c := by cases c <;> decide
  size_le c := by cases c <;> decide

lemma jointPL_phi : JointPL spec.φ := by
  intro k
  by_cases h2 : k = 2
  · subst k
    have hp : PLx (fun v : Fin 4 → ℝ => (1 + v 1) * v 3) :=
      ((PLx.const 1).add (PLx.coord 1)).mul (PLx.coord 3)
    simpa [PLx, spec, rd] using hp
  · by_cases hk : k < 2
    · simpa only [spec, if_pos hk, PLx] using (PLx.const 1 : PLx (fun _ : Fin (k + k) → ℝ => (1 : ℝ)))
    · simpa only [spec, if_neg hk, if_neg h2, PLx] using (PLx.const 0 : PLx (fun _ : Fin (k + k) → ℝ => (0 : ℝ)))

lemma jointPL_psi : JointPL spec.ψ := by
  intro k
  by_cases hk : k = 1
  · subst k
    have hp : PLx (fun v : Fin 2 → ℝ => v 1 ^ 2) := by
      simpa only [pow_two] using (PLx.coord (1 : Fin 2)).mul (PLx.coord 1)
    simpa [PLx, spec, rd] using hp
  · simpa only [spec, if_neg hk, PLx] using (PLx.const 0 : PLx (fun _ : Fin (k + k) → ℝ => (0 : ℝ)))

lemma regular : BlockPL spec.blocks := blockPL_of_jointPL jointPL_phi jointPL_psi

/-- The original input genuinely depends on its moment argument. -/
theorem not_momentFree : ¬ MomentFree spec.φ := by
  intro h
  have he := h 2 (fun _ => 0) (fun _ => 1) (fun _ => 1)
  norm_num [spec, rd] at he

lemma singleUse : SingleUse spec.blocks 3 := by
  constructor
  · intro w w' a a' b b' h
    have h1 := finProdFinEquiv.injective h
    have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
    exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩
  · intro k k' hkk hk'
    have hk : k < 3 := hkk.trans hk'
    interval_cases k <;> interval_cases k' <;> norm_num [spec] at *
    all_goals decide

/-- Original rank stability follows from independent single-use matrices, with no MomentFree premise. -/
theorem rankStable : RankStableG (eMat spec.blocks) (eTr spec.blocks) (eσ spec.blocks)
    (eφ spec.blocks) (eψ spec.blocks) (3 * (2 * 2)) :=
  singleUse_rankStable singleUse

#print axioms not_momentFree
#print axioms rankStable

end TensorEngine.Blocks.CDC.MomentWitness
