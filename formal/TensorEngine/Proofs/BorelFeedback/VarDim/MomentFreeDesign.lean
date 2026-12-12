import TensorEngine.Proofs.BorelFeedback.VarDim.WindowClassBudget

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}
variable (c : C)

/-- Convert a program with no scalars to the existing moment-free VarDim execution. -/
def Program.toMomentFreeSpec (P₀ : Program C M 0) : Spec C where
  M := M
  source := P₀.source
  target := P₀.target
  mat := P₀.mat
  tr := P₀.tr
  σ := 1
  φ k _ u := P₀.gate k u 0
  ψ _ _ _ := 0
  momentClass _ := Classical.choice ‹Nonempty C›

lemma momentFree_rowGate (P₀ : Program C M 0) {j : ℕ} (hj : j < K) (u : Row j) :
    rowGate P₀.toMomentFreeSpec K j u = P₀.gate j u 0 := by
  unfold rowGate Spec.rowInput
  simp only [hj, if_true, Program.toMomentFreeSpec, Pi.one_apply, one_mul, Fin.isLt, dite_true]
  change P₀.gate j (P₀.mask (P₀.inputClass j) u) 0 = P₀.gate j u 0
  unfold Program.gate
  rw [mask_idempotent]

/-- The existing window design sees exactly the masked frozen gates. -/
lemma moment_free_design_hyps (P₀ : Program C M 0)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) :
    MeasProgram P₀.toMomentFreeSpec K ∧ ∀ k, PolyBounded (rowGate P₀.toMomentFreeSpec K k) := by
  refine ⟨⟨fun _ _ _ _ _ => rfl, fun k hk => ?_⟩, ?_⟩
  · simpa only [Program.toMomentFreeSpec, Pi.one_apply, one_mul] using hm k hk
  · intro k
    by_cases hk : k < K
    · rw [show rowGate P₀.toMomentFreeSpec K k = (fun u => P₀.gate k u 0) from
        funext (momentFree_rowGate P₀ hk)]
      exact hg k hk
    · have he : rowGate P₀.toMomentFreeSpec K k = fun _ => 0 := by
        funext u
        simp [rowGate,hk]
      rw [he]
      exact PolyBounded.const 0

end TensorEngine.BorelFeedback.VarDim
