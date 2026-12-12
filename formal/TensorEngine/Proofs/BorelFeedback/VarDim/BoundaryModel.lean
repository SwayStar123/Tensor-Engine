import TensorEngine.Proofs.BorelFeedback.DyadicCode
import TensorEngine.Proofs.BorelFeedback.BaireSelector
import TensorEngine.Proofs.BorelFeedback.VarDim.Model

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- Boundary C3: the fifth column changes its residual direction as the sample mean crosses 1/2. -/
def program6A (Φ : Row 3 → ℝ) : Program (Fin 2) 3 4 where
  mat k := if k < 2 then 0 else if k = 2 then 2 else 1
  source _ := 0
  target _ := 1
  tr k := decide (k = 1 ∨ k = 2)
  time j := if j = 0 then 2 else 5
  ordered := by
    intro i j h
    by_cases hi : i = 0
    · by_cases hj : j = 0 <;> simp [hi,hj]
    · have hj : j ≠ 0 := fun hj => hi (Fin.le_zero_iff.1 (hj ▸ h))
      simp [hi,hj]
  momentClass j := if j = 0 then 0 else 1
  scalar j :=
    if j = 0 then .moment (fun x => eg x.1 1)
    else if j = 1 then .moment (fun x => independentMoment (eg x.1 3))
    else if j = 2 then .moment (fun x => independentMoment (eg x.1 4))
    else .map (fun t => Φ (fun i => eg t i.val))
  φ k x :=
    if k = 1 then eg x.1 0
    else if h : k = 4 then
      let m := x.2 ⟨0, by simp [h]⟩
      1 + max (1/2-m) 0 * eg x.1 1 + max (m-1/2) 0 * eg x.1 2
    else if h : k = 5 then (1 + x.2 ⟨3, by simp [h]⟩) * eg x.1 1
    else 1

/-- The final column is steered into the fixed null selector set. -/
def test6A (q : ℕ ≃ ℚ) (x : Row 6 × Row 4) : ℝ :=
  if x.1 5 ∈ selectorTarget q then 1 else 0

end TensorEngine.BorelFeedback.VarDim
