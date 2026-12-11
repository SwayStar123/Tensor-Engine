import Mathlib.Analysis.SpecialFunctions.SmoothTransition
import Mathlib.Basic.Real.Sign
import TensorEngine.Proofs.RankFree.Continuity

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Counterexample 3.2: a threshold moving to infinity as the feedback mean approaches zero. -/
def movingGate (u m : ℝ) : ℝ :=
  if m = 0 then 0 else Real.smoothTransition (u - √(Real.log (Real.exp 1 + 1 / m ^ 2)))

/-- Counterexample 3.2 with an optional fourth multiplication by an independent matrix. -/
def spikeProgram (extra : Bool) (γ : ℝ) : Program 2 (if extra then 4 else 3) 1 where
  mat := fun k => if k = 3 then 1 else 0
  tr := fun k => k == 2
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := by
    intro l hl
    cases extra <;> decide
  φ := fun k (u, θ) => if k = 0 then 1 else if k = 1 then movingGate (eg u 0) (eg θ 0)
    else if k = 2 then Real.sign (eg u 1) * |eg u 1| ^ γ else (eg u 2) ^ 2
  scalar := fun _ => .inl fun (u, _) => eg u 0

lemma spike_linear_hypotheses {γ : ℝ} (hγ : 0 < γ) (hγ' : γ < 1) :
    (spikeProgram false γ).gateCont (fun _ => 1) ∧ (spikeProgram false γ).scalarCont (fun _ => 2) := by
  sorry

lemma spike_diverges {p γ : ℝ} (hp : 2 < p) (hγ : 0 < γ) (hγp : γ < (p - 2) / p) :
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
      (avg fun i => |(spikeProgram false γ).rows 3 n W i 2| ^ p) ≤ B} := by
  sorry

lemma extra_bounded_test_fails :
    Conv Rate.ProbRate (fun n W => avg fun i =>
      Real.exp (-((spikeProgram true (1 / 4)).rows 4 n W i 3) ^ 2)) 0 ∧
    (∫ u, Real.exp (-(u 3) ^ 2) ∂(spikeProgram true (1 / 4)).law 4) = 1 := by
  sorry

end TensorEngine.Programs.RankFree
