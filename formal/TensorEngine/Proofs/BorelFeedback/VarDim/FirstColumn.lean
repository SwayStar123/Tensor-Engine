import TensorEngine.Proofs.BorelFeedback.VarDim.Model
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

/-- The initial column is standard normal; the cross multiplier is unused at step zero. -/
lemma first_unit_integral {M L : ℕ} (P : Program (Fin 2) M L) (p : Scales)
    (hu : ∀ u, P.freeze p 0 u = 1) (hp : p.σ 0 = 1)
    {g : Row 1 → ℝ} (hg : Measurable g) :
    (∫ u, g u ∂(P.pop p 1).law) = ∫ z, g (fun _ => z) ∂ProbabilityTheory.gaussianReal 0 1 := by
  let f := fun k (_ : Row k) => (1 : ℝ)
  have hl : (P.pop p 1).law =
      limLaw P.mat P.tr p.σ f 1 1 := by
    rw [pop_law_of_frozen P p f (fun j hj => by
      have : j = 0 := by omega
      subst j
      exact funext fun u => (hu u).symm)]
    simp only [limLaw]
    congr 1
  rw [hl]
  exact integral_limLaw_one (fun _ => measurable_const) (by simp [hp]) hg

end TensorEngine.BorelFeedback.VarDim
