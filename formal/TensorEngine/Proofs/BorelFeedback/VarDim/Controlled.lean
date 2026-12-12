import TensorEngine.Proofs.BorelFeedback.VarDim.Generalizations
import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledStep

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- Active-window tails in the controlled policy. -/
lemma controlled_window_tails {v : Convention} (h : CtrlHyp P c f unitScales)
    (hone : OneOrientation P K) (hfan : ∀ k < K, P.normalizer v k = P.inputClass k) :
    P.Tails ⊤ v K c f (fun _ => unitScales) (allDraws M) := by
  obtain ⟨b,hb,hi,hf⟩ := h
  exact (show CtrlData P b K from ⟨hb,hi,hone⟩).tails hfan c hf

/-- Controlled forward mode: the population and fluctuation arguments are separate. -/
lemma controlled_window_rate {v : Convention} (h : CtrlHyp P c f unitScales)
    (hone : OneOrientation P K) (hfan : ∀ k < K, P.normalizer v k = P.inputClass k) :
    (∀ k ≤ K, IsGaussian (Measure.map (WithLp.toLp 2) (P.pop unitScales k).law) ∧
      ∀ j : Fin k, ∫ u, u j ∂(P.pop unitScales k).law = 0) ∧
    P.Tails ⊤ v K c f (fun _ => unitScales) (allDraws M) := by
  refine ⟨forward_pop_euclidean_centered P unitScales K ?_, controlled_window_tails P c f h hone hfan⟩
  intro k hk j hj h
  obtain ⟨hm,ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 h
  exact ht (hone j (hj.trans hk) k hk hm)

/-- P446 4.1: unbalanced Convention I is forward-only, with ratio-free centred Gaussian population. -/
theorem vardim_controlled_forward (h : CtrlHyp P c f unitScales) (hf : ∀ k < K, P.tr k = false) :
    (∀ k ≤ K, IsGaussian (Measure.map (WithLp.toLp 2) (P.pop unitScales k).law) ∧
      ∀ j : Fin k, ∫ u, u j ∂(P.pop unitScales k).law = 0) ∧
    P.Tails ⊤ .source K c f (fun _ => unitScales) (allDraws M) ∧
    LatticeAS.{u} P c f .source Set.univ (fun _ => unitScales) := by
  have ⟨hg,ht⟩ := controlled_window_rate P c f (v := .source) h
    (fun a ha b hb _ => (hf a ha).trans (hf b hb).symm)
    (fun j hj => by simp [Program.normalizer, Program.inputClass, hf j hj])
  exact ⟨hg, ht, lattice_as_of_tails.{u} P c f (by simpa only [Filter.principal_univ] using ht)⟩

end TensorEngine.BorelFeedback.VarDim
