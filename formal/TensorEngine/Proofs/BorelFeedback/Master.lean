import TensorEngine.Proofs.BorelFeedback.Counterexamples
import TensorEngine.Proofs.BorelFeedback.RankUpgrades
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareInstance

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Exact reduced reconstruction gives all-order concentration and almost-sure convergence. -/
theorem borel_feedback_master (h : HybridHyp P K ∅ c) {F : Row K × Row L → ℝ} (hFm : Measurable F)
    (hF : H1 (P.reducedLaw K) (P.pop K).θ (P.comp c F)) :
    TestRate P (fun _ => Set.univ) F ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P F :=
  VarDim.square_exact_from_active P h F hFm hF

/-- Frozen coefficients allow every parameter-free polynomially bounded Borel test. -/
theorem borel_feedback_constant (h : ConstantHyp P K) :
    (∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F →
      TestRate P (fun _ => Set.univ) F ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P F) ∧
    ∀ g : Row K → ℝ, Measurable g → PolyBounded g →
      TestRate P (fun _ => Set.univ) (fun x => g x.1) ∧
      ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P (fun x => g x.1) :=
  ⟨fun F hf => VarDim.square_constant_from_active P h F hf,
    fun g hg hp => VarDim.square_constant_from_active P h _ (h1_parameterFree hg hp _ _)⟩

/-- Constant exactness is strictly stronger than reduced exactness, which oscillation need not imply. -/
theorem borel_feedback_relation :
    (ConstantHyp P K → HybridHyp P K ∅ (fun j _ => P.coef j)) ∧
    (∀ c, HybridHyp P K ∅ c → ∀ k ≤ K, ∀ F : Row k × Row L → ℝ, P.osc F →
      H1 (P.reducedLaw k) (P.pop k).θ (P.comp c F)) ∧
    (∃ (Q : Program 1 1) (c : Coefficients 1), HybridHyp Q 2 ∅ c ∧ ¬ ConstantHyp Q 2) ∧
    (∃ Q : Program 1 4, Standing Q 3 ∧ Q.integrands 3 (fun _ F => Q.osc F) ∧
      Q.pivot 1 = 0 ∧ ∀ c : Coefficients 4, ¬ Q.exact ∅ c 1) :=
  ⟨constant_hyp_to_hyp, fun _ h _ hk _ => exact_osc_comp h hk, oscillation_relation_witnesses⟩

/-- Deviation bounds on intersections with the cumulative prefix rank event, which can be null. -/
theorem borel_feedback_prefix_rank (h : Standing P K) (hi : P.integrands K (fun _ F => P.osc F))
    {F : Row K × Row L → ℝ} (hmF : Measurable F) (hF : P.osc F) :
    TestRate P (fun _ => P.rankEvent) F ∧ ScalarRate (k := K) P (fun _ => P.rankEvent) ∧
      RankUpgrades.{u} P F :=
  VarDim.square_restricted_from_active P h hi F hmF hF

/-- Hybrid concentration when live zero-pivot identities hold for every dead-coordinate vector. -/
theorem borel_feedback_hybrid {dead : Set ℕ} (h : HybridHyp P K dead c)
    {F : Row K × Row L → ℝ} (hFm : Measurable F) (hF : P.deadOsc dead c F) :
    TestRate P (fun _ => Set.univ) F ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P F :=
  VarDim.square_hybrid_from_active P h F hFm hF

end TensorEngine.BorelFeedback
