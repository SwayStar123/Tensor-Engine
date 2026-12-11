import TensorEngine.Proofs.BorelFeedback.VarDim.WindowStep
import TensorEngine.Proofs.BorelFeedback.VarDim.Schedules

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable {P : Program C M L} {ρ : C → ℝ} {c : C} {f : Row K × Row L → ℝ}

/-- Convention-I cross and Gram limits are homogeneous in the ratios. -/
lemma balanced_active_limits (hρ : ∀ b, 0 < ρ b) :
    ActiveLimits P .source (P.balanced ρ) (ratioFilter C (normalise ρ)) K := by
  sorry

/-- With no dead coordinates, the oscillation formulation is exactly H1-comp. -/
lemma comp_to_hybrid {p : Scales} (h : ExactHyp P p K c f) : HybridHyp P p K c f := by
  sorry

/-- P449 6.1: local VarDim repaired hybrid feedback and the ratio-schedule modes. -/
theorem vardim_hybrid_local (hρ : ∀ b, 0 < ρ b) (h : HybridHyp P (P.balanced ρ) K c f) :
    LocalTails P ρ c f (allDraws M) ∧ RatioConclusions.{u} P .source c f ρ (allDraws M) := by
  obtain ⟨dead, b, he, hi, hf⟩ := h
  have ht : LocalTails P ρ c f (allDraws M) :=
    active_master (q := .hybrid dead b) (⟨he, hi⟩ : Valid P (P.balanced ρ) (.hybrid dead b) K)
      (balanced_active_limits hρ) c hf
  exact ⟨ht, ratio_conclusions_of_local.{u} P c f hρ (allDraws M) ht⟩

/-- P446 3.1: exact-composed feedback at one positive ratio, including arbitrary ratio schedules. -/
theorem vardim_feedback_local (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f) :
    LocalTails P ρ c f (allDraws M) ∧ RatioConclusions.{u} P .source c f ρ (allDraws M) :=
  vardim_hybrid_local hρ (comp_to_hybrid h)

/-- P449 6.3: keep the event fixed at the reference ratio and use the global-in-zero-row polynomial bound. -/
theorem vardim_rank_local (hρ : ∀ b, 0 < ρ b) (h : RestrictedHyp P (P.balanced ρ) K)
    (hf : P.zeroOsc (P.balanced ρ) (P.classTest c f)) :
    LocalTails P ρ c f (fun n => P.rankEvent (P.balanced ρ) .source n K) ∧
      RatioConclusions.{u} P .source c f ρ (fun n => P.rankEvent (P.balanced ρ) .source n K) := by
  have ht := active_master (q := .restricted) h (balanced_active_limits hρ) c hf
  exact ⟨ht, ratio_conclusions_of_local.{u} P c f hρ _ ht⟩

end TensorEngine.BorelFeedback.VarDim
