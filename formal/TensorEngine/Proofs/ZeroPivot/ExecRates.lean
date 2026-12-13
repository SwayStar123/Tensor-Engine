import TensorEngine.Proofs.ZeroPivot.ExecNecessity
import TensorEngine.Proofs.ZeroPivot.ExecSufficiency

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)
open TensorEngine.Rate (FastRate)

variable {M L K : ℕ} {P : Program M L}

/-- Indicator of a row violating the limit regression of its earlier coordinates. -/
def violation (P : Program M L) (k : ℕ) (u : Row K) : ℝ :=
  if eg u k ≠ P.regressed k u then 1 else 0

lemma measurable_regressed (P : Program M L) (k K : ℕ) : Measurable (P.regressed k (d := K)) :=
  Finset.measurable_sum _ fun a _ => (measurable_eg' K a).const_mul _

lemma measurable_violation (P : Program M L) (k K : ℕ) : Measurable (violation P k (K := K)) :=
  Measurable.ite (measurableSet_eq_fun (measurable_eg' K k) (measurable_regressed P k K)).compl
    measurable_const measurable_const

lemma polyBounded_violation (P : Program M L) (k : ℕ) : PolyBounded (violation P k (K := K)) :=
  ⟨1, 0, fun u => by unfold violation; split_ifs <;> simp⟩

/-- At a zero pivot the population row obeys the limit regression almost surely. -/
lemma center_violation (h : Standing P K) {k : ℕ} (hk : k < K) (hz : P.pivot k = 0) :
    ∫ u, violation P k u ∂(P.pop K).law = 0 := by
  refine integral_eq_zero_of_ae ?_
  filter_upwards [population_row_frozen_ae h K le_rfl] with u hu
  have h1 : eg u k = P.regressed k u := by
    rw [eg_of_lt u ⟨k, hk⟩]
    exact (congrArg (fun w : Row K => w ⟨k, hk⟩) hu).symm.trans (frozenEmbed_coord h hk hz u)
  simp [violation, h1]

end TensorEngine.BorelFeedback
