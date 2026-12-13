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

lemma avg_eq_inv_sum {n : ℕ} (f : Fin n → ℝ) : avg f = (n : ℝ)⁻¹ * ∑ i, f i :=
  Programs.Measurable.winAvg_self f

/-- The fourth power of the earlier-coordinate norm. -/
def normFour (S : Finset ℕ) {K : ℕ} (u : Row K) : ℝ := (∑ a ∈ S, eg u a ^ 2) ^ 2

lemma measurable_normFour (S : Finset ℕ) (K : ℕ) : Measurable (normFour S (K := K)) :=
  (Finset.measurable_sum _ fun a _ => (measurable_eg' K a).pow_const 2).pow_const 2

lemma polyBounded_normFour (S : Finset ℕ) {K : ℕ} : PolyBounded (normFour S (K := K)) := by
  refine ⟨(S.card : ℝ) ^ 2, 4, fun u => ?_⟩
  unfold normFour
  rw [abs_of_nonneg (sq_nonneg _)]
  have h1 : ∑ a ∈ S, eg u a ^ 2 ≤ S.card * (1 + ‖u‖) ^ 2 := by
    calc ∑ a ∈ S, eg u a ^ 2 ≤ ∑ _a ∈ S, (1 + ‖u‖) ^ 2 := Finset.sum_le_sum fun a _ => by
          rw [← sq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) ((abs_eg_le_norm' u a).trans (by linarith)) 2
      _ = S.card * (1 + ‖u‖) ^ 2 := by simp
  calc (∑ a ∈ S, eg u a ^ 2) ^ 2 ≤ (S.card * (1 + ‖u‖) ^ 2) ^ 2 :=
        pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => sq_nonneg _) h1 2
    _ = (S.card : ℝ) ^ 2 * (1 + ‖u‖) ^ 4 := by ring

lemma measurable_eg_mul (K a b : ℕ) : Measurable fun u : Row K => eg u a * eg u b :=
  (measurable_eg' K a).mul (measurable_eg' K b)

lemma polyBounded_eg_mul {K : ℕ} (a b : ℕ) : PolyBounded fun u : Row K => eg u a * eg u b :=
  ⟨1, 2, fun u => by
    rw [abs_mul, one_mul, sq]
    exact mul_le_mul ((abs_eg_le_norm' u a).trans (by linarith)) ((abs_eg_le_norm' u b).trans (by linarith))
      (abs_nonneg _) (by positivity)⟩

end TensorEngine.BorelFeedback
