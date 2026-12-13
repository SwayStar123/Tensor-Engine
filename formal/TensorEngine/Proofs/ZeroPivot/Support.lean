import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.ZeroPivot.SupportConstant
import TensorEngine.Proofs.ZeroPivot.SupportTransfer

open Finset Filter MeasureTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)
open TensorEngine.Rate (FastRate rateClosed_fastRate)

universe u

variable {M L K : ℕ} {P : Program M L} {E : ℕ → Set (Row L)}

/-- The patched and original executions coincide while the executed scalars stay in the sets `E k`. -/
lemma run_patch (h : SupportHyp P K E) {n : ℕ} (W : Idx M n → ℝ)
    (hW : ∀ k < K, P.pivot k = 0 → P.evalScalars (P.run n k W) ∈ E k) :
    (P.patch K E).run n K W = P.run n K W := by
  refine run_withInput (P := P) W fun j hj => funext fun i => ?_
  change (P.patch K E).input j (P.run n j W i) ((P.patch K E).evalScalars (P.run n j W)) =
    P.input j (P.run n j W i) (P.evalScalars (P.run n j W))
  rw [show (P.patch K E).evalScalars (P.run n j W) = P.evalScalars (P.run n j W) from
    evalScalars_withInput _, patch_input_eq (h.causal j hj)]
  by_cases hp : P.pivot j = 0
  · simp [hW j hj hp]
  · simp [hp]

lemma runsAgreeFast_patch (h : SupportHyp P K E) : RunsAgreeFast P (P.patch K E) K := by
  let S := (range K).filter fun k => P.pivot k = 0
  refine FastRate.mono (b := fun n => ∑ k ∈ S, matsLaw M n (P.run n k ⁻¹' {G | P.evalScalars G ∉ E k}))
    (fun n _ => ?_) (rateClosed_fastRate.finset_sum S fun k hk => ?_)
  · calc matsLaw M n {W | (P.patch K E).run n K W ≠ P.run n K W}
        ≤ matsLaw M n (⋃ k ∈ S, P.run n k ⁻¹' {G | P.evalScalars G ∉ E k}) := by
          refine measure_mono fun W hW => ?_
          by_contra hall
          simp only [Set.mem_iUnion, Set.mem_preimage, Set.mem_setOf_eq, not_exists, not_not] at hall
          exact hW (run_patch h W fun k hk hp => hall k (mem_filter.2 ⟨mem_range.2 hk, hp⟩))
      _ ≤ _ := measure_biUnion_finset_le _ _
  · exact h.rate k (mem_range.1 (mem_filter.1 hk).1) (mem_filter.1 hk).2

/-- Constant-coefficient concentration with exactness required only on a set of scalar vectors the
executed scalars leave at a fast rate. -/
theorem borel_feedback_support (h : SupportHyp P K E) :
    (∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F →
      TestRate P (fun _ => Set.univ) F ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P F) ∧
    ∀ g : Row K → ℝ, Measurable g → PolyBounded g →
      TestRate P (fun _ => Set.univ) (fun x => g x.1) ∧
      ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P (fun x => g x.1) := by
  have hc := borel_feedback_constant.{u} (patch_constantHyp h)
  have hpop := pop_patch h.mem K
  have hd := runsAgreeFast_patch h
  have key (F : Row K × Row L → ℝ) :
      (TestRate (P.patch K E) (fun _ => Set.univ) F ∧ ScalarRate (k := K) (P.patch K E) (fun _ => Set.univ) ∧
        ASLimit.{u} (P.patch K E) F) →
      TestRate P (fun _ => Set.univ) F ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P F :=
    fun h' => ⟨testRate_of_withInput hd hpop _ F h'.1, scalarRate_of_withInput hd hpop _ h'.2.1,
      asLimit_of_withInput.{u} hd hpop F h'.2.2⟩
  refine ⟨fun F hF => key F (hc.1 F ?_), fun g hg hp => key _ (hc.2 g hg hp)⟩
  rw [hpop]
  exact hF

/-- Constant exactness is the case of every scalar vector. -/
lemma supportHyp_of_constant (h : ConstantHyp P K) : SupportHyp P K fun _ => Set.univ where
  standing := h.standing
  integrands := h.integrands
  exact k hk hz := by
    obtain ⟨r, hr, N, hN, hN0, hex⟩ := h.exact k hk hz
    exact ⟨r, hr, N, hN, hN0, fun u hu t ht _ => hex u hu t ht⟩
  measurable _ _ := MeasurableSet.univ
  causal _ _ _ _ _ := Iff.rfl
  mem _ _ := Set.mem_univ _
  rate k _ _ := by
    simp only [Program.badRate, Set.mem_univ, not_true, Set.setOf_false, Set.preimage_empty, measure_empty]
    exact rateClosed_fastRate.zero

end TensorEngine.BorelFeedback
