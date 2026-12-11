-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.FiniteSpanBorel
import TensorEngine.Proofs.BorelFeedback.ProgramMeasurability
import TensorEngine.Proofs.BorelFeedback.Pivots

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K n k : ℕ} {P : Program M L}

/-- The input read at any executed instruction is Borel on all longer prefixes. -/
lemma measurable_xin_before (h : Standing P K) (a : ℕ) (ha : a < K) :
    Measurable fun G : Fin n → Row k => GenX.xin P.X G a := by
  unfold GenX.xin
  split_ifs
  · refine (measurable_feedback_input h n a ha).comp ?_
    exact measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ =>
      (measurable_pi_apply _).comp (measurable_pi_apply i)
  · exact measurable_const

lemma inSpan_iff_spanSum {G : Fin n → Row k} {j : ℕ} :
    P.inSpan G j ↔
      GenX.xin P.X G j ∈ LinearMap.range (spanSum fun a : ↑(P.same j) => GenX.xin P.X G a.val) := by
  classical
  constructor
  · rintro ⟨b, hb⟩
    refine ⟨fun a => b a.val, ?_⟩
    change (∑ a : ↑(P.same j), b a.val • GenX.xin P.X G a.val) = _
    rw [Finset.sum_coe_sort (P.same j) (fun a => b a • GenX.xin P.X G a)]
    exact hb.symm
  · rintro ⟨c, hc⟩
    refine ⟨fun a => if ha : a ∈ P.same j then c ⟨a,ha⟩ else 0, hc.symm.trans ?_⟩
    change (∑ a : ↑(P.same j), c a • GenX.xin P.X G a.val) =
      ∑ a ∈ P.same j, (if ha : a ∈ P.same j then c ⟨a,ha⟩ else 0) • GenX.xin P.X G a
    rw [← Finset.sum_coe_sort (P.same j) (fun a =>
      (if ha : a ∈ P.same j then c ⟨a,ha⟩ else 0) • GenX.xin P.X G a)]
    apply Finset.sum_congr rfl
    intro a _
    simp [a.property]

lemma measurableSet_inSpan_before (h : Standing P K) (j : ℕ) (hj : j < K) :
    MeasurableSet {G : Fin n → Row k | P.inSpan G j} := by
  simp_rw [inSpan_iff_spanSum]
  apply measurableSet_mem_spanSum_range
  · intro a
    have ha := (TensorEngine.Programs.Measurable.mem_retained_iff.1 a.property).1
    exact measurable_xin_before h a.val (ha.trans hj)
  · exact measurable_xin_before h j hj

/-- The complete prefix-rank event is a finite intersection of Borel span events. -/
lemma measurableSet_rankEvent_before (h : Standing P K) (n k : ℕ) (hk : k ≤ K) :
    MeasurableSet (P.rankEvent : Set (Fin n → Row k)) := by
  have he : (P.rankEvent : Set (Fin n → Row k)) =
      ⋂ j : Fin k, {G | P.pivot j.val = 0 → P.inSpan G j.val} := by
    ext G
    constructor
    · intro hG
      exact Set.mem_iInter.2 (fun j => hG j.val j.isLt)
    · intro hG j hj
      exact Set.mem_iInter.1 hG ⟨j,hj⟩
  rw [he]
  refine MeasurableSet.iInter fun j => ?_
  by_cases hz : P.pivot j.val = 0
  · simpa only [hz, true_implies] using
      (measurableSet_inSpan_before (n := n) (k := k) h j.val (j.isLt.trans_le hk))
  · simp [hz]

end TensorEngine.BorelFeedback
