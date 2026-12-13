import TensorEngine.Proofs.BorelFeedback.FeedbackInputGrowth
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation
import TensorEngine.Proofs.BorelFeedback.H1Projection
import TensorEngine.Proofs.ZeroPivot.SupportH1
import TensorEngine.Proofs.ZeroPivot.SupportPatch

open Finset Filter MeasureTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)

variable {M L K : ℕ} {P : Program M L} {E : ℕ → Set (Row L)}

lemma measurable_visible (P : Program M L) (k : ℕ) : Measurable (P.visible k) := by
  refine measurable_pi_iff.2 fun j => ?_
  by_cases h : P.time j ≤ k
  · simp only [Program.visible, h, dite_true]
    exact measurable_pi_apply _
  · simp only [Program.visible, h, dite_false]
    exact measurable_const

lemma measurable_inputAt (hs : Standing P K) {a k : ℕ} (ha : a < K) :
    Measurable fun x : Row k × Row L => P.inputAt a x.1 x.2 := by
  by_cases hak : a ≤ k
  · simp only [Program.inputAt, hak, dite_true, Program.input]
    refine (hs.input a ha).comp (((GenX.measurable_restrRow hak).comp measurable_fst).prodMk ?_)
    exact measurable_pi_iff.2 fun j => (measurable_pi_apply _).comp measurable_snd
  · simp only [Program.inputAt, hak, dite_false]
    exact measurable_const

lemma patch_input_of_pos {K : ℕ} {a : ℕ} (hpa : P.pivot a ≠ 0) (u : Row a) (t : Row L) :
    (P.patch K E).input a u t = P.input a u t := by
  rw [patch_input]
  simp [hpa]

lemma patch_inputAt {K : ℕ} (hs : Standing P K) {k a : ℕ} (hk : k < K)
    (ha : a ∈ P.same k) (u : Row k) (t : Row L) : (P.patch K E).inputAt a u t = P.inputAt a u t := by
  have hpos := ((mem_retained_population hs hk).1 ha).2.2
  unfold Program.inputAt
  split_ifs
  · exact patch_input_of_pos hpos.ne' _ _
  · rfl

lemma patch_standing (h : SupportHyp P K E) : Standing (P.patch K E) K := by
  have hs := h.standing
  refine ⟨fun k hk => ?_, fun k hk => ?_, hs.time, fun j => ?_⟩
  · change Measurable fun x : Row k × ({j : Fin L // P.time j ≤ k} → ℝ) =>
      if k < K ∧ P.pivot k = 0 ∧ P.visible k x.2 ∉ E k then
        ∑ a ∈ P.same k, P.coef k a * P.inputAt a x.1 (P.visible k x.2) else P.φ k x
    by_cases hp : P.pivot k = 0
    · simp only [hk, hp, true_and]
      refine Measurable.ite
        ((h.measurable k hk).compl.preimage ((measurable_visible P k).comp measurable_snd)) ?_ (hs.input k hk)
      refine Finset.measurable_sum _ fun a ha => measurable_const.mul
        ((measurable_inputAt hs (((Programs.Measurable.mem_retained_iff.1 ha).1).trans hk)).comp
          (measurable_fst.prodMk ((measurable_visible P k).comp measurable_snd)))
    · rw [show (fun x : Row k × ({j : Fin L // P.time j ≤ k} → ℝ) =>
          if k < K ∧ P.pivot k = 0 ∧ P.visible k x.2 ∉ E k then
            ∑ a ∈ P.same k, P.coef k a * P.inputAt a x.1 (P.visible k x.2) else P.φ k x) = P.φ k from
        funext fun x => if_neg fun hc => hp hc.2.1]
      exact hs.input k hk
  · rw [freeze_patch h.mem]
    exact hs.inputGrowth k hk
  · have hj := hs.scalar j
    rw [pop_patch h.mem]
    revert hj
    dsimp only [Program.patch, Program.withInput]
    rcases P.scalar j with Φ | ψ <;> dsimp only <;> exact id

/-- An earlier input read on a longer row keeps its parameter control. -/
lemma h1_inputAt (h : SupportHyp P K E) {k a : ℕ} (hk : k ≤ K) (hak : a ≤ k) (haK : a < K) :
    H1 (P.pop k).law (P.pop k).θ fun x => P.inputAt a x.1 x.2 := by
  have hF := h.integrands.1 a haK
  have hdist (t : Row L) : ‖clipScalars P a t - (P.pop a).θ‖ ≤ ‖t - (P.pop k).θ‖ := by
    rw [← clipScalars_pop P hak]
    exact norm_clipScalars_sub_le P a t (P.pop k).θ
  have hLift := h1_projection (ν := (P.pop k).law) (GenX.measurable_restrRow hak)
    (fun u => (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun _ => norm_le_pi_norm u _)
    (population_law_restrRow h.standing hak hk) (continuous_clipScalars P a).measurable
    (clipScalars_pop P hak) hdist hF
  convert hLift using 2 with x
  unfold Program.inputAt Program.inputTest
  rw [dif_pos hak, input_clipScalars]

lemma patch_integrands (h : SupportHyp P K E) :
    (P.patch K E).integrands K fun k F => H1 ((P.patch K E).pop k).law ((P.patch K E).pop k).θ F := by
  have hs := h.standing
  refine ⟨fun k hk => ?_, fun j => ?_⟩
  · show H1 ((P.patch K E).pop k).law ((P.patch K E).pop k).θ ((P.patch K E).inputTest k)
    rw [pop_patch h.mem k]
    have hA := h.integrands.1 k hk
    by_cases hp : P.pivot k = 0
    · obtain ⟨r, hr, N, hNm, hN0, hex⟩ := h.exact k hk hp
      have hB : H1 (P.pop k).law (P.pop k).θ fun x => ∑ a ∈ P.same k, P.coef k a * P.inputAt a x.1 x.2 :=
        h1_sum _ _ _ fun a ha => h1_inputAt h hk.le
          ((Programs.Measurable.mem_retained_iff.1 ha).1).le
          (((Programs.Measurable.mem_retained_iff.1 ha).1).trans hk)
      have hg := h1_piecewise (h.measurable k hk) (h.mem k hk) hA hB hNm hN0 fun u hu => by
        have := hex u hu (P.pop k).θ (by simp [hr.le]) (h.mem k hk)
        exact this
      have he : (P.patch K E).inputTest k = fun x => if x.2 ∈ E k then P.inputTest k x else
          ∑ a ∈ P.same k, P.coef k a * P.inputAt a x.1 x.2 := by
        funext x
        change (P.patch K E).input k x.1 x.2 = _
        rw [patch_input_eq (h.causal k hk)]
        by_cases hx : x.2 ∈ E k <;> simp [hk, hp, hx, Program.inputTest]
      rw [he]
      exact hg
    · have he : (P.patch K E).inputTest k = P.inputTest k := by
        funext x
        change (P.patch K E).input k x.1 x.2 = _
        rw [patch_input_eq (h.causal k hk)]
        simp [hp, Program.inputTest]
      rw [he]
      exact hA
  · have hj := h.integrands.2 j
    beta_reduce
    beta_reduce at hj
    rw [pop_patch h.mem]
    revert hj
    dsimp only [Program.patch, Program.withInput]
    rcases P.scalar j with Φ | ψ <;> dsimp only <;> exact id

lemma patch_constantHyp (h : SupportHyp P K E) : ConstantHyp (P.patch K E) K := by
  refine ⟨patch_standing h, patch_integrands h, fun k hk hz => ?_⟩
  rw [pivot_patch h.mem] at hz
  obtain ⟨r, hr, N, hNm, hN0, hex⟩ := h.exact k hk hz
  refine ⟨r, hr, N, ?_, ?_, fun u hu t ht => ?_⟩
  · exact hNm
  · rw [pop_patch h.mem]
    exact hN0
  · rw [pop_patch h.mem] at ht
    rw [same_patch h.mem, coef_patch h.mem, patch_input_eq (h.causal k hk)]
    have hsum : ∑ a ∈ P.same k, P.coef k a * (P.patch K E).inputAt a u t =
        ∑ a ∈ P.same k, P.coef k a * P.inputAt a u t :=
      Finset.sum_congr rfl fun a ha => by rw [patch_inputAt h.standing hk ha]
    rw [hsum]
    by_cases hx : t ∈ E k
    · simp only [hx, not_true, and_false, if_false]
      exact hex u hu t ht hx
    · simp [hk, hz, hx]

end TensorEngine.BorelFeedback
