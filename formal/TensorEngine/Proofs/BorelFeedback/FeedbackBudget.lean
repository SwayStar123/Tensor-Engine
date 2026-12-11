-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.FeedbackInputGrowth
import TensorEngine.Proofs.BorelFeedback.FiniteLocalGrowth
import TensorEngine.Proofs.BorelFeedback.HybridBudget
import TensorEngine.Proofs.BorelFeedback.RestrictedBudget
import TensorEngine.Proofs.BorelFeedback.ProgramResampling
import TensorEngine.Proofs.BorelFeedback.PopulationRetained
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k n : ℕ} {P : Program M L} {q : StagePolicy L}

/-- The restricted policy budgets the full row; the hybrid policy only needs genuine and dead coordinates. -/
def prefixBudget (q : StagePolicy L) (P : Program M L) (E : Fin n → Row k) (i : Fin n) : ℝ :=
  match q with
  | .restricted => 1+‖P.resampled E i‖
  | .hybrid dead _ => 1+‖pick (P.pos k) (P.resampled E i)‖+‖pick (P.deadAt dead k) (P.resampled E i)‖

lemma one_le_prefixBudget (E : Fin n → Row k) (i : Fin n) : 1 ≤ prefixBudget q P E i := by
  cases q with
  | restricted => exact le_add_of_nonneg_right (norm_nonneg _)
  | hybrid dead c => exact (le_add_of_nonneg_right (norm_nonneg _)).trans (le_add_of_nonneg_right (norm_nonneg _))

lemma measurable_prefixBudget (h : Standing P K) (hk : k ≤ K) (i : Fin n) :
    Measurable (fun E : Fin n → Row k => prefixBudget q P E i) := by
  have hm := (measurable_pi_apply i).comp (measurable_resampled_before h n k hk)
  cases q with
  | restricted => exact measurable_const.add hm.norm
  | hybrid dead c =>
    exact (measurable_const.add ((measurable_pick _).comp hm).norm).add
      (((measurable_pick _).comp hm).norm)

lemma norm_pick_le_prefixBudget (E : Fin n → Row k) (i : Fin n) :
    ‖pick (P.pos k) (P.resampled E i)‖ ≤ prefixBudget q P E i := by
  cases q with
  | restricted =>
    exact (norm_pick_le_reduced _ _).trans (le_add_of_nonneg_left (by norm_num))
  | hybrid dead c =>
    unfold prefixBudget
    linarith [norm_nonneg (pick (P.deadAt dead k) (P.resampled E i))]

lemma retained_output_le_prefixBudget (h : Standing P K) (hk : k < K)
    (E : Fin n → Row k) (i : Fin n) (j : ℕ) (hj : j ∈ P.same k) :
    |GenX.colOf (P.resampled E) j i| ≤ prefixBudget q P E i := by
  obtain ⟨hjk,_,hp⟩ := (mem_retained_population h hk).1 hj
  let a : Fin k := ⟨j,hjk⟩
  have ha : a ∈ P.pos k := Finset.mem_filter.2 ⟨Finset.mem_univ _,hp⟩
  have he : GenX.colOf (P.resampled E) j i =
      picked (P.pos k) (pick (P.pos k) (P.resampled E i)) j := by
    simpa only [GenX.colOf,dite_eq_left hjk] using (picked_pick_of_mem _ _ a ha).symm
  rw [he, ← Real.norm_eq_abs]
  exact (norm_picked_le_reduced _ _ _).trans (norm_pick_le_prefixBudget E i)

lemma prefixBudget_rate (hs : q.Invariant P k) (r : ℕ) :
    ∃ C : ℝ, resRate (k := k) (fun n => (P.resampled ⁻¹' q.event P) ∩ {E |
      C ≤ avg (fun i => (prefixBudget q P E i)^r)}) := by
  cases q with
  | restricted =>
    simpa only [StagePolicy.event,prefixBudget] using restricted_budget_rate hs r
  | hybrid dead c =>
    simpa only [StagePolicy.event,prefixBudget,Set.preimage_univ,Set.univ_inter]
      using hybrid_budget_rate hs r

/-- All past inputs share a polynomial bound on the corresponding row budget close to the scalar center. -/
lemma prefixBudget_controls_inputs (h : q.Valid P K) (hk : k < K) {s : RowSupport P q k}
    (hr : q.Reconstruction P k s) :
    ∃ δ > 0, ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ, ∀ n (E : Fin n → Row k), E ∈ s.good n →
      ‖P.evalScalars (P.resampled E) - (P.pop k).θ‖ ≤ δ →
      ∀ a ≤ k, ∀ i : Fin n, |GenX.xin P.X (P.resampled E) a i| ≤ C*(prefixBudget q P E i)^p := by
  let Ω := Σ n : ℕ, {E : Fin n → Row k // E ∈ s.good n} × Fin n
  let f (a : ℕ) (x : Ω) := GenX.xin P.X (P.resampled x.2.1.val) a x.2.2
  let d (x : Ω) := ‖P.evalScalars (P.resampled x.2.1.val)-(P.pop k).θ‖
  let W (x : Ω) := prefixBudget q P x.2.1.val x.2.2
  have hW (x : Ω) : 1 ≤ W x := one_le_prefixBudget x.2.1.val x.2.2
  have hLocal (a : ℕ) (ha : a ∈ Finset.range (k+1)) :
      ∃ r > 0, ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ, ∀ x, d x ≤ r → |f a x| ≤ C*(W x)^p := by
    have ha' := Nat.le_of_lt_succ (Finset.mem_range.1 ha)
    cases q with
    | restricted =>
      obtain ⟨r,hr,C,hC,p,hbound⟩ := restricted_inputAt_growth h.2 hk a ha'
      refine ⟨r,hr,C,hC,p,fun x hx => ?_⟩
      simpa only [f, W, prefixBudget, xin_eq_inputAt] using hbound _ _ hx
    | hybrid dead c =>
      obtain ⟨r,hr₀,C,hC,p,hbound⟩ := hybrid_inputAt_growth h hk a ha'
      refine ⟨r,hr₀,C,hC,p,fun x hx => ?_⟩
      have he := (hr.1 x.1 x.2.1.val x.2.1.property).1 x.2.2
      simpa only [f, W, prefixBudget, xin_eq_inputAt] using hbound _ _ he hx
  obtain ⟨r,h₀,C,hC,p,hF⟩ := uniform_local_poly (Finset.range (k+1)) f d W hW hLocal
  refine ⟨r,h₀,C,hC,p,fun n E hE hclose a ha i => ?_⟩
  exact hF a (Finset.mem_range.2 (Nat.lt_succ_of_le ha)) ⟨n,⟨E,hE⟩,i⟩ hclose

end TensorEngine.BorelFeedback
