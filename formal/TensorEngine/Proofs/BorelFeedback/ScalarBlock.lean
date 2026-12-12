import TensorEngine.Proofs.BorelFeedback.Population
import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.Measurable.Design

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

private lemma event_zero (q : StagePolicy L) (P : Program M L) (n : ℕ) :
    (q.event P : Set (Fin n → Row 0)) = Set.univ := by
  cases q with
  | restricted => ext G; simp [StagePolicy.event, Program.rankEvent]
  | hybrid dead c => rfl

private lemma reducedLaw_zero (P : Program M L) :
    P.reducedLaw 0 = Measure.dirac (pick (P.pos 0) Fin.elim0) := by
  unfold Program.reducedLaw
  rw [Program.pop, Measure.map_dirac' (measurable_pick _)]

/-- The test-independent support and reconstruction before the first Gaussian column. -/
lemma empty_support (h : q.Valid P K) : ∃ s : RowSupport P q 0, q.Reconstruction P 0 s := by
  let s : RowSupport P q 0 :=
    ⟨fun _ => Set.univ, fun _ => MeasurableSet.univ,
      fun n => by rw [event_zero]; simp,
      Rate.FastRate.mono (fun n _ => by simp) Rate.FastRate.zero,
      fun n B hB h0 i => by
        rw [reducedLaw_zero, Measure.dirac_apply' _ hB, Set.indicator_apply_eq_zero] at h0
        have hB0 : pick (P.pos 0) Fin.elim0 ∉ B := fun h => one_ne_zero (h0 h)
        have hrow (E : Fin n → Row 0) : P.resampled E i = Fin.elim0 := Subsingleton.elim _ _
        simp [hrow, hB0]⟩
  refine ⟨s, ?_⟩
  cases q with
  | restricted =>
      refine ⟨fun _ _ => P.surrogate Set.univ 0, fun _ => measurable_const,
        fun _ _ _ _ => Subsingleton.elim _ _, fun ε hε => ?_⟩
      exact Rate.FastRate.mono (fun n _ => by simp [hε.not_ge]) Rate.FastRate.zero
  | hybrid dead c =>
      refine ⟨fun n E hE => ⟨fun i => Subsingleton.elim _ _, fun j hj => (Nat.not_lt_zero j hj).elim⟩,
        fun r hr ε hε => ?_⟩
      have hc : Fintype.card ↑(P.deadAt dead 0) = 0 := by
        have hz : P.deadAt dead 0 = ∅ := Finset.eq_empty_of_forall_notMem (fun i _ => Fin.elim0 i)
        simp [hz]
      letI : Subsingleton (Row (Fintype.card ↑(P.deadAt dead 0))) := by rw [hc]; infer_instance
      apply Rate.FastRate.mono _ Rate.FastRate.zero
      intro n hn
      have hzero (E : Fin n → Row 0) (i : Fin n) :
          pick (P.deadAt dead 0) (P.resampled E i) -
            P.surrogate dead 0 (pick (P.pos 0) (P.resampled E i)) = 0 := Subsingleton.elim _ _
      have hp : 2 * r ≠ 0 := by omega
      have he : {E : Fin n → Row 0 | ε ≤ avg (fun i =>
          ‖pick (P.deadAt dead 0) (P.resampled E i) -
            P.surrogate dead 0 (pick (P.pos 0) (P.resampled E i))‖ ^ (2 * r))} = ∅ := by
        ext E
        simp [hzero, zero_pow hp, Programs.Measurable.winAvg_const (by omega : 0 < n) le_rfl, hε.not_ge]
      simp [he]

/-- The law of an empty row equals its constant empirical test on positive widths. -/
lemma empty_reduced_rates (h : q.Valid P K) : q.ReducedRates P 0 := by
  intro g hm hg ε hε
  apply Rate.FastRate.mono _ Rate.FastRate.zero
  intro n hn
  have hv : ∀ E : Fin n → Row 0, ∀ i, P.resampled E i = Fin.elim0 :=
    fun _ _ => Subsingleton.elim _ _
  have he : {E : Fin n → Row 0 | ε ≤
      |avg (fun i => g (pick (P.pos 0) (P.resampled E i))) - ∫ u, g u ∂(P.reducedLaw 0)|} = ∅ := by
    ext E
    simp [hv, reducedLaw_zero, Programs.Measurable.winAvg_const (by omega : 0 < n) le_rfl, hε.not_ge]
  simp [he]

/-- Before the first column every scalar instruction evaluates deterministically. -/
lemma initial_scalar_rate (h : q.Valid P K) : q.ResampledScalars P 0 := by
  intro ε hε
  apply Rate.FastRate.mono _ Rate.FastRate.zero
  intro n hn
  have he (G : Fin n → Row 0) : P.evalScalars G = (P.pop 0).θ := by
    simp only [Program.evalScalars, Program.pop, Program.popScalars]
    congr 1
    funext t j
    by_cases hj : P.time j = 0
    · rw [dif_pos (hj.le), dif_pos hj]
      congr 1
      cases P.scalar j with
      | map Φ => rfl
      | moment ψ =>
          have hrow (i : Fin n) : G i = Fin.elim0 := Subsingleton.elim _ _
          simp only [hrow, Programs.Measurable.winAvg_const (by omega : 0 < n) le_rfl]
          rw [integral_dirac]
    · rw [dif_neg (by omega), dif_neg hj]
  simp [he, hε.not_ge]

/-- One scalar prefix at stage k, measured on the stage-k rank event. -/
def ScalarPrefixRate (P : Program M L) (q : StagePolicy L) (k j : ℕ) : Prop :=
  ∀ i : Fin L, i.val < j → ∀ ε > 0, resRate (k := k) fun _ =>
    P.resampled ⁻¹' (q.event P) ∩
      {E | ε ≤ |P.evalScalars (P.resampled E) i - (P.pop k).θ i|}

/-- Finite scalar coordinate rate equals the norm rate. -/
lemma scalar_norm_rate (h : ScalarPrefixRate P q (k+1) L) :
    q.ResampledScalars P (k+1) := by
  intro ε hε
  let B (i : Fin L) (n : ℕ) : Set (Fin n → Row (k+1)) :=
    P.resampled ⁻¹' q.event P ∩
      {E | ε ≤ |P.evalScalars (P.resampled E) i - (P.pop (k+1)).θ i|}
  have hB (i : Fin L) : resRate (B i) := h i i.isLt ε hε
  refine Rate.FastRate.mono (b := fun n => ∑ i : Fin L, Limits.weightLaw n (k+1) (B i n)) ?_
    (Rate.FastRate.finset_sum Finset.univ fun i _ => hB i)
  intro n _
  refine (measure_mono (t := ⋃ i, B i n) ?_).trans (measure_iUnion_fintype_le (Limits.weightLaw n (k+1)) _)
  intro E hE
  apply Set.mem_iUnion.2
  by_contra hn
  have hdev : ε ≤ ‖P.evalScalars (P.resampled E) - (P.pop (k+1)).θ‖ := hE.2
  exact (not_lt_of_ge hdev) ((pi_norm_lt_iff hε).2 fun i =>
    lt_of_not_ge fun hi => hn ⟨i, hE.1, by simpa [Real.norm_eq_abs, Pi.sub_apply] using hi⟩)

end TensorEngine.BorelFeedback
