-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.BorelFeedback.ProgramResampling
import TensorEngine.Proofs.BorelFeedback.RankEventMeasurability

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- Intersecting finitely many Borel seed tolerances costs a finite sum of their rates. -/
lemma exists_seed_cutoff (h : Standing P K) (hk : k ≤ K) (hs : SeedRates P q k)
    {ι : Type*} (J : Finset ι) (F : ι → Row k × Row L → ℝ)
    (hF : ∀ j ∈ J, Measurable (F j) ∧ F j ∈ SeedTest P k) (δ : ℝ) (hδ : 0 < δ) :
    ∃ S : ∀ n, Set (Fin n → Row k),
      (∀ n, MeasurableSet (S n) ∧ S n ⊆ P.resampled ⁻¹' q.event P) ∧
      resRate (k := k) (fun n => (P.resampled ⁻¹' q.event P) \ S n) ∧
      ∀ n E, E ∈ S n → ∀ j ∈ J, |P.stat (F j) (P.resampled E)-P.center (F j)| < δ := by
  let Q (n : ℕ) : Set (Fin n → Row k) := P.resampled ⁻¹' q.event P
  let B (j : ι) (n : ℕ) := Q n ∩ {E | δ ≤ |P.stat (F j) (P.resampled E)-P.center (F j)|}
  let S (n : ℕ) := Q n \ (⋃ j ∈ J, B j n)
  have hQ (n : ℕ) : MeasurableSet (Q n) := by
    refine MeasurableSet.preimage ?_ (measurable_resampled_before h n k hk)
    cases q with
    | restricted => exact measurableSet_rankEvent_before h n k hk
    | hybrid dead c => exact MeasurableSet.univ
  have hB (n : ℕ) (j : ι) (hj : j ∈ J) : MeasurableSet (B j n) := by
    have hr := measurable_resampled_before h n k hk
    have hm : Measurable (fun E : Fin n → Row k => P.stat (F j) (P.resampled E)) :=
      Programs.Measurable.measurable_winAvg n fun i => (hF j hj).1.comp
        (((measurable_pi_apply i).comp hr).prodMk ((measurable_evalScalars h n k).comp hr))
    exact (hQ n).inter (measurableSet_le measurable_const (hm.sub_const _).abs)
  refine ⟨S,fun n => ⟨(hQ n).diff (MeasurableSet.biUnion (Finset.countable_toSet J) (hB n)),
    Set.diff_subset⟩,?_,?_⟩
  · apply Rate.FastRate.mono _ (Rate.FastRate.finset_sum J (fun j hj => hs (F j) (hF j hj).2 δ hδ))
    intro n _
    refine (measure_mono (t := ⋃ j ∈ J, B j n) (fun E hE => ?_)).trans
      (measure_biUnion_finset_le _ _)
    exact not_not.1 fun hn => hE.2 ⟨hE.1,hn⟩
  · intro n E hE j hj
    exact lt_of_not_ge fun h => hE.2 (Set.mem_iUnion₂.2 ⟨j,hj,hE.1,h⟩)

end TensorEngine.BorelFeedback
