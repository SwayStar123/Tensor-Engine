-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.Measurable.ACStep

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- Earlier inputs read the same columns after dropping the last output. -/
lemma xin_init_eq {n : ℕ} (G : Fin n → Row (k+1)) (a : ℕ) (ha : a ≤ k) :
    GenX.xin P.X (initCol G) a = GenX.xin P.X G a := by
  rw [GenX.xin, GenX.xin, dif_pos ha, dif_pos (ha.trans (Nat.le_succ k))]
  rfl

/-- Rank constraints at preceding zero-pivot uses are retained under prefix projection. -/
lemma rank_event_init {n : ℕ} {G : Fin n → Row (k+1)} (hG : G ∈ P.rankEvent) :
    initCol G ∈ P.rankEvent := by
  intro j hj hz
  obtain ⟨c, hc⟩ := hG j (hj.trans (Nat.lt_succ_self k)) hz
  refine ⟨c, ?_⟩
  rw [xin_init_eq G j hj.le, hc]
  apply Finset.sum_congr rfl
  intro a ha
  have ha' := (TensorEngine.Programs.Measurable.mem_retained_iff.1 ha).1
  rw [xin_init_eq G a (ha'.trans hj).le]

lemma init_col_event_of_mem {n : ℕ} {E : Fin n → Row (k+1)}
    (hE : P.resampled E ∈ q.event P) : P.resampled (initCol E) ∈ q.event P := by
  cases q with
  | hybrid dead c => trivial
  | restricted =>
    have hr := rank_event_init hE
    have he : initCol (P.resampled E) = P.resampled (initCol E) :=
      funext (TensorEngine.Programs.Measurable.resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E)
    rwa [he] at hr

/-- Prefix projection transports outer-probability upper bounds, even before a set is proved Borel. -/
lemma resRate_initCol {S : ∀ n, Set (Fin n → Row k)} (hs : resRate S) :
    resRate (k := k+1) fun n => initCol ⁻¹' S n := by
  apply Rate.FastRate.mono _ hs
  intro n _
  have hi := Measure.le_map_apply (μ := Limits.weightLaw n (k+1))
    (measurable_initCol n k).aemeasurable (S n)
  rwa [weightLaw_map_initCol] at hi

end TensorEngine.BorelFeedback
