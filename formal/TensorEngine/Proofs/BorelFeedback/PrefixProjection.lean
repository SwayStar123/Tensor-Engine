import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.Measurable.ACStep

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L n j k : ℕ} {P : Program M L}

/-- Project all rows to an earlier program prefix. -/
def restrictArray (h : j ≤ k) (G : Fin n → Row k) : Fin n → Row j :=
  fun i => GenX.restrRow h (G i)

lemma measurable_restrictArray (h : j ≤ k) : Measurable (restrictArray (n := n) h) :=
  measurable_pi_iff.2 fun i => (GenX.measurable_restrRow h).comp (measurable_pi_apply i)

/-- The prefix of a resampled execution is itself the resampling of the earlier prefix. -/
lemma restrict_resampled (h : j ≤ k) (E : Fin n → Row k) :
    restrictArray h (P.resampled E) = P.resampled (restrictArray h E) := by
  induction k with
  | zero =>
    have he : j = 0 := Nat.eq_zero_of_le_zero h
    subst j
    rfl
  | succ k ih =>
    by_cases hj : j ≤ k
    · have he : initCol (P.resampled E) = P.resampled (initCol E) :=
        funext (Programs.Measurable.resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E)
      change restrictArray hj (initCol (P.resampled E)) = P.resampled (restrictArray hj (initCol E))
      rw [he,ih hj]
    · have he : j = k+1 := by omega
      subst j
      rfl

/-- Projection to an earlier prefix preserves the standard Gaussian array law. -/
lemma weightLaw_map_restrictArray (h : j ≤ k) :
    (Limits.weightLaw n k).map (restrictArray h) = Limits.weightLaw n j := by
  induction k with
  | zero =>
    have hi : j = 0 := Nat.eq_zero_of_le_zero h
    subst j
    exact Measure.map_id
  | succ k ih =>
    by_cases hj : j ≤ k
    · change (Limits.weightLaw n (k+1)).map (restrictArray hj ∘ initCol) = _
      rw [← Measure.map_map (measurable_restrictArray hj) (measurable_initCol n k), weightLaw_map_initCol]
      exact ih hj
    · have he : j = k+1 := by omega
      subst j
      exact Measure.map_id

/-- Prefix projection transports bounds for even nonmeasurable bad events. -/
lemma resRate_restrictArray (h : j ≤ k) {S : ∀ n, Set (Fin n → Row j)} (hS : resRate S) :
    resRate (k := k) fun n => restrictArray h ⁻¹' S n := by
  apply Rate.FastRate.mono _ hS
  intro n _
  have hM := Measure.le_map_apply (μ := Limits.weightLaw n k)
    (measurable_restrictArray h).aemeasurable (S n)
  rwa [weightLaw_map_restrictArray h] at hM

/-- Earlier feedback inputs read the same values from any longer prefix array. -/
lemma xin_restrictArray (h : j ≤ k) (G : Fin n → Row k) (a : ℕ) (ha : a ≤ j) :
    GenX.xin P.X (restrictArray h G) a = GenX.xin P.X G a := by
  rw [GenX.xin,GenX.xin,dite_eq_left ha,dite_eq_left (ha.trans h)]
  rfl

/-- Cumulative rank constraints are retained on the earlier projected prefix. -/
lemma restrictArray_mem_event {q : StagePolicy L} (h : j ≤ k) {G : Fin n → Row k}
    (hG : G ∈ q.event P) : restrictArray h G ∈ q.event P := by
  cases q with
  | hybrid dead c => trivial
  | restricted =>
    intro a ha hzero
    obtain ⟨b,hb⟩ := hG a (ha.trans_le h) hzero
    refine ⟨b,?_⟩
    rw [xin_restrictArray h G a ha.le,hb]
    apply Finset.sum_congr rfl
    intro c hc
    rw [xin_restrictArray h G c
      ((TensorEngine.Programs.Measurable.mem_retained_iff.1 hc).1.trans ha).le]

end TensorEngine.BorelFeedback
