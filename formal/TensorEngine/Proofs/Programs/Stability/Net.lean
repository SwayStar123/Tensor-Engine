/- Stability of programs (round 3): ε-nets of the Euclidean unit ball.

   `card_le_of_separated`: an ε-separated subset of the closed unit ball of ℝ^n has at most (1 + 2/ε)^n points
   (the balls of radius ε/2 around its points are disjoint and lie in the ball of radius 1 + ε/2; Haar measure
   scales balls by r^n). `exists_net`: a maximal ε-separated subset (of maximal cardinality) is an ε-net. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.MeasureTheory.Constructions.HaarToSphere
import Mathlib.MeasureTheory.Constructions.BorelSpace.Metric
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Stab

variable {n : ℕ}

/-- An ε-separated subset of the closed unit ball of ℝ^n has at most (1 + 2/ε)^n points. -/
lemma card_le_of_separated {ε : ℝ} (hε : 0 < ε) (S : Finset (EuclideanSpace ℝ (Fin n)))
    (hS1 : ∀ x ∈ S, ‖x‖ ≤ 1) (hsep : ∀ x ∈ S, ∀ y ∈ S, x ≠ y → ε ≤ dist x y) :
    (S.card : ℝ) ≤ (1 + 2 / ε) ^ n := by
  have hdisj : (S : Set (EuclideanSpace ℝ (Fin n))).PairwiseDisjoint (fun x => Metric.ball x (ε / 2)) := by
    intro x hx y hy hxy
    refine Set.disjoint_left.2 fun z hzx hzy => ?_
    have h0 := hsep x hx y hy hxy
    have h1 := Metric.mem_ball.1 hzx
    have h2 := Metric.mem_ball.1 hzy
    have h3 := dist_triangle_left x y z
    linarith
  have hsub : (⋃ x ∈ S, Metric.ball x (ε / 2)) ⊆ Metric.ball (0 : EuclideanSpace ℝ (Fin n)) (1 + ε / 2) := by
    intro z hz
    simp only [Set.mem_iUnion] at hz
    obtain ⟨x, hx, hzx⟩ := hz
    rw [Metric.mem_ball, dist_zero_right]
    have h0 := hS1 x hx
    have h1 := Metric.mem_ball.1 hzx
    rw [dist_eq_norm] at h1
    have h2 : ‖z‖ ≤ ‖x‖ + ‖z - x‖ := by
      have := norm_add_le x (z - x)
      rwa [add_sub_cancel] at this
    linarith
  set μ : Measure (EuclideanSpace ℝ (Fin n)) := volume
  have hV0 : μ (Metric.ball 0 1) ≠ 0 := (Metric.measure_ball_pos μ 0 one_pos).ne'
  have hVt : μ (Metric.ball 0 1) ≠ ⊤ := measure_ball_lt_top.ne
  have hmeas : μ (⋃ x ∈ S, Metric.ball x (ε / 2)) = ∑ x ∈ S, μ (Metric.ball x (ε / 2)) :=
    measure_biUnion_finset hdisj fun x _ => Metric.isOpen_ball.measurableSet
  have hle := measure_mono (μ := μ) hsub
  rw [hmeas] at hle
  simp only [Measure.addHaar_ball_of_pos μ _ (by positivity : 0 < ε / 2),
    Measure.addHaar_ball_of_pos μ _ (by positivity : (0 : ℝ) < 1 + ε / 2), sum_const, nsmul_eq_mul,
    finrank_euclideanSpace_fin] at hle
  rw [← mul_assoc] at hle
  have h2 := (ENNReal.mul_le_mul_iff_left hV0 hVt).1 hle
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity),
    ENNReal.ofReal_le_ofReal_iff (by positivity)] at h2
  have he : (1 + 2 / ε) ^ n = (1 + ε / 2) ^ n / (ε / 2) ^ n := by
    rw [← div_pow]
    congr 1
    field_simp
    ring
  rw [he, le_div_iff₀ (by positivity)]
  exact h2

/-- An ε-net of the closed unit ball of ℝ^n inside it, with at most (1 + 2/ε)^n points. -/
theorem exists_net {ε : ℝ} (hε : 0 < ε) :
    ∃ N : Finset (EuclideanSpace ℝ (Fin n)), (∀ x ∈ N, ‖x‖ ≤ 1) ∧
      (∀ x : EuclideanSpace ℝ (Fin n), ‖x‖ ≤ 1 → ∃ y ∈ N, ‖x - y‖ ≤ ε) ∧
      (N.card : ℝ) ≤ (1 + 2 / ε) ^ n := by
  classical
  let P : ℕ → Prop := fun k => ∃ S : Finset (EuclideanSpace ℝ (Fin n)), (∀ x ∈ S, ‖x‖ ≤ 1) ∧
    (∀ x ∈ S, ∀ y ∈ S, x ≠ y → ε ≤ dist x y) ∧ S.card = k
  have hP0 : P 0 := ⟨∅, by simp, by simp, rfl⟩
  have hbound : ∀ k, P k → k ≤ ⌊(1 + 2 / ε) ^ n⌋₊ := by
    rintro k ⟨S, h1, h2, h3⟩
    rw [← h3]
    exact Nat.le_floor (card_le_of_separated hε S h1 h2)
  obtain ⟨S, h1, h2, h3⟩ := Nat.findGreatest_spec (P := P) (Nat.zero_le _) hP0
  refine ⟨S, h1, fun x hx => ?_, card_le_of_separated hε S h1 h2⟩
  by_contra hcon
  push Not at hcon
  have hxS : x ∉ S := fun hxS => by
    have := hcon x hxS
    simp only [sub_self, norm_zero] at this
    linarith
  have hP : P (Nat.findGreatest P ⌊(1 + 2 / ε) ^ n⌋₊ + 1) := by
    refine ⟨insert x S, ?_, ?_, by rw [card_insert_of_notMem hxS, h3]⟩
    · intro y hy
      rcases mem_insert.1 hy with rfl | hy
      · exact hx
      · exact h1 y hy
    · intro a ha b hb hab
      rcases mem_insert.1 ha with ha' | ha'
      · rcases mem_insert.1 hb with hb' | hb'
        · exact absurd (ha'.trans hb'.symm) hab
        · rw [ha', dist_eq_norm]; exact (hcon b hb').le
      · rcases mem_insert.1 hb with hb' | hb'
        · rw [hb', dist_comm, dist_eq_norm]; exact (hcon a ha').le
        · exact h2 a ha' b hb' hab
  exact Nat.findGreatest_is_greatest (Nat.lt_succ_self _) (hbound _ hP) hP

end TensorEngine.Programs.Stab
