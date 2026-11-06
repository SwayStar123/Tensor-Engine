import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import TensorEngine.Proofs.RouteFlips.Margin

/-!
# The top-k softmax gate: smooth part, flip event, flip size (p22 Lemmas 1–5)

`gate A s` is the softmax of the scores `s` restricted to the selected set `A` (zero off `A`), the
gate of `torch_ops.route` applied to softmax scores with `normalize=True`. A score update `u` and an
expert update `F → F'` change the output by a smooth part (selection held) plus a flip part (selection
changed). Expert outputs live in any real inner product space (the engine's RMS norm is a scaled
Euclidean norm).
-/

namespace TensorEngine.RouteFlips

open Finset

variable {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- Softmax over `A` of the scores, zero off `A`. -/
noncomputable def gate (A : Finset (Fin E)) (s : Fin E → ℝ) (e : Fin E) : ℝ :=
  if e ∈ A then Real.exp (s e) / ∑ j ∈ A, Real.exp (s j) else 0

/-- The routed output `R_A(s, F) = Σ_e gate A s e • F e`. -/
noncomputable def routed (A : Finset (Fin E)) (s : Fin E → ℝ) (F : Fin E → V) : V :=
  ∑ e, gate A s e • F e

/-- `A` is a top-`k` set of `s`, strictly: every selected score exceeds every unselected one. -/
def StrictTopK (k : ℕ) (A : Finset (Fin E)) (s : Fin E → ℝ) : Prop :=
  A.card = k ∧ ∀ i ∈ A, ∀ j ∉ A, s j < s i

/-- `A` is a top-`k` set of `s` (ties allowed). -/
def TopK (k : ℕ) (A : Finset (Fin E)) (s : Fin E → ℝ) : Prop :=
  A.card = k ∧ ∀ i ∈ A, ∀ j ∉ A, s j ≤ s i

theorem gate_nonneg (A : Finset (Fin E)) (s : Fin E → ℝ) (e : Fin E) : 0 ≤ gate A s e := by
  unfold gate
  split_ifs
  · exact div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
  · exact le_rfl

theorem sum_gate (A : Finset (Fin E)) (hA : A.Nonempty) (s : Fin E → ℝ) : ∑ e, gate A s e = 1 := by
  rw [← sum_subset (subset_univ A)]
  · unfold gate
    rw [sum_congr rfl (fun e he => if_pos he)]
    simp_rw [div_eq_mul_inv]
    rw [← sum_mul]
    exact div_self (sum_pos (fun i _ => Real.exp_pos (s i)) hA).ne'
  · intro e _ he
    simp [gate, he]

/-- Lemma 1: the output change is the smooth part (selection `A` held) plus the flip part. -/
theorem change_eq_smooth_add_flip (A B : Finset (Fin E)) (s s' : Fin E → ℝ) (F F' : Fin E → V) :
    routed B s' F' - routed A s F =
      (routed A s' F' - routed A s F) + (routed B s' F' - routed A s' F') := by
  abel

/-- Two probability vectors' weighted difference is at most half the diameter times their `ℓ¹`
distance (normalise the positive and negative parts into two convex combinations). -/
theorem norm_sum_sub_le (p q : Fin E → ℝ) (hp : ∀ e, 0 ≤ p e) (hq : ∀ e, 0 ≤ q e)
    (hp1 : ∑ e, p e = 1) (hq1 : ∑ e, q e = 1) (F : Fin E → V) (D : ℝ)
    (hD : ∀ a b, ‖F a - F b‖ ≤ D) :
    ‖∑ e, (p e - q e) • F e‖ ≤ D / 2 * ∑ e, |p e - q e| := by
  sorry

/-- The restricted softmax moves in `ℓ¹` by at most half the update's oscillation over `A`
(derivative `p_e (u_e - ū)` along `s + θu`; mean absolute deviation on an interval of length
`hi - lo` is at most `(hi - lo) / 2`). -/
theorem gate_l1_le (A : Finset (Fin E)) (hA : A.Nonempty) (s u : Fin E → ℝ) (lo hi : ℝ)
    (hu : ∀ e ∈ A, lo ≤ u e ∧ u e ≤ hi) :
    ∑ e, |gate A (s + u) e - gate A s e| ≤ (hi - lo) / 2 := by
  sorry

/-- Lemma 2: the smooth part is at most the experts' own change plus `D / 4` times the oscillation of
the score update over the held selection. -/
theorem smooth_part_le (A : Finset (Fin E)) (hA : A.Nonempty) (s u : Fin E → ℝ) (F F' : Fin E → V)
    (D δ lo hi : ℝ) (hD : ∀ a b, ‖F a - F b‖ ≤ D) (hδ : ∀ e, ‖F' e - F e‖ ≤ δ)
    (hu : ∀ e ∈ A, lo ≤ u e ∧ u e ≤ hi) :
    ‖routed A (s + u) F' - routed A s F‖ ≤ δ + D / 4 * (hi - lo) := by
  sorry

/-- Lemma 3 (flip event): with no cutoff ties before or after the step, the selection changes iff
some selected/unselected pair's update difference exceeds its score difference. -/
theorem flip_iff (k : ℕ) (A B : Finset (Fin E)) (s u : Fin E → ℝ) (hA : StrictTopK k A s)
    (hB : StrictTopK k B (s + u)) :
    B ≠ A ↔ ∃ i ∈ A, ∃ j ∉ A, s i - s j < u j - u i := by
  constructor
  · intro hne
    have hj : ∃ j ∈ B, j ∉ A := by
      by_contra h
      push_neg at h
      have hsub : B ⊆ A := fun j hj => h j hj
      exact hne (Finset.eq_of_subset_of_card_le hsub (by simp [hA.1, hB.1]))
    obtain ⟨j, hjB, hjA⟩ := hj
    have hi : ∃ i ∈ A, i ∉ B := by
      by_contra h
      push_neg at h
      have hsub : A ⊆ B := fun i hi => h i hi
      exact hne (Finset.eq_of_subset_of_card_le hsub (by simp [hA.1, hB.1])).symm
    obtain ⟨i, hiA, hiB⟩ := hi
    refine ⟨i, hiA, j, hjA, ?_⟩
    have hs := hA.2 i hiA j hjA
    have hsu := hB.2 j hjB i hiB
    dsimp at hsu
    linarith
  · rintro ⟨i, hiA, j, hjA, h⟩ rfl
    have hs := hA.2 i hiA j hjA
    have hsu := hB.2 i hiA j hjA
    dsimp at hsu
    linarith

/-- Lemma 3 (margin): a flip forces the cutoff gap below twice the update's largest coordinate. -/
theorem flip_gap_lt (k : ℕ) (A B : Finset (Fin E)) (s u : Fin E → ℝ) (G M : ℝ)
    (hA : StrictTopK k A s) (hB : StrictTopK k B (s + u))
    (hG : ∀ i ∈ A, ∀ j ∉ A, G ≤ s i - s j) (hM : ∀ e, |u e| ≤ M) (hflip : B ≠ A) :
    G < 2 * M := by
  obtain ⟨i, hi, j, hj, hcross⟩ := (flip_iff k A B s u hA hB).1 hflip
  have hgap := hG i hi j hj
  have hui := hM i
  have huj := hM j
  rw [abs_le] at hui huj
  linarith

/-- Lemma 4: the flip part is at most the post-step diameter times the entering experts' gate mass. -/
theorem flip_part_le (k : ℕ) (A B : Finset (Fin E)) (s' : Fin E → ℝ) (F' : Fin E → V) (D : ℝ)
    (hk : 0 < k) (hAk : A.card = k) (hB : TopK k B s') (hD : ∀ a b, ‖F' a - F' b‖ ≤ D) :
    ‖routed B s' F' - routed A s' F'‖ ≤ D * ∑ e ∈ B \ A, gate B s' e := by
  sorry

/-- Lemma 4, crude form: the flip part is at most the diameter, and zero without a flip. -/
theorem flip_part_le_diam (k : ℕ) (A B : Finset (Fin E)) (s' : Fin E → ℝ) (F' : Fin E → V) (D : ℝ)
    (hk : 0 < k) (hAk : A.card = k) (hB : TopK k B s') (hD : ∀ a b, ‖F' a - F' b‖ ≤ D) :
    ‖routed B s' F' - routed A s' F'‖ ≤ if A = B then 0 else D := by
  sorry

/-- Lemma 5: at a simple boundary (`s a = s b = z`) the two branches differ by `w • (F b - F a)`. -/
theorem boundary_jump (C : Finset (Fin E)) (a b : Fin E) (ha : a ∉ C) (hb : b ∉ C) (s : Fin E → ℝ)
    (F : Fin E → V) (z : ℝ) (hsa : s a = z) (hsb : s b = z) :
    routed (insert b C) s F - routed (insert a C) s F =
      (Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z)) • (F b - F a) := by
  sorry

/-- Lemma 5 (weight bounds): `0 < w ≤ 1/k` when every common score is at least `z`, and
`e^{-B0}/k ≤ w` when the common scores exceed `z` by at most `B0 ≥ 0`. -/
theorem boundary_weight_bounds (k : ℕ) (C : Finset (Fin E)) (hC : C.card + 1 = k) (s : Fin E → ℝ)
    (z B0 : ℝ) (hB0 : 0 ≤ B0) :
    0 < Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z) ∧
      ((∀ c ∈ C, z ≤ s c) → Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z) ≤ 1 / k) ∧
      ((∀ c ∈ C, s c - z ≤ B0) →
        Real.exp (-B0) / k ≤ Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z)) := by
  sorry

/-- p22 (8): the exact finite-step single-swap flip, around the common experts' gate-weighted mean. -/
theorem single_swap (C : Finset (Fin E)) (hC : C.Nonempty) (a b : Fin E) (ha : a ∉ C) (hb : b ∉ C)
    (s' : Fin E → ℝ) (F' : Fin E → V) :
    let Z := ∑ c ∈ C, Real.exp (s' c)
    let Fbar := Z⁻¹ • ∑ c ∈ C, Real.exp (s' c) • F' c
    routed (insert b C) s' F' - routed (insert a C) s' F' =
      (Real.exp (s' b) / (Z + Real.exp (s' b))) • (F' b - Fbar) -
        (Real.exp (s' a) / (Z + Real.exp (s' a))) • (F' a - Fbar) := by
  sorry

/-- p22 (8), `k = 1`: the flip replaces one expert's output by the other's. -/
theorem single_swap_top1 (a b : Fin E) (s' : Fin E → ℝ) (F' : Fin E → V) :
    routed {b} s' F' - routed {a} s' F' = F' b - F' a := by
  simp [routed, gate, Real.exp_ne_zero]

/-- Witness: two experts, top-1, scores crossing — the flip part is a full expert difference. -/
theorem flip_witness :
    StrictTopK 1 ({0} : Finset (Fin 2)) ![1, 0] ∧ StrictTopK 1 ({1} : Finset (Fin 2)) (![1, 0] + ![0, 2]) ∧
      routed ({1} : Finset (Fin 2)) (![1, 0] + ![0, 2]) (fun e : Fin 2 => ((e : ℕ) : ℝ)) -
        routed ({0} : Finset (Fin 2)) (![1, 0] + ![0, 2]) (fun e : Fin 2 => ((e : ℕ) : ℝ)) = 1 := by
  sorry

end TensorEngine.RouteFlips
