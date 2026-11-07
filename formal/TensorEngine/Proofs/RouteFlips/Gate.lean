import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import TensorEngine.Proofs.TrainedStack.AttnOps
import TensorEngine.Proofs.RouteFlips.Margin

/-!
# The top-k softmax gate: smooth part, flip event, flip size

`gate A s` is the softmax of the scores `s` restricted to the selected set `A` (zero off `A`), the
gate of `torch_ops.route` applied to softmax scores with `normalize=True`. A score update `u` and an
expert update `F → F'` change the output by a smooth part (selection held) plus a flip part (selection
changed). Expert outputs live in any real inner product space (the engine's RMS norm is a scaled
Euclidean norm).
-/

namespace TensorEngine.RouteFlips

open Finset MeasureTheory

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

/-- The output change is the smooth part (selection `A` held) plus the flip part. -/
theorem change_eq_smooth_add_flip (A B : Finset (Fin E)) (s s' : Fin E → ℝ) (F F' : Fin E → V) :
    routed B s' F' - routed A s F =
      (routed A s' F' - routed A s F) + (routed B s' F' - routed A s' F') := by
  abel

/-- Two probability vectors' weighted difference is at most half the diameter times their `ℓ¹`
distance (normalise the positive and negative parts into two convex combinations). -/
theorem norm_sum_sub_le (p q : Fin E → ℝ)
    (hp1 : ∑ e, p e = 1) (hq1 : ∑ e, q e = 1) (F : Fin E → V) (D : ℝ)
    (hD : ∀ a b, ‖F a - F b‖ ≤ D) :
    ‖∑ e, (p e - q e) • F e‖ ≤ D / 2 * ∑ e, |p e - q e| := by
  let c : Fin E → ℝ := fun e => p e - q e
  let m := ∑ e, max (c e) 0
  have hc : ∑ e, c e = 0 := by simp only [c, Finset.sum_sub_distrib, hp1, hq1, sub_self]
  have hm : m = (∑ e, |c e|) / 2 := by
    have hpoint : ∀ e, |c e| = 2 * max (c e) 0 - c e := fun e => by
      rcases le_total (c e) 0 with h | h
      · rw [abs_of_nonpos h, max_eq_right h]
        ring
      · rw [abs_of_nonneg h, max_eq_left h]
        ring
    simp_rw [hpoint, Finset.sum_sub_distrib, ← Finset.mul_sum, hc, sub_zero, m]
    ring
  by_cases hm0 : m = 0
  · have hc0 : ∀ e, c e = 0 := fun e => by
      have hle : max (c e) 0 ≤ m := by
        exact Finset.single_le_sum (fun i _ => le_max_right (c i) 0) (Finset.mem_univ e)
      have hcp : c e ≤ 0 := by
        rw [hm0] at hle
        simpa using hle
      have hcn : -c e ≤ 0 := by
        have hsumneg : ∑ i, max (-c i) 0 = m := by
          have : ∑ i, max (-c i) 0 = ∑ i, (max (c i) 0 - c i) := by
            apply Finset.sum_congr rfl
            intro i _
            rcases le_total (c i) 0 with h | h
            · rw [max_eq_left (neg_nonneg.2 h), max_eq_right h]
              ring
            · rw [max_eq_right (neg_nonpos.2 h), max_eq_left h]
              ring
          rw [this, Finset.sum_sub_distrib, hc, sub_zero]
        have := Finset.single_le_sum (fun i _ => le_max_right (-c i) 0) (Finset.mem_univ e)
        rw [hsumneg, hm0] at this
        exact (le_max_left _ _).trans this
      linarith
    change ‖∑ e, c e • F e‖ ≤ D / 2 * ∑ e, |c e|
    simp [hc0, hm, hm0]
  · have hmpos : 0 < m := lt_of_le_of_ne (Finset.sum_nonneg fun e _ => le_max_right (c e) 0) (Ne.symm hm0)
    let P : Fin E → ℝ := fun e => max (c e) 0 / m
    let Q : Fin E → ℝ := fun e => max (-c e) 0 / m
    have hneg : ∑ e, max (-c e) 0 = m := by
      have hpoint : ∀ e, max (-c e) 0 = max (c e) 0 - c e := fun e => by
        rcases le_total (c e) 0 with h | h
        · simp [h]
        · simp [h]
      simp_rw [hpoint, Finset.sum_sub_distrib, hc, sub_zero, m]
    have hP0 : ∀ e, 0 ≤ P e := fun e => div_nonneg (le_max_right _ _) hmpos.le
    have hQ0 : ∀ e, 0 ≤ Q e := fun e => div_nonneg (le_max_right _ _) hmpos.le
    have hP1 : ∑ e, P e = 1 := by
      rw [show (∑ e, P e) = m / m by simp [P, Finset.sum_div, m]]
      exact div_self hm0
    have hQ1 : ∑ e, Q e = 1 := by
      rw [show (∑ e, Q e) = m / m by rw [show (∑ e, Q e) = (∑ e, max (-c e) 0) / m by simp [Q, Finset.sum_div], hneg]]
      exact div_self hm0
    have hcPQ : ∀ e, c e = m * (P e - Q e) := fun e => by
      dsimp [P, Q]
      field_simp
      rcases le_total (c e) 0 with h | h
      · simp [h]
      · simp [h]
    have hdouble : ∑ i, ∑ j, (P i * Q j) • (F i - F j) =
        (∑ i, P i • F i) - ∑ j, Q j • F j := by
      simp_rw [smul_sub]
      simp_rw [Finset.sum_sub_distrib]
      congr 1
      · apply Finset.sum_congr rfl
        intro i _
        rw [← Finset.sum_smul, ← Finset.mul_sum, hQ1, mul_one]
      · rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro j _
        rw [← Finset.sum_smul, show (∑ i, P i * Q j) = Q j by
          simp_rw [mul_comm (P _) (Q j), ← Finset.mul_sum, hP1, mul_one]]
    have hid : ∑ e, c e • F e = m • (∑ i, ∑ j, (P i * Q j) • (F i - F j)) := by
      rw [hdouble, smul_sub, Finset.smul_sum, Finset.smul_sum]
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro e _
      rw [hcPQ, mul_sub, sub_smul, smul_smul, smul_smul]
    change ‖∑ e, c e • F e‖ ≤ D / 2 * ∑ e, |c e|
    rw [hid, norm_smul, Real.norm_eq_abs, abs_of_pos hmpos]
    calc
      m * ‖∑ i, ∑ j, (P i * Q j) • (F i - F j)‖
          ≤ m * ∑ i, ∑ j, ‖(P i * Q j) • (F i - F j)‖ :=
            mul_le_mul_of_nonneg_left
              ((norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => norm_sum_le _ _)) hmpos.le
      _ ≤ m * ∑ i, ∑ j, (P i * Q j) * D := by
        refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_) hmpos.le
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hP0 i) (hQ0 j))]
        exact mul_le_mul_of_nonneg_left (hD i j) (mul_nonneg (hP0 i) (hQ0 j))
      _ = D / 2 * ∑ e, |c e| := by
        rw [show (∑ i, ∑ j, P i * Q j * D) = D by
          simp_rw [← Finset.sum_mul, ← Finset.mul_sum, hQ1, mul_one, hP1, one_mul]]
        rw [hm]
        ring

private noncomputable def gateE (A : Finset (Fin E)) (s u : Fin E → ℝ) (t : ℝ) (e : Fin E) : ℝ :=
  if e ∈ A then Real.exp (s e + t * u e) else 0

private theorem gateE_nonneg (A : Finset (Fin E)) (s u : Fin E → ℝ) (t : ℝ) (e : Fin E) :
    0 ≤ gateE A s u t e := by
  unfold gateE
  split_ifs
  · positivity
  · positivity

private theorem gateE_sum_pos (A : Finset (Fin E)) (hA : A.Nonempty) (s u : Fin E → ℝ) (t : ℝ) :
    0 < ∑ e, gateE A s u t e := by
  obtain ⟨e, he⟩ := hA
  have hpos : 0 < gateE A s u t e := by
    simp [gateE, he]
    exact Real.exp_pos _
  exact lt_of_lt_of_le hpos
    (Finset.single_le_sum (fun i _ => gateE_nonneg A s u t i) (Finset.mem_univ e))

private theorem gate_eq_gateE (A : Finset (Fin E)) (s u : Fin E → ℝ) (t : ℝ) (e : Fin E) :
    gate A (fun i => s i + t * u i) e = gateE A s u t e / ∑ i, gateE A s u t i := by
  unfold gate gateE
  by_cases he : e ∈ A
  · simp only [he, if_pos]
    congr 1
    rw [← sum_subset (subset_univ A)]
    · apply sum_congr rfl
      intro i hi
      simp [hi]
    · intro i _ hi
      simp [hi]
  · simp [he]

private theorem hasDerivAt_gateE (A : Finset (Fin E)) (s u : Fin E → ℝ) (t : ℝ) (e : Fin E) :
    HasDerivAt (fun t => gateE A s u t e) (u e * gateE A s u t e) t := by
  unfold gateE
  by_cases he : e ∈ A
  · simp only [he, if_pos]
    have h := (((hasDerivAt_id t).mul_const (u e)).const_add (s e)).exp
    simp only [id, one_mul] at h
    convert h using 1
    · ring
  · simp only [he, if_false, mul_zero]
    exact hasDerivAt_const t 0

/-- The restricted softmax moves in `ℓ¹` by at most half the update's oscillation over `A`
(derivative `p_e (u_e - ū)` along `s + θu`; mean absolute deviation on an interval of length
`hi - lo` is at most `(hi - lo) / 2`). -/
theorem gate_l1_le (A : Finset (Fin E)) (hA : A.Nonempty) (s u : Fin E → ℝ) (lo hi : ℝ)
    (hu : ∀ e ∈ A, lo ≤ u e ∧ u e ≤ hi) :
    ∑ e, |gate A (s + u) e - gate A s e| ≤ (hi - lo) / 2 := by
  have hlohi : lo ≤ hi := by
    obtain ⟨e, he⟩ := hA
    exact (hu e he).1.trans (hu e he).2
  have hZ : ∀ t, 0 < ∑ e, gateE A s u t e := gateE_sum_pos A hA s u
  let P : ℝ → Fin E → ℝ := fun t e => gateE A s u t e / ∑ i, gateE A s u t i
  have h1 : gate A (s + u) = P 1 := by
    funext e
    have h := gate_eq_gateE A s u 1 e
    change gate A (fun i => s i + u i) e = P 1 e
    simpa only [one_mul] using h
  have h0 : gate A s = P 0 := by
    funext e
    have h := gate_eq_gateE A s u 0 e
    simpa only [zero_mul, add_zero] using h
  rw [h1, h0]
  let σ : Fin E → ℝ := fun e => if 0 ≤ P 1 e - P 0 e then 1 else -1
  have hσ : ∀ e, σ e * (P 1 e - P 0 e) = |P 1 e - P 0 e| := fun e => by
    simp only [σ]
    split_ifs with h
    · rw [one_mul, abs_of_nonneg h]
    · rw [abs_of_neg (not_le.1 h)]
      ring
  have hσb : ∀ e, |σ e| = 1 := fun e => by
    simp only [σ]
    split_ifs
    · simp
    · simp
  let ub : ℝ → ℝ := fun t => ∑ i, P t i * u i
  have hub : ∀ t, ub t = (∑ i, u i * gateE A s u t i) / ∑ i, gateE A s u t i := fun t => by
    simp only [ub, P, Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hPd : ∀ t e, HasDerivAt (fun t => P t e) (P t e * (u e - ub t)) t := fun t e => by
    have hZd : HasDerivAt (fun t => ∑ i, gateE A s u t i) (∑ i, u i * gateE A s u t i) t :=
      HasDerivAt.fun_sum fun i _ => hasDerivAt_gateE A s u t i
    have h := (hasDerivAt_gateE A s u t e).div hZd (hZ t).ne'
    convert h using 1
    rw [hub]
    simp only [P]
    field_simp [(hZ t).ne']
  let φ : ℝ → ℝ := fun t => ∑ e, σ e * P t e
  let φ' : ℝ → ℝ := fun t => ∑ e, σ e * (P t e * (u e - ub t))
  have hφ : ∀ t, HasDerivAt φ (φ' t) t := fun t =>
    HasDerivAt.fun_sum fun e _ => (hPd t e).const_mul (σ e)
  obtain ⟨ξ, -, hξ⟩ := exists_hasDerivAt_eq_slope φ φ' zero_lt_one
    (fun t _ => (hφ t).continuousAt.continuousWithinAt) (fun t _ => hφ t)
  have hsum : ∑ e, |P 1 e - P 0 e| = φ 1 - φ 0 := by
    simp only [φ, ← Finset.sum_sub_distrib, ← hσ]
    exact Finset.sum_congr rfl fun e _ => by ring
  rw [hsum, show φ 1 - φ 0 = (φ 1 - φ 0) / (1 - 0) by ring, ← hξ]
  have hP0 : ∀ e, 0 ≤ P ξ e := fun e => div_nonneg (gateE_nonneg A s u ξ e) (hZ ξ).le
  have hP1 : ∑ e, P ξ e = 1 := by
    simp only [P, ← Finset.sum_div]
    exact div_self (hZ ξ).ne'
  have hsupp : ∀ e, P ξ e ≠ 0 → lo ≤ u e ∧ u e ≤ hi := fun e he => by
    by_cases heA : e ∈ A
    · exact hu e heA
    · exact absurd (by simp [P, gateE, heA]) he
  calc
    φ' ξ ≤ |φ' ξ| := le_abs_self _
    _ ≤ ∑ e, |σ e * (P ξ e * (u e - ub ξ))| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ e, P ξ e * |u e - ub ξ| := Finset.sum_congr rfl fun e _ => by
      rw [abs_mul, hσb, one_mul, abs_mul, abs_of_nonneg (hP0 e)]
    _ ≤ (hi - lo) / 2 :=
      TensorEngine.Rules.TrainedDeep.mad_le_half_osc (P ξ) u hP0 hP1 lo hi hlohi hsupp

/-- The smooth part is at most the experts' own change plus `D / 4` times the oscillation of
the score update over the held selection. -/
theorem smooth_part_le (A : Finset (Fin E)) (hA : A.Nonempty) (s u : Fin E → ℝ) (F F' : Fin E → V)
    (D δ lo hi : ℝ) (hD : ∀ a b, ‖F a - F b‖ ≤ D) (hδ : ∀ e, ‖F' e - F e‖ ≤ δ)
    (hu : ∀ e ∈ A, lo ≤ u e ∧ u e ≤ hi) :
    ‖routed A (s + u) F' - routed A s F‖ ≤ δ + D / 4 * (hi - lo) := by
  let p := gate A (s + u)
  let q := gate A s
  have hp0 : ∀ e, 0 ≤ p e := fun e => gate_nonneg A (s + u) e
  have hq0 : ∀ e, 0 ≤ q e := fun e => gate_nonneg A s e
  have hp1 : ∑ e, p e = 1 := sum_gate A hA (s + u)
  have hq1 : ∑ e, q e = 1 := sum_gate A hA s
  have hgate := gate_l1_le A hA s u lo hi hu
  have hdiam := norm_sum_sub_le p q hp1 hq1 F D hD
  obtain ⟨e, he⟩ := hA
  have hD0 : 0 ≤ D := by
    have := hD e e
    simpa using this
  have hδ0 : 0 ≤ δ := (norm_nonneg (F' e - F e)).trans (hδ e)
  have hexpert : ‖∑ e, p e • (F' e - F e)‖ ≤ δ := by
    calc
      ‖∑ e, p e • (F' e - F e)‖ ≤ ∑ e, ‖p e • (F' e - F e)‖ := norm_sum_le _ _
      _ ≤ ∑ e, p e * δ := Finset.sum_le_sum fun i _ => by
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hp0 i)]
        exact mul_le_mul_of_nonneg_left (hδ i) (hp0 i)
      _ = δ := by rw [← Finset.sum_mul, hp1, one_mul]
  have hosc : 0 ≤ hi - lo := by
    have h := hu e he
    linarith
  have hflip : ‖∑ e, (p e - q e) • F e‖ ≤ D / 4 * (hi - lo) := by
    calc
      ‖∑ e, (p e - q e) • F e‖ ≤ D / 2 * ∑ e, |p e - q e| := hdiam
      _ ≤ D / 2 * ((hi - lo) / 2) :=
        mul_le_mul_of_nonneg_left hgate (div_nonneg hD0 (by norm_num))
      _ = D / 4 * (hi - lo) := by ring
  have hsplit : routed A (s + u) F' - routed A s F =
      (∑ e, p e • (F' e - F e)) + ∑ e, (p e - q e) • F e := by
    unfold routed
    simp only [p, q, smul_sub, sub_smul, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    abel
  rw [hsplit]
  exact (norm_add_le _ _).trans (add_le_add hexpert hflip)

/-- Flip event: with no cutoff ties before or after the step, the selection changes iff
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

/-- Margin: a flip forces the cutoff gap below twice the update's largest coordinate. -/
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

/-- The flip part is at most the post-step diameter times the entering experts' gate mass. -/
theorem flip_part_le (k : ℕ) (A B : Finset (Fin E)) (s' : Fin E → ℝ) (F' : Fin E → V) (D : ℝ)
    (hk : 0 < k) (hAk : A.card = k) (hB : TopK k B s') (hD : ∀ a b, ‖F' a - F' b‖ ≤ D) :
    ‖routed B s' F' - routed A s' F'‖ ≤ D * ∑ e ∈ B \ A, gate B s' e := by
  have hAne : A.Nonempty := Finset.card_pos.mp (hAk ▸ hk)
  have hBne : B.Nonempty := Finset.card_pos.mp (hB.1 ▸ hk)
  have hcard : (A \ B).card = (B \ A).card := by
    rw [card_sdiff, card_sdiff, hAk, hB.1, inter_comm A B]
  let f : ↥(A \ B) ≃ ↥(B \ A) := Finset.equivOfCardEq hcard
  have hcross (a : ↥(A \ B)) : Real.exp (s' a) ≤ Real.exp (s' (f a)) := by
    apply Real.exp_le_exp.mpr
    exact hB.2 (f a) (mem_sdiff.mp (f a).property).1 a (mem_sdiff.mp a.property).2
  have hsum_diff : ∑ e ∈ A \ B, Real.exp (s' e) ≤ ∑ e ∈ B \ A, Real.exp (s' e) := by
    calc
      ∑ e ∈ A \ B, Real.exp (s' e) = ∑ e : ↥(A \ B), Real.exp (s' e) :=
        (sum_attach (A \ B) fun e => Real.exp (s' e)).symm
      _ ≤ ∑ e : ↥(A \ B), Real.exp (s' (f e)) := sum_le_sum fun e _ => hcross e
      _ = ∑ e : ↥(B \ A), Real.exp (s' e) := Equiv.sum_comp f (fun e => Real.exp (s' e))
      _ = ∑ e ∈ B \ A, Real.exp (s' e) := sum_attach (B \ A) fun e => Real.exp (s' e)
  have hZA : ∑ e ∈ A, Real.exp (s' e) ≤ ∑ e ∈ B, Real.exp (s' e) := by
    have hAparts := sum_sdiff (inter_subset_left : A ∩ B ⊆ A) (f := fun e => Real.exp (s' e))
    have hBparts := sum_sdiff (inter_subset_right : A ∩ B ⊆ B) (f := fun e => Real.exp (s' e))
    simp only [sdiff_inter_self_left] at hAparts hBparts
    have hBA : B \ (A ∩ B) = B \ A := by ext e; simp
    rw [hBA] at hBparts
    linarith
  have hdenA : 0 < ∑ e ∈ A, Real.exp (s' e) := sum_pos (fun e _ => Real.exp_pos (s' e)) hAne
  have hdenB : 0 < ∑ e ∈ B, Real.exp (s' e) := sum_pos (fun e _ => Real.exp_pos (s' e)) hBne
  have hinter (e : Fin E) (heA : e ∈ A) (heB : e ∈ B) : gate B s' e ≤ gate A s' e := by
    simp only [gate, if_pos heA, if_pos heB]
    exact div_le_div_of_nonneg_left (Real.exp_pos _).le hdenA hZA
  let p := gate B s'
  let q := gate A s'
  have hp : ∀ e, 0 ≤ p e := gate_nonneg B s'
  have hq : ∀ e, 0 ≤ q e := gate_nonneg A s'
  have hp1 : ∑ e, p e = 1 := sum_gate B hBne s'
  have hq1 : ∑ e, q e = 1 := sum_gate A hAne s'
  have hpos (e : Fin E) : max (p e - q e) 0 = if e ∈ B \ A then p e else 0 := by
    by_cases heB : e ∈ B
    · by_cases heA : e ∈ A
      · simp only [mem_sdiff, heB, heA, not_true_eq_false, and_false, ↓reduceIte]
        rw [max_eq_right]
        linarith [hinter e heA heB]
      · have hqzero : q e = 0 := by simp [q, gate, heA]
        simp only [mem_sdiff, heB, heA, not_false_eq_true, and_self, ↓reduceIte]
        rw [hqzero, sub_zero, max_eq_left (hp e)]
    · have hpzero : p e = 0 := by simp [p, gate, heB]
      simp [mem_sdiff, heB, hpzero, hq e]
  have hl1 : ∑ e, |p e - q e| = 2 * ∑ e ∈ B \ A, p e := by
    have hzero : ∑ e, (p e - q e) = 0 := by
      rw [sum_sub_distrib, hp1, hq1]
      norm_num
    calc
      ∑ e, |p e - q e| = ∑ e, (2 * max (p e - q e) 0 - (p e - q e)) := by
        apply sum_congr rfl
        intro e _
        rcases le_total 0 (p e - q e) with h | h
        · rw [abs_of_nonneg h, max_eq_left h]
          ring
        · rw [abs_of_nonpos h, max_eq_right h]
          ring
      _ = 2 * ∑ e, max (p e - q e) 0 - ∑ e, (p e - q e) := by
        rw [sum_sub_distrib, ← mul_sum]
      _ = 2 * ∑ e, max (p e - q e) 0 := by rw [hzero, sub_zero]
      _ = 2 * ∑ e ∈ B \ A, p e := by
        congr 1
        rw [← sum_subset (subset_univ (B \ A))]
        · apply sum_congr rfl
          intro e he
          simp [hpos e, he]
        · intro e _ he
          simp [hpos e, he]
  have hnorm := norm_sum_sub_le p q hp1 hq1 F' D hD
  change ‖∑ e, (p e - q e) • F' e‖ ≤ _ at hnorm
  unfold routed
  rw [← sum_sub_distrib]
  simp_rw [← sub_smul]
  change ‖∑ e, (p e - q e) • F' e‖ ≤ D * ∑ e ∈ B \ A, p e
  rw [hl1] at hnorm
  convert hnorm using 1
  ring

/-- Crude form: the flip part is at most the diameter, and zero without a flip. -/
theorem flip_part_le_diam (k : ℕ) (A B : Finset (Fin E)) (s' : Fin E → ℝ) (F' : Fin E → V) (D : ℝ)
    (hk : 0 < k) (hAk : A.card = k) (hB : TopK k B s') (hD : ∀ a b, ‖F' a - F' b‖ ≤ D) :
    ‖routed B s' F' - routed A s' F'‖ ≤ if A = B then 0 else D := by
  split_ifs with hAB
  · subst B
    simp
  · have hBne : B.Nonempty := Finset.card_pos.mp (hB.1 ▸ hk)
    have hmass : ∑ e ∈ B \ A, gate B s' e ≤ 1 := by
      calc
        ∑ e ∈ B \ A, gate B s' e ≤ ∑ e, gate B s' e := by
          apply sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun e _ _ => gate_nonneg B s' e)
        _ = 1 := sum_gate B hBne s'
    obtain ⟨b, hb⟩ := hBne
    have hD0 : 0 ≤ D := by simpa using hD b b
    calc
      ‖routed B s' F' - routed A s' F'‖ ≤ D * ∑ e ∈ B \ A, gate B s' e :=
        flip_part_le k A B s' F' D hk hAk hB hD
      _ ≤ D * 1 := mul_le_mul_of_nonneg_left hmass hD0
      _ = D := mul_one D

/-- At a simple boundary (`s a = s b = z`) the two branches differ by `w • (F b - F a)`. -/
theorem boundary_jump (C : Finset (Fin E)) (a b : Fin E) (ha : a ∉ C) (hb : b ∉ C) (s : Fin E → ℝ)
    (F : Fin E → V) (z : ℝ) (hsa : s a = z) (hsb : s b = z) :
    routed (insert b C) s F - routed (insert a C) s F =
      (Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z)) • (F b - F a) := by
  unfold routed
  rw [← sum_subset (subset_univ (insert b C)), ← sum_subset (subset_univ (insert a C))]
  · rw [sum_insert hb, sum_insert ha]
    have hcommon : ∑ x ∈ C, gate (insert b C) s x • F x =
        ∑ x ∈ C, gate (insert a C) s x • F x := by
      apply sum_congr rfl
      intro x hx
      simp [gate, hx, ha, hb, hsa, hsb, sum_insert, add_comm]
    rw [hcommon]
    simp [gate, ha, hb, hsa, hsb, sum_insert, add_comm, smul_sub]
  · intro e _ he
    simp [gate, he]
  · intro e _ he
    simp [gate, he]

/-- Boundary weight bounds: `0 < w ≤ 1/k` when every common score is at least `z`, and
`e^{-B0}/k ≤ w` when the common scores exceed `z` by at most `B0 ≥ 0`. -/
theorem boundary_weight_bounds (k : ℕ) (C : Finset (Fin E)) (hC : C.card + 1 = k) (s : Fin E → ℝ)
    (z B0 : ℝ) :
    0 < Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z) ∧
      ((∀ c ∈ C, z ≤ s c) → Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z) ≤ 1 / k) ∧
      ((0 ≤ B0 ∧ ∀ c ∈ C, s c - z ≤ B0) →
        Real.exp (-B0) / k ≤ Real.exp z / (∑ c ∈ C, Real.exp (s c) + Real.exp z)) := by
  have hden : 0 < ∑ c ∈ C, Real.exp (s c) + Real.exp z :=
    add_pos_of_nonneg_of_pos (sum_nonneg fun _ _ => (Real.exp_pos _).le) (Real.exp_pos _)
  constructor
  · exact div_pos (Real.exp_pos _) hden
  constructor
  · intro hge
    have hsum : C.card * Real.exp z ≤ ∑ c ∈ C, Real.exp (s c) := by
      simpa using sum_le_sum fun c hc => Real.exp_le_exp.mpr (hge c hc)
    have hk : (k : ℝ) = C.card + 1 := by exact_mod_cast hC.symm
    have hkpos : (0 : ℝ) < k := by rw [hk]; positivity
    apply (div_le_div_iff₀ hden hkpos).2
    rw [hk]
    nlinarith [Real.exp_pos z]
  · rintro ⟨hB0, hle⟩
    have hkpos : (0 : ℝ) < k := by
      rw [← hC]
      positivity
    have hsum : ∑ c ∈ C, Real.exp (s c) ≤ C.card * (Real.exp B0 * Real.exp z) := by
      calc
        _ ≤ ∑ c ∈ C, Real.exp (B0 + z) := sum_le_sum fun c hc =>
          Real.exp_le_exp.mpr (by linarith [hle c hc])
        _ = C.card * Real.exp (B0 + z) := by simp
        _ = _ := by rw [Real.exp_add]
    apply (div_le_div_iff₀ hkpos hden).2
    rw [Real.exp_neg]
    rw [inv_mul_eq_div]
    apply (div_le_iff₀ (Real.exp_pos B0)).2
    have hk : (k : ℝ) = C.card + 1 := by exact_mod_cast hC.symm
    rw [hk]
    have heB : 1 ≤ Real.exp B0 := by simpa using Real.exp_le_exp.mpr hB0
    nlinarith [Real.exp_pos z, Real.exp_pos B0]

/-- The exact finite-step single-swap flip, around the common experts' gate-weighted mean. -/
theorem single_swap (C : Finset (Fin E)) (hC : C.Nonempty) (a b : Fin E) (ha : a ∉ C) (hb : b ∉ C)
    (s' : Fin E → ℝ) (F' : Fin E → V) :
    let Z := ∑ c ∈ C, Real.exp (s' c)
    let Fbar := Z⁻¹ • ∑ c ∈ C, Real.exp (s' c) • F' c
    routed (insert b C) s' F' - routed (insert a C) s' F' =
      (Real.exp (s' b) / (Z + Real.exp (s' b))) • (F' b - Fbar) -
        (Real.exp (s' a) / (Z + Real.exp (s' a))) • (F' a - Fbar) := by
  dsimp
  have hZpos : 0 < ∑ c ∈ C, Real.exp (s' c) :=
    sum_pos (fun c _ => Real.exp_pos (s' c)) hC
  have hZ : (∑ c ∈ C, Real.exp (s' c)) ≠ 0 := hZpos.ne'
  unfold routed
  rw [← sum_subset (subset_univ (insert b C)), ← sum_subset (subset_univ (insert a C))]
  · rw [sum_insert hb, sum_insert ha]
    simp only [gate, mem_insert, true_or, if_true, sum_insert, hb, ha, not_false_eq_true]
    have hsimp (x : Fin E) :
        ∑ c ∈ C, (if c = x ∨ c ∈ C then
            Real.exp (s' c) / (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j)) else 0) • F' c =
          ∑ c ∈ C, (Real.exp (s' c) /
            (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j))) • F' c := by
      apply sum_congr rfl
      intro c hc
      rw [if_pos (Or.inr hc)]
    have hsum (x : Fin E) :
        ∑ c ∈ C, (Real.exp (s' c) / (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j))) • F' c =
          (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j))⁻¹ •
            ∑ c ∈ C, Real.exp (s' c) • F' c := by
      rw [Finset.smul_sum]
      apply sum_congr rfl
      intro c hc
      rw [smul_smul]
      congr 1
      simp [div_eq_mul_inv, mul_comm]
    rw [hsimp b, hsimp a, hsum b, hsum a]
    have hbranch (x : Fin E) :
        (Real.exp (s' x) / (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j))) • F' x +
            (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j))⁻¹ •
              ∑ c ∈ C, Real.exp (s' c) • F' c =
          (Real.exp (s' x) / (∑ j ∈ C, Real.exp (s' j) + Real.exp (s' x))) •
              (F' x - (∑ j ∈ C, Real.exp (s' j))⁻¹ •
                ∑ c ∈ C, Real.exp (s' c) • F' c) +
            (∑ j ∈ C, Real.exp (s' j))⁻¹ •
              ∑ c ∈ C, Real.exp (s' c) • F' c := by
      rw [smul_sub, smul_smul]
      have hden : Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j) ≠ 0 :=
        (add_pos (Real.exp_pos _) hZpos).ne'
      have hratio : Real.exp (s' x) / (∑ j ∈ C, Real.exp (s' j) + Real.exp (s' x)) =
          Real.exp (s' x) / (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j)) := by
        rw [add_comm]
      rw [hratio]
      have hcoef : (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j))⁻¹ =
          -(Real.exp (s' x) / (Real.exp (s' x) + ∑ j ∈ C, Real.exp (s' j)) *
              (∑ j ∈ C, Real.exp (s' j))⁻¹) +
            (∑ j ∈ C, Real.exp (s' j))⁻¹ := by
        field_simp
        ring
      rw [hcoef]
      module
    rw [hbranch b, hbranch a]
    abel
  · intro e _ he
    simp [gate, he]
  · intro e _ he
    simp [gate, he]

/-- For `k = 1`: the flip replaces one expert's output by the other's. -/
theorem single_swap_top1 (a b : Fin E) (s' : Fin E → ℝ) (F' : Fin E → V) :
    routed {b} s' F' - routed {a} s' F' = F' b - F' a := by
  simp [routed, gate, Real.exp_ne_zero]

/-- Non-degeneracy witness: a genuine flip (strict top-1 moves from expert 0 to 1) with nonzero flip part, a full
expert difference. -/
theorem flip_witness :
    StrictTopK 1 ({0} : Finset (Fin 2)) ![1, 0] ∧ StrictTopK 1 ({1} : Finset (Fin 2)) (![1, 0] + ![0, 2]) ∧
      routed ({1} : Finset (Fin 2)) (![1, 0] + ![0, 2]) (fun e : Fin 2 => ((e : ℕ) : ℝ)) -
        routed ({0} : Finset (Fin 2)) (![1, 0] + ![0, 2]) (fun e : Fin 2 => ((e : ℕ) : ℝ)) = 1 := by
  constructor
  · constructor
    · simp
    · intro i hi j hj
      fin_cases i <;> fin_cases j <;> simp_all
  constructor
  · constructor
    · simp
    · intro i hi j hj
      fin_cases i <;> fin_cases j <;> simp_all
  · simp [routed, gate, Real.exp_ne_zero]


/-- The probability bracket for actual cutoff-gap and flip events, with cutoff ties only on a null set: the upper bound
adds the step's tail `P(∃ e, |u e| > C r / 2)`; only the lower event inclusion is assumed. -/
theorem cutoff_flip_probability
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [MeasureTheory.IsFiniteMeasure μ]
    {E : ℕ} (k : ℕ) (A B : Ω → Finset (Fin E)) (s u : Ω → Fin E → ℝ)
    (favorable : Set Ω) (τ r x0 C a q cMinus cPlus β : ℝ)
    (hτ : 0 < τ) (hr : 0 < r) (hC : 0 < C) (ha : 0 < a) (hq : 0 ≤ q)
    (hscale : max C (a / 2) * r / τ ≤ x0)
    (htop : ∀ᵐ ω ∂μ, StrictTopK k (A ω) (s ω) ∧ StrictTopK k (B ω) (s ω + u ω))
    (hgapLower : ∀ x, 0 < x → x ≤ x0 →
      cMinus * Real.rpow x β ≤ (μ {ω | CutoffSmallGap (A ω) (s ω) (τ * x)}).toReal)
    (hgapUpper : ∀ x, 0 < x → x ≤ x0 →
      (μ {ω | CutoffSmallGap (A ω) (s ω) (τ * x)}).toReal ≤ cPlus * Real.rpow x β)
    (hlowerFlip : {ω | CutoffSmallGap (A ω) (s ω) (a * r / 2)} ∩ favorable ⊆ {ω | B ω ≠ A ω})
    (hconditional : q * (μ {ω | CutoffSmallGap (A ω) (s ω) (a * r / 2)}).toReal ≤
      (μ ({ω | CutoffSmallGap (A ω) (s ω) (a * r / 2)} ∩ favorable)).toReal) :
    q * cMinus * Real.rpow (a * r / (2 * τ)) β ≤ (μ {ω | B ω ≠ A ω}).toReal ∧
      (μ {ω | B ω ≠ A ω}).toReal ≤
        cPlus * Real.rpow (C * r / τ) β + (μ {ω | ∃ e, C * r / 2 < |u ω e|}).toReal := by
  let smallGap : ℝ → Set Ω := fun x => {ω | CutoffSmallGap (A ω) (s ω) (τ * x)}
  let tail : Set Ω := {ω | ∃ e, C * r / 2 < |u ω e|}
  have hupper : {ω | B ω ≠ A ω} ≤ᵐ[μ] (smallGap (C * r / τ) ∪ tail : Set Ω) := by
    filter_upwards [htop] with ω htopω hflip
    by_cases htail : ω ∈ tail
    · exact Or.inr htail
    · left
      have hbound : ∀ e, |u ω e| ≤ C * r / 2 := fun e => le_of_not_gt fun h => htail ⟨e, h⟩
      obtain ⟨i, hi, j, hj, hcross⟩ := (flip_iff k (A ω) (B ω) (s ω) (u ω) htopω.1 htopω.2).1 hflip
      refine ⟨i, hi, j, hj, ?_⟩
      have hd := oscillation_le_two_mul_maxAbs (u ω) (C * r / 2) hbound i j
      convert lt_of_lt_of_le hcross hd using 1
      field_simp
  have hhalf : smallGap (a * r / (2 * τ)) = {ω | CutoffSmallGap (A ω) (s ω) (a * r / 2)} := by
    ext ω
    simp only [smallGap, Set.mem_setOf_eq]
    field_simp
  have hCScale : C * r / τ ≤ x0 := le_trans (div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_right (le_max_left C (a / 2)) hr.le) hτ.le) hscale
  have hhalfScale : a * r / (2 * τ) ≤ x0 := by
    calc
      a * r / (2 * τ) = (a / 2) * r / τ := by ring
      _ ≤ max C (a / 2) * r / τ := div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_right (le_max_right C (a / 2)) hr.le) hτ.le
      _ ≤ x0 := hscale
  constructor
  · have hm := ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono hlowerFlip)
    have hg := hgapLower _ (by positivity) hhalfScale
    change cMinus * Real.rpow (a * r / (2 * τ)) β ≤ (μ (smallGap (a * r / (2 * τ)))).toReal at hg
    rw [hhalf] at hg
    nlinarith [mul_le_mul_of_nonneg_left hg hq]
  · have hm := ENNReal.toReal_mono (ENNReal.add_ne_top.2 ⟨measure_ne_top μ _, measure_ne_top μ _⟩)
      ((measure_mono_ae hupper).trans (measure_union_le _ _))
    rw [ENNReal.toReal_add (measure_ne_top μ _) (measure_ne_top μ _)] at hm
    linarith [hgapUpper _ (by positivity) hCScale]

end TensorEngine.RouteFlips
