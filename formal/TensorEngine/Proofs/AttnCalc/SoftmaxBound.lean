/- The softmax derivative for ANY weights: dS_k = p_k (v_k - <p, v>) with p ≥ 0, Σ p = 1 (abstract vectors; the
   executed causal softmax is bridged in `AttnCalc/Softmax.lean`).

   * exact: Σ dS² = Σ p_k² (v_k - D)², D = <p, v>
   * Σ dS² ≤ pmax² Σ v² (pmax ≥ every weight), with equality when v lives on keys of weight pmax and D = 0
   * Σ dS² ≤ ½ Σ p (v - D)² ≤ ¼ Σ v² (the derivative's operator norm is at most ½, for any weights)
   * Σ dS² ≤ 8 (1 - p_j)² Σ v² for every key j (a saturated row, one key carrying 1 - r, has derivative O(r))
   * top key j (p_k ≤ p_j): Σ dS² ≤ 32 (p_j (1 - p_j))² Σ v², and v = e_j gives Σ dS² ≥ (p_j (1 - p_j))²:
     the worst-case gain of the softmax derivative is Θ(p_max (1 - p_max)) for any scores. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open Finset

namespace TensorEngine.AttnCalc

variable {T : ℕ}

/-- The weighted mean D = Σ_j v_j p_j. -/
noncomputable def wmean (p v : Fin T → ℝ) : ℝ := ∑ j, v j * p j

/-- The softmax backward / Jacobian-vector map with weights p: dS_k = p_k (v_k - D). -/
noncomputable def smBack (p v : Fin T → ℝ) (k : Fin T) : ℝ := p k * (v k - wmean p v)

lemma sum_p_dev (p v : Fin T → ℝ) (h1 : ∑ k, p k = 1) : ∑ k, p k * (v k - wmean p v) = 0 := by
  unfold wmean
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, h1, one_mul]
  rw [sub_eq_zero]
  exact Finset.sum_congr rfl fun k _ => mul_comm _ _

/-- Σ_k p_k (v_k - D)² = Σ_k p_k v_k² - D². -/
lemma weighted_var (p v : Fin T → ℝ) (h1 : ∑ k, p k = 1) :
    ∑ k, p k * (v k - wmean p v) ^ 2 = ∑ k, p k * v k ^ 2 - wmean p v ^ 2 := by
  have hpt : ∀ k, p k * (v k - wmean p v) ^ 2
      = p k * v k ^ 2 - 2 * wmean p v * (v k * p k) + wmean p v ^ 2 * p k := fun k => by ring
  simp only [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h1]
  have : ∑ k, v k * p k = wmean p v := rfl
  rw [this]
  ring

lemma p_le_one (p : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) (k : Fin T) : p k ≤ 1 :=
  h1 ▸ Finset.single_le_sum (f := p) (fun j _ => h0 j) (Finset.mem_univ k)

/-- D² ≤ Σ p v² ≤ Σ v² (Jensen with Σ p = 1, and p ≤ 1). -/
lemma wmean_sq_le (p v : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) :
    wmean p v ^ 2 ≤ ∑ k, p k * v k ^ 2 ∧ ∑ k, p k * v k ^ 2 ≤ ∑ k, v k ^ 2 := by
  have h := weighted_var p v h1
  have : 0 ≤ ∑ k, p k * (v k - wmean p v) ^ 2 :=
    Finset.sum_nonneg fun k _ => mul_nonneg (h0 k) (sq_nonneg _)
  refine ⟨by linarith, Finset.sum_le_sum fun k _ => ?_⟩
  have := p_le_one p h0 h1 k
  nlinarith [sq_nonneg (v k), h0 k]

/-- Σ dS² = Σ p_k² (v_k - D)² (exact, any weights). -/
lemma smBack_sq_sum (p v : Fin T → ℝ) :
    ∑ k, smBack p v k ^ 2 = ∑ k, p k ^ 2 * (v k - wmean p v) ^ 2 :=
  Finset.sum_congr rfl fun k _ => by unfold smBack; ring

/-- Σ dS² ≤ pmax Σ p (v - D)² and ≤ pmax² Σ v² when every weight is at most pmax. -/
theorem smBack_le_pmax (p v : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) (pmax : ℝ)
    (hmax : ∀ k, p k ≤ pmax) :
    ∑ k, smBack p v k ^ 2 ≤ pmax * ∑ k, p k * (v k - wmean p v) ^ 2 ∧
      ∑ k, smBack p v k ^ 2 ≤ pmax ^ 2 * ∑ k, v k ^ 2 := by
  have hT : Nonempty (Fin T) := by
    by_contra hne
    rw [not_nonempty_iff] at hne
    simp [Finset.univ_eq_empty] at h1
  obtain ⟨k0⟩ := hT
  have hpm : 0 ≤ pmax := (h0 k0).trans (hmax k0)
  have first : ∑ k, smBack p v k ^ 2 ≤ pmax * ∑ k, p k * (v k - wmean p v) ^ 2 := by
    rw [smBack_sq_sum, Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    have := mul_le_mul_of_nonneg_right (hmax k) (mul_nonneg (h0 k) (sq_nonneg (v k - wmean p v)))
    nlinarith
  refine ⟨first, first.trans ?_⟩
  rw [weighted_var p v h1]
  have hpv : ∑ k, p k * v k ^ 2 ≤ pmax * ∑ k, v k ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hmax k) (sq_nonneg _)
  have := mul_le_mul_of_nonneg_left hpv hpm
  nlinarith [sq_nonneg (wmean p v)]

/-! ### Splitting off one key j -/

lemma split_at (f : Fin T → ℝ) (j : Fin T) : ∑ k, f k = f j + ∑ k, (if k = j then 0 else f k) := by
  have h : ∀ k, f k = (if k = j then f k else 0) + (if k = j then 0 else f k) := by
    intro k; split_ifs <;> simp
  conv_lhs => rw [Finset.sum_congr rfl fun k _ => h k]
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
  simp

/-- The weights with key j removed. -/
noncomputable def drop (p : Fin T → ℝ) (j : Fin T) (k : Fin T) : ℝ := if k = j then 0 else p k

/-- Splitting at key j, r = 1 - p_j, w = v - D, A = Σ_{k≠j} p_k w_k²:
    (p_j w_j)² ≤ r A, Σ_{k≠j} (p_k w_k)² ≤ r A, Σ dS² = (p_j w_j)² + Σ_{k≠j} (p_k w_k)², Σ p w² = p_j w_j² + A,
    and every other weight is at most r. -/
lemma key_split (p v : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) (j : Fin T) :
    (∑ k, drop p j k = 1 - p j) ∧ (∀ k, drop p j k ≤ 1 - p j) ∧
    (p j * (v j - wmean p v)) ^ 2 ≤ (1 - p j) * ∑ k, drop p j k * (v k - wmean p v) ^ 2 ∧
    ∑ k, (drop p j k * (v k - wmean p v)) ^ 2 ≤ (1 - p j) * ∑ k, drop p j k * (v k - wmean p v) ^ 2 ∧
    ∑ k, smBack p v k ^ 2 = (p j * (v j - wmean p v)) ^ 2 + ∑ k, (drop p j k * (v k - wmean p v)) ^ 2 ∧
    ∑ k, p k * (v k - wmean p v) ^ 2
      = p j * (v j - wmean p v) ^ 2 + ∑ k, drop p j k * (v k - wmean p v) ^ 2 := by
  set D := wmean p v with hD
  have hd0 : ∀ k, 0 ≤ drop p j k := fun k => by unfold drop; split_ifs <;> simp [h0 k]
  have hsum : ∑ k, drop p j k = 1 - p j := by
    have := split_at p j
    unfold drop
    linarith
  have hle : ∀ k, drop p j k ≤ 1 - p j := fun k =>
    hsum ▸ Finset.single_le_sum (f := drop p j) (fun i _ => hd0 i) (Finset.mem_univ k)
  have hdrop_mul : ∀ (g : Fin T → ℝ), ∑ k, (if k = j then 0 else p k * g k) = ∑ k, drop p j k * g k := by
    intro g
    exact Finset.sum_congr rfl fun k _ => by unfold drop; split_ifs <;> simp
  -- Σ_{k≠j} p_k w_k = -p_j w_j
  have hlin : ∑ k, drop p j k * (v k - D) = -(p j * (v j - D)) := by
    have h := split_at (fun k => p k * (v k - D)) j
    rw [sum_p_dev p v h1, hdrop_mul (fun k => v k - D)] at h
    linarith
  -- Cauchy–Schwarz with the weights drop p j
  have hcs : (∑ k, drop p j k * (v k - D)) ^ 2
      ≤ (∑ k, drop p j k) * ∑ k, drop p j k * (v k - D) ^ 2 :=
    Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun k _ => hd0 k)
      (fun k _ => mul_nonneg (hd0 k) (sq_nonneg _)) (fun k _ => le_of_eq (by ring))
  rw [hlin, hsum, neg_sq] at hcs
  refine ⟨hsum, hle, hcs, ?_, ?_, ?_⟩
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    have := mul_le_mul_of_nonneg_right (hle k) (mul_nonneg (hd0 k) (sq_nonneg (v k - D)))
    nlinarith
  · have h := split_at (fun k => smBack p v k ^ 2) j
    rw [h]
    refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun k _ => ?_)
    unfold drop smBack; split_ifs <;> simp [hD]
  · have h := split_at (fun k => p k * (v k - D) ^ 2) j
    rw [h, hdrop_mul (fun k => (v k - D) ^ 2)]

/-- For any weights, Σ dS² ≤ ½ Σ p (v - D)² (the derivative's eigenvalues are at most ½). -/
theorem smBack_le_half_var (p v : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) :
    ∑ k, smBack p v k ^ 2 ≤ 1 / 2 * ∑ k, p k * (v k - wmean p v) ^ 2 := by
  by_cases hall : ∀ k, p k ≤ 1 / 2
  · exact (smBack_le_pmax p v h0 h1 (1 / 2) hall).1
  simp only [not_forall, not_le] at hall
  obtain ⟨j, hj⟩ := hall
  obtain ⟨-, -, hX, hB, hS, hV⟩ := key_split p v h0 h1 j
  rw [hS, hV]
  set D := wmean p v
  set A := ∑ k, drop p j k * (v k - D) ^ 2
  have hA : 0 ≤ A := Finset.sum_nonneg fun k _ => mul_nonneg
    (by unfold drop; split_ifs <;> simp [h0 k]) (sq_nonneg _)
  set y := (v j - D) ^ 2 with hy
  have hy0 : 0 ≤ y := sq_nonneg _
  have hp1 := p_le_one p h0 h1 j
  have hX' : p j ^ 2 * y ≤ (1 - p j) * A := by rw [hy, ← mul_pow]; exact hX
  -- (p_j - ½) p_j (p_j y) ≤ (p_j - ½)(1 - p_j) A ≤ (p_j - ½) p_j A, then divide by p_j
  have k1 : (p j - 1 / 2) * (p j ^ 2 * y) ≤ (p j - 1 / 2) * ((1 - p j) * A) :=
    mul_le_mul_of_nonneg_left hX' (by linarith)
  have k2 : (p j - 1 / 2) * ((1 - p j) * A) ≤ (p j - 1 / 2) * (p j * A) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (by linarith) hA) (by linarith)
  have k3 : p j * ((p j - 1 / 2) * (p j * y)) ≤ p j * ((p j - 1 / 2) * A) := by nlinarith
  have k4 : (p j - 1 / 2) * (p j * y) ≤ (p j - 1 / 2) * A :=
    le_of_mul_le_mul_left k3 (by linarith)
  have hXy : (p j * (v j - D)) ^ 2 = p j ^ 2 * y := by rw [hy]; ring
  rw [hXy]
  nlinarith

/-- For any weights, the weighted variance is at most ½ Σ v²: 2 Var = Σ_jk p_j p_k (v_j - v_k)²
    ≤ 4 Σ p_j (1 - p_j) v_j² ≤ Σ v². -/
theorem weighted_var_le_half (p v : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) :
    ∑ k, p k * (v k - wmean p v) ^ 2 ≤ 1 / 2 * ∑ k, v k ^ 2 := by
  have hdbl : ∑ j, ∑ k, p j * p k * (v j - v k) ^ 2 = 2 * ∑ k, p k * (v k - wmean p v) ^ 2 := by
    rw [weighted_var p v h1]
    have hpt : ∀ j k, p j * p k * (v j - v k) ^ 2
        = p j * v j ^ 2 * p k - 2 * (v j * p j) * (v k * p k) + p j * (p k * v k ^ 2) := by
      intro j k; ring
    simp only [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, h1]
    have : ∑ k, v k * p k = wmean p v := rfl
    rw [this]
    ring
  have hbound : ∀ j k, p j * p k * (v j - v k) ^ 2
      ≤ 2 * (p j * v j ^ 2) * p k + 2 * p j * (p k * v k ^ 2)
        - (if j = k then 4 * (p j ^ 2 * v j ^ 2) else 0) := by
    intro j k
    split_ifs with h
    · subst h; nlinarith [h0 j, sq_nonneg (v j)]
    · nlinarith [mul_nonneg (h0 j) (h0 k), sq_nonneg (v j + v k)]
  have hsum := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) =>
    Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => hbound j k
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, h1,
    Finset.sum_ite_eq, Finset.mem_univ, ite_true] at hsum
  rw [hdbl] at hsum
  have hq : ∀ j, 4 * (p j * v j ^ 2) - 4 * (p j ^ 2 * v j ^ 2) ≤ v j ^ 2 := by
    intro j; nlinarith [sq_nonneg (2 * p j - 1), sq_nonneg (v j), mul_nonneg (sq_nonneg (2 * p j - 1)) (sq_nonneg (v j))]
  have hq' := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hq j
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hq'
  linarith

/-- For any weights, Σ dS² ≤ ¼ Σ v² (best constant: two keys of weight ½, v = (1, -1)). -/
theorem smBack_le_quarter (p v : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) :
    ∑ k, smBack p v k ^ 2 ≤ 1 / 4 * ∑ k, v k ^ 2 := by
  have := smBack_le_half_var p v h0 h1
  have := weighted_var_le_half p v h0 h1
  linarith

/-- Saturation: for every key j, Σ dS² ≤ 8 (1 - p_j)² Σ v². -/
theorem smBack_le_saturated (p v : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) (j : Fin T) :
    ∑ k, smBack p v k ^ 2 ≤ 8 * (1 - p j) ^ 2 * ∑ k, v k ^ 2 := by
  obtain ⟨hsum, hle, hX, hB, hS, -⟩ := key_split p v h0 h1 j
  rw [hS]
  set D := wmean p v
  set A := ∑ k, drop p j k * (v k - D) ^ 2
  set V := ∑ k, v k ^ 2
  have hd0 : ∀ k, 0 ≤ drop p j k := fun k => by unfold drop; split_ifs <;> simp [h0 k]
  have hr : 0 ≤ 1 - p j := by linarith [p_le_one p h0 h1 j]
  obtain ⟨hD1, hD2⟩ := wmean_sq_le p v h0 h1
  have hA : A ≤ 4 * (1 - p j) * V := by
    have h2 : ∀ k, drop p j k * (v k - D) ^ 2 ≤ 2 * (drop p j k * v k ^ 2) + 2 * D ^ 2 * drop p j k := by
      intro k; nlinarith [hd0 k, sq_nonneg (v k + D), mul_nonneg (hd0 k) (sq_nonneg (v k + D))]
    have h3 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => h2 k
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hsum] at h3
    have h4 : ∑ k, drop p j k * v k ^ 2 ≤ (1 - p j) * V := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hle k) (sq_nonneg _)
    have h5 : D ^ 2 ≤ V := hD1.trans hD2
    nlinarith [mul_le_mul_of_nonneg_left h5 hr]
  nlinarith [mul_le_mul_of_nonneg_left hA hr]

/-- The worst-case gain is Θ(p_max (1 - p_max)): for a top key j (every weight ≤ p_j),
    Σ dS² ≤ 32 (p_j (1 - p_j))² Σ v² for every v. -/
theorem smBack_le_top (p v : Fin T → ℝ) (h0 : ∀ k, 0 ≤ p k) (h1 : ∑ k, p k = 1) (j : Fin T)
    (htop : ∀ k, p k ≤ p j) :
    ∑ k, smBack p v k ^ 2 ≤ 32 * (p j * (1 - p j)) ^ 2 * ∑ k, v k ^ 2 := by
  have hV : 0 ≤ ∑ k, v k ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  have hp1 := p_le_one p h0 h1 j
  rcases le_total (p j) (1 / 2) with h | h
  · have := (smBack_le_pmax p v h0 h1 (p j) htop).2
    have hc : p j ^ 2 ≤ 32 * (p j * (1 - p j)) ^ 2 := by
      have : (1 : ℝ) / 4 ≤ (1 - p j) ^ 2 := by nlinarith
      nlinarith [sq_nonneg (p j), mul_le_mul_of_nonneg_left this (sq_nonneg (p j))]
    nlinarith [mul_le_mul_of_nonneg_right hc hV]
  · have := smBack_le_saturated p v h0 h1 j
    have hc : 8 * (1 - p j) ^ 2 ≤ 32 * (p j * (1 - p j)) ^ 2 := by
      have : (1 : ℝ) / 4 ≤ p j ^ 2 := by nlinarith
      nlinarith [sq_nonneg (1 - p j), mul_le_mul_of_nonneg_left this (sq_nonneg (1 - p j))]
    nlinarith [mul_le_mul_of_nonneg_right hc hV]

/-- Lower bound: a unit gradient on key j gives Σ dS² ≥ (p_j (1 - p_j))². -/
theorem smBack_ge_single (p : Fin T → ℝ) (j : Fin T) :
    (p j * (1 - p j)) ^ 2 ≤ ∑ k, smBack p (fun i => if i = j then 1 else 0) k ^ 2 := by
  have hD : wmean p (fun i => if i = j then (1 : ℝ) else 0) = p j := by
    unfold wmean
    simp [ite_mul]
  calc (p j * (1 - p j)) ^ 2 = smBack p (fun i => if i = j then 1 else 0) j ^ 2 := by
        unfold smBack; rw [hD]; simp
    _ ≤ ∑ k, smBack p (fun i => if i = j then 1 else 0) k ^ 2 :=
        Finset.single_le_sum (f := fun k => smBack p (fun i => if i = j then 1 else 0) k ^ 2)
          (fun k _ => sq_nonneg _) (Finset.mem_univ j)

/-- Attainment of the pmax² bound: if v vanishes off the keys of weight c and has weighted mean 0,
    Σ dS² = c² Σ v². -/
theorem smBack_attain (p v : Fin T → ℝ) (c : ℝ) (hsupp : ∀ k, p k = c ∨ v k = 0)
    (hmean : ∑ j, v j * p j = 0) :
    ∑ k, smBack p v k ^ 2 = c ^ 2 * ∑ k, v k ^ 2 := by
  have hD : wmean p v = 0 := hmean
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  unfold smBack
  rw [hD]
  rcases hsupp k with h | h <;> rw [h] <;> ring

end TensorEngine.AttnCalc
