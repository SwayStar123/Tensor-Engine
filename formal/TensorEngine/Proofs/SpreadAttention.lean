/- Proofs of area SpreadAttention (`tensor_engine/claims/spread_attention.py`): repeated-key spread, the softmax
   derivative's noncancellation condition (P42), and the score comparison and concentration bounds (P49). -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.Fin
import TensorEngine.Generated.SpreadAttention
import TensorEngine.Proofs.AttentionBasic

open Finset

namespace TensorEngine

open Ops

/-- Every weight at most P (P ≥ 0) gives Σ_k P_k² ≤ P. -/
lemma causalSoftmaxRow_sq_sum_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (P : ℝ)
    (h : ∀ k, causalSoftmaxRow q s k ≤ P) : ∑ k, causalSoftmaxRow q s k ^ 2 ≤ P := by
  calc ∑ k, causalSoftmaxRow q s k ^ 2 ≤ ∑ k, P * causalSoftmaxRow q s k :=
        Finset.sum_le_sum fun k _ => by
          rw [sq]; exact mul_le_mul_of_nonneg_right (h k) (causalSoftmaxRow_nonneg q s k)
    _ = P := by rw [← Finset.mul_sum, causalSoftmaxRow_sum, mul_one]

lemma causalSoftmaxRow_sq_sum_pos {T : ℕ} (q : Fin T) (s : Fin T → ℝ) :
    0 < ∑ k, causalSoftmaxRow q s k ^ 2 := by
  have hq : 0 < causalSoftmaxRow q s q := by
    rw [causalSoftmaxRow_eq]
    simp only [le_refl, ↓reduceIte]
    exact div_pos (Real.exp_pos _) (lt_of_lt_of_le (Real.exp_pos (s q))
      (Finset.single_le_sum (f := fun j => if j ≤ q then Real.exp (s j) else 0)
        (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ q) |>.trans_eq' (by simp)))
  exact lt_of_lt_of_le (pow_pos hq 2)
    (Finset.single_le_sum (f := fun k => causalSoftmaxRow q s k ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ q))

/-- K_eff = 1 / Σ P² ≥ 1 / P when every weight is at most P. -/
lemma causalSoftmaxRow_keff {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (P : ℝ)
    (h : ∀ k, causalSoftmaxRow q s k ≤ P) : 1 / P ≤ 1 / ∑ k, causalSoftmaxRow q s k ^ 2 :=
  one_div_le_one_div_of_le (causalSoftmaxRow_sq_sum_pos q s) (causalSoftmaxRow_sq_sum_le q s P h)

/-- The backward map ignores a constant shift of the signal (J 1 = 0). -/
lemma causalSoftmaxBackRow_shift {T : ℕ} (q : Fin T) (s v : Fin T → ℝ) (c : ℝ) (k : Fin T) :
    causalSoftmaxBackRow q s (fun j => v j - c) k = causalSoftmaxBackRow q s v k := by
  have hD : ∑ j, (v j - c) * causalSoftmaxRow q s j = ∑ j, v j * causalSoftmaxRow q s j - c := by
    simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, causalSoftmaxRow_sum, mul_one]
  rw [causalSoftmaxBackRow_apply, causalSoftmaxBackRow_apply, hD]
  ring

/-- Σ over 2m keys of a two-valued function split at m. -/
lemma two_type_sum {m : ℕ} (f g : ℝ) :
    ∑ j : Fin (2 * m), (if (j : ℕ) < m then f else g) = m * f + m * g := by
  have h1 : (Finset.univ.filter fun j : Fin (2 * m) => (j : ℕ) < m).card = m := by
    rw [Fin.card_filter_val_lt]; omega
  have h2 := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin (2 * m))))
    (fun j : Fin (2 * m) => (j : ℕ) < m)
  rw [Finset.card_univ, Fintype.card_fin, h1] at h2
  rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul, h1,
    show (Finset.univ.filter fun j : Fin (2 * m) => ¬ (j : ℕ) < m).card = m by omega]

/-- Two key types of m each, scores t and 0, over a full row of 2m keys. -/
lemma two_type_row {m : ℕ} (q : Fin (2 * m)) (hq : (q : ℕ) + 1 = 2 * m) (t : ℝ) (k : Fin (2 * m)) :
    causalSoftmaxRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) k
      = (if (k : ℕ) < m then Real.exp t else 1) / ((m : ℝ) * (Real.exp t + 1)) := by
  have hall : ∀ j : Fin (2 * m), j ≤ q := fun j => Fin.le_def.mpr (by omega)
  have hexp : ∀ j : Fin (2 * m), Real.exp (if (j : ℕ) < m then t else 0) = if (j : ℕ) < m then Real.exp t else 1 :=
    fun j => by split_ifs <;> simp
  rw [causalSoftmaxRow_eq]
  simp only [hall, ↓reduceIte, hexp, two_type_sum]
  ring

lemma two_type_K {m : ℕ} (q : Fin (2 * m)) (hq : (q : ℕ) + 1 = 2 * m) : (((q : ℕ) : ℝ) + 1) = 2 * m := by
  exact_mod_cast hq

lemma two_type_m_pos {m : ℕ} (q : Fin (2 * m)) : (0 : ℝ) < m := by
  have := q.isLt
  exact_mod_cast (by omega : 0 < m)

/-- The two-type row's backward signal ±1 by type: Σ_k dS_k² = 8 E² / (m (E + 1)⁴), E = e^t. -/
lemma two_type_back {m : ℕ} (q : Fin (2 * m)) (hq : (q : ℕ) + 1 = 2 * m) (t : ℝ) :
    ∑ k, causalSoftmaxBackRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0)
        (fun j : Fin (2 * m) => if (j : ℕ) < m then (1 : ℝ) else -1) k ^ 2
      = 8 * Real.exp t ^ 2 / ((m : ℝ) * (Real.exp t + 1) ^ 4) := by
  have hm := two_type_m_pos q
  have hE : 0 < Real.exp t := Real.exp_pos t
  have hrow := two_type_row q hq t
  have hpt : ∀ j : Fin (2 * m), (if (j : ℕ) < m then (1 : ℝ) else -1)
      * causalSoftmaxRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) j
      = if (j : ℕ) < m then Real.exp t / (m * (Real.exp t + 1)) else -1 / (m * (Real.exp t + 1)) := by
    intro j; rw [hrow]; split_ifs <;> ring
  have hD : ∑ j : Fin (2 * m), (if (j : ℕ) < m then (1 : ℝ) else -1)
      * causalSoftmaxRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) j
      = (Real.exp t - 1) / (Real.exp t + 1) := by
    simp only [hpt, two_type_sum]
    field_simp
    ring
  have hdS : ∀ k : Fin (2 * m), causalSoftmaxBackRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0)
      (fun j : Fin (2 * m) => if (j : ℕ) < m then (1 : ℝ) else -1) k ^ 2
      = if (k : ℕ) < m then 4 * Real.exp t ^ 2 / ((m : ℝ) ^ 2 * (Real.exp t + 1) ^ 4)
        else 4 * Real.exp t ^ 2 / ((m : ℝ) ^ 2 * (Real.exp t + 1) ^ 4) := by
    intro k
    rw [causalSoftmaxBackRow_apply, hD, hrow]
    split_ifs <;> field_simp <;> ring
  simp only [hdS, two_type_sum]
  field_simp
  ring

/-- The two-type signal's masked squared norm is 2m. -/
lemma two_type_nrm {m : ℕ} (q : Fin (2 * m)) (hq : (q : ℕ) + 1 = 2 * m) :
    ∑ k : Fin (2 * m), (if k ≤ q then (fun j : Fin (2 * m) => if (j : ℕ) < m then (1 : ℝ) else -1) k ^ 2 else 0)
      = 2 * m := by
  have hall : ∀ j : Fin (2 * m), j ≤ q := fun j => Fin.le_def.mpr (by omega)
  have hpt : ∀ k : Fin (2 * m), (if k ≤ q then (fun j : Fin (2 * m) => if (j : ℕ) < m then (1 : ℝ) else -1) k ^ 2
      else 0) = if (k : ℕ) < m then 1 else 1 := fun k => by simp only [hall, ↓reduceIte]; split_ifs <;> norm_num
  simp only [hpt, two_type_sum]
  ring

theorem softmax_repeated_key_spread_identity_holds : softmax_repeated_key_spread_identity := by
  refine ⟨fun T q s cls δ hδ hsame hcount => ?_, fun T q s M hM => ?_, fun m q hq => ⟨fun t => ?_, fun c hc => ?_⟩⟩
  · have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
    have hP : 0 < δ * (((q : ℕ) : ℝ) + 1) := mul_pos hδ hK
    have hmax : ∀ k, causalSoftmaxRow q s k ≤ 1 / (δ * (((q : ℕ) : ℝ) + 1)) := by
      intro k
      by_cases hk : k ≤ q
      · set C := Finset.univ.filter fun j => j ≤ q ∧ cls j = cls k
        have heq : ∀ j ∈ C, causalSoftmaxRow q s j = causalSoftmaxRow q s k := by
          intro j hj
          obtain ⟨hjq, hjk⟩ := (Finset.mem_filter.mp hj).2
          rw [causalSoftmaxRow_eq, causalSoftmaxRow_eq, hsame j k hjq hk hjk]
          simp only [hjq, hk, ↓reduceIte]
        have hmass : (C.card : ℝ) * causalSoftmaxRow q s k ≤ 1 := by
          calc (C.card : ℝ) * causalSoftmaxRow q s k = ∑ j ∈ C, causalSoftmaxRow q s j := by
                rw [Finset.sum_congr rfl heq, Finset.sum_const, nsmul_eq_mul]
            _ ≤ ∑ j, causalSoftmaxRow q s j :=
                Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
                  fun j _ _ => causalSoftmaxRow_nonneg q s j
            _ = 1 := causalSoftmaxRow_sum q s
        rw [le_div_iff₀ hP]
        nlinarith [hcount k hk, causalSoftmaxRow_nonneg q s k]
      · rw [causalSoftmaxRow_masked q s k hk]; positivity
    refine ⟨hmax, ?_⟩
    simpa [one_div_one_div] using causalSoftmaxRow_keff q s _ hmax
  · have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
    have hmax : ∀ k, causalSoftmaxRow q s k ≤ Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1) := by
      intro k
      by_cases hk : k ≤ q
      · exact (causalSoftmaxRow_spread q s M hM k hk).2
      · rw [causalSoftmaxRow_masked q s k hk]; positivity
    have h := causalSoftmaxRow_keff q s _ hmax
    rwa [one_div_div, div_eq_mul_inv, ← Real.exp_neg, mul_comm] at h
  · have hK := two_type_K q hq
    refine ⟨fun j k _ _ hjk => ?_, fun k _ => ?_, two_type_row q hq t⟩
    · by_cases hj : (j : ℕ) < m <;> by_cases hk : (k : ℕ) < m <;> simp [hj, hk] at hjk ⊢
    · have hall : ∀ j : Fin (2 * m), j ≤ q := fun j => Fin.le_def.mpr (by omega)
      have h1 : (Finset.univ.filter fun j : Fin (2 * m) => (j : ℕ) < m).card = m := by
        rw [Fin.card_filter_val_lt]; omega
      have h2 := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin (2 * m))))
        (fun j : Fin (2 * m) => (j : ℕ) < m)
      rw [Finset.card_univ, Fintype.card_fin, h1] at h2
      have hcard : (Finset.univ.filter fun j : Fin (2 * m) =>
          j ≤ q ∧ decide ((j : ℕ) < m) = decide ((k : ℕ) < m)).card = m := by
        by_cases hk : (k : ℕ) < m
        · rw [show (Finset.univ.filter fun j : Fin (2 * m) =>
              j ≤ q ∧ decide ((j : ℕ) < m) = decide ((k : ℕ) < m))
              = Finset.univ.filter fun j : Fin (2 * m) => (j : ℕ) < m by ext j; simp [hall j, hk], h1]
        · rw [show (Finset.univ.filter fun j : Fin (2 * m) =>
              j ≤ q ∧ decide ((j : ℕ) < m) = decide ((k : ℕ) < m))
              = Finset.univ.filter fun j : Fin (2 * m) => ¬ (j : ℕ) < m by ext j; simp [hall j, hk]]
          omega
      rw [hcard, hK]
      ring_nf
      exact le_rfl
  · have hm := two_type_m_pos q
    have hK := two_type_K q hq
    have h1c : 0 < 1 - c := by linarith
    refine ⟨Real.log (1 / (1 - c)), fun k hk => ?_⟩
    rw [two_type_row q hq, Real.exp_log (by positivity), hK]
    simp only [hk, ↓reduceIte]
    have hE : (1 : ℝ) / (1 - c) + 1 = (2 - c) / (1 - c) := by field_simp; ring
    rw [hE, show c * (1 / (1 / 2 * (2 * (m : ℝ)))) = c / m by field_simp,
      show 1 / (1 - c) / ((m : ℝ) * ((2 - c) / (1 - c))) = 1 / (m * (2 - c)) by field_simp]
    rw [div_lt_div_iff₀ hm (by nlinarith)]
    nlinarith [sq_pos_of_pos h1c]

theorem softmax_derivative_noncancellation_identity_holds : softmax_derivative_noncancellation_identity := by
  -- (17), upper side: the signal's masked mean can be subtracted first (J 1 = 0)
  have upper : ∀ (T : ℕ) (q : Fin T) (s v : Fin T → ℝ) (b : ℝ),
      (∀ k, k ≤ q → causalSoftmaxRow q s k ≤ b / (((q : ℕ) : ℝ) + 1)) →
      ∑ k, causalSoftmaxBackRow q s v k ^ 2 ≤ (b / (((q : ℕ) : ℝ) + 1)) ^ 2 *
        ∑ k, (if k ≤ q then (v k - (∑ j, if j ≤ q then v j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0) := by
    intro T q s v b hb
    have h := causalSoftmaxBackRow_sq_le q s
      (fun j => v j - (∑ j, if j ≤ q then v j else 0) / (((q : ℕ) : ℝ) + 1)) _ hb
    simpa only [causalSoftmaxBackRow_shift] using h
  have dev_le : ∀ (T : ℕ) (q : Fin T) (v : Fin T → ℝ),
      ∑ k, (if k ≤ q then (v k - (∑ j, if j ≤ q then v j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
        ≤ ∑ k, (if k ≤ q then v k ^ 2 else 0) := by
    intro T q v
    have h := masked_sq_dev q v 0
    simp only [sub_zero] at h
    rw [h]
    exact le_add_of_nonneg_right (mul_nonneg (by positivity) (sq_nonneg _))
  refine ⟨fun T q s v a b ha hab => ?_, fun T q s v a b ε ha hε hab hnc => ?_,
    fun T q s v b c0 hb hmax hlow => ?_, fun T q s c k => ?_, fun m q hq => ⟨fun t => ?_, fun c hc => ?_⟩⟩
  · exact ⟨causalSoftmaxBackRow_sq_ge q s v _ (by positivity) fun k hk => (hab k hk).1,
      upper T q s v b fun k hk => (hab k hk).2⟩
  · have hlo := causalSoftmaxBackRow_sq_ge q s v _ (by positivity) fun k hk => (hab k hk).1
    refine ⟨?_, (upper T q s v b fun k hk => (hab k hk).2).trans
      (mul_le_mul_of_nonneg_left (dev_le T q v) (sq_nonneg _))⟩
    calc (a * ε / (((q : ℕ) : ℝ) + 1)) ^ 2 * ∑ k, (if k ≤ q then v k ^ 2 else 0)
        = (a / (((q : ℕ) : ℝ) + 1)) ^ 2 * (ε ^ 2 * ∑ k, (if k ≤ q then v k ^ 2 else 0)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hnc (sq_nonneg _)
      _ ≤ _ := hlo
  · have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
    have h := hlow.trans (upper T q s v b hmax)
    set N := ∑ k, (if k ≤ q then v k ^ 2 else 0)
    set D := ∑ k, (if k ≤ q then (v k - (∑ j, if j ≤ q then v j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
    calc (c0 / b) ^ 2 * N = ((((q : ℕ) : ℝ) + 1) / b) ^ 2 * ((c0 / (((q : ℕ) : ℝ) + 1)) ^ 2 * N) := by
          field_simp
      _ ≤ ((((q : ℕ) : ℝ) + 1) / b) ^ 2 * ((b / (((q : ℕ) : ℝ) + 1)) ^ 2 * D) :=
          mul_le_mul_of_nonneg_left h (sq_nonneg _)
      _ = D := by field_simp
  · rw [causalSoftmaxBackRow_apply]
    simp only [← Finset.mul_sum, causalSoftmaxRow_sum, mul_one, sub_self, mul_zero]
  · have hm := two_type_m_pos q
    have hK := two_type_K q hq
    have hall : ∀ j : Fin (2 * m), j ≤ q := fun j => Fin.le_def.mpr (by omega)
    have hE : 0 < Real.exp t := Real.exp_pos t
    refine ⟨fun k => ?_, ?_, ?_⟩
    · rw [two_type_row q hq t, hK, div_le_div_iff₀ (by positivity) (by positivity)]
      split_ifs <;> nlinarith
    · simp only [hall, ↓reduceIte, two_type_sum]
      ring
    · rw [two_type_back q hq t, two_type_nrm q hq, hK]
      field_simp
      ring
  · have hm := two_type_m_pos q
    have hK := two_type_K q hq
    refine ⟨Real.log (8 / c), ?_⟩
    rw [two_type_back q hq, two_type_nrm q hq, hK, Real.exp_log (by positivity)]
    set E : ℝ := 8 / c with hEdef
    have hcE : c * E = 8 := by rw [hEdef]; field_simp
    have hE : 0 < E := by positivity
    have hXY : 4 * E < c * (E + 1) ^ 2 := by nlinarith
    rw [div_lt_iff₀ (by positivity)]
    have hsq : (4 * E) ^ 2 < (c * (E + 1) ^ 2) ^ 2 := by
      exact pow_lt_pow_left₀ hXY (by positivity) (by norm_num)
    field_simp
    nlinarith [hsq, hm]

/-! ### Score comparison and concentration (P49) -/

lemma causalSoftmaxRow_Z_pos {T : ℕ} (q : Fin T) (s : Fin T → ℝ) :
    0 < ∑ j, (if j ≤ q then Real.exp (s j) else 0) :=
  lt_of_lt_of_le (by simpa using Real.exp_pos (s q))
    (Finset.single_le_sum (f := fun j => if j ≤ q then Real.exp (s j) else 0)
      (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ q))

lemma exp_neg_mul_le {x a b : ℝ} (h : a ≤ Real.exp x * b) : Real.exp (-x) * a ≤ b :=
  calc Real.exp (-x) * a ≤ Real.exp (-x) * (Real.exp x * b) := mul_le_mul_of_nonneg_left h (Real.exp_pos _).le
    _ = b := by rw [← mul_assoc, ← Real.exp_add]; simp

/-- Raw scores within r of each other: each weight is within e^{2r} (one side; the other by symmetry). -/
lemma causalSoftmaxRow_le_exp_mul {T : ℕ} (q : Fin T) (s s' : Fin T → ℝ) (r : ℝ)
    (h : ∀ j, j ≤ q → |s j - s' j| ≤ r) (k : Fin T) :
    causalSoftmaxRow q s k ≤ Real.exp (2 * r) * causalSoftmaxRow q s' k := by
  by_cases hk : k ≤ q
  swap
  · rw [causalSoftmaxRow_masked q s k hk, causalSoftmaxRow_masked q s' k hk]; simp
  have hZ := causalSoftmaxRow_Z_pos q s
  have hZ' := causalSoftmaxRow_Z_pos q s'
  have hZle : ∑ j, (if j ≤ q then Real.exp (s' j) else 0)
      ≤ Real.exp r * ∑ j, (if j ≤ q then Real.exp (s j) else 0) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    split_ifs with hj
    · rw [← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (h j hj)).1])
    · simp
  have hnum : Real.exp (s k) ≤ Real.exp r * Real.exp (s' k) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (h k hk)).2])
  have e2 : Real.exp (2 * r) = Real.exp r * Real.exp r := by rw [← Real.exp_add]; ring_nf
  rw [causalSoftmaxRow_eq, causalSoftmaxRow_eq]
  simp only [hk, ↓reduceIte]
  rw [← mul_div_assoc, div_le_div_iff₀ hZ hZ', e2]
  calc Real.exp (s k) * ∑ j, (if j ≤ q then Real.exp (s' j) else 0)
      ≤ (Real.exp r * Real.exp (s' k)) * (Real.exp r * ∑ j, (if j ≤ q then Real.exp (s j) else 0)) :=
        mul_le_mul hnum hZle hZ'.le (by positivity)
    _ = _ := by ring

lemma abs_sub_comm_hyp {T : ℕ} {q : Fin T} {s s' : Fin T → ℝ} {r : ℝ} (h : ∀ j, j ≤ q → |s j - s' j| ≤ r) :
    ∀ j, j ≤ q → |s' j - s j| ≤ r := fun j hj => by rw [abs_sub_comm]; exact h j hj

lemma causalSoftmaxRow_sq_sum_le_exp {T : ℕ} (q : Fin T) (s s' : Fin T → ℝ) (r : ℝ)
    (h : ∀ j, j ≤ q → |s j - s' j| ≤ r) :
    ∑ k, causalSoftmaxRow q s k ^ 2 ≤ Real.exp (4 * r) * ∑ k, causalSoftmaxRow q s' k ^ 2 := by
  have e4 : Real.exp (4 * r) = Real.exp (2 * r) ^ 2 := by rw [← Real.exp_nat_mul]; ring_nf
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun k _ => ?_
  calc causalSoftmaxRow q s k ^ 2 ≤ (Real.exp (2 * r) * causalSoftmaxRow q s' k) ^ 2 :=
        pow_le_pow_left₀ (causalSoftmaxRow_nonneg q s k) (causalSoftmaxRow_le_exp_mul q s s' r h k) 2
    _ = _ := by rw [e4]; ring

lemma one_div_le_exp_mul {X X' e : ℝ} (hX : 0 < X) (hX' : 0 < X') (h : X' ≤ e * X) : 1 / X ≤ e * (1 / X') := by
  rw [mul_one_div, div_le_div_iff₀ hX hX']
  linarith

/-- The finite core of the score transfer: weights, K_eff and P_max move by at most e^{2r}, e^{4r}, e^{2r}. -/
theorem causalSoftmaxRow_score_comparison {T : ℕ} (q : Fin T) (s s' : Fin T → ℝ) (r : ℝ)
    (h : ∀ j, j ≤ q → |s j - s' j| ≤ r) :
    (∀ k, k ≤ q → Real.exp (-(2 * r)) * causalSoftmaxRow q s' k ≤ causalSoftmaxRow q s k ∧
        causalSoftmaxRow q s k ≤ Real.exp (2 * r) * causalSoftmaxRow q s' k) ∧
      (Real.exp (-(4 * r)) * (1 / ∑ k, causalSoftmaxRow q s' k ^ 2) ≤ 1 / ∑ k, causalSoftmaxRow q s k ^ 2 ∧
        1 / ∑ k, causalSoftmaxRow q s k ^ 2 ≤ Real.exp (4 * r) * (1 / ∑ k, causalSoftmaxRow q s' k ^ 2)) ∧
      ∀ pm pm' : ℝ, ((∃ k, k ≤ q ∧ causalSoftmaxRow q s k = pm) ∧ ∀ k, k ≤ q → causalSoftmaxRow q s k ≤ pm) →
        ((∃ k, k ≤ q ∧ causalSoftmaxRow q s' k = pm') ∧ ∀ k, k ≤ q → causalSoftmaxRow q s' k ≤ pm') →
        Real.exp (-(2 * r)) * pm' ≤ pm ∧ pm ≤ Real.exp (2 * r) * pm' := by
  have hs := abs_sub_comm_hyp h
  refine ⟨fun k _ => ⟨exp_neg_mul_le (causalSoftmaxRow_le_exp_mul q s' s r hs k),
      causalSoftmaxRow_le_exp_mul q s s' r h k⟩, ⟨?_, ?_⟩, fun pm pm' ⟨⟨k, hk, hkp⟩, hpm⟩ ⟨⟨k', hk', hkp'⟩, hpm'⟩ => ?_⟩
  · exact exp_neg_mul_le (one_div_le_exp_mul (causalSoftmaxRow_sq_sum_pos q s')
      (causalSoftmaxRow_sq_sum_pos q s) (causalSoftmaxRow_sq_sum_le_exp q s s' r h))
  · exact one_div_le_exp_mul (causalSoftmaxRow_sq_sum_pos q s) (causalSoftmaxRow_sq_sum_pos q s')
      (causalSoftmaxRow_sq_sum_le_exp q s' s r hs)
  · refine ⟨exp_neg_mul_le ?_, ?_⟩
    · rw [← hkp']
      exact (causalSoftmaxRow_le_exp_mul q s' s r hs k').trans
        (mul_le_mul_of_nonneg_left (hpm k' hk') (Real.exp_pos _).le)
    · rw [← hkp]
      exact (causalSoftmaxRow_le_exp_mul q s s' r h k).trans
        (mul_le_mul_of_nonneg_left (hpm' k hk) (Real.exp_pos _).le)

/-- Sharpness of e^{2r}: one key at r among n + 1, the others at -r, against all-zero scores. -/
lemma softmax_score_sharp (r : ℝ) (hr : 0 < r) (c : ℝ) (hc : c < Real.exp (2 * r)) :
    ∃ (n : ℕ) (s : Fin (n + 1) → ℝ), (∀ j, |s j| ≤ r) ∧
      c * causalSoftmaxRow (Fin.last n) (fun _ => 0) (Fin.last n) < causalSoftmaxRow (Fin.last n) s (Fin.last n) := by
  have hE : 0 < Real.exp r := Real.exp_pos r
  have hA : Real.exp (2 * r) = Real.exp r * Real.exp r := by rw [← Real.exp_add]; ring_nf
  obtain ⟨n, hn⟩ := exists_nat_gt (Real.exp (2 * r) * (c - 1) / (Real.exp (2 * r) - c))
  rw [div_lt_iff₀ (by linarith)] at hn
  refine ⟨n, fun j => if j = Fin.last n then r else -r, fun j => ?_, ?_⟩
  · dsimp only
    split_ifs
    · exact (abs_of_pos hr).le
    · rw [abs_neg, abs_of_pos hr]
  · have hall : ∀ j : Fin (n + 1), j ≤ Fin.last n := fun j => Fin.le_last j
    have hne : ∀ i : Fin n, (Fin.castSucc i = Fin.last n) = False := fun i => eq_false (Fin.castSucc_lt_last i).ne
    rw [causalSoftmaxRow_eq, causalSoftmaxRow_eq]
    simp only [hall, ↓reduceIte, Real.exp_zero, Fin.sum_univ_castSucc, hne, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one, Real.exp_neg]
    have hn1 : (0 : ℝ) < n + 1 := by positivity
    have hEF : Real.exp r * (Real.exp r)⁻¹ = 1 := mul_inv_cancel₀ hE.ne'
    rw [← mul_div_assoc, div_lt_div_iff₀ (by positivity) (by positivity)]
    refine lt_of_mul_lt_mul_left (a := Real.exp r) ?_ hE.le
    have e1 : Real.exp r * (c * 1 * (n * (Real.exp r)⁻¹ + Real.exp r)) = c * (Real.exp r * Real.exp r) + c * n := by
      linear_combination (c * n) * hEF
    rw [hA] at hn
    push_cast
    nlinarith

lemma causalSoftmaxRow_concentration {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (A : Finset (Fin T))
    (hA : 0 < ∑ k ∈ A, causalSoftmaxRow q s k) :
    1 / ∑ k, causalSoftmaxRow q s k ^ 2 ≤ (A.card : ℝ) / (∑ k ∈ A, causalSoftmaxRow q s k) ^ 2 := by
  have hsub : ∑ k ∈ A, causalSoftmaxRow q s k ^ 2 ≤ ∑ k, causalSoftmaxRow q s k ^ 2 :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun k _ _ => sq_nonneg _
  rw [div_le_div_iff₀ (causalSoftmaxRow_sq_sum_pos q s) (pow_pos hA 2), one_mul]
  exact sq_sum_le_card_mul_sum_sq.trans (mul_le_mul_of_nonneg_left hsub (Nat.cast_nonneg _))

lemma causalSoftmaxRow_sq_sum_le_max {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (pm : ℝ)
    (hmax : (∃ k, k ≤ q ∧ causalSoftmaxRow q s k = pm) ∧ ∀ k, k ≤ q → causalSoftmaxRow q s k ≤ pm) :
    ∑ k, causalSoftmaxRow q s k ^ 2 ≤ pm := by
  obtain ⟨⟨k0, hk0, rfl⟩, hle⟩ := hmax
  exact causalSoftmaxRow_sq_sum_le q s _ fun k => by
    by_cases hk : k ≤ q
    · exact hle k hk
    · rw [causalSoftmaxRow_masked q s k hk]; exact causalSoftmaxRow_nonneg q s k0

/-- A weight is at most e^{s_k - s_top}: the partition sum contains the top key. -/
lemma causalSoftmaxRow_le_exp_sub {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (k top : Fin T) (hk : k ≤ q)
    (htop : top ≤ q) : causalSoftmaxRow q s k ≤ Real.exp (s k - s top) := by
  have hz := Finset.single_le_sum (f := fun j => if j ≤ q then Real.exp (s j) else 0)
    (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ top)
  simp only [htop, ↓reduceIte] at hz
  rw [causalSoftmaxRow_eq, Real.exp_sub]
  simp only [hk, ↓reduceIte]
  exact div_le_div_of_nonneg_left (Real.exp_pos _).le (Real.exp_pos _) hz

lemma causalSoftmaxRow_outside_mass {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (A : Finset (Fin T)) (top : Fin T)
    (htop : top ≤ q) :
    (∑ k, if k ≤ q ∧ k ∉ A then causalSoftmaxRow q s k else 0)
      ≤ ∑ j, if j ≤ q ∧ j ∉ A then Real.exp (s j - s top) else 0 := by
  refine Finset.sum_le_sum fun k _ => ?_
  split_ifs with h
  · exact causalSoftmaxRow_le_exp_sub q s k top h.1 htop
  · exact le_rfl

lemma causalSoftmaxRow_far_mass {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (top : Fin T) (h : ℝ) (htop : top ≤ q) :
    (∑ k, if k ≤ q ∧ s k ≤ s top - h then causalSoftmaxRow q s k else 0)
      ≤ ((Finset.univ.filter fun k => k ≤ q ∧ s k ≤ s top - h).card : ℝ) * Real.exp (-h) := by
  calc (∑ k, if k ≤ q ∧ s k ≤ s top - h then causalSoftmaxRow q s k else 0)
      = ∑ k ∈ Finset.univ.filter (fun k => k ≤ q ∧ s k ≤ s top - h), causalSoftmaxRow q s k :=
        (Finset.sum_filter _ _).symm
    _ ≤ ∑ k ∈ Finset.univ.filter (fun k => k ≤ q ∧ s k ≤ s top - h), Real.exp (-h) :=
        Finset.sum_le_sum fun k hk => by
          obtain ⟨hkq, hks⟩ := (Finset.mem_filter.mp hk).2
          exact (causalSoftmaxRow_le_exp_sub q s k top hkq htop).trans (Real.exp_le_exp.mpr (by linarith))
    _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]

/-- The two-type row: the first type's mass is e^t / (e^t + 1). -/
lemma two_type_mass {m : ℕ} (q : Fin (2 * m)) (hq : (q : ℕ) + 1 = 2 * m) (t : ℝ) :
    ∑ k ∈ Finset.univ.filter (fun j : Fin (2 * m) => (j : ℕ) < m),
        causalSoftmaxRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) k
      = Real.exp t / (Real.exp t + 1) := by
  have hm := two_type_m_pos q
  have hE : 0 < Real.exp t := Real.exp_pos t
  rw [Finset.sum_filter]
  have hpt : ∀ k : Fin (2 * m), (if (k : ℕ) < m then causalSoftmaxRow q
      (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) k else 0)
      = if (k : ℕ) < m then Real.exp t / ((m : ℝ) * (Real.exp t + 1)) else 0 := fun k => by
    rw [two_type_row q hq]; split_ifs <;> rfl
  simp only [hpt, two_type_sum]
  field_simp
  ring

/-- The two-type row: K_eff = m (e^t + 1)² / (e^{2t} + 1). -/
lemma two_type_keff {m : ℕ} (q : Fin (2 * m)) (hq : (q : ℕ) + 1 = 2 * m) (t : ℝ) :
    1 / ∑ k, causalSoftmaxRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) k ^ 2
      = (m : ℝ) * (Real.exp t + 1) ^ 2 / (Real.exp t ^ 2 + 1) := by
  have hm := two_type_m_pos q
  have hE : 0 < Real.exp t := Real.exp_pos t
  have hpt : ∀ k : Fin (2 * m), causalSoftmaxRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) k ^ 2
      = if (k : ℕ) < m then (Real.exp t / ((m : ℝ) * (Real.exp t + 1))) ^ 2
        else (1 / ((m : ℝ) * (Real.exp t + 1))) ^ 2 := fun k => by
    rw [two_type_row q hq]; split_ifs <;> rfl
  simp only [hpt, two_type_sum]
  field_simp

/-- The two-type row: the second type's mass is 1 / (e^t + 1). -/
lemma two_type_outside {m : ℕ} (q : Fin (2 * m)) (hq : (q : ℕ) + 1 = 2 * m) (t : ℝ) :
    (∑ k, if k ≤ q ∧ k ∉ Finset.univ.filter (fun j : Fin (2 * m) => (j : ℕ) < m) then
        causalSoftmaxRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) k else 0)
      = 1 / (Real.exp t + 1) := by
  have hm := two_type_m_pos q
  have hE : 0 < Real.exp t := Real.exp_pos t
  have hall : ∀ j : Fin (2 * m), j ≤ q := fun j => Fin.le_def.mpr (by omega)
  have hpt : ∀ k : Fin (2 * m), (if k ≤ q ∧ k ∉ Finset.univ.filter (fun j : Fin (2 * m) => (j : ℕ) < m) then
      causalSoftmaxRow q (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) k else 0)
      = if (k : ℕ) < m then 0 else 1 / ((m : ℝ) * (Real.exp t + 1)) := fun k => by
    simp only [hall, true_and, Finset.mem_filter, Finset.mem_univ]
    rw [two_type_row q hq]; split_ifs <;> simp_all
  simp only [hpt, two_type_sum]
  field_simp
  ring

/-- The bound's side: Σ over the second type of e^{s_j - s_top} = m e^{-t}, top a first-type key. -/
lemma two_type_outside_bound {m : ℕ} (q : Fin (2 * m)) (hq : (q : ℕ) + 1 = 2 * m) (t : ℝ)
    (top : Fin (2 * m)) (htop : (top : ℕ) = 0) :
    (∑ j, if j ≤ q ∧ j ∉ Finset.univ.filter (fun j : Fin (2 * m) => (j : ℕ) < m) then
        Real.exp ((fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) j
          - (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) top) else 0)
      = m * Real.exp (-t) := by
  have hm := two_type_m_pos q
  have hm0 : 0 < m := by exact_mod_cast hm
  have hall : ∀ j : Fin (2 * m), j ≤ q := fun j => Fin.le_def.mpr (by omega)
  have hpt : ∀ k : Fin (2 * m), (if k ≤ q ∧ k ∉ Finset.univ.filter (fun j : Fin (2 * m) => (j : ℕ) < m) then
      Real.exp ((fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) k
        - (fun j : Fin (2 * m) => if (j : ℕ) < m then t else 0) top) else 0)
      = if (k : ℕ) < m then 0 else Real.exp (-t) := fun k => by
    simp only [hall, true_and, Finset.mem_filter, Finset.mem_univ, htop, hm0, ↓reduceIte]
    split_ifs <;> simp_all
  simp only [hpt, two_type_sum]
  ring

theorem softmax_score_comparison_identity_holds : softmax_score_comparison_identity :=
  ⟨fun _ q s s' r _ h => causalSoftmaxRow_score_comparison q s s' r h, softmax_score_sharp⟩

theorem softmax_concentration_identity_holds : softmax_concentration_identity := by
  refine ⟨fun _ q s A _ hA => causalSoftmaxRow_concentration q s A hA,
    fun T q s pm hmax => causalSoftmaxRow_sq_sum_le_max q s pm hmax,
    fun T q s A top htop => causalSoftmaxRow_outside_mass q s A top htop,
    fun T q s top h htop => causalSoftmaxRow_far_mass q s top h htop, fun m q hq t => ?_⟩
  have hm := two_type_m_pos q
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast (by have := q.isLt; omega : 0 < m)
  have hall : ∀ j : Fin (2 * m), j ≤ q := fun j => Fin.le_def.mpr (by omega)
  have hE : 0 < Real.exp t := Real.exp_pos t
  have hcard : ((Finset.univ.filter fun j : Fin (2 * m) => (j : ℕ) < m).card : ℝ) = m := by
    have : (Finset.univ.filter fun j : Fin (2 * m) => (j : ℕ) < m).card = m := by
      rw [Fin.card_filter_val_lt]; omega
    exact_mod_cast this
  refine ⟨fun k _ => hall k, ⟨⟨m, by omega⟩, hall _, by simp⟩, two_type_mass q hq t, two_type_keff q hq t, ?_,
    fun top htop => ⟨two_type_outside q hq t, ?_⟩⟩
  · rw [two_type_keff q hq t, two_type_mass q hq t, hcard, div_pow,
      show (m : ℝ) / (Real.exp t ^ 2 / (Real.exp t + 1) ^ 2) = m * (Real.exp t + 1) ^ 2 / Real.exp t ^ 2 by
        field_simp]
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    have : 0 < (m : ℝ) * (Real.exp t + 1) ^ 2 := by positivity
    nlinarith
  · rw [two_type_outside_bound q hq t top htop, Real.exp_neg, ← div_eq_mul_inv, div_lt_div_iff₀ (by positivity) hE]
    nlinarith

end TensorEngine
