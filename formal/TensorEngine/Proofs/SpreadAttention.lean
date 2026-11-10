/- Proofs of area SpreadAttention (`tensor_engine/claims/spread_attention.py`): repeated-key spread and the softmax
   derivative's noncancellation condition (P42). -/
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

end TensorEngine
