/- Lemmas of the `softmax_row_count` claim (`Proofs/Attention.lean` assembles it): the sink softmax's rows are
   sub-stochastic, obey the pmax bound and have pmax <= e^{2M}/(q+1), the constant-score row energy, the two-key row, and the harmonic and
   arithmetic sums of the square causal rows. -/
import Mathlib.NumberTheory.Harmonic.Bounds
import TensorEngine.Proofs.AttentionBasic

open Finset

namespace TensorEngine.AttnCalc

open Ops

/-- The sink row's weights are nonnegative and sum to at most 1 (the sink slot takes the rest). -/
theorem sink_row_facts {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b : ℝ) :
    (∀ k, 0 ≤ causalSinkRow q s b k) ∧ ∑ k, causalSinkRow q s b k ≤ 1 := by
  have hP : ∀ k, causalSinkRow q s b k
      = (if k ≤ q then Real.exp (s k - sinkMax q s b) else 0)
        / ((∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + Real.exp (b - sinkMax q s b)) := by
    intro k
    simp only [causalSinkRow, causalSinkDenom, sumFin_eq_sum, exp_real]
  have ha : ∀ j : Fin T, 0 ≤ (if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) := fun j => by
    split_ifs <;> positivity
  have hS : 0 ≤ ∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0 := Finset.sum_nonneg fun j _ => ha j
  have he : 0 < Real.exp (b - sinkMax q s b) := Real.exp_pos _
  have hD : 0 < (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + Real.exp (b - sinkMax q s b) := by
    linarith
  refine ⟨fun k => ?_, ?_⟩
  · rw [hP k]
    exact div_nonneg (ha k) hD.le
  · rw [Finset.sum_congr rfl fun k _ => hP k, ← Finset.sum_div, div_le_one hD]
    linarith

/-- Σ_k (p_k (v_k - D))² ≤ pmax² Σ_{k≤q} v_k² for sub-stochastic weights p supported on k ≤ q, each at most pmax
there, with D = Σ_j v_j p_j. -/
theorem substochastic_back_sq_le {T : ℕ} (q : Fin T) (p v : Fin T → ℝ) (pmax : ℝ)
    (h0 : ∀ k, 0 ≤ p k) (hm : ∀ k, ¬ k ≤ q → p k = 0) (h1 : ∑ k, p k ≤ 1)
    (hmax : ∀ k, k ≤ q → p k ≤ pmax) :
    ∑ k, (p k * (v k - ∑ j, v j * p j)) ^ 2 ≤ pmax ^ 2 * ∑ k, (if k ≤ q then v k ^ 2 else 0) := by
  obtain ⟨D, hD⟩ : ∃ D : ℝ, D = ∑ j, v j * p j := ⟨_, rfl⟩
  rw [← hD]
  have hpm : 0 ≤ pmax := (h0 q).trans (hmax q le_rfl)
  have hall : ∀ k, p k ≤ pmax := fun k => by
    by_cases hk : k ≤ q
    · exact hmax k hk
    · rw [hm k hk]
      exact hpm
  have s1 : ∑ k, (p k * (v k - D)) ^ 2 ≤ ∑ k, pmax * (p k * (v k - D) ^ 2) := by
    refine Finset.sum_le_sum fun k _ => ?_
    have h := mul_le_mul_of_nonneg_right (hall k) (mul_nonneg (h0 k) (sq_nonneg (v k - D)))
    calc (p k * (v k - D)) ^ 2 = p k * (p k * (v k - D) ^ 2) := by ring
      _ ≤ pmax * (p k * (v k - D) ^ 2) := h
  have hvar : ∑ k, p k * (v k - D) ^ 2
      = ∑ k, p k * v k ^ 2 - 2 * D * D + D ^ 2 * ∑ k, p k := by
    have hpt : ∀ k, p k * (v k - D) ^ 2
        = p k * v k ^ 2 - 2 * D * (v k * p k) + D ^ 2 * p k := fun k => by ring
    simp only [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [← hD]
  have s2 : ∑ k, p k * (v k - D) ^ 2 ≤ ∑ k, p k * v k ^ 2 := by
    rw [hvar]
    nlinarith [sq_nonneg D, mul_nonneg (sq_nonneg D) (sub_nonneg.2 h1)]
  have s3 : ∑ k, p k * v k ^ 2 ≤ pmax * ∑ k, (if k ≤ q then v k ^ 2 else 0) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    by_cases hk : k ≤ q
    · rw [if_pos hk]
      exact mul_le_mul_of_nonneg_right (hmax k hk) (sq_nonneg _)
    · simp [hk, hm k hk]
  calc ∑ k, (p k * (v k - D)) ^ 2 ≤ ∑ k, pmax * (p k * (v k - D) ^ 2) := s1
    _ = pmax * ∑ k, p k * (v k - D) ^ 2 := by rw [Finset.mul_sum]
    _ ≤ pmax * ∑ k, p k * v k ^ 2 := mul_le_mul_of_nonneg_left s2 hpm
    _ ≤ pmax * (pmax * ∑ k, (if k ≤ q then v k ^ 2 else 0)) := mul_le_mul_of_nonneg_left s3 hpm
    _ = pmax ^ 2 * ∑ k, (if k ≤ q then v k ^ 2 else 0) := by ring

/-- One sink row: Σ_k dS_k² ≤ pmax² Σ_{k≤q} v_k² when every visible weight is at most pmax. -/
theorem sink_back_sq_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b : ℝ) (v : Fin T → ℝ) (pmax : ℝ)
    (hmax : ∀ k, k ≤ q → causalSinkRow q s b k ≤ pmax) :
    ∑ k, causalSinkBackRow q s b v k ^ 2 ≤ pmax ^ 2 * ∑ k, (if k ≤ q then v k ^ 2 else 0) := by
  obtain ⟨h0, h1⟩ := sink_row_facts q s b
  have hm : ∀ k, ¬ k ≤ q → causalSinkRow q s b k = 0 := fun k hk => by simp [causalSinkRow, hk]
  have h := substochastic_back_sq_le q (causalSinkRow q s b) v pmax h0 hm h1 hmax
  simp only [causalSinkBackRow_apply]
  exact h

/-- A sink row's visible weights are at most e^{2M}/(q+1) when its visible scores span at most 2M: the sink slot only
adds to the denominator. -/
theorem sink_row_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b M : ℝ)
    (hM : ∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) (k : Fin T) (hk : k ≤ q) :
    causalSinkRow q s b k ≤ Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1) := by
  have hP : causalSinkRow q s b k
      = Real.exp (s k - sinkMax q s b)
        / ((∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + Real.exp (b - sinkMax q s b)) := by
    simp only [causalSinkRow, causalSinkDenom, sumFin_eq_sum, exp_real, if_pos hk]
  set A := Real.exp (s k - sinkMax q s b) with hA
  set S := ∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0 with hS
  have hK : 0 < ((q : ℕ) : ℝ) + 1 := by positivity
  have hpt : ∀ j : Fin T, (if j ≤ q then A * Real.exp (-(2 * M)) else 0)
      ≤ (if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) := fun j => by
    split_ifs with hj
    · rw [hA, ← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [hM k j hk hj])
    · exact le_refl _
  have hc : ∀ j : Fin T, (if j ≤ q then A * Real.exp (-(2 * M)) else 0)
      = A * Real.exp (-(2 * M)) * (if j ≤ q then (1 : ℝ) else 0) := fun j => by
    split_ifs <;> simp
  have hsum : A * Real.exp (-(2 * M)) * (((q : ℕ) : ℝ) + 1) ≤ S := by
    calc A * Real.exp (-(2 * M)) * (((q : ℕ) : ℝ) + 1)
        = ∑ j : Fin T, (if j ≤ q then A * Real.exp (-(2 * M)) else 0) := by
          rw [Finset.sum_congr rfl fun j _ => hc j, ← Finset.mul_sum, sum_ite_le_one q]
      _ ≤ S := Finset.sum_le_sum fun j _ => hpt j
  have hApos : 0 < A := Real.exp_pos _
  have hE : 0 < Real.exp (b - sinkMax q s b) := Real.exp_pos _
  have hSpos : 0 < S := lt_of_lt_of_le (by positivity) hsum
  have hone : Real.exp (2 * M) * Real.exp (-(2 * M)) = 1 := by rw [← Real.exp_add]; simp
  have h1 : Real.exp (2 * M) * (A * Real.exp (-(2 * M)) * (((q : ℕ) : ℝ) + 1)) ≤ Real.exp (2 * M) * S :=
    mul_le_mul_of_nonneg_left hsum (Real.exp_pos _).le
  have h2 : Real.exp (2 * M) * (A * Real.exp (-(2 * M)) * (((q : ℕ) : ℝ) + 1)) = A * (((q : ℕ) : ℝ) + 1) := by
    calc Real.exp (2 * M) * (A * Real.exp (-(2 * M)) * (((q : ℕ) : ℝ) + 1))
        = A * (((q : ℕ) : ℝ) + 1) * (Real.exp (2 * M) * Real.exp (-(2 * M))) := by ring
      _ = A * (((q : ℕ) : ℝ) + 1) := by rw [hone, mul_one]
  have h3 : 0 ≤ Real.exp (2 * M) * Real.exp (b - sinkMax q s b) := by positivity
  rw [hP, div_le_div_iff₀ (by linarith) hK, mul_add]
  linarith

/-- Constant scores: the weights' energy of row q is 1/(q+1). -/
theorem const_row_energy {T : ℕ} (q : Fin T) :
    ∑ k : Fin T, (if k ≤ q then 1 / (((q : ℕ) : ℝ) + 1) else 0) ^ 2 = 1 / (((q : ℕ) : ℝ) + 1) := by
  have hK : 0 < ((q : ℕ) : ℝ) + 1 := by positivity
  have hpt : ∀ k : Fin T, (if k ≤ q then 1 / (((q : ℕ) : ℝ) + 1) else 0) ^ 2
      = (1 / (((q : ℕ) : ℝ) + 1)) ^ 2 * (if k ≤ q then (1 : ℝ) else 0) := fun k => by
    split_ifs <;> simp
  rw [Finset.sum_congr rfl fun k _ => hpt k, ← Finset.mul_sum, sum_ite_le_one q]
  calc (1 / (((q : ℕ) : ℝ) + 1)) ^ 2 * (((q : ℕ) : ℝ) + 1)
      = (1 / (((q : ℕ) : ℝ) + 1)) * ((1 / (((q : ℕ) : ℝ) + 1)) * (((q : ℕ) : ℝ) + 1)) := by ring
    _ = 1 / (((q : ℕ) : ℝ) + 1) := by
      rw [one_div, inv_mul_cancel₀ hK.ne', mul_one]

/-- The cotangent (1, -1, 0, ...) on a two-key row: visible energy 2, visible sum 0. -/
theorem two_key_sums {T : ℕ} (q : Fin T) (hq : (q : ℕ) = 1) :
    (∑ k, if k ≤ q then (if (k : ℕ) = 0 then (1 : ℝ) else if (k : ℕ) = 1 then -1 else 0) ^ 2 else 0) = 2 ∧
    (∑ k, if k ≤ q then (if (k : ℕ) = 0 then (1 : ℝ) else if (k : ℕ) = 1 then -1 else 0) else 0) = 0 := by
  have hT : 0 < T := lt_of_le_of_lt (Nat.zero_le _) q.isLt
  obtain ⟨k0, hk0⟩ : ∃ k0 : Fin T, (k0 : ℕ) = 0 := ⟨⟨0, hT⟩, rfl⟩
  have hle : ∀ k : Fin T, k ≤ q ↔ (k : ℕ) ≤ 1 := fun k => by
    show (k : ℕ) ≤ (q : ℕ) ↔ (k : ℕ) ≤ 1
    rw [hq]
  refine ⟨?_, ?_⟩
  · have hpt : ∀ k : Fin T,
        (if k ≤ q then (if (k : ℕ) = 0 then (1 : ℝ) else if (k : ℕ) = 1 then -1 else 0) ^ 2 else 0)
          = if k ≤ q then (1 : ℝ) else 0 := fun k => by
      by_cases hk : k ≤ q
      · rw [if_pos hk, if_pos hk]
        have h1 := (hle k).1 hk
        rcases (by omega : (k : ℕ) = 0 ∨ (k : ℕ) = 1) with h | h <;> simp [h]
      · rw [if_neg hk, if_neg hk]
    rw [Finset.sum_congr rfl fun k _ => hpt k, sum_ite_le_one q, hq]
    norm_num
  · have hpt : ∀ k : Fin T,
        (if k ≤ q then (if (k : ℕ) = 0 then (1 : ℝ) else if (k : ℕ) = 1 then -1 else 0) else 0)
          = (if k = k0 then (1 : ℝ) else 0) - (if k = q then (1 : ℝ) else 0) := fun k => by
      have hk0' : k = k0 ↔ (k : ℕ) = 0 := by rw [Fin.ext_iff, hk0]
      have hkq' : k = q ↔ (k : ℕ) = 1 := by rw [Fin.ext_iff, hq]
      simp only [hle k, hk0', hkq']
      rcases (by omega : (k : ℕ) = 0 ∨ (k : ℕ) = 1 ∨ 2 ≤ (k : ℕ)) with h | h | h
      · simp [h]
      · simp [h]
      · have h0 : (k : ℕ) ≠ 0 := by omega
        have h1 : (k : ℕ) ≠ 1 := by omega
        have h2 : ¬ (k : ℕ) ≤ 1 := by omega
        simp [h0, h1, h2]
    rw [Finset.sum_congr rfl fun k _ => hpt k, Finset.sum_sub_distrib]
    simp

/-- The harmonic number as a real sum over `range`. -/
theorem harmonic_real (n : ℕ) : (harmonic n : ℝ) = ∑ i ∈ Finset.range n, 1 / ((i : ℝ) + 1) := by
  simp [harmonic]

/-- Square causal rows: Σ_q 1/(q+1) ≤ 1 + log T. -/
theorem harmonic_fin_le (T : ℕ) : (∑ q : Fin T, 1 / (((q : ℕ) : ℝ) + 1)) ≤ 1 + Real.log T :=
  calc (∑ q : Fin T, 1 / (((q : ℕ) : ℝ) + 1))
      = ∑ i ∈ Finset.range T, 1 / ((i : ℝ) + 1) :=
        Fin.sum_univ_eq_sum_range (fun n : ℕ => 1 / ((n : ℝ) + 1)) T
    _ = (harmonic T : ℝ) := (harmonic_real T).symm
    _ ≤ 1 + Real.log T := harmonic_le_one_add_log T

theorem sum_range_succ_real (n : ℕ) : ∑ i ∈ Finset.range n, ((i : ℝ) + 1) = (n : ℝ) * (n + 1) / 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih]
    push_cast
    ring

/-- Square causal rows: Σ_q (q+1) = T (T+1) / 2. -/
theorem sum_fin_succ_real (T : ℕ) : ∑ q : Fin T, (((q : ℕ) : ℝ) + 1) = (T : ℝ) * (T + 1) / 2 :=
  (Fin.sum_univ_eq_sum_range (fun n : ℕ => (n : ℝ) + 1) T).trans (sum_range_succ_real T)

end TensorEngine.AttnCalc
