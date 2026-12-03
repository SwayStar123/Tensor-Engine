/- Lemmas of the `softmax_row_count` claim's executed causal rows (`Proofs/Attention.lean` assembles them): Tq query
   rows over Tk keys, top-left as `primitives.softmax.causal_softmax`'s `tril` (row i sees K_i = min(i + 1, Tk) keys);
   the sums of K_i, 1/K_i, 1/K_i^2 and 1/K_i^3 against m = min(Tq, Tk); a sink row's slot weight, its change
   -p_k p_sink and its coefficient on a row-constant cotangent, p_sink (1 - p_sink). -/
import TensorEngine.Proofs.AttnCalc.RowCount

open Finset

namespace TensorEngine.AttnCalc

open Ops

/-- Σ_{i<n} 1/(i+1)³ ≤ 2 - 2/(n+1). -/
theorem sum_inv_cube_le (n : ℕ) : ∑ i ∈ Finset.range n, 1 / ((i : ℝ) + 1) ^ 3 ≤ 2 - 2 / ((n : ℝ) + 1) := by
  induction n with
  | zero => norm_num
  | succ n ih =>
    rw [Finset.sum_range_succ]
    have h1 : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    have key : 1 / ((n : ℝ) + 1) ^ 3 ≤ 2 / ((n : ℝ) + 1) - 2 / ((n : ℝ) + 1 + 1) := by
      rw [div_sub_div _ _ h1.ne' (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [sq_nonneg (n : ℝ), mul_pos h1 h1, pow_pos h1 3]
    push_cast
    linarith

/-- Σ_{i<n} 1/(i+1)² ≤ 2 - 2/(n+1). -/
theorem sum_inv_sq_le (n : ℕ) : ∑ i ∈ Finset.range n, 1 / ((i : ℝ) + 1) ^ 2 ≤ 2 - 2 / ((n : ℝ) + 1) := by
  induction n with
  | zero => norm_num
  | succ n ih =>
    rw [Finset.sum_range_succ]
    have h1 : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    have key : 1 / ((n : ℝ) + 1) ^ 2 ≤ 2 / ((n : ℝ) + 1) - 2 / ((n : ℝ) + 1 + 1) := by
      rw [div_sub_div _ _ h1.ne' (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [sq_nonneg (n : ℝ), mul_pos h1 h1]
    push_cast
    linarith

/-- Row i of the executed rows: K_i = r i + 1 = min(i + 1, Tk), so 1 ≤ K_i ≤ m, K_i ≥ (i+1) m / Tq, and K_i is i + 1
or Tk. -/
theorem rows_basic {Tq Tk : ℕ} (r : Fin Tq → Fin Tk) (hr : ∀ i, (r i : ℕ) = min (i : ℕ) (Tk - 1)) (i : Fin Tq) :
    1 ≤ ((r i : ℕ) : ℝ) + 1 ∧ ((r i : ℕ) : ℝ) + 1 ≤ ((min Tq Tk : ℕ) : ℝ) ∧
    (((i : ℕ) : ℝ) + 1) * ((min Tq Tk : ℕ) : ℝ) ≤ (((r i : ℕ) : ℝ) + 1) * Tq ∧
    (((r i : ℕ) : ℝ) + 1 = ((i : ℕ) : ℝ) + 1 ∨ ((r i : ℕ) : ℝ) + 1 = Tk) := by
  have hi := i.isLt
  have hk := (r i).isLt
  have h := hr i
  have e1 : ((r i : ℕ) : ℝ) + 1 = (((r i : ℕ) + 1 : ℕ) : ℝ) := by push_cast; ring
  have e2 : (((i : ℕ) : ℝ) + 1) = (((i : ℕ) + 1 : ℕ) : ℝ) := by push_cast; ring
  rw [e1, e2]
  refine ⟨by exact_mod_cast Nat.succ_le_succ (Nat.zero_le _), by exact_mod_cast (by omega), ?_, ?_⟩
  · have : ((i : ℕ) + 1) * min Tq Tk ≤ ((r i : ℕ) + 1) * Tq := by
      rcases Nat.le_total ((i : ℕ) + 1) Tk with hle | hle
      · have hr' : (r i : ℕ) + 1 = (i : ℕ) + 1 := by omega
        rw [hr']
        exact Nat.mul_le_mul_left _ (Nat.min_le_left _ _)
      · have hr' : (r i : ℕ) + 1 = Tk := by omega
        rw [hr']
        calc ((i : ℕ) + 1) * min Tq Tk ≤ Tq * min Tq Tk := Nat.mul_le_mul_right _ (by omega)
          _ ≤ Tq * Tk := Nat.mul_le_mul_left _ (Nat.min_le_right _ _)
          _ = Tk * Tq := Nat.mul_comm _ _
    exact_mod_cast this
  · rcases Nat.le_total ((i : ℕ) + 1) Tk with hle | hle
    · left
      exact_mod_cast (by omega : (r i : ℕ) + 1 = (i : ℕ) + 1)
    · right
      exact_mod_cast (by omega : (r i : ℕ) + 1 = Tk)

/-- The executed rows' counts: Tq m / 2 ≤ Σ K_i ≤ Tq m, Tq / m ≤ Σ 1/K_i ≤ (2 + log Tq) Tq / m and
max(1, Tq / m³) ≤ Σ 1/K_i³ ≤ 2 + Tq / m³, with m = min(Tq, Tk). -/
theorem rows_counts {Tq Tk : ℕ} (r : Fin Tq → Fin Tk) (hq : 0 < Tq) (hr : ∀ i, (r i : ℕ) = min (i : ℕ) (Tk - 1)) :
    (Tq : ℝ) * ((min Tq Tk : ℕ) : ℝ) / 2 ≤ ∑ i, (((r i : ℕ) : ℝ) + 1) ∧
    ∑ i, (((r i : ℕ) : ℝ) + 1) ≤ (Tq : ℝ) * ((min Tq Tk : ℕ) : ℝ) ∧
    (Tq : ℝ) / ((min Tq Tk : ℕ) : ℝ) ≤ ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ∧
    ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ≤ (2 + Real.log Tq) * Tq / ((min Tq Tk : ℕ) : ℝ) ∧
    1 ≤ ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 ∧
    (Tq : ℝ) / ((min Tq Tk : ℕ) : ℝ) ^ 3 ≤ ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 ∧
    ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 ≤ 2 + (Tq : ℝ) / ((min Tq Tk : ℕ) : ℝ) ^ 3 := by
  set m : ℝ := ((min Tq Tk : ℕ) : ℝ) with hm
  set K : Fin Tq → ℝ := fun i => ((r i : ℕ) : ℝ) + 1 with hK
  have hTk : 0 < Tk := lt_of_le_of_lt (Nat.zero_le _) (r ⟨0, hq⟩).isLt
  have hm0 : 0 < m := by rw [hm]; exact_mod_cast lt_min hq hTk
  have hmk : m ≤ Tk := by rw [hm]; exact_mod_cast Nat.min_le_right _ _
  have hmq : m ≤ Tq := by rw [hm]; exact_mod_cast Nat.min_le_left _ _
  have hTq : (0 : ℝ) < Tq := by exact_mod_cast hq
  have b := fun i => rows_basic r hr i
  have hK1 : ∀ i, 1 ≤ K i := fun i => (b i).1
  have hK0 : ∀ i, 0 < K i := fun i => lt_of_lt_of_le one_pos (hK1 i)
  have hKm : ∀ i, K i ≤ m := fun i => (b i).2.1
  -- 1/K_i ≤ 1/(i+1) + 1/Tk, and its cube
  have hinv : ∀ i : Fin Tq, 1 / K i ≤ 1 / (((i : ℕ) : ℝ) + 1) + 1 / Tk := fun i => by
    rcases (b i).2.2.2 with h | h
    · change 1 / (((r i : ℕ) : ℝ) + 1) ≤ _
      rw [h]
      have : (0 : ℝ) ≤ 1 / Tk := by positivity
      linarith
    · change 1 / (((r i : ℕ) : ℝ) + 1) ≤ _
      rw [h]
      have : (0 : ℝ) ≤ 1 / (((i : ℕ) : ℝ) + 1) := by positivity
      linarith
  have hinv3 : ∀ i : Fin Tq, 1 / K i ^ 3 ≤ 1 / (((i : ℕ) : ℝ) + 1) ^ 3 + 1 / (Tk : ℝ) ^ 3 := fun i => by
    rcases (b i).2.2.2 with h | h
    · change 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 ≤ _
      rw [h]
      have : (0 : ℝ) ≤ 1 / (Tk : ℝ) ^ 3 := by positivity
      linarith
    · change 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 ≤ _
      rw [h]
      have : (0 : ℝ) ≤ 1 / (((i : ℕ) : ℝ) + 1) ^ 3 := by positivity
      linarith
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- K_i ≥ (i+1) m / Tq
    have hle : ∀ i : Fin Tq, (((i : ℕ) : ℝ) + 1) * (m / Tq) ≤ K i := fun i => by
      have := (b i).2.2.1
      rw [mul_div_assoc', div_le_iff₀ hTq]
      exact this
    calc (Tq : ℝ) * m / 2 ≤ (Tq : ℝ) * (Tq + 1) / 2 * (m / Tq) := by
          rw [show (Tq : ℝ) * (Tq + 1) / 2 * (m / Tq) = m * (Tq + 1) / 2 by field_simp]
          nlinarith
      _ = ∑ i : Fin Tq, (((i : ℕ) : ℝ) + 1) * (m / Tq) := by rw [← Finset.sum_mul, sum_fin_succ_real]
      _ ≤ ∑ i, K i := Finset.sum_le_sum fun i _ => hle i
  · calc ∑ i, K i ≤ ∑ _i : Fin Tq, m := Finset.sum_le_sum fun i _ => hKm i
      _ = Tq * m := by simp
  · calc (Tq : ℝ) / m = ∑ _i : Fin Tq, 1 / m := by simp [div_eq_mul_inv]
      _ ≤ ∑ i, 1 / K i := Finset.sum_le_sum fun i _ =>
          one_div_le_one_div_of_le (hK0 i) (hKm i)
  · have hlog : 0 ≤ Real.log Tq := Real.log_nonneg (by exact_mod_cast hq)
    have hqm : 1 ≤ (Tq : ℝ) / m := by rw [le_div_iff₀ hm0]; linarith
    calc ∑ i, 1 / K i ≤ ∑ i : Fin Tq, (1 / (((i : ℕ) : ℝ) + 1) + 1 / Tk) := Finset.sum_le_sum fun i _ => hinv i
      _ = (∑ i : Fin Tq, 1 / (((i : ℕ) : ℝ) + 1)) + Tq / Tk := by
          rw [Finset.sum_add_distrib]
          simp [div_eq_mul_inv]
      _ ≤ (1 + Real.log Tq) + Tq / m := by
          gcongr
          exact harmonic_fin_le Tq
      _ ≤ (1 + Real.log Tq) * (Tq / m) + Tq / m := by nlinarith
      _ = (2 + Real.log Tq) * Tq / m := by ring
  · have h0 : K ⟨0, hq⟩ = 1 := by
      change (((r ⟨0, hq⟩ : ℕ) : ℝ) + 1) = 1
      rw [hr ⟨0, hq⟩]
      simp
    calc (1 : ℝ) = 1 / K ⟨0, hq⟩ ^ 3 := by rw [h0]; norm_num
      _ ≤ ∑ i, 1 / K i ^ 3 :=
          Finset.single_le_sum (f := fun i => 1 / K i ^ 3) (fun i _ => by have := hK0 i; positivity)
            (Finset.mem_univ _)
  · calc (Tq : ℝ) / m ^ 3 = ∑ _i : Fin Tq, 1 / m ^ 3 := by simp [div_eq_mul_inv]
      _ ≤ ∑ i, 1 / K i ^ 3 := Finset.sum_le_sum fun i _ =>
          one_div_le_one_div_of_le (pow_pos (hK0 i) 3) (pow_le_pow_left₀ (hK0 i).le (hKm i) 3)
  · calc ∑ i, 1 / K i ^ 3 ≤ ∑ i : Fin Tq, (1 / (((i : ℕ) : ℝ) + 1) ^ 3 + 1 / (Tk : ℝ) ^ 3) :=
          Finset.sum_le_sum fun i _ => hinv3 i
      _ = (∑ i ∈ Finset.range Tq, 1 / ((i : ℝ) + 1) ^ 3) + Tq / (Tk : ℝ) ^ 3 := by
          rw [Finset.sum_add_distrib,
            Fin.sum_univ_eq_sum_range (fun n : ℕ => 1 / ((n : ℝ) + 1) ^ 3) Tq]
          simp [div_eq_mul_inv]
      _ ≤ 2 + Tq / m ^ 3 := by
          have h2 := sum_inv_cube_le Tq
          have h3 : (Tq : ℝ) / (Tk : ℝ) ^ 3 ≤ Tq / m ^ 3 :=
            div_le_div_of_nonneg_left hTq.le (pow_pos hm0 3) (pow_le_pow_left₀ hm0.le hmk 3)
          have h4 : (0 : ℝ) ≤ 2 / ((Tq : ℝ) + 1) := by positivity
          linarith

/-- A sink row's dropped slot weight is at most e^{2M}/(q+1) when the sink logit is at most 2M above every visible
score. -/
theorem sink_weight_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b M : ℝ)
    (hb : ∀ j, j ≤ q → b - s j ≤ 2 * M) :
    causalSinkWeight q s b ≤ Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1) := by
  have hW : causalSinkWeight q s b
      = Real.exp (b - sinkMax q s b)
        / ((∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + Real.exp (b - sinkMax q s b)) := by
    simp only [causalSinkWeight, causalSinkDenom, sumFin_eq_sum, exp_real]
  set A := Real.exp (b - sinkMax q s b) with hA
  set S := ∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0 with hS
  have hK : 0 < ((q : ℕ) : ℝ) + 1 := by positivity
  have hpt : ∀ j : Fin T, (if j ≤ q then A * Real.exp (-(2 * M)) else 0)
      ≤ (if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) := fun j => by
    split_ifs with hj
    · rw [hA, ← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [hb j hj])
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
  have hone : Real.exp (2 * M) * Real.exp (-(2 * M)) = 1 := by rw [← Real.exp_add]; simp
  have h1 : A * (((q : ℕ) : ℝ) + 1) ≤ Real.exp (2 * M) * S := by
    have := mul_le_mul_of_nonneg_left hsum (Real.exp_pos (2 * M)).le
    calc A * (((q : ℕ) : ℝ) + 1)
        = Real.exp (2 * M) * (A * Real.exp (-(2 * M)) * (((q : ℕ) : ℝ) + 1)) := by
          rw [show Real.exp (2 * M) * (A * Real.exp (-(2 * M)) * (((q : ℕ) : ℝ) + 1))
              = A * (((q : ℕ) : ℝ) + 1) * (Real.exp (2 * M) * Real.exp (-(2 * M))) by ring, hone, mul_one]
      _ ≤ Real.exp (2 * M) * S := this
  have hSpos : 0 < S := lt_of_lt_of_le (by positivity) hsum
  rw [hW, div_le_div_iff₀ (by linarith) hK, mul_add]
  nlinarith [Real.exp_pos (2 * M)]

/-- One sink row's change from its sink logit, -p_k p_sink per unit db: its energy is at most e^{8M}/(q+1)³ when the
visible scores span at most 2M and the sink logit is at most 2M above each. -/
theorem sink_change_row_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b M : ℝ)
    (hM : ∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) (hb : ∀ j, j ≤ q → b - s j ≤ 2 * M) :
    ∑ k, (causalSinkRow q s b k * causalSinkWeight q s b) ^ 2
      ≤ Real.exp (8 * M) / (((q : ℕ) : ℝ) + 1) ^ 3 := by
  obtain ⟨h0, _⟩ := sink_row_facts q s b
  have hK : 0 < ((q : ℕ) : ℝ) + 1 := by positivity
  set e := Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1) with he
  have he0 : 0 ≤ e := by positivity
  have hW := sink_weight_le q s b M hb
  have hW0 : 0 ≤ causalSinkWeight q s b := by
    simp only [causalSinkWeight, causalSinkDenom, sumFin_eq_sum, exp_real]
    apply div_nonneg (Real.exp_pos _).le
    apply add_nonneg (Finset.sum_nonneg fun j _ => by split_ifs <;> positivity) (Real.exp_pos _).le
  have hpt : ∀ k, (causalSinkRow q s b k * causalSinkWeight q s b) ^ 2
      ≤ (if k ≤ q then e ^ 4 else 0) := fun k => by
    by_cases hk : k ≤ q
    · rw [if_pos hk]
      have hP := sink_row_le q s b M hM k hk
      have h1 : causalSinkRow q s b k * causalSinkWeight q s b ≤ e * e :=
        mul_le_mul hP hW hW0 he0
      have h2 : 0 ≤ causalSinkRow q s b k * causalSinkWeight q s b := mul_nonneg (h0 k) hW0
      nlinarith
    · rw [if_neg hk]
      have : causalSinkRow q s b k = 0 := by simp [causalSinkRow, hk]
      rw [this]
      simp
  have hc : ∀ k : Fin T, (if k ≤ q then e ^ 4 else 0) = e ^ 4 * (if k ≤ q then (1 : ℝ) else 0) := fun k => by
    split_ifs <;> simp
  calc ∑ k, (causalSinkRow q s b k * causalSinkWeight q s b) ^ 2
      ≤ ∑ k : Fin T, (if k ≤ q then e ^ 4 else 0) := Finset.sum_le_sum fun k _ => hpt k
    _ = e ^ 4 * (((q : ℕ) : ℝ) + 1) := by
        rw [Finset.sum_congr rfl fun k _ => hc k, ← Finset.mul_sum, sum_ite_le_one q]
    _ = Real.exp (8 * M) / (((q : ℕ) : ℝ) + 1) ^ 3 := by
        have h8 : Real.exp (8 * M) = Real.exp (2 * M) ^ 4 := by rw [← Real.exp_nat_mul]; ring_nf
        rw [h8, he, div_pow]
        field_simp

/-- A sink row's visible weight is at least e^{-2M}/(q+2) when no visible score and not the sink logit exceed it by
more than 2M. -/
theorem sink_row_ge {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b M : ℝ) (k : Fin T) (hk : k ≤ q)
    (hM : ∀ j, j ≤ q → s j - s k ≤ 2 * M) (hb : b - s k ≤ 2 * M) :
    Real.exp (-(2 * M)) / (((q : ℕ) : ℝ) + 2) ≤ causalSinkRow q s b k := by
  have hP : causalSinkRow q s b k
      = Real.exp (s k - sinkMax q s b)
        / ((∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + Real.exp (b - sinkMax q s b)) := by
    simp only [causalSinkRow, causalSinkDenom, sumFin_eq_sum, exp_real, if_pos hk]
  set A := Real.exp (s k - sinkMax q s b) with hA
  have hApos : 0 < A := Real.exp_pos _
  have hup : ∀ x, x - s k ≤ 2 * M → Real.exp (x - sinkMax q s b) ≤ A * Real.exp (2 * M) := fun x hx => by
    rw [hA, ← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith)
  have hS : (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0)
      ≤ A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 1) := by
    calc (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0)
        ≤ ∑ j : Fin T, A * Real.exp (2 * M) * (if j ≤ q then (1 : ℝ) else 0) :=
          Finset.sum_le_sum fun j _ => by
            split_ifs with hj
            · rw [mul_one]
              exact hup _ (hM j hj)
            · rw [mul_zero]
      _ = A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 1) := by rw [← Finset.mul_sum, sum_ite_le_one q]
  have hD : (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + Real.exp (b - sinkMax q s b)
      ≤ A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 2) := by
    have := hup b hb
    nlinarith
  have hD0 : 0 < (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + Real.exp (b - sinkMax q s b) :=
    add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun j _ => by split_ifs <;> positivity) (Real.exp_pos _)
  have hone : Real.exp (-(2 * M)) * Real.exp (2 * M) = 1 := by rw [← Real.exp_add]; simp
  rw [hP, div_le_div_iff₀ (by positivity) hD0]
  calc Real.exp (-(2 * M)) * ((∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0)
        + Real.exp (b - sinkMax q s b))
      ≤ Real.exp (-(2 * M)) * (A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 2)) :=
        mul_le_mul_of_nonneg_left hD (Real.exp_pos _).le
    _ = A * (((q : ℕ) : ℝ) + 2) := by
        rw [show Real.exp (-(2 * M)) * (A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 2))
            = A * (((q : ℕ) : ℝ) + 2) * (Real.exp (-(2 * M)) * Real.exp (2 * M)) by ring, hone, mul_one]

/-- A sink row's slot weight is at least e^{-2M}/(q+2) when no visible score exceeds the sink logit by more than
2M. -/
theorem sink_weight_ge {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b M : ℝ) (hM : 0 ≤ M)
    (hb : ∀ j, j ≤ q → s j - b ≤ 2 * M) :
    Real.exp (-(2 * M)) / (((q : ℕ) : ℝ) + 2) ≤ causalSinkWeight q s b := by
  have hW : causalSinkWeight q s b
      = Real.exp (b - sinkMax q s b)
        / ((∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + Real.exp (b - sinkMax q s b)) := by
    simp only [causalSinkWeight, causalSinkDenom, sumFin_eq_sum, exp_real]
  set A := Real.exp (b - sinkMax q s b) with hA
  have hApos : 0 < A := Real.exp_pos _
  have hS : (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0)
      ≤ A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 1) := by
    calc (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0)
        ≤ ∑ j : Fin T, A * Real.exp (2 * M) * (if j ≤ q then (1 : ℝ) else 0) :=
          Finset.sum_le_sum fun j _ => by
            split_ifs with hj
            · rw [mul_one, hA, ← Real.exp_add]
              exact Real.exp_le_exp.mpr (by linarith [hb j hj])
            · rw [mul_zero]
      _ = A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 1) := by rw [← Finset.mul_sum, sum_ite_le_one q]
  have hA1 : A ≤ A * Real.exp (2 * M) := le_mul_of_one_le_right hApos.le (Real.one_le_exp (by linarith))
  have hD : (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + A
      ≤ A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 2) := by nlinarith
  have hD0 : 0 < (∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + A :=
    add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun j _ => by split_ifs <;> positivity) hApos
  have hone : Real.exp (-(2 * M)) * Real.exp (2 * M) = 1 := by rw [← Real.exp_add]; simp
  rw [hW, div_le_div_iff₀ (by positivity) hD0]
  calc Real.exp (-(2 * M)) * ((∑ j, if j ≤ q then Real.exp (s j - sinkMax q s b) else 0) + A)
      ≤ Real.exp (-(2 * M)) * (A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 2)) :=
        mul_le_mul_of_nonneg_left hD (Real.exp_pos _).le
    _ = A * (((q : ℕ) : ℝ) + 2) := by
        rw [show Real.exp (-(2 * M)) * (A * Real.exp (2 * M) * (((q : ℕ) : ℝ) + 2))
            = A * (((q : ℕ) : ℝ) + 2) * (Real.exp (-(2 * M)) * Real.exp (2 * M)) by ring, hone, mul_one]

/-- One sink row's change from its sink logit, per unit db: its energy is at least e^{-8M}/(16 (q+1)³) when the
visible scores and the sink logit lie within 2M of each other. -/
theorem sink_change_row_ge {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b M : ℝ)
    (hM : ∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) (hb : ∀ j, j ≤ q → b - s j ≤ 2 * M ∧ s j - b ≤ 2 * M) :
    Real.exp (-(8 * M)) / (16 * (((q : ℕ) : ℝ) + 1) ^ 3)
      ≤ ∑ k, (causalSinkRow q s b k * causalSinkWeight q s b) ^ 2 := by
  have hM0 : 0 ≤ M := by linarith [hM q q le_rfl le_rfl]
  have hK : 0 < ((q : ℕ) : ℝ) + 1 := by positivity
  set e := Real.exp (-(2 * M)) / (((q : ℕ) : ℝ) + 2) with he
  have he0 : 0 ≤ e := by positivity
  have hW := sink_weight_ge q s b M hM0 fun j hj => (hb j hj).2
  have hpt : ∀ k : Fin T, (if k ≤ q then e ^ 4 else 0) ≤ (causalSinkRow q s b k * causalSinkWeight q s b) ^ 2 :=
    fun k => by
      by_cases hk : k ≤ q
      · rw [if_pos hk]
        have hP := sink_row_ge q s b M k hk (fun j hj => hM j k hj hk) (hb k hk).1
        have h1 : e * e ≤ causalSinkRow q s b k * causalSinkWeight q s b := mul_le_mul hP hW he0 (he0.trans hP)
        nlinarith [mul_nonneg he0 he0]
      · rw [if_neg hk]
        positivity
  have hc : ∀ k : Fin T, (if k ≤ q then e ^ 4 else 0) = e ^ 4 * (if k ≤ q then (1 : ℝ) else 0) := fun k => by
    split_ifs <;> simp
  have h8 : Real.exp (-(8 * M)) = Real.exp (-(2 * M)) ^ 4 := by rw [← Real.exp_nat_mul]; ring_nf
  calc Real.exp (-(8 * M)) / (16 * (((q : ℕ) : ℝ) + 1) ^ 3)
      ≤ e ^ 4 * (((q : ℕ) : ℝ) + 1) := by
        rw [h8, he, div_pow, div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by positivity)]
        have hq0 : (0 : ℝ) ≤ ((q : ℕ) : ℝ) := by positivity
        have hx : (((q : ℕ) : ℝ) + 2) ^ 4 ≤ 16 * (((q : ℕ) : ℝ) + 1) ^ 4 := by
          have : ((q : ℕ) : ℝ) + 2 ≤ 2 * (((q : ℕ) : ℝ) + 1) := by linarith
          calc (((q : ℕ) : ℝ) + 2) ^ 4 ≤ (2 * (((q : ℕ) : ℝ) + 1)) ^ 4 := pow_le_pow_left₀ (by positivity) this 4
            _ = 16 * (((q : ℕ) : ℝ) + 1) ^ 4 := by ring
        have hE : 0 ≤ Real.exp (-(2 * M)) ^ 4 := by positivity
        nlinarith [mul_le_mul_of_nonneg_left hx hE]
    _ = ∑ k : Fin T, (if k ≤ q then e ^ 4 else 0) := by
        rw [Finset.sum_congr rfl fun k _ => hc k, ← Finset.mul_sum, sum_ite_le_one q]
    _ ≤ _ := Finset.sum_le_sum fun k _ => hpt k

/-- One sink row's coefficient on a row-constant cotangent, Σ_k p_k p_sink = p_sink (1 - p_sink): its square is at
most e^{4M}/(q+1)² when the sink logit is at most 2M above every visible score. -/
theorem sink_mean_row_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b M : ℝ) (hb : ∀ j, j ≤ q → b - s j ≤ 2 * M) :
    (∑ k, causalSinkRow q s b k * causalSinkWeight q s b) ^ 2 ≤ Real.exp (4 * M) / (((q : ℕ) : ℝ) + 1) ^ 2 := by
  obtain ⟨h0, h1⟩ := sink_row_facts q s b
  have hW := sink_weight_le q s b M hb
  have hW0 : 0 ≤ causalSinkWeight q s b := by
    simp only [causalSinkWeight, causalSinkDenom, sumFin_eq_sum, exp_real]
    apply div_nonneg (Real.exp_pos _).le
    apply add_nonneg (Finset.sum_nonneg fun j _ => by split_ifs <;> positivity) (Real.exp_pos _).le
  rw [← Finset.sum_mul]
  have hx : (∑ k, causalSinkRow q s b k) * causalSinkWeight q s b ≤ Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1) :=
    calc (∑ k, causalSinkRow q s b k) * causalSinkWeight q s b ≤ 1 * causalSinkWeight q s b :=
          mul_le_mul_of_nonneg_right h1 hW0
      _ ≤ _ := by rw [one_mul]; exact hW
  have hx0 : 0 ≤ (∑ k, causalSinkRow q s b k) * causalSinkWeight q s b :=
    mul_nonneg (Finset.sum_nonneg fun k _ => h0 k) hW0
  have h4 : Real.exp (4 * M) = Real.exp (2 * M) ^ 2 := by rw [← Real.exp_nat_mul]; ring_nf
  rw [h4, ← div_pow]
  exact pow_le_pow_left₀ hx0 hx 2

/-- One sink row's coefficient on a row-constant cotangent: its square is at least e^{-8M}/(16 (q+1)²) when the
visible scores and the sink logit lie within 2M of each other. -/
theorem sink_mean_row_ge {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b M : ℝ)
    (hM : ∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) (hb : ∀ j, j ≤ q → b - s j ≤ 2 * M ∧ s j - b ≤ 2 * M) :
    Real.exp (-(8 * M)) / (16 * (((q : ℕ) : ℝ) + 1) ^ 2)
      ≤ (∑ k, causalSinkRow q s b k * causalSinkWeight q s b) ^ 2 := by
  have hM0 : 0 ≤ M := by linarith [hM q q le_rfl le_rfl]
  have hK : 0 < ((q : ℕ) : ℝ) + 1 := by positivity
  set e := Real.exp (-(2 * M)) / (((q : ℕ) : ℝ) + 2) with he
  have he0 : 0 ≤ e := by positivity
  have hW := sink_weight_ge q s b M hM0 fun j hj => (hb j hj).2
  have hc : ∀ k : Fin T, (if k ≤ q then e else 0) = e * (if k ≤ q then (1 : ℝ) else 0) := fun k => by
    split_ifs <;> simp
  have hS : e * (((q : ℕ) : ℝ) + 1) ≤ ∑ k, causalSinkRow q s b k :=
    calc e * (((q : ℕ) : ℝ) + 1) = ∑ k : Fin T, (if k ≤ q then e else 0) := by
          rw [Finset.sum_congr rfl fun k _ => hc k, ← Finset.mul_sum, sum_ite_le_one q]
      _ ≤ _ := Finset.sum_le_sum fun k _ => by
          by_cases hk : k ≤ q
          · rw [if_pos hk]
            exact sink_row_ge q s b M k hk (fun j hj => hM j k hj hk) (hb k hk).1
          · rw [if_neg hk]
            exact (sink_row_facts q s b).1 k
  have hx : e * (((q : ℕ) : ℝ) + 1) * e ≤ ∑ k, causalSinkRow q s b k * causalSinkWeight q s b := by
    rw [← Finset.sum_mul]
    exact mul_le_mul hS hW he0 (le_trans (by positivity) hS)
  have hx0 : 0 ≤ e * (((q : ℕ) : ℝ) + 1) * e := by positivity
  have h8 : Real.exp (-(8 * M)) = Real.exp (-(2 * M)) ^ 4 := by rw [← Real.exp_nat_mul]; ring_nf
  have hq2 : (0 : ℝ) < ((q : ℕ) : ℝ) + 2 := by positivity
  calc Real.exp (-(8 * M)) / (16 * (((q : ℕ) : ℝ) + 1) ^ 2)
      ≤ Real.exp (-(2 * M)) ^ 4 * (((q : ℕ) : ℝ) + 1) ^ 2 / (((q : ℕ) : ℝ) + 2) ^ 4 := by
        rw [h8, div_le_div_iff₀ (by positivity) (by positivity)]
        have hx4 : (((q : ℕ) : ℝ) + 2) ^ 4 ≤ 16 * (((q : ℕ) : ℝ) + 1) ^ 4 := by
          have : ((q : ℕ) : ℝ) + 2 ≤ 2 * (((q : ℕ) : ℝ) + 1) := by linarith
          calc (((q : ℕ) : ℝ) + 2) ^ 4 ≤ (2 * (((q : ℕ) : ℝ) + 1)) ^ 4 := pow_le_pow_left₀ (by positivity) this 4
            _ = 16 * (((q : ℕ) : ℝ) + 1) ^ 4 := by ring
        have hE : 0 ≤ Real.exp (-(2 * M)) ^ 4 := by positivity
        nlinarith [mul_le_mul_of_nonneg_left hx4 hE]
    _ = (e * (((q : ℕ) : ℝ) + 1) * e) ^ 2 := by rw [he]; field_simp
    _ ≤ _ := pow_le_pow_left₀ hx0 hx 2

section aggregate
variable {Tq Tk : ℕ} (r : Fin Tq → Fin Tk) (hq : 0 < Tq) (hr : ∀ i, (r i : ℕ) = min (i : ℕ) (Tk - 1))
include hq hr

/-- An energy at most c Σ 1/K_i over the executed rows is, per visible pair, at most 2 (2 + log Tq) c / m². -/
theorem rows_agg_le (E c : ℝ) (hc : 0 ≤ c) (hE : E ≤ c * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1)) :
    ((min Tq Tk : ℕ) : ℝ) ^ 2 * E ≤ 2 * (2 + Real.log Tq) * c * ∑ i, (((r i : ℕ) : ℝ) + 1) := by
  obtain ⟨h1, -, -, h4, -⟩ := rows_counts r hq hr
  have hTk : 0 < Tk := lt_of_le_of_lt (Nat.zero_le _) (r ⟨0, hq⟩).isLt
  have hm0 : (0 : ℝ) < ((min Tq Tk : ℕ) : ℝ) := by exact_mod_cast lt_min hq hTk
  have hlog : 0 ≤ Real.log Tq := Real.log_nonneg (by exact_mod_cast hq)
  set m := ((min Tq Tk : ℕ) : ℝ)
  have hcm : c * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ≤ c * ((2 + Real.log Tq) * Tq / m) :=
    mul_le_mul_of_nonneg_left h4 hc
  calc m ^ 2 * E ≤ m ^ 2 * (c * ((2 + Real.log Tq) * Tq / m)) :=
        mul_le_mul_of_nonneg_left (hE.trans hcm) (by positivity)
    _ = 2 * (2 + Real.log Tq) * c * (Tq * m / 2) := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by positivity)

/-- The executed rows' weights at constant scores, energy Σ 1/K_i: per visible pair within [1, 2 (2 + log Tq)] / m². -/
theorem rows_weights :
    ∑ i, (((r i : ℕ) : ℝ) + 1) ≤ ((min Tq Tk : ℕ) : ℝ) ^ 2 * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ∧
    ((min Tq Tk : ℕ) : ℝ) ^ 2 * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1)
      ≤ 2 * (2 + Real.log Tq) * ∑ i, (((r i : ℕ) : ℝ) + 1) := by
  obtain ⟨-, h2, h3, -⟩ := rows_counts r hq hr
  have hTk : 0 < Tk := lt_of_le_of_lt (Nat.zero_le _) (r ⟨0, hq⟩).isLt
  have hm0 : (0 : ℝ) < ((min Tq Tk : ℕ) : ℝ) := by exact_mod_cast lt_min hq hTk
  refine ⟨?_, ?_⟩
  swap
  · have := rows_agg_le r hq hr (∑ i, 1 / (((r i : ℕ) : ℝ) + 1)) 1 zero_le_one (by rw [one_mul])
    rwa [mul_one] at this
  calc ∑ i, (((r i : ℕ) : ℝ) + 1) ≤ Tq * ((min Tq Tk : ℕ) : ℝ) := h2
    _ = ((min Tq Tk : ℕ) : ℝ) ^ 2 * (Tq / ((min Tq Tk : ℕ) : ℝ)) := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h3 (by positivity)

/-- An energy within c Σ 1/K_i³ over the executed rows: per visible pair, at most 6 c / min(Tq m, m⁴) from above and
at least c / min(Tq m, m⁴) from below. -/
theorem rows_cube_agg (E c : ℝ) (hc : 0 ≤ c) :
    (E ≤ c * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 →
      min ((Tq : ℝ) * ((min Tq Tk : ℕ) : ℝ)) (((min Tq Tk : ℕ) : ℝ) ^ 4) * E
        ≤ 6 * c * ∑ i, (((r i : ℕ) : ℝ) + 1)) ∧
    (c * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 ≤ E →
      c * ∑ i, (((r i : ℕ) : ℝ) + 1)
        ≤ min ((Tq : ℝ) * ((min Tq Tk : ℕ) : ℝ)) (((min Tq Tk : ℕ) : ℝ) ^ 4) * E) := by
  obtain ⟨h1, h2, -, -, h5, h6, h7⟩ := rows_counts r hq hr
  have hTk : 0 < Tk := lt_of_le_of_lt (Nat.zero_le _) (r ⟨0, hq⟩).isLt
  have hm0 : (0 : ℝ) < ((min Tq Tk : ℕ) : ℝ) := by exact_mod_cast lt_min hq hTk
  have hTq : (0 : ℝ) < Tq := by exact_mod_cast hq
  set m := ((min Tq Tk : ℕ) : ℝ)
  set S3 := ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3
  set SK := ∑ i, (((r i : ℕ) : ℝ) + 1)
  have hmin0 : 0 ≤ min ((Tq : ℝ) * m) (m ^ 4) := le_min (by positivity) (by positivity)
  refine ⟨fun hE => ?_, fun hE => ?_⟩
  · -- min (2 + Tq/m³) ≤ 2 Tq m + Tq m ≤ 6 SK
    have ha : min ((Tq : ℝ) * m) (m ^ 4) * 2 ≤ 2 * (Tq * m) := by nlinarith [min_le_left ((Tq : ℝ) * m) (m ^ 4)]
    have hb : min ((Tq : ℝ) * m) (m ^ 4) * (Tq / m ^ 3) ≤ Tq * m := by
      calc min ((Tq : ℝ) * m) (m ^ 4) * (Tq / m ^ 3) ≤ m ^ 4 * (Tq / m ^ 3) :=
            mul_le_mul_of_nonneg_right (min_le_right _ _) (by positivity)
        _ = Tq * m := by field_simp
    calc min ((Tq : ℝ) * m) (m ^ 4) * E ≤ min ((Tq : ℝ) * m) (m ^ 4) * (c * (2 + Tq / m ^ 3)) :=
          mul_le_mul_of_nonneg_left (hE.trans (mul_le_mul_of_nonneg_left h7 hc)) hmin0
      _ = c * (min ((Tq : ℝ) * m) (m ^ 4) * 2 + min ((Tq : ℝ) * m) (m ^ 4) * (Tq / m ^ 3)) := by ring
      _ ≤ c * (3 * (Tq * m)) := mul_le_mul_of_nonneg_left (by linarith) hc
      _ ≤ 6 * c * SK := by nlinarith
  · -- min · S3 ≥ Tq m ≥ SK
    have hS : (Tq : ℝ) * m ≤ min ((Tq : ℝ) * m) (m ^ 4) * S3 := by
      rcases le_total ((Tq : ℝ) * m) (m ^ 4) with h | h
      · rw [min_eq_left h]
        nlinarith
      · rw [min_eq_right h]
        calc (Tq : ℝ) * m = m ^ 4 * (Tq / m ^ 3) := by field_simp
          _ ≤ m ^ 4 * S3 := mul_le_mul_of_nonneg_left h6 (by positivity)
    calc c * SK ≤ c * (min ((Tq : ℝ) * m) (m ^ 4) * S3) := mul_le_mul_of_nonneg_left (h2.trans hS) hc
      _ = min ((Tq : ℝ) * m) (m ^ 4) * (c * S3) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hE hmin0

/-- Σ 1/K_i³ over the executed rows, scaled by min(Tq, m³), lies in [Tq, 3 Tq]. -/
theorem rows_cube_count :
    (Tq : ℝ) ≤ min (Tq : ℝ) (((min Tq Tk : ℕ) : ℝ) ^ 3) * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 ∧
    min (Tq : ℝ) (((min Tq Tk : ℕ) : ℝ) ^ 3) * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3 ≤ 3 * Tq := by
  obtain ⟨-, -, -, -, h5, h6, h7⟩ := rows_counts r hq hr
  have hTk : 0 < Tk := lt_of_le_of_lt (Nat.zero_le _) (r ⟨0, hq⟩).isLt
  have hm0 : (0 : ℝ) < ((min Tq Tk : ℕ) : ℝ) := by exact_mod_cast lt_min hq hTk
  have hTq : (0 : ℝ) < Tq := by exact_mod_cast hq
  set m := ((min Tq Tk : ℕ) : ℝ)
  set S3 := ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 3
  refine ⟨?_, ?_⟩
  · rcases le_total (Tq : ℝ) (m ^ 3) with h | h
    · rw [min_eq_left h]
      nlinarith
    · rw [min_eq_right h]
      calc (Tq : ℝ) = m ^ 3 * (Tq / m ^ 3) := by field_simp
        _ ≤ m ^ 3 * S3 := mul_le_mul_of_nonneg_left h6 (by positivity)
  · have ha : min (Tq : ℝ) (m ^ 3) * 2 ≤ 2 * Tq := by nlinarith [min_le_left (Tq : ℝ) (m ^ 3)]
    have hb : min (Tq : ℝ) (m ^ 3) * (Tq / m ^ 3) ≤ Tq := by
      calc min (Tq : ℝ) (m ^ 3) * (Tq / m ^ 3) ≤ m ^ 3 * (Tq / m ^ 3) :=
            mul_le_mul_of_nonneg_right (min_le_right _ _) (by positivity)
        _ = Tq := by field_simp
    have hmin0 : 0 ≤ min (Tq : ℝ) (m ^ 3) := le_min hTq.le (by positivity)
    calc min (Tq : ℝ) (m ^ 3) * S3 ≤ min (Tq : ℝ) (m ^ 3) * (2 + Tq / m ^ 3) := mul_le_mul_of_nonneg_left h7 hmin0
      _ ≤ 3 * Tq := by linarith

/-- Σ 1/K_i² over the executed rows, scaled by min(Tq, m²), lies in [Tq, 3 Tq]. -/
theorem rows_square_count :
    (Tq : ℝ) ≤ min (Tq : ℝ) (((min Tq Tk : ℕ) : ℝ) ^ 2) * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 2 ∧
    min (Tq : ℝ) (((min Tq Tk : ℕ) : ℝ) ^ 2) * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 2 ≤ 3 * Tq := by
  have hTk : 0 < Tk := lt_of_le_of_lt (Nat.zero_le _) (r ⟨0, hq⟩).isLt
  have hm0 : (0 : ℝ) < ((min Tq Tk : ℕ) : ℝ) := by exact_mod_cast lt_min hq hTk
  have hmk : ((min Tq Tk : ℕ) : ℝ) ≤ Tk := by exact_mod_cast Nat.min_le_right _ _
  have hTq : (0 : ℝ) < Tq := by exact_mod_cast hq
  have hK0 : ∀ i, (0 : ℝ) < ((r i : ℕ) : ℝ) + 1 := fun i => by positivity
  have h5 : 1 ≤ ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 2 := by
    have h0 : ((r ⟨0, hq⟩ : ℕ) : ℝ) + 1 = 1 := by rw [hr ⟨0, hq⟩]; simp
    calc (1 : ℝ) = 1 / (((r ⟨0, hq⟩ : ℕ) : ℝ) + 1) ^ 2 := by rw [h0]; norm_num
      _ ≤ ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 2 :=
          Finset.single_le_sum (f := fun i => 1 / (((r i : ℕ) : ℝ) + 1) ^ 2)
            (fun i _ => by have := hK0 i; positivity) (Finset.mem_univ _)
  have h6 : (Tq : ℝ) / ((min Tq Tk : ℕ) : ℝ) ^ 2 ≤ ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 2 :=
    calc (Tq : ℝ) / ((min Tq Tk : ℕ) : ℝ) ^ 2 = ∑ _i : Fin Tq, 1 / ((min Tq Tk : ℕ) : ℝ) ^ 2 := by
          simp [div_eq_mul_inv]
      _ ≤ _ := Finset.sum_le_sum fun i _ => one_div_le_one_div_of_le (pow_pos (hK0 i) 2)
          (pow_le_pow_left₀ (hK0 i).le (rows_basic r hr i).2.1 2)
  have hinv2 : ∀ i : Fin Tq,
      1 / (((r i : ℕ) : ℝ) + 1) ^ 2 ≤ 1 / (((i : ℕ) : ℝ) + 1) ^ 2 + 1 / (Tk : ℝ) ^ 2 := fun i => by
    rcases (rows_basic r hr i).2.2.2 with h | h
    · rw [h]
      have : (0 : ℝ) ≤ 1 / (Tk : ℝ) ^ 2 := by positivity
      linarith
    · rw [h]
      have : (0 : ℝ) ≤ 1 / (((i : ℕ) : ℝ) + 1) ^ 2 := by positivity
      linarith
  have h7 : ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 2 ≤ 2 + (Tq : ℝ) / ((min Tq Tk : ℕ) : ℝ) ^ 2 :=
    calc ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 2
        ≤ ∑ i : Fin Tq, (1 / (((i : ℕ) : ℝ) + 1) ^ 2 + 1 / (Tk : ℝ) ^ 2) := Finset.sum_le_sum fun i _ => hinv2 i
      _ = (∑ i ∈ Finset.range Tq, 1 / ((i : ℝ) + 1) ^ 2) + Tq / (Tk : ℝ) ^ 2 := by
          rw [Finset.sum_add_distrib,
            Fin.sum_univ_eq_sum_range (fun n : ℕ => 1 / ((n : ℝ) + 1) ^ 2) Tq]
          simp [div_eq_mul_inv]
      _ ≤ 2 + Tq / ((min Tq Tk : ℕ) : ℝ) ^ 2 := by
          have h2 := sum_inv_sq_le Tq
          have h3 : (Tq : ℝ) / (Tk : ℝ) ^ 2 ≤ Tq / ((min Tq Tk : ℕ) : ℝ) ^ 2 :=
            div_le_div_of_nonneg_left hTq.le (pow_pos hm0 2) (pow_le_pow_left₀ hm0.le hmk 2)
          have h4 : (0 : ℝ) ≤ 2 / ((Tq : ℝ) + 1) := by positivity
          linarith
  set m := ((min Tq Tk : ℕ) : ℝ)
  set S2 := ∑ i, 1 / (((r i : ℕ) : ℝ) + 1) ^ 2
  refine ⟨?_, ?_⟩
  · rcases le_total (Tq : ℝ) (m ^ 2) with h | h
    · rw [min_eq_left h]
      nlinarith
    · rw [min_eq_right h]
      calc (Tq : ℝ) = m ^ 2 * (Tq / m ^ 2) := by field_simp
        _ ≤ m ^ 2 * S2 := mul_le_mul_of_nonneg_left h6 (by positivity)
  · have ha : min (Tq : ℝ) (m ^ 2) * 2 ≤ 2 * Tq := by nlinarith [min_le_left (Tq : ℝ) (m ^ 2)]
    have hb : min (Tq : ℝ) (m ^ 2) * (Tq / m ^ 2) ≤ Tq := by
      calc min (Tq : ℝ) (m ^ 2) * (Tq / m ^ 2) ≤ m ^ 2 * (Tq / m ^ 2) :=
            mul_le_mul_of_nonneg_right (min_le_right _ _) (by positivity)
        _ = Tq := by field_simp
    have hmin0 : 0 ≤ min (Tq : ℝ) (m ^ 2) := le_min hTq.le (by positivity)
    calc min (Tq : ℝ) (m ^ 2) * S2 ≤ min (Tq : ℝ) (m ^ 2) * (2 + Tq / m ^ 2) := mul_le_mul_of_nonneg_left h7 hmin0
      _ ≤ 3 * Tq := by linarith

/-- With keys no more than queries the executed rows cover between half and all of the Tq Tk pairs. -/
theorem rows_coverage (hk : Tk ≤ Tq) :
    (Tq : ℝ) * Tk / 2 ≤ ∑ i, (((r i : ℕ) : ℝ) + 1) ∧ ∑ i, (((r i : ℕ) : ℝ) + 1) ≤ (Tq : ℝ) * Tk := by
  obtain ⟨h1, h2, -⟩ := rows_counts r hq hr
  rw [Nat.min_eq_right hk] at h1 h2
  exact ⟨h1, h2⟩

end aggregate

end TensorEngine.AttnCalc
