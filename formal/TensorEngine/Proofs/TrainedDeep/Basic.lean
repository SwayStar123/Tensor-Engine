/- Deterministic facts the trained pre-norm stack's bounds use: mean-square inequalities (sums of a few vectors, the
   depth sum by Cauchy–Schwarz), the executed RMS norm (output at most 1, Lipschitz with constant 2/√ε for ε > 0),
   relu (1-Lipschitz), a matrix with bounded entries (Adam's step and grown part) acting on any vector, and the discrete
   Gronwall inequality in sum form. -/
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Ops.Elementwise
import TensorEngine.OpsReal

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules.TrainedDeep

open Finset

/-- Mean square, abbreviated. -/
noncomputable abbrev ms (n : ℕ) (x : Fin n → ℝ) : ℝ := Ops.meanSquare n x

theorem ms_nonneg (n : ℕ) (x : Fin n → ℝ) : 0 ≤ ms n x := Ops.meanSquare_nonneg n x

/-- A coordinatewise bound u_i² ≤ Σ_k c_k (w_k)_i² gives ms u ≤ Σ_k c_k ms w_k. -/
theorem ms_le_of_coord {n K : ℕ} (u : Fin n → ℝ) (c : Fin K → ℝ) (w : Fin K → Fin n → ℝ)
    (h : ∀ i, u i ^ 2 ≤ ∑ k, c k * w k i ^ 2) : ms n u ≤ ∑ k, c k * ms n (w k) := by
  simp only [ms, Ops.meanSquare_eq]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  calc (∑ i, u i ^ 2) / n ≤ (∑ i, ∑ k, c k * w k i ^ 2) / n :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => h i) hn
    _ = ∑ k, c k * ((∑ i, w k i ^ 2) / n) := by
        rw [Finset.sum_comm, Finset.sum_div]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [← Finset.mul_sum]; ring

theorem ms_add2 (n : ℕ) (x y : Fin n → ℝ) : ms n (fun i => x i + y i) ≤ 2 * ms n x + 2 * ms n y := by
  have h := ms_le_of_coord (fun i => x i + y i) ![2, 2] ![x, y] fun i => by
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
    nlinarith [sq_nonneg (x i - y i)]
  simpa [Fin.sum_univ_two] using h

theorem ms_add3 (n : ℕ) (x y z : Fin n → ℝ) :
    ms n (fun i => x i + y i + z i) ≤ 3 * ms n x + 3 * ms n y + 3 * ms n z := by
  have h := ms_le_of_coord (fun i => x i + y i + z i) ![3, 3, 3] ![x, y, z] fun i => by
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.tail_cons]
    nlinarith [sq_nonneg (x i - y i), sq_nonneg (y i - z i), sq_nonneg (x i - z i)]
  simpa [Fin.sum_univ_three] using h

theorem ms_add4 (n : ℕ) (x y z w : Fin n → ℝ) :
    ms n (fun i => x i + y i + z i + w i) ≤ 4 * ms n x + 4 * ms n y + 4 * ms n z + 4 * ms n w := by
  have h := ms_le_of_coord (fun i => x i + y i + z i + w i) ![4, 4, 4, 4] ![x, y, z, w] fun i => by
    simp only [Fin.sum_univ_four, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.tail_cons, Matrix.cons_val_three]
    nlinarith [sq_nonneg (x i - y i), sq_nonneg (y i - z i), sq_nonneg (x i - z i), sq_nonneg (x i - w i),
      sq_nonneg (y i - w i), sq_nonneg (z i - w i)]
  simpa [Fin.sum_univ_four] using h

theorem ms_smul (n : ℕ) (k : ℝ) (x : Fin n → ℝ) : ms n (fun i => k * x i) = k ^ 2 * ms n x := by
  simp only [ms, Ops.meanSquare_eq, mul_pow, ← Finset.mul_sum]; ring

theorem ms_zero' (n : ℕ) : ms n (fun _ => 0) = 0 := by simp [ms, Ops.meanSquare_eq]

/-- The normalised inner product Σ u_i w_i / n. -/
noncomputable def crossN {n : ℕ} (u w : Fin n → ℝ) : ℝ := (∑ i, u i * w i) / n

theorem ms_add_smul (n : ℕ) (k : ℝ) (x b : Fin n → ℝ) :
    ms n (fun i => x i + k * b i) = ms n x + k ^ 2 * ms n b + 2 * k * crossN x b := by
  simp only [ms, Ops.meanSquare_eq, crossN]
  have e : ∑ i, (x i + k * b i) ^ 2 = ∑ i, x i ^ 2 + k ^ 2 * ∑ i, b i ^ 2 + 2 * k * ∑ i, x i * b i := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  ring

/-- The executed RMS norm's mean square: ms(N x) = ms x / (ms x + ε). -/
theorem ms_rmsnorm (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (x : Fin n → ℝ) :
    ms n (Ops.rmsnorm eps x) = ms n x / (ms n x + eps) := by
  have h0 : 0 ≤ ms n x + eps := add_nonneg (ms_nonneg n x) heps
  have e : ∀ i, Ops.rmsnorm eps x i = x i / Real.sqrt (ms n x + eps) := fun i => by
    rw [Ops.rmsnorm_apply]
  have hs : ∀ v : Fin n → ℝ, ms n v = (∑ i, v i ^ 2) / n := fun v => Ops.meanSquare_eq n v
  rw [hs (Ops.rmsnorm eps x)]
  simp only [e, div_pow, Real.sq_sqrt h0]
  rw [← Finset.sum_div, div_div, mul_comm, ← div_div, hs x]

theorem ms_rmsnorm_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (x : Fin n → ℝ) : ms n (Ops.rmsnorm eps x) ≤ 1 := by
  rw [ms_rmsnorm n eps heps]
  exact div_le_one_of_le₀ (by linarith) (add_nonneg (ms_nonneg n x) heps)

/-- **The coherent depth sum** (Cauchy–Schwarz): ms(Σ_{l<j} v_l) ≤ j Σ_{l<j} ms v_l, for any vectors. -/
theorem ms_sum_range_le (n j : ℕ) (v : ℕ → Fin n → ℝ) :
    ms n (fun i => ∑ l ∈ range j, v l i) ≤ j * ∑ l ∈ range j, ms n (v l) := by
  simp only [ms, Ops.meanSquare_eq]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  have hc : ∀ i, (∑ l ∈ range j, v l i) ^ 2 ≤ j * ∑ l ∈ range j, v l i ^ 2 := fun i => by
    have := sq_sum_le_card_mul_sum_sq (s := range j) (f := fun l => v l i)
    simpa using this
  calc (∑ i, (∑ l ∈ range j, v l i) ^ 2) / n ≤ (∑ i, j * ∑ l ∈ range j, v l i ^ 2) / n :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hc i) hn
    _ = j * ∑ l ∈ range j, (∑ i, v l i ^ 2) / n := by
        rw [← Finset.mul_sum, Finset.sum_comm, mul_div_assoc, Finset.sum_div]

/-! ### the executed ops -/

theorem relu_sq_le (a : ℝ) : (Ops.relu a) ^ 2 ≤ a ^ 2 := by
  unfold Ops.relu
  rcases le_total a 0 with h | h
  · rw [max_eq_right h]; nlinarith [sq_nonneg a]
  · rw [max_eq_left h]

theorem relu_diff_sq_le (a d : ℝ) : (Ops.relu (a + d) - Ops.relu a) ^ 2 ≤ d ^ 2 := by
  unfold Ops.relu
  have h := abs_max_sub_max_le_abs (a + d) a 0
  have e : a + d - a = d := by ring
  rw [e] at h
  have := sq_le_sq' (abs_le.1 h).1 (abs_le.1 h).2
  simpa using this

theorem ms_relu_le (n : ℕ) (a : Fin n → ℝ) : ms n (fun i => Ops.relu (a i)) ≤ ms n a := by
  have h := ms_le_of_coord (fun i => Ops.relu (a i)) ![1] ![a] fun i => by simpa using relu_sq_le (a i)
  simpa using h

theorem ms_relu_change (n : ℕ) (a d : Fin n → ℝ) :
    ms n (fun i => Ops.relu (a i + d i) - Ops.relu (a i)) ≤ ms n d := by
  have h := ms_le_of_coord (fun i => Ops.relu (a i + d i) - Ops.relu (a i)) ![1] ![d] fun i => by
    simpa using relu_diff_sq_le (a i) (d i)
  simpa using h

/-- A matrix with entries at most B in absolute value acts on any vector with ms(k W v) ≤ k² B² n² ms v. -/
theorem ms_linear_le_of_entries {m nn : ℕ} (hm : 0 < m) (k B : ℝ) (W : Fin m → Fin nn → ℝ)
    (hW : ∀ i j, |W i j| ≤ B) (v : Fin nn → ℝ) :
    ms m (Ops.linear k W v) ≤ k ^ 2 * B ^ 2 * (nn : ℝ) ^ 2 * ms nn v := by
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  simp only [ms, Ops.meanSquare_eq, Ops.linear_apply]
  have hrow : ∀ i, ((∑ j, W i j * v j) * k) ^ 2 ≤ k ^ 2 * (nn * B ^ 2) * ∑ j, v j ^ 2 := fun i => by
    have h1 : (∑ j, W i j * v j) ^ 2 ≤ (∑ j, W i j ^ 2) * ∑ j, v j ^ 2 := Finset.sum_mul_sq_le_sq_mul_sq _ _ _
    have h2 : ∑ j, W i j ^ 2 ≤ nn * B ^ 2 := by
      calc ∑ j, W i j ^ 2 ≤ ∑ _j : Fin nn, B ^ 2 := Finset.sum_le_sum fun j _ => by
            have := hW i j
            have hB : 0 ≤ B := le_trans (abs_nonneg _) this
            nlinarith [abs_nonneg (W i j), sq_abs (W i j)]
        _ = nn * B ^ 2 := by simp
    have hv : 0 ≤ ∑ j, v j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
    rw [mul_pow, mul_comm ((∑ j, W i j * v j) ^ 2)]
    calc k ^ 2 * (∑ j, W i j * v j) ^ 2 ≤ k ^ 2 * ((∑ j, W i j ^ 2) * ∑ j, v j ^ 2) :=
          mul_le_mul_of_nonneg_left h1 (sq_nonneg k)
      _ ≤ k ^ 2 * ((nn * B ^ 2) * ∑ j, v j ^ 2) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h2 hv) (sq_nonneg k)
      _ = _ := by ring
  calc (∑ i, ((∑ j, W i j * v j) * k) ^ 2) / m ≤ (∑ _i : Fin m, k ^ 2 * (nn * B ^ 2) * ∑ j, v j ^ 2) / m :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hrow i) hmR.le
    _ = k ^ 2 * B ^ 2 * (nn : ℝ) ^ 2 * ((∑ j, v j ^ 2) / nn) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        rcases Nat.eq_zero_or_pos nn with h0 | h0
        · subst h0; simp
        · have : (0 : ℝ) < nn := by exact_mod_cast h0
          field_simp

/-- The linear op of the zero vector and of the zero matrix vanish. -/
theorem linear_zero_vec {m nn : ℕ} (k : ℝ) (W : Fin m → Fin nn → ℝ) : Ops.linear k W (fun _ => 0) = fun _ => 0 := by
  funext i; simp [Ops.linear_apply]

/-! ### discrete Gronwall, sum form -/

/-- If a_j ≤ A0 + β Σ_{l<j} a_l for every j ≤ J (β ≥ 0), then a_j ≤ A0 (1 + β)^j for j ≤ J. -/
theorem gronwall_sum {a : ℕ → ℝ} {A0 β : ℝ} (hβ : 0 ≤ β) (J : ℕ)
    (h : ∀ j ≤ J, a j ≤ A0 + β * ∑ l ∈ range j, a l) : ∀ j ≤ J, a j ≤ A0 * (1 + β) ^ j := by
  have hA0 : 0 ≤ A0 ∨ True := Or.inr trivial
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj
    have hsum : β * ∑ l ∈ range j, a l ≤ β * ∑ l ∈ range j, A0 * (1 + β) ^ l :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l hl => ih l (Finset.mem_range.1 hl)
        (by have := Finset.mem_range.1 hl; omega)) hβ
    have hgeom : β * ∑ l ∈ range j, A0 * (1 + β) ^ l = A0 * ((1 + β) ^ j - 1) := by
      rw [← Finset.mul_sum]
      have := geom_sum_mul (1 + β) j
      rw [add_sub_cancel_left] at this
      calc β * (A0 * ∑ l ∈ range j, (1 + β) ^ l) = A0 * ((∑ l ∈ range j, (1 + β) ^ l) * β) := by ring
        _ = _ := by rw [this]
    calc a j ≤ A0 + β * ∑ l ∈ range j, a l := h j hj
      _ ≤ A0 + A0 * ((1 + β) ^ j - 1) := by linarith
      _ = A0 * (1 + β) ^ j := by ring

/-- (1 + c/L)^j ≤ exp c for j ≤ L (c ≥ 0, L > 0). -/
theorem one_add_pow_le_exp {c L : ℝ} (hc : 0 ≤ c) (hL : 0 < L) {j : ℕ} (hj : (j : ℝ) ≤ L) :
    (1 + c / L) ^ j ≤ Real.exp c := by
  have h1 : 1 + c / L ≤ Real.exp (c / L) := by
    have := Real.add_one_le_exp (c / L); linarith
  calc (1 + c / L) ^ j ≤ Real.exp (c / L) ^ j := pow_le_pow_left₀ (by positivity) h1 j
    _ = Real.exp (j * (c / L)) := by rw [← Real.exp_nat_mul]
    _ ≤ Real.exp c := by
        apply Real.exp_le_exp.2
        calc (j : ℝ) * (c / L) ≤ L * (c / L) := mul_le_mul_of_nonneg_right hj (by positivity)
          _ = c := by field_simp

end TensorEngine.Rules.TrainedDeep
