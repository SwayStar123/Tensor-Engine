import TensorEngine.Proofs.Rates.UsedOnceStep
import TensorEngine.Proofs.Programs.Stability.Basic

/-! Normalized Euclidean estimates for the full width-n linear MLP. -/

noncomputable section

namespace TensorEngine.LongTraining.GaussianLinear

open TensorEngine.Programs.Stab Finset

def rms {n : ℕ} (x : Fin n → ℝ) : ℝ := Real.sqrt (ms x)

def avgDot {n : ℕ} (x y : Fin n → ℝ) : ℝ := (∑ i, x i * y i) / n

def mv {n : ℕ} (A : Fin n → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => ∑ j, A i j * x j

def tr {n : ℕ} (A : Fin n → Fin n → ℝ) : Fin n → Fin n → ℝ := fun i j => A j i

def outer {n : ℕ} (x y : Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => x i * y j / n

lemma rms_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ rms x := Real.sqrt_nonneg _

lemma rms_sq {n : ℕ} (x : Fin n → ℝ) : rms x ^ 2 = ms x := Real.sq_sqrt (ms_nonneg _)

lemma rms_smul {n : ℕ} (c : ℝ) (x : Fin n → ℝ) :
    rms (fun i => c * x i) = |c| * rms x := by
  unfold rms ms
  simp only [mul_pow, ← mul_sum, mul_div_assoc]
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

lemma rms_add {n : ℕ} (x y : Fin n → ℝ) :
    rms (fun i => x i + y i) ≤ rms x + rms y := by
  simp only [rms, TensorEngine.Rates.sqrt_ms_eq]
  rw [← add_div]
  refine div_le_div_of_nonneg_right ?_ (Real.sqrt_nonneg _)
  exact norm_add_le (WithLp.toLp 2 x : EuclideanSpace ℝ (Fin n)) (WithLp.toLp 2 y)

lemma rms_add_smul_sub {n : ℕ} (x y : Fin n → ℝ) (c : ℝ) :
    |rms (fun i => x i + c * y i) - rms x| ≤ |c| * rms y := by
  have h := TensorEngine.Rates.abs_sqrt_ms_sub_le (fun i => x i + c * y i) x
  have he : (fun i => x i + c * y i) - x = fun i => c * y i := by ext i; simp
  rw [he] at h
  exact h.trans_eq (rms_smul c y)

lemma avgDot_self {n : ℕ} (x : Fin n → ℝ) : avgDot x x = ms x := by
  simp only [avgDot, ms, pow_two]

lemma avgDot_comm {n : ℕ} (x y : Fin n → ℝ) : avgDot x y = avgDot y x := by
  simp only [avgDot, mul_comm]

lemma avgDot_add_left {n : ℕ} (x y z : Fin n → ℝ) :
    avgDot (fun i => x i + y i) z = avgDot x z + avgDot y z := by
  simp only [avgDot, add_mul, sum_add_distrib, add_div]

lemma avgDot_add_right {n : ℕ} (x y z : Fin n → ℝ) :
    avgDot x (fun i => y i + z i) = avgDot x y + avgDot x z := by
  simp only [avgDot, mul_add, sum_add_distrib, add_div]

lemma avgDot_smul_left {n : ℕ} (c : ℝ) (x y : Fin n → ℝ) :
    avgDot (fun i => c * x i) y = c * avgDot x y := by
  simp only [avgDot, mul_assoc, ← mul_sum, mul_div_assoc]

lemma avgDot_smul_right {n : ℕ} (c : ℝ) (x y : Fin n → ℝ) :
    avgDot x (fun i => c * y i) = c * avgDot x y := by
  rw [avgDot_comm, avgDot_smul_left, avgDot_comm]

lemma avgDot_bound {n : ℕ} (x y : Fin n → ℝ) :
    |avgDot x y| ≤ rms x * rms y := by
  have h := avg_mul_sq_le x y
  have hx := rms_sq x
  have hy := rms_sq y
  have hp : 0 ≤ rms x * rms y := mul_nonneg (rms_nonneg _) (rms_nonneg _)
  apply (sq_le_sq₀ (abs_nonneg _) hp).mp
  rw [sq_abs, mul_pow, hx, hy]
  exact h

lemma mv_add {n : ℕ} (A : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) :
    mv A (fun i => x i + y i) = fun i => mv A x i + mv A y i := by
  ext i
  simp only [mv, mul_add, sum_add_distrib]

lemma mv_smul {n : ℕ} (A : Fin n → Fin n → ℝ) (c : ℝ) (x : Fin n → ℝ) :
    mv A (fun i => c * x i) = fun i => c * mv A x i := by
  ext i
  simp only [mv, mul_sum]
  apply sum_congr rfl
  intro j hj
  ring

lemma mv_mat_add {n : ℕ} (A B : Fin n → Fin n → ℝ) (x : Fin n → ℝ) :
    mv (fun i j => A i j + B i j) x = fun i => mv A x i + mv B x i := by
  ext i
  simp only [mv, add_mul, sum_add_distrib]

lemma mv_mat_smul {n : ℕ} (A : Fin n → Fin n → ℝ) (c : ℝ) (x : Fin n → ℝ) :
    mv (fun i j => c * A i j) x = fun i => c * mv A x i := by
  ext i
  simp only [mv, mul_assoc, mul_sum]

lemma mv_outer {n : ℕ} (x y z : Fin n → ℝ) :
    mv (outer x y) z = fun i => avgDot y z * x i := by
  ext i
  simp only [mv, outer, avgDot, div_mul_eq_mul_div, sum_mul, sum_div]
  apply sum_congr rfl
  intro j hj
  ring

lemma avgDot_mv {n : ℕ} (A : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) :
    avgDot x (mv A y) = avgDot (mv (tr A) x) y := by
  unfold avgDot mv tr
  congr 1
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro i hi
  apply sum_congr rfl
  intro j hj
  ring

lemma rms_mv_le {n : ℕ} {A : Fin n → Fin n → ℝ} {L : ℝ}
    (hL : 0 ≤ L) (hA : OpNormLe A L) (x : Fin n → ℝ) : rms (mv A x) ≤ L * rms x := by
  apply (sq_le_sq₀ (rms_nonneg _) (mul_nonneg hL (rms_nonneg _))).mp
  rw [mul_pow, rms_sq, rms_sq]
  unfold ms
  rw [mul_div_assoc']
  exact div_le_div_of_nonneg_right (hA x) (Nat.cast_nonneg n)

lemma opNormLe_of_rms {n : ℕ} (hn : 0 < n) {A : Fin n → Fin n → ℝ} {L : ℝ}
    (hL : 0 ≤ L) (h : ∀ x, rms (mv A x) ≤ L * rms x) : OpNormLe A L := by
  intro x
  have hs := (sq_le_sq₀ (rms_nonneg _) (mul_nonneg hL (rms_nonneg x))).mpr (h x)
  rw [mul_pow, rms_sq, rms_sq] at hs
  unfold ms at hs
  rw [mul_div_assoc'] at hs
  exact (div_le_div_iff_of_pos_right (by exact_mod_cast hn : (0 : ℝ) < n)).mp hs

lemma opNormLe_add_outer {n : ℕ} (hn : 0 < n) {A : Fin n → Fin n → ℝ} {L : ℝ}
    (hL : 0 ≤ L) (hA : OpNormLe A L) (c : ℝ) (u v : Fin n → ℝ) :
    OpNormLe (fun i j => A i j + c * outer u v i j) (L + |c| * rms u * rms v) := by
  apply opNormLe_of_rms hn (add_nonneg hL (mul_nonneg (mul_nonneg (abs_nonneg _) (rms_nonneg _)) (rms_nonneg _)))
  intro x
  rw [mv_mat_add, mv_mat_smul, mv_outer]
  refine (rms_add _ _).trans ?_
  have hs : rms (fun i => c * (avgDot v x * u i)) = |c| * (|avgDot v x| * rms u) := by
    rw [rms_smul, rms_smul]
  rw [hs]
  have hd := mul_le_mul_of_nonneg_right (avgDot_bound v x) (rms_nonneg u)
  have hm := mul_le_mul_of_nonneg_left hd (abs_nonneg c)
  nlinarith [rms_mv_le hL hA x]

lemma opNormLe_mono {n : ℕ} {A : Fin n → Fin n → ℝ} {L L' : ℝ}
    (hL : 0 ≤ L) (hLL : L ≤ L') (hA : OpNormLe A L) : OpNormLe A L' := by
  intro x
  refine (hA x).trans ?_
  exact mul_le_mul_of_nonneg_right (sq_le_sq₀ hL (hL.trans hLL) |>.mpr hLL)
    (sum_nonneg fun _ _ => sq_nonneg _)

end TensorEngine.LongTraining.GaussianLinear
