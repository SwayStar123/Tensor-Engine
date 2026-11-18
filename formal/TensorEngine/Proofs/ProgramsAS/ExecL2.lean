/- Euclidean norms of width-n vectors and of one executed instruction (1/√n) W x (or Wᵀ x): the estimates of the
   deterministic execution-stability lemma (P68 (12)–(17)). -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Programs.Stability.Basic

open Finset

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx blk)
open Programs.Stab (OpNormLe opNormLe_of_sum_sq_le opNormLe_transpose)

/-- The Euclidean norm of a width-n vector. -/
def l2 {n : ℕ} (v : Fin n → ℝ) : ℝ := √(∑ i, v i ^ 2)

section L2

variable {n : ℕ}

lemma l2_nonneg (v : Fin n → ℝ) : 0 ≤ l2 v := Real.sqrt_nonneg _

lemma l2_add_le (u v : Fin n → ℝ) : l2 (u + v) ≤ l2 u + l2 v := by
  have e : ∀ w : Fin n → ℝ, l2 w = ‖(WithLp.toLp 2 w : EuclideanSpace ℝ (Fin n))‖ := fun w => by
    rw [EuclideanSpace.norm_eq]
    simp [l2, Real.norm_eq_abs, sq_abs]
  rw [e, e, e, WithLp.toLp_add]
  exact norm_add_le _ _

lemma l2_mono {u v : Fin n → ℝ} (h : ∀ i, |u i| ≤ v i) : l2 u ≤ l2 v :=
  Real.sqrt_le_sqrt (sum_le_sum fun i _ => by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2)

lemma l2_const_mul (c : ℝ) (v : Fin n → ℝ) : l2 (fun i => c * v i) = |c| * l2 v := by
  simp only [l2, mul_pow, ← mul_sum]
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

lemma l2_const (c : ℝ) : l2 (fun _ : Fin n => c) = √n * |c| := by
  simp only [l2, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [Real.sqrt_mul (Nat.cast_nonneg n), Real.sqrt_sq_eq_abs]

lemma l2_abs (v : Fin n → ℝ) : l2 (fun i => |v i|) = l2 v := by
  simp [l2, sq_abs]

lemma abs_le_l2 (v : Fin n → ℝ) (i : Fin n) : |v i| ≤ l2 v := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (single_le_sum (f := fun j => v j ^ 2) (fun j _ => sq_nonneg _) (mem_univ i))

/-- A uniformly bounded vector: ‖v‖ ≤ √n B. -/
lemma l2_le_of_abs_le {v : Fin n → ℝ} {B : ℝ} (h : ∀ i, |v i| ≤ B) : l2 v ≤ √n * B := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [l2]
  have hB : 0 ≤ B := (abs_nonneg _).trans (h ⟨0, hn⟩)
  simpa [l2_const, abs_of_nonneg hB] using l2_mono (v := fun _ => B) h

/-- An average against the Euclidean norm (Cauchy–Schwarz): √n |(1/n) Σ v| ≤ ‖v‖. -/
lemma sqrt_mul_abs_avg_le (v : Fin n → ℝ) : √n * |(∑ i, v i) / n| ≤ l2 v := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [l2_nonneg]
  have hcs : |∑ i, v i| ≤ √n * l2 v := by
    rw [l2, ← Real.sqrt_mul (Nat.cast_nonneg n), ← Real.sqrt_sq_eq_abs]
    refine Real.sqrt_le_sqrt ?_
    simpa using sq_sum_le_card_mul_sum_sq (s := univ) (f := v)
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  rw [abs_div, Nat.abs_cast]
  calc √n * (|∑ i, v i| / n) ≤ √n * (√n * l2 v / n) := by gcongr
    _ = l2 v := by
        rw [mul_div_assoc', ← mul_assoc, Real.mul_self_sqrt (Nat.cast_nonneg _)]
        field_simp

/-- The same as a bound on the average: |(1/n) Σ v| ≤ X / √n once ‖v‖ ≤ X. -/
lemma abs_avg_le {v : Fin n → ℝ} {X : ℝ} (h : l2 v ≤ X) : |(∑ i, v i) / n| ≤ X / √n := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hs : 0 < √(n : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hn)
  rw [le_div_iff₀ hs, mul_comm]
  exact (sqrt_mul_abs_avg_le v).trans h

end L2

/-! ### One executed instruction -/

section Op

variable {n : ℕ}

/-- The executed op of one instruction: (1/√n) A x, or (1/√n) Aᵀ x for a transposed use. -/
def opB (b : Bool) (A : Fin n → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  if b then Ops.linearT (1 / √n) A x else Ops.linear (1 / √n) A x

lemma l2_mulVec_le {B : Fin n → Fin n → ℝ} {C : ℝ} (hC : 0 ≤ C) (h : OpNormLe B C) (x : Fin n → ℝ) :
    l2 (fun i => ∑ j, B i j * x j) ≤ C * l2 x := by
  have e : C * l2 x = √(C ^ 2 * ∑ j, x j ^ 2) := by rw [Real.sqrt_mul (sq_nonneg C), Real.sqrt_sq hC, l2]
  rw [e]
  exact Real.sqrt_le_sqrt (h x)

/-- ‖op A x‖ ≤ C ‖x‖ when A / √n has operator norm at most C (either orientation). -/
lemma l2_opB_le (b : Bool) {A : Fin n → Fin n → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (h : OpNormLe (fun i j => A i j / √n) C) (x : Fin n → ℝ) : l2 (opB b A x) ≤ C * l2 x := by
  cases b
  · have e : opB false A x = fun i => ∑ j, A i j / √n * x j := by
      funext i
      simp only [opB, Bool.false_eq_true, ite_false, Ops.linear_apply, sum_mul]
      exact sum_congr rfl fun j _ => by ring
    rw [e]
    exact l2_mulVec_le hC h x
  · have e : opB true A x = fun i => ∑ j, A j i / √n * x j := by
      funext i
      simp only [opB, ite_true, Ops.linearT_apply, sum_mul]
      exact sum_congr rfl fun j _ => by ring
    rw [e]
    exact l2_mulVec_le hC (opNormLe_transpose h) x

/-- The operator norm is at most the Frobenius norm. -/
lemma opNormLe_frob (A : Fin n → Fin n → ℝ) :
    OpNormLe (fun i j => A i j / √n) (√(∑ i, ∑ j, A i j ^ 2) / √n) := by
  refine opNormLe_of_sum_sq_le (le_of_eq ?_)
  simp only [div_pow, ← sum_div]
  rw [Real.sq_sqrt (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)]

/-- The perturbation of one instruction: op_A x − op_B y = op_B (x − y) + op_(A − B) x. -/
lemma opB_sub (b : Bool) (A B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) :
    opB b A x - opB b B y = opB b B (x - y) + opB b (A - B) x := by
  funext i
  cases b <;>
    simp only [opB, Bool.false_eq_true, ite_true, ite_false, Ops.linear_apply, Ops.linearT_apply, Pi.sub_apply,
      Pi.add_apply, mul_sub, sub_mul, sum_sub_distrib] <;> ring

/-- One matrix block is within the Euclidean distance of the draws. -/
lemma sum_blk_sub_sq_le {M : ℕ} (V W : Idx M n → ℝ) (w : Fin M) :
    ∑ i, ∑ j, (blk V w - blk W w) i j ^ 2 ≤ ∑ e, (V e - W e) ^ 2 := by
  rw [Fintype.sum_prod_type]
  simp_rw [Fintype.sum_prod_type]
  exact single_le_sum (f := fun w' => ∑ i, ∑ j, (V (w', i, j) - W (w', i, j)) ^ 2)
    (fun _ _ => by positivity) (mem_univ w)

/-- **One instruction** (P68 (16)–(17)): with ‖W_w / √n‖ ≤ 8 and Euclidean distance ‖V − W‖ ≤ R ≤ √n,
‖op_V x' − op_W x‖ ≤ 9 ‖x' − x‖ + R ‖x‖ / √n. -/
lemma l2_opB_sub_le {M : ℕ} (b : Bool) {V W : Idx M n → ℝ} (w : Fin M) {R : ℝ}
    (hW : OpNormLe (fun i j => blk W w i j / √n) 8) (hd : √(∑ e, (V e - W e) ^ 2) ≤ R) (hRn : R ≤ √n)
    (x x' : Fin n → ℝ) :
    l2 (opB b (blk V w) x' - opB b (blk W w) x) ≤ 9 * l2 (x' - x) + R / √n * l2 x := by
  rw [opB_sub]
  have hF : √(∑ i, ∑ j, (blk V w - blk W w) i j ^ 2) / √n ≤ R / √n :=
    div_le_div_of_nonneg_right ((Real.sqrt_le_sqrt (sum_blk_sub_sq_le V W w)).trans hd) (Real.sqrt_nonneg _)
  have hR1 : R / √n ≤ 1 := div_le_one_of_le₀ hRn (Real.sqrt_nonneg _)
  have hR0 : 0 ≤ R := (Real.sqrt_nonneg _).trans hd
  have h1 := l2_opB_le b (by norm_num) hW (x' - x)
  have h2 := (l2_opB_le b (by positivity) (opNormLe_frob (blk V w - blk W w)) x').trans
    (mul_le_mul_of_nonneg_right hF (l2_nonneg _))
  have h3 : l2 x' ≤ l2 x + l2 (x' - x) := by simpa using l2_add_le x (x' - x)
  have h4 : R / √n * l2 x' ≤ R / √n * l2 x + l2 (x' - x) := by
    nlinarith [l2_nonneg (x' - x), l2_nonneg x, div_nonneg hR0 (Real.sqrt_nonneg (n : ℝ))]
  linarith [l2_add_le (opB b (blk W w) (x' - x)) (opB b (blk V w - blk W w) x')]

end Op

end TensorEngine.ProgramsAS
