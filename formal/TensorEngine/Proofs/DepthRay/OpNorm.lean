/- Operator norms of square matrices in the root mean square (`Stab.OpNormLe`), and Gronwall with per-step
   coefficients: the network-free tools of the per-block bounds (`OpBounds.lean`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.DiscreteGronwall
import TensorEngine.Proofs.ResidualLimit.OneStep

open Finset

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le)

/-! ### Operator norms of matrices -/

section Mat

variable {n : ℕ}

lemma sum_sq_eq (hn : 0 < n) (y : Fin n → ℝ) : ∑ i, y i ^ 2 = n * Stab.ms y := by
  have : (n : ℝ) ≠ 0 := by positivity
  unfold Stab.ms
  field_simp

/-- ‖A y‖ ≤ |C| ‖y‖ in the root mean square, from `OpNormLe A C`. -/
lemma nrm_mv_le {A : Fin n → Fin n → ℝ} {C : ℝ} (h : Stab.OpNormLe A C) (y : Fin n → ℝ) :
    nrm (mv A y) ≤ |C| * nrm y := by
  have h1 : Stab.ms (mv A y) ≤ (|C| * nrm y) ^ 2 := by
    rw [mul_pow, nrm_sq, sq_abs]
    unfold Stab.ms
    rw [mul_div_assoc']
    exact div_le_div_of_nonneg_right (h y) (Nat.cast_nonneg n)
  unfold nrm
  calc Real.sqrt (Stab.ms (mv A y)) ≤ Real.sqrt ((|C| * nrm y) ^ 2) := Real.sqrt_le_sqrt h1
    _ = |C| * nrm y := Real.sqrt_sq (by have := nrm_nonneg y; positivity)

/-- The converse: a bound in the root mean square is `OpNormLe`. -/
lemma opNormLe_of_nrm (hn : 0 < n) {A : Fin n → Fin n → ℝ} {C : ℝ}
    (h : ∀ y, nrm (mv A y) ≤ C * nrm y) : Stab.OpNormLe A C := by
  intro y
  have h1 : Stab.ms (mv A y) ≤ (C * nrm y) ^ 2 := by
    have := pow_le_pow_left₀ (nrm_nonneg _) (h y) 2
    rwa [nrm_sq] at this
  have e : ∑ i, (∑ j, A i j * y j) ^ 2 = n * Stab.ms (mv A y) := sum_sq_eq hn (mv A y)
  rw [e, mul_pow, nrm_sq] at *
  rw [sum_sq_eq hn y]
  nlinarith [h1]

lemma opNormLe_mono {A : Fin n → Fin n → ℝ} {a b : ℝ} (h : Stab.OpNormLe A a) (ha : 0 ≤ a) (hab : a ≤ b) :
    Stab.OpNormLe A b := fun y =>
  (h y).trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ ha hab 2) (sum_nonneg fun _ _ => sq_nonneg _))

lemma opNormLe_zero {R : ℝ} : Stab.OpNormLe (fun _ _ : Fin n => (0 : ℝ)) R := fun y => by
  simpa using (by positivity : 0 ≤ R ^ 2 * ∑ j, y j ^ 2)

/-- The matrices whose operator norm after division by √n is at most R form a closed set. -/
lemma isClosed_opNormLe {R : ℝ} :
    IsClosed {W : Fin n → Fin n → ℝ | Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R} := by
  simp only [Stab.OpNormLe, Set.ofPred_forall]
  exact isClosed_iInter fun v => isClosed_le (by fun_prop) continuous_const

lemma opNormLe_add (hn : 0 < n) {A B : Fin n → Fin n → ℝ} {a b : ℝ} (hA : Stab.OpNormLe A a)
    (hB : Stab.OpNormLe B b) (ha : 0 ≤ a) (hb : 0 ≤ b) : Stab.OpNormLe (fun i j => A i j + B i j) (a + b) := by
  refine opNormLe_of_nrm hn fun y => ?_
  have e : mv (fun i j => A i j + B i j) y = fun i => mv A y i + mv B y i :=
    funext fun i => by simp [mv, add_mul, Finset.sum_add_distrib]
  rw [e]
  have h1 := nrm_mv_le hA y
  have h2 := nrm_mv_le hB y
  rw [abs_of_nonneg ha] at h1
  rw [abs_of_nonneg hb] at h2
  linarith [nrm_add_le (mv A y) (mv B y)]

lemma opNormLe_smul (hn : 0 < n) (s : ℝ) {A : Fin n → Fin n → ℝ} {a : ℝ} (hA : Stab.OpNormLe A a) (ha : 0 ≤ a) :
    Stab.OpNormLe (fun i j => s * A i j) (|s| * a) := by
  refine opNormLe_of_nrm hn fun y => ?_
  have e : mv (fun i j => s * A i j) y = fun i => s * mv A y i :=
    funext fun i => by simp [mv, mul_assoc, Finset.mul_sum]
  rw [e, nrm_smul]
  have := nrm_mv_le hA y
  rw [abs_of_nonneg ha] at this
  calc |s| * nrm (mv A y) ≤ |s| * (a * nrm y) := by gcongr
    _ = |s| * a * nrm y := by ring

lemma opNormLe_sub (hn : 0 < n) {A B : Fin n → Fin n → ℝ} {a b : ℝ} (hA : Stab.OpNormLe A a)
    (hB : Stab.OpNormLe B b) (ha : 0 ≤ a) (hb : 0 ≤ b) : Stab.OpNormLe (fun i j => A i j - B i j) (a + b) := by
  have h := opNormLe_add hn hA (opNormLe_smul hn (-1) hB hb) ha (mul_nonneg (abs_nonneg _) hb)
  simpa [sub_eq_add_neg] using h

/-- The rank-one matrix a bᵀ/n has operator norm at most ‖a‖ ‖b‖ (root mean squares). -/
lemma opNormLe_rankOne (hn : 0 < n) (a b : Fin n → ℝ) :
    Stab.OpNormLe (fun i j => a i * b j / n) (nrm a * nrm b) := by
  refine opNormLe_of_nrm hn fun y => ?_
  set s := (∑ j, b j * y j) / n with hs
  have e : mv (fun i j => a i * b j / n) y = fun i => s * a i := by
    funext i
    simp only [mv, hs, Finset.sum_div, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [e, nrm_smul]
  have h1 : |s| ≤ nrm b * nrm y := abs_avg_le b y
  have := nrm_nonneg a
  calc |s| * nrm a ≤ (nrm b * nrm y) * nrm a := by gcongr
    _ = nrm a * nrm b * nrm y := by ring

lemma linear_eq_mv (W : Fin n → Fin n → ℝ) (y : Fin n → ℝ) :
    Ops.linear (1 / Real.sqrt n) W y = mv (fun i j => W i j / Real.sqrt n) y :=
  funext fun i => by
    simp only [Ops.linear_apply, mv, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring

lemma linearT_eq_mv (W : Fin n → Fin n → ℝ) (y : Fin n → ℝ) :
    Ops.linearT (1 / Real.sqrt n) W y = mv (fun j i => W i j / Real.sqrt n) y :=
  funext fun j => by
    simp only [Ops.linearT_apply, mv, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring

/-- `nrm_linear_le` with the bound R of this block in place of 8. -/
lemma nrm_linear_le_R {W : Fin n → Fin n → ℝ} {R : ℝ} (hW : Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R)
    (y : Fin n → ℝ) : nrm (Ops.linear (1 / Real.sqrt n) W y) ≤ |R| * nrm y := by
  rw [linear_eq_mv]
  exact nrm_mv_le hW y

/-- `nrm_linearT_le` with the bound R of this block in place of 8. -/
lemma nrm_linearT_le_R {W : Fin n → Fin n → ℝ} {R : ℝ} (hW : Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R)
    (y : Fin n → ℝ) : nrm (Ops.linearT (1 / Real.sqrt n) W y) ≤ |R| * nrm y := by
  rw [linearT_eq_mv]
  exact nrm_mv_le (Stab.opNormLe_transpose hW) y

end Mat

lemma opNormLe_neg {n : ℕ} {M : Fin n → Fin n → ℝ} {C : ℝ} (h : Programs.Stab.OpNormLe M C) :
    Programs.Stab.OpNormLe (fun i j => -M i j) C := fun y => by
  simpa [neg_mul, Finset.sum_neg_distrib, neg_sq] using h y

/-! ### Gronwall with per-step coefficients -/

lemma gronwall_var {a r κ : ℕ → ℝ} (ha : ∀ k, 0 ≤ a k) (hr : ∀ k, 0 ≤ r k) (hκ : ∀ k, 0 ≤ κ k) (N : ℕ)
    (h : ∀ k < N, a (k + 1) ≤ (1 + r k) * a k + κ k) :
    a N ≤ Real.exp (∑ k ∈ range N, r k) * (a 0 + ∑ k ∈ range N, κ k) :=
  Rules.gronwall_discrete a r κ N hr hκ (ha 0) h N le_rfl

end TensorEngine.DepthRay
