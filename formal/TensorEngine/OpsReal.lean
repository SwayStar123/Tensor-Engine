/- The executable primitives (`TensorEngine/Ops.lean`) over ℝ, and bridge lemmas from their fold
   forms to Mathlib's `Finset` sums. The claims (`Generated/<Area>.lean`) are stated about the `Ops`
   definitions at `ℝ`; their proofs (`Proofs/<Area>.lean`) go through these lemmas.
   Shared file (edited by the integrator only): area ops are bridged in `TensorEngine/OpsReal/<Area>.lean`.

   The gap between the Float definitions (executed) and these ℝ ones is only the scalar instance:
   the same definition, with Float arithmetic rounded and ℝ arithmetic exact. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Tactic.Positivity
import TensorEngine.Ops

open Finset

namespace TensorEngine.Ops

noncomputable instance : Scalar ℝ where
  ofNat n := n
  sqrt := Real.sqrt
  exp := Real.exp
  cos := Real.cos
  sin := Real.sin
  tanh := Real.tanh
  rpow a b := a ^ b

@[simp] lemma ofNat_real (n : ℕ) : (Scalar.ofNat n : ℝ) = n := rfl
@[simp] lemma sqrt_real (a : ℝ) : Scalar.sqrt a = Real.sqrt a := rfl
@[simp] lemma exp_real (a : ℝ) : Scalar.exp a = Real.exp a := rfl
@[simp] lemma cos_real (a : ℝ) : Scalar.cos a = Real.cos a := rfl
@[simp] lemma sin_real (a : ℝ) : Scalar.sin a = Real.sin a := rfl
@[simp] lemma tanh_real (a : ℝ) : Scalar.tanh a = Real.tanh a := rfl
@[simp] lemma rpow_real (a b : ℝ) : Scalar.rpow a b = a ^ b := rfl

private lemma foldl_add {M : Type} [AddCommMonoid M] {n : ℕ} (f : Fin n → M) (l : List (Fin n)) (a : M) :
    l.foldl (fun acc j => acc + f j) a = a + (l.map f).sum := by
  induction l generalizing a with
  | nil => simp
  | cons j l ih => simp [ih, add_assoc]

/-- The fold is the Finset sum in any commutative monoid (in particular over ℝ). -/
theorem sumFin_eq_sum {M : Type} [AddCommMonoid M] (n : ℕ) (f : Fin n → M) :
    sumFin n f = ∑ j, f j := by
  rw [sumFin, foldl_add, Fin.sum_univ_def, zero_add]

@[simp] theorem dot_eq (n : ℕ) (w x : Fin n → ℝ) : dot n w x = ∑ j, w j * x j :=
  sumFin_eq_sum n _

@[simp] theorem linear_apply {m n : ℕ} (k : ℝ) (w : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (i : Fin m) :
    linear k w x i = (∑ j, w i j * x j) * k := by
  simp [linear]

@[simp] theorem linearWeightVjp_apply {P m n : ℕ} (k : ℝ) (δ : Fin P → Fin m → ℝ)
    (x : Fin P → Fin n → ℝ) (i : Fin m) (j : Fin n) :
    linearWeightVjp k δ x i j = k * ∑ q, δ q i * x q j := by
  simp [linearWeightVjp, sumFin_eq_sum, mul_comm]

@[simp] theorem linearT_apply {m n : ℕ} (k : ℝ) (w : Fin m → Fin n → ℝ) (x : Fin m → ℝ) (j : Fin n) :
    linearT k w x j = (∑ i, x i * w i j) * k := by
  simp [linearT]

theorem meanSquare_eq (n : ℕ) (x : Fin n → ℝ) : meanSquare n x = (∑ j, x j ^ 2) / n := by
  simp [meanSquare, sumFin_eq_sum, sq]

theorem meanSquare_nonneg (n : ℕ) (x : Fin n → ℝ) : 0 ≤ meanSquare n x := by
  rw [meanSquare_eq]
  exact div_nonneg (sum_nonneg fun j _ => sq_nonneg _) (Nat.cast_nonneg n)

theorem rmsnorm_apply {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (i : Fin n) :
    rmsnorm eps x i = x i / Real.sqrt (meanSquare n x + eps) := by
  simp [rmsnorm, div_eq_mul_inv]

theorem rmsnormGain_apply {n : ℕ} (eps : ℝ) (g x : Fin n → ℝ) (i : Fin n) :
    rmsnormGain eps g x i = x i / Real.sqrt (meanSquare n x + eps) * g i := by
  simp [rmsnormGain, rmsnorm_apply]

@[simp] theorem contract_apply {Tq Tk d : ℕ} (k : ℝ) (a : Fin Tq → Fin d → ℝ) (b : Fin Tk → Fin d → ℝ)
    (q : Fin Tq) (j : Fin Tk) : contract k a b q j = (∑ c, a q c * b j c) * k := by
  simp [contract]

@[simp] theorem attend_eq {T : ℕ} (p v : Fin T → ℝ) : attend p v = ∑ k, p k * v k :=
  sumFin_eq_sum T _

theorem attendMap_apply {Tq Tk d : ℕ} (p : Fin Tq → Fin Tk → ℝ) (v : Fin Tk → Fin d → ℝ) (q : Fin Tq)
    (c : Fin d) : attendMap p v q c = ∑ k, p q k * v k c := by
  simp [attendMap]

/-- The causal softmax over ℝ is the textbook formula: the max shift cancels. -/
theorem causalSoftmaxRow_eq {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (k : Fin T) :
    causalSoftmaxRow q s k
      = if k ≤ q then Real.exp (s k) / ∑ j, (if j ≤ q then Real.exp (s j) else 0) else 0 := by
  have hexp : ∀ j, causalExp q s j = (if j ≤ q then Real.exp (s j) else 0) * Real.exp (-rowMax q s) := by
    intro j
    unfold causalExp
    split_ifs <;> simp [sub_eq_add_neg, Real.exp_add]
  have hsum : sumFin T (causalExp q s)
      = (∑ j, (if j ≤ q then Real.exp (s j) else 0)) * Real.exp (-rowMax q s) := by
    rw [sumFin_eq_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => hexp j
  rw [causalSoftmaxRow, hsum, hexp, mul_div_mul_right _ _ (Real.exp_pos _).ne']
  split_ifs <;> simp

/-- The causal softmax weights of a row sum to one. -/
theorem causalSoftmaxRow_sum {T : ℕ} (q : Fin T) (s : Fin T → ℝ) : ∑ k, causalSoftmaxRow q s k = 1 := by
  have hpos : 0 < ∑ j, (if j ≤ q then Real.exp (s j) else 0) :=
    lt_of_lt_of_le (by simpa using Real.exp_pos (s q))
      (Finset.single_le_sum (f := fun j => if j ≤ q then Real.exp (s j) else 0)
        (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ q))
  simp only [causalSoftmaxRow_eq]
  rw [← div_self hpos.ne', Finset.sum_div]
  exact Finset.sum_congr rfl fun j _ => by split_ifs <;> simp

theorem rope_left {h : ℕ} (base : ℝ) (t : ℕ) (x : Fin (h + h) → ℝ) (i : Fin h) :
    rope base t h x (Fin.castAdd h i)
      = x (Fin.castAdd h i) * Real.cos (ropeAngle base t h i)
        - x (Fin.natAdd h i) * Real.sin (ropeAngle base t h i) := by
  simp only [rope, Fin.addCases_left, cos_real, sin_real]

theorem rope_right {h : ℕ} (base : ℝ) (t : ℕ) (x : Fin (h + h) → ℝ) (i : Fin h) :
    rope base t h x (Fin.natAdd h i)
      = x (Fin.castAdd h i) * Real.sin (ropeAngle base t h i)
        + x (Fin.natAdd h i) * Real.cos (ropeAngle base t h i) := by
  simp only [rope, Fin.addCases_right, cos_real, sin_real]

theorem ropeAngle_eq (base : ℝ) (t h : ℕ) (i : Fin h) :
    ropeAngle base t h i = t * base ^ (-((2 * i.val : ℕ) : ℝ) / ((h + h : ℕ) : ℝ)) := by
  simp [ropeAngle, ropeInvFreq]

end TensorEngine.Ops
