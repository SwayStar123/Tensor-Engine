/- The Float erf algorithm (`Ops.floatErf`, `Ops/Gelu.lean`) as a definition generic over the scalar type, so that the
   SAME code is evaluated over ℝ (where it can be compared with the true erf) and over Float (where it is executed).

   * `taylorLoop` / `cfLoop` / `erfPos` are the bodies of `Ops.erfTaylorSum` / `Ops.erfcContFrac` / the branches of
     `Ops.floatErf` on t = |x|, written with the same operations in the same order, with the Float numerals and
     `Nat.toFloat` replaced by `Scalar.ofNat` (= `Float.ofNat`, `Nat.toFloat`).
   * At Float they are the executed functions, by `rfl` (`taylorLoop_float`, `cfLoop_float`, `floatErf_eq`).
   * `realErf` is the odd extension of `erfPos` at ℝ: the algorithm's arithmetic evaluated exactly (no rounding).
   * The loops as left folds (`taylorSt`, `cfSt`), by `rfl`. -/
import Mathlib.Basic.Real.Basic
import TensorEngine.Ops.Gelu
import TensorEngine.OpsReal.Gelu

set_option linter.unusedSectionVars false

namespace TensorEngine.ErfBridge

open TensorEngine.Ops

section Generic

variable {α : Type} [Scalar α] [Add α] [Sub α] [Mul α] [Div α] [Neg α] [One α]

/-- The Maclaurin loop of `Ops.erfTaylorSum`: a_0 = t, a_n = −a_{n−1} t²/n, s += a_n/(2n+1), n = 1..39. -/
def taylorLoop (t : α) : α := Id.run do
  let t2 := t * t
  let mut a := t
  let mut s := t
  for n in [1:40] do
    let k := Scalar.ofNat n
    a := -a * t2 / k
    s := s + a / (Scalar.ofNat 2 * k + 1)
  return s

/-- The continued-fraction loop of `Ops.erfcContFrac`: f = t, then f ← t + (k/2)/f for k = 300, 299, ..., 1. -/
def cfLoop (t : α) : α := Id.run do
  let mut f := t
  for i in [0:300] do
    let k := Scalar.ofNat (300 - i)
    f := t + k / Scalar.ofNat 2 / f
  return f

variable [LT α] [DecidableRel (α := α) (· < ·)] [ScalarErf α]

/-- `Ops.floatErf` on t = |x| (the three branches). -/
def erfPos (t : α) : α :=
  if t < 1 then Scalar.ofNat 2 / Scalar.sqrt ScalarErf.pi * taylorLoop t
  else if t < Scalar.ofNat 6 then 1 - Scalar.exp (-(t * t)) / Scalar.sqrt ScalarErf.pi / cfLoop t
  else 1

end Generic

theorem taylorLoop_float (t : Float) : taylorLoop t = erfTaylorSum t := rfl

theorem cfLoop_float (t : Float) : cfLoop t = erfcContFrac t := rfl

/-- `Ops.floatErf` is the generic algorithm at Float: odd extension of `erfPos` at t = |x| (NaN passes through). -/
theorem floatErf_eq (x : Float) :
    floatErf x = if x.isNaN then x else if x < 0 then -(erfPos x.abs) else erfPos x.abs := rfl

/-- The algorithm over ℝ: the odd extension of `erfPos` (same series length, continued-fraction depth and branch
    thresholds), with exact arithmetic. -/
noncomputable def realErf (x : ℝ) : ℝ := if x < 0 then -(erfPos |x|) else erfPos |x|

/-! ### The loops as left folds -/

section Folds

variable {α : Type} [Scalar α] [Add α] [Sub α] [Mul α] [Div α] [Neg α] [One α]

/-- One Maclaurin step on the state (a, s). -/
def taylorStep (t2 : α) (as : α × α) (n : ℕ) : α × α :=
  (-as.1 * t2 / Scalar.ofNat n, as.2 + (-as.1 * t2 / Scalar.ofNat n) / (Scalar.ofNat 2 * Scalar.ofNat n + 1))

/-- The state (a_n, s_n) after n steps. -/
def taylorSt (t : α) (n : ℕ) : α × α := (List.range' 1 n).foldl (taylorStep (t * t)) (t, t)

theorem taylorSt_zero (t : α) : taylorSt t 0 = (t, t) := rfl

theorem taylorSt_succ (t : α) (n : ℕ) : taylorSt t (n + 1) = taylorStep (t * t) (taylorSt t n) (n + 1) := by
  simp only [taylorSt, List.range'_concat, List.foldl_append, List.foldl_cons, List.foldl_nil, Nat.one_mul,
    Nat.add_comm 1 n]

/-- One continued-fraction step with index i (k = N − i). -/
def cfStep (t : α) (N : ℕ) (f : α) (i : ℕ) : α := t + Scalar.ofNat (N - i) / Scalar.ofNat 2 / f

/-- The state after n steps started from p. -/
def cfFrom (t : α) (N : ℕ) (p : α) (n : ℕ) : α := (List.range n).foldl (cfStep t N) p

/-- The loop state after n steps (with N = 300 in the algorithm), started from t. -/
def cfSt (t : α) (N n : ℕ) : α := cfFrom t N t n

theorem cfFrom_zero (t : α) (N : ℕ) (p : α) : cfFrom t N p 0 = p := rfl

theorem cfFrom_succ (t : α) (N : ℕ) (p : α) (n : ℕ) :
    cfFrom t N p (n + 1) = cfStep t N (cfFrom t N p n) n := by
  simp [cfFrom, List.range_succ, List.foldl_append]

end Folds

end TensorEngine.ErfBridge
