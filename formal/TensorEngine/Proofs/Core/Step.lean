/- The step leaves' real semantics as torch executes them (comparisons as 0/1 indicators, false at NaN, which no real
   is; floor, ceil, round half to even, trunc) and the laws `step.leaf`'s reply gives the rule (`defn.rules.step`): the
   residual phi x - slope x lies in [low, high], so a change is at most |slope| |dx| + (high - low) and a value at most
   |slope| |x| + max |low| |high|, never through phi'. Over ℝ only: a lowered comparison reads the indicator of a
   difference, which differs from torch at infinities (`aten_lowering._compare`). -/
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import TensorEngine.Core.Step

namespace TensorEngine.Core.Step

/-- torch.round: the nearest integer, ties to even. -/
noncomputable def roundEven (x : ℝ) : ℝ :=
  if x - ⌊x⌋ < 1/2 then ⌊x⌋ else if 1/2 < x - ⌊x⌋ then ⌊x⌋ + 1 else if Even ⌊x⌋ then ⌊x⌋ else ⌊x⌋ + 1

open Classical in
noncomputable def sem (fn : String) (x : ℝ) : ℝ :=
  if fn = "positive" then (if 0 < x then 1 else 0)
  else if fn = "negative" then (if x < 0 then 1 else 0)
  else if fn = "nonnegative" then (if 0 ≤ x then 1 else 0)
  else if fn = "nonpositive" then (if x ≤ 0 then 1 else 0)
  else if fn = "floor" then ⌊x⌋
  else if fn = "ceil" then ⌈x⌉
  else if fn = "round" then roundEven x
  else if fn = "trunc" then (if 0 ≤ x then ⌊x⌋ else ⌈x⌉)
  else 0

theorem roundEven_residual (x : ℝ) : -(1/2 : ℝ) ≤ roundEven x - x ∧ roundEven x - x ≤ 1/2 := by
  have h0 := Int.floor_le x
  have h1 := Int.lt_floor_add_one x
  unfold roundEven
  split_ifs <;> constructor <;> linarith

theorem leaf_sound {fn : String} {l : Leaf} (h : leaf fn = some l) (x : ℝ) :
    (l.low : ℝ) ≤ sem fn x - l.slope * x ∧ sem fn x - l.slope * x ≤ l.high := by
  have f0 := Int.floor_le x
  have f1 := Int.lt_floor_add_one x
  have c0 := Int.le_ceil x
  have c1 := Int.ceil_lt_add_one x
  unfold leaf at h
  split at h <;> (try simp only [Option.some.injEq] at h) <;> (try subst h) <;> (try contradiction)
  all_goals simp only [sem, ite_true, ite_false, String.reduceEq]
  all_goals norm_num
  all_goals first
    | (split_ifs <;> constructor <;> linarith)
    | (have := roundEven_residual x; constructor <;> linarith)

/-- A change is bounded by the slope part plus the residual's range width, whatever phi' is. -/
theorem change_sound {fn : String} {l : Leaf} (h : leaf fn = some l) (x d : ℝ) :
    |sem fn (x + d) - sem fn x| ≤ |(l.slope : ℝ)| * |d| + (l.high - l.low) := by
  obtain ⟨a0, a1⟩ := leaf_sound h (x + d)
  obtain ⟨b0, b1⟩ := leaf_sound h x
  have split : sem fn (x + d) - sem fn x = l.slope * d
      + ((sem fn (x + d) - l.slope * (x + d)) - (sem fn x - l.slope * x)) := by ring
  rw [split]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul]
  gcongr
  rw [abs_le]
  constructor <;> linarith

/-- A value is bounded by the slope part plus the residual's largest magnitude. -/
theorem value_sound {fn : String} {l : Leaf} (h : leaf fn = some l) (x : ℝ) :
    |sem fn x| ≤ |(l.slope : ℝ)| * |x| + max |(l.low : ℝ)| |(l.high : ℝ)| := by
  obtain ⟨a0, a1⟩ := leaf_sound h x
  have split : sem fn x = l.slope * x + (sem fn x - l.slope * x) := by ring
  rw [split]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul]
  gcongr
  exact abs_le_max_abs_abs a0 a1

end TensorEngine.Core.Step
