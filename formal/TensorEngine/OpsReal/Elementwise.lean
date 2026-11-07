/- Area Elementwise's executable ops (`TensorEngine/Ops/Elementwise.lean`) over ℝ: bridge lemmas from their
   definitions to Mathlib's functions (`Real.sigmoid`, `Real.tanh`, `Finset` sums), used by
   `TensorEngine/Proofs/Elementwise.lean`. -/
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import TensorEngine.Ops.Elementwise
import TensorEngine.OpsReal

open Finset

namespace TensorEngine.Ops

/-! ### Activations -/

@[simp] theorem relu_real (x : ℝ) : relu x = max x 0 := rfl

@[simp] theorem tanhAct_real (x : ℝ) : tanhAct x = Real.tanh x := rfl

theorem sigmoid_real (x : ℝ) : sigmoid x = Real.sigmoid x := by
  simp [sigmoid, Real.sigmoid_def, div_eq_mul_inv]

theorem silu_real (x : ℝ) : silu x = x * Real.sigmoid x := by
  simp [silu, Real.sigmoid_def, div_eq_mul_inv]

@[simp] theorem hardSigmoid_real (x : ℝ) :
    hardSigmoid x = min (max (x / 6 + 1 / 2) 0) 1 := rfl

theorem reluVjp_real (dy x : ℝ) : reluVjp dy x = if 0 < x then dy else 0 := rfl

@[simp] theorem relu6_real (x : ℝ) : relu6 x = min (max x 0) 6 := rfl

theorem relu6Vjp_real (dy x : ℝ) : relu6Vjp dy x = if 0 < x ∧ x < 6 then dy else 0 := rfl

theorem hardSigmoidVjp_real (dy x : ℝ) :
    hardSigmoidVjp dy x = if -3 < x ∧ x < 3 then dy * (11184811 / 67108864) else 0 := by
  simp [hardSigmoidVjp]

@[simp] theorem hardswish_real (x : ℝ) : hardswish x = x * min (max (x + 3) 0) 6 / 6 := by
  simp [hardswish]

/-- ATen's hardswish formula is x `hardSigmoid` x. -/
theorem hardswish_eq (x : ℝ) : hardswish x = x * hardSigmoid x := by
  rw [hardswish_real, hardSigmoid_real, mul_div_assoc]
  congr 1
  simp only [min_def, max_def]
  split_ifs <;> linarith

theorem hardswishVjp_real (dy x : ℝ) :
    hardswishVjp dy x = if x ≤ -3 then 0 else if x < 3 then dy * (x / 3 + 1 / 2) else dy := by
  simp [hardswishVjp]

theorem sinVjp_real (dy x : ℝ) : sinVjp dy x = dy * Real.cos x := rfl

theorem tanhVjp_real (dy x : ℝ) : tanhVjp dy x = dy * (1 - Real.tanh x * Real.tanh x) := rfl

theorem sigmoidVjp_real (dy x : ℝ) :
    sigmoidVjp dy x = dy * (1 - Real.sigmoid x) * Real.sigmoid x := by
  simp [sigmoidVjp, sigmoid_real]

theorem siluVjp_real (dy x : ℝ) :
    siluVjp dy x = dy * Real.sigmoid x * (1 + x * (1 - Real.sigmoid x)) := by
  simp [siluVjp, sigmoid_real]

/-! ### Residual stack, lerp, copies and broadcast sums -/

private lemma foldl_residual (factor : ℝ) {L : ℕ} (b : Fin L → ℝ) (l : List (Fin L)) (h : ℝ) :
    l.foldl (fun h j => residualAdd h (b j) factor) h = h + (l.map fun j => b j * factor).sum := by
  induction l generalizing h with
  | nil => simp
  | cons j l ih =>
    rw [List.foldl_cons, ih]
    simp [residualAdd, add_assoc, mul_comm]

/-- The L-block residual stack is the start plus the factor times the sum of the branches. -/
theorem residualStack_eq {L : ℕ} (factor x0 : ℝ) (b : Fin L → ℝ) :
    residualStack factor x0 b = x0 + ∑ l, b l * factor := by
  rw [residualStack, foldl_residual, Fin.sum_univ_def]

/-- ATen's two-branch `lerp` is the linear interpolation, whichever branch is taken. -/
theorem lerpMix_real (a b w : ℝ) : lerpMix a b w = a + w * (b - a) := by
  unfold lerpMix
  split_ifs
  · rfl
  · ring

@[simp] theorem biasVjpB_eq {K n : ℕ} (dy : Fin K → Fin n → ℝ) (j : Fin n) :
    biasVjpB dy j = ∑ c, dy c j := sumFin_eq_sum K _

@[simp] theorem expandVjp_eq {n K : ℕ} (dy : Fin n → Fin K → ℝ) (j : Fin n) :
    expandVjp dy j = ∑ c, dy j c := sumFin_eq_sum K _

@[simp] theorem gainVjpW_eq {K n : ℕ} (dy x : Fin K → Fin n → ℝ) (j : Fin n) :
    gainVjpW dy x j = ∑ c, dy c j * x c j := sumFin_eq_sum K _

theorem concat2_left {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) (i : Fin m) :
    concat2 a b (Fin.castAdd n i) = a i := by
  simp [concat2]

theorem concat2_right {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) (i : Fin n) :
    concat2 a b (Fin.natAdd m i) = b i := by
  simp [concat2]

end TensorEngine.Ops
