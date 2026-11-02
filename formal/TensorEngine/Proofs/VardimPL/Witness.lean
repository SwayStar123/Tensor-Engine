/- p7c round C witnesses: a SwiGLU-type program (matrix reuse, a transpose, the product nonlinearity
   SiLU(a)·b), pseudo-Lipschitz of degree 1, and the transpose-reusing `Aᵀ ReLU(A·1)` program, Lipschitz. -/
import TensorEngine.Proofs.VardimPL.Defs

open Finset

noncomputable section

namespace TensorEngine.VardimReal

/-- SiLU, `x σ(x) = x / (1 + e^{-x})`. -/
def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))

/-- `|silu x| ≤ |x|`. -/
theorem abs_silu_le (x : ℝ) : |silu x| ≤ |x| := by
  have hd : 1 ≤ 1 + Real.exp (-x) := le_add_of_nonneg_right (Real.exp_pos _).le
  rw [silu, abs_div, abs_of_pos (show 0 < 1 + Real.exp (-x) by positivity)]
  exact div_le_self (abs_nonneg x) hd

/-- SiLU is 2-Lipschitz. -/
theorem silu_lipschitz (x y : ℝ) : |silu x - silu y| ≤ 2 * |x - y| := by
  have hd : ∀ t : ℝ, 1 + Real.exp (-t) ≠ 0 := fun t => by positivity
  have hderiv : ∀ t : ℝ, HasDerivAt silu
      ((1 * (1 + Real.exp (-t)) - t * (Real.exp (-t) * -1)) / (1 + Real.exp (-t)) ^ 2) t :=
    fun t => (hasDerivAt_id t).div ((hasDerivAt_neg t).exp.const_add 1) (hd t)
  have hb : ∀ t : ℝ,
      ‖(1 * (1 + Real.exp (-t)) - t * (Real.exp (-t) * -1)) / (1 + Real.exp (-t)) ^ 2‖ ≤ 2 := by
    intro t
    have hE := Real.exp_pos (-t)
    have h1 := Real.add_one_le_exp t
    have h2 := Real.add_one_le_exp (-t)
    have hEE : Real.exp t * Real.exp (-t) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hxE : |t * Real.exp (-t)| ≤ (1 + Real.exp (-t)) ^ 2 := by
      rw [abs_le]
      constructor <;> nlinarith [mul_le_mul_of_nonneg_right h1 hE.le, mul_le_mul_of_nonneg_right h2 hE.le]
    rw [Real.norm_eq_abs, abs_div, abs_of_pos (show (0 : ℝ) < (1 + Real.exp (-t)) ^ 2 by positivity),
      div_le_iff₀ (by positivity)]
    calc |1 * (1 + Real.exp (-t)) - t * (Real.exp (-t) * -1)|
        ≤ |1 + Real.exp (-t)| + |t * Real.exp (-t)| := by
          rw [show 1 * (1 + Real.exp (-t)) - t * (Real.exp (-t) * -1) =
            (1 + Real.exp (-t)) + t * Real.exp (-t) by ring]
          exact abs_add_le _ _
      _ ≤ 2 * (1 + Real.exp (-t)) ^ 2 := by
          rw [abs_of_pos (by positivity)]
          nlinarith
  simpa only [Real.norm_eq_abs] using
    Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t (_ : t ∈ Set.univ) => (hderiv t).hasDerivWithinAt)
      (fun t (_ : t ∈ Set.univ) => hb t) (convex_univ : Convex ℝ (Set.univ : Set ℝ))
      (Set.mem_univ y) (Set.mem_univ x)

/-- The first two coordinates' gaps are part of the full `ℓ¹` gap. -/
theorem two_le_sum {m : ℕ} (u v : Fin (m + 2) → ℝ) :
    |u 0 - v 0| + |u 1 - v 1| ≤ ∑ j, |u j - v j| := by
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
  have := Finset.sum_nonneg fun (j : Fin m) (_ : j ∈ univ) => abs_nonneg (u j.succ.succ - v j.succ.succ)
  simp only [Fin.succ_zero_eq_one]
  linarith

/-- `|SiLU(a) b - SiLU(a') b'| ≤ 2 (1 + |a| + |b'|) (|a - a'| + |b - b'|)`. -/
theorem silu_mul_pl (a b a' b' : ℝ) :
    |silu a * b - silu a' * b'| ≤ 2 * (1 + |a| + |b'|) * (|a - a'| + |b - b'|) := by
  have hs := abs_silu_le a
  have hl := silu_lipschitz a a'
  have e : silu a * b - silu a' * b' = silu a * (b - b') + b' * (silu a - silu a') := by ring
  rw [e]
  calc |silu a * (b - b') + b' * (silu a - silu a')|
      ≤ |silu a| * |b - b'| + |b'| * |silu a - silu a'| := by
        rw [← abs_mul, ← abs_mul]
        exact abs_add_le _ _
    _ ≤ |a| * |b - b'| + |b'| * (2 * |a - a'|) := by gcongr
    _ ≤ 2 * (1 + |a| + |b'|) * (|a - a'| + |b - b'|) := by
        nlinarith [abs_nonneg a, abs_nonneg b', abs_nonneg (a - a'), abs_nonneg (b - b'),
          mul_nonneg (abs_nonneg a) (abs_nonneg (a - a')), mul_nonneg (abs_nonneg b') (abs_nonneg (b - b'))]

/-- The SwiGLU nonlinearity: constant input `1` for the two up-projections, `SiLU(h⁰) h¹` afterwards. -/
def swigluGate : (k : ℕ) → (Fin k → ℝ) → ℝ
  | 0, _ => 1
  | 1, _ => 1
  | _ + 2, u => silu (u 0) * u 1

/-- Class `false` is the model width, `true` the hidden width; matrices `W, V` (model → hidden), `U`
    (hidden → model). Program: `h⁰ = W 1`, `h¹ = V 1`, `h² = U (SiLU h⁰ ⊙ h¹)`, `h³ = Wᵀ (SiLU h⁰ ⊙ h¹)`. -/
def swigluSpec : Spec Bool where
  M := 3
  source := ![false, false, true]
  target := ![true, true, false]
  mat := fun k => if k = 1 then 1 else if k = 2 then 2 else 0
  tr := fun k => decide (k = 3)
  σ := fun _ => 1
  φ := fun k _ u => swigluGate k u
  ψ := fun _ _ _ => 0
  momentClass := fun _ => false

/-- SwiGLU wiring: the four instructions' input and output classes, and the fourth is the first matrix transposed. -/
theorem swigluSpec_classes :
    (swigluSpec.inputClass 0, swigluSpec.inputClass 1, swigluSpec.inputClass 2, swigluSpec.inputClass 3) =
      (false, false, true, true) ∧
    (swigluSpec.outputClass 0, swigluSpec.outputClass 1, swigluSpec.outputClass 2,
      swigluSpec.outputClass 3) = (true, true, false, false) ∧
    swigluSpec.mat 3 = swigluSpec.mat 0 ∧ swigluSpec.tr 3 = true := by
  simp [Spec.inputClass, Spec.outputClass, swigluSpec]

/-- The SwiGLU program's bias terms are at most 1. -/
theorem swigluSpec_bias (k : ℕ) : |swigluSpec.σ k * swigluSpec.φ k 0 0| ≤ 1 := by
  match k with
  | 0 => simp [swigluSpec, swigluGate]
  | 1 => simp [swigluSpec, swigluGate]
  | _ + 2 => simp [swigluSpec, swigluGate]

/-- The SwiGLU program is pseudo-Lipschitz with `L = 2`, degree 1. -/
theorem swigluSpec_pl : PLProgram swigluSpec 4 2 1 := by
  refine ⟨by norm_num, fun _ _ _ _ _ => rfl, fun k _ u v => ?_⟩
  simp only [swigluSpec, one_mul, pow_one]
  match k, u, v with
  | 0, _, _ => simp [swigluGate]
  | 1, _, _ =>
    simp only [swigluGate, sub_self, abs_zero]
    positivity
  | m + 2, u, v =>
    have hu : |u 0| ≤ ‖u‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u 0
    have hv : |v 1| ≤ ‖v‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm v 1
    have hs := two_le_sum u v
    calc |swigluGate (m + 2) u - swigluGate (m + 2) v|
        ≤ 2 * (1 + |u 0| + |v 1|) * (|u 0 - v 0| + |u 1 - v 1|) := silu_mul_pl _ _ _ _
      _ ≤ 2 * (1 + ‖u‖ + ‖v‖) * ∑ j, |u j - v j| := by
          gcongr

/-- The nonlinearity of `Aᵀ ReLU(A 1)`: constant `1`, then `ReLU` of the first vector. -/
def reluGate : (k : ℕ) → (Fin k → ℝ) → ℝ
  | 0, _ => 1
  | _ + 1, u => max (u 0) 0

/-- One class, one square matrix `A`: `h⁰ = A 1`, `h¹ = Aᵀ ReLU(h⁰)`. -/
def reluGramSpec : Spec Unit where
  M := 1
  source := fun _ => ()
  target := fun _ => ()
  mat := fun _ => 0
  tr := fun k => decide (k ≠ 0)
  σ := fun _ => 1
  φ := fun k _ u => reluGate k u
  ψ := fun _ _ _ => 0
  momentClass := fun _ => ()

/-- The ReLU-Gram program's bias terms are at most 1. -/
theorem reluGramSpec_bias (k : ℕ) : |reluGramSpec.σ k * reluGramSpec.φ k 0 0| ≤ 1 := by
  match k with
  | 0 => simp [reluGramSpec, reluGate]
  | _ + 1 => simp [reluGramSpec, reluGate]

/-- The ReLU-Gram program is 1-Lipschitz. -/
theorem reluGramSpec_lipschitz : LipschitzProgram reluGramSpec 2 1 := by
  refine ⟨zero_le_one, fun _ _ _ _ _ => rfl, fun k _ u v => ?_⟩
  simp only [reluGramSpec, one_mul]
  match k, u, v with
  | 0, _, _ => simp [reluGate]
  | m + 1, u, v =>
    rw [Fin.sum_univ_succ]
    have := Finset.sum_nonneg fun (j : Fin m) (_ : j ∈ univ) => abs_nonneg (u j.succ - v j.succ)
    have := abs_max_sub_max_le_abs (u 0) (v 0) 0
    simp only [reluGate]
    linarith

/-- The ReLU-Gram program is pseudo-Lipschitz of degree zero. -/
theorem reluGramSpec_pl : PLProgram reluGramSpec 2 1 0 :=
  ⟨zero_le_one, reluGramSpec_lipschitz.momentFree, fun k hk u v => by
    simpa only [pow_zero, mul_one] using reluGramSpec_lipschitz.lipschitz k hk u v⟩

#print axioms swigluSpec_classes
#print axioms swigluSpec_bias
#print axioms swigluSpec_pl
#print axioms reluGramSpec_bias
#print axioms reluGramSpec_lipschitz
#print axioms reluGramSpec_pl

end TensorEngine.VardimReal
