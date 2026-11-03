/- p7c round C witnesses: a gated program (matrix reuse forward, transposed and forward again, the product
   nonlinearity f(a)·b; SwiGLU for f = SiLU), pseudo-Lipschitz of degree 1 and not Lipschitz, and the
   transpose-reusing `Aᵀ ReLU(A·1)` program, Lipschitz. -/
import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.VardimReal.Propagate

open Finset

noncomputable section

namespace TensorEngine.VardimReal

/-- `Ops.silu` is 2-Lipschitz (its derivative is at most 3/2). -/
theorem silu_lipschitz_two (x y : ℝ) : |Ops.silu x - Ops.silu y| ≤ 2 * |x - y| := by
  simp only [Ops.silu_real]
  refine (abs_sub_le_of_deriv (C := 3 / 2) (f := fun z => z * Real.sigmoid z)
    (f' := fun z => 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)))
    (fun z => (hasDerivAt_id' z).mul (Real.hasDerivAt_sigmoid z)) (fun z => ?_) x y).trans
    (mul_le_mul_of_nonneg_right (by norm_num) (abs_nonneg _))
  rw [show 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)) =
    Real.sigmoid z * (1 + z * (1 - Real.sigmoid z)) by ring]
  exact silu_deriv_abs_le z

/-- `x / 2 ≤ silu x` for `x ≥ 0`. -/
theorem half_le_silu {x : ℝ} (hx : 0 ≤ x) : x / 2 ≤ Ops.silu x := by
  have h : Real.exp (-x) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  show x / 2 ≤ x / (1 + Real.exp (-x))
  rw [div_le_div_iff₀ two_pos (by positivity)]
  nlinarith

/-- The gated nonlinearity with activation `f`: constant input `1` for the two up-projections, `f(h⁰) h¹` for the
    two down-projections, `f(h³) h³` for the last instruction. -/
def gluGate (f : ℝ → ℝ) : (k : ℕ) → (Fin k → ℝ) → ℝ
  | 0, _ => 1
  | 1, _ => 1
  | 2, u => f (u 0) * u 1
  | 3, u => f (u 0) * u 1
  | _ + 4, u => f (u 3) * u 3

/-- Class `false` is the model width, `true` the hidden width; matrices `W, V` (model → hidden), `U`
    (hidden → model). Program: `h⁰ = W 1`, `h¹ = V 1`, `h² = U (f(h⁰) ⊙ h¹)`, `h³ = Wᵀ (f(h⁰) ⊙ h¹)`,
    `h⁴ = W (f(h³) ⊙ h³)`. -/
def gluSpec (f : ℝ → ℝ) : Spec Bool where
  M := 3
  source := ![false, false, true]
  target := ![true, true, false]
  mat := fun k => if k = 1 then 1 else if k = 2 then 2 else 0
  tr := fun k => decide (k = 3)
  σ := fun _ => 1
  φ := fun k _ u => gluGate f k u
  ψ := fun _ _ _ => 0
  momentClass := fun _ => false

/-- The SwiGLU-type program: activation SiLU. -/
abbrev swigluSpec : Spec Bool := gluSpec Ops.silu

/-- SwiGLU wiring: the five instructions' input and output classes; the fourth is the first matrix transposed and
    the fifth reuses it forward, reading the transpose's output. -/
theorem swigluSpec_classes :
    (swigluSpec.inputClass 0, swigluSpec.inputClass 1, swigluSpec.inputClass 2, swigluSpec.inputClass 3,
      swigluSpec.inputClass 4) = (false, false, true, true, false) ∧
    (swigluSpec.outputClass 0, swigluSpec.outputClass 1, swigluSpec.outputClass 2,
      swigluSpec.outputClass 3, swigluSpec.outputClass 4) = (true, true, false, false, true) ∧
    swigluSpec.mat 3 = swigluSpec.mat 0 ∧ swigluSpec.tr 3 = true ∧
    swigluSpec.mat 4 = swigluSpec.mat 0 ∧ swigluSpec.tr 4 = false := by
  simp [Spec.inputClass, Spec.outputClass, swigluSpec, gluSpec]

/-- The SwiGLU program's bias terms are at most 1. -/
theorem swigluSpec_bias (k : ℕ) : |swigluSpec.σ k * swigluSpec.φ k 0 0| ≤ 1 := by
  match k with
  | 0 | 1 | 2 | 3 | _ + 4 => simp [gluSpec, gluGate]

/-- The product gate reading coordinates `a, b` is pseudo-Lipschitz with `L = 2`, degree 1. -/
private theorem gate_pl {f : ℝ → ℝ} (hb : ∀ x, |f x| ≤ |x|) (hl : ∀ x y, |f x - f y| ≤ 2 * |x - y|) {m : ℕ}
    (a b : Fin m) (u v : Fin m → ℝ) :
    |f (u a) * u b - f (v a) * v b| ≤ 2 * (1 + ‖u‖ + ‖v‖) * ‖u - v‖ := by
  have hu : |u a| ≤ ‖u‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u a
  have hv : |v b| ≤ ‖v‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm v b
  have ha : |u a - v a| ≤ ‖u - v‖ := norm_le_pi_norm (u - v) a
  have hb' : |u b - v b| ≤ ‖u - v‖ := norm_le_pi_norm (u - v) b
  have h : |f (u a) * u b - f (v a) * v b| ≤ |u a| * |u b - v b| + 2 * |v b| * |u a - v a| := by
    rw [show f (u a) * u b - f (v a) * v b = f (u a) * (u b - v b) + v b * (f (u a) - f (v a)) by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    nlinarith [mul_le_mul_of_nonneg_right (hb (u a)) (abs_nonneg (u b - v b)),
      mul_le_mul_of_nonneg_left (hl (u a) (v a)) (abs_nonneg (v b))]
  nlinarith [mul_le_mul hu hb' (abs_nonneg _) (norm_nonneg u), mul_le_mul hv ha (abs_nonneg _) (norm_nonneg v),
    norm_nonneg (u - v), norm_nonneg u, norm_nonneg v]

/-- For `|f x| ≤ |x|` and `f` 2-Lipschitz the gated program is pseudo-Lipschitz with `L = 2`, degree 1. -/
theorem gluSpec_pl {f : ℝ → ℝ} (hb : ∀ x, |f x| ≤ |x|) (hl : ∀ x y, |f x - f y| ≤ 2 * |x - y|) :
    PLProgram (gluSpec f) 5 2 1 := by
  refine ⟨by norm_num, fun _ _ _ _ _ => rfl, fun k _ u v => ?_⟩
  simp only [gluSpec, one_mul, pow_one]
  match k, u, v with
  | 0, _, _ | 1, _, _ =>
    simp only [gluGate, sub_self, abs_zero]
    positivity
  | 2, u, v | 3, u, v => exact gate_pl hb hl 0 1 u v
  | m + 4, u, v => exact gate_pl hb hl 3 3 u v

/-- For `t / 2 ≤ f t` (`t ≥ 0`) the gated program is not Lipschitz for any constant: at `h²`, `u = (t, 1)`,
    `v = (t, 0)` have gap `|f t| ≥ t / 2` at `ℓ¹` distance 1. -/
theorem gluSpec_not_lipschitz {f : ℝ → ℝ} (hf : ∀ t, 0 ≤ t → t / 2 ≤ f t) (L : ℝ) :
    ¬ LipschitzProgram (gluSpec f) 5 L := by
  intro P
  have h := P.lipschitz 2 (by norm_num) ![2 * L + 2, 1] ![2 * L + 2, 0]
  simp [gluSpec, gluGate, Fin.sum_univ_two] at h
  have := hf _ (show 0 ≤ 2 * L + 2 by linarith [P.L_nonneg])
  linarith [le_abs_self (f (2 * L + 2))]

/-- The SwiGLU program is pseudo-Lipschitz with `L = 2`, degree 1. -/
theorem swigluSpec_pl : PLProgram swigluSpec 5 2 1 := gluSpec_pl (fun x => (abs_silu_facts x).1) silu_lipschitz_two

/-- The SwiGLU program is not Lipschitz for any constant. -/
theorem swigluSpec_not_lipschitz (L : ℝ) : ¬ LipschitzProgram swigluSpec 5 L :=
  gluSpec_not_lipschitz (fun _ => half_le_silu) L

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

/-- The ReLU-Gram program is pseudo-Lipschitz of degree zero with `L = 1`. -/
theorem reluGramSpec_pl : PLProgram reluGramSpec 2 1 0 := by
  refine ⟨zero_le_one, reluGramSpec_lipschitz.momentFree, fun k _ u v => ?_⟩
  simp only [reluGramSpec, one_mul, pow_zero, mul_one]
  match k, u, v with
  | 0, _, _ => simp [reluGate]
  | m + 1, u, v => exact (abs_max_sub_max_le_abs (u 0) (v 0) 0).trans (norm_le_pi_norm (u - v) 0)

#print axioms swigluSpec_classes
#print axioms gluSpec_pl
#print axioms gluSpec_not_lipschitz
#print axioms swigluSpec_bias
#print axioms swigluSpec_pl
#print axioms swigluSpec_not_lipschitz
#print axioms reluGramSpec_bias
#print axioms reluGramSpec_lipschitz
#print axioms reluGramSpec_pl

end TensorEngine.VardimReal
