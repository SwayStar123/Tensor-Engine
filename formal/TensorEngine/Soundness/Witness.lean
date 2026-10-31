/- `Hyp` is satisfiable: φ = arctan, ℓ(y) = (y - 1)²/2 (squared loss with target 1), any nonzero input, any positive
   constants and either optimizer. -/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import TensorEngine.Soundness.Statement

open MeasureTheory

noncomputable section

namespace TensorEngine.Soundness

private lemma hasDerivAt_sqLoss (y : ℝ) : HasDerivAt (fun y : ℝ => (y - 1) ^ 2 / 2) (y - 1) y :=
  ((((hasDerivAt_id y).sub_const 1).pow 2).div_const 2).congr_deriv (by simp)

private lemma hasDerivAt_inv_sq (y : ℝ) :
    HasDerivAt (fun y : ℝ => 1 / (1 + y ^ 2)) (-(2 * y) / (1 + y ^ 2) ^ 2) y := by
  have hne : 1 + y ^ 2 ≠ 0 := by positivity
  have h := (((hasDerivAt_id y).pow 2).const_add 1).inv hne
  simp only [one_div]
  refine h.congr_deriv ?_
  simp

private lemma lipschitz_deriv_arctan : LipschitzWith 1 (deriv Real.arctan) := by
  rw [Real.deriv_arctan]
  refine lipschitzWith_of_nnnorm_deriv_le (fun y => (hasDerivAt_inv_sq y).differentiableAt) fun y => ?_
  have h1 : 2 * |y| ≤ 1 + y ^ 2 := by nlinarith [sq_nonneg (|y| - 1), sq_abs y]
  have h2 : 1 + y ^ 2 ≤ (1 + y ^ 2) ^ 2 := by nlinarith [sq_nonneg y]
  rw [(hasDerivAt_inv_sq y).deriv, ← NNReal.coe_le_coe, coe_nnnorm, Real.norm_eq_abs, NNReal.coe_one, abs_div,
    abs_neg, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < (1 + y ^ 2) ^ 2), div_le_one (by positivity)]
  rw [abs_two]
  linarith

private lemma lipschitz_arctan : LipschitzWith 1 Real.arctan := by
  refine lipschitzWith_of_nnnorm_deriv_le Real.differentiable_arctan fun y => ?_
  rw [Real.deriv_arctan, ← NNReal.coe_le_coe, coe_nnnorm, Real.norm_eq_abs, NNReal.coe_one, abs_of_pos (by positivity),
    div_le_one (by positivity)]
  nlinarith [sq_nonneg y]

/-- `Hyp` holds for φ = arctan and the squared loss with target 1. -/
theorem hyp_arctan {k d : ℕ} (hk : 1 ≤ k) (x : Fin d → ℝ) (hx : x ≠ 0) (c : Coord k → ℝ) (hc : ∀ i, 0 < c i)
    (ε₀ : ℝ) (hε : 0 < ε₀) (opt : Opt) :
    Hyp (⟨x, Real.arctan, fun y => (y - 1) ^ 2 / 2, opt, c, ε₀⟩ : Setup k d) where
  depth := hk
  input := hx
  mono := Real.arctan_strictMono
  odd := Real.arctan_neg
  smooth := Real.contDiff_arctan
  derivNull := by
    rw [show {y | deriv Real.arctan y = 0} = ∅ from Set.eq_empty_of_forall_notMem fun y hy => ?_]
    · exact measure_empty
    · simp only [Real.deriv_arctan, Set.mem_ofPred_eq, one_div, inv_eq_zero] at hy
      nlinarith [sq_nonneg y]
  lip := ⟨1, lipschitz_arctan⟩
  lipDeriv := ⟨1, lipschitz_deriv_arctan⟩
  loss := by
    show ContDiff ℝ 1 fun y : ℝ => (y - 1) ^ 2 / 2
    fun_prop
  loss0 := by
    show deriv (fun y : ℝ => (y - 1) ^ 2 / 2) 0 ≠ 0
    rw [(hasDerivAt_sqLoss 0).deriv]
    norm_num
  lossNull := by
    have : {y | deriv (fun y : ℝ => (y - 1) ^ 2 / 2) y = 0} = {1} := by
      ext y
      simp [sub_eq_zero]
    show volume {y | deriv (fun y : ℝ => (y - 1) ^ 2 / 2) y = 0} = 0
    rw [this]
    exact measure_singleton 1
  consts := hc
  eps := hε

end TensorEngine.Soundness
