/- `Hyp` is satisfiable, by an odd and by a one-signed activation: φ = arctan or softplus, ℓ(y) = (y - 1)²/2
   (squared loss with target 1), any nonzero input, any positive constants and either optimizer. -/
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import TensorEngine.Soundness.Statement

open MeasureTheory

noncomputable section

namespace TensorEngine.Soundness

private lemma hasDerivAt_sqLoss (y : ℝ) : HasDerivAt (fun y : ℝ => (y - 1) ^ 2 / 2) (y - 1) y :=
  ((((hasDerivAt_id y).sub_const 1).pow 2).div_const 2).congr_deriv (by simp)

private lemma sqLoss_contDiff : ContDiff ℝ 1 fun y : ℝ => (y - 1) ^ 2 / 2 := by
  fun_prop

private lemma sqLoss_deriv_zero : deriv (fun y : ℝ => (y - 1) ^ 2 / 2) 0 ≠ 0 := by
  rw [(hasDerivAt_sqLoss 0).deriv]
  norm_num

private lemma sqLoss_null : volume {y | deriv (fun y : ℝ => (y - 1) ^ 2 / 2) y = 0} = 0 := by
  have : {y | deriv (fun y : ℝ => (y - 1) ^ 2 / 2) y = 0} = {1} := by
    ext y
    simp [sub_eq_zero]
  rw [this]
  exact measure_singleton 1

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
  oddOrOneSigned := .inl Real.arctan_neg
  smooth := Real.contDiff_arctan
  derivNull := by
    rw [show {y | deriv Real.arctan y = 0} = ∅ from Set.eq_empty_of_forall_notMem fun y hy => ?_]
    · exact measure_empty
    · simp only [Real.deriv_arctan, Set.mem_ofPred_eq, one_div, inv_eq_zero] at hy
      nlinarith [sq_nonneg y]
  lip := ⟨1, lipschitz_arctan⟩
  lipDeriv := ⟨1, lipschitz_deriv_arctan⟩
  loss := sqLoss_contDiff
  loss0 := sqLoss_deriv_zero
  lossNull := sqLoss_null
  consts := hc
  eps := hε

/-! ### φ = softplus: one-signed (≥ 0), not odd -/

local notation "softplus" => fun y : ℝ => Real.log (1 + Real.exp y)

private lemma deriv_softplus : deriv softplus = Real.sigmoid := by
  funext y
  refine (((Real.hasDerivAt_exp y).const_add 1).log (by positivity)).deriv.trans ?_
  rw [Real.sigmoid_def, Real.exp_neg]
  field_simp
  ring

private lemma lipschitz_softplus : LipschitzWith 1 softplus := by
  refine lipschitzWith_of_nnnorm_deriv_le
    (fun y => ((Real.hasDerivAt_exp y).const_add 1).log (by positivity) |>.differentiableAt) fun y => ?_
  rw [deriv_softplus, ← NNReal.coe_le_coe, coe_nnnorm, Real.norm_eq_abs, NNReal.coe_one,
    abs_of_pos (Real.sigmoid_pos y)]
  exact Real.sigmoid_le_one y

private lemma lipschitz_sigmoid : LipschitzWith 1 Real.sigmoid := by
  refine lipschitzWith_of_nnnorm_deriv_le differentiable_sigmoid fun y => ?_
  simp only [Real.deriv_sigmoid, ← NNReal.coe_le_coe, coe_nnnorm, Real.norm_eq_abs, NNReal.coe_one]
  have h0 := Real.sigmoid_pos y
  have h1 := Real.sigmoid_lt_one y
  rw [abs_of_pos (by nlinarith)]
  nlinarith

/-- `Hyp` holds for φ = softplus and the squared loss with target 1. -/
theorem hyp_softplus {k d : ℕ} (hk : 1 ≤ k) (x : Fin d → ℝ) (hx : x ≠ 0) (c : Coord k → ℝ) (hc : ∀ i, 0 < c i)
    (ε₀ : ℝ) (hε : 0 < ε₀) (opt : Opt) :
    Hyp (⟨x, fun y => Real.log (1 + Real.exp y), fun y => (y - 1) ^ 2 / 2, opt, c, ε₀⟩ : Setup k d) where
  depth := hk
  input := hx
  mono := strictMono_of_deriv_pos fun y => by
    rw [deriv_softplus]
    exact Real.sigmoid_pos y
  oddOrOneSigned := .inr <| .inl fun y => Real.log_nonneg (by linarith [Real.exp_pos y])
  smooth := (contDiff_const.add Real.contDiff_exp).log fun y => (by positivity : (0 : ℝ) < 1 + Real.exp y).ne'
  derivNull := by
    show volume {y | deriv softplus y = 0} = 0
    rw [deriv_softplus, show {y | Real.sigmoid y = 0} = ∅ from
      Set.eq_empty_of_forall_notMem fun y hy => (Real.sigmoid_pos y).ne' hy]
    exact measure_empty
  lip := ⟨1, lipschitz_softplus⟩
  lipDeriv := ⟨1, by
    show LipschitzWith 1 (deriv softplus)
    rw [deriv_softplus]
    exact lipschitz_sigmoid⟩
  loss := sqLoss_contDiff
  loss0 := sqLoss_deriv_zero
  lossNull := sqLoss_null
  consts := hc
  eps := hε

end TensorEngine.Soundness
