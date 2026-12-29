/- Sufficient prefix diagnostics expressed solely in terms of actual
   sampled columns, their regressions, and the projected leverages. -/
import TensorEngine.Proofs.DyckTracking.EmpStop

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k r q s : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0} {x : Sample U K R k} {A H η : ℝ}

local notation "outC" => U.skeleton.outputClass k
local notation "γ" => gaussianReal 0 1

structure Control (x : Sample U K R k) (r : ℕ) (H : ℝ) : Prop extends Basis x where
  leverage : ∀ j, restrictP x j j ≤ H / √(width x.i outC)
  moment : ∑ j, sizeAt x j ^ r ≤ width x.i outC * H

def momentBound (A H : ℝ) (q r : ℕ) := A^r * gaussAbsMoment (q*r) * H

lemma Basis.dom_bound (hb : Basis x) (hA : 0 ≤ A) (q : ℕ) (j : Fin (width x.i outC)) (y : ℝ) :
    branchDom x A q j y ≤ A * (sizeAt x j * (1 + |y|))^q := by
  have hp := projU_diag_nonneg hb.opp_det (Fin.castLE (le_outerWidth _ _) j)
  have he : |sd x j| ≤ |sigma x| := by
    rw [sd, abs_mul, abs_of_nonneg (sqrt_nonneg _)]
    exact mul_le_of_le_one_right (abs_nonneg _) (sqrt_le_one.mpr (sub_le_self _ hp))
  have hs : |sigma x| ≤ sizeAt x j := le_add_of_nonneg_left (by positivity)
  have ht := mul_le_mul_of_nonneg_right (he.trans hs) (abs_nonneg y)
  unfold branchDom argument
  refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ q) hA
  have hn := Limits.norm_snoc_le (focus x j) (center x (focus x j) + sd x j * y)
  have hh := abs_add_le (center x (focus x j)) (sd x j * y)
  rw [abs_mul] at hh
  unfold append sizeAt at *
  linarith [abs_nonneg (sigma x)]

lemma Control.moment_bound (hc : Control x (q*r) H) (hA : 0 ≤ A) :
    ∑ j, ∫ y, branchDom x A q j y ^ r ∂γ ≤ width x.i outC * momentBound A H q r := by
  have hg := gauss_moment_nonneg (q*r)
  unfold momentBound
  rw [mul_left_comm]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hc.moment (by positivity))
  rw [mul_sum]
  refine sum_le_sum fun j _ => ?_
  have hi := (Limits.integrable_one_add_abs_pow (q*r) 1).const_mul (A^r * sizeAt x j ^ (q*r))
  refine (integral_mono_of_nonneg (ae_of_all _ fun _ => ?_) hi (ae_of_all _ fun y => ?_)).trans_eq ?_
  · unfold branchDom
    positivity
  · have hn : 0 ≤ branchDom x A q j y := by
      unfold branchDom
      positivity
    refine (pow_le_pow_left₀ hn (hc.toBasis.dom_bound hA q j y) r).trans_eq ?_
    rw [mul_pow, ← pow_mul, mul_pow, ← mul_assoc]
  · rw [integral_const_mul, gaussAbsMoment, mul_right_comm]

lemma Control.bias_bound (hc : Control x (q*(4*s+4)) H) (hA : 0 ≤ A) (hH : 0 ≤ H) :
    (width x.i outC : ℝ)⁻¹ *
      ∑ j, lipRaw (A * sizeAt x j ^ q) 0 0 1 (1/2) q * restrictP x j j ≤
      lipRaw A 0 0 1 (1/2) q * H * (H / √(width x.i outC)) := by
  let L := lipRaw A 0 0 1 (1/2) q
  have hL : 0 ≤ L := lipRaw_nonneg hA le_rfl le_rfl zero_le_one (by norm_num) _
  have hn := width_pos x.i outC
  rw [inv_mul_le_iff₀ hn, mul_assoc (lipRaw _ _ _ _ _ _), mul_left_comm (width x.i outC : ℝ),
    ← mul_assoc (width x.i outC : ℝ), ← mul_assoc (lipRaw _ _ _ _ _ _)]
  refine le_trans ?_ (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hc.moment hL)
    (div_nonneg hH (sqrt_nonneg _)))
  rw [mul_sum, sum_mul]
  refine sum_le_sum fun j _ => ?_
  have he : lipRaw (A * sizeAt x j ^ q) 0 0 1 (1/2) q = L * sizeAt x j ^ q := by
    unfold L lipRaw
    ring
  rw [he]
  have hj := sizeAt_one x j
  have hp : q ≤ q*(4*s+4) := Nat.le_mul_of_pos_right _ (by omega)
  exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hj hp) hL)
    (hc.leverage j) (projU_diag_nonneg hc.opp_det _) (by positivity)

end TensorEngine.DyckTracking.Empirical
