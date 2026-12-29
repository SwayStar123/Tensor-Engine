/- A covariance comparison need not match or differentiate any pair of
   whitening factors. Test the covariance increment against two precision vectors. -/
import TensorEngine.Proofs.DyckTracking.PopGaussian
import TensorEngine.Proofs.Gaussian.CameronMartin

open Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback

variable {k : ℕ} {ι : Type} {W V : ι → Row k ≃L[ℝ] Row k} {A : ℝ} {δ : ι → ℝ}

def transposeAct (T : Row k ≃L[ℝ] Row k) (v : Row k) : Row k :=
  fun i => v ⬝ᵥ T (Pi.single i 1)

/-- The covariance of two linear tests on the completed Gaussian hats. -/
def covForm (T : Row k ≃L[ℝ] Row k) (v x : Row k) : ℝ :=
  transposeAct T v ⬝ᵥ transposeAct T x

def precision (T : Row k ≃L[ℝ] Row k) (v x : Row k) : ℝ := T.symm v ⬝ᵥ T.symm x

def precVec (T : Row k ≃L[ℝ] Row k) (v : Row k) : Row k := transposeAct T.symm (T.symm v)

lemma transpose_dot (T : Row k ≃L[ℝ] Row k) (v x : Row k) :
    transposeAct T v ⬝ᵥ x = v ⬝ᵥ T x := by
  conv_rhs => rw [pi_eq_sum_univ' x]
  rw [map_sum, dotProduct_sum]
  exact sum_congr rfl fun i _ => by
    rw [map_smul, dotProduct_smul, smul_eq_mul, mul_comm]
    rfl

lemma prec_dot (T : Row k ≃L[ℝ] Row k) (v x : Row k) :
    precVec T v ⬝ᵥ x = precision T v x := transpose_dot _ _ _

private lemma covariance_inverse (T : Row k ≃L[ℝ] Row k) (v x : Row k) :
    covForm T (precVec T v) x = x ⬝ᵥ v := by
  have he : transposeAct T (precVec T v) = T.symm v := by
    ext j
    rw [transposeAct, prec_dot, precision, ContinuousLinearEquiv.symm_apply_apply, dotProduct_single, mul_one]
  rw [covForm, he, dotProduct_comm, transpose_dot, ContinuousLinearEquiv.apply_symm_apply]

private lemma dot_le (v x : Row k) : |v ⬝ᵥ x| ≤ k * ‖v‖ * ‖x‖ :=
  CameronMartin.abs_dot_le ((sum_le_sum
    (fun j (_ : j ∈ univ) => (show |v j| ≤ ‖v‖ from norm_le_pi_norm v j))).trans_eq (by simp)) x

lemma Envelope.prec_bound (hw : Envelope W A) (i : ι) (v x : Row k) :
    |precision (W i) v x| ≤ (k * A * A) * ‖v‖ * ‖x‖ := by
  refine (dot_le _ _).trans ((mul_le_mul (mul_le_mul_of_nonneg_left (hw.inv i v) (Nat.cast_nonneg _))
    (hw.inv i x) (norm_nonneg _) (mul_nonneg (Nat.cast_nonneg _) (mul_nonneg hw.pos.le (norm_nonneg _)))).trans_eq ?_)
  ring

lemma Envelope.prec_norm (hw : Envelope W A) (i : ι) (v : Row k) :
    ‖precVec (W i) v‖ ≤ (k * A * A) * ‖v‖ := by
  have hA := hw.pos
  refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun j => ?_
  have he := hw.prec_bound i v (Pi.single j 1)
  rwa [← prec_dot, dotProduct_single, mul_one, Pi.norm_single, norm_one, mul_one, ← Real.norm_eq_abs] at he

/-- Operator-norm control of the covariance increment in bilinear form. -/
def CovClose (W V : ι → Row k ≃L[ℝ] Row k) (δ : ι → ℝ) : Prop :=
  ∀ i v x, |covForm (V i) v x - covForm (W i) v x| ≤ δ i * ‖v‖ * ‖x‖

lemma CovClose.precision_le (hc : CovClose W V δ) (hw : Envelope W A) (hv : Envelope V A)
    (i : ι) (hi : 0 ≤ δ i) (v x : Row k) :
    |precision (V i) v x - precision (W i) v x| ≤ δ i * (k * A * A)^2 * ‖v‖ * ‖x‖ := by
  have hA := hw.pos
  have he := hc i (precVec (V i) v) (precVec (W i) x)
  rw [covariance_inverse, prec_dot, precision, dotProduct_comm,
    covForm, dotProduct_comm (transposeAct (W i) _), ← covForm,
    covariance_inverse, prec_dot, abs_sub_comm] at he
  refine he.trans ((mul_le_mul (mul_le_mul_of_nonneg_left (hv.prec_norm i v) hi)
    (hw.prec_norm i x) (norm_nonneg _) (by positivity)).trans_eq ?_)
  ring

end TensorEngine.DyckTracking.AllRoots
