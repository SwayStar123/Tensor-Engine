/- Proofs of the generated claim statements of area Norm (`TensorEngine/Generated/Norm.lean`, generated
   from `tensor_engine/claims/norm.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Norm.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Sphere.Quadratic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Norm
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.ElementwiseBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem rms_norm_output_scaling_holds : rms_norm_output_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

theorem rms_norm_output_identity_holds : rms_norm_output_identity := by
  intro n eps g x heps
  rw [meanSquare_eq n (rmsnormGain _ _ _)]
  exact Sphere.quadratic_output x _ _ n eps g (meanSquare_nonneg n x) heps
    (meanSquare_eq n x).symm (rmsnormGain_apply _ _ _)

/-! ### Non-uniform gain -/

theorem rms_norm_output_nonuniform_scaling_holds : rms_norm_output_nonuniform_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

theorem rms_norm_output_nonuniform_identity_holds : rms_norm_output_nonuniform_identity := by
  intro n eps lo hi g x heps hms
  have hn : (n : ℝ) ≠ 0 := by
    rintro h
    have : n = 0 := by exact_mod_cast h
    subst this
    simp [meanSquare_eq] at hms
  have hnpos : 0 < (n : ℝ) := lt_of_le_of_ne (Nat.cast_nonneg n) (Ne.symm hn)
  have hSdef : ∑ j, x j ^ 2 = n * meanSquare n x := by
    rw [meanSquare_eq]; field_simp
  have hS : 0 < ∑ j, x j ^ 2 := by rw [hSdef]; positivity
  have hR : 0 < meanSquare n x + eps := by linarith
  have key : ∀ i, (rmsnormGain eps g x i) ^ 2 = g i ^ 2 * x i ^ 2 / (meanSquare n x + eps) := by
    intro i
    rw [rmsnormGain_apply]
    exact Sphere.quadratic_entry _ _ _ _ hms.le heps
  have hout : meanSquare n (rmsnormGain eps g x)
      = (∑ i, g i ^ 2 * x i ^ 2) / (n * (meanSquare n x + eps)) := by
    rw [meanSquare_eq, Finset.sum_congr rfl fun i _ => key i, ← Finset.sum_div]
    field_simp
  have hw : ∑ i, g i ^ 2 * (x i ^ 2 / ∑ j, x j ^ 2) = (∑ i, g i ^ 2 * x i ^ 2) / ∑ j, x j ^ 2 := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hw1 : ∑ i, x i ^ 2 / ∑ j, x j ^ 2 = 1 := by
    rw [← Finset.sum_div]; exact div_self hS.ne'
  have hmain : meanSquare n (rmsnormGain eps g x)
      = (∑ i, g i ^ 2 * (x i ^ 2 / ∑ j, x j ^ 2)) * (meanSquare n x / (meanSquare n x + eps)) := by
    rw [hout, hw, hSdef]
    have : meanSquare n x ≠ 0 := hms.ne'
    field_simp
  have hfrac : 0 ≤ meanSquare n x / (meanSquare n x + eps) := by positivity
  refine ⟨hmain, hw1, ?_, ?_⟩
  · intro hlo
    rw [hmain]
    refine mul_le_mul_of_nonneg_right ?_ hfrac
    calc lo = ∑ i, lo * (x i ^ 2 / ∑ j, x j ^ 2) := by rw [← Finset.mul_sum, hw1, mul_one]
      _ ≤ _ := Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_right (hlo i) (div_nonneg (sq_nonneg _) hS.le)
  · intro hhi
    rw [hmain]
    refine mul_le_mul_of_nonneg_right ?_ hfrac
    calc ∑ i, g i ^ 2 * (x i ^ 2 / ∑ j, x j ^ 2)
        ≤ ∑ i, hi * (x i ^ 2 / ∑ j, x j ^ 2) := Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_right (hhi i) (div_nonneg (sq_nonneg _) hS.le)
      _ = hi := by rw [← Finset.mul_sum, hw1, mul_one]

/-! ### RMSNorm backward -/

theorem rms_norm_backward_scaling_holds : rms_norm_backward_scaling := by
  intro N β γ ξ hN
  simp only [rpow_sq_eq hN]
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

theorem rms_norm_backward_identity_holds : rms_norm_backward_identity := by
  intro n eps u x hn heps hR
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have stat : ∑ i, x i ^ 2 = n * meanSquare n x := by
    rw [meanSquare_eq]
    field_simp
  obtain ⟨eq, up, iff', share, low, _⟩ :=
    Sphere.quadratic_backward u x _ _ n eps hnpos hnpos heps hR stat (rmsnormVjp_apply eps u x)
  exact ⟨by simpa only [sq (n : ℝ)] using eq, up, iff', share, low⟩

theorem rms_norm_backward_adjoint_identity_holds : rms_norm_backward_adjoint_identity := by
  intro n eps g dy x v hR
  have hms : ∀ y : Fin n → ℝ, meanSquare n y + eps = (n : ℝ)⁻¹ * ∑ j, y j ^ 2 + eps := fun y => by
    rw [meanSquare_eq, div_eq_inv_mul]
  have hR' : 0 < (n : ℝ)⁻¹ * ∑ j, x j ^ 2 + eps := by rwa [hms] at hR
  constructor
  · have key := Sphere.pairing_row (fun i => dy i * g i) x v (n : ℝ)⁻¹ eps hR'
    refine HasDerivAt.congr_deriv (key.congr_of_eventuallyEq ?_) ?_
    · refine Filter.Eventually.of_forall fun t => ?_
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [rmsnormGain_apply, hms]
      ring
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp only [rmsnormGainVjp, rmsnormVjp_apply, hms]
      ring
  · have key := Sphere.pairing_row dy x v (n : ℝ)⁻¹ eps hR'
    refine HasDerivAt.congr_deriv (key.congr_of_eventuallyEq ?_) ?_
    · refine Filter.Eventually.of_forall fun t => ?_
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [rmsnorm_apply, hms]
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp only [rmsnormVjp_apply, hms]
      ring

/-! ### Centred norm (LayerNorm) backward: the RMS backward of the centred gradient at the centred input -/

/-- The centred input sums to zero. -/
theorem centre_sum (n : ℕ) (x : Fin n → ℝ) : ∑ i, centre n x i = 0 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    simp only [centre_apply, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp
    ring

/-- Pairing with a zero-sum vector ignores centring. -/
theorem centre_dot_of_sum_zero (n : ℕ) (u z : Fin n → ℝ) (hz : ∑ j, z j = 0) :
    ∑ j, centre n u j * z j = ∑ j, u j * z j := by
  simp only [centre_apply, sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, hz, mul_zero, sub_zero]

/-- Centring is self-adjoint. -/
theorem centre_dot_comm (n : ℕ) (a b : Fin n → ℝ) : ∑ j, centre n a j * b j = ∑ j, a j * centre n b j := by
  simp only [centre_apply, sub_mul, mul_sub, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  ring

/-- Centring is linear along a line. -/
theorem centre_affine (n : ℕ) (x v : Fin n → ℝ) (t : ℝ) :
    centre n (fun j => x j + t * v j) = fun j => centre n x j + t * centre n v j := by
  funext i
  simp only [centre_apply, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- Centring annihilates constants. -/
theorem centre_const (n : ℕ) (a : ℝ) : centre n (fun _ => a) = fun _ => 0 := by
  funext i
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
  simp [centre_apply, hn]

/-- ∑ (centre u)² = ∑ u² - (∑ u)² / n. -/
theorem sum_sq_centre (n : ℕ) (u : Fin n → ℝ) : ∑ j, centre n u j ^ 2 = ∑ j, u j ^ 2 - (∑ j, u j) ^ 2 / n := by
  exact Sphere.centred_energy u

/-- `layernormVjp` is `rmsnormVjp` of the centred gradient at the centred input. -/
theorem layernormVjp_eq {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) :
    layernormVjp eps u x = rmsnormVjp eps (centre n u) (centre n x) := by
  funext i
  have hz := centre_sum n x
  rw [layernormVjp_apply, rmsnormVjp_apply, rmsnormVjp_apply, centre_dot_of_sum_zero n u _ hz]
  simp only [rmsnormVjp_apply, Finset.sum_sub_distrib, ← Finset.sum_div, ← Finset.sum_mul, hz, zero_mul,
    zero_div, sub_zero]
  rw [centre_apply n u]
  ring

theorem layer_norm_backward_scaling_holds : layer_norm_backward_scaling := by
  intro N β γ ξ hN
  simp only [rpow_sq_eq hN]
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

theorem layer_norm_backward_identity_holds : layer_norm_backward_identity := by
  intro n eps u x hn heps hR
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hz := centre_sum n x
  have hT : ∑ j, centre n u j * centre n x j = ∑ j, u j * centre n x j := centre_dot_of_sum_zero n u _ hz
  have stat : ∑ i, centre n x i ^ 2 = n * meanSquare n (centre n x) := by
    rw [meanSquare_eq]
    field_simp
  obtain ⟨eq, up, _, _, _, proj⟩ := Sphere.quadratic_backward (centre n u) (centre n x) _ _ n eps
    hnpos hnpos heps hR stat (rmsnormVjp_apply eps _ _)
  rw [← layernormVjp_eq] at eq up proj
  rw [hT] at eq proj
  refine ⟨by simpa only [sq (n : ℝ)] using eq, up.trans (div_le_div_of_nonneg_right ?_ hR.le),
    fun a => ?_, fun c hc => ?_⟩
  · rw [meanSquare_eq, meanSquare_eq, sum_sq_centre]
    exact div_le_div_of_nonneg_right (sub_le_self _ (by positivity)) hnpos.le
  · rw [layernormVjp_eq, centre_const]
    funext i
    simp [rmsnormVjp_apply]
  · apply le_trans _ proj
    rw [meanSquare_eq, sum_sq_centre, div_div, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right (by linarith only [hc]) (by positivity)

theorem layer_norm_backward_adjoint_identity_holds : layer_norm_backward_adjoint_identity := by
  intro n eps g dy x v _ hR
  obtain ⟨hg, h1⟩ := rms_norm_backward_adjoint_identity_holds n eps g dy (centre n x) (centre n v) hR
  constructor
  · refine (hg.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)).congr_deriv ?_
    · simp only [layernormGain, layernorm, centre_affine]
      rfl
    · show _ = ∑ j, centre n (rmsnormGainVjp eps g dy (centre n x)) j * v j
      rw [centre_dot_comm]
  · refine (h1.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)).congr_deriv ?_
    · simp only [layernorm, centre_affine]
    · show _ = ∑ j, centre n (rmsnormVjp eps dy (centre n x)) j * v j
      rw [centre_dot_comm]

/-! ### Unit-L2 norm -/

theorem l2_norm_output_scaling_holds : l2_norm_output_scaling := by
  intro N γ f hN
  simp only [rpow_sq_eq hN]
  rw [← Real.rpow_sub hN]
  congr 1; ring

/-- The unit-L2 norm's change under any step d of its input. With A, B the roots of S + eps before and after,
    A (y/B - x/A) = d + y (A - B)/B for y = x + d, and (A - B)² ≤ Σ d². -/
theorem l2_change_le (n : ℕ) (eps g : ℝ) (x d : Fin n → ℝ) (heps : 0 ≤ eps) :
    (sumSq n x + eps)
        * ∑ i, (l2normGain eps (fun _ => g) (fun j => x j + d j) i - l2normGain eps (fun _ => g) x i) ^ 2
      ≤ 4 * g ^ 2 * sumSq n d := by
  have hx := sumSq_nonneg n x
  have hy := sumSq_nonneg n fun j => x j + d j
  simp only [l2normGain_apply, sumSq_eq] at hx hy ⊢
  set S := ∑ j, x j ^ 2
  set S' := ∑ j, (x j + d j) ^ 2
  set A := Real.sqrt (S + eps)
  set B := Real.sqrt (S' + eps)
  have hA : A ^ 2 = S + eps := Real.sq_sqrt (by linarith)
  have hB : B ^ 2 = S' + eps := Real.sq_sqrt (by linarith)
  have hAB : (A - B) ^ 2 ≤ ∑ j, d j ^ 2 := by
    have hexp : ∑ j, d j ^ 2 = S + S' - 2 * ∑ j, x j * (x j + d j) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x fun j => x j + d j
    have hD : 0 ≤ ∑ j, d j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
    have hP : ∑ j, x j * (x j + d j) + eps ≤ A * B := by
      refine le_of_sq_le_sq ?_ (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      rw [mul_pow, hA, hB]
      nlinarith [mul_nonneg heps hD]
    nlinarith
  have hent : ∀ i, (S + eps) * ((x i + d i) / B * g - x i / A * g) ^ 2
      ≤ g ^ 2 * (2 * d i ^ 2 + 2 * (A - B) ^ 2 * ((x i + d i) ^ 2 / B ^ 2)) := by
    intro i
    have hzero : ∀ {T c : ℝ}, 0 ≤ T → c ^ 2 = T + eps → c = 0 → T = 0 := fun hT hc h0 => by
      rw [h0] at hc
      linarith
    have hAx : A * (x i / A) = x i := by
      rcases eq_or_ne A 0 with h0 | h0
      · have h := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (x j)).mp (hzero hx hA h0) i (Finset.mem_univ i)
        rw [pow_eq_zero_iff two_ne_zero] at h
        rw [h0, h, zero_mul]
      · field_simp
    have hBy : B * ((x i + d i) / B) = x i + d i := by
      rcases eq_or_ne B 0 with h0 | h0
      · have h := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (x j + d j)).mp (hzero hy hB h0) i
          (Finset.mem_univ i)
        rw [pow_eq_zero_iff two_ne_zero] at h
        rw [h0, h, zero_mul]
      · field_simp
    rw [← div_pow, ← hA]
    set u := (x i + d i) / B
    have e : A ^ 2 * (u * g - x i / A * g) ^ 2 = g ^ 2 * (d i + (A - B) * u) ^ 2 := by
      have : A * u - A * (x i / A) = d i + (A - B) * u := by linear_combination hBy - hAx
      rw [← this]
      ring
    rw [e]
    exact mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (d i - (A - B) * u)]) (sq_nonneg g)
  have hratio : S' / B ^ 2 ≤ 1 := div_le_one_of_le₀ (by rw [hB]; linarith) (sq_nonneg B)
  calc (S + eps) * ∑ i, ((x i + d i) / B * g - x i / A * g) ^ 2
      ≤ ∑ i, g ^ 2 * (2 * d i ^ 2 + 2 * (A - B) ^ 2 * ((x i + d i) ^ 2 / B ^ 2)) := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun i _ => hent i
    _ = g ^ 2 * (2 * ∑ j, d j ^ 2 + 2 * ((A - B) ^ 2 * (S' / B ^ 2))) := by
        rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_div, mul_assoc 2]
    _ ≤ g ^ 2 * (2 * ∑ j, d j ^ 2 + 2 * ∑ j, d j ^ 2) := by
        have := (mul_le_of_le_one_right (sq_nonneg (A - B)) hratio).trans hAB
        exact mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg g)
    _ = _ := by ring

theorem l2_norm_output_identity_holds : l2_norm_output_identity := by
  intro n eps g x heps
  have h := Sphere.quadratic_output x (l2normGain eps (fun _ => g) x) _ 1 eps g (sumSq_nonneg n x)
    heps (by rw [div_one, sumSq_eq]) (fun i => by rw [l2normGain_apply, sumSq_eq])
  simp only [div_one] at h
  exact ⟨h.1, h.2, by rw [meanSquare_eq, h.1], fun d => l2_change_le n eps g x d heps⟩

theorem l2_norm_backward_scaling_holds : l2_norm_backward_scaling := by
  intro N β γ f ξ hN
  simp only [rpow_sq_eq hN]
  rw [← Real.rpow_add hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

theorem l2_norm_backward_identity_holds : l2_norm_backward_identity := by
  intro n eps u x hn heps hR
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  obtain ⟨eq, up, iff', share, low, _⟩ := Sphere.quadratic_backward u x (l2normVjp eps u x)
    _ 1 eps hnpos zero_lt_one heps hR (by rw [one_mul, sumSq_eq])
    (fun i => by rw [l2normVjp_apply, sumSq_eq, one_mul])
  exact ⟨by simpa only [mul_one] using eq, up, iff', share, low⟩

theorem l2_norm_backward_adjoint_identity_holds : l2_norm_backward_adjoint_identity := by
  intro n eps g dy x v hR
  have hsq : ∀ y : Fin n → ℝ, sumSq n y + eps = 1 * ∑ j, y j ^ 2 + eps := fun y => by
    rw [sumSq_eq, one_mul]
  have hR' : 0 < 1 * ∑ j, x j ^ 2 + eps := by rwa [hsq] at hR
  constructor
  · have key := Sphere.pairing_row (fun i => dy i * g i) x v 1 eps hR'
    refine HasDerivAt.congr_deriv (key.congr_of_eventuallyEq ?_) ?_
    · refine Filter.Eventually.of_forall fun t => ?_
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [l2normGain_apply, one_mul]
      ring
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp only [l2normGainVjp, l2normVjp_apply, one_mul]
  · have key := Sphere.pairing_row dy x v 1 eps hR'
    refine HasDerivAt.congr_deriv (key.congr_of_eventuallyEq ?_) ?_
    · refine Filter.Eventually.of_forall fun t => ?_
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [l2norm_apply, one_mul]
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp only [l2normVjp_apply, one_mul]

/-! ### Normalised residual (nGPT) -/

theorem normalized_residual_forward_scaling_holds : normalized_residual_forward_scaling := by
  intro N hN
  simp

theorem normalized_residual_forward_identity_holds : normalized_residual_forward_identity := by
  intro n eps factor step x br heps
  refine ⟨fun i => by simp only [normResidualMix]; ring, ?_⟩
  set h := normResidualMix factor step x br with hh
  have unit : rmsnormGain eps (fun _ => 1) h = rmsnorm eps h := by
    funext i
    rw [rmsnormGain_apply, rmsnorm_apply, mul_one]
  rw [normResidual, ← hh]
  simpa only [unit, one_pow, one_mul] using rms_norm_output_identity_holds n eps 1 h heps

lemma normResidual_hasDerivAt {n : ℕ} (eps : ℝ) (dy h w : Fin n → ℝ) (hR : 0 < meanSquare n h + eps)
    (F : ℝ → Fin n → ℝ) (hF : ∀ t, F t = fun j => h j + t * w j) :
    HasDerivAt (fun t : ℝ => ∑ i, dy i * rmsnorm eps (F t) i) (∑ j, rmsnormVjp eps dy h j * w j) 0 := by
  have h2 := (rms_norm_backward_adjoint_identity_holds n eps (fun _ => 1) dy h w hR).2
  have hfun : (fun t : ℝ => ∑ i, dy i * rmsnorm eps (F t) i)
      = fun t : ℝ => ∑ i, dy i * rmsnorm eps (fun j => h j + t * w j) i := by
    funext t; rw [hF]
  rw [hfun]
  exact h2

theorem normalized_residual_backward_scaling_holds : normalized_residual_backward_scaling := by
  intro N γ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem normalized_residual_backward_identity_holds : normalized_residual_backward_identity := by
  intro n eps factor hi step x br dy vx vb vs hR
  set h := normResidualMix factor step x br with hh
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have key := normResidual_hasDerivAt eps dy h (fun j => (1 - factor * step j) * vx j) hR
      (fun t => normResidualMix factor step (fun j => x j + t * vx j) br) fun t => by
        funext j; simp only [normResidualMix, hh]; ring
    refine key.congr_deriv (Finset.sum_congr rfl fun i _ => by simp only [normResidualVjpX]; ring)
  · have key := normResidual_hasDerivAt eps dy h (fun j => (factor * step j) * vb j) hR
      (fun t => normResidualMix factor step x (fun j => br j + t * vb j)) fun t => by
        funext j; simp only [normResidualMix, hh]; ring
    refine key.congr_deriv (Finset.sum_congr rfl fun i _ => by simp only [normResidualVjpBranch]; ring)
  · have key := normResidual_hasDerivAt eps dy h (fun j => (factor * (br j - x j)) * vs j) hR
      (fun t => normResidualMix factor (fun j => step j + t * vs j) x br) fun t => by
        funext j; simp only [normResidualMix, hh]; ring
    refine key.congr_deriv (Finset.sum_congr rfl fun i _ => by simp only [normResidualVjpStep]; ring)
  · exact meanSquare_mul_right (fun i => rmsnormVjp eps dy h i) (fun i => factor * step i)
  · intro hbound
    exact (meanSquare_mul_bounds (-1) hi (fun i => rmsnormVjp eps dy h i) (fun i => factor * step i)).2 hbound

end TensorEngine
