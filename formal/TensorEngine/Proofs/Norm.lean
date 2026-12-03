/- Proofs of the generated claim statements of area Norm (`TensorEngine/Generated/Norm.lean`, generated
   from `tensor_engine/claims/norm.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Norm.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Norm
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.NormFloorBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem rms_norm_output_scaling_holds : rms_norm_output_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

theorem rms_norm_output_identity_holds : rms_norm_output_identity := by
  intro n eps g x heps
  have hms := meanSquare_nonneg n x
  have hpos : 0 ≤ meanSquare n x + eps := by linarith
  have hR : Real.sqrt (meanSquare n x + eps) ^ 2 = meanSquare n x + eps := Real.sq_sqrt hpos
  have hout : meanSquare n (rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (meanSquare n x / (meanSquare n x + eps)) := by
    have key : ∀ i, (rmsnormGain eps (fun _ => g) x i) ^ 2
        = g ^ 2 / (meanSquare n x + eps) * x i ^ 2 := by
      intro i
      rw [rmsnormGain_apply, mul_pow, div_pow, hR]
      ring
    rw [meanSquare_eq n (rmsnormGain eps (fun _ => g) x), Finset.sum_congr rfl fun i _ => key i,
      ← Finset.mul_sum, mul_div_assoc, ← meanSquare_eq]
    ring
  refine ⟨hout, ?_⟩
  rw [hout]
  exact mul_le_of_le_one_right (sq_nonneg g) (div_le_one_of_le₀ (by linarith) hpos)

/-! ### Backward of the norms: squared size of `u / r - x (u . x) / (c r^3)` -/

/-- Expansion of `Σ (a u_i - b x_i)²`. -/
private lemma sum_sq_comb {n : ℕ} (u x : Fin n → ℝ) (a b : ℝ) :
    ∑ i, (a * u i - b * x i) ^ 2
      = a ^ 2 * ∑ i, u i ^ 2 - 2 * a * b * ∑ i, u i * x i + b ^ 2 * ∑ i, x i ^ 2 := by
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The common algebra of both norms' backward maps: `Σ (u_i / r - x_i T / (c r³))²`, T = Σ u x. -/
private lemma vjp_sq_sum {n : ℕ} (u x : Fin n → ℝ) (r c : ℝ) (hr : 0 < r) (hc : c ≠ 0) :
    ∑ i, (u i / r - x i * (∑ j, u j * x j) / (c * r ^ 3)) ^ 2
      = (∑ i, u i ^ 2) / r ^ 2
        - (∑ j, u j * x j) ^ 2 * (2 - (∑ i, x i ^ 2) / (c * r ^ 2)) / (c * (r ^ 2) ^ 2) := by
  have h1 : ∀ i, u i / r - x i * (∑ j, u j * x j) / (c * r ^ 3)
      = (1 / r) * u i - ((∑ j, u j * x j) / (c * r ^ 3)) * x i := by
    intro i; ring
  simp_rw [h1]
  rw [sum_sq_comb]
  have hr' : r ≠ 0 := hr.ne'
  field_simp
  ring

/-- Directional derivative of `t ↦ Σ u_i (x_i + t v_i) / sqrt(a Σ (x_j + t v_j)² + eps)` at 0, the common
    form of both norms' forward maps paired with a fixed gradient `u`. -/
private lemma hasDerivAt_norm_pairing {n : ℕ} (u x v : Fin n → ℝ) (a eps : ℝ)
    (hR : 0 < a * ∑ j, x j ^ 2 + eps) :
    HasDerivAt
      (fun t : ℝ => ∑ i, u i * ((x i + t * v i) / Real.sqrt (a * ∑ j, (x j + t * v j) ^ 2 + eps)))
      (∑ j, (u j / Real.sqrt (a * ∑ i, x i ^ 2 + eps)
        - x j * (a * ∑ i, u i * x i) / Real.sqrt (a * ∑ i, x i ^ 2 + eps) ^ 3) * v j) 0 := by
  set R := a * ∑ j, x j ^ 2 + eps with hRdef
  set r := Real.sqrt R with hrdef
  have hr : 0 < r := Real.sqrt_pos.mpr hR
  have hr2 : r ^ 2 = R := Real.sq_sqrt hR.le
  -- derivative of the radicand
  have hterm : ∀ j, HasDerivAt (fun t : ℝ => (x j + t * v j) ^ 2) (2 * x j * v j) 0 := by
    intro j
    have h : HasDerivAt (fun t : ℝ => x j + t * v j) (v j) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v j)).const_add (x j)
    simpa [mul_assoc] using h.fun_pow 2
  have hq : HasDerivAt (fun t : ℝ => a * ∑ j, (x j + t * v j) ^ 2 + eps)
      (a * ∑ j, 2 * x j * v j) 0 := by
    have hs := HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hterm j
    simpa using (hs.const_mul a).add_const eps
  have hq0 : (a * ∑ j, (x j + (0 : ℝ) * v j) ^ 2 + eps) = R := by simp [hRdef]
  have hsq : HasDerivAt (fun t : ℝ => Real.sqrt (a * ∑ j, (x j + t * v j) ^ 2 + eps))
      ((a * ∑ j, 2 * x j * v j) / (2 * r)) 0 := by
    have := hq.sqrt (by rw [hq0]; exact hR.ne')
    simpa [hq0, hrdef] using this
  have hnum : ∀ i, HasDerivAt (fun t : ℝ => x i + t * v i) (v i) 0 := by
    intro i
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v i)).const_add (x i)
  have hdiv : ∀ i, HasDerivAt
      (fun t : ℝ => u i * ((x i + t * v i) / Real.sqrt (a * ∑ j, (x j + t * v j) ^ 2 + eps)))
      (u i * ((v i * r - x i * ((a * ∑ j, 2 * x j * v j) / (2 * r))) / r ^ 2)) 0 := by
    intro i
    have := ((hnum i).div hsq (by simpa [hq0, hrdef] using hr.ne')).const_mul (u i)
    simpa [hq0, hrdef] using this
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hdiv i
  refine hsum.congr_deriv ?_
  -- the derivative values agree
  have hSxv : ∑ j, 2 * x j * v j = 2 * ∑ j, x j * v j := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
  have hL : ∀ i, u i * ((v i * r - x i * ((a * ∑ j, 2 * x j * v j) / (2 * r))) / r ^ 2)
      = u i * v i / r - (u i * x i) * (a * (∑ j, x j * v j) / r ^ 3) := by
    intro i
    rw [hSxv]
    field_simp
  have hR' : ∀ j, (u j / r - x j * (a * ∑ i, u i * x i) / r ^ 3) * v j
      = u j * v j / r - (x j * v j) * (a * (∑ i, u i * x i) / r ^ 3) := by
    intro j; ring
  simp_rw [hL, hR']
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
  ring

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
  have hR2 : Real.sqrt (meanSquare n x + eps) ^ 2 = meanSquare n x + eps := Real.sq_sqrt hR.le
  have key : ∀ i, (rmsnormGain eps g x i) ^ 2 = g i ^ 2 * x i ^ 2 / (meanSquare n x + eps) := by
    intro i
    rw [rmsnormGain_apply, mul_pow, div_pow, hR2]
    ring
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
  have hms := meanSquare_nonneg n x
  set R := meanSquare n x + eps with hRdef
  set r := Real.sqrt R with hrdef
  have hr : 0 < r := Real.sqrt_pos.mpr hR
  have hr2 : r ^ 2 = R := Real.sq_sqrt hR.le
  have hSx : ∑ j, x j ^ 2 = n * meanSquare n x := by
    rw [meanSquare_eq]; field_simp
  have hvs : ∑ i, (rmsnormVjp eps u x i) ^ 2
      = ∑ i, (u i / r - x i * (∑ j, u j * x j) / ((n : ℝ) * r ^ 3)) ^ 2 :=
    Finset.sum_congr rfl fun i _ => by rw [rmsnormVjp_apply]
  have hsum := vjp_sq_sum u x r n hr hnpos.ne'
  have hfrac : meanSquare n x / R ≤ 1 := div_le_one_of_le₀ (by linarith) hR.le
  have heq : meanSquare n (rmsnormVjp eps u x)
      = meanSquare n u / R
        - (∑ j, u j * x j) ^ 2 * (2 - meanSquare n x / R) / ((n : ℝ) ^ 2 * R ^ 2) := by
    rw [meanSquare_eq n (rmsnormVjp eps u x), hvs, hsum, hr2, hSx, meanSquare_eq n u]
    have hRne : R ≠ 0 := hR.ne'
    field_simp
  have hE : 0 ≤ (∑ j, u j * x j) ^ 2 * (2 - meanSquare n x / R) / ((n : ℝ) ^ 2 * R ^ 2) :=
    div_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) (by positivity)
  have hSu : ∑ j, u j ^ 2 = n * meanSquare n u := by
    rw [meanSquare_eq]; field_simp
  -- the deficit at radial share c: c (ms/R)(2 - ms/R) mean(u²)/R
  have hdef : ∀ c : ℝ, c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) * (2 - meanSquare n x / R) / ((n : ℝ) ^ 2 * R ^ 2)
      = c * (meanSquare n x / R) * (2 - meanSquare n x / R) * (meanSquare n u / R) := by
    intro c
    rw [hSx, hSu]
    have hRne : R ≠ 0 := hR.ne'
    field_simp
  refine ⟨heq, ?_, ?_, fun c hc => ?_, fun c hc0 hc => ?_⟩
  rotate_left 2
  · rw [heq, hc, hdef c]; ring
  · have hr1 : meanSquare n x / R * (2 - meanSquare n x / R) ≤ 1 := by
      nlinarith [sq_nonneg (1 - meanSquare n x / R)]
    have hmuR : 0 ≤ meanSquare n u / R := div_nonneg (meanSquare_nonneg n u) hR.le
    have h1 : (∑ j, u j * x j) ^ 2 * (2 - meanSquare n x / R) / ((n : ℝ) ^ 2 * R ^ 2)
        ≤ c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) * (2 - meanSquare n x / R) / ((n : ℝ) ^ 2 * R ^ 2) :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hc (by linarith)) (by positivity)
    have h2 : c * (meanSquare n x / R) * (2 - meanSquare n x / R) * (meanSquare n u / R)
        ≤ c * (meanSquare n u / R) := by
      have := mul_le_mul_of_nonneg_left hr1 hc0
      nlinarith [mul_le_mul_of_nonneg_right this hmuR]
    rw [hdef c] at h1
    rw [heq]; linarith
  · rw [heq]; linarith
  · constructor
    · intro h
      rw [heq] at h
      have h0 : (∑ j, u j * x j) ^ 2 * (2 - meanSquare n x / R) / ((n : ℝ) ^ 2 * R ^ 2) = 0 := by
        linarith
      rw [div_eq_zero_iff] at h0
      rcases h0 with h0 | h0
      · rcases mul_eq_zero.mp h0 with h1 | h1
        · exact pow_eq_zero_iff (two_ne_zero) |>.mp h1
        · linarith
      · exfalso; have : (0 : ℝ) < (n : ℝ) ^ 2 * R ^ 2 := by positivity
        linarith
    · intro h
      rw [heq, h]; simp

theorem rms_norm_backward_adjoint_identity_holds : rms_norm_backward_adjoint_identity := by
  intro n eps g dy x v hR
  have hms : ∀ y : Fin n → ℝ, meanSquare n y + eps = (n : ℝ)⁻¹ * ∑ j, y j ^ 2 + eps := fun y => by
    rw [meanSquare_eq, div_eq_inv_mul]
  have hR' : 0 < (n : ℝ)⁻¹ * ∑ j, x j ^ 2 + eps := by rwa [hms] at hR
  constructor
  · have key := hasDerivAt_norm_pairing (fun i => dy i * g i) x v (n : ℝ)⁻¹ eps hR'
    refine HasDerivAt.congr_deriv (key.congr_of_eventuallyEq ?_) ?_
    · refine Filter.Eventually.of_forall fun t => ?_
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [rmsnormGain_apply, hms]
      ring
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp only [rmsnormGainVjp, rmsnormVjp_apply, hms]
      ring
  · have key := hasDerivAt_norm_pairing dy x v (n : ℝ)⁻¹ eps hR'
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
  have h := centre_dot_of_sum_zero n u (centre n u) (centre_sum n u)
  simp only [sq]
  rw [h]
  simp only [centre_apply, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  ring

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
  obtain ⟨heq, hup, -, -, -⟩ := rms_norm_backward_identity_holds n eps (centre n u) (centre n x) hn heps hR
  rw [← layernormVjp_eq] at heq hup
  rw [hT] at heq
  set R := meanSquare n (centre n x) + eps with hRdef
  set m := meanSquare n (centre n x) with hmdef
  set T := ∑ j, u j * centre n x j with hTdef
  have hm := meanSquare_nonneg n (centre n x)
  have hcu : meanSquare n (centre n u) = (∑ j, u j ^ 2 - (∑ j, u j) ^ 2 / n) / n := by
    rw [meanSquare_eq, sum_sq_centre]
  have hu : meanSquare n u = (∑ j, u j ^ 2) / n := meanSquare_eq n u
  have hZ : ∑ j, centre n x j ^ 2 = n * m := by
    rw [hmdef, meanSquare_eq]; field_simp
  refine ⟨heq, hup.trans (div_le_div_of_nonneg_right ?_ hR.le), fun a => ?_, fun c hc => ?_⟩
  · rw [hcu, hu]
    exact div_le_div_of_nonneg_right (by have := sq_nonneg (∑ j, u j); have := div_nonneg this hnpos.le; linarith)
      hnpos.le
  · rw [layernormVjp_eq, centre_const]
    funext i
    simp [rmsnormVjp_apply]
  -- the radial loss T² (2 - m/R) / (n R) is at most T² / |z|²
  have hK : T ^ 2 * (2 - m / R) / (n * R) ≤ T ^ 2 / ∑ j, centre n x j ^ 2 := by
    rcases (Finset.sum_nonneg fun j (_ : j ∈ Finset.univ) => sq_nonneg (centre n x j)).eq_or_lt with h0 | h0
    · have hz0 : ∀ j, centre n x j = 0 := fun j =>
        pow_eq_zero_iff two_ne_zero |>.mp ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _).mp h0.symm j
          (Finset.mem_univ j))
      have : T = 0 := by simp [hTdef, hz0]
      simp [this]
    · have hmpos : 0 < m := by rw [hZ] at h0; exact pos_of_mul_pos_right h0 hnpos.le
      have hρ : m / R * (2 - m / R) ≤ 1 := by nlinarith [sq_nonneg (1 - m / R)]
      rw [hZ, div_le_div_iff₀ (by positivity) (by positivity)]
      calc T ^ 2 * (2 - m / R) * (n * m) = T ^ 2 * n * R * (m / R * (2 - m / R)) := by
            field_simp
        _ ≤ T ^ 2 * n * R * 1 := mul_le_mul_of_nonneg_left hρ (by positivity)
        _ = T ^ 2 * (n * R) := by ring
  have hlow : (1 - c) * ∑ j, u j ^ 2 ≤ ∑ j, u j ^ 2 - (∑ j, u j) ^ 2 / n - T ^ 2 * (2 - m / R) / (n * R) := by
    linarith
  have hrhs : meanSquare n (centre n u) / R - T ^ 2 * (2 - m / R) / ((n : ℝ) ^ 2 * R ^ 2)
      = (∑ j, u j ^ 2 - (∑ j, u j) ^ 2 / n - T ^ 2 * (2 - m / R) / (n * R)) / (n * R) := by
    rw [hcu]
    field_simp
  rw [heq, hrhs, hu, show (1 - c) * ((∑ j, u j ^ 2) / n / R) = (1 - c) * (∑ j, u j ^ 2) / (n * R) by
    field_simp]
  exact div_le_div_of_nonneg_right hlow (by positivity)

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

theorem l2_norm_output_identity_holds : l2_norm_output_identity := by
  intro n eps g x heps
  have hS := sumSq_nonneg n x
  have hR : 0 ≤ ∑ j, x j ^ 2 + eps := by rw [← sumSq_eq]; linarith
  have hR2 : Real.sqrt (∑ j, x j ^ 2 + eps) ^ 2 = ∑ j, x j ^ 2 + eps := Real.sq_sqrt hR
  have key : ∀ i, (l2normGain eps (fun _ => g) x i) ^ 2 = g ^ 2 * x i ^ 2 / (∑ j, x j ^ 2 + eps) := by
    intro i
    rw [l2normGain_apply, mul_pow, div_pow, hR2]
    ring
  have hsum : ∑ i, (l2normGain eps (fun _ => g) x i) ^ 2
      = g ^ 2 * (sumSq n x / (sumSq n x + eps)) := by
    rw [sumSq_eq, Finset.sum_congr rfl fun i _ => key i, ← Finset.sum_div, ← Finset.mul_sum, mul_div_assoc]
  refine ⟨hsum, ?_, ?_⟩
  · rw [hsum]
    exact mul_le_of_le_one_right (sq_nonneg g)
      (div_le_one_of_le₀ (by linarith) (by rw [← sumSq_eq] at hR; exact hR))
  · rw [meanSquare_eq, hsum]

theorem l2_norm_backward_scaling_holds : l2_norm_backward_scaling := by
  intro N β γ f ξ hN
  simp only [rpow_sq_eq hN]
  rw [← Real.rpow_add hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

theorem l2_norm_backward_identity_holds : l2_norm_backward_identity := by
  intro n eps u x hn heps hR
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hS := sumSq_nonneg n x
  set R := sumSq n x + eps with hRdef
  set r := Real.sqrt (∑ j, x j ^ 2 + eps) with hrdef
  have hRsum : ∑ j, x j ^ 2 + eps = R := by rw [hRdef, sumSq_eq]
  have hr : 0 < r := Real.sqrt_pos.mpr (by rw [hRsum]; exact hR)
  have hr2 : r ^ 2 = R := by rw [hrdef, Real.sq_sqrt (by rw [hRsum]; exact hR.le), hRsum]
  have hvs : ∑ i, (l2normVjp eps u x i) ^ 2
      = ∑ i, (u i / r - x i * (∑ j, u j * x j) / (1 * r ^ 3)) ^ 2 :=
    Finset.sum_congr rfl fun i _ => by rw [l2normVjp_apply, one_mul]
  have hsum := vjp_sq_sum u x r 1 hr one_ne_zero
  have hSx : ∑ j, x j ^ 2 = sumSq n x := (sumSq_eq n x).symm
  have hfrac : sumSq n x / R ≤ 1 := div_le_one_of_le₀ (by linarith) hR.le
  have heq : meanSquare n (l2normVjp eps u x)
      = meanSquare n u / R
        - (∑ j, u j * x j) ^ 2 * (2 - sumSq n x / R) / ((n : ℝ) * R ^ 2) := by
    rw [meanSquare_eq n (l2normVjp eps u x), hvs, hsum, hr2, hSx, meanSquare_eq n u]
    have hRne : R ≠ 0 := hR.ne'
    field_simp
  have hE : 0 ≤ (∑ j, u j * x j) ^ 2 * (2 - sumSq n x / R) / ((n : ℝ) * R ^ 2) :=
    div_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) (by positivity)
  have hSu : ∑ j, u j ^ 2 = n * meanSquare n u := by
    rw [meanSquare_eq]; field_simp
  -- the deficit at radial share c: c (S/R)(2 - S/R) mean(u²)/R
  have hdef : ∀ c : ℝ, c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) * (2 - sumSq n x / R) / ((n : ℝ) * R ^ 2)
      = c * (sumSq n x / R) * (2 - sumSq n x / R) * (meanSquare n u / R) := by
    intro c
    rw [hSx, hSu]
    have hRne : R ≠ 0 := hR.ne'
    field_simp
  refine ⟨heq, ?_, ?_, fun c hc => ?_, fun c hc0 hc => ?_⟩
  rotate_left 2
  · rw [heq, hc, hdef c]; ring
  · have hr1 : sumSq n x / R * (2 - sumSq n x / R) ≤ 1 := by
      nlinarith [sq_nonneg (1 - sumSq n x / R)]
    have hmuR : 0 ≤ meanSquare n u / R := div_nonneg (meanSquare_nonneg n u) hR.le
    have h1 : (∑ j, u j * x j) ^ 2 * (2 - sumSq n x / R) / ((n : ℝ) * R ^ 2)
        ≤ c * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) * (2 - sumSq n x / R) / ((n : ℝ) * R ^ 2) :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hc (by linarith)) (by positivity)
    have h2 : c * (sumSq n x / R) * (2 - sumSq n x / R) * (meanSquare n u / R)
        ≤ c * (meanSquare n u / R) := by
      have := mul_le_mul_of_nonneg_left hr1 hc0
      nlinarith [mul_le_mul_of_nonneg_right this hmuR]
    rw [hdef c] at h1
    rw [heq]; linarith
  · rw [heq]; linarith
  · constructor
    · intro h
      rw [heq] at h
      have h0 : (∑ j, u j * x j) ^ 2 * (2 - sumSq n x / R) / ((n : ℝ) * R ^ 2) = 0 := by
        linarith
      rw [div_eq_zero_iff] at h0
      rcases h0 with h0 | h0
      · rcases mul_eq_zero.mp h0 with h1 | h1
        · exact pow_eq_zero_iff (two_ne_zero) |>.mp h1
        · linarith
      · exfalso; have : (0 : ℝ) < (n : ℝ) * R ^ 2 := by positivity
        linarith
    · intro h
      rw [heq, h]; simp

theorem l2_norm_backward_adjoint_identity_holds : l2_norm_backward_adjoint_identity := by
  intro n eps g dy x v hR
  have hsq : ∀ y : Fin n → ℝ, sumSq n y + eps = 1 * ∑ j, y j ^ 2 + eps := fun y => by
    rw [sumSq_eq, one_mul]
  have hR' : 0 < 1 * ∑ j, x j ^ 2 + eps := by rwa [hsq] at hR
  constructor
  · have key := hasDerivAt_norm_pairing (fun i => dy i * g i) x v 1 eps hR'
    refine HasDerivAt.congr_deriv (key.congr_of_eventuallyEq ?_) ?_
    · refine Filter.Eventually.of_forall fun t => ?_
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [l2normGain_apply, one_mul]
      ring
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp only [l2normGainVjp, l2normVjp_apply, one_mul]
  · have key := hasDerivAt_norm_pairing dy x v 1 eps hR'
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
  have hms := meanSquare_nonneg n h
  have hpos : 0 ≤ meanSquare n h + eps := by linarith
  have hR : Real.sqrt (meanSquare n h + eps) ^ 2 = meanSquare n h + eps := Real.sq_sqrt hpos
  have hout : meanSquare n (normResidual eps factor step x br) = meanSquare n h / (meanSquare n h + eps) := by
    have key : ∀ i, (normResidual eps factor step x br i) ^ 2 = 1 / (meanSquare n h + eps) * h i ^ 2 := by
      intro i
      rw [normResidual, rmsnorm_apply, div_pow, hR]
      ring
    rw [meanSquare_eq n (normResidual eps factor step x br), Finset.sum_congr rfl fun i _ => key i,
      ← Finset.mul_sum, mul_div_assoc, ← meanSquare_eq]
    ring
  refine ⟨hout, ?_⟩
  rw [hout]
  exact div_le_one_of_le₀ (by linarith) hpos

/-! ### Backward of the normalised residual (through the RMS norm of area Norm) -/

/-- The RMS norm's derivative (area Norm's `rms_norm_backward_adjoint`) along an affine family `h + t w`. -/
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

/-! ### The floor-bound branch (`norm_floor_*`): the normalising moment at most eps, so the divisor lies in
    [√eps, √(2 eps)] -/

/-- A norm z / √(k Σ z² + eps) with a uniform gain g: its change by `NormFloor.change_bounds`. -/
private lemma floor_change_of_divisor {n : ℕ} (eps g k : ℝ) (x y : Fin n → ℝ) (hn : 0 < n) (hk : 0 < k)
    (heps : 0 < eps) :
    meanSquare n (fun i => y i / Real.sqrt (k * ∑ j, y j ^ 2 + eps) * g - x i / Real.sqrt (k * ∑ j, x j ^ 2 + eps) * g)
        ≤ g ^ 2 * meanSquare n (fun i => y i - x i) / eps ∧
      (k * ∑ j, x j ^ 2 ≤ eps → k * ∑ j, y j ^ 2 ≤ eps →
        g ^ 2 * meanSquare n (fun i => y i - x i) / (8 * eps)
          ≤ meanSquare n (fun i => y i / Real.sqrt (k * ∑ j, y j ^ 2 + eps) * g
              - x i / Real.sqrt (k * ∑ j, x j ^ 2 + eps) * g)) := by
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hR : ∀ z : Fin n → ℝ, 0 < k * ∑ i, z i ^ 2 + eps := fun z => by
    have := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => sq_nonneg (z i)
    nlinarith
  have h2 : ∀ z : Fin n → ℝ, Real.sqrt (k * ∑ i, z i ^ 2 + eps) ^ 2 = k * ∑ i, z i ^ 2 + eps := fun z =>
    Real.sq_sqrt (hR z).le
  obtain ⟨hup, hlow⟩ := NormFloor.change_bounds x y hk heps (Real.sqrt_pos.2 (hR x)) (Real.sqrt_pos.2 (hR y))
    (h2 x) (h2 y)
  rw [meanSquare_eq, meanSquare_eq n (fun i => y i - x i)]
  set Dx := Real.sqrt (k * ∑ j, x j ^ 2 + eps)
  set Dy := Real.sqrt (k * ∑ j, y j ^ 2 + eps)
  have hlhs : (∑ i, (y i / Dy * g - x i / Dx * g) ^ 2) = g ^ 2 * ∑ i, (y i / Dy - x i / Dx) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hlhs]
  refine ⟨?_, fun hx hy => ?_⟩
  · calc _ ≤ g ^ 2 * ((∑ i, (y i - x i) ^ 2) / eps) / n :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hup (sq_nonneg g)) hnpos.le
      _ = _ := by ring
  · calc _ = g ^ 2 * ((∑ i, (y i - x i) ^ 2) / (8 * eps)) / n := by ring
      _ ≤ _ := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (hlow hx hy) (sq_nonneg g)) hnpos.le

/-- RMSNorm's change with a uniform gain (k = 1/n). -/
private lemma rms_floor_change {n : ℕ} (eps g : ℝ) (x y : Fin n → ℝ) (hn : 0 < n) (heps : 0 < eps) :
    meanSquare n (fun i => rmsnormGain eps (fun _ => g) y i - rmsnormGain eps (fun _ => g) x i)
        ≤ g ^ 2 * meanSquare n (fun i => y i - x i) / eps ∧
      (meanSquare n x ≤ eps → meanSquare n y ≤ eps →
        g ^ 2 * meanSquare n (fun i => y i - x i) / (8 * eps)
          ≤ meanSquare n (fun i => rmsnormGain eps (fun _ => g) y i - rmsnormGain eps (fun _ => g) x i)) := by
  have hms : ∀ z : Fin n → ℝ, meanSquare n z = 1 / n * ∑ i, z i ^ 2 := fun z => by rw [meanSquare_eq]; ring
  have he : (fun i => rmsnormGain eps (fun _ => g) y i - rmsnormGain eps (fun _ => g) x i)
      = fun i => y i / Real.sqrt (1 / n * ∑ j, y j ^ 2 + eps) * g - x i / Real.sqrt (1 / n * ∑ j, x j ^ 2 + eps) * g :=
    funext fun i => by rw [rmsnormGain_apply, rmsnormGain_apply, hms, hms]
  rw [he, hms x, hms y]
  exact floor_change_of_divisor eps g _ x y hn (one_div_pos.2 (Nat.cast_pos.mpr hn)) heps

/-- ms(centre u) ≤ ms(u), and ≥ (1 - c) ms(u) where u's constant share (Σ u)² / n is at most c Σ u². -/
private lemma meanSquare_centre_bounds (n : ℕ) (u : Fin n → ℝ) :
    meanSquare n (centre n u) ≤ meanSquare n u ∧
      ∀ c : ℝ, (∑ j, u j) ^ 2 / n ≤ c * ∑ j, u j ^ 2 → (1 - c) * meanSquare n u ≤ meanSquare n (centre n u) := by
  rw [meanSquare_eq, meanSquare_eq, sum_sq_centre]
  have h0 : 0 ≤ (∑ j, u j) ^ 2 / n := div_nonneg (sq_nonneg _) (Nat.cast_nonneg n)
  refine ⟨div_le_div_of_nonneg_right (by linarith) (Nat.cast_nonneg n), fun c hc => ?_⟩
  rw [← mul_div_assoc]
  exact div_le_div_of_nonneg_right (by linarith) (Nat.cast_nonneg n)

/-- The centred difference is the difference of the centred inputs. -/
private lemma centre_sub (n : ℕ) (x y : Fin n → ℝ) :
    (fun i => centre n y i - centre n x i) = centre n (fun i => y i - x i) := by
  funext i
  simp only [centre_apply, Finset.sum_sub_distrib]
  ring

theorem norm_floor_change_scaling_holds : norm_floor_change_scaling := by
  intro N γ δ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-- An input times a gain with lo ≤ g_i² ≤ hi: its mean square between lo and hi times the input's. -/
private lemma meanSquare_gain_bounds {n : ℕ} (lo hi : ℝ) (g z : Fin n → ℝ) (hlo : ∀ i, lo ≤ g i ^ 2)
    (hhi : ∀ i, g i ^ 2 ≤ hi) :
    lo * meanSquare n z ≤ meanSquare n (fun i => z i * g i) ∧
      meanSquare n (fun i => z i * g i) ≤ hi * meanSquare n z := by
  have hE : meanSquare n (fun i => z i * g i) = (∑ i, g i ^ 2 * z i ^ 2) / n := by
    rw [meanSquare_eq]
    exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => by ring)
  rw [hE, meanSquare_eq, mul_div_assoc', mul_div_assoc', Finset.mul_sum, Finset.mul_sum]
  exact ⟨div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hlo i) (sq_nonneg _))
      (Nat.cast_nonneg n),
    div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hhi i) (sq_nonneg _))
      (Nat.cast_nonneg n)⟩

/-- A change Δ (with M / (8 eps) ≤ ms Δ ≤ M / eps) times a gain with lo ≤ g_i² ≤ hi: hi M / eps above, lo M / (8 eps)
    below. -/
private lemma gain_change_bounds {n : ℕ} (eps lo hi M : ℝ) (P Q : Prop) (g Δ : Fin n → ℝ) (hn : 0 < n)
    (heps : 0 < eps) (hlo : ∀ i, lo ≤ g i ^ 2) (hhi : ∀ i, g i ^ 2 ≤ hi) (hM : 0 ≤ M)
    (hup : meanSquare n Δ ≤ M / eps) (hlow : P → Q → M / (8 * eps) ≤ meanSquare n Δ) :
    meanSquare n (fun i => Δ i * g i) ≤ hi * M / eps ∧
      (P → Q → lo * M / (8 * eps) ≤ meanSquare n (fun i => Δ i * g i)) := by
  obtain ⟨hlow', hup'⟩ := meanSquare_gain_bounds lo hi g Δ hlo hhi
  have hhi0 : 0 ≤ hi := (sq_nonneg _).trans (hhi ⟨0, hn⟩)
  refine ⟨?_, fun hp hq => ?_⟩
  · calc _ ≤ hi * meanSquare n Δ := hup'
      _ ≤ hi * (M / eps) := mul_le_mul_of_nonneg_left hup hhi0
      _ = _ := by ring
  · rcases le_or_gt 0 lo with h | h
    · calc lo * M / (8 * eps) = lo * (M / (8 * eps)) := by ring
        _ ≤ lo * meanSquare n Δ := mul_le_mul_of_nonneg_left (hlow hp hq) h
        _ ≤ _ := hlow'
    · have : lo * M / (8 * eps) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg h.le hM)
        (by positivity)
      exact this.trans (meanSquare_nonneg n _)

theorem norm_floor_change_identity_holds : norm_floor_change_identity := by
  intro n eps lo hi g x y hn heps hlo hhi
  have hb := fun M P Q Δ => gain_change_bounds (n := n) eps lo hi M P Q g Δ hn heps hlo hhi
  have hd := meanSquare_nonneg n (fun i => y i - x i)
  -- each kind's change with gain 1 (`rms_floor_change`, `floor_change_of_divisor`), then times the gain
  have h1 := rms_floor_change eps 1 x y hn heps
  have h3 := rms_floor_change eps 1 (centre n x) (centre n y) hn heps
  rw [centre_sub] at h3
  simp only [one_pow, one_mul] at h1 h3
  have h2 := floor_change_of_divisor eps 1 1 x y hn one_pos heps
  simp only [one_pow, one_mul, mul_one, ← sumSq_eq] at h2
  have e1 : (fun i => rmsnormGain eps g y i - rmsnormGain eps g x i)
      = fun i => (rmsnormGain eps (fun _ => 1) y i - rmsnormGain eps (fun _ => 1) x i) * g i :=
    funext fun i => by simp only [rmsnormGain, mul_one]; ring
  have e2 : (fun i => l2normGain eps g y i - l2normGain eps g x i)
      = fun i => (y i / Real.sqrt (sumSq n y + eps) - x i / Real.sqrt (sumSq n x + eps)) * g i :=
    funext fun i => by rw [l2normGain_apply, l2normGain_apply, sumSq_eq, sumSq_eq]; ring
  have e3 : (fun i => layernormGain eps g y i - layernormGain eps g x i)
      = fun i => (rmsnormGain eps (fun _ => 1) (centre n y) i - rmsnormGain eps (fun _ => 1) (centre n x) i) * g i :=
    funext fun i => by simp only [layernormGain, layernorm, rmsnormGain, mul_one]; ring
  rw [e1, e2, e3]
  have hc := hb _ _ _ _ (meanSquare_nonneg _ _) h3.1 h3.2
  exact ⟨hb _ _ _ _ hd h1.1 h1.2, hb _ _ _ _ hd h2.1 h2.2, hc.1, hc.2, (meanSquare_centre_bounds n _).1⟩

theorem norm_floor_output_scaling_holds : norm_floor_output_scaling := by
  intro N γ ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-- An executed norm's entries are its input (centred: `centre x`) times one scale s with 1/(2 eps) ≤ s² ≤ 1/eps on
    the floor (`NormFloor.inv_sqrt_bounds`). -/
private lemma rms_entries {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (heps : 0 < eps) :
    ∃ s : ℝ, 0 < s ∧ s ^ 2 ≤ 1 / eps ∧ (meanSquare n x ≤ eps → 1 / (2 * eps) ≤ s ^ 2) ∧
      rmsnorm eps x = fun i => s * x i := by
  obtain ⟨h0, h1, h2⟩ := NormFloor.inv_sqrt_bounds (meanSquare_nonneg n x) heps
  exact ⟨_, h0, h1, h2, funext fun i => by rw [rmsnorm_apply]; ring⟩

private lemma l2_entries {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (heps : 0 < eps) :
    ∃ s : ℝ, 0 < s ∧ s ^ 2 ≤ 1 / eps ∧ (sumSq n x ≤ eps → 1 / (2 * eps) ≤ s ^ 2) ∧
      l2norm eps x = fun i => s * x i := by
  obtain ⟨h0, h1, h2⟩ := NormFloor.inv_sqrt_bounds (sumSq_nonneg n x) heps
  refine ⟨_, h0, h1, h2, funext fun i => ?_⟩
  rw [l2norm_apply, ← sumSq_eq]
  ring

private lemma layer_entries {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (heps : 0 < eps) :
    ∃ s : ℝ, 0 < s ∧ s ^ 2 ≤ 1 / eps ∧ (meanSquare n (centre n x) ≤ eps → 1 / (2 * eps) ≤ s ^ 2) ∧
      layernorm eps x = fun i => s * centre n x i := by
  obtain ⟨s, h0, h1, h2, h⟩ := rms_entries eps (centre n x) heps
  exact ⟨s, h0, h1, h2, h⟩

/-- Entries s z_i times a gain with lo ≤ g_i² ≤ hi: hi ms(z) / eps above where s² ≤ 1/eps, lo ms(z) / (2 eps) below
    where s² ≥ 1/(2 eps). -/
private lemma gain_scaled_bounds {n : ℕ} (eps lo hi s : ℝ) (g z : Fin n → ℝ) (heps : 0 < eps)
    (hlo : ∀ i, lo ≤ g i ^ 2) (hhi : ∀ i, g i ^ 2 ≤ hi) (hs : s ^ 2 ≤ 1 / eps) :
    meanSquare n (fun i => s * z i * g i) ≤ hi * meanSquare n z / eps ∧
      (1 / (2 * eps) ≤ s ^ 2 → lo * meanSquare n z / (2 * eps) ≤ meanSquare n (fun i => s * z i * g i)) := by
  have hE : meanSquare n (fun i => s * z i * g i) = s ^ 2 * meanSquare n (fun i => z i * g i) := by
    rw [meanSquare_eq, meanSquare_eq, mul_div_assoc', Finset.mul_sum]
    exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => by ring)
  obtain ⟨hlow, hup⟩ := meanSquare_gain_bounds lo hi g z hlo hhi
  have hG := meanSquare_nonneg n (fun i => z i * g i)
  have hs0 := sq_nonneg s
  rw [hE]
  refine ⟨?_, fun hs2 => ?_⟩
  · calc s ^ 2 * meanSquare n (fun i => z i * g i) ≤ 1 / eps * meanSquare n (fun i => z i * g i) :=
          mul_le_mul_of_nonneg_right hs hG
      _ ≤ 1 / eps * (hi * meanSquare n z) := mul_le_mul_of_nonneg_left hup (by positivity)
      _ = _ := by ring
  · rcases le_or_gt 0 (lo * meanSquare n z) with h | h
    · calc lo * meanSquare n z / (2 * eps) = 1 / (2 * eps) * (lo * meanSquare n z) := by ring
        _ ≤ s ^ 2 * (lo * meanSquare n z) := mul_le_mul_of_nonneg_right hs2 h
        _ ≤ _ := mul_le_mul_of_nonneg_left hlow hs0
    · have : lo * meanSquare n z / (2 * eps) < 0 := div_neg_of_neg_of_pos h (by positivity)
      exact this.le.trans (mul_nonneg hs0 hG)

theorem norm_floor_output_identity_holds : norm_floor_output_identity := by
  intro n eps lo hi g x heps hlo hhi
  have hb := fun s z (hs : s ^ 2 ≤ 1 / eps) => gain_scaled_bounds (n := n) eps lo hi s g z heps hlo hhi hs
  obtain ⟨s1, -, h11, h12, he1⟩ := rms_entries eps x heps
  obtain ⟨s2, -, h21, h22, he2⟩ := l2_entries eps x heps
  obtain ⟨s3, -, h31, h32, he3⟩ := layer_entries eps x heps
  have e1 : rmsnormGain eps g x = fun i => s1 * x i * g i := funext fun i => by
    simp only [rmsnormGain, he1]
  have e2 : l2normGain eps g x = fun i => s2 * x i * g i := funext fun i => by
    simp only [l2normGain, he2]
  have e3 : layernormGain eps g x = fun i => s3 * centre n x i * g i := funext fun i => by
    simp only [layernormGain, he3]
  refine ⟨?_, ?_, ?_, fun g₁ g₂ => ?_⟩
  · rw [e1]
    exact ⟨(hb s1 x h11).1, fun h => (hb s1 x h11).2 (h12 h)⟩
  · rw [e2]
    exact ⟨(hb s2 x h21).1, fun h => (hb s2 x h21).2 (h22 h)⟩
  · rw [e3]
    exact ⟨(hb s3 _ h31).1, fun h => (hb s3 _ h31).2 (h32 h), (meanSquare_centre_bounds n x).1⟩
  · refine ⟨?_, ?_, ?_⟩ <;> funext i <;> simp only [rmsnormGain, l2normGain, layernormGain] <;> ring

theorem norm_floor_backward_scaling_holds : norm_floor_backward_scaling := by
  intro N β γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-- Σ z² = n ms(z). -/
private lemma sum_sq_eq_mul_meanSquare {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) :
    ∑ j, z j ^ 2 = n * meanSquare n z := by
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  rw [meanSquare_eq]
  field_simp

/-- RMSNorm's backward on the floor (`rms_norm_backward_identity_holds`, `NormFloor.vjp_bounds`, c = n²). -/
private lemma rms_floor_backward {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) (hn : 0 < n) (heps : 0 < eps) :
    eps ^ 2 * meanSquare n u / (meanSquare n x + eps) ^ 3 ≤ meanSquare n (rmsnormVjp eps u x) ∧
      meanSquare n (rmsnormVjp eps u x) ≤ meanSquare n u / eps ∧
      (meanSquare n x ≤ eps → meanSquare n u / (8 * eps) ≤ meanSquare n (rmsnormVjp eps u x)) := by
  have hm := meanSquare_nonneg n x
  have heq := (rms_norm_backward_identity_holds n eps u x hn heps.le (by linarith)).1
  have hCS : (∑ j, u j * x j) ^ 2 ≤ (n : ℝ) ^ 2 * (meanSquare n u * meanSquare n x) := by
    calc _ ≤ (∑ j, u j ^ 2) * ∑ j, x j ^ 2 := Finset.sum_mul_sq_le_sq_mul_sq _ _ _
      _ = _ := by rw [sum_sq_eq_mul_meanSquare hn, sum_sq_eq_mul_meanSquare hn]; ring
  exact NormFloor.vjp_bounds heps hm (meanSquare_nonneg n u) (sq_nonneg _) (by positivity) hCS heq

/-- The unit-L2 norm's backward on the floor (`l2_norm_backward_identity_holds`, `NormFloor.vjp_bounds`, c = n). -/
private lemma l2_floor_backward {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) (hn : 0 < n) (heps : 0 < eps) :
    eps ^ 2 * meanSquare n u / (sumSq n x + eps) ^ 3 ≤ meanSquare n (l2normVjp eps u x) ∧
      meanSquare n (l2normVjp eps u x) ≤ meanSquare n u / eps ∧
      (sumSq n x ≤ eps → meanSquare n u / (8 * eps) ≤ meanSquare n (l2normVjp eps u x)) := by
  have hS := sumSq_nonneg n x
  have heq := (l2_norm_backward_identity_holds n eps u x hn heps.le (by linarith)).1
  have hCS : (∑ j, u j * x j) ^ 2 ≤ (n : ℝ) * (meanSquare n u * sumSq n x) := by
    calc _ ≤ (∑ j, u j ^ 2) * ∑ j, x j ^ 2 := Finset.sum_mul_sq_le_sq_mul_sq _ _ _
      _ = _ := by rw [sum_sq_eq_mul_meanSquare hn, sumSq_eq]; ring
  exact NormFloor.vjp_bounds heps hS (meanSquare_nonneg n u) (sq_nonneg _) (by exact_mod_cast hn) hCS heq

/-- A backward bounded by ms(u) / eps above and ms(u) / (8 eps) below, at u = dy g: in dy with the gain's bounds. -/
private lemma gain_backward_bounds {n : ℕ} (eps lo hi : ℝ) (P : Prop) (g dy : Fin n → ℝ)
    (V : (Fin n → ℝ) → ℝ)
    (heps : 0 < eps) (hlo : ∀ i, lo ≤ g i ^ 2) (hhi : ∀ i, g i ^ 2 ≤ hi)
    (hup : ∀ u, V u ≤ meanSquare n u / eps) (hlow : ∀ u, P → meanSquare n u / (8 * eps) ≤ V u) :
    V (fun i => dy i * g i) ≤ hi * meanSquare n dy / eps ∧
      (P → lo * meanSquare n dy / (8 * eps) ≤ V (fun i => dy i * g i)) := by
  obtain ⟨h1, h2⟩ := meanSquare_gain_bounds lo hi g dy hlo hhi
  exact ⟨(hup _).trans (div_le_div_of_nonneg_right h2 heps.le),
    fun hp => (div_le_div_of_nonneg_right h1 (by positivity)).trans (hlow _ hp)⟩

theorem norm_floor_backward_identity_holds : norm_floor_backward_identity := by
  intro n eps lo hi g dy u x hn heps
  have hr := fun v => rms_floor_backward eps v x hn heps
  have hl := fun v => l2_floor_backward eps v x hn heps
  exact ⟨⟨(hr u).1, (hr u).2.1⟩, ⟨(hl u).1, (hl u).2.1⟩, fun hlo hhi =>
    ⟨gain_backward_bounds eps lo hi _ g dy (fun v => meanSquare n (rmsnormVjp eps v x)) heps hlo hhi
        (fun v => (hr v).2.1) (fun v => (hr v).2.2),
      gain_backward_bounds eps lo hi _ g dy (fun v => meanSquare n (l2normVjp eps v x)) heps hlo hhi
        (fun v => (hl v).2.1) (fun v => (hl v).2.2)⟩⟩

theorem centred_norm_floor_backward_scaling_holds : centred_norm_floor_backward_scaling := by
  intro N β γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem centred_norm_floor_backward_identity_holds : centred_norm_floor_backward_identity := by
  intro n eps u x hn heps
  rw [layernormVjp_eq]
  obtain ⟨h1, h2, h3⟩ := rms_floor_backward eps (centre n u) (centre n x) hn heps
  exact ⟨h1, h2, h3, meanSquare_centre_bounds n u⟩

theorem norm_floor_entries_scaling_holds : norm_floor_entries_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

/-- The gain's gradient over copies whose entries are s_c z_c, one floor scale per copy (`rms_entries`). -/
private lemma gain_gradient_floor {K n : ℕ} (eps : ℝ) (s : Fin K → ℝ) (z dy : Fin K → Fin n → ℝ) (j : Fin n)
    (heps : 0 < eps) (hs : ∀ c, 0 < s c ∧ s c ^ 2 ≤ 1 / eps) :
    gainVjpW dy (fun c i => s c * z c i) j ^ 2 ≤ (∑ c, |dy c j * z c j|) ^ 2 / eps ∧
      ((∀ c, 1 / (2 * eps) ≤ s c ^ 2) → (∀ c, 0 ≤ dy c j * z c j) →
        gainVjpW dy z j ^ 2 / (2 * eps) ≤ gainVjpW dy (fun c i => s c * z c i) j ^ 2) := by
  refine ⟨?_, fun hlow hp => ?_⟩
  · -- |Σ s p| ≤ √(1/eps) Σ |p|
    rw [gainVjpW_eq]
    have hle : |∑ c, dy c j * (s c * z c j)| ≤ Real.sqrt (1 / eps) * ∑ c, |dy c j * z c j| := by
      calc _ ≤ ∑ c, |dy c j * (s c * z c j)| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ c, Real.sqrt (1 / eps) * |dy c j * z c j| := Finset.sum_le_sum fun c _ => by
            rw [show dy c j * (s c * z c j) = s c * (dy c j * z c j) by ring, abs_mul, abs_of_pos (hs c).1]
            exact mul_le_mul_of_nonneg_right ((le_abs_self _).trans (Real.abs_le_sqrt (hs c).2)) (abs_nonneg _)
        _ = _ := (Finset.mul_sum _ _ _).symm
    calc _ = |∑ c, dy c j * (s c * z c j)| ^ 2 := (sq_abs _).symm
      _ ≤ (Real.sqrt (1 / eps) * ∑ c, |dy c j * z c j|) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hle 2
      _ = _ := by rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  · -- Σ s p ≥ √(1/(2 eps)) Σ p ≥ 0 for p ≥ 0
    rw [gainVjpW_eq, gainVjpW_eq]
    have hge : Real.sqrt (1 / (2 * eps)) * ∑ c, dy c j * z c j ≤ ∑ c, dy c j * (s c * z c j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun c _ => ?_
      have hsc : Real.sqrt (1 / (2 * eps)) ≤ s c := by
        calc _ ≤ Real.sqrt (s c ^ 2) := Real.sqrt_le_sqrt (hlow c)
          _ = s c := Real.sqrt_sq (hs c).1.le
      rw [show dy c j * (s c * z c j) = s c * (dy c j * z c j) by ring]
      exact mul_le_mul_of_nonneg_right hsc (hp c)
    have h0 : 0 ≤ Real.sqrt (1 / (2 * eps)) * ∑ c, dy c j * z c j :=
      mul_nonneg (Real.sqrt_nonneg _) (Finset.sum_nonneg fun c _ => hp c)
    calc _ = (Real.sqrt (1 / (2 * eps)) * ∑ c, dy c j * z c j) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
      _ ≤ _ := pow_le_pow_left₀ h0 hge 2

/-- `gain_gradient_floor` for a norm whose copies' entries are `N (x c) = s_c z_c` with floor scales s_c. -/
private lemma norm_gain_gradient {K n : ℕ} (eps : ℝ) (N : (Fin n → ℝ) → Fin n → ℝ) (m : (Fin n → ℝ) → ℝ)
    (z : (Fin n → ℝ) → Fin n → ℝ) (x dy : Fin K → Fin n → ℝ) (j : Fin n) (heps : 0 < eps)
    (hN : ∀ v, ∃ s : ℝ, 0 < s ∧ s ^ 2 ≤ 1 / eps ∧ (m v ≤ eps → 1 / (2 * eps) ≤ s ^ 2) ∧ N v = fun i => s * z v i) :
    gainVjpW dy (fun c => N (x c)) j ^ 2 ≤ (∑ c, |dy c j * z (x c) j|) ^ 2 / eps ∧
      ((∀ c, m (x c) ≤ eps) → (∀ c, 0 ≤ dy c j * z (x c) j) →
        gainVjpW dy (fun c => z (x c)) j ^ 2 / (2 * eps) ≤ gainVjpW dy (fun c => N (x c)) j ^ 2) := by
  choose s hs0 hs1 hs2 hse using fun c => hN (x c)
  have he : (fun c => N (x c)) = fun c i => s c * z (x c) i := funext fun c => hse c
  rw [he]
  obtain ⟨h1, h2⟩ := gain_gradient_floor eps s (fun c => z (x c)) dy j heps fun c => ⟨hs0 c, hs1 c⟩
  exact ⟨h1, fun hm hp => h2 (fun c => hs2 c (hm c)) hp⟩

theorem norm_floor_entries_identity_holds : norm_floor_entries_identity := by
  refine ⟨fun n eps x heps => ⟨rms_entries eps x heps, l2_entries eps x heps, layer_entries eps x heps⟩,
    fun K n eps x dy j heps => ⟨?_, ?_, ?_⟩⟩
  · exact norm_gain_gradient eps (rmsnorm eps) (meanSquare n) id x dy j heps fun v => rms_entries eps v heps
  · exact norm_gain_gradient eps (l2norm eps) (sumSq n) id x dy j heps fun v => l2_entries eps v heps
  · exact norm_gain_gradient eps (layernorm eps) (fun v => meanSquare n (centre n v)) (centre n) x dy j heps
      fun v => layer_entries eps v heps

/-! ### The clamped unit-L2 norm's floor (`clamped_norm_floor_*`): x / max(|x|, eps), exactly x / eps where
    |x| ≤ eps -/

private lemma meanSquare_div {n : ℕ} (eps : ℝ) (z : Fin n → ℝ) :
    meanSquare n (fun i => z i / eps) = meanSquare n z / eps ^ 2 := by
  simp only [meanSquare_eq, div_pow, ← Finset.sum_div]
  ring

/-- On the clamp's floor (Σ x² ≤ eps²) its divisor is eps. -/
private lemma clamp_max_eq {n : ℕ} {eps : ℝ} (heps : 0 < eps) {x : Fin n → ℝ} (h : sumSq n x ≤ eps ^ 2) :
    max (Real.sqrt (∑ j, x j ^ 2)) eps = eps := by
  rw [← sumSq_eq]
  exact max_eq_right ((Real.sqrt_le_sqrt h).trans_eq (Real.sqrt_sq heps.le))

private lemma clamp_floor_eq {n : ℕ} {eps : ℝ} (heps : 0 < eps) {x : Fin n → ℝ} (h : sumSq n x ≤ eps ^ 2) :
    l2normClamp eps x = fun i => x i / eps :=
  funext fun i => by rw [l2normClamp_apply, clamp_max_eq heps h]

/-- The clamped norm is its input times one scale s, s² ≤ 1 / eps². -/
private lemma clamp_entries {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (heps : 0 < eps) :
    ∃ s : ℝ, 0 < s ∧ s ^ 2 ≤ 1 / eps ^ 2 ∧ l2normClamp eps x = fun i => s * x i := by
  have hM : eps ≤ max (Real.sqrt (∑ j, x j ^ 2)) eps := le_max_right _ _
  refine ⟨1 / max (Real.sqrt (∑ j, x j ^ 2)) eps, one_div_pos.2 (heps.trans_le hM), ?_, funext fun i => ?_⟩
  · rw [div_pow, one_pow]
    exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ heps.le hM 2)
  · rw [l2normClamp_apply]
    ring

theorem clamped_norm_floor_output_scaling_holds : clamped_norm_floor_output_scaling := by
  intro N γ ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem clamped_norm_floor_output_identity_holds : clamped_norm_floor_output_identity := by
  intro n eps lo hi g x heps hlo hhi
  obtain ⟨s, -, hs, he⟩ := clamp_entries eps x heps
  have e : l2normClampGain eps g x = fun i => s * x i * g i := funext fun i => by simp only [l2normClampGain, he]
  refine ⟨?_, fun h => ?_, fun g₁ g₂ => funext fun i => by simp only [l2normClampGain]; ring⟩
  · rw [e]
    exact (gain_scaled_bounds (eps ^ 2) lo hi s g x (by positivity) hlo hhi hs).1
  · have ef : l2normClampGain eps g x = fun i => x i / eps * g i :=
      funext fun i => by simp only [l2normClampGain, clamp_floor_eq heps h]
    have hl := (meanSquare_gain_bounds lo hi g (fun i => x i / eps) hlo hhi).1
    rw [meanSquare_div] at hl
    refine ⟨ef, ?_⟩
    rw [ef]
    calc lo * meanSquare n x / eps ^ 2 = lo * (meanSquare n x / eps ^ 2) := by ring
      _ ≤ _ := hl

theorem clamped_norm_floor_change_scaling_holds : clamped_norm_floor_change_scaling := by
  intro N γ δ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem clamped_norm_floor_change_identity_holds : clamped_norm_floor_change_identity := by
  intro n eps lo hi g x y heps hlo hhi
  have e : (fun i => l2normClampGain eps g y i - l2normClampGain eps g x i)
      = fun i => (l2normClamp eps y i - l2normClamp eps x i) * g i :=
    funext fun i => by simp only [l2normClampGain]; ring
  have hlip : meanSquare n (fun i => l2normClamp eps y i - l2normClamp eps x i)
      ≤ meanSquare n (fun i => y i - x i) / eps ^ 2 := by
    simp only [meanSquare_eq, l2normClamp_apply]
    calc _ ≤ (∑ i, (y i - x i) ^ 2) / eps ^ 2 / n :=
          div_le_div_of_nonneg_right (NormFloor.clamp_change x y heps) (Nat.cast_nonneg n)
      _ = _ := by ring
  refine ⟨?_, fun hx hy => ?_⟩
  · rw [e]
    obtain ⟨-, h2⟩ := meanSquare_gain_bounds lo hi g (fun i => l2normClamp eps y i - l2normClamp eps x i) hlo hhi
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [meanSquare_eq]
    · calc _ ≤ hi * meanSquare n (fun i => l2normClamp eps y i - l2normClamp eps x i) := h2
        _ ≤ hi * (meanSquare n (fun i => y i - x i) / eps ^ 2) :=
          mul_le_mul_of_nonneg_left hlip ((sq_nonneg _).trans (hhi ⟨0, hn⟩))
        _ = _ := by ring
  · have ef : (fun i => l2normClampGain eps g y i - l2normClampGain eps g x i) = fun i => (y i - x i) / eps * g i :=
      funext fun i => by simp only [l2normClampGain, clamp_floor_eq heps hx, clamp_floor_eq heps hy]; ring
    have hl := (meanSquare_gain_bounds lo hi g (fun i => (y i - x i) / eps) hlo hhi).1
    rw [meanSquare_div] at hl
    refine ⟨ef, ?_⟩
    rw [ef]
    calc lo * meanSquare n (fun i => y i - x i) / eps ^ 2 = lo * (meanSquare n (fun i => y i - x i) / eps ^ 2) := by
          ring
      _ ≤ _ := hl

theorem clamped_norm_floor_backward_scaling_holds : clamped_norm_floor_backward_scaling := by
  intro N β γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-- The clamped backward: u / eps on the floor (the tie included: torch's clamp_min passes no gradient there), else
    the eps-free unit-L2 backward at radius √S > eps (`l2_norm_backward_identity_holds` at eps 0). -/
private lemma clamp_backward {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) (heps : 0 < eps) :
    meanSquare n (l2normClampVjp eps u x) ≤ meanSquare n u / eps ^ 2 ∧
      (sumSq n x ≤ eps ^ 2 → l2normClampVjp eps u x = fun i => u i / eps) := by
  have hfloor : ¬ eps < Real.sqrt (∑ j, x j ^ 2) → l2normClampVjp eps u x = fun i => u i / eps := fun h =>
    funext fun i => by simp [l2normClampVjp_apply, h]
  refine ⟨?_, fun h => hfloor (not_lt.2 ((Real.sqrt_le_sqrt (show ∑ j, x j ^ 2 ≤ eps ^ 2 by rwa [sumSq_eq] at h))
    |>.trans_eq (Real.sqrt_sq heps.le)))⟩
  by_cases hr : eps < Real.sqrt (∑ j, x j ^ 2)
  · have hS : eps ^ 2 < sumSq n x := by
      rw [sumSq_eq, ← Real.sq_sqrt (Finset.sum_nonneg fun j _ => sq_nonneg (x j))]
      exact pow_lt_pow_left₀ hr heps.le two_ne_zero
    have hS0 : 0 < sumSq n x + 0 := by rw [add_zero]; exact (pow_pos heps 2).trans hS
    have hn : 0 < n := Nat.pos_of_ne_zero fun h0 => by subst h0; simp [sumSq_eq] at hS0
    have he : l2normClampVjp eps u x = l2normVjp 0 u x := funext fun i => by
      simp [l2normClampVjp_apply, l2normVjp_apply, hr]
    rw [he]
    refine (l2_norm_backward_identity_holds n 0 u x hn le_rfl hS0).2.1.trans ?_
    rw [add_zero]
    exact div_le_div_of_nonneg_left (meanSquare_nonneg n u) (by positivity) hS.le
  · rw [hfloor hr, meanSquare_div]

theorem clamped_norm_floor_backward_identity_holds : clamped_norm_floor_backward_identity := by
  intro n eps lo hi g dy u x heps
  refine ⟨clamp_backward eps u x heps, fun hlo hhi => ?_⟩
  obtain ⟨h1, h2⟩ := meanSquare_gain_bounds lo hi g dy hlo hhi
  obtain ⟨hup, hfl⟩ := clamp_backward eps (fun i => dy i * g i) x heps
  refine ⟨hup.trans (div_le_div_of_nonneg_right h2 (by positivity)), fun h => ⟨?_, ?_⟩⟩
  · simp only [l2normClampGainVjp]
    exact hfl h
  · simp only [l2normClampGainVjp]
    rw [hfl h, meanSquare_div]
    exact div_le_div_of_nonneg_right h1 (by positivity)

theorem clamped_norm_floor_entries_scaling_holds : clamped_norm_floor_entries_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

theorem clamped_norm_floor_entries_identity_holds : clamped_norm_floor_entries_identity := by
  refine ⟨fun n eps x heps => ⟨clamp_entries eps x heps, clamp_floor_eq heps⟩,
    fun K n eps x dy j heps => ⟨?_, ?_⟩⟩
  · choose s hs0 hs1 hse using fun c => clamp_entries eps (x c) heps
    have he : (fun c => l2normClamp eps (x c)) = fun c i => s c * x c i := funext fun c => hse c
    rw [he]
    exact (gain_gradient_floor (eps ^ 2) s x dy j (by positivity) fun c => ⟨hs0 c, hs1 c⟩).1
  · intro h
    rw [gainVjpW_eq, gainVjpW_eq, Finset.sum_div]
    exact Finset.sum_congr rfl fun c _ => by simp only [clamp_floor_eq heps (h c)]; ring

end TensorEngine
