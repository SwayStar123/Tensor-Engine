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

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem rms_norm_output_scaling_holds : rms_norm_output_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

theorem rms_norm_output_identity_holds : rms_norm_output_identity := by
  intro n eps g x heps hpos
  have hms := meanSquare_nonneg n x
  have hR : Real.sqrt (meanSquare n x + eps) ^ 2 = meanSquare n x + eps := Real.sq_sqrt hpos.le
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
  rw [hout]
  refine ⟨rfl, mul_le_of_le_one_right (sq_nonneg g) (div_le_one_of_le₀ (by linarith) hpos.le), fun hpos' => ⟨?_, ?_⟩⟩
  · exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hms hpos' (by linarith)) (sq_nonneg g)
  · by_cases hle : meanSquare n x ≤ eps
    · rw [min_eq_right ((div_le_one hpos').2 hle)]
      calc g ^ 2 / 2 * (meanSquare n x / eps) = g ^ 2 * (meanSquare n x / (2 * eps)) := by
            field_simp [hpos'.ne'] <;> ring
        _ ≤ g ^ 2 * (meanSquare n x / (meanSquare n x + eps)) :=
          mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hms hpos (by linarith)) (sq_nonneg g)
    · rw [min_eq_left ((le_div_iff₀ hpos').2 (by linarith)), mul_one]
      have hhalf : 1 / 2 ≤ meanSquare n x / (meanSquare n x + eps) := by
        rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hpos]
        linarith
      simpa [div_eq_mul_inv] using mul_le_mul_of_nonneg_left hhalf (sq_nonneg g)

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

/-- The floor-bound branch, from the backward's mean-square identity `heq`: mean(dx²) ≤ mean(u²) / eps always; where
    ms ≤ eps, Cauchy–Schwarz bounds the radial deficit by r (2 - r) mean(u²) / R ≤ (3/4) mean(u²) / R (r = ms / R ≤
    1/2, R = ms + eps ≤ 2 eps). -/
private lemma rms_vjp_floor {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) (hn : 0 < n) (heps : 0 < eps)
    (heq : meanSquare n (rmsnormVjp eps u x)
      = meanSquare n u / (meanSquare n x + eps)
        - (∑ j, u j * x j) ^ 2 * (2 - meanSquare n x / (meanSquare n x + eps))
          / ((n : ℝ) ^ 2 * (meanSquare n x + eps) ^ 2)) :
    meanSquare n (rmsnormVjp eps u x) ≤ meanSquare n u / eps ∧
      meanSquare n u * eps ^ 2 / (meanSquare n x + eps) ^ 3 ≤ meanSquare n (rmsnormVjp eps u x) ∧
      (meanSquare n x ≤ eps → meanSquare n u / (8 * eps) ≤ meanSquare n (rmsnormVjp eps u x)) := by
  have hms := meanSquare_nonneg n x
  have hmu := meanSquare_nonneg n u
  have hR : 0 < meanSquare n x + eps := by linarith
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hSx : ∑ j, x j ^ 2 = n * meanSquare n x := by
    rw [meanSquare_eq]; field_simp
  have hSu : ∑ j, u j ^ 2 = n * meanSquare n u := by
    rw [meanSquare_eq]; field_simp
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u x
  rw [hSu, hSx] at hcs
  set R := meanSquare n x + eps with hRdef
  set m := meanSquare n x with hmdef
  set T := ∑ j, u j * x j with hTdef
  have hr1 : m / R ≤ 1 := div_le_one_of_le₀ (by linarith) hR.le
  have hE : 0 ≤ T ^ 2 * (2 - m / R) / ((n : ℝ) ^ 2 * R ^ 2) :=
    div_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) (by positivity)
  have hsub : T ^ 2 * (2 - m / R) / ((n : ℝ) ^ 2 * R ^ 2)
      ≤ m / R * (2 - m / R) * (meanSquare n u / R) := by
    rw [div_le_iff₀ (by positivity)]
    calc T ^ 2 * (2 - m / R) ≤ (n * meanSquare n u * (n * m)) * (2 - m / R) :=
          mul_le_mul_of_nonneg_right hcs (by linarith)
      _ = m / R * (2 - m / R) * (meanSquare n u / R) * ((n : ℝ) ^ 2 * R ^ 2) := by
          field_simp [hR.ne'] <;> ring
  have hrho : 1 - m / R = eps / R := by
    field_simp [hR.ne'] <;> linarith [hRdef, hmdef]
  have hlower : meanSquare n u * eps ^ 2 / R ^ 3 ≤ meanSquare n (rmsnormVjp eps u x) := calc
    _ = (1 - m / R) ^ 2 * (meanSquare n u / R) := by
      rw [hrho]
      field_simp [hR.ne'] <;> ring
    _ = meanSquare n u / R - m / R * (2 - m / R) * (meanSquare n u / R) := by ring
    _ ≤ _ := by
      rw [heq]
      exact sub_le_sub_left hsub _
  refine ⟨?_, hlower, fun hle => ?_⟩
  · rw [heq]
    linarith [div_le_div_of_nonneg_left hmu heps (show eps ≤ R by linarith)]
  have hr2 : m / R ≤ 1 / 2 := by
    rw [div_le_iff₀ hR]; linarith
  have hq : m / R * (2 - m / R) ≤ 3 / 4 := by nlinarith [sq_nonneg (m / R - 1 / 2)]
  have hmuR : 0 ≤ meanSquare n u / R := div_nonneg hmu hR.le
  have hfin : meanSquare n u / (8 * eps) ≤ meanSquare n u / R / 4 := by
    rw [div_div]; exact div_le_div_of_nonneg_left hmu (by positivity) (by linarith)
  rw [heq]
  nlinarith [mul_le_mul_of_nonneg_right hq hmuR]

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
  refine ⟨heq, ?_, ?_, fun c hc => ?_, fun c hc0 hc => ?_, fun heps' => rms_vjp_floor eps u x hn heps' heq⟩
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
  obtain ⟨heq, hup, -, -, -, -⟩ := rms_norm_backward_identity_holds n eps (centre n u) (centre n x) hn heps hR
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
  intro n eps g x heps hpos
  have hR : 0 ≤ ∑ j, x j ^ 2 + eps := by rw [← sumSq_eq]; exact hpos.le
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
    exact mul_le_of_le_one_right (sq_nonneg g) (div_le_one_of_le₀ (by linarith) hpos.le)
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
  intro n eps factor step x br heps hpos
  refine ⟨fun i => by simp only [normResidualMix]; ring, ?_⟩
  set h := normResidualMix factor step x br with hh
  have hR : Real.sqrt (meanSquare n h + eps) ^ 2 = meanSquare n h + eps := Real.sq_sqrt hpos.le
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
  exact div_le_one_of_le₀ (by linarith) hpos.le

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
  have hbranch (hbound : ∀ i, (factor * step i) ^ 2 ≤ hi) :
      meanSquare n (normResidualVjpBranch eps factor step x br dy) ≤ hi * meanSquare n (rmsnormVjp eps dy h) :=
    (meanSquare_mul_bounds (-1) hi (fun i => rmsnormVjp eps dy h i) (fun i => factor * step i)).2 hbound
  refine ⟨?_, ?_, ?_, ?_, hbranch, ?_⟩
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
  · intro hn heps hbound
    have hhi := (sq_nonneg _).trans (hbound ⟨0, hn⟩)
    have hu := (rms_norm_backward_identity_holds n eps dy h hn heps hR).2.1
    exact (hbranch hbound).trans (mul_le_mul_of_nonneg_left hu hhi)

theorem normalized_residual_stream_backward_identity_holds : normalized_residual_stream_backward_identity := by
  intro n eps factor hi step x br dy hn heps hR hbound
  set h := normResidualMix factor step x br
  have hhi := (sq_nonneg _).trans (hbound ⟨0, hn⟩)
  have hu := (rms_norm_backward_identity_holds n eps dy h hn heps hR).2.1
  calc meanSquare n (normResidualVjpX eps factor step x br dy)
      ≤ hi * meanSquare n (rmsnormVjp eps dy h) :=
        (meanSquare_mul_bounds (-1) hi (fun i => rmsnormVjp eps dy h i) (fun i => 1 - factor * step i)).2 hbound
    _ ≤ hi * (meanSquare n dy / (meanSquare n h + eps)) := mul_le_mul_of_nonneg_left hu hhi

theorem normalized_residual_stream_backward_scaling_holds : normalized_residual_stream_backward_scaling := by
  intro N γ hN
  rw [one_mul]

end TensorEngine
