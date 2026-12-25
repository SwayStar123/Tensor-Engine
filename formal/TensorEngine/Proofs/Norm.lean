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

/-! ### Rows below the floor: the divisor is `sqrt eps` up to `sqrt 2` -/

theorem floored_divisor_below_floor_scaling_holds : floored_divisor_below_floor_scaling := by
  intro N γ ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

private lemma sum_sq_sub_scaled {n : ℕ} (a b : ℝ) (x y : Fin n → ℝ) :
    ∑ i, (b * y i - a * x i) ^ 2
      = b ^ 2 * ∑ i, y i ^ 2 - 2 * a * b * ∑ i, x i * y i + a ^ 2 * ∑ i, x i ^ 2 := by
  simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- `x ↦ x / sqrt(ms x + eps)` is `eps^(-1/2)`-Lipschitz: with `a, b` the two inverse divisors, the squared distance
    is `a b |y - x|² + (b - a)(b |y|² - a |x|²)` and the second term is never positive. -/
private lemma floor_map_upper {n : ℕ} {eps a b d e : ℝ} (x y : Fin n → ℝ) (he : 0 < eps)
    (hd : 0 < d) (he' : 0 < e) (ha : a = d⁻¹) (hb : b = e⁻¹)
    (hx : ∑ i, x i ^ 2 = n * (d ^ 2 - eps)) (hy : ∑ i, y i ^ 2 = n * (e ^ 2 - eps))
    (hde : eps ≤ d ^ 2) (hee : eps ≤ e ^ 2) :
    ∑ i, (b * y i - a * x i) ^ 2 ≤ (∑ i, (y i - x i) ^ 2) / eps := by
  have hxy : ∑ i, (y i - x i) ^ 2 = ∑ i, y i ^ 2 - 2 * ∑ i, x i * y i + ∑ i, x i ^ 2 := by
    simpa using sum_sq_sub_scaled 1 1 x y
  have split : ∑ i, (b * y i - a * x i) ^ 2
      = a * b * (∑ i, (y i - x i) ^ 2)
        - n * ((e - d) ^ 2 * (d * e + eps) / (d ^ 2 * e ^ 2)) := by
    rw [sum_sq_sub_scaled, hxy, hx, hy, ha, hb]
    field_simp
    ring
  have hsd : Real.sqrt eps ≤ d := (Real.sqrt_le_left hd.le).2 hde
  have hse : Real.sqrt eps ≤ e := (Real.sqrt_le_left he'.le).2 hee
  have hprod : eps ≤ d * e :=
    (Real.mul_self_sqrt he.le).symm.le.trans (mul_le_mul hsd hse (Real.sqrt_nonneg _) hd.le)
  have hab : a * b ≤ eps⁻¹ := by
    rw [ha, hb, ← mul_inv]
    exact inv_anti₀ he hprod
  have rest : 0 ≤ (n : ℝ) * ((e - d) ^ 2 * (d * e + eps) / (d ^ 2 * e ^ 2)) := by positivity
  have main := mul_le_mul_of_nonneg_right hab
    (Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => sq_nonneg (y i - x i))
  rw [split, div_eq_inv_mul (∑ i, (y i - x i) ^ 2)]
  linarith

/-- On rows with `ms ≤ eps` the same map is strongly monotone, hence expands by at least `(8 eps)^(-1/2)`. -/
private lemma floor_map_lower {n : ℕ} {eps a b d e : ℝ} (x y : Fin n → ℝ) (he : 0 < eps)
    (hd : 0 < d) (he' : 0 < e) (ha : a = d⁻¹) (hb : b = e⁻¹)
    (hx : ∑ i, x i ^ 2 = n * (d ^ 2 - eps)) (hy : ∑ i, y i ^ 2 = n * (e ^ 2 - eps))
    (hde : eps ≤ d ^ 2) (hee : eps ≤ e ^ 2) (hd2 : d ^ 2 ≤ 2 * eps) (he2 : e ^ 2 ≤ 2 * eps) :
    (∑ i, (y i - x i) ^ 2) / (8 * eps) ≤ ∑ i, (b * y i - a * x i) ^ 2 := by
  set P := ∑ i, x i ^ 2 with hP
  set Q := ∑ i, y i ^ 2 with hQ
  set R := ∑ i, x i * y i with hR
  set D := ∑ i, (y i - x i) ^ 2 with hD
  have hxy : D = Q - 2 * R + P := by
    simpa [hD, hP, hQ, hR] using sum_sq_sub_scaled 1 1 x y
  have hD0 : 0 ≤ D := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hP0 : 0 ≤ P := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hQ0 : 0 ≤ Q := Finset.sum_nonneg fun i _ => sq_nonneg _
  -- the radii differ by at most `|y - x|`
  have cs : R ^ 2 ≤ P * Q := Finset.sum_mul_sq_le_sq_mul_sq _ x y
  have radii : (Real.sqrt Q - Real.sqrt P) ^ 2 ≤ D := by
    have : R ≤ Real.sqrt P * Real.sqrt Q := by
      rw [← Real.sqrt_mul hP0]
      exact Real.le_sqrt_of_sq_le cs
    rw [hxy]
    nlinarith only [this, Real.sq_sqrt hP0, Real.sq_sqrt hQ0]
  -- below the floor the divisor moves at most `1/√2` as fast as the radius
  have divisor : 2 * ((n : ℝ) * (e - d) ^ 2) ≤ D := by
    set r := Real.sqrt (d ^ 2 - eps) with hr
    set s := Real.sqrt (e ^ 2 - eps) with hs
    have hr2 : r ^ 2 = d ^ 2 - eps := Real.sq_sqrt (by linarith)
    have hs2 : s ^ 2 = e ^ 2 - eps := Real.sq_sqrt (by linarith)
    have hr0 : 0 ≤ r := Real.sqrt_nonneg _
    have hs0 : 0 ≤ s := Real.sqrt_nonneg _
    have sum : 2 * (s + r) ^ 2 ≤ (e + d) ^ 2 := by
      have h1 : 2 * r ^ 2 ≤ d ^ 2 := by linarith
      have h2 : 2 * s ^ 2 ≤ e ^ 2 := by linarith
      have h3 : 2 * (r * s) ≤ d * e := by
        refine le_of_sq_le_sq ?_ (by positivity)
        nlinarith only [mul_le_mul h1 h2 (by positivity) (sq_nonneg d)]
      nlinarith only [h1, h2, h3]
    have key : 2 * (e - d) ^ 2 ≤ (s - r) ^ 2 := by
      have eq : (e - d) * (e + d) = (s - r) * (s + r) := by linear_combination hr2 - hs2
      have sq : (e - d) ^ 2 * (e + d) ^ 2 = (s - r) ^ 2 * (s + r) ^ 2 := by
        rw [← mul_pow, ← mul_pow, eq]
      refine le_of_mul_le_mul_right ?_ (by positivity : 0 < (e + d) ^ 2)
      calc 2 * (e - d) ^ 2 * (e + d) ^ 2 = (s - r) ^ 2 * (2 * (s + r) ^ 2) := by
            rw [mul_assoc, sq]; ring
        _ ≤ (s - r) ^ 2 * (e + d) ^ 2 := mul_le_mul_of_nonneg_left sum (sq_nonneg _)
    have radius : (Real.sqrt Q - Real.sqrt P) ^ 2 = n * (s - r) ^ 2 := by
      rw [hx, hy, Real.sqrt_mul n.cast_nonneg, Real.sqrt_mul n.cast_nonneg, ← hr, ← hs, ← mul_sub,
        mul_pow, Real.sq_sqrt n.cast_nonneg]
    rw [radius] at radii
    linarith only [radii, mul_le_mul_of_nonneg_left key (n.cast_nonneg : (0 : ℝ) ≤ n)]
  have pair : ∑ i, (b * y i - a * x i) * (y i - x i)
      = (a + b) / 2 * D - (n : ℝ) * (e - d) ^ 2 * (a + b) / 2 := by
    have expand : ∑ i, (b * y i - a * x i) * (y i - x i) = b * Q + a * P - (a + b) * R := by
      simp only [hP, hQ, hR, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [expand, hxy, hx, hy, ha, hb]
    field_simp
    ring
  set c := Real.sqrt (2 * eps) with hc
  have hc0 : 0 < c := Real.sqrt_pos.2 (by linarith)
  have hc2 : c ^ 2 = 2 * eps := Real.sq_sqrt (by linarith)
  have hcd : d ≤ c := Real.le_sqrt_of_sq_le hd2
  have hce : e ≤ c := Real.le_sqrt_of_sq_le he2
  have low : 2 / c ≤ a + b := by
    have h1 : c⁻¹ ≤ a := ha ▸ inv_anti₀ hd hcd
    have h2 : c⁻¹ ≤ b := hb ▸ inv_anti₀ he' hce
    rw [div_eq_mul_inv]; linarith
  have mono : D / (2 * c) ≤ ∑ i, (b * y i - a * x i) * (y i - x i) := by
    have hab : 0 ≤ a + b := le_trans (by positivity) low
    calc D / (2 * c) = 2 / c * (D / 4) := by field_simp; ring
      _ ≤ (a + b) * (D / 4) := mul_le_mul_of_nonneg_right low (by linarith)
      _ ≤ _ := by
          rw [pair]
          linarith [mul_le_mul_of_nonneg_right divisor hab]
  rcases hD0.eq_or_lt with h0 | hpos
  · rw [← h0, zero_div]
    exact Finset.sum_nonneg fun i _ => sq_nonneg _
  have cs' := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => b * y i - a * x i) (fun i => y i - x i)
  rw [← hD] at cs'
  have sq := (pow_le_pow_left₀ (by positivity) mono 2).trans cs'
  refine le_of_mul_le_mul_right ?_ hpos
  calc D / (8 * eps) * D = (D / (2 * c)) ^ 2 := by rw [div_pow, mul_pow, hc2]; field_simp; ring
    _ ≤ _ := sq

theorem floored_divisor_below_floor_identity_holds : floored_divisor_below_floor_identity := by
  intro n eps g x y he
  have stat : ∀ z : Fin n → ℝ, ∑ i, z i ^ 2 = n * (Real.sqrt (meanSquare n z + eps) ^ 2 - eps) := fun z => by
    rw [Real.sq_sqrt (add_nonneg (meanSquare_nonneg n z) he.le), add_sub_cancel_right, meanSquare_eq]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    · have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
      field_simp
  have pos : ∀ z : Fin n → ℝ, 0 < Real.sqrt (meanSquare n z + eps) := fun z =>
    Real.sqrt_pos.2 (add_pos_of_nonneg_of_pos (meanSquare_nonneg n z) he)
  have floor : ∀ z : Fin n → ℝ, eps ≤ Real.sqrt (meanSquare n z + eps) ^ 2 := fun z => by
    rw [Real.sq_sqrt (add_nonneg (meanSquare_nonneg n z) he.le)]
    exact le_add_of_nonneg_left (meanSquare_nonneg n z)
  have diff : meanSquare n (fun i => rmsnormGain eps (fun _ => g) y i - rmsnormGain eps (fun _ => g) x i)
      = g ^ 2 * (∑ i, ((Real.sqrt (meanSquare n y + eps))⁻¹ * y i
          - (Real.sqrt (meanSquare n x + eps))⁻¹ * x i) ^ 2) / n := by
    rw [meanSquare_eq, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [rmsnormGain_apply]
    ring
  have input : meanSquare n (fun i => y i - x i) = (∑ i, (y i - x i) ^ 2) / n := meanSquare_eq _ _
  refine ⟨?_, fun hx => ?_⟩
  · have up := floor_map_upper x y he (pos x) (pos y) rfl rfl (stat x) (stat y) (floor x) (floor y)
    rw [diff, input]
    calc _ ≤ g ^ 2 * ((∑ i, (y i - x i) ^ 2) / eps) / n := by gcongr
      _ = _ := by ring
  have small : ∀ z : Fin n → ℝ, meanSquare n z ≤ eps → Real.sqrt (meanSquare n z + eps) ^ 2 ≤ 2 * eps :=
    fun z hz => by
      rw [Real.sq_sqrt (add_nonneg (meanSquare_nonneg n z) he.le)]
      linarith
  have ms := meanSquare_nonneg n x
  have out : meanSquare n (rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (meanSquare n x / (meanSquare n x + eps)) :=
    (rms_norm_output_identity_holds n eps g x he.le).1
  refine ⟨?_, ?_, fun h i => ⟨rmsnormGain_apply _ _ _ _, ?_, ?_⟩, fun hy => ?_⟩
  · rw [out, mul_div_assoc]
    gcongr
    linarith
  · rw [out, mul_div_assoc]
    gcongr
    linarith
  · rw [abs_div, abs_of_pos (pos x)]
    exact div_le_div_of_nonneg_left (abs_nonneg _) (pos x) (Real.sqrt_le_sqrt (by linarith))
  · rw [abs_div, abs_of_pos (pos x)]
    exact div_le_div_of_nonneg_left (abs_nonneg _) (Real.sqrt_pos.2 he) (Real.sqrt_le_sqrt (by linarith))
  · have low := floor_map_lower x y he (pos x) (pos y) rfl rfl (stat x) (stat y) (floor x) (floor y)
      (small x hx) (small y hy)
    rw [diff, input]
    calc g ^ 2 * ((∑ i, (y i - x i) ^ 2) / n) / (8 * eps)
        = g ^ 2 * ((∑ i, (y i - x i) ^ 2) / (8 * eps)) / n := by ring
      _ ≤ _ := by gcongr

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

theorem l2_norm_output_identity_holds : l2_norm_output_identity := by
  intro n eps g x heps
  have h := Sphere.quadratic_output x (l2normGain eps (fun _ => g) x) _ 1 eps g (sumSq_nonneg n x)
    heps (by rw [div_one, sumSq_eq]) (fun i => by rw [l2normGain_apply, sumSq_eq])
  simp only [div_one] at h
  exact ⟨h.1, h.2, by rw [meanSquare_eq, h.1]⟩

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
