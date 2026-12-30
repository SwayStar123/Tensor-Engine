/- What the core's norm-entry conditions (`Core/NormGroup.lean`'s `structural`) give the norm's own gain update rows
   (`positivity.NORM_OWN_UPDATE`): the executed op's change is its entries times the gain step, of mean square within 2
   of `rho^2` above the floor (rms; layer with a nonzero centred input) and within `1 + C` of `rho^2 ms(x) / eps` on an
   rms floor, under a flat step `|dg_i| = rho` (a sign update, every gradient entry nonzero; another optimizer's `y dg`
   is trusted, as `gain_delta`'s `x dw`). Per statistic group. The change through the input is at least the input
   change's part orthogonal to the input over the changed divisor `ms(x + d) + eps` (`rmsnorm_change_perp`): the open
   half is a tangential share of that change. -/
import TensorEngine.Core.NormGroup
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.ElementwiseBasic

namespace TensorEngine.Core.NormEntries

open TensorEngine.Ops TensorEngine.Rules

/-- The conditions as the core decides them: the op's declared statistic (`norm_kind`) and its group's growth. -/
theorem unitEntries_iff (g : Cert.GOp) :
    Cert.unitEntries g = true ↔
      Protocol.str g.fields "norm_kind" "-" = "rms" ∨
        Protocol.str g.fields "norm_kind" "-" = "layer" ∧ g.group.any Gradient.grows = true := by
  unfold Cert.unitEntries
  split <;> simp_all

theorem unit_iff (c : Cert.Cert) (g : Cert.GOp) :
    Cert.structural c g "unit mean-square entries" = some [] ↔
      Protocol.str g.fields "norm_kind" "-" = "rms" ∨
        Protocol.str g.fields "norm_kind" "-" = "layer" ∧ g.group.any Gradient.grows = true := by
  rw [← unitEntries_iff]
  cases h : Cert.unitEntries g <;> simp [Cert.structural, h]

theorem uncentred_iff (c : Cert.Cert) (g : Cert.GOp) :
    Cert.structural c g "uncentred entries" = some [] ↔ Protocol.str g.fields "norm_kind" "-" = "rms" := by
  simp [Cert.structural, Cert.uncentredEntries]

/-- A gain step `dg` changes the rms norm's output by its normalised entries times `dg`, exactly. -/
theorem rmsnormGain_own_update {n : ℕ} (eps : ℝ) (g dg x : Fin n → ℝ) (i : Fin n) :
    rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i = rmsnorm eps x i * dg i := by
  simp only [rmsnormGain_apply, rmsnorm_apply]
  ring

/-- A flat step acting entrywise scales the mean square by `rho^2`: nothing to cancel. -/
theorem flat_step_ms {n : ℕ} (y dg : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho) :
    meanSquare n (fun i => y i * dg i) = rho ^ 2 * meanSquare n y := by
  simp only [meanSquare_eq, mul_pow, ← sq_abs (dg _), h, ← Finset.sum_mul]
  ring

theorem rmsnorm_ms {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (h : 0 < meanSquare n x + eps) :
    meanSquare n (rmsnorm eps x) = meanSquare n x / (meanSquare n x + eps) := by
  have hs : Real.sqrt (meanSquare n x + eps) ^ 2 = meanSquare n x + eps := Real.sq_sqrt h.le
  rw [meanSquare_eq n (rmsnorm eps x)]
  simp only [rmsnorm_apply, div_pow, hs, ← Finset.sum_div]
  rw [meanSquare_eq]
  ring

/-- The own update's mean square under a flat step. -/
theorem rmsnormGain_own_update_ms {n : ℕ} (eps : ℝ) (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (hs : 0 < meanSquare n x + eps) :
    meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i)
      = rho ^ 2 * (meanSquare n x / (meanSquare n x + eps)) := by
  simp only [rmsnormGain_own_update]
  rw [flat_step_ms _ _ h, rmsnorm_ms eps x hs]

/-- An rms statistic above its floor: the own update's mean square is `rho^2` within 2. -/
theorem rmsnormGain_own_update_unit {n : ℕ} (eps : ℝ) (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (he : 0 ≤ eps) (hx : 0 < meanSquare n x) (habove : eps ≤ meanSquare n x) :
    rho ^ 2 / 2 ≤ meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i) ∧
      meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i) ≤ rho ^ 2 := by
  have hs : 0 < meanSquare n x + eps := by linarith
  rw [rmsnormGain_own_update_ms eps g dg x h hs]
  have hr := sq_nonneg rho
  constructor
  · rw [div_le_iff₀ two_pos, mul_assoc]
    exact le_mul_of_one_le_right hr (by rw [div_mul_eq_mul_div, le_div_iff₀ hs]; linarith)
  · exact mul_le_of_le_one_right hr ((div_le_one hs).mpr (by linarith))

/-- A layer statistic (the rms one of the centred input) above its floor: likewise. -/
theorem layernormGain_own_update_unit {n : ℕ} (eps : ℝ) (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (he : 0 ≤ eps) (hx : 0 < meanSquare n (centre n x)) (habove : eps ≤ meanSquare n (centre n x)) :
    rho ^ 2 / 2 ≤ meanSquare n (fun i => layernormGain eps (fun j => g j + dg j) x i - layernormGain eps g x i) ∧
      meanSquare n (fun i => layernormGain eps (fun j => g j + dg j) x i - layernormGain eps g x i) ≤ rho ^ 2 :=
  rmsnormGain_own_update_unit eps g dg (centre n x) h he hx habove

/-- An rms statistic on its floor `ms(x) <= C eps`: the own update has the scale `rho^2 ms(x) / eps`, within `1 + C`. -/
theorem rmsnormGain_own_update_floor {n : ℕ} (eps C : ℝ) (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (he : 0 < eps) (hfloor : meanSquare n x ≤ C * eps) :
    rho ^ 2 * meanSquare n x / ((1 + C) * eps)
        ≤ meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i) ∧
      meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i)
        ≤ rho ^ 2 * meanSquare n x / eps := by
  have hm := meanSquare_nonneg n x
  have hs : 0 < meanSquare n x + eps := by linarith
  have hr : 0 ≤ rho ^ 2 * meanSquare n x := mul_nonneg (sq_nonneg _) hm
  rw [rmsnormGain_own_update_ms eps g dg x h hs, ← mul_div_assoc]
  constructor
  · exact div_le_div_of_nonneg_left hr hs (by nlinarith)
  · exact div_le_div_of_nonneg_left hr he (by linarith)

/-! ### The change through the input (rows `('norm', 'delta', 'rms_norm_output', ...)`, open: a tangential share) -/

/-- The part of `d` orthogonal to `x` (`d` itself when `x = 0`). -/
noncomputable def perp {n : ℕ} (x d : Fin n → ℝ) : Fin n → ℝ :=
  fun i => d i - (∑ j, d j * x j) / (∑ j, x j ^ 2) * x i

theorem perp_sq {n : ℕ} (x v : Fin n → ℝ) :
    ∑ i, perp x v i ^ 2 = ∑ i, v i ^ 2 - (∑ j, v j * x j) ^ 2 / ∑ j, x j ^ 2 := by
  set s := ∑ j, x j ^ 2
  set p := ∑ j, v j * x j
  calc ∑ i, perp x v i ^ 2 = ∑ i, (v i ^ 2 - 2 * (p / s) * (v i * x i) + (p / s) ^ 2 * x i ^ 2) :=
        Finset.sum_congr rfl fun i _ => by simp only [perp]; ring
    _ = ∑ i, v i ^ 2 - 2 * (p / s) * p + (p / s) ^ 2 * s := by
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    _ = _ := by
        rcases eq_or_ne s 0 with hs | hs
        · simp [hs]
        · field_simp
          ring

theorem perp_sq_le {n : ℕ} (x v : Fin n → ℝ) : ∑ i, perp x v i ^ 2 ≤ ∑ i, v i ^ 2 := by
  rw [perp_sq]
  have : (0 : ℝ) ≤ ∑ j, x j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg (x j)
  linarith [div_nonneg (sq_nonneg (∑ j, v j * x j)) this]

/-- An input-plus-change combination's orthogonal part is the change's. -/
theorem perp_affine {n : ℕ} (x d : Fin n → ℝ) (a b : ℝ) :
    perp x (fun i => a * x i + b * d i) = fun i => perp x d i * b := by
  set s := ∑ j, x j ^ 2
  have hsum : ∑ j, (a * x j + b * d j) * x j = a * s + b * ∑ j, d j * x j := by
    show _ = a * (∑ j, x j ^ 2) + _
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  funext i
  simp only [perp, hsum]
  rcases (Finset.sum_nonneg fun j _ => sq_nonneg (x j) : 0 ≤ s).eq_or_lt with hs | hs
  · have hx : x i = 0 := pow_eq_zero_iff two_ne_zero |>.mp <|
      (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (x j)).mp hs.symm i (Finset.mem_univ i)
    simp [hx, mul_comm]
  · field_simp
    ring

/-- The rms norm's change under an input change `d` is at least `d`'s part orthogonal to `x`, over the changed
    divisor: `ms(perp x d) / (ms(x + d) + eps)`, for every `eps`. -/
theorem rmsnorm_change_perp {n : ℕ} (eps : ℝ) (x d : Fin n → ℝ)
    (hb : 0 < meanSquare n (fun i => x i + d i) + eps) :
    meanSquare n (perp x d) / (meanSquare n (fun i => x i + d i) + eps)
      ≤ meanSquare n (fun i => rmsnorm eps (fun j => x j + d j) i - rmsnorm eps x i) := by
  set Rb := Real.sqrt (meanSquare n (fun i => x i + d i) + eps)
  set Ra := Real.sqrt (meanSquare n x + eps)
  have hdiff : (fun i => rmsnorm eps (fun j => x j + d j) i - rmsnorm eps x i)
      = fun i => (1 / Rb - 1 / Ra) * x i + 1 / Rb * d i := by
    funext i
    simp only [rmsnorm_apply, Rb, Ra]
    ring
  have hRb : (1 / Rb) ^ 2 = 1 / (meanSquare n (fun i => x i + d i) + eps) := by
    rw [div_pow, one_pow, Real.sq_sqrt hb.le]
  calc meanSquare n (perp x d) / (meanSquare n (fun i => x i + d i) + eps)
      = meanSquare n (perp x (fun i => (1 / Rb - 1 / Ra) * x i + 1 / Rb * d i)) := by
        rw [perp_affine, meanSquare_const_mul, hRb]
        ring
    _ ≤ _ := by
        rw [hdiff, meanSquare_eq, meanSquare_eq]
        exact div_le_div_of_nonneg_right (perp_sq_le _ _) (Nat.cast_nonneg n)

/-- With a tangential share `c ms(d) <= ms(perp x d)`: at least `c ms(d) / (2 ms(x) + 2 ms(d) + eps)`. -/
theorem rmsnorm_change_share {n : ℕ} (eps c : ℝ) (x d : Fin n → ℝ)
    (hb : 0 < meanSquare n (fun i => x i + d i) + eps)
    (hshare : c * meanSquare n d ≤ meanSquare n (perp x d)) :
    c * meanSquare n d / (2 * meanSquare n x + 2 * meanSquare n d + eps)
      ≤ meanSquare n (fun i => rmsnorm eps (fun j => x j + d j) i - rmsnorm eps x i) := by
  have := meanSquare_add_le x d
  exact le_trans (div_le_div₀ (meanSquare_nonneg n _) hshare hb (by linarith)) (rmsnorm_change_perp eps x d hb)

/-- A gain bounded below by `gamma` keeps the change: `gamma^2` times the normalised entries' change. -/
theorem rmsnormGain_change {n : ℕ} (eps gamma : ℝ) (G x d : Fin n → ℝ) (hg : ∀ i, gamma ≤ |G i|) (h0 : 0 ≤ gamma) :
    gamma ^ 2 * meanSquare n (fun i => rmsnorm eps (fun j => x j + d j) i - rmsnorm eps x i)
      ≤ meanSquare n (fun i => rmsnormGain eps G (fun j => x j + d j) i - rmsnormGain eps G x i) := by
  have : (fun i => rmsnormGain eps G (fun j => x j + d j) i - rmsnormGain eps G x i)
      = fun i => (rmsnorm eps (fun j => x j + d j) i - rmsnorm eps x i) * G i := by
    funext i
    simp only [rmsnormGain]
    ring
  rw [this]
  exact (meanSquare_mul_bounds _ 0 _ G).1 fun i => by rw [← sq_abs (G i)]; nlinarith [hg i]

/-- A layer statistic's change is the rms one's of the centred input and change. -/
theorem layernorm_change {n : ℕ} (eps : ℝ) (x d : Fin n → ℝ) (i : Fin n) :
    layernorm eps (fun j => x j + d j) i - layernorm eps x i
      = rmsnorm eps (fun j => centre n x j + centre n d j) i - rmsnorm eps (centre n x) i := by
  have : centre n (fun j => x j + d j) = fun j => centre n x j + centre n d j := by
    funext j
    simp only [centre_apply, Finset.sum_add_distrib]
    ring
  simp only [layernorm, this]

/-- A flat change `|s_i| = rho` (a sign update on a one-hot input) has tangential share at least `1 - m1(x)^2 / m2(x)`
    (mean absolute value, mean square): positive wherever the entries differ in magnitude, `1 - 2 / pi` in the limit for
    centred iid Gaussian entries. -/
theorem flat_change_share {n : ℕ} (hn : 0 < n) (x s : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |s i| = rho) :
    rho ^ 2 * (1 - (∑ i, |x i|) ^ 2 / (n * ∑ i, x i ^ 2)) ≤ meanSquare n (perp x s) := by
  set q := ∑ j, x j ^ 2
  set p := ∑ j, s j * x j
  have hss : ∑ i, s i ^ 2 = n * rho ^ 2 := by simp [← sq_abs (s _), h]
  have hp : p ^ 2 ≤ rho ^ 2 * (∑ i, |x i|) ^ 2 := by
    have : |p| ≤ rho * ∑ i, |x i| := by
      calc |p| ≤ ∑ i, |s i * x i| := Finset.abs_sum_le_sum_abs _ _
        _ = rho * ∑ i, |x i| := by simp [abs_mul, h, Finset.mul_sum]
    have h0 : 0 ≤ rho := (h ⟨0, hn⟩).symm ▸ abs_nonneg _
    nlinarith [abs_nonneg p, sq_abs p]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [meanSquare_eq, perp_sq, hss, le_div_iff₀ hn', mul_sub, mul_one, sub_mul,
    show rho ^ 2 * ((∑ i, |x i|) ^ 2 / (n * q)) * n = rho ^ 2 * (∑ i, |x i|) ^ 2 / q by
      rcases eq_or_ne q 0 with hq | hq
      · simp [hq]
      · field_simp]
  linarith [div_le_div_of_nonneg_right hp (Finset.sum_nonneg fun j _ => sq_nonneg (x j) : 0 ≤ q)]

end TensorEngine.Core.NormEntries
