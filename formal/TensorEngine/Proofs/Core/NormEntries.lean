/- What the core's norm-entry conditions (`Core/Attained.lean`'s `structuralHolds`) give the norm's own gain update rows
   (`positivity.NORM_OWN_UPDATE`): the executed op's change is its entries times the gain step, of mean square within 2
   of `rho^2` above the floor (rms; layer with a nonzero centred input) and within `1 + C` of `rho^2 ms(x) / eps` on an
   rms floor, under a flat step `|dg_i| = rho` (a sign update, every gradient entry nonzero; another optimizer's `y dg`
   is trusted, as `gain_delta`'s `x dw`). Per statistic group. The change through the input is at least the input
   change's part orthogonal to the input over the changed divisor `ms(x + d) + eps` (`rmsnorm_change_perp`): the open
   half is a tangential share of that change. -/
import TensorEngine.Core.Attained
import TensorEngine.OpsReal.Norm

namespace TensorEngine.Core.NormEntries

open TensorEngine.Ops TensorEngine.Rules

/-- The conditions as the core decides them: the op's declared statistic (`norm_kind`) and its group's growth. -/
theorem unit_iff (g : Cert.GOp) :
    Cert.structuralHolds g "unit mean-square entries" = true ↔
      Protocol.str g.fields "norm_kind" "-" = "rms" ∨
        Protocol.str g.fields "norm_kind" "-" = "layer" ∧ g.group.any Gradient.grows = true := by
  simp only [Cert.structuralHolds]
  split <;> simp_all

theorem uncentred_iff (g : Cert.GOp) :
    Cert.structuralHolds g "uncentred entries" = true ↔ Protocol.str g.fields "norm_kind" "-" = "rms" := by
  simp [Cert.structuralHolds]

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

/-! ### The change through the input: at least its part orthogonal to the input -/

/-- The part of `d` orthogonal to `x` (`d` itself when `x = 0`). -/
noncomputable def perp {n : ℕ} (x d : Fin n → ℝ) : Fin n → ℝ :=
  fun i => d i - (∑ j, d j * x j) / (∑ j, x j ^ 2) * x i

theorem perp_sq_le {n : ℕ} (x v : Fin n → ℝ) : ∑ i, perp x v i ^ 2 ≤ ∑ i, v i ^ 2 := by
  set s := ∑ j, x j ^ 2
  set p := ∑ j, v j * x j
  have expand : ∑ i, perp x v i ^ 2 = ∑ i, v i ^ 2 - 2 * (p / s) * p + (p / s) ^ 2 * s := by
    calc ∑ i, perp x v i ^ 2 = ∑ i, (v i ^ 2 - 2 * (p / s) * (v i * x i) + (p / s) ^ 2 * x i ^ 2) :=
          Finset.sum_congr rfl fun i _ => by simp only [perp]; ring
      _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [expand]
  rcases (Finset.sum_nonneg fun j _ => sq_nonneg (x j) : 0 ≤ s).eq_or_lt with hs | hs
  · have hs0 : s = 0 := hs.symm
    simp [hs0]
  · have : (p / s) ^ 2 * s - 2 * (p / s) * p = -(p ^ 2 / s) := by field_simp; ring
    have : 0 ≤ p ^ 2 / s := div_nonneg (sq_nonneg p) hs.le
    linarith

theorem meanSquare_smul {n : ℕ} (a : ℝ) (v : Fin n → ℝ) :
    meanSquare n (fun i => a * v i) = a ^ 2 * meanSquare n v := by
  simp only [meanSquare_eq, mul_pow, ← Finset.mul_sum]
  ring

/-- An input-plus-change combination's orthogonal part is the change's. -/
theorem perp_affine {n : ℕ} (x d : Fin n → ℝ) (a b : ℝ) :
    perp x (fun i => a * x i + b * d i) = fun i => b * perp x d i := by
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
    simp [hx]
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
        rw [perp_affine, meanSquare_smul, hRb]
        ring
    _ ≤ _ := by
        rw [hdiff, meanSquare_eq, meanSquare_eq]
        exact div_le_div_of_nonneg_right (perp_sq_le _ _) (Nat.cast_nonneg n)

/-- With a tangential share `c ms(d) <= ms(perp x d)`: the change is at least `c ms(d) / (2 ms(x) + 2 ms(d) + eps)`,
    the relative change `ms(d) / ms(x)` saturating at 1 above the floor, `ms(d) / eps` on it. -/
theorem rmsnorm_change_share {n : ℕ} (eps c : ℝ) (x d : Fin n → ℝ)
    (hb : 0 < meanSquare n (fun i => x i + d i) + eps)
    (hshare : c * meanSquare n d ≤ meanSquare n (perp x d)) :
    c * meanSquare n d / (2 * meanSquare n x + 2 * meanSquare n d + eps)
      ≤ meanSquare n (fun i => rmsnorm eps (fun j => x j + d j) i - rmsnorm eps x i) := by
  have hsum : meanSquare n (fun i => x i + d i) ≤ 2 * meanSquare n x + 2 * meanSquare n d := by
    simp only [meanSquare_eq]
    rw [mul_div_assoc', mul_div_assoc', ← add_div, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (x i - d i)])
      (Nat.cast_nonneg n)
  refine le_trans ?_ (rmsnorm_change_perp eps x d hb)
  exact div_le_div₀ (meanSquare_nonneg n _) hshare hb (by linarith)

/-- A gain bounded below by `gamma` keeps the change: `gamma^2` times the normalised entries' change. -/
theorem rmsnormGain_change {n : ℕ} (eps gamma : ℝ) (G x d : Fin n → ℝ) (hg : ∀ i, gamma ≤ |G i|) (h0 : 0 ≤ gamma) :
    gamma ^ 2 * meanSquare n (fun i => rmsnorm eps (fun j => x j + d j) i - rmsnorm eps x i)
      ≤ meanSquare n (fun i => rmsnormGain eps G (fun j => x j + d j) i - rmsnormGain eps G x i) := by
  simp only [meanSquare_eq, mul_div_assoc']
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have hG : gamma ^ 2 ≤ G i ^ 2 := by rw [← sq_abs (G i)]; exact pow_le_pow_left₀ h0 (hg i) 2
  have : rmsnormGain eps G (fun j => x j + d j) i - rmsnormGain eps G x i
      = (rmsnorm eps (fun j => x j + d j) i - rmsnorm eps x i) * G i := by
    simp only [rmsnormGain]; ring
  rw [this, mul_pow, mul_comm]
  exact mul_le_mul_of_nonneg_left hG (sq_nonneg _)

/-- A layer statistic's change is the rms one's of the centred input and change. -/
theorem layernorm_change {n : ℕ} (eps : ℝ) (x d : Fin n → ℝ) (i : Fin n) :
    layernorm eps (fun j => x j + d j) i - layernorm eps x i
      = rmsnorm eps (fun j => centre n x j + centre n d j) i - rmsnorm eps (centre n x) i := by
  have : centre n (fun j => x j + d j) = fun j => centre n x j + centre n d j := by
    funext j
    simp only [centre_apply, Finset.sum_add_distrib]
    ring
  simp only [layernorm, this]

/-- A flat change `|s_i| = rho` (a sign update acting on a one-hot input) has tangential share at least
    `1 - m1(x)^2 / m2(x)`, `m1` and `m2` the input's mean absolute value and mean square: positive wherever the input's
    entries differ in magnitude (`m1^2 / m2 → 2 / pi` for centred iid Gaussian entries). Tight at `s = rho sign x`. -/
theorem flat_change_share {n : ℕ} (hn : 0 < n) (x s : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |s i| = rho) :
    rho ^ 2 * (1 - (∑ i, |x i|) ^ 2 / (n * ∑ i, x i ^ 2)) ≤ meanSquare n (perp x s) := by
  set q := ∑ j, x j ^ 2
  set p := ∑ j, s j * x j
  have hss : ∑ i, s i ^ 2 = n * rho ^ 2 := by simp [← sq_abs (s _), h]
  have hp : p ^ 2 ≤ rho ^ 2 * (∑ i, |x i|) ^ 2 := by
    have : |p| ≤ rho * ∑ i, |x i| := by
      calc |p| ≤ ∑ i, |s i * x i| := Finset.abs_sum_le_sum_abs _ _
        _ = rho * ∑ i, |x i| := by simp [abs_mul, h, Finset.mul_sum]
    have h0 : 0 ≤ rho := (h ⟨0, by omega⟩).symm ▸ abs_nonneg _
    nlinarith [abs_nonneg p, sq_abs p]
  have expand : ∑ i, perp x s i ^ 2 = ∑ i, s i ^ 2 - 2 * (p / q) * p + (p / q) ^ 2 * q := by
    calc ∑ i, perp x s i ^ 2 = ∑ i, (s i ^ 2 - 2 * (p / q) * (s i * x i) + (p / q) ^ 2 * x i ^ 2) :=
          Finset.sum_congr rfl fun i _ => by simp only [perp]; ring
      _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [meanSquare_eq, expand, hss]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rcases (Finset.sum_nonneg fun j _ => sq_nonneg (x j) : 0 ≤ q).eq_or_lt with hq | hq
  · have hq0 : q = 0 := hq.symm
    simp [hq0, hn'.ne']
  · have key : -2 * (p / q) * p + (p / q) ^ 2 * q = -(p ^ 2 / q) := by field_simp; ring
    rw [show n * rho ^ 2 - 2 * (p / q) * p + (p / q) ^ 2 * q = n * rho ^ 2 - p ^ 2 / q by linarith [key]]
    rw [le_div_iff₀ hn', mul_sub, mul_one, sub_mul]
    have : rho ^ 2 * ((∑ i, |x i|) ^ 2 / (n * q)) * n = rho ^ 2 * (∑ i, |x i|) ^ 2 / q := by
      field_simp
    rw [this]
    have : p ^ 2 / q ≤ rho ^ 2 * (∑ i, |x i|) ^ 2 / q := div_le_div_of_nonneg_right hp hq.le
    linarith

end TensorEngine.Core.NormEntries
