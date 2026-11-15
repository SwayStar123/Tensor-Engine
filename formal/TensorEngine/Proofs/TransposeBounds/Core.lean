/- Hilbert-space cores of the P39 transposed-use bounds (`tensor_engine/claims/transpose_bounds.py`): the ordered
   sandwich, the unordered bounds, and the radial-share bounds of a norm's output gradient. In the width limit the
   space is L² of the limit row map's Gaussians; these are the algebraic steps once the limit row map has supplied
   the orthogonality hypotheses. -/
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Sqrt

open scoped RealInnerProductSpace
open Finset

namespace TensorEngine.TransposeBounds

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The share of `z` along `y`, cos²(z, y) (`x / 0 = 0`). -/
noncomputable def share (y z : E) : ℝ := ⟪z, y⟫ ^ 2 / (‖z‖ ^ 2 * ‖y‖ ^ 2)

lemma share_nonneg (y z : E) : 0 ≤ share y z := by
  unfold share; positivity

lemma cs_sq (x y : E) : ⟪x, y⟫ ^ 2 ≤ ‖x‖ ^ 2 * ‖y‖ ^ 2 := by
  have h := real_inner_mul_inner_self_le x y
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at h
  nlinarith

lemma sum_coef_sq_le {ι : Type*} [Fintype ι] {ξ : ι → E} (hξ : Orthonormal ℝ ξ) (X : E) :
    ∑ t, ⟪ξ t, X⟫ ^ 2 ≤ ‖X‖ ^ 2 := by
  have := hξ.sum_inner_products_le (s := univ) X
  simpa [Real.norm_eq_abs, sq_abs] using this

lemma norm_sum_smul_sq {ι : Type*} [Fintype ι] {v : ι → E} (hv : Orthonormal ℝ v) (c : ι → ℝ) :
    ‖∑ t, c t • v t‖ ^ 2 = ∑ t, c t ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, hv.inner_sum c c univ]
  simp [sq]

lemma norm_sub_proj_sq {ι : Type*} [Fintype ι] {ξ : ι → E} (hξ : Orthonormal ℝ ξ) (X : E) :
    ‖X - ∑ t, ⟪ξ t, X⟫ • ξ t‖ ^ 2 = ‖X‖ ^ 2 - ∑ t, ⟪ξ t, X⟫ ^ 2 := by
  rw [norm_sub_sq_real, norm_sum_smul_sq hξ, inner_sum]
  simp only [inner_smul_right, real_inner_comm X]
  simp [sq]; ring

lemma inner_sum_smul_zero {ι : Type*} [Fintype ι] (H : E) (v : ι → E) (c : ι → ℝ)
    (h : ∀ t, ⟪H, v t⟫ = 0) : ⟪H, ∑ t, c t • v t⟫ = 0 := by
  rw [inner_sum]; simp [inner_smul_right, h]

/-- Ordered transposed use: Z = H + ρ Σ ⟪ξ t, X⟫ dir t, H ⟂ dir, ‖H‖² = ρ ‖X‖². -/
theorem sandwich {ι : Type*} [Fintype ι] (ξ dir : ι → E) (X H : E) (ρ : ℝ)
    (hξ : Orthonormal ℝ ξ) (hd : Orthonormal ℝ dir) (hH : ∀ t, ⟪H, dir t⟫ = 0)
    (hHn : ‖H‖ ^ 2 = ρ * ‖X‖ ^ 2) :
    ‖H + ρ • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 = ρ * ‖X‖ ^ 2 + ρ ^ 2 * ∑ t, ⟪ξ t, X⟫ ^ 2 ∧
    ∑ t, ⟪ξ t, X⟫ ^ 2 ≤ ‖X‖ ^ 2 ∧
    ρ * ‖X‖ ^ 2 ≤ ‖H + ρ • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 ∧
    ‖H + ρ • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 ≤ ρ * (1 + ρ) * ‖X‖ ^ 2 ∧
    (0 < ρ →
      (ρ • ∑ t, ⟪ξ t, X⟫ • dir t = 0 ↔ ∀ t, ⟪ξ t, X⟫ = 0) ∧
      (‖H + ρ • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 = ρ * ‖X‖ ^ 2 ↔ ∀ t, ⟪ξ t, X⟫ = 0) ∧
      (‖H + ρ • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 = ρ * (1 + ρ) * ‖X‖ ^ 2 ↔ X = ∑ t, ⟪ξ t, X⟫ • ξ t)) := by
  set P := ∑ t, ⟪ξ t, X⟫ ^ 2 with hP
  have hD : ‖ρ • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 = ρ ^ 2 * P := by
    rw [norm_smul, mul_pow, norm_sum_smul_sq hd, Real.norm_eq_abs, sq_abs]
  have hHD : ⟪H, ρ • ∑ t, ⟪ξ t, X⟫ • dir t⟫ = 0 := by
    rw [inner_smul_right, inner_sum_smul_zero H dir _ hH, mul_zero]
  have hZ : ‖H + ρ • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 = ρ * ‖X‖ ^ 2 + ρ ^ 2 * P := by
    rw [norm_add_sq_real, hHD, hD, hHn]; ring
  have hB : P ≤ ‖X‖ ^ 2 := sum_coef_sq_le hξ X
  have hP0 : 0 ≤ P := by positivity
  have hzero : P = 0 ↔ ∀ t, ⟪ξ t, X⟫ = 0 := by
    rw [hP, Finset.sum_eq_zero_iff_of_nonneg (fun t _ => sq_nonneg _)]
    simp
  refine ⟨hZ, hB, by rw [hZ]; nlinarith, by rw [hZ]; nlinarith, fun hρ' => ⟨?_, ?_, ?_⟩⟩
  · constructor
    · intro h0
      have h2 := hD
      rw [h0, norm_zero] at h2
      rcases mul_eq_zero.mp (by linarith : ρ ^ 2 * P = 0) with h | h
      · exact absurd (pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h) hρ'.ne'
      · exact hzero.mp h
    · intro h; simp [h]
  · rw [hZ, ← hzero]
    constructor
    · intro h
      have : ρ ^ 2 * P = 0 := by linarith
      rcases mul_eq_zero.mp this with h | h
      · exact absurd (pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h) hρ'.ne'
      · exact h
    · intro h; rw [h]; ring
  · rw [hZ]
    have hres := norm_sub_proj_sq hξ X
    constructor
    · intro h
      have hPQ : P = ‖X‖ ^ 2 := by
        have : ρ ^ 2 * (P - ‖X‖ ^ 2) = 0 := by linarith
        rcases mul_eq_zero.mp this with h | h
        · exact absurd (pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h) hρ'.ne'
        · linarith
      have : ‖X - ∑ t, ⟪ξ t, X⟫ • ξ t‖ ^ 2 = 0 := by rw [hres, ← hP, hPQ, sub_self]
      exact sub_eq_zero.mp (norm_eq_zero.mp (pow_eq_zero_iff (n := 2) (by norm_num) |>.mp this))
    · intro h
      have : ‖X - ∑ t, ⟪ξ t, X⟫ • ξ t‖ ^ 2 = 0 := by rw [← h, sub_self, norm_zero]; norm_num
      rw [hres, ← hP] at this
      have hPQ : P = ‖X‖ ^ 2 := by linarith
      rw [hPQ]; ring

/-- Any order of uses: Z = H + √(q h) Σ ⟪ξ t, X⟫ dir t with ‖H‖² = q ‖X‖² and no orthogonality. -/
theorem unordered {ι : Type*} [Fintype ι] (ξ dir : ι → E) (X H : E) (q h : ℝ)
    (hξ : Orthonormal ℝ ξ) (hd : Orthonormal ℝ dir) (hq : 0 ≤ q) (hh : 0 ≤ h)
    (hHn : ‖H‖ ^ 2 = q * ‖X‖ ^ 2) :
    q * max (1 - √h) 0 ^ 2 * ‖X‖ ^ 2 ≤ ‖H + √(q * h) • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 ∧
    ‖H + √(q * h) • ∑ t, ⟪ξ t, X⟫ • dir t‖ ^ 2 ≤ q * (1 + √h) ^ 2 * ‖X‖ ^ 2 := by
  set D := √(q * h) • ∑ t, ⟪ξ t, X⟫ • dir t
  have hDsq : ‖D‖ ^ 2 ≤ (√q * √h * ‖X‖) ^ 2 := by
    have e : ‖D‖ ^ 2 = q * h * ∑ t, ⟪ξ t, X⟫ ^ 2 := by
      rw [norm_smul, mul_pow, norm_sum_smul_sq hd, Real.norm_eq_abs, sq_abs,
        Real.sq_sqrt (mul_nonneg hq hh)]
    rw [e, mul_pow, mul_pow, Real.sq_sqrt hq, Real.sq_sqrt hh]
    exact mul_le_mul_of_nonneg_left (sum_coef_sq_le hξ X) (mul_nonneg hq hh)
  have hDle : ‖D‖ ≤ √q * √h * ‖X‖ :=
    (pow_le_pow_iff_left₀ (norm_nonneg D) (by positivity) two_ne_zero).mp hDsq
  have hHe : ‖H‖ = √q * ‖X‖ := by
    rw [← Real.sqrt_sq (norm_nonneg H), hHn, Real.sqrt_mul hq, Real.sqrt_sq (norm_nonneg X)]
  have hsq : ∀ a b : ℝ, 0 ≤ a → a ≤ b → a ^ 2 ≤ b ^ 2 := fun a b ha hab => pow_le_pow_left₀ ha hab 2
  constructor
  · rcases le_total (1 - √h) 0 with hneg | hpos
    · rw [max_eq_right hneg]; simp
    · rw [max_eq_left hpos]
      have hlow : √q * (1 - √h) * ‖X‖ ≤ ‖H + D‖ := by
        have := norm_sub_norm_le H (-D)
        rw [sub_neg_eq_add, norm_neg] at this
        nlinarith
      have := hsq _ _ (by positivity) hlow
      rw [mul_pow, mul_pow, Real.sq_sqrt hq] at this
      linarith
  · have hup : ‖H + D‖ ≤ √q * (1 + √h) * ‖X‖ := by
      have := norm_add_le H D
      nlinarith
    have := hsq _ _ (norm_nonneg _) hup
    rw [mul_pow, mul_pow, Real.sq_sqrt hq] at this
    linarith

/-- The separated bound (P39, Q3): a Gaussian part `H` orthogonal to `y` and to the correction `D`. -/
theorem radial_separated (y H D : E) (R : ℝ) (hR : 0 ≤ R) (hy : ⟪H, y⟫ = 0) (hd : ⟪H, D⟫ = 0)
    (hn : ‖D‖ ^ 2 ≤ R * ‖H‖ ^ 2) : share y (H + D) ≤ R / (1 + R) := by
  unfold share
  have hin : ⟪H + D, y⟫ = ⟪D, y⟫ := by rw [inner_add_left, hy, zero_add]
  have hnorm : ‖H + D‖ ^ 2 = ‖H‖ ^ 2 + ‖D‖ ^ 2 := by rw [norm_add_sq_real, hd]; ring
  have hcs : ⟪D, y⟫ ^ 2 ≤ ‖D‖ ^ 2 * ‖y‖ ^ 2 := cs_sq D y
  rw [hin, hnorm]
  rcases eq_or_lt_of_le (by positivity : (0 : ℝ) ≤ (‖H‖ ^ 2 + ‖D‖ ^ 2) * ‖y‖ ^ 2) with h0 | h0
  · rw [← h0, div_zero]; positivity
  · rw [div_le_div_iff₀ h0 (by linarith)]
    have hy2 : 0 ≤ ‖y‖ ^ 2 := by positivity
    nlinarith [mul_le_mul_of_nonneg_right hn hy2, mul_le_mul_of_nonneg_left hcs (by linarith : 0 ≤ 1 + R)]

/-- The step of the radial product bound (P39, Lemma 3.2): adding a consumer whose Gaussian part `a` is orthogonal
to `y`, to the earlier gradient `x` and to its own correction `d`, with ‖d‖² ≤ ρ ‖a‖². -/
theorem radial_step (y x d a : E) (ρ : ℝ) (hρ : 0 < ρ) (hay : ⟪a, y⟫ = 0) (hax : ⟪a, x⟫ = 0)
    (had : ⟪a, d⟫ = 0) (hd : ‖d‖ ^ 2 ≤ ρ * ‖a‖ ^ 2) :
    share y (x + d + a) ≤ (ρ + share y x) / (1 + ρ) := by
  have h1 : 0 < 1 + ρ := by linarith
  have hs0 : 0 ≤ share y x := share_nonneg y x
  rcases eq_or_lt_of_le (by positivity : (0 : ℝ) ≤ ‖y‖ ^ 2) with hy0 | hy
  · have : share y (x + d + a) = 0 := by unfold share; rw [← hy0, mul_zero, div_zero]
    rw [this]; positivity
  rcases eq_or_lt_of_le (by positivity : (0 : ℝ) ≤ ‖x‖ ^ 2) with hx0 | hx
  · have hx : x = 0 := norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp hx0.symm)
    subst hx
    have : share y (0 : E) = 0 := by simp [share]
    rw [this, add_zero, zero_add, add_comm]
    exact radial_separated y a d ρ hρ.le hay had hd
  set n := ‖y‖ ^ 2 with hn_def
  set X2 := ‖x‖ ^ 2
  set A := ⟪x, y⟫
  set B := ⟪d, y⟫
  have hA : A ^ 2 ≤ X2 * n := cs_sq x y
  have hin : ⟪x + d + a, y⟫ = A + B := by
    rw [inner_add_left, inner_add_left, hay, add_zero]
  have hZ : ‖x + d + a‖ ^ 2 = ‖x + d‖ ^ 2 + ‖a‖ ^ 2 := by
    rw [norm_add_sq_real, real_inner_comm, inner_add_right, hax, had]; ring
  -- completing the square: 0 ≤ ‖(1 + ρ) (n d - B y) + ρ (n x - A y)‖²
  have hw := sq_nonneg ‖(1 + ρ) • (n • d - B • y) + ρ • (n • x - A • y)‖
  rw [norm_add_sq_real, norm_smul, norm_smul, mul_pow, mul_pow, norm_sub_sq_real, norm_sub_sq_real,
    norm_smul, norm_smul, norm_smul, norm_smul] at hw
  simp only [real_inner_smul_left, real_inner_smul_right, inner_sub_left, inner_sub_right, Real.norm_eq_abs,
    sq_abs, mul_pow, real_inner_self_eq_norm_sq, real_inner_comm x y,
    real_inner_comm x d, ← hn_def] at hw
  have hxd : ‖x + d‖ ^ 2 = X2 + 2 * ⟪x, d⟫ + ‖d‖ ^ 2 := norm_add_sq_real x d
  have hdd : ‖d‖ ^ 2 ≤ ρ * ‖a‖ ^ 2 := hd
  set Z2 := ‖x + d + a‖ ^ 2
  -- ρ (1 + ρ) n Z2 ≥ ρ (1 + ρ) (A + B)² + ρ (X2 n - A²) + (1 + ρ) B²
  have hT : ρ * (1 + ρ) * (A + B) ^ 2 + ρ * (X2 * n - A ^ 2) + (1 + ρ) * B ^ 2 ≤ ρ * (1 + ρ) * (Z2 * n) := by
    have hnT : n * (ρ * (1 + ρ) * (n * ‖x + d‖ ^ 2) + (1 + ρ) * (n * ‖d‖ ^ 2)
        - (ρ * (1 + ρ) * (A + B) ^ 2 + ρ * (X2 * n - A ^ 2) + (1 + ρ) * B ^ 2)) ≥ 0 := by
      rw [hxd]; nlinarith [hw]
    have hpos : 0 ≤ ρ * (1 + ρ) * (n * ‖x + d‖ ^ 2) + (1 + ρ) * (n * ‖d‖ ^ 2)
        - (ρ * (1 + ρ) * (A + B) ^ 2 + ρ * (X2 * n - A ^ 2) + (1 + ρ) * B ^ 2) :=
      nonneg_of_mul_nonneg_right (by linarith) hy
    have : (1 + ρ) * (n * ‖d‖ ^ 2) ≤ (1 + ρ) * (n * (ρ * ‖a‖ ^ 2)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hdd hy.le) h1.le
    rw [hZ]; nlinarith
  have hc : 0 ≤ ρ * (X2 * n) + A ^ 2 := by positivity
  have key : (A + B) ^ 2 * (1 + ρ) * (X2 * n) ≤ (ρ * (X2 * n) + A ^ 2) * (Z2 * n) := by
    have hr : 0 < ρ * (1 + ρ) := by positivity
    refine le_of_mul_le_mul_left ?_ hr
    nlinarith [mul_le_mul_of_nonneg_left hT hc, sq_nonneg ((1 + ρ) * A * B - ρ * (X2 * n - A ^ 2))]
  have hXn : 0 < X2 * n := mul_pos hx hy
  unfold share
  rw [hin]
  rcases eq_or_lt_of_le (by positivity : (0 : ℝ) ≤ Z2 * n) with hz0 | hz
  · rw [← hz0, div_zero]; positivity
  rw [div_le_div_iff₀ hz h1, show (ρ + A ^ 2 / (X2 * n)) = (ρ * (X2 * n) + A ^ 2) / (X2 * n) by
    field_simp, div_mul_eq_mul_div, le_div_iff₀ hXn]
  linarith

/-- The radial product bound (P39, Theorem 3.1), consumers ordered by their first transposed use. -/
theorem radial_product (J : ℕ) (y : E) (H D : ℕ → E) (ρ : ℕ → ℝ)
    (h : ∀ j < J, 0 < ρ j ∧ ⟪H j, y⟫ = 0 ∧ ⟪H j, D j⟫ = 0 ∧ ⟪H j, ∑ i ∈ range j, (H i + D i)⟫ = 0 ∧
      ‖D j‖ ^ 2 ≤ ρ j * ‖H j‖ ^ 2) :
    share y (∑ i ∈ range J, (H i + D i)) ≤ 1 - ∏ i ∈ range J, (1 + ρ i)⁻¹ := by
  induction J with
  | zero => simp [share]
  | succ J ih =>
    obtain ⟨hρ, hy, hd, hx, hn⟩ := h J (Nat.lt_succ_self J)
    have ih := ih fun j hj => h j (Nat.lt_succ_of_lt hj)
    rw [sum_range_succ, prod_range_succ, show ∀ x : E, x + (H J + D J) = x + D J + H J from
      fun x => by abel]
    refine (radial_step y _ (D J) (H J) (ρ J) hρ hy hx hd hn).trans ?_
    have h1 : 0 < 1 + ρ J := by linarith
    rw [div_le_iff₀ h1]
    have : (∏ i ∈ range J, (1 + ρ i)⁻¹) * (1 + ρ J)⁻¹ * (1 + ρ J) = ∏ i ∈ range J, (1 + ρ i)⁻¹ := by
      field_simp
    nlinarith

/-! Witnesses, in ℝ⁴ with its standard basis `e`. -/

/-- The standard basis of ℝ⁴. -/
noncomputable def e (i : Fin 4) : EuclideanSpace ℝ (Fin 4) := EuclideanSpace.single i 1

lemma inner_e (i j : Fin 4) : ⟪e i, e j⟫ = if i = j then 1 else 0 := by
  simp [e, EuclideanSpace.inner_single_left, PiLp.single_apply]

lemma orthonormal_e (i : Fin 4) : Orthonormal ℝ (fun _ : Fin 1 => e i) := by
  rw [orthonormal_iff_ite]; intro j k; fin_cases j; fin_cases k; rw [inner_e]; simp

/-- A configuration with the hypotheses' shape at ρ = 4 (P39 reads it as the loss |W y|² / 2's limit; not
formalised): y = e0, the forward Gaussian ξ = e1 (X = the forward output), the
transposed use's fresh Gaussian e2. The upper end: the Z-dot term's mean square is ρ times the CLT term's. -/
theorem sandwich_witness :
    Orthonormal ℝ (fun _ : Fin 1 => e 1) ∧ Orthonormal ℝ (fun _ : Fin 1 => e 0) ∧
    (∀ _ : Fin 1, ⟪(2 : ℝ) • e 2, e 0⟫ = 0) ∧ ‖(2 : ℝ) • e 2‖ ^ 2 = 4 * ‖e 1‖ ^ 2 ∧ ‖e 1‖ = 1 ∧
    ‖(4 : ℝ) • ∑ _t : Fin 1, ⟪e 1, e 1⟫ • e 0‖ ^ 2 = 4 * ‖(2 : ℝ) • e 2‖ ^ 2 ∧
    ‖(2 : ℝ) • e 2 + (4 : ℝ) • ∑ _t : Fin 1, ⟪e 1, e 1⟫ • e 0‖ ^ 2 = 4 * (1 + 4) * ‖e 1‖ ^ 2 := by
  refine ⟨orthonormal_e 1, orthonormal_e 0, ?_, ?_, ?_, ?_, ?_⟩
  all_goals try simp only [← real_inner_self_eq_norm_sq, Fin.sum_univ_one, inner_add_left, inner_add_right,
    real_inner_smul_left, real_inner_smul_right, inner_e]
  all_goals first
    | done
    | (simp (config := { decide := true }) [e] <;> norm_num)

/-- A configuration with the hypotheses' shape (P39 reads it as the limit of its out-of-order program, square W:
x0 = Wᵀ1, h = W x0, the transposed use on X = h - c; not formalised), basis
1 = e0, the uses' Gaussians e1, e2, e3: the forward use's Gaussian e2 and input direction e1, X = (1 - c) e0 + e2, its
Gaussian part H = (1 - c) e1 + e3. c = 2 cancels the CLT size to half; c = 0 gives 5/2, above the ordered 1 + ρ = 2. -/
theorem unordered_witness (c : ℝ) :
    Orthonormal ℝ (fun _ : Fin 1 => e 2) ∧ Orthonormal ℝ (fun _ : Fin 1 => e 1) ∧
    ‖(1 - c) • e 1 + e 3‖ ^ 2 = 1 * ‖(1 - c) • e 0 + e 2‖ ^ 2 ∧
    ‖(1 - c) • e 1 + e 3 + √(1 * 1) • ∑ _t : Fin 1, ⟪e 2, (1 - c) • e 0 + e 2⟫ • e 1‖ ^ 2
      = ((2 - c) ^ 2 + 1) / ((1 - c) ^ 2 + 1) * ‖(1 - c) • e 0 + e 2‖ ^ 2 := by
  have hX : ‖(1 - c) • e 0 + e 2‖ ^ 2 = (1 - c) ^ 2 + 1 := by
    simp only [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, real_inner_smul_left,
      real_inner_smul_right, inner_e]
    simp (config := { decide := true }); ring
  refine ⟨orthonormal_e 2, orthonormal_e 1, ?_, ?_⟩
  · rw [hX]
    simp only [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, real_inner_smul_left,
      real_inner_smul_right, inner_e]
    simp (config := { decide := true }); ring
  · rw [hX, div_mul_cancel₀ _ (by positivity)]
    simp only [← real_inner_self_eq_norm_sq, Fin.sum_univ_one, inner_add_left, inner_add_right,
      real_inner_smul_left, real_inner_smul_right, inner_e, mul_one, Real.sqrt_one]
    simp (config := { decide := true }); ring

/-- A configuration with the product bound's hypotheses at ρ ≡ 1 (P39 reads it as two square consumers; not
formalised) attains the product bound 3/4, above the sum bound R/(1 + R) = 2/3. -/
theorem radial_witness : ∃ (y : EuclideanSpace ℝ (Fin 4)) (H D : ℕ → EuclideanSpace ℝ (Fin 4)),
    (∀ j < 2, 0 < (1 : ℝ) ∧ ⟪H j, y⟫ = 0 ∧ ⟪H j, D j⟫ = 0 ∧ ⟪H j, ∑ i ∈ range j, (H i + D i)⟫ = 0 ∧
      ‖D j‖ ^ 2 ≤ 1 * ‖H j‖ ^ 2) ∧
    share y (∑ i ∈ range 2, (H i + D i)) = 1 - ∏ _i ∈ range 2, (1 + (1 : ℝ))⁻¹ ∧
    (2 : ℝ) / (1 + 2) < share y (∑ i ∈ range 2, (H i + D i)) := by
  refine ⟨e 0, fun j => if j = 0 then (2 : ℝ) • e 1 else e 2 + e 3,
    fun j => if j = 0 then (2 : ℝ) • e 0 else e 0 - e 1, ?_, ?_⟩
  · intro j hj
    interval_cases j <;>
      simp only [← real_inner_self_eq_norm_sq, sum_range_succ, sum_range_zero, inner_add_left, inner_add_right,
        inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right, inner_e, inner_zero_right,
        ite_true, one_ne_zero, ite_false] <;>
      simp (config := { decide := true })
  · have : share (e 0) (∑ i ∈ range 2, ((if i = 0 then (2 : ℝ) • e 1 else e 2 + e 3) +
        if i = 0 then (2 : ℝ) • e 0 else e 0 - e 1)) = 3 / 4 := by
      simp only [share, ← real_inner_self_eq_norm_sq, sum_range_succ, sum_range_zero, inner_add_left,
        inner_add_right, inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right, inner_e,
        ite_true, one_ne_zero, ite_false, zero_add]
      simp (config := { decide := true })
      norm_num
    rw [this]; norm_num

/-- The separated bound attained: R = 1, H = e1, D = y = e0 (equality needs D ∥ y, so ⟪H, y⟫ = ⟪H, D⟫ = 0 is one
fact) gives share 1/2 = R / (1 + R). -/
theorem separated_witness : ⟪e 1, e 0⟫ = 0 ∧ ‖e 0‖ ^ 2 ≤ 1 * ‖e 1‖ ^ 2 ∧ share (e 0) (e 1 + e 0) = 1 / (1 + 1) := by
  refine ⟨?_, ?_, ?_⟩
  all_goals simp only [share, ← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_e]
  all_goals simp (config := { decide := true })

end TensorEngine.TransposeBounds
