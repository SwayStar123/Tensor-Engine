/- Regression perturbation constants (P76 Lemma 3.1, gap G5a).

   One regression step reads the seed statistics (2.1) C, b, t (same-class Gram, cross moment, square) and D, w, J
   (opposite-class Gram and cross moments), and returns c = C⁻¹b, q = t − ⟪b, c⟫, z = w − Jc, d = D⁻¹z (2.10), a
   singular inverse read as 0 (`Ring.inverse`). If the population seeds are bounded by H ≥ 1 and the empirical seeds
   are δ-close with δ ≤ 1/(2H), the coefficients move by ‖c_n − c_*‖ ≤ 4H³δ, |q_n − q_*| ≤ 9H⁴δ, ‖d_n − d_*‖ ≤ 22H⁵δ
   (`regression_perturbation`), and with q_* > 0 and δ ≤ δ₀ (3.9) the parameters move by at most L_θδ (3.12)
   (`regression_perturbation_param`). The blocks are arbitrary real Hilbert spaces (empty blocks are the zero space);
   matrices enter through `Matrix.toEuclideanCLM`. -/
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.Normed.Operator.Completeness
import Mathlib.Analysis.Normed.Operator.NormedSpace

open scoped InnerProductSpace Ring

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- Resolvent bound: if ‖x⁻¹‖ ≤ H and ‖y − x‖ ≤ δ with Hδ ≤ ½, then y is a unit, ‖y⁻¹‖ ≤ 2H and
‖y⁻¹ − x⁻¹‖ ≤ 2H²δ. -/
lemma inverse_perturb {R : Type*} [NormedRing R] [HasSummableGeomSeries R] {x y : R} {H δ : ℝ} (hx : IsUnit x)
    (hH : ‖x⁻¹ʳ‖ ≤ H) (hδ : ‖y - x‖ ≤ δ) (hHδ : H * δ ≤ 1 / 2) :
    IsUnit y ∧ ‖y⁻¹ʳ‖ ≤ 2 * H ∧ ‖y⁻¹ʳ - x⁻¹ʳ‖ ≤ 2 * H ^ 2 * δ := by
  have hH0 : 0 ≤ H := (norm_nonneg _).trans hH
  have hδ0 : 0 ≤ δ := (norm_nonneg _).trans hδ
  have hsmall : ‖x⁻¹ʳ * (y - x)‖ ≤ 1 / 2 :=
    (norm_mul_le _ _).trans ((mul_le_mul hH hδ (norm_nonneg _) hH0).trans hHδ)
  have hy : IsUnit y := by
    have h1 : IsUnit (1 - -(x⁻¹ʳ * (y - x))) := isUnit_one_sub_of_norm_lt_one (by linarith [norm_neg (x⁻¹ʳ * (y - x))])
    have : y = x * (1 - -(x⁻¹ʳ * (y - x))) := by
      rw [sub_neg_eq_add, mul_add, mul_one, Ring.mul_inverse_cancel_left x _ hx]
      abel
    rw [this]
    exact hx.mul h1
  -- resolvent identity y⁻¹ − x⁻¹ = −y⁻¹ (y − x) x⁻¹
  have hres : y⁻¹ʳ - x⁻¹ʳ = -(y⁻¹ʳ * (y - x) * x⁻¹ʳ) := by
    rw [mul_sub, sub_mul, Ring.inverse_mul_cancel y hy, one_mul, mul_assoc,
      Ring.mul_inverse_cancel x hx, mul_one]
    abel
  have hdiff : ‖y⁻¹ʳ - x⁻¹ʳ‖ ≤ ‖y⁻¹ʳ‖ * δ * H := by
    rw [hres, norm_neg]
    refine (norm_mul_le _ _).trans ?_
    gcongr
    exact (norm_mul_le _ _).trans (by gcongr)
  have hy2 : ‖y⁻¹ʳ‖ ≤ 2 * H := by
    have : ‖y⁻¹ʳ‖ ≤ H + ‖y⁻¹ʳ‖ * δ * H := by
      calc ‖y⁻¹ʳ‖ = ‖x⁻¹ʳ + (y⁻¹ʳ - x⁻¹ʳ)‖ := by rw [add_sub_cancel]
        _ ≤ ‖x⁻¹ʳ‖ + ‖y⁻¹ʳ - x⁻¹ʳ‖ := norm_add_le _ _
        _ ≤ H + ‖y⁻¹ʳ‖ * δ * H := add_le_add hH hdiff
    nlinarith [norm_nonneg y⁻¹ʳ]
  refine ⟨hy, hy2, hdiff.trans ?_⟩
  calc ‖y⁻¹ʳ‖ * δ * H ≤ 2 * H * δ * H := by gcongr
    _ = 2 * H ^ 2 * δ := by ring

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

variable (E F) in
/-- The seed statistics (2.1) of one regression step. -/
structure RegSeeds where
  C : E →L[ℝ] E
  b : E
  t : ℝ
  D : F →L[ℝ] F
  w : F
  J : E →L[ℝ] F

namespace RegSeeds

variable (S T : RegSeeds E F)

/-- Same-class regression coefficient c = C⁻¹b. -/
def c : E := S.C⁻¹ʳ S.b

/-- Innovation variance q = t − ⟪b, c⟫. -/
def q : ℝ := S.t - ⟪S.b, S.c⟫_ℝ

/-- Opposite-class right-hand side z = w − Jc. -/
def z : F := S.w - S.J S.c

/-- Opposite-class coefficient d = D⁻¹z. -/
def d : F := S.D⁻¹ʳ S.z

/-- Every seed block of S is within δ of the corresponding block of T (operator norm, norm, absolute value). -/
def Close (δ : ℝ) : Prop :=
  ‖S.C - T.C‖ ≤ δ ∧ ‖S.b - T.b‖ ≤ δ ∧ |S.t - T.t| ≤ δ ∧ ‖S.D - T.D‖ ≤ δ ∧ ‖S.w - T.w‖ ≤ δ ∧
    ‖S.J - T.J‖ ≤ δ

/-- The population bound (3.1): invertible Grams and H ≥ max {1, ‖C⁻¹‖, ‖D⁻¹‖, ‖J‖, ‖b‖, ‖w‖, |t|}. -/
structure Bounded (H : ℝ) : Prop where
  one_le : 1 ≤ H
  unit_C : IsUnit S.C
  unit_D : IsUnit S.D
  inv_C : ‖S.C⁻¹ʳ‖ ≤ H
  inv_D : ‖S.D⁻¹ʳ‖ ≤ H
  J_le : ‖S.J‖ ≤ H
  b_le : ‖S.b‖ ≤ H
  w_le : ‖S.w‖ ≤ H
  t_le : |S.t| ≤ H

end RegSeeds

open RegSeeds

/-- P76 Lemma 3.1: with population seeds bounded by H and empirical seeds δ-close, δ ≤ 1/(2H), the empirical Grams are
invertible with inverses ≤ 2H (3.2), and ‖c_n − c_*‖ ≤ 4H³δ, |q_n − q_*| ≤ 9H⁴δ, ‖z_n − z_*‖ ≤ 9H⁴δ, ‖z_*‖ ≤ 2H³,
‖d_n − d_*‖ ≤ 22H⁵δ (3.3). -/
theorem regression_perturbation {Sn Ss : RegSeeds E F} {H δ : ℝ} (hS : Ss.Bounded H) (hc : Sn.Close Ss δ)
    (hδ : δ ≤ 1 / (2 * H)) :
    IsUnit Sn.C ∧ IsUnit Sn.D ∧ ‖Sn.C⁻¹ʳ‖ ≤ 2 * H ∧ ‖Sn.D⁻¹ʳ‖ ≤ 2 * H ∧
      ‖Sn.c - Ss.c‖ ≤ 4 * H ^ 3 * δ ∧ |Sn.q - Ss.q| ≤ 9 * H ^ 4 * δ ∧ ‖Sn.z - Ss.z‖ ≤ 9 * H ^ 4 * δ ∧
      ‖Ss.z‖ ≤ 2 * H ^ 3 ∧ ‖Sn.d - Ss.d‖ ≤ 22 * H ^ 5 * δ := by
  obtain ⟨hC, hb, ht, hD, hw, hJ⟩ := hc
  have hH1 := hS.one_le
  have hH0 : 0 < H := by linarith
  have hδ0 : 0 ≤ δ := (norm_nonneg _).trans hC
  have hHδ : H * δ ≤ 1 / 2 := by
    calc H * δ ≤ H * (1 / (2 * H)) := by gcongr
      _ = 1 / 2 := by field_simp
  have hδH : δ ≤ H := by nlinarith
  obtain ⟨uC, iC, dC⟩ := inverse_perturb (R := E →L[ℝ] E) hS.unit_C hS.inv_C hC hHδ
  obtain ⟨uD, iD, dD⟩ := inverse_perturb (R := F →L[ℝ] F) hS.unit_D hS.inv_D hD hHδ
  have hbn : ‖Sn.b‖ ≤ 2 * H := by
    calc ‖Sn.b‖ = ‖Ss.b + (Sn.b - Ss.b)‖ := by rw [add_sub_cancel]
      _ ≤ ‖Ss.b‖ + ‖Sn.b - Ss.b‖ := norm_add_le _ _
      _ ≤ 2 * H := by linarith [hS.b_le]
  have hcn : ‖Sn.c‖ ≤ 4 * H ^ 2 :=
    (Sn.C⁻¹ʳ.le_opNorm _).trans (by nlinarith [norm_nonneg Sn.b, norm_nonneg Sn.C⁻¹ʳ])
  have hcs : ‖Ss.c‖ ≤ H ^ 2 :=
    (Ss.C⁻¹ʳ.le_opNorm _).trans (by nlinarith [norm_nonneg Ss.b, norm_nonneg Ss.C⁻¹ʳ, hS.inv_C, hS.b_le])
  -- c_n − c_* = C_n⁻¹(b_n − b_*) + (C_n⁻¹ − C_*⁻¹) b_*
  have hcd : ‖Sn.c - Ss.c‖ ≤ 4 * H ^ 3 * δ := by
    have : Sn.c - Ss.c = Sn.C⁻¹ʳ (Sn.b - Ss.b) + (Sn.C⁻¹ʳ - Ss.C⁻¹ʳ) Ss.b := by
      simp only [c, map_sub, sub_apply]
      abel
    rw [this]
    calc _ ≤ ‖Sn.C⁻¹ʳ‖ * ‖Sn.b - Ss.b‖ + ‖Sn.C⁻¹ʳ - Ss.C⁻¹ʳ‖ * ‖Ss.b‖ :=
          (norm_add_le _ _).trans (add_le_add (ContinuousLinearMap.le_opNorm _ _) (ContinuousLinearMap.le_opNorm _ _))
      _ ≤ 2 * H * δ + 2 * H ^ 2 * δ * H := by
        gcongr
        exact hS.b_le
      _ ≤ 4 * H ^ 3 * δ := by nlinarith [mul_nonneg (mul_nonneg hH0.le hδ0) (sq_nonneg (H - 1))]
  -- a bilinear difference: ‖B_n v_n − B_* v_*‖ ≤ ‖B_n − B_*‖‖v_n‖ + ‖B_*‖‖v_n − v_*‖, with ‖v_n‖ ≤ 4H², ‖B_*‖ ≤ H
  have hH24 : δ ≤ H ^ 4 * δ ∧ H ^ 2 * δ ≤ H ^ 4 * δ :=
    ⟨le_mul_of_one_le_left hδ0 (one_le_pow₀ hH1),
      mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hH1 (by norm_num)) hδ0⟩
  have hbil : ∀ (x : ℝ) (y : ℝ), x ≤ δ → y ≤ H → 0 ≤ x → 0 ≤ y →
      x * ‖Sn.c‖ + y * ‖Sn.c - Ss.c‖ ≤ 4 * H ^ 2 * δ + 4 * H ^ 4 * δ := by
    intro x y hx hy hx0 hy0
    have h1 : x * ‖Sn.c‖ ≤ δ * (4 * H ^ 2) := mul_le_mul hx hcn (norm_nonneg _) hδ0
    have h2 : y * ‖Sn.c - Ss.c‖ ≤ H * (4 * H ^ 3 * δ) := mul_le_mul hy hcd (norm_nonneg _) hH0.le
    nlinarith
  have hqd : |Sn.q - Ss.q| ≤ 9 * H ^ 4 * δ := by
    have : Sn.q - Ss.q = (Sn.t - Ss.t) - (⟪Sn.b - Ss.b, Sn.c⟫_ℝ + ⟪Ss.b, Sn.c - Ss.c⟫_ℝ) := by
      simp only [q, inner_sub_left, inner_sub_right]
      ring
    rw [this]
    have hi : |⟪Sn.b - Ss.b, Sn.c⟫_ℝ + ⟪Ss.b, Sn.c - Ss.c⟫_ℝ| ≤
        ‖Sn.b - Ss.b‖ * ‖Sn.c‖ + ‖Ss.b‖ * ‖Sn.c - Ss.c‖ :=
      (abs_add_le _ _).trans (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _))
    have := hbil _ _ hb hS.b_le (norm_nonneg _) (norm_nonneg _)
    calc _ ≤ |Sn.t - Ss.t| + |⟪Sn.b - Ss.b, Sn.c⟫_ℝ + ⟪Ss.b, Sn.c - Ss.c⟫_ℝ| := abs_sub _ _
      _ ≤ 9 * H ^ 4 * δ := by linarith
  have hzd : ‖Sn.z - Ss.z‖ ≤ 9 * H ^ 4 * δ := by
    have : Sn.z - Ss.z = (Sn.w - Ss.w) - ((Sn.J - Ss.J) Sn.c + Ss.J (Sn.c - Ss.c)) := by
      simp only [z, map_sub, sub_apply]
      abel
    rw [this]
    have hi : ‖(Sn.J - Ss.J) Sn.c + Ss.J (Sn.c - Ss.c)‖ ≤
        ‖Sn.J - Ss.J‖ * ‖Sn.c‖ + ‖Ss.J‖ * ‖Sn.c - Ss.c‖ :=
      (norm_add_le _ _).trans (add_le_add (ContinuousLinearMap.le_opNorm _ _) (ContinuousLinearMap.le_opNorm _ _))
    have := hbil _ _ hJ hS.J_le (norm_nonneg _) (norm_nonneg _)
    calc _ ≤ ‖Sn.w - Ss.w‖ + ‖(Sn.J - Ss.J) Sn.c + Ss.J (Sn.c - Ss.c)‖ := norm_sub_le _ _
      _ ≤ 9 * H ^ 4 * δ := by linarith
  have hzs : ‖Ss.z‖ ≤ 2 * H ^ 3 := by
    have : ‖Ss.J Ss.c‖ ≤ H * H ^ 2 :=
      (ContinuousLinearMap.le_opNorm _ _).trans (mul_le_mul hS.J_le hcs (norm_nonneg _) hH0.le)
    calc ‖Ss.z‖ ≤ ‖Ss.w‖ + ‖Ss.J Ss.c‖ := norm_sub_le _ _
      _ ≤ 2 * H ^ 3 := by nlinarith [hS.w_le, pow_le_pow_right₀ hH1 (show 1 ≤ 3 by norm_num)]
  have hdd : ‖Sn.d - Ss.d‖ ≤ 22 * H ^ 5 * δ := by
    have : Sn.d - Ss.d = Sn.D⁻¹ʳ (Sn.z - Ss.z) + (Sn.D⁻¹ʳ - Ss.D⁻¹ʳ) Ss.z := by
      simp only [d, map_sub, sub_apply]
      abel
    rw [this]
    calc _ ≤ ‖Sn.D⁻¹ʳ‖ * ‖Sn.z - Ss.z‖ + ‖Sn.D⁻¹ʳ - Ss.D⁻¹ʳ‖ * ‖Ss.z‖ :=
          (norm_add_le _ _).trans (add_le_add (ContinuousLinearMap.le_opNorm _ _) (ContinuousLinearMap.le_opNorm _ _))
      _ ≤ 2 * H * (9 * H ^ 4 * δ) + 2 * H ^ 2 * δ * (2 * H ^ 3) := by gcongr
      _ = 22 * H ^ 5 * δ := by ring
  exact ⟨uC, uD, iC, iD, hcd, hqd, hzd, hzs, hdd⟩

/-- P76 (3.8)–(3.12): with q_* > 0 and δ ≤ δ₀ = min {1, 1/(2H), q_*/(18H⁴), 1/(26H⁵)}, q_n ∈ [q_*/2, 3q_*/2],
‖c_n − c_*‖ + ‖d_n − d_*‖ ≤ 1, and ‖c_n − c_*‖ + ‖d_n − d_*‖ + |√q_n − √q_*| ≤ L_θδ with
L_θ = 26H⁵ + 9H⁴/√q_*. -/
theorem regression_perturbation_param {Sn Ss : RegSeeds E F} {H δ : ℝ} (hS : Ss.Bounded H) (hc : Sn.Close Ss δ)
    (hq : 0 < Ss.q) (hδ : δ ≤ min (min 1 (1 / (2 * H))) (min (Ss.q / (18 * H ^ 4)) (1 / (26 * H ^ 5)))) :
    Ss.q / 2 ≤ Sn.q ∧ Sn.q ≤ 3 * Ss.q / 2 ∧ ‖Sn.c - Ss.c‖ + ‖Sn.d - Ss.d‖ ≤ 1 ∧
      ‖Sn.c - Ss.c‖ + ‖Sn.d - Ss.d‖ + |√Sn.q - √Ss.q| ≤ (26 * H ^ 5 + 9 * H ^ 4 / √Ss.q) * δ := by
  simp only [le_min_iff] at hδ
  obtain ⟨⟨-, hδ2⟩, hδq, hδ26⟩ := hδ
  obtain ⟨-, -, -, -, hcd, hqd, -, -, hdd⟩ := regression_perturbation hS hc hδ2
  have hH1 := hS.one_le
  have hH4 : 0 < H ^ 4 := by positivity
  have hH5 : 0 < H ^ 5 := by positivity
  have hδ0 : 0 ≤ δ := (abs_nonneg _).trans (hc.2.2.1)
  have hqd' : |Sn.q - Ss.q| ≤ Ss.q / 2 := by
    calc |Sn.q - Ss.q| ≤ 9 * H ^ 4 * δ := hqd
      _ ≤ 9 * H ^ 4 * (Ss.q / (18 * H ^ 4)) := by gcongr
      _ = Ss.q / 2 := by
        field_simp
        ring
  have hcd5 : ‖Sn.c - Ss.c‖ + ‖Sn.d - Ss.d‖ ≤ 26 * H ^ 5 * δ := by
    have : H ^ 3 ≤ H ^ 5 := pow_le_pow_right₀ hH1 (by norm_num)
    nlinarith
  obtain ⟨hlo, hhi⟩ := abs_le.mp hqd'
  have hs0 : 0 < √Ss.q := Real.sqrt_pos.mpr hq
  -- |√q_n − √q_*| (√q_n + √q_*) = |q_n − q_*|
  have hsq : |√Sn.q - √Ss.q| ≤ 9 * H ^ 4 / √Ss.q * δ := by
    have hqn : 0 ≤ Sn.q := by linarith
    have hprod : |√Sn.q - √Ss.q| * (√Sn.q + √Ss.q) = |Sn.q - Ss.q| := by
      have h1 := Real.mul_self_sqrt hqn
      have h2 := Real.mul_self_sqrt hq.le
      rw [← abs_of_nonneg (add_nonneg (Real.sqrt_nonneg Sn.q) hs0.le), ← abs_mul]
      congr 1
      linear_combination h1 - h2
    rw [div_mul_eq_mul_div, le_div_iff₀ hs0]
    nlinarith [abs_nonneg (√Sn.q - √Ss.q), Real.sqrt_nonneg Sn.q]
  refine ⟨by linarith, by linarith, ?_, ?_⟩
  · calc _ ≤ 26 * H ^ 5 * δ := hcd5
      _ ≤ 26 * H ^ 5 * (1 / (26 * H ^ 5)) := by gcongr
      _ = 1 := by field_simp
  · linarith [show (26 * H ^ 5 + 9 * H ^ 4 / √Ss.q) * δ = 26 * H ^ 5 * δ + 9 * H ^ 4 / √Ss.q * δ by ring]

end TensorEngine.Programs.Measurable
