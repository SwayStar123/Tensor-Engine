import TensorEngine.Proofs.Sphere.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-! Sharp scalar chord test. The square slack avoids an arc-length loss. -/
noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E Y : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
open Real

private lemma arc_bound {a a' : ℝ → ℝ} {θ L K : ℝ} (ht : 0 < θ) (hl : 0 ≤ L) (hk : L < K)
    (diff : ∀ t, HasDerivAt a (a' t) t) (speed : ∀ t, a' t ^ 2 + a t ^ 2 ≤ L ^ 2) :
    |arcsin (a θ / K) - arcsin (a 0 / K)| ≤ θ := by
  let f (t : ℝ) := arcsin (a t / K)
  let f' (t : ℝ) := 1 / √(1 - (a t / K) ^ 2) * (a' t / K)
  have hp := hl.trans_lt hk
  have b (t) : (a' t / K) ^ 2 < 1 - (a t / K) ^ 2 := by
    field_simp
    nlinarith [speed t]
  have df (t) : HasDerivAt f (f' t) t := by
    have h : (a t / K) ^ 2 < 1 := by linarith [b t, sq_nonneg (a' t / K)]
    exact (hasDerivAt_arcsin (x := a t / K)
      (by intro he; rw [he] at h; norm_num at h)
      (by intro he; rw [he] at h; norm_num at h)).comp t ((diff t).div_const K)
  obtain ⟨t, _, he⟩ := exists_hasDerivAt_eq_slope f f' ht
    (fun t _ => (df t).continuousAt.continuousWithinAt) (fun t _ => df t)
  have pos := (sq_nonneg _).trans_lt (b t)
  have bound : |f' t| ≤ 1 := by
    apply abs_le_of_sq_le_sq _ zero_le_one
    rw [show f' t = a' t / K / √(1 - (a t / K) ^ 2) by unfold f'; ring, div_pow,
      sq_sqrt pos.le, one_pow, div_le_one pos]
    exact (b t).le
  rw [he, sub_zero, abs_div, abs_of_pos ht, div_le_one ht] at bound
  exact bound

private lemma chord_slack {θ K a b : ℝ} (hp : 0 < K)
    (ha : |a| ≤ K) (hb : |b| ≤ K) (hθ : θ ≤ π)
    (h : |arcsin (a / K) - arcsin (b / K)| ≤ θ) :
    (a - b) ^ 2 ≤ (K ^ 2 - a * b) * (2 - 2 * cos θ) := by
  let u := arcsin (a / K)
  let v := arcsin (b / K)
  have sine (z : ℝ) (hz : |z| ≤ K) : sin (arcsin (z / K)) = z / K := by
    have he : |z / K| ≤ 1 := by rw [abs_div, abs_of_pos hp, div_le_one hp]; exact hz
    exact sin_arcsin (abs_le.mp he).1 (abs_le.mp he).2
  have hu : sin u = a / K := sine a ha
  have hv : sin v = b / K := sine b hb
  have c := cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) hθ h
  change cos θ ≤ cos |u - v| at c
  rw [cos_abs, cos_sub, hu, hv] at c
  have e₁ := cos_sq_add_sin_sq u
  have e₂ := cos_sq_add_sin_sq v
  rw [hu] at e₁
  rw [hv] at e₂
  let X := K * cos u
  let Y := K * cos v
  have cx : X ^ 2 + a ^ 2 = K ^ 2 := by unfold X; field_simp at e₁; linarith only [e₁]
  have cy : Y ^ 2 + b ^ 2 = K ^ 2 := by unfold Y; field_simp at e₂; linarith only [e₂]
  have hab : 0 ≤ K ^ 2 - a * b := by nlinarith [sq_nonneg (a - b)]
  have hc : K ^ 2 * cos θ ≤ X * Y + a * b := by
    unfold X Y
    field_simp at c
    linarith only [c]
  apply le_of_mul_le_mul_left _ (sq_pos_of_pos hp)
  linarith only [mul_le_mul_of_nonneg_left hc hab, sq_nonneg (K ^ 2 - a * b - X * Y),
    congrArg (· * Y ^ 2) cx, congrArg ((K ^ 2 - a ^ 2) * ·) cy]

theorem sharp {A : E → ℝ} {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) {L : ℝ}
    (hu' : |A u| ≤ L) (hv' : |A v| ≤ L)
    (hd : ∀ y, ‖y‖ = 1 → DifferentiableAt ℝ A y)
    (cap : ∀ y z, ‖y‖ = 1 → ‖z‖ = 1 → ⟪y, z⟫ = 0 →
      ‖fderiv ℝ (fun x => A x • x) y z‖ ≤ L) :
    ‖A v • v - A u • u‖ ≤ L * ‖v - u‖ := by
  have hl := (abs_nonneg _).trans hu'
  by_cases eq : v = u
  · simp [eq]
  have hD := norm_pos_iff.mpr (sub_ne_zero.mpr eq)
  have cs : |⟪v, u⟫| ≤ 1 := by simpa [hv, hu] using abs_real_inner_le_norm v u
  obtain ⟨lo, hi⟩ := abs_le.mp cs
  have D : ‖v - u‖ ^ 2 = 2 - 2 * ⟪v, u⟫ := by rw [norm_sub_sq_real, hv, hu]; ring
  rcases lo.eq_or_lt with he | lt
  · have h : ‖v - u‖ = 2 := by nlinarith
    rw [h]
    apply (norm_sub_le _ _).trans
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, hu, hv]
    linarith
  have gt : ⟪v, u⟫ < 1 := by nlinarith
  let θ := arccos ⟪v, u⟫
  have ht : 0 < θ := arccos_pos.mpr gt
  have hcos : cos θ = ⟪v, u⟫ := cos_arccos lo hi
  have hs : 0 < sin θ := by rw [show θ = _ from rfl, sin_arccos]; exact sqrt_pos.mpr (by nlinarith)
  let z := (sin θ)⁻¹ • (v - cos θ • u)
  have hz : ‖z‖ = 1 := by
    have e : ‖v - cos θ • u‖ = sin θ := by
      apply (sq_eq_sq₀ (norm_nonneg _) hs.le).mp
      rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, hu, hv, mul_one, sq_abs,
        real_inner_smul_right, ← hcos]
      linarith only [cos_sq_add_sin_sq θ]
    rw [show z = _ from rfl, norm_smul, e, Real.norm_of_nonneg (by positivity), inv_mul_cancel₀ hs.ne']
  have huZ : ⟪u, z⟫ = 0 := by
    unfold z
    rw [real_inner_smul_right, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
      hu, hcos, real_inner_comm v u]
    ring
  let p (t : ℝ) := cos t • u + sin t • z
  let V (t : ℝ) := -sin t • u + cos t • z
  have units (a b : ℝ) (e : a ^ 2 + b ^ 2 = 1) : ‖a • u + b • z‖ = 1 := by
    apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
    simp [norm_add_sq_real, norm_smul, hu, hz, real_inner_smul_left, real_inner_smul_right, huZ, e]
  have hP (t) : ‖p t‖ = 1 := units _ _ (cos_sq_add_sin_sq _)
  have hV (t) : ‖V t‖ = 1 := units _ _ (by rw [neg_sq, sin_sq_add_cos_sq])
  have perp (t) : ⟪p t, V t⟫ = 0 := by
    simp only [p, V, inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right,
      real_inner_self_eq_norm_sq, huZ, real_inner_comm u z, hu, hz]
    ring
  have diff (t) : HasDerivAt p (V t) t :=
    ((hasDerivAt_cos t).smul_const u).add ((hasDerivAt_sin t).smul_const z)
  have speed (t) : (fderiv ℝ A (p t) (V t)) ^ 2 + A (p t) ^ 2 ≤ L ^ 2 := by
    have h := pow_le_pow_left₀ (norm_nonneg _) (cap _ _ (hP t) (hV t) (perp t)) 2
    have e := ((hd _ (hP t)).hasFDerivAt.fun_smul (hasFDerivAt_id (𝕜 := ℝ) (p t))).fderiv
    simp only [id_eq] at e
    rw [e] at h
    simp only [add_apply, smul_apply, ContinuousLinearMap.id_apply,
      ContinuousLinearMap.smulRight_apply, norm_add_sq_real, real_inner_smul_left, real_inner_smul_right,
      real_inner_comm (p t) (V t), perp, norm_smul, Real.norm_eq_abs, hP, hV, mul_one, sq_abs] at h
    linarith
  rw [← div_le_iff₀ hD]
  apply le_of_forall_gt_imp_ge_of_dense
  intro K hk
  have a := arc_bound (a := A ∘ p) (a' := fun t => fderiv ℝ A (p t) (V t)) ht hl hk
    (fun t => (hd _ (hP t)).hasFDerivAt.comp_hasDerivAt t (diff t)) speed
  have endp : p θ = v := by
    unfold p z
    rw [smul_inv_smul₀ hs.ne', add_sub_cancel]
  have start : p 0 = u := by simp [p]
  simp only [Function.comp_apply, endp, start] at a
  have b := chord_slack (hl.trans_lt hk) (hv'.trans hk.le) (hu'.trans hk.le) (arccos_le_pi _) a
  rw [hcos, ← D] at b
  rw [div_le_iff₀ hD]
  apply le_of_sq_le_sq _ (mul_nonneg (hl.trans hk.le) hD.le)
  rw [chord hu hv, mul_pow]
  linarith only [b]

end TensorEngine.Sphere
