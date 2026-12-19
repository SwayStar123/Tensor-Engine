import TensorEngine.Proofs.Sphere.Basic

noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

variable {x w : E}

lemma kappa (dot : ⟪w, x⟫ = 1) : 1 ≤ ‖x‖ * ‖w‖ := by
  simpa [dot, mul_comm] using abs_real_inner_le_norm w x

lemma left_ne (dot : ⟪w, x⟫ = 1) : w ≠ 0 := by
  rintro rfl
  simp at dot

lemma dot_symm (dot : ⟪w, x⟫ = 1) : ⟪x, w⟫ = 1 := by rw [real_inner_comm, dot]

lemma norm_cut (u v : E) (s : ℝ) :
    ‖u - s • v‖ ^ 2 = ‖u‖ ^ 2 - 2 * s * ⟪v, u⟫ + s ^ 2 * ‖v‖ ^ 2 := by
  rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
    real_inner_smul_right, real_inner_comm]
  ring

lemma remove_sq (w g : E) :
    ‖remove w g‖ ^ 2 = ‖g‖ ^ 2 - ⟪w, g⟫ ^ 2 / ‖w‖ ^ 2 := by
  rw [remove, norm_cut]
  by_cases hw : w = 0
  · simp [hw]
  have := norm_pos_iff.mpr hw
  field_simp
  ring

lemma tilt_lower (x w g : E) (τ : ℝ) : ‖remove x g‖ ≤ ‖tilt τ x w g‖ := by
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [remove_sq, tilt, norm_cut]
  by_cases hx : x = 0
  · simp [hx]
  have := norm_pos_iff.mpr hx
  field_simp
  linarith only [sq_nonneg (⟪x, g⟫ - τ * ⟪w, g⟫ * ‖x‖ ^ 2)]

lemma oblique (dot : ⟪w, x⟫ = 1) (g : E) :
    ⟪w, tilt 1 x w g⟫ = 0 ∧ tilt 1 x w (tilt 1 x w g) = tilt 1 x w g ∧
    (tilt 1 x w g = 0 ↔ ∃ c : ℝ, g = c • x) ∧
    ‖tilt 1 x w g‖ ^ 2 = ‖remove x g‖ ^ 2 + ‖x‖ ^ 2 * ⟪w, remove x g⟫ ^ 2 := by
  have kill : ⟪w, tilt 1 x w g⟫ = 0 := by
    simp [tilt, inner_sub_right, real_inner_smul_right, dot]
  refine ⟨kill, ?_, ?_, ?_⟩
  · rw [tilt, kill, mul_zero, zero_smul, sub_zero]
  · simp only [tilt, one_mul, sub_eq_zero]
    exact ⟨fun h => ⟨_, h⟩, by
      rintro ⟨c, rfl⟩
      rw [real_inner_smul_right, dot, mul_one]⟩
  · have := norm_pos_iff.mpr (left_ne (dot_symm dot))
    rw [tilt, norm_cut, remove_sq, remove, inner_sub_right, real_inner_smul_right, dot]
    field_simp
    ring

/-! The symmetric form Q controls both singular extrema without choosing plane coordinates. -/
private def Q (x w g : E) := g - ⟪w, g⟫ • x - ⟪x, g⟫ • w

private lemma Q_bound (dot : ⟪w, x⟫ = 1) (g : E) : ‖Q x w g‖ ≤ ‖x‖ * ‖w‖ * ‖g‖ := by
  have hw := norm_pos_iff.mpr (left_ne dot)
  apply le_of_sq_le_sq _ (by positivity)
  rw [Q, norm_cut, norm_cut, inner_sub_right, real_inner_smul_right, dot]
  have cs := real_inner_mul_inner_self_le (remove w x) (remove w g)
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, remove_sq, remove_sq] at cs
  simp only [remove, inner_sub_right, inner_sub_left, real_inner_smul_right, real_inner_smul_left,
    real_inner_self_eq_norm_sq, dot, dot_symm dot] at cs
  field_simp at cs
  apply le_of_mul_le_mul_right _ (sq_pos_of_pos hw)
  linarith only [cs]

private lemma tilt_sq (dot : ⟪w, x⟫ = 1) (g : E) (τ : ℝ) :
    ‖tilt τ x w g‖ ^ 2 - (1 - τ) * ‖g‖ ^ 2 = τ * ⟪Q x w g, tilt τ x w g⟫ := by
  rw [tilt, norm_cut]
  simp only [Q, inner_sub_right, inner_sub_left, real_inner_smul_left, real_inner_smul_right,
    real_inner_self_eq_norm_sq, dot, real_inner_comm x g]
  ring

lemma extreme_spec {τ k : ℝ} (ht : 0 ≤ τ) (ht' : τ ≤ 1) (hk : 1 ≤ k) :
    1 ≤ extreme τ k ∧ extreme τ k ≤ 1 - τ + τ * k ∧
    extreme τ k * (extreme τ k - τ * k) = 1 - τ := by
  have hs : extreme τ k * (extreme τ k - τ * k) = 1 - τ := by
    unfold extreme
    linarith only [Real.sq_sqrt (show 0 ≤ 4 * (1 - τ) + (τ * k) ^ 2 by
      linarith [sq_nonneg (τ * k)])]
  have low : 1 ≤ extreme τ k := by
    by_contra! h
    have hlt : Real.sqrt (4 * (1 - τ) + (τ * k) ^ 2) < 2 - τ * k := by
      unfold extreme at h
      linarith
    have sq := pow_lt_pow_left₀ hlt (Real.sqrt_nonneg _) (by decide : 2 ≠ 0)
    rw [Real.sq_sqrt (by linarith [sq_nonneg (τ * k)])] at sq
    nlinarith
  refine ⟨low, ?_, hs⟩
  have h := nonneg_of_mul_nonneg_right (hs.ge.trans' (sub_nonneg.mpr ht')) (by linarith)
  nlinarith only [hs, mul_nonneg (sub_nonneg.mpr low) h]

lemma tilt_bounds (dot : ⟪w, x⟫ = 1) {τ : ℝ} (ht : 0 ≤ τ) (ht' : τ ≤ 1) (g : E) :
    let k := ‖x‖ * ‖w‖
    let s := extreme τ k
    max ‖remove x g‖ ((s - τ * k) * ‖g‖) ≤ ‖tilt τ x w g‖ ∧
      ‖tilt τ x w g‖ ≤ s * ‖g‖ := by
  let k := ‖x‖ * ‖w‖
  let s := extreme τ k
  let r := ‖tilt τ x w g‖
  have hs : 1 ≤ s := (extreme_spec ht ht' (kappa dot)).1
  have eq : s * (s - τ * k) = 1 - τ := (extreme_spec ht ht' (kappa dot)).2.2
  have hl : 0 ≤ s - τ * k := nonneg_of_mul_nonneg_right (eq.ge.trans' (sub_nonneg.mpr ht')) (by linarith)
  have bd := (abs_real_inner_le_norm (Q x w g) (tilt τ x w g)).trans
    (mul_le_mul_of_nonneg_right (Q_bound dot g) (norm_nonneg _))
  have b : |r ^ 2 - (1 - τ) * ‖g‖ ^ 2| ≤ τ * (k * ‖g‖ * r) := by
    rw [tilt_sq dot, abs_mul, abs_of_nonneg ht]
    exact mul_le_mul_of_nonneg_left bd ht
  have he := congrArg (· * ‖g‖ ^ 2) eq
  have hr : 0 ≤ r := norm_nonneg _
  have hn := norm_nonneg g
  refine ⟨max_le (tilt_lower ..) ?_, ?_⟩
  · change (s - τ * k) * ‖g‖ ≤ r
    by_contra! h
    have hpos : 0 < r + s * ‖g‖ := by
      have hk : 0 ≤ k * ‖g‖ := mul_nonneg (zero_le_one.trans (kappa dot)) hn
      nlinarith [mul_nonneg ht hk]
    linarith only [he, (abs_le.mp b).1, mul_pos (sub_pos.mpr h) hpos]
  · change r ≤ s * ‖g‖
    by_contra! h
    have hpos : 0 < r + (s - τ * k) * ‖g‖ := by nlinarith [mul_nonneg hl hn]
    linarith only [he, (abs_le.mp b).2, mul_pos (sub_pos.mpr h) hpos]

lemma tilt_bound (dot : ⟪w, x⟫ = 1) {τ : ℝ} (ht : 0 ≤ τ) (ht' : τ ≤ 1) (g : E) :
    ‖tilt τ x w g‖ ≤ ‖x‖ * ‖w‖ * ‖g‖ := by
  apply (tilt_bounds dot ht ht' g).2.trans
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  apply (extreme_spec ht ht' (kappa dot)).2.1.trans
  nlinarith [kappa dot]

variable [FiniteDimensional ℝ E]

lemma unit_tangent (hx : x ≠ 0) (dim : 2 ≤ Module.finrank ℝ E) :
    ∃ z, ‖z‖ = 1 ∧ ⟪x, z⟫ = 0 := by
  have rank := (Submodule.span ℝ ({x} : Set E)).finrank_add_finrank_orthogonal
  rw [finrank_span_singleton hx] at rank
  have h : 0 < Module.finrank ℝ (tangent x) := by
    unfold tangent
    omega
  have := Module.finrank_pos_iff.mp h
  obtain ⟨z, hz⟩ := exists_ne (0 : tangent x)
  exact ⟨dir z, dir_norm (E := tangent x) hz, Submodule.mem_orthogonal_singleton_iff_inner_right.mp (dir z).property⟩

lemma one_dim (dot : ⟪w, x⟫ = 1) (dim : Module.finrank ℝ E ≤ 1) (τ : ℝ) (g : E) :
    tilt τ x w g = (1 - τ) • g := by
  have rank := (Submodule.span ℝ ({w} : Set E)).finrank_add_finrank_orthogonal
  rw [finrank_span_singleton (left_ne dot)] at rank
  have hz : Module.finrank ℝ (tangent w) = 0 := by
    unfold tangent
    omega
  have hsub := Module.finrank_zero_iff.mp hz
  have hm : tilt 1 x w g ∈ tangent w :=
    Submodule.mem_orthogonal_singleton_iff_inner_right.mpr (oblique dot g).1
  have eq : tilt 1 x w g = 0 := congrArg Subtype.val
    (hsub.elim (⟨_, hm⟩ : tangent w) 0)
  obtain ⟨a, rfl⟩ := (oblique dot g).2.2.1.mp eq
  rw [tilt, real_inner_smul_right, dot]
  module

omit [FiniteDimensional ℝ E] in
private lemma extremal (dot : ⟪w, x⟫ = 1) (hk : 1 < ‖x‖ * ‖w‖) {t τ : ℝ}
    (root : t * (t - τ * (‖x‖ * ‖w‖)) = 1 - τ) :
    ∃ g : E, g ≠ 0 ∧ ‖tilt τ x w g‖ = |t| * ‖g‖ := by
  let c := -t * ‖x‖ / ‖w‖
  let g := x + c • w
  have hw := norm_pos_iff.mpr (left_ne dot)
  have hg : g ≠ 0 := by
    intro he
    have e := congrArg (inner ℝ w) he
    have f := congrArg (inner ℝ x) he
    rw [inner_add_right, dot, real_inner_smul_right, real_inner_self_eq_norm_sq, inner_zero_right] at e
    rw [inner_add_right, real_inner_self_eq_norm_sq, real_inner_smul_right, dot_symm dot,
      inner_zero_right] at f
    nlinarith only [e, congrArg (· * ‖w‖ ^ 2) f, one_lt_pow₀ hk (by decide : (2 : ℕ) ≠ 0)]
  refine ⟨g, hg, ?_⟩
  have eq : tilt τ x w g = (1 - τ * (1 + c * ‖w‖ ^ 2)) • x + c • w := by
    simp only [tilt, g, inner_add_right, real_inner_smul_right, dot, real_inner_self_eq_norm_sq]
    module
  have a : 1 - τ * (1 + c * ‖w‖ ^ 2) = t ^ 2 := by
    unfold c
    field_simp
    linarith only [root]
  have b : c ^ 2 * ‖w‖ ^ 2 = t ^ 2 * ‖x‖ ^ 2 := by
    unfold c
    field_simp
  apply (sq_eq_sq₀ (norm_nonneg _) (by positivity)).mp
  rw [eq, a, mul_pow, sq_abs]
  simp only [g, norm_add_sq_real, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, real_inner_smul_left,
    real_inner_smul_right, dot_symm dot, b]
  ring

theorem attained (dot : ⟪w, x⟫ = 1) (dim : 2 ≤ Module.finrank ℝ E)
    {τ : ℝ} (ht : 0 ≤ τ) (ht' : τ ≤ 1) :
    let k := ‖x‖ * ‖w‖
    let s := extreme τ k
    (∃ g : E, g ≠ 0 ∧ ‖tilt τ x w g‖ = s * ‖g‖) ∧
    (∃ g : E, g ≠ 0 ∧ ‖tilt τ x w g‖ = (s - τ * k) * ‖g‖) := by
  obtain ⟨h, u, e⟩ := extreme_spec ht ht' (kappa dot)
  rcases (kappa dot).eq_or_lt with hk | hk
  · have hs : extreme τ (‖x‖ * ‖w‖) = 1 := by nlinarith only [h, u, congrArg (τ * ·) hk]
    obtain ⟨z, hz, hz'⟩ := unit_tangent (left_ne dot) dim
    refine ⟨⟨z, norm_ne_zero_iff.mp (by simp [hz]), ?_⟩,
      ⟨x, left_ne (dot_symm dot), ?_⟩⟩
    · simp [tilt, hz', hs]
    · rw [hs, ← hk, tilt, dot, mul_one]
      rw [show x - τ • x = (1 - τ) • x by module, norm_smul, Real.norm_of_nonneg (sub_nonneg.mpr ht')]
  · have hl := nonneg_of_mul_nonneg_right (e.ge.trans' (sub_nonneg.mpr ht')) (by linarith)
    have plus := extremal dot hk e
    rw [abs_of_pos (by linarith)] at plus
    have minus := extremal dot hk (τ := τ) (t := -(extreme τ (‖x‖ * ‖w‖) - τ * (‖x‖ * ‖w‖)))
      (by linarith only [e])
    rw [abs_neg, abs_of_nonneg hl] at minus
    exact ⟨plus, minus⟩

end TensorEngine.Sphere
