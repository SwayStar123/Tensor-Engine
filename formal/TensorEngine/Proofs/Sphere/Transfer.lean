import Mathlib.Analysis.Calculus.Deriv.Mul
import TensorEngine.Proofs.Sphere.Basic
import Mathlib.Analysis.InnerProductSpace.Spectrum

noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E Y : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
open ContinuousLinearMap
variable [FiniteDimensional ℝ E] [FiniteDimensional ℝ Y]

/-- Pull a differentiable unit profile back along a *fixed* dilation, locally in the cone. -/
theorem transfer {Ω : Set E} (hΩ : Cone Ω) (ho : IsOpen Ω) {F : E → Y}
    (h : Invariant Ω F) {x : E} (hx : x ∈ Ω) {a : ℝ} (ha : 0 < a)
    (hd : DifferentiableAt ℝ (profile a F) (dir x)) :
    let T := restricted (profile a F) (dir x)
    HasFDerivAt F ((a / ‖x‖) • T.comp (tangent (dir x)).orthogonalProjectionOnto) x ∧
    ∀ g, (fderiv ℝ F x).adjoint g = (a / ‖x‖) • ((T.adjoint g : tangent (dir x)) : E) ∧
      ⟪x, (fderiv ℝ F x).adjoint g⟫ = 0 := by
  let u := dir x
  let Φ := profile a F
  let D := fderiv ℝ Φ u
  have hp := norm_pos_iff.mpr (hΩ.ne x hx)
  have hu := hΩ.ray x hx _ (inv_pos.mpr hp)
  have hD : HasFDerivAt Φ D u := hd.hasFDerivAt
  have kill : D u = 0 := by
    have d : HasDerivAt (fun t : ℝ => t • u) u 1 := by
      simpa using (hasDerivAt_id' (1 : ℝ)).smul_const u
    have e : HasFDerivAt Φ D ((fun t : ℝ => t • u) 1) := by simpa
    apply (e.comp_hasDerivAt 1 d).unique
    apply (hasDerivAt_const _ (Φ u)).congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds zero_lt_one] with t ht
    exact congrArg (a⁻¹ • ·) (h u hu t ht)
  let T := restricted Φ u
  have factor : T.comp (tangent u).orthogonalProjectionOnto = D := by
    ext v
    change D ((tangent u).starProjection v) = D v
    rw [tangent, Submodule.starProjection_orthogonal_val, Submodule.starProjection_singleton,
      map_sub, map_smul, kill, smul_zero, sub_zero]
  have deriv : HasFDerivAt F ((a / ‖x‖) • T.comp (tangent u).orthogonalProjectionOnto) x := by
    rw [factor]
    have d := (hasFDerivAt_id (𝕜 := ℝ) x).fun_const_smul ‖x‖⁻¹
    have e := (hD.comp x d).fun_const_smul a
    convert e.congr_of_eventuallyEq (f₁ := F) ?_ using 1
    · ext v
      simp [div_eq_mul_inv, mul_smul]
    · filter_upwards [ho.mem_nhds hx] with z hz
      change F z = a • (a⁻¹ • F (‖x‖⁻¹ • z))
      rw [smul_inv_smul₀ ha.ne', h z hz _ (inv_pos.mpr hp)]
  refine ⟨deriv, fun g => ?_⟩
  have adj : (fderiv ℝ F x).adjoint g = (a / ‖x‖) • ((T.adjoint g : tangent u) : E) := by
    rw [deriv.fderiv, map_smulₛₗ, RCLike.conj_to_real, adjoint_comp, Submodule.adjoint_orthogonalProjectionOnto]
    rfl
  refine ⟨adj, ?_⟩
  have hz : ⟪u, (T.adjoint g : E)⟫ = 0 :=
    Submodule.mem_orthogonal_singleton_iff_inner_right.mp (T.adjoint g).property
  rw [adj, real_inner_smul_right]
  nth_rw 2 [← dir_scale (hΩ.ne x hx)]
  rw [real_inner_smul_left, hz, mul_zero, mul_zero]

lemma coordinate {A : E →L[ℝ] Y} {n m : ℕ} (hn : 0 < n) {g : Y} {b : E}
    (ht : TransposeAt A n m g b) : b = ((m : ℝ) / n) • A.adjoint g := by
  apply ext_inner_left ℝ
  intro v
  rw [real_inner_smul_right, adjoint_inner_right]
  have hn' : 0 < (n : ℝ) := by positivity
  field_simp
  linarith only [ht v]

/-- Squared left singular values (including zeros); no rank assumption. -/
theorem spectral (T : E →L[ℝ] Y) :
    ∃ (l : OrthonormalBasis (Fin (Module.finrank ℝ Y)) ℝ Y) (t : Fin (Module.finrank ℝ Y) → ℝ),
      (∀ i, 0 ≤ t i ∧ T (T.adjoint (l i)) = t i • l i) ∧
      ∀ g, ‖T.adjoint g‖ ^ 2 = ∑ i, t i * ⟪l i, g⟫ ^ 2 := by
  let A := (T.comp T.adjoint).toLinearMap
  have sym : A.IsSymmetric := by
    intro x y
    change ⟪T (T.adjoint x), y⟫ = ⟪x, T (T.adjoint y)⟫
    rw [← adjoint_inner_right, adjoint_inner_left]
  let l := sym.eigenvectorBasis rfl
  let t := sym.eigenvalues rfl
  have ev (i) : T (T.adjoint (l i)) = t i • l i := sym.apply_eigenvectorBasis rfl i
  refine ⟨l, t, fun i => ⟨?_, ev i⟩, fun g => ?_⟩
  · have eq := T.adjoint_inner_right (T.adjoint (l i)) (l i)
    rw [ev, real_inner_smul_left, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq,
      l.norm_eq_one, one_pow, mul_one] at eq
    exact eq ▸ sq_nonneg _
  · rw [← real_inner_self_eq_norm_sq, adjoint_inner_right, ← l.sum_inner_mul_inner]
    apply Finset.sum_congr rfl
    intro i _
    rw [← adjoint_inner_right, adjoint_inner_left, ev, real_inner_smul_right, real_inner_comm (l i) g]
    ring

theorem sandwich {T : E →L[ℝ] Y} {c C : ℝ} (gain : Gains T c C) (g : Y) :
    c ^ 2 * ‖projected T g‖ ^ 2 ≤ ‖T.adjoint g‖ ^ 2 ∧
      ‖T.adjoint g‖ ^ 2 ≤ C ^ 2 * ‖projected T g‖ ^ 2 := by
  obtain ⟨l, t, ev, expand⟩ := spectral T
  have eq : T.adjoint g = T.adjoint (projected T g) := by
    apply ext_inner_right ℝ
    intro z
    rw [adjoint_inner_left, adjoint_inner_left, ← sub_eq_zero, ← inner_sub_left]
    exact Submodule.starProjection_inner_eq_zero _ _ ⟨z, rfl⟩
  rw [eq, expand, ← l.sum_sq_inner_right, Finset.mul_sum, Finset.mul_sum]
  have term (i) : c ^ 2 * ⟪l i, projected T g⟫ ^ 2 ≤ t i * ⟪l i, projected T g⟫ ^ 2 ∧
      t i * ⟪l i, projected T g⟫ ^ 2 ≤ C ^ 2 * ⟪l i, projected T g⟫ ^ 2 := by
    obtain ⟨hn, he⟩ := ev i
    rcases hn.eq_or_lt with hz | hp
    · have h0 : T.adjoint (l i) = 0 := by
        rw [← inner_self_eq_zero (𝕜 := ℝ), adjoint_inner_right, he, ← hz, zero_smul, inner_zero_left]
      obtain ⟨w, hw⟩ := (LinearMap.range T.toLinearMap).starProjection_apply_mem g
      have h : ⟪l i, projected T g⟫ = 0 := by
        change T w = projected T g at hw
        rw [← hw, ← adjoint_inner_left, h0, inner_zero_left]
      simp [h]
    · obtain ⟨h₁, h₂⟩ := gain _ (l.norm_eq_one i) _ hp he
      exact ⟨mul_le_mul_of_nonneg_right h₁ (sq_nonneg _), mul_le_mul_of_nonneg_right h₂ (sq_nonneg _)⟩
  exact ⟨Finset.sum_le_sum fun i _ => (term i).1, Finset.sum_le_sum fun i _ => (term i).2⟩

end TensorEngine.Sphere
