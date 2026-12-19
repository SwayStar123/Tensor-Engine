import TensorEngine.Proofs.Sphere.Floor

/-! Restrict to the subspace first. In particular the restricted gradient is represented
there, and the incoming signal is projected there before applying the oblique adjoint. -/
noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E Y : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
open ContinuousLinearMap
variable [FiniteDimensional ℝ E]

lemma lift_diff (H : Submodule ℝ E) {f : H → H} {x : E}
    (diff : DifferentiableAt ℝ f (H.orthogonalProjectionOnto x)) :
    DifferentiableAt ℝ (lift H f) x ∧
    (∀ v, fderiv ℝ (lift H f) x v =
      (fderiv ℝ f (H.orthogonalProjectionOnto x) (H.orthogonalProjectionOnto v) : H)) ∧
    ∀ g, (fderiv ℝ (lift H f) x).adjoint g =
      ((fderiv ℝ f (H.orthogonalProjectionOnto x)).adjoint (H.orthogonalProjectionOnto g) : H) := by
  have hd := H.subtypeL.hasFDerivAt.comp x
    (diff.hasFDerivAt.comp x H.orthogonalProjectionOnto.hasFDerivAt)
  refine ⟨hd.differentiableAt, ?_, ?_⟩
  · intro v
    unfold lift
    rw [show fderiv ℝ (fun z => (f (H.orthogonalProjectionOnto z) : E)) x = _ from hd.fderiv]
    rfl
  · intro g
    apply ext_inner_right ℝ
    intro v
    change ⟪(fderiv ℝ (H.subtypeL ∘ f ∘ H.orthogonalProjectionOnto) x).adjoint g, v⟫ = _
    rw [hd.fderiv, adjoint_comp, adjoint_comp, Submodule.adjoint_orthogonalProjectionOnto,
      Submodule.adjoint_subtypeL]
    rfl

theorem centred (H : Submodule ℝ E) {x : E} {q : H → ℝ} (hq : Gauge q)
    (hx : H.orthogonalProjectionOnto x ≠ 0) {w : H}
    (diff : HasFDerivAt q (q (H.orthogonalProjectionOnto x) • innerSL ℝ w) (H.orthogonalProjectionOnto x)) :
    let P := H.orthogonalProjectionOnto
    let z := P x
    let r := (q z)⁻¹
    let A := fderiv ℝ (lift H (radial q)) x
    DifferentiableAt ℝ (lift H (radial q)) x ∧
    (∀ v, A v = (r • tilt 1 z w (P v) : H)) ∧
    (∀ v, A v = 0 ↔ ∃ c : ℝ, P v = c • z) ∧
    (∀ g, A.adjoint g = 0 ↔ ∃ c : ℝ, P g = c • w) ∧
    ∀ g, A.adjoint g = (r • tilt 1 w z (P g) : H) ∧ A.adjoint g ∈ H ∧
      ⟪x, A.adjoint g⟫ = 0 ∧ ⟪(z : E), A.adjoint g⟫ = 0 ∧
      r * ‖remove w (P g)‖ ≤ ‖A.adjoint g‖ ∧
      ‖A.adjoint g‖ ≤ r * (‖w‖ * ‖z‖ * ‖P g‖) ∧
      (Module.finrank ℝ H ≤ 1 → A.adjoint g = 0) := by
  let P := H.orthogonalProjectionOnto
  let z := P x
  have hs := hq.pos _ hx
  have dot : ⟪w, z⟫ = 1 := euler hs (hq.ray _) diff
  obtain ⟨hd, fwd, back⟩ := radial_diff hs diff
  obtain ⟨h, d, b⟩ := lift_diff H hd
  refine ⟨h, fun v => ?_, fun v => ?_, fun g => ?_, fun g => ?_⟩
  · rw [d, fwd]
  · rw [d, fwd, Submodule.coe_eq_zero, smul_eq_zero, or_iff_right (inv_ne_zero hs.ne')]
    exact (oblique dot _).2.2.1
  · rw [b, back, Submodule.coe_eq_zero, smul_eq_zero, or_iff_right (inv_ne_zero hs.ne')]
    exact (oblique (dot_symm dot) _).2.2.1
  rw [b, back]
  have zero : ⟪z, (q z)⁻¹ • tilt 1 w z (P g)⟫ = 0 := by
    rw [real_inner_smul_right, (oblique (dot_symm dot) _).1, mul_zero]
  refine ⟨rfl, Subtype.property _, ?_, zero, ?_, ?_, ?_⟩
  · have eq := P.adjoint_inner_right x ((q z)⁻¹ • tilt 1 w z (P g))
    rw [Submodule.adjoint_orthogonalProjectionOnto] at eq
    exact eq.trans zero
  · rw [Submodule.norm_coe, norm_smul, Real.norm_of_nonneg (by positivity)]
    exact mul_le_mul_of_nonneg_left (tilt_lower ..) (by positivity)
  · rw [Submodule.norm_coe, norm_smul, Real.norm_of_nonneg (by positivity)]
    exact mul_le_mul_of_nonneg_left (tilt_bound (dot_symm dot) zero_le_one le_rfl _) (by positivity)
  · intro dim
    rw [one_dim (dot_symm dot) dim, sub_self, zero_smul, smul_zero, Submodule.coe_zero]

end TensorEngine.Sphere
