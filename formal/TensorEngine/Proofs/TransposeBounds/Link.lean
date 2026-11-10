/- The regression form of a transposed use's Z-dot term (the limit row map's γ⁻¹ G⁺ b, `VardimReal.Stage.coefVec`)
   is the ordered sandwich's Gram-Schmidt form (`sandwich`): with g_i the opposite uses' Gaussians and x_i their
   inputs, of equal Gram matrices G, and b_i = ⟪g_i, X⟫, Σ_i (G⁺ b)_i x_i = Σ_t ⟪ξ_t, X⟫ dir_t for an orthonormal
   basis ξ of span g and the orthonormal dir_t in span x with the same coefficients. Zero pivots are allowed. -/
import TensorEngine.Proofs.TransposeBounds.Core
import TensorEngine.Proofs.VardimReal.CfcPinv

open scoped RealInnerProductSpace Matrix
open Finset Submodule

namespace TensorEngine.TransposeBounds

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

lemma inner_comb {k : ℕ} (v : Fin k → E) (c c' : Fin k → ℝ) :
    ⟪∑ i, c i • v i, ∑ j, c' j • v j⟫ = ∑ i, ∑ j, c i * c' j * ⟪v i, v j⟫ := by
  rw [sum_inner]
  refine sum_congr rfl fun i _ => ?_
  rw [real_inner_smul_left, inner_sum, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_right]
  ring

lemma comb_add_smul {k d : ℕ} (v : Fin k → E) (a : Fin d → ℝ) (A : Fin d → Fin k → ℝ) :
    ∑ i, (∑ t, a t * A t i) • v i = ∑ t, a t • ∑ i, A t i • v i := by
  simp only [sum_smul, smul_sum, smul_smul]
  exact sum_comm

/-- The regression form is the Gram-Schmidt form. -/
theorem regression_eq_gramSchmidt {k : ℕ} (g x : Fin k → E) (X : E)
    (hgram : ∀ i j, ⟪g i, g j⟫ = ⟪x i, x j⟫) :
    ∃ (d : ℕ) (ξ dir : Fin d → E), Orthonormal ℝ ξ ∧ Orthonormal ℝ dir ∧
      span ℝ (Set.range ξ) = span ℝ (Set.range g) ∧ (∀ t, dir t ∈ span ℝ (Set.range x)) ∧
      ∑ i, (cfc (·⁻¹ : ℝ → ℝ) (Matrix.of fun i j => ⟪x i, x j⟫) *ᵥ fun i => ⟪g i, X⟫) i • x i =
        ∑ t, ⟪ξ t, X⟫ • dir t := by
  set V := span ℝ (Set.range g)
  have : FiniteDimensional ℝ V := FiniteDimensional.span_of_finite ℝ (Set.finite_range g)
  set B := stdOrthonormalBasis ℝ V
  set ξ : Fin (Module.finrank ℝ V) → E := fun t => (B t : E)
  have hξ : Orthonormal ℝ ξ := B.orthonormal.comp_linearIsometry V.subtypeₗᵢ
  have hspan : span ℝ (Set.range ξ) = V := by
    have : Set.range ξ = V.subtype '' Set.range B := by
      rw [← Set.range_comp]
      rfl
    have htop : span ℝ (Set.range B) = ⊤ := by simpa using B.toBasis.span_eq
    rw [this, Submodule.span_image, htop, Submodule.map_subtype_top]
  have hmemV : ∀ t, ξ t ∈ V := fun t => (B t).2
  choose A hA using fun t => (Submodule.mem_span_range_iff_exists_fun ℝ).1 (hmemV t)
  have hL : ∀ c c' : Fin k → ℝ, ⟪∑ i, c i • g i, ∑ j, c' j • g j⟫ = ⟪∑ i, c i • x i, ∑ j, c' j • x j⟫ :=
    fun c c' => by simp only [inner_comb, hgram]
  set dir : Fin (Module.finrank ℝ V) → E := fun t => ∑ i, A t i • x i
  have hdir : Orthonormal ℝ dir := by
    rw [orthonormal_iff_ite]
    intro s t
    rw [← orthonormal_iff_ite.1 hξ s t, ← hA s, ← hA t, hL]
  refine ⟨_, ξ, dir, hξ, hdir, hspan, fun t => (Submodule.mem_span_range_iff_exists_fun ℝ).2 ⟨A t, rfl⟩, ?_⟩
  set G : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun i j => ⟪x i, x j⟫
  have hG : IsSelfAdjoint G := by
    ext i j
    simp [G, Matrix.star_apply, real_inner_comm]
  set b : Fin k → ℝ := fun i => ⟪g i, X⟫
  set c := cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b
  set a : Fin (Module.finrank ℝ V) → ℝ := fun t => ⟪ξ t, X⟫
  set e : Fin k → ℝ := fun i => ∑ t, a t * A t i
  -- u = Σ_t ⟪ξ_t, X⟫ ξ_t is Σ_i e_i g_i, and X - u is orthogonal to every g_j
  have hu : ∑ i, e i • g i = ∑ t, a t • ξ t := by
    rw [comb_add_smul]
    simp only [hA]
  have hperp : ∀ j, ⟪g j, X - ∑ t, a t • ξ t⟫ = 0 := by
    intro j
    have hj : g j ∈ span ℝ (Set.range ξ) := by
      rw [hspan]
      exact subset_span (Set.mem_range_self j)
    obtain ⟨β, hβ⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hj
    rw [← hβ, sum_inner]
    refine sum_eq_zero fun s _ => ?_
    rw [real_inner_smul_left, inner_sub_right, hξ.inner_right_fintype, sub_self, mul_zero]
  have hGv : ∀ v : Fin k → ℝ, ∀ j, (G *ᵥ v) j = ⟪g j, ∑ i, v i • g i⟫ := fun v j => by
    simp [G, Matrix.mulVec, dotProduct, inner_sum, real_inner_smul_right, hgram, mul_comm]
  have hb : b = G *ᵥ e := by
    ext j
    rw [hGv, hu]
    have := hperp j
    rw [inner_sub_right, sub_eq_zero] at this
    exact this
  have hGc : G *ᵥ c = b := by
    have := VardimReal.mulVec_cfc_inv_normal hG hb 1
    simpa only [one_smul] using this
  set w := ∑ i, (c - e) i • g i
  have hw : ∀ j, ⟪g j, w⟫ = 0 := fun j => by
    rw [← hGv, Matrix.mulVec_sub, hGc, ← hb, sub_self, Pi.zero_apply]
  have hww : ⟪w, w⟫ = 0 := calc
    ⟪w, w⟫ = ⟪∑ i, (c - e) i • g i, w⟫ := rfl
    _ = ∑ i, (c - e) i * ⟪g i, w⟫ := by rw [sum_inner]; simp only [real_inner_smul_left]
    _ = 0 := sum_eq_zero fun i _ => by rw [hw, mul_zero]
  have hx0 : ∑ i, (c - e) i • x i = 0 := by
    rw [← inner_self_eq_zero (𝕜 := ℝ), ← hL]
    exact hww
  have hce : ∑ i, c i • x i = ∑ i, e i • x i := by
    rw [← sub_eq_zero, ← hx0, ← sum_sub_distrib]
    simp [sub_smul]
  rw [hce, comb_add_smul]

end TensorEngine.TransposeBounds
