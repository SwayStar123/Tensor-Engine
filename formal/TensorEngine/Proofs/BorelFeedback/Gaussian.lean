-- owner: S-G5sq
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Probability.Distributions.Gaussian.Basic
import TensorEngine.Proofs.BorelFeedback.Envelope

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

/-- Gaussian average of an observable over its last coordinate. -/
def smooth {d : ℕ} (f : Row d × ℝ → ℝ) (u : Row d) (a σ : ℝ) : ℝ :=
  ∫ z, f (u, a + σ * z) ∂gaussianReal 0 1

/-- The explicit constant from differentiating the Gaussian density. -/
def smoothConstant (A : ℝ) (p : ℕ) (lo hi : ℝ) : ℝ :=
  4 ^ p * A * (1 + hi ^ p) / lo * ∫ z, (1 + |z| ^ p) * (|z| + |z ^ 2 - 1|) ∂gaussianReal 0 1

/-- The Gaussian smoothing path with affine shift and positive scale. -/
def smoothPath {d : ℕ} (f : Row d × ℝ → ℝ) (u : Row d) (a a₀ σ σ₀ t : ℝ) : ℝ :=
  smooth f u (a₀ + t * (a - a₀)) (σ₀ + t * (σ - σ₀))

/-- The differentiated normal-density integral on the interpolation path. -/
def smoothPathDeriv {d : ℕ} (f : Row d × ℝ → ℝ) (u : Row d) (a a₀ σ σ₀ t : ℝ) : ℝ :=
  let aₜ := a₀ + t * (a - a₀)
  let st := σ₀ + t * (σ - σ₀)
  (∫ z, f (u, aₜ + st * z) * ((a - a₀) * z + (σ - σ₀) * (z^2 - 1)) ∂gaussianReal 0 1) / st

/-- Differentiate the density, not the Borel observable. -/
lemma gaussian_path_hasDerivAt {d : ℕ} {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    (u : Row d) (a a₀ σ σ₀ t : ℝ) (ht : 0 < σ₀ + t * (σ - σ₀)) :
    HasDerivAt (smoothPath f u a a₀ σ σ₀) (smoothPathDeriv f u a a₀ σ σ₀ t) t := by
  sorry

/-- Bound the path derivative by a Gaussian polynomial moment independently of the interpolation parameter. -/
lemma gaussian_path_deriv_bound {d : ℕ} {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    {lo hi σ σ₀ : ℝ} (hlo : 0 < lo) (hσ : σ ∈ Set.Icc lo hi) (hσ₀ : σ₀ ∈ Set.Icc lo hi)
    (u : Row d) (a a₀ : ℝ) {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    ‖smoothPathDeriv f u a a₀ σ σ₀ t‖ ≤ smoothConstant A p lo hi *
      (|a - a₀| + |σ - σ₀|) * ((1 + ‖u‖) ^ p + |a₀| ^ p + |a - a₀| ^ p + 1) := by
  sorry

lemma gaussian_density_path {d : ℕ} {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    {lo hi σ σ₀ : ℝ} (hlo : 0 < lo) (hσ : σ ∈ Set.Icc lo hi) (hσ₀ : σ₀ ∈ Set.Icc lo hi)
    (u : Row d) (a a₀ : ℝ) :
    |smooth f u a σ - smooth f u a₀ σ₀| ≤ smoothConstant A p lo hi *
      (|a - a₀| + |σ - σ₀|) * ((1 + ‖u‖) ^ p + |a₀| ^ p + |a - a₀| ^ p + 1) := by
  have hderiv : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      HasDerivWithinAt (smoothPath f u a a₀ σ σ₀) (smoothPathDeriv f u a a₀ σ σ₀ t) (Set.Icc 0 1) t := by
    intro t ht
    have hs : σ₀ + t * (σ - σ₀) = (1-t)*σ₀ + t*σ := by ring
    apply (gaussian_path_hasDerivAt hf p hg u a a₀ σ σ₀ t _).hasDerivWithinAt
    rw [hs]
    have h1 := mul_nonneg (sub_nonneg.mpr ht.2) (hlo.le.trans hσ₀.1)
    rcases ht.1.eq_or_lt with h0 | hpos
    · rw [← h0]
      simpa using hlo.trans_le hσ₀.1
    · exact add_pos_of_nonneg_of_pos h1 (mul_pos hpos (hlo.trans_le hσ.1))
  have hh := norm_image_sub_le_of_norm_deriv_le_segment_01' hderiv
    (fun t ht => gaussian_path_deriv_bound hf p hg hlo hσ hσ₀ u a a₀ ⟨ht.1, ht.2.le⟩)
  simpa [smoothPath, Real.norm_eq_abs] using hh

/-- Lemma 1.4: Gaussian smoothing without a smallness bound on the shift. -/
theorem borel_feedback_smoothing {d : ℕ} {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    {lo hi : ℝ} (hlo : 0 < lo) :
    ∀ σ ∈ Set.Icc lo hi, ∀ σ₀ ∈ Set.Icc lo hi, ∀ (u : Row d) (a a₀ : ℝ),
      |smooth f u a σ - smooth f u a₀ σ₀| ≤ smoothConstant A p lo hi *
        (|a - a₀| + |σ - σ₀|) * ((1 + ‖u‖) ^ p + |a₀| ^ p + |a - a₀| ^ p + 1) :=
  fun _ hσ _ hσ₀ => gaussian_density_path hf p hg hlo hσ hσ₀

end TensorEngine.BorelFeedback
