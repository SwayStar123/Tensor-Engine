-- owner: S-G5sq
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

lemma gaussian_density_path {d : ℕ} {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    {lo hi σ σ₀ : ℝ} (hlo : 0 < lo) (hσ : σ ∈ Set.Icc lo hi) (hσ₀ : σ₀ ∈ Set.Icc lo hi)
    (u : Row d) (a a₀ : ℝ) :
    |smooth f u a σ - smooth f u a₀ σ₀| ≤ smoothConstant A p lo hi *
      (|a - a₀| + |σ - σ₀|) * ((1 + ‖u‖) ^ p + |a₀| ^ p + |a - a₀| ^ p + 1) := by
  sorry

/-- Lemma 1.4: Gaussian smoothing without a smallness bound on the shift. -/
theorem borel_feedback_smoothing {d : ℕ} {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    {lo hi : ℝ} (hlo : 0 < lo) :
    ∀ σ ∈ Set.Icc lo hi, ∀ σ₀ ∈ Set.Icc lo hi, ∀ (u : Row d) (a a₀ : ℝ),
      |smooth f u a σ - smooth f u a₀ σ₀| ≤ smoothConstant A p lo hi *
        (|a - a₀| + |σ - σ₀|) * ((1 + ‖u‖) ^ p + |a₀| ^ p + |a - a₀| ^ p + 1) :=
  fun _ hσ _ hσ₀ => gaussian_density_path hf p hg hlo hσ hσ₀

end TensorEngine.BorelFeedback
