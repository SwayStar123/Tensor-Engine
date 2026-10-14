/- Mean absolute values of SiLU and exact GELU under a centred Gaussian: E|silu(z)| = E|gelu(z)| = E|z|/2 for
   z ~ N(0, v), exactly. Both are x·s(x) with s(−x) = 1 − s(x) and 0 ≤ s ≤ 1 (s = σ, resp. Φ), so
   |act(z)| + |act(−z)| = |z| (s(z) + s(−z)) = |z|, and the law is symmetric. (The mean |·| an Adam-step coefficient
   bound needs of a silu / gelu layer's output.) -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Order.Group.Lattice
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Gelu.Pointwise

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

lemma integrable_abs_gauss (v : NNReal) : Integrable (fun z : ℝ => |z|) (gaussianReal 0 v) :=
  ((memLp_id_gaussianReal' (μ := 0) (v := v) 1 (by simp)).integrable le_rfl).abs

/-- E f(z) = E|z|/2 under N(0, v) for a measurable f with |f z| ≤ |z| and f(z) + f(−z) = |z|. -/
lemma integral_eq_half_abs (v : NNReal) (f : ℝ → ℝ) (hf : Measurable f) (hb : ∀ z, |f z| ≤ |z|)
    (hs : ∀ z, f z + f (-z) = |z|) : ∫ z, f z ∂(gaussianReal 0 v) = (∫ z, |z| ∂(gaussianReal 0 v)) / 2 := by
  have hI : Integrable f (gaussianReal 0 v) :=
    (integrable_abs_gauss v).mono' hf.aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by rw [Real.norm_eq_abs]; exact hb z)
  rw [integral_symmetrize v f hf hI]
  simp_rw [hs]

/-- E|silu(z)| = E|z|/2 for z ~ N(0, v). -/
theorem gauss_abs_silu (v : NNReal) :
    ∫ z, |silu z| ∂(gaussianReal 0 v) = (∫ z, |z| ∂(gaussianReal 0 v)) / 2 := by
  refine integral_eq_half_abs v _ (by simp only [silu_real]; fun_prop) (fun z => ?_) (fun z => ?_)
  · rw [abs_abs]; have := silu_sq_le z; exact sq_le_sq.mp this
  · simp only [silu_real, abs_mul, abs_neg, abs_of_pos (Real.sigmoid_pos _), Real.sigmoid_neg]
    rw [abs_of_nonneg (sub_nonneg.mpr (Real.sigmoid_le_one z))]
    ring

/-- E|gelu(z)| = E|z|/2 for z ~ N(0, v) (gelu the exact GELU x Φ(x)). -/
theorem gauss_abs_gelu (v : NNReal) :
    ∫ z, |gelu z| ∂(gaussianReal 0 v) = (∫ z, |z| ∂(gaussianReal 0 v)) / 2 := by
  refine integral_eq_half_abs v _ (Gelu.measurable_gelu.abs) (fun z => ?_) (fun z => ?_)
  · rw [abs_abs]; exact Gelu.abs_gelu_le z
  · simp only [Gelu.gelu_eq, abs_mul, abs_neg, abs_of_pos (Gelu.normCdf_pos _), Gelu.normCdf_neg]
    rw [abs_of_nonneg (sub_nonneg.mpr (Gelu.normCdf_le_one z))]
    ring

end TensorEngine.ActLower
