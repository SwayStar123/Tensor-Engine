/- `PolySmooth` functions are pseudo-Lipschitz (task 41): the first-derivative bound and the mean value inequality
   on the ball of radius ‖u‖ + ‖u'‖. -/
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.Univ.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

/-- A polynomially smooth nonlinearity is pseudo-Lipschitz, of degree the growth of its first derivative. -/
theorem polySmooth_pseudoLipschitz {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) :
    ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p := by
  obtain ⟨C, p, hC⟩ := hf.2 1
  refine ⟨|C|, p, fun u u' => ?_⟩
  set R := ‖u‖ + ‖u'‖
  have hdiff : Differentiable ℝ f := hf.1.differentiable (by simp)
  have hmem : ∀ v ∈ Metric.closedBall (0 : Fin k → ℝ) R, ‖fderiv ℝ f v‖ ≤ |C| * (1 + R) ^ p := by
    intro v hv
    have hvR : ‖v‖ ≤ R := by simpa using hv
    calc ‖fderiv ℝ f v‖ = ‖iteratedFDeriv ℝ 1 f v‖ := (norm_iteratedFDeriv_one f).symm
      _ ≤ C * (1 + ‖v‖) ^ p := hC v
      _ ≤ |C| * (1 + ‖v‖) ^ p := by gcongr; exact le_abs_self C
      _ ≤ |C| * (1 + R) ^ p := by gcongr
  have hu : u ∈ Metric.closedBall (0 : Fin k → ℝ) R := by simp [R]
  have hu' : u' ∈ Metric.closedBall (0 : Fin k → ℝ) R := by simp [R]
  have := (convex_closedBall (0 : Fin k → ℝ) R).norm_image_sub_le_of_norm_fderiv_le
    (fun v _ => hdiff v) hmem hu' hu
  rw [Real.norm_eq_abs] at this
  rwa [show 1 + ‖u‖ + ‖u'‖ = 1 + R by ring]

end TensorEngine.Programs.Univ
