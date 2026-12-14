/- Moments controlled by the size and mutual absolute continuity of a family of laws. -/
import TensorEngine.Proofs.DyckTracking.Kernel
import TensorEngine.Proofs.DyckTracking.Control

open MeasureTheory ProbabilityTheory Real Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {ι : Type} {k : ℕ} {ρ V S : ι → ℝ}

/-- Polynomial integrability, moments controlled by the size, and one null-set class. -/
structure RegularLaws (ρ : ι → ℝ) (μ : ι → Measure (Row k)) : Prop where
  poly : ∀ i, PolyMoments (μ i)
  moments : ∀ p : ℕ, Ctl ρ fun i => ∫ u, (1 + ‖u‖)^p ∂μ i
  equiv : ∀ i j, μ i ≪ μ j

def extend (m : Row k → ℝ) (s : ℝ) (z : Row k × ℝ) := append z.1 (m z.1 + s*z.2)

section Ctl

variable (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S)
include h1 hV hS

lemma ctl_kernelCost (p : ℕ) : Ctl ρ fun i => kernelCost (V i) (S i) p :=
  (((Ctl.const ρ 1).add h1 hV).add h1 hS |>.pow h1 p).mul h1 (Ctl.const ρ (gaussAbsMoment p))

end Ctl

end TensorEngine.DyckTracking
