import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-! Positive cones, profiles and gauges. The inner product is the chosen one
(RMS on arrays); restriction to a subspace does not change the divisor. -/

noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E Y : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

def dir (x : E) := ‖x‖⁻¹ • x

def axial (x y : E) := 1 + ⟪x, y - x⟫ / ‖x‖ ^ 2

def transverse (x y : E) := ‖y - axial x y • x‖ / ‖x‖

structure Cone (Ω : Set E) : Prop where
  ne : ∀ x ∈ Ω, x ≠ 0
  ray : ∀ x ∈ Ω, ∀ c : ℝ, 0 < c → c • x ∈ Ω

def Invariant (Ω : Set E) (F : E → Y) : Prop :=
  ∀ x ∈ Ω, ∀ c : ℝ, 0 < c → F (c • x) = F x

def profile (a : ℝ) (F : E → Y) (u : E) := a⁻¹ • F u

def tangent (u : E) := (Submodule.span ℝ ({u} : Set E))ᗮ

def restricted (Φ : E → Y) (u : E) := (fderiv ℝ Φ u).comp (tangent u).subtypeL

variable [FiniteDimensional ℝ E] [FiniteDimensional ℝ Y]

/-- Characterise a coordinate transpose by unnormalised pairings. -/
def TransposeAt (A : E →L[ℝ] Y) (n m : ℕ) (g : Y) (b : E) : Prop :=
  ∀ v, n * ⟪v, b⟫ = m * ⟪A v, g⟫

/-- Test the squared singular values on active left singular vectors only. -/
def Gains (A : E →L[ℝ] Y) (c C : ℝ) : Prop :=
  ∀ v : Y, ‖v‖ = 1 → ∀ t : ℝ, 0 < t →
    A (A.adjoint v) = t • v → c ^ 2 ≤ t ∧ t ≤ C ^ 2

def projected (A : E →L[ℝ] Y) := (LinearMap.range A.toLinearMap).starProjection

def tilt (τ : ℝ) (x w v : E) := v - (τ * ⟪w, v⟫) • x

def remove (w g : E) := g - (⟪w, g⟫ / ‖w‖ ^ 2) • w

structure Gauge (q : E → ℝ) : Prop where
  zero : q 0 = 0
  pos : ∀ x, x ≠ 0 → 0 < q x
  ray : ∀ x, ∀ c : ℝ, 0 < c → q (c • x) = c * q x

def radial (q : E → ℝ) (x : E) := (q x)⁻¹ • x

def extreme (τ k : ℝ) := (Real.sqrt (4 * (1 - τ) + (τ * k) ^ 2) + τ * k) / 2

def rate (d ε s : ℝ) := (s ^ d + ε) ^ (-d⁻¹)

def weight (d ε s : ℝ) := s ^ d / (s ^ d + ε)

def damp (d ε s : ℝ) := s * rate d ε s

def decay (d z : ℝ) := (1 + z) ^ (-d⁻¹)

def floored (q : E → ℝ) (d ε : ℝ) (x : E) := rate d ε (q x) • x

def lift (H : Submodule ℝ E) (f : H → H) (x : E) : E :=
  f (H.orthogonalProjectionOnto x)

end TensorEngine.Sphere
