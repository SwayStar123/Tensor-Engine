import Mathlib.Topology.Instances.ENNReal.Lemmas

open Filter Topology
open scoped ENNReal

noncomputable section

-- Outside Programs, opened GenX names such as xin and gvarsT do not collide with Programs declarations.
namespace TensorEngine.Rate

/-- A class of families containing 0 and closed under domination by a smaller family and under sums: all that the
    calculus of `CvI` uses. -/
structure RateClosed {ι : Type*} (I : (ι → ℝ≥0∞) → Prop) : Prop where
  zero : I fun _ => 0
  mono : ∀ {a b : ι → ℝ≥0∞}, (∀ n, a n ≤ b n) → I b → I a
  add : ∀ {a b : ι → ℝ≥0∞}, I a → I b → I fun n => a n + b n

/-- A closed class of null sequences containing C/(n+1)^order for every finite C. -/
structure RateIdeal (I : (ℕ → ℝ≥0∞) → Prop) (order : ℕ) : Prop extends RateClosed I where
  null : ∀ {a}, I a → Tendsto a atTop (𝓝 0)
  inv_pow : ∀ C : ℝ≥0∞, C ≠ ∞ → I fun n => C / ((n : ℝ≥0∞) + 1) ^ order

instance {I : (ℕ → ℝ≥0∞) → Prop} {order : ℕ} : CoeOut (RateIdeal I order) (RateClosed I) := ⟨RateIdeal.toRateClosed⟩

/-- Convergence in probability. -/
def ProbRate (a : ℕ → ℝ≥0∞) : Prop := Tendsto a atTop (𝓝 0)

/-- Complete convergence. -/
def SummableRate (a : ℕ → ℝ≥0∞) : Prop := ∑' n, a n ≠ ∞

/-- Polynomial decay at positive widths. -/
def InvPowRate (s : ℕ) (a : ℕ → ℝ≥0∞) : Prop :=
  ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n : ℕ, 1 ≤ n → a n ≤ C / (n : ℝ≥0∞) ^ s

/-- Rate m⁻ˢ for every s, eventually along f. -/
def FilterRate {ι : Type*} (f : Filter ι) (m : ι → ℕ) (a : ι → ℝ≥0∞) : Prop :=
  ∀ s : ℕ, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ᶠ z in f, a z ≤ C / (m z : ℝ≥0∞) ^ s

/-- Rate n⁻². -/
def InvSqRate := InvPowRate 2

/-- Rate n⁻¹. -/
def InvRate := InvPowRate 1

end TensorEngine.Rate
