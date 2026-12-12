import Mathlib.Topology.Instances.ENNReal.Lemmas

open Filter Topology
open scoped ENNReal

noncomputable section

-- Outside Programs, opened GenX names such as xin and gvarsT do not collide with Programs declarations.
namespace TensorEngine.Rate

/-- A class of null sequences closed under domination by a smaller sequence and under sums, containing
    C/(n+1)^order for every finite C. -/
structure RateIdeal (I : (ℕ → ℝ≥0∞) → Prop) (order : ℕ) : Prop where
  null : ∀ {a}, I a → Tendsto a atTop (𝓝 0)
  mono : ∀ {a b : ℕ → ℝ≥0∞}, (∀ n, a n ≤ b n) → I b → I a
  add : ∀ {a b}, I a → I b → I (a + b)
  inv_pow : ∀ C : ℝ≥0∞, C ≠ ∞ → I fun n => C / ((n : ℝ≥0∞) + 1) ^ order

/-- Convergence in probability. -/
def ProbRate (a : ℕ → ℝ≥0∞) : Prop := Tendsto a atTop (𝓝 0)

/-- Complete convergence. -/
def SummableRate (a : ℕ → ℝ≥0∞) : Prop := ∑' n, a n ≠ ∞

/-- Polynomial decay at positive widths. -/
def InvPowRate (s : ℕ) (a : ℕ → ℝ≥0∞) : Prop :=
  ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n : ℕ, 1 ≤ n → a n ≤ C / (n : ℝ≥0∞) ^ s

/-- Rate n⁻². -/
def InvSqRate := InvPowRate 2

/-- Rate n⁻¹. -/
def InvRate := InvPowRate 1

end TensorEngine.Rate
