/- Rate ideals: the classes of bad-event probabilities that the NETSOR⊤+ master theorems are stated in. The
   in-probability theorems of area Programs (`CvP`, = `CvI ProbRate`) and the almost-sure ones of area ProgramsAS use
   the same ideals.

   The namespace is `TensorEngine.Rate`, not `Programs.Rate`: inside `Programs`, unqualified `xin` / `gvarsT` resolve
   to `Programs.*` instead of the opened `Programs.GenX.*`.

   A `RateIdeal` is a class of null sequences of bad-event probabilities closed under what the in-probability proof
   uses (eventual domination of a probability sequence, sums) and containing the iid fourth-moment LLN rate C/(n+1)².
   The in-probability proof of the NETSOR⊤+ master theorem is the instance `ProbRate` (→ 0) of the rate-ideal proof;
   the others are `SummableRate` (complete convergence: a.s. under every coupling of the widths, and under Yang's
   product coupling equivalent to a.s.), `InvSqRate` (O(n⁻²)) and `InvRate` (O(n⁻¹), the Chebyshev rate of the
   explicit-constant `RatesGen.CvR`). -/
import Mathlib.Topology.Instances.ENNReal.Lemmas

open Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

/-- A class of null sequences closed under eventual domination of a sequence bounded by 1 and under sums, containing
    C/(n+1)² for every finite C. -/
structure RateIdeal (I : (ℕ → ℝ≥0∞) → Prop) : Prop where
  null : ∀ {a}, I a → Tendsto a atTop (𝓝 0)
  mono : ∀ {a b : ℕ → ℝ≥0∞}, (∀ n, a n ≤ 1) → (∀ᶠ n in atTop, a n ≤ b n) → I b → I a
  add : ∀ {a b}, I a → I b → I (a + b)
  inv_sq : ∀ C : ℝ≥0∞, C ≠ ∞ → I fun n => C / ((n : ℝ≥0∞) + 1) ^ 2

/-- Convergence in probability. -/
def ProbRate (a : ℕ → ℝ≥0∞) : Prop := Tendsto a atTop (𝓝 0)

/-- Complete convergence. -/
def SummableRate (a : ℕ → ℝ≥0∞) : Prop := ∑' n, a n ≠ ∞

/-- Rate n⁻². -/
def InvSqRate (a : ℕ → ℝ≥0∞) : Prop := ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n : ℕ, 1 ≤ n → a n ≤ C / (n : ℝ≥0∞) ^ 2

/-- Rate n⁻¹. -/
def InvRate (a : ℕ → ℝ≥0∞) : Prop := ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n : ℕ, 1 ≤ n → a n ≤ C / (n : ℝ≥0∞)

end TensorEngine.Rate
