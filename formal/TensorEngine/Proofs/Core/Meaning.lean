/- What the verified core's scale operations mean for functions of the axis sizes: a positive function is at most
   (at least) a scale when, on every ray along which axis `a` has size `t ^ r a` (rates `r ≥ 0`), it is `O` of
   (`Ω` of) `t ^ sval`. `le`, `max` and `add` preserve those statements. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Scale

open Filter Asymptotics TensorEngine.Rules

/-- `φ` along the ray of rates `r`. -/
noncomputable def along (r : String → ℝ) (φ : (String → ℝ) → ℝ) (t : ℝ) : ℝ := φ fun a => t ^ r a

/-- `φ` is at most `s` on every nonnegative ray. -/
def AtMost (A : Finset String) (φ : (String → ℝ) → ℝ) (s : Scale) : Prop :=
  ∀ r : String → ℝ, (∀ a, 0 ≤ r a) → along r φ =O[atTop] fun t => t ^ sval A r s

/-- `φ` is at least `s` on every nonnegative ray. -/
def AtLeast (A : Finset String) (φ : (String → ℝ) → ℝ) (s : Scale) : Prop :=
  ∀ r : String → ℝ, (∀ a, 0 ≤ r a) → (fun t => t ^ sval A r s) =O[atTop] along r φ

variable {A : Finset String} {f g : Scale} {φ ψ : (String → ℝ) → ℝ}

theorem AtMost.of_le (h : le f g = .ok true) (hφ : AtMost A φ f) : AtMost A φ g := by
  sorry

theorem AtLeast.of_le (h : le f g = .ok true) (hφ : AtLeast A φ g) : AtLeast A φ f := by
  sorry

/-- `le f g = false`: on some nonnegative ray `t ^ f` is not `O(t ^ g)`, so no function exactly `f` is at most `g`. -/
theorem exceeds_of_le_false (h : le f g = .ok false) (hA : ∀ a ∈ f.axes ++ g.axes, a ∈ A) :
    ∃ r : String → ℝ, (∀ a, 0 ≤ r a) ∧ ¬ (fun t : ℝ => t ^ sval A r f) =O[atTop] fun t => t ^ sval A r g := by
  sorry

/-- A sum is at most the max of its terms' scales. -/
theorem AtMost.add (hf : f.wf = true) (hg : g.wf = true) (hφ : AtMost A φ f) (hψ : AtMost A ψ g) :
    AtMost A (φ + ψ) (Scale.max f g) := by
  sorry

/-- A sum of positive functions is at least the max of its terms' scales. -/
theorem AtLeast.add (hf : f.wf = true) (hg : g.wf = true) (hφ0 : ∀ N, 0 < φ N) (hψ0 : ∀ N, 0 < ψ N)
    (hφ : AtLeast A φ f) (hψ : AtLeast A ψ g) : AtLeast A (φ + ψ) (Scale.max f g) := by
  sorry

/-- A product is at most the sum of its factors' scales. -/
theorem AtMost.mul (hf : f.wf = true) (hg : g.wf = true) (hφ : AtMost A φ f) (hψ : AtMost A ψ g) :
    AtMost A (φ * ψ) (Scale.add f g) := by
  sorry

/-- A product is at least the sum of its factors' scales. -/
theorem AtLeast.mul (hf : f.wf = true) (hg : g.wf = true) (hφ : AtLeast A φ f) (hψ : AtLeast A ψ g) :
    AtLeast A (φ * ψ) (Scale.add f g) := by
  sorry

end TensorEngine.Core.Scale
