import Mathlib.Analysis.SpecificLimits.Basic
import TensorEngine.Proofs.Programs.Plumbing

open Filter Topology MeasureTheory

namespace TensorEngine.VardimReal

variable {C : Type} {ρ : C → ℝ}

variable (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ} {w : ℕ → ℕ}
  (hw : Tendsto w atTop atTop) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))

include hρ hw hn

/-- A profile property that eventually holds on every index-normalized path also holds along any diverging width scale. -/
theorem eventually_along_relative_widths (Q : (C → ℕ) → Prop)
    (hQ : ∀ u : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      ∀ᶠ m in atTop, Q (u m)) :
    ∀ᶠ m in atTop, Q (n m) := by
  sorry

/-- Transport a limit of profile statistics along an arbitrarily indexed width sequence. -/
theorem tendsto_along_relative_widths {E : Type*} (l : Filter E) (f : (C → ℕ) → E)
    (hf : ∀ u : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      Tendsto (fun m => f (u m)) atTop l) : Tendsto (fun m => f (n m)) atTop l :=
  tendsto_def.2 fun s hs => eventually_along_relative_widths hρ hw hn (fun N => f N ∈ s)
    (fun u hu => tendsto_def.1 (hf u hu) s hs)

/-- CvP only reads the profile through its bad-event probabilities. -/
theorem cvp_along_relative_widths {Ω : (C → ℕ) → Type*} [∀ N, MeasurableSpace (Ω N)]
    (μ : ∀ N, Measure (Ω N)) (X : ∀ N, Ω N → ℝ) (a : ℝ)
    (hX : ∀ u : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      Programs.CvP (fun m => μ (u m)) (fun m => X (u m)) a) :
    Programs.CvP (fun m => μ (n m)) (fun m => X (n m)) a :=
  fun ε hε => tendsto_along_relative_widths hρ hw hn (𝓝 0) (fun N => μ N {ω | ε ≤ |X N ω - a|})
    (fun u hu => hX u hu ε hε)

end TensorEngine.VardimReal
