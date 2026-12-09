/- One node of the interval recurrence (T3 (6)), deterministic "eventually" form: a nonnegative quantity bounded by a
   max-plus rule in real powers of its inputs is O(n^box) when its positive-slope inputs are O(n^u) and its
   negative-slope inputs are eventually at least c₀ n^l. -/
import Mathlib.Analysis.Asymptotics.Defs
import TensorEngine.Proofs.IntervalBounds.Defs

open Filter Asymptotics

namespace TensorEngine.IntervalBounds

variable {ι κ : Type*} [Fintype ι]

/-- Per term j: r_i^{a_ji} ≤ (K_i n^{u_i})^{a_ji} for a_ji > 0 (`Real.rpow_le_rpow`), ≤ (c₀ n^{l_i})^{a_ji} for
    a_ji < 0 (antitone in the base), = 1 for a_ji = 0; so n^{c_j} Π_i r_i^{a_ji} ≤ K_j n^{box_j} ≤ K_j n^{box} for
    n ≥ 1. A negative C forces rv = 0 eventually (rv ≥ 0, the sum ≥ 0). -/
theorem isBigO_box (J : Finset κ) (hJ : J.Nonempty) (C : ℝ) (c : κ → ℝ) (a : κ → ι → ℝ) (u l : ι → ℝ)
    (r : ι → ℕ → ℝ) (rv : ℕ → ℝ) (hv : ∀ᶠ n in atTop, 0 ≤ rv n) (hr : ∀ i, ∀ᶠ n in atTop, 0 ≤ r i n)
    (hrule : ∀ᶠ n in atTop, rv n ≤ C * ∑ j ∈ J, (n : ℝ) ^ c j * ∏ i, r i n ^ a j i)
    (hpos : ∀ i, (∃ j ∈ J, 0 < a j i) → r i =O[atTop] fun n => (n : ℝ) ^ u i)
    (hneg : ∀ i, (∃ j ∈ J, a j i < 0) → ∃ c₀ > 0, ∀ᶠ n in atTop, c₀ * (n : ℝ) ^ l i ≤ r i n) :
    rv =O[atTop] fun n => (n : ℝ) ^ box J hJ c a u l := by
  sorry

end TensorEngine.IntervalBounds
