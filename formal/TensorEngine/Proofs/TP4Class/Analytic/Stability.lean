import TensorEngine.Proofs.TP4Class.Analytic.Program
import TensorEngine.Proofs.TP4Class.Analytic.Activation

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory
open scoped Topology

variable {k d : ℕ}

def model (p : AbcParam (k + 1)) (d : ℕ) (φ : ℝ → ℝ) : Network k d := ⟨p, φ⟩

/-- The GP boundary violates even a realization-dependent logit bound [MP:20–22, 38–46, 384–409]. -/
theorem boundary_unbounded (N : Network k d) (hφ : Smooth N.act) (hi : N.param.InitConditions)
    (hne : ∃ x, N.act x ≠ 0)
    (hb : N.param.initOut = 1/2) (ξ : Input d) (hx : ξ ≠ 0) :
    ∀ᵐ z ∂widthLaw k d, ∀ B : ℕ, ∃ᶠ n in atTop, B < |initialLogit N ξ n (z n)| := by
  sorry

-- TP4:686: “An abc-parametrization is stable iff all of the following are true (with intuitions in parentheses):”
/-- The SP singleton satisfies every listed facet and violates the product-space logit bound [TP4:685–702, MP:20–22]. -/
theorem standard_boundary_counterexample :
    let N := model (AbcParam.standard 0 1) 1 Real.tanh
    N.param.Conditions ∧ InitialStable N ∧ ¬ Stable N := by
  sorry

/-- A negative minimum forces a diverging preactivation at a first offending layer [MP:619–625, 292–296]. -/
theorem negative_r_unstable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitConditions)
    (hr : p.r < 0) : ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  sorry

/-- Diverging output scalings have a noncancelling logit witness [MP:773–779, 1105–1115]. -/
theorem bad_output_unstable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitConditions)
    (hr : 0 ≤ p.r) (hb : p.updateOut < 1 ∨ p.initOut + p.r < 1) :
    ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  sorry

theorem strict_readout_of_stable (N : Network k d) [NeZero d] (hφ : Smooth N.act)
    (hs : Stable N) : 1/2 < N.param.initOut := by
  sorry

/-- TP4 Thm 3.3 with literal product-space almost-sure stability [MP:56–75, 606–611, 1121–1134]. -/
theorem stability_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) ↔ p.Conditions ∧ 1/2 < p.initOut := by
  by_cases hi : p.InitConditions
  · by_cases hr : 0 ≤ p.r
    · by_cases hb : 1 ≤ p.updateOut ∧ 1 ≤ p.initOut + p.r
      · have hp : p.Conditions := ⟨hi, hr, hb⟩
        filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
        exact ⟨fun hs => ⟨hp, strict_readout_of_stable _ hφ hs⟩,
          fun h => stable_of_conditions _ hφ ha.1 hp h.2⟩
      · have bad : p.updateOut < 1 ∨ p.initOut + p.r < 1 := by
          by_cases h : 1 ≤ p.updateOut
          · exact Or.inr (lt_of_not_ge (fun h' => hb ⟨h, h'⟩))
          · exact Or.inl (lt_of_not_ge h)
        filter_upwards [bad_output_unstable p d hi hr bad] with φ hn
        exact ⟨fun hs => (hn hs).elim, fun h => (hb h.1.2.2).elim⟩
    · filter_upwards [negative_r_unstable p d hi (lt_of_not_ge hr)] with φ hn
      exact ⟨fun hs => (hn hs).elim, fun h => (hr h.1.2.1).elim⟩
  · filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
    exact ⟨fun hs => (hi ((initial_iff _ hφ ha.1).1 hs.1)).elim, fun h => (hi h.1.1).elim⟩

end TensorEngine.TP4Class.Analytic
