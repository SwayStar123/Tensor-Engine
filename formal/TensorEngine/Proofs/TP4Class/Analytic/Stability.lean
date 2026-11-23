import TensorEngine.Proofs.TP4Class.Analytic.Program
import TensorEngine.Proofs.TP4Class.Analytic.Activation
import TensorEngine.Proofs.TP4Class.Geometry

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory
open scoped Topology

variable {k d : ℕ}

def model (p : AbcParam (k + 1)) (d : ℕ) (φ : ℝ → ℝ) : Network k d := ⟨p, φ⟩

/-- The GP boundary violates even a realization-dependent logit bound [MP:20–22, 38–46, 384–409]. -/
theorem boundary_unbounded (N : Network k d) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hne : ∃ x, N.act x ≠ 0)
    (hb : N.param.initCost (Fin.last _) = 1/2) (ξ : Input d) (hx : ξ ≠ 0) :
    ∀ᵐ z ∂widthLaw k d, ∀ B : ℕ, ∃ᶠ n in atTop, B < |initialLogit N ξ n (z n)| := by
  sorry

-- [MP:57] “An abc-parametrization is stable iff all of the following are true (with intuitions in parentheses):”
-- [MP:62] “a_{L+1}+b_{L+1}\ge1/2.”  [MP:44] “f_{t}(\xi)=O_{*}(1)”.
-- SP, L=d=1, c=1, tanh, ξ=1: s=1/2, q=1, r=3/2. Conditional variance is mean(tanh²(Gᵢ)).
-- It tends to a positive number. Independent widths exceed each fixed Gaussian tail cutoff infinitely often.
/-- The SP singleton satisfies every listed facet and violates the product-space logit bound [TP4:685–702, MP:20–22]. -/
theorem standard_boundary_counterexample :
    let N := model (standard 1 1) 1 Real.tanh
    N.param.Pseudostable ∧ InitialStable N ∧ ¬ Stable N ∧
      ∀ᵐ z ∂widthLaw 0 1, ∀ B : ℕ, ∃ᶠ n in atTop, B < |initialLogit N 1 n (z n)| := by
  sorry

/-- A negative minimum forces a diverging preactivation at a first offending layer [MP:619–625, 292–296]. -/
theorem negative_r_unstable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitStable)
    (hr : p.r < 0) : ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  sorry

/-- Diverging output scalings have a noncancelling logit witness [MP:773–779, 1105–1115]. -/
theorem bad_output_unstable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitStable)
    (hr : 0 ≤ p.r) (hb : p.stepCost (Fin.last _) < 1 ∨ p.initCost (Fin.last _) + p.r < 1) :
    ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  sorry

theorem strict_readout_of_stable (N : Network k d) [NeZero d] (hφ : Smooth N.act)
    (hs : Stable N) : 1/2 < N.param.initCost (Fin.last _) := by
  classical
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  let ξ : Input d := fun _ => 1
  have hξ : ξ ≠ 0 := by
    intro he
    let i : Fin d := ⟨0, Nat.pos_of_ne_zero (NeZero.ne d)⟩
    have hi : (1 : ℝ) = 0 := congrFun he i
    exact one_ne_zero hi
  have hne : ∃ x, N.act x ≠ 0 := by
    by_contra hne
    have hzero (x : ℝ) : N.act x = 0 := by
      by_contra hx
      exact hne ⟨x, hx⟩
    obtain ⟨A, hA, h⟩ := ((hs.1 ξ hξ).1 .post (Fin.last k)).2
    obtain ⟨z, hz⟩ := h.exists
    obtain ⟨n, hn⟩ := hz.exists
    have hA' : A ≤ 0 := by
      simpa [widthScale, vector, Weights.x, hzero, Soundness.rms] using hn
    exact (not_le_of_gt hA) hA'
  have hi := (initial_iff N hφ hne).1 hs.1
  by_contra h
  have hb : N.param.initCost (Fin.last _) = 1 / 2 := le_antisymm (le_of_not_gt h) hi.2
  let u : Routine d :=
    { η := 0
      sample := fun _ => ξ
      loss := fun _ => id
      diff := fun _ => differentiable_id
      continuousGrad := fun _ => by simpa using continuous_const }
  obtain ⟨bound, hbound⟩ := (hs.2 u 0 ξ).2
  obtain ⟨z, hz, hbounded⟩ := ((boundary_unbounded N hφ hi hne hb ξ hξ).and hbound).exists
  obtain ⟨B, hB⟩ := exists_nat_gt (bound (initialHistory N z))
  apply hz B
  filter_upwards [hbounded] with n hn
  change |initialLogit N ξ n (z n)| ≤ bound (initialHistory N z) at hn
  exact not_lt_of_ge (hn.trans hB.le)

/-- TP4 Thm 3.3 with literal product-space almost-sure stability [MP:56–75, 606–611, 1121–1134]. -/
theorem stability_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) ↔ p.Pseudostable ∧ 1/2 < p.initCost (Fin.last _) := by
  by_cases hi : p.InitStable
  · by_cases hr : 0 ≤ p.r
    · by_cases hb : 1 ≤ p.stepCost (Fin.last _) ∧ 1 ≤ p.initCost (Fin.last _) + p.r
      · have hp : p.Pseudostable := ⟨hi, hr, hb⟩
        filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
        exact ⟨fun hs => ⟨hp, strict_readout_of_stable _ hφ hs⟩,
          fun h => stable_of_conditions _ hφ ha.1 hp h.2⟩
      · have bad : p.stepCost (Fin.last _) < 1 ∨ p.initCost (Fin.last _) + p.r < 1 := by
          by_cases h : 1 ≤ p.stepCost (Fin.last _)
          · exact Or.inr (lt_of_not_ge (fun h' => hb ⟨h, h'⟩))
          · exact Or.inl (lt_of_not_ge h)
        filter_upwards [bad_output_unstable p d hi hr bad] with φ hn
        exact ⟨fun hs => (hn hs).elim, fun h => (hb h.1.2.2).elim⟩
    · filter_upwards [negative_r_unstable p d hi (lt_of_not_ge hr)] with φ hn
      exact ⟨fun hs => (hn hs).elim, fun h => (hr h.1.2.1).elim⟩
  · filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
    exact ⟨fun hs => (hi ((initial_iff _ hφ ha.1).1 hs.1)).elim, fun h => (hi h.1.1).elim⟩

/-- In the quotient coordinates only the critical readout face is removed [MP:56–75]. -/
theorem stability_poly (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) ↔
      ((∀ i : Layer k, p.initCost i.castSucc = (1 - AbcParam.firstIndicator i) / 2) ∧
        coords p ∈ poly (k + 1)) ∧ 1 / 2 < (coords p).1 := by
  filter_upwards [stability_iff p d] with φ h
  simpa only [pseudostable_iff_poly, coords] using h

end TensorEngine.TP4Class.Analytic
