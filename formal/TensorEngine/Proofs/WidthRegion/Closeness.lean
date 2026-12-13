import TensorEngine.Proofs.WidthRegion.ClassTail

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.WidthRegion

lemma exp_sub_one_le {u : ℝ} (h0 : 0 ≤ u) (h1 : u ≤ 1 / 2) : Real.exp u - 1 ≤ 2 * u := by
  have h := Real.add_one_le_exp (-u)
  have hpos : 0 < Real.exp (-u) := Real.exp_pos _
  have e : Real.exp u * Real.exp (-u) = 1 := by rw [← Real.exp_add]; simp
  have h2 : 1 - u ≤ Real.exp (-u) := by linarith
  have h3 : Real.exp u * (1 - u) ≤ 1 := by
    calc Real.exp u * (1 - u) ≤ Real.exp u * Real.exp (-u) :=
          mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le
      _ = 1 := e
  nlinarith [Real.exp_pos u]

section
variable {v : ℝ → ℝ} {C : ℝ} {p : ℕ}

/-- The constant of the closeness estimate. -/
def closeConst (C : ℝ) (p : ℕ) (d v₀ : ℝ) : ℝ :=
  √((2 * C) ^ 2 * (2 + |d| + v₀) ^ (p * 2) * kap (p * 2)) * (2 / √v₀ + 2 * √(3 / 2) / v₀)

lemma closeConst_nonneg (C : ℝ) (p : ℕ) (d v₀ : ℝ) : 0 ≤ closeConst C p d v₀ := by
  unfold closeConst
  have := kap_nonneg (p * 2)
  positivity

/-- Gaussian averages at the empirical mean and variance are close to those at the limit. -/
lemma psi_close_empirical (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) {d v₀ : ℝ}
    (hv₀ : 0 < v₀) {γ θ D V : ℝ} (hγ : 0 ≤ γ) (hθ0 : 0 < θ) (hθ1 : θ ≤ 1) (hθv : θ ≤ v₀ / 2)
    (hγθ : γ * θ ≤ √v₀ / 2) (hD : |D - d| < θ) (hV : |V - v₀| < θ) :
    |Psi v (γ * D) V.toNNReal - Psi v (γ * d) v₀.toNNReal| ≤
      closeConst C p d v₀ * ((1 + γ) ^ (p + 1) * θ) := by
  have hC := nonneg_of_growth hv
  have hVlow : v₀ / 2 ≤ V := by linarith [(abs_lt.1 hV).1]
  have hVpos : 0 < V := by linarith
  have hV0 : V.toNNReal ≠ 0 := by
    rw [Ne, Real.toNNReal_eq_zero, not_le]
    exact hVpos
  have hv0 : v₀.toNNReal ≠ 0 := by
    rw [Ne, Real.toNNReal_eq_zero, not_le]
    exact hv₀
  have hcl := psi_close hvm hv hC (γ * D) (γ * d) hV0 hv0
  refine hcl.trans ?_
  sorry

end

end TensorEngine.WidthRegion
