import TensorEngine.Proofs.WidthRegion.Closeness

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi stdG)

noncomputable section

namespace TensorEngine.WidthRegion

/-- E[Z h(Z)], the limiting mean coefficient. -/
def meanCoeff (h : ℝ → ℝ) : ℝ := ∫ t, t * h t ∂gaussianReal 0 1

/-- E[h(Z)²], the limiting variance. -/
def varCoeff (h : ℝ → ℝ) : ℝ := ∫ t, h t ^ 2 ∂gaussianReal 0 1

lemma centre_eq_psi (h v : ℝ → ℝ) (γ : ℝ) :
    centre h v γ = Psi v (γ * meanCoeff h) (varCoeff h).toNNReal := rfl

/-- The fibre over g of the class-b miss event. -/
def badFibre (a b : ℕ) (h v : ℝ → ℝ) (ε : ℝ) (g : Fin a → ℝ) : Set (Fin b → ℝ) :=
  {z | ε ≤ |(∑ j, v (mixture h g z j)) / b - centre h v (√((a : ℝ) / b))|}

lemma mixture_sum_eq (a b : ℕ) (h v : ℝ → ℝ) (g : Fin a → ℝ) (z : Fin b → ℝ) :
    (∑ j, v (mixture h g z j)) / b =
      Yavg v b (√((a : ℝ) / b) * meanProd h g) (meanSq h g) z := rfl

section
variable {h v : ℝ → ℝ} {C : ℝ} {p : ℕ}

/-- Fibre bound for a good g: closeness of the moving centre reduces it to the Gaussian-average fibre bound. -/
lemma fibre_good (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p))
    (hv₀ : 0 < varCoeff h) (s : ℕ) {ε : ℝ} (hε : 0 < ε) :
    ∃ c K : ℝ, 0 < c ∧ 0 ≤ K ∧ ∀ (a n : ℕ) (g : Fin a → ℝ) (θ R : ℝ), 0 < θ →
      θ ≤ c / (1 + √((a : ℝ) / (n + 1 : ℕ))) ^ (p + 1) →
      |meanProd h g - meanCoeff h| < θ → |meanSq h g - varCoeff h| < θ →
      0 < n → (2 + |meanCoeff h| + varCoeff h) * (1 + √((a : ℝ) / (n + 1 : ℕ))) ≤ R →
      2 * C * R ^ p * kap p ≤ ε / 2 * ((n : ℝ) + 1) / 4 →
      stdPi (n + 1) (badFibre a (n + 1) h v ε g) ≤
        ENNReal.ofReal (K * R ^ (p * (2 * (s + 1))) / ((n : ℝ) + 1) ^ s) := by
  have hC := nonneg_of_growth hv
  obtain ⟨K, hK0, hKb⟩ := fibre_bound hvm hv hC s (half_pos hε)
  set d := meanCoeff h with hd
  set v₀ := varCoeff h with hv₀def
  refine ⟨min (min 1 (√v₀ / 2)) (min (v₀ / 2) (ε / (2 * (closeConst C p d v₀ + 1)))), K,
    by
      have := closeConst_nonneg C p d hv₀
      have : 0 < √v₀ := Real.sqrt_pos.2 hv₀
      positivity, hK0, ?_⟩
  intro a n g θ R hθ hθc hD hV hn hR hΨ
  sorry

end

end TensorEngine.WidthRegion
