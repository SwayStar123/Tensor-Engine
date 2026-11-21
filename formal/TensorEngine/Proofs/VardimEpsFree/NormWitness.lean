import TensorEngine.Proofs.VardimEpsFree.Master
import TensorEngine.Proofs.VardimEpsFree.Normalization
import TensorEngine.Proofs.VardimReal.Identified

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

/-- From h = Aᵀ1, B acts on h, its centered version, LayerNorm(h) and RMSNorm(h), in that order. -/
def normalizationSpec : Spec Bool where
  M := 2
  source := fun _ => false
  target := fun _ => true
  mat := fun k => if k = 0 then 0 else 1
  tr := fun k => decide (k = 0)
  σ := fun _ => 1
  φ := fun
    | 0, _, _ => 1
    | 1, _, u => u 0
    | 2, μ, u => u 0 - μ 1
    | 3, μ, u => (u 0 - μ 1) / Real.sqrt (μ 2)
    | 4, μ, u => u 0 / Real.sqrt (μ 3)
    | _, _, _ => 0
  ψ := fun
    | 1, _, u => u 0
    | 2, μ, u => (u 0 - μ 1) ^ 2
    | 3, _, u => u 0 ^ 2
    | _, _, _ => 0
  momentClass := fun _ => false

theorem normalizationSpec_prefix_pl : FeedbackPLProgram normalizationSpec 3 4 1 := by
  sorry

/-- The first row coordinate retains its transposed Gaussian marginal in each denominator's prefix. -/
theorem normalizationSpec_first_marginal (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) (β : ℕ → ℝ)
    {t : ℕ} (ht : 0 < t) (ht' : t ≤ 3) (g : ℝ → ℝ) (hg : Continuous g) :
    (normalizationSpec.freeze β).realLimit ρ false (fun u : Fin t → ℝ => g (u ⟨0, ht⟩)) =
      ∫ x, g x ∂gaussianReal 0 (ρ true / ρ false).toNNReal := by
  sorry

theorem normalizationSpec_centres (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    normalizationSpec.alpha ρ 1 = 0 ∧ normalizationSpec.alpha ρ 2 = ρ true / ρ false ∧
      normalizationSpec.alpha ρ 3 = ρ true / ρ false := by
  sorry

theorem normalizationSpec_local {α : ℕ → ℝ} (hv : 0 < α 2) (hs : 0 < α 3) :
    ∃ L : ℝ, LocalFeedbackPLProgram normalizationSpec 5 α (min (α 2) (α 3) / 2) L 1 := by
  sorry

private theorem normalizationSpec_frozen_meanSq (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c)
    (k : Fin 5) (hk : (k : ℕ) = 3 ∨ (k : ℕ) = 4) :
    (normalizationSpec.freeze (normalizationSpec.alpha ρ)).realLimit ρ (normalizationSpec.outputClass k)
      (fun u : Fin 5 → ℝ => u k * u k) = 1 := by
  sorry

/-- P71 Cor 14 yields unit output mean squares after both ε-free normalisations in this rectangular program. -/
theorem rmsNorm_layerNorm_real_ratios (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c)
    {n : ℕ → Bool → ℕ} {ν : ℕ → ℕ} (hν : Tendsto ν atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) :
    normalizationSpec.alpha ρ 2 = ρ true / ρ false ∧ normalizationSpec.alpha ρ 3 = ρ true / ρ false ∧
      Programs.CvP (fun m => law normalizationSpec (n m))
        (fun m W => empMoment normalizationSpec (n m) W 3 2) 1 ∧
      Programs.CvP (fun m => law normalizationSpec (n m))
        (fun m W => empMoment normalizationSpec (n m) W 4 2) 1 ∧
      FixedRatioFeedbackLimit normalizationSpec 5 ρ n := by
  obtain ⟨_, hv, hs⟩ := normalizationSpec_centres ρ hρ
  have hpos := div_pos (hρ true) (hρ false)
  obtain ⟨L, hL⟩ := normalizationSpec_local (α := normalizationSpec.alpha ρ)
    (by simpa only [hv] using hpos) (by simpa only [hs] using hpos)
  have hmaster := local_feedback_master_real_ratios hL hρ hν hn
  have hsq (k : Fin 5) (hk : (k : ℕ) = 3 ∨ (k : ℕ) = 4) :
      Programs.CvP (fun m => law normalizationSpec (n m))
        (fun m W => empMoment normalizationSpec (n m) W k 2) 1 := by
    let j := Fin.castAdd 5 k
    let test (u : Fin (5 + 5) → ℝ) : ℝ := u j * u j
    have havg := hmaster.average (normalizationSpec.outputClass k) test (pseudoLipschitz_mul_coord j j)
    refine (havg.congr (fun m W => stackedAverage_output_meanSq normalizationSpec (n m) W k)).congr_lim ?_
    -- The left half of the stacked row contains the original output coordinate.
    have htest :
        (fun u : Fin 5 → ℝ => test (stackedRow normalizationSpec (normalizationSpec.outputClass k)
          (normalizationSpec.alpha ρ) u)) = (fun u : Fin 5 → ℝ => u k * u k) := by
      funext u
      simp only [test, j, stackedRow, Fin.append_left]
    rw [htest]
    exact normalizationSpec_frozen_meanSq ρ hρ k hk
  exact ⟨hv, hs, hsq 3 (Or.inl rfl), hsq 4 (Or.inr rfl), hmaster⟩

#print axioms rmsNorm_layerNorm_real_ratios

end TensorEngine.VardimReal
