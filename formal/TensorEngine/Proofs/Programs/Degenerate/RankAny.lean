/- Rank and zero stability for any vectors (TP3 `thm:rankstabilitymain`, TP1/TP2 `lemma:zerofunStability`), exact at
   every width, for programs whose degenerate uses do not read the moments: every executed G-var row is a value of the
   limit row map (`rows_mem_range`), and a continuous function of the row that vanishes at almost every limit row
   vanishes at every limit row (the Gaussian charges open sets). -/
import TensorEngine.Proofs.Programs.Degenerate.Bridge

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- **Every executed row is a value of the limit row map** (stage K, degenerate uses moment-free): the zero-pivot
    uses are exact (`exact_of_momentFree`), then `rows_mem_range_stage`. -/
theorem rows_mem_range (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ} (hMF : DegMomentFree mat tr σ φ ψ K) (n : ℕ)
    (Ws : Idx M n → ℝ) (j : Fin n) :
    ∃ ξ, zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ = gvarsT mat tr (xM σ φ ψ) n K Ws j :=
  rows_mem_range_stage mat tr σ hφ hψ le_rfl (exact_of_momentFree mat tr σ hφ hψ hMF) n Ws j

/-- **Zero stability, exact at every width** (TP1/TP2 `lemma:zerofunStability` with the in-probability hypothesis):
    f ≥ 0 pseudo-Lipschitz with averages → 0 in probability vanishes at every executed row. -/
theorem zero_stability (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ} (hMF : DegMomentFree mat tr σ φ ψ K)
    {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) (h0 : ∀ x, 0 ≤ f x)
    (havg : ∀ ε > 0, Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n|}) atTop (𝓝 0))
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) : f (gvarsT mat tr (xM σ φ ψ) n K Ws j) = 0 := by
  obtain ⟨ξ, hξ⟩ := rows_mem_range mat tr σ hφ hψ hMF n Ws j
  rw [← hξ]
  exact limit_zero_of_avg mat tr σ hφ hψ le_rfl
    (pivotsOK_of_rankStable mat tr σ (rankStableG_of_degMomentFree mat tr σ hφ hψ K hMF) K) hf h0 havg ξ

/-- **Rank stability for any vectors, exact at every width** (TP3 `thm:rankstabilitymain`): for continuous functions
    y, f_i of the G-var row, Z^y = Σ b_i Z^(f_i) almost surely implies y = Σ b_i f_i at every executed row. -/
theorem rank_stability_any (hφ : JointPL φ) (hψ : JointPL ψ) {K m : ℕ} (hMF : DegMomentFree mat tr σ φ ψ K)
    (y : (Fin K → ℝ) → ℝ) (f : Fin m → (Fin K → ℝ) → ℝ) (b : Fin m → ℝ) (hy : Continuous y)
    (hf : ∀ i, Continuous (f i))
    (hZ : ∀ᵐ ξ ∂(stdPi K), y (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ)
      = ∑ i, b i * f i (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ))
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) :
    y (gvarsT mat tr (xM σ φ ψ) n K Ws j) = ∑ i, b i * f i (gvarsT mat tr (xM σ φ ψ) n K Ws j) := by
  have hz := continuous_zGM mat tr σ hφ (thetaStarG mat tr σ φ ψ K K)
  have := isOpenPosMeasure_stdPi K
  have heq := (Continuous.ae_eq_iff_eq (stdPi K) (hy.comp hz)
    (continuous_finsetSum _ fun i _ => continuous_const.mul ((hf i).comp hz))).1 hZ
  obtain ⟨ξ, hξ⟩ := rows_mem_range mat tr σ hφ hψ hMF n Ws j
  rw [← hξ]
  exact congrFun heq ξ

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- Rank stability for any vectors of a general NETSOR⊤ program, exact at every width. -/
theorem netsorGen_rank_stability (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K m : ℕ}
    (y : (Fin K → ℝ) → ℝ) (f : Fin m → (Fin K → ℝ) → ℝ) (b : Fin m → ℝ) (hy : Continuous y)
    (hf : ∀ i, Continuous (f i))
    (hZ : ∀ᵐ ξ ∂(stdPi K), y (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ)
      = ∑ i, b i * f i (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ))
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) :
    y (gvarsT mat tr σ φ n K Ws j) = ∑ i, b i * f i (gvarsT mat tr σ φ n K Ws j) := by
  rw [zG_eq_genX mat tr σ φ K] at hZ
  rw [gvarsT_eq_genX mat tr σ φ n]
  exact GenX.rank_stability_any mat tr σ (jointPL_phiMF φ hφ) jointPL_psi0
    (GenX.degMomentFree_of_momentFree mat tr σ _ _ (momentFree_phiMF φ) K) y f b hy hf hZ n Ws j

/-- Zero stability of a general NETSOR⊤ program, exact at every width. -/
theorem netsorGen_zero_stability (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {K : ℕ}
    {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) (h0 : ∀ x, 0 ≤ f x)
    (havg : ∀ ε > 0, Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (gvarsT mat tr σ φ n K Ws i)) / n|}) atTop (𝓝 0))
    (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) : f (gvarsT mat tr σ φ n K Ws j) = 0 := by
  simp_rw [gvarsT_eq_genX mat tr σ φ] at havg ⊢
  exact GenX.zero_stability mat tr σ (jointPL_phiMF φ hφ) jointPL_psi0
    (GenX.degMomentFree_of_momentFree mat tr σ _ _ (momentFree_phiMF φ) K) hf h0 havg n Ws j

end TensorEngine.Programs
