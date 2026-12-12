/- Class-𝒜 row tests and moments in probability. -/
import TensorEngine.Proofs.Programs.Resampling.Readouts

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

open ParamControlled Rate

/-- **Master theorem at stage k for class 𝒜**, under the pivots before k (`PivotsOK … K k`): for a Borel test f of
    the first k G-vars that is polynomially bounded and continuous at Z(ξ) for a.e. ξ, (1/n) Σ_i f(g_i) → E f(Z) in
    probability. -/
theorem netsorA_master_stage {K k : ℕ} (hk : k ≤ K) (hOK : PivotsOK mat tr σ φ ψ K k)
    (hA : ClassA mat tr σ φ ψ K) {f : (Fin k → ℝ) → ℝ} (hfm : Measurable f)
    (hf : RegAt f (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k Ws i)) / n
        - ∫ ξ, f (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) ∂(stdPi k)|}) atTop (𝓝 0) := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  exact master_rows rateIdeal_probRate p (global_to_local p hA) hk hOK f hfm hf

/-- **Master theorem for class 𝒜, test functions.** For a Borel test f of the K G-vars that is polynomially bounded
    and continuous at Z(ξ) for a.e. ξ, (1/n) Σ_i f(g_i) → E f(Z) in probability. -/
theorem netsorA_master {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K)
    {f : (Fin K → ℝ) → ℝ} (hfm : Measurable f) (hf : RegAt f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
        - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) :=
  netsorA_master_stage mat tr σ le_rfl (pivotsOK_of_rankStable mat tr σ hRS K) hA hfm hf

theorem netsorA_moments {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K) :
    ∀ b ≤ K, ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}) atTop (𝓝 0) := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  exact master_moments rateIdeal_probRate p (global_to_local p hA) le_rfl
    (pivotsOK_of_rankStable mat tr σ hRS K)

theorem netsorA_moments_lt {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K)
    {b : ℕ} (hb : b < K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b|}) atTop (𝓝 0) := by
  rw [momStar_eq mat tr σ φ ψ hb]
  exact netsorA_moments mat tr σ hA hRS b hb.le

theorem netsorA_moment_top {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
            (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) :=
  netsorA_moments mat tr σ hA hRS K le_rfl

end TensorEngine.Programs.GenX.NonSmooth
