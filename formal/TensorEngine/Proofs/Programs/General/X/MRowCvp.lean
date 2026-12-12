/- Nondegenerate jointly pseudo-Lipschitz programs. -/
import TensorEngine.Proofs.Programs.Rate.Master

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

variable {φ ψ} (hφ : JointPL φ) (hψ : JointPL ψ)

private lemma pivots_of_nonDegenerate {K : ℕ} (hND : NonDegenerateG mat tr σ φ ψ K) :
    PivotsOK mat tr σ φ ψ K K :=
  fun u j hu hj _ hm => Or.inl (hND u j hu hj hm)

include hφ hψ

/-- **Convergence of the parameters, including the moments.** Under `NonDegenerateG … K`, every empirical
    parameter up to stage K converges in probability to the limit parameter. -/
theorem thetaHatGM_cvp {K : ℕ} (hND : NonDegenerateG mat tr σ φ ψ K) :
    ∀ k, k ≤ K → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q) (thetaStarG mat tr σ φ ψ K k s t q) :=
  thetaHatGM_cvp_deg mat tr σ hφ hψ le_rfl (pivots_of_nonDegenerate mat tr σ hND)

/-- **Master theorem for NETSOR⊤+ programs** (scalar moments of earlier G-vars entering later nonlinearities as
    coefficients; any number of forward and transposed uses of each matrix, in any order), in probability, under
    `NonDegenerateG … K`. -/
theorem netsorGenM_master (K : ℕ) (hND : NonDegenerateG mat tr σ φ ψ K) :
    ∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) :=
  netsorGenM_master_deg mat tr σ hφ hψ le_rfl (pivots_of_nonDegenerate mat tr σ hND)

theorem netsorGenM_moments (K : ℕ) (hND : NonDegenerateG mat tr σ φ ψ K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}) atTop (𝓝 0) :=
  netsorGenM_moments_deg mat tr σ hφ hψ K (pivots_of_nonDegenerate mat tr σ hND) hb

theorem netsorGenM_moments_lt (K : ℕ) (hND : NonDegenerateG mat tr σ φ ψ K) {b : ℕ} (hb : b < K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b|}) atTop (𝓝 0) := by
  rw [momStar_eq mat tr σ φ ψ hb]
  exact netsorGenM_moments mat tr σ hφ hψ K hND hb.le

theorem netsorGenM_moment_top (K : ℕ) (hND : NonDegenerateG mat tr σ φ ψ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
            (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) :=
  netsorGenM_moments mat tr σ hφ hψ K hND le_rfl

end TensorEngine.Programs.GenX
