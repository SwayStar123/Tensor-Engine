/- Stage parameters in probability for class 𝒜 and piecewise programs. -/
import TensorEngine.Proofs.Programs.Resampling.ClassInclusions
import TensorEngine.Proofs.Programs.Resampling.Master

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)

open ParamControlled Rate

/-- **Convergence of the parameters, including the moments**, for class-𝒜 programs. Under `PivotsOK … K k0`
    (implied by `RankStableG`, hence by `NonDegenerateG`) and `ClassA … K`, every empirical parameter up to stage
    min(K, k0) converges in probability to the limit parameter. -/
theorem thetaHatA_cvp {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K k0 : ℕ}
    (hOK : PivotsOK mat tr σ φ ψ K k0) (hA : ClassA mat tr σ φ ψ K) :
    ∀ k, k ≤ K → k ≤ k0 → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q)
      (thetaStarG mat tr σ φ ψ K k s t q) := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  intro k hk hk0
  exact (master rateIdeal_probRate p (global_to_local p hA) hk
    (fun u j hu hj h => hOK u j hu hj (h.trans_le hk0))).1

variable {eφ eψ : (a : ℕ) → PExpr (a + a)}

/-- **Convergence of the parameters, including the moments**, for piecewise nonlinearities (corollary of
    `thetaHatA_cvp`). -/
theorem thetaHatPW_cvp (hφ : PWF eφ) (hψ : PWF eψ) {K k0 : ℕ}
    (hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K k0) (hKO : KinksOK mat tr σ eφ eψ K) :
    ∀ k, k ≤ K → k ≤ k0 → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E s t q)
      (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k s t q) :=
  thetaHatA_cvp mat tr σ hOK (classA_of_pw mat tr σ hφ hψ hKO)

end TensorEngine.Programs.GenX.NonSmooth
