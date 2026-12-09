/- The class-𝒜 form of the corrected parameter-controlled NETSOR⊤+ master theorem (G5b, P447 Thm 1.4), in
   probability: for a program in class 𝒜 under rank stability, every moment and every average of a class-𝒜 test
   converges. The proof is the piecewise one (exact resampling, the row-map identity, the stage induction θ̂ → θ*,
   `lln_param_reg`) with `LocReg.comp_cont` in place of the induction on piecewise syntax. TP III [A:144-159] is
   false as printed (P70 §1: its test 𝟏{x ≠ y} is discontinuous on the limit diagonal); continuity at the limit a.e.
   is the missing hypothesis. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.NonSmooth.ClassA
import TensorEngine.Proofs.Programs.NonSmooth.Osc

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- **Master theorem for class 𝒜, test functions.** For a Borel test f of the K G-vars that is polynomially bounded
    and continuous at Z(ξ) for a.e. ξ, (1/n) Σ_i f(g_i) → E f(Z) in probability. -/
theorem netsorA_master {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K)
    {f : (Fin K → ℝ) → ℝ} (hfm : Measurable f) (hf : RegAt f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
        - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  sorry

/-- **Master theorem for class 𝒜, moments.** Every moment m_b, b ≤ K, converges in probability to
    E ψ_b(m*_(<b); Z^(<b)). -/
theorem netsorA_moments {K : ℕ} (hA : ClassA mat tr σ φ ψ K) (hRS : RankStableG mat tr σ φ ψ K) :
    ∀ b ≤ K, ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}) atTop (𝓝 0) := by
  sorry

end TensorEngine.Programs.GenX.NonSmooth
