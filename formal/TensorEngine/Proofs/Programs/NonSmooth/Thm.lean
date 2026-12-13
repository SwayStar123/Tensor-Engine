/- The master theorem for NETSOR⊤+ programs with piecewise pseudo-Lipschitz nonlinearities: averages of
   piecewise test functions (in particular every pseudo-Lipschitz one) and every moment converge in probability
   (`netsorPW_master_pw`, `netsorPW_master`, `netsorPW_moments`), under rank stability (`RankStableG`, implied
   by `NonDegenerateG`, `rankStable_of_nonDegenerate`) and no atoms at the kinks (`KinksOK`). Corollaries of
   the class-𝒜 master theorem (`ThmA.lean`) via `classA_of_pw`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.ThmA
import TensorEngine.Proofs.Programs.Resampling.Rank

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

section
open ParamControlled

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {eφ eψ : (a : ℕ) → PExpr (a + a)} {K : ℕ}
variable (hφ : PWF eφ) (hψ : PWF eψ) (hKO : KinksOK mat tr σ eφ eψ K)
include hφ hψ hKO

theorem rankStableG_pw (hMF : DegMomentFree mat tr σ (pwFun eφ) (pwFun eψ) K) :
    RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K := by
  let p : Spec M := ⟨mat, tr, σ, pwFun eφ, pwFun eψ, K⟩
  exact rankStableI_of_degMomentFree_A p Rate.rateIdeal_probRate
    (global_to_local p (classA_of_pw mat tr σ hφ hψ hKO)) hMF

end

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ eψ : (a : ℕ) → PExpr (a + a)}
variable (hφ : PWF eφ) (hψ : PWF eψ)
include hφ hψ

/-- **Master theorem at stage k, piecewise test functions**, under the pivots before k (`PivotsOK … K k`): for a
    well-formed piecewise expression f in the first k G-vars whose kinks have no atom under the stage-k limit law,
    (1/n) Σ_i f(g_i) → E f(Z) in probability. -/
theorem netsorPW_master_stage {K k : ℕ} (hk : k ≤ K) (hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K k)
    (hKO : KinksOK mat tr σ eφ eψ K) (f : PExpr k) (hf : f.WF)
    (hfk : f.NoKinkAtom (stdPi k) (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i,
        f.eval (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws i)) / n
        - ∫ ξ, f.eval (zG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) ξ) ∂(stdPi k)|})
        atTop (𝓝 0) :=
  netsorA_master_stage mat tr σ hk hOK (classA_of_pw mat tr σ hφ hψ hKO) (PExpr.measurable_eval f hf)
    (PExpr.regAt_eval f hf hfk)

/-- **Master theorem, piecewise test functions.** For a well-formed piecewise expression f in the K G-vars whose
    kinks have no atom under the limit law, (1/n) Σ_i f(g_i) → E f(Z) in probability. -/
theorem netsorPW_master_pw (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) (f : PExpr K) (hf : f.WF)
    (hfk : f.NoKinkAtom (stdPi K) (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K))) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i,
        f.eval (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws i)) / n
        - ∫ ξ, f.eval (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K)|})
        atTop (𝓝 0) :=
  netsorA_master mat tr σ (classA_of_pw mat tr σ hφ hψ hKO) hRS (PExpr.measurable_eval f hf)
    (PExpr.regAt_eval f hf hfk)

/-- **Master theorem for NETSOR⊤+ programs with piecewise nonlinearities** (pseudo-Lipschitz test functions). -/
theorem netsorPW_master (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) :
    ∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i,
          f (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K)|})
        atTop (𝓝 0) := fun _ _ _ hf =>
  netsorA_master mat tr σ (classA_of_pw mat tr σ hφ hψ hKO) hRS hf.continuous.measurable
    ⟨(PB.of_pl hf).2, ae_of_all _ fun _ => hf.continuous.continuousAt⟩

/-- The moments of the earlier stages converge in probability to the stored limit moments. -/
theorem netsorPW_moments_lt (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) {b : ℕ} (hb : b < K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF (pwFun eψ)
        (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b
        - pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) 4 b b|}) atTop (𝓝 0) :=
  netsorA_moments_lt mat tr σ (classA_of_pw mat tr σ hφ hψ hKO) hRS hb

/-- The moment of the last stage converges in probability. -/
theorem netsorPW_moment_top (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF (pwFun eψ)
        (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) K
        - ∫ ξ, pwFun eψ K (fun c : Fin K => pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) 4 c c)
            (zG mat tr σ (pwFun eφ) K (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) ξ) ∂(stdPi K)|})
        atTop (𝓝 0) :=
  netsorA_moment_top mat tr σ (classA_of_pw mat tr σ hφ hψ hKO) hRS

/-- **The moments of a program with piecewise nonlinearities converge in probability** (b ≤ K). -/
theorem netsorPW_moments (K : ℕ) (hRS : RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K)
    (hKO : KinksOK mat tr σ eφ eψ K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF (pwFun eψ)
        (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n K Ws) b
        - ∫ ξ, pwFun eψ b (fun c : Fin b => pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K b) 4 c c)
            (zG mat tr σ (pwFun eφ) b (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K b) ξ) ∂(stdPi b)|})
        atTop (𝓝 0) :=
  netsorA_moments mat tr σ (classA_of_pw mat tr σ hφ hψ hKO) hRS b hb

end TensorEngine.Programs.GenX.NonSmooth
