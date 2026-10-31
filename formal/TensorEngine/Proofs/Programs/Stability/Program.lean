/- Stability of programs (round 3): the program stability theorems with the operator-norm bound discharged
   (`opNormBound_holds`, C = 8, so C² = 64). Gaussian law only (the default `P`): the bound is proved for `matsLaw`.

   * `gvars_msClose'`: `gvars_msClose` without the `OpNormBound M` hypothesis.
   * `gvars_msApprox64`: `gvars_msApprox` with C = 8 (inputs within θ k ⇒ G-var within 64 θ k). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.Stability.Perturb

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Stab

variable {M : ℕ}

theorem gvars_msClose' (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : GenX.InMap) (K : ℕ)
    (hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → MsToZero (fun n Ws i =>
          GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s)) →
        MsToZero (fun n Ws => GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
          - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k)) :
    ∀ s : Fin K, MsToZero (fun n Ws i => GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) :=
  gvars_msClose (opNormBound_holds M) mat tr X X' K hin

theorem gvars_msApprox64 (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : GenX.InMap) (K : ℕ) (θ : ℕ → ℝ)
    (hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → MsApprox (64 * θ s) (fun n Ws i =>
          GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s)) →
        MsApprox (θ k) (fun n Ws => GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
          - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k)) :
    ∀ s : Fin K, MsApprox (64 * θ s) (fun n Ws i =>
      GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) := by
  have h64 : (8 : ℝ) ^ 2 = 64 := by norm_num
  have h := gvars_msApprox mat tr X X' K (opNormBoundC_eight M) θ
    (fun k hk hs => hin k hk (by simpa only [h64] using hs))
  intro s
  simpa only [h64] using h s

end TensorEngine.Programs.Stab
