/- Programs without transposes (NETSOR⊤+ with matrix reuse, forward uses only): bounded moments with no rank
   hypothesis.

   In the exact resampling (`GenX.resampleGen_law`) a forward-only program has no Ż terms: the new G-var of
   instruction k is Σ_(s ≤ k) L_ks a_s with a_s = e_s or 0 (e_s the s-th column of an iid N(0, 1) array) and
   Σ_s L_ks² ≤ ⟨x̃^k, x̃^k⟩_n, whatever the pivots. So |g^k_i| ≤ ms(x̃^k)^(1/2) ‖E_i‖ row by row, and bounded input mean
   squares give bounded moments of every order (`momBdd_noTr`). With jointly pseudo-Lipschitz φ, ψ the input mean
   squares are bounded by the earlier moments (`momBdd_noTr_jointPL`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.Programs.General.X.MMom

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- **No transposes: bounded input mean squares give bounded moments of every order**, for any measurable input map
    (moments, outer events, anything), with no pivot or rank hypothesis. -/
theorem momBdd_noTr (X : GenX.InMap) (hX : GenX.Meas X) (K : ℕ) (htr : ∀ k < K, tr k = false)
    (hin : ∀ k < K, Stab.BddInProb (fun n Ws => Stab.ms (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k))) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr X n K Ws) := by
  sorry

variable (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- No transposes, jointly pseudo-Lipschitz φ, ψ: bounded moments of every order. -/
theorem momBdd_noTr_jointPL (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) (htr : ∀ k < K, tr k = false) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  sorry

end TensorEngine.Programs.NoRank
