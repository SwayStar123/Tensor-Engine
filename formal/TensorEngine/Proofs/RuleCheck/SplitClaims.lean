/- The split's decomposition (`SplitHyp`) from the proven claims, on the executed ops: a linear use's own split from
   `linear_init_coherent_identity_holds` (the input is the row's own component plus a remainder independent of the
   row: the coherent mean and the remainder's CLT noise add exactly), and a residual update's write split from
   `sum_of_mean_plus_noise_identity_holds` (writes identical in every block plus uncorrelated mean-zero rests). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.Sums
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.RuleCheck.SplitBasic
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- An init-coherent linear use split at one own scale `o` (`Split.own`), from claims.LINEAR_INIT_COHERENT: for every
    N ≥ 1 the input is x_j = c W_ij + z_j with the claim's hypotheses (row i's entries orthogonal, second moment sd²,
    fourth moment m4 ≤ M sd⁴, squares uncorrelated; z mean zero, in L², independent of the row), n of order
    N^fan_in; solve's own scale `o` bounds the own component's mean square (c sd)², and the op reads the input's mean
    square. Then `SplitHyp` holds for the output entry's second moment E[(Ops.linear kf W x)_i²]. -/
theorem splitHyp_linear_own_of_claim (op : OpInfo) (hk : op.kind = "linear") (o σ k : Exp) (μ : Option Exp)
    (ctx : Ctx) (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = true) (qrest : List (ℝ → ℝ))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (m nn : ℝ → ℕ) (kf c sd m4 : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (z : ∀ N, Fin (nn N) → Ω N → ℝ)
    (i : ∀ N, Fin (m N)) (hW4 : ∀ N j, MemLp (W N (i N) j) 4) (hz2 : ∀ N j, MemLp (z N j) 2)
    (horth : ∀ N j j', j ≠ j' → ∫ ω, W N (i N) j ω * W N (i N) j' ω = 0)
    (hsd : ∀ N j, ∫ ω, (W N (i N) j ω) ^ 2 = sd N ^ 2)
    (hsq : ∀ N j j', j ≠ j' → ∫ ω, (W N (i N) j ω) ^ 2 * (W N (i N) j' ω) ^ 2 = sd N ^ 4)
    (h4 : ∀ N j, ∫ ω, (W N (i N) j ω) ^ 4 = m4 N) (hz0 : ∀ N j, ∫ ω, z N j ω = 0)
    (hind : ∀ N, IndepFun (fun ω j => W N (i N) j ω) (fun ω j => z N j ω))
    (M : ℝ) (hm4 : ∀ N : ℝ, 1 ≤ N → m4 N ≤ M * sd N ^ 4) (hn : SizeTheta A r nn (fans op).1)
    (hs : Upper A r (fun N => sd N ^ 2) σ) (hk2 : Upper A r (fun N => kf N ^ 2) k)
    (ho : Upper A r (fun N => c N ^ 2 * sd N ^ 2) o) :
    SplitHyp A r ⟨some [o], none⟩ op (some ⟨some σ, μ, none⟩) ctx
      ((fun N => (∑ j, ∫ ω, (c N * W N (i N) j ω + z N j ω) ^ 2) / nn N) :: qrest)
      (fun N => ∫ ω, (Ops.linear (kf N) (fun i' j => W N i' j ω)
        (fun j => c N * W N (i N) j ω + z N j ω) (i N)) ^ 2) := by
  sorry

/-- A residual update whose branch input (index 1) is split at one identical-part scale `c` (`Split.means`), from
    claims.SUM_OF_MEAN_PLUS_NOISE: for every N ≥ 1, L blocks (L of order N^depth) write m + ξ_l per coordinate, m the
    part identical in every block, the ξ_l pairwise uncorrelated, mean zero, second moment s², in L², onto a start x0 in
    L²; solve's identical-part scale `c` bounds m², and the op reads the start's and one write's mean squares. Then
    `SplitHyp` holds for the second moment of the executed stack `Ops.residualStack`. -/
theorem splitHyp_residual_means_of_claim (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = false)
    (c k d : Exp) (p : Option ParamScales) (hp : pretrainedShape p = false) (ctx : Ctx)
    (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (qrest : List (ℝ → ℝ))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (L : ℝ → ℕ) (kf mean s : ℝ → ℝ) (x0 : ∀ N, Ω N → ℝ) (ξ : ∀ N, Fin (L N) → Ω N → ℝ)
    (hx0 : ∀ N, MemLp (x0 N) 2) (hξ2 : ∀ N l, MemLp (ξ N l) 2)
    (horth : ∀ N l l', l ≠ l' → ∫ ω, ξ N l ω * ξ N l' ω = 0) (hξ0 : ∀ N l, ∫ ω, ξ N l ω = 0)
    (hs : ∀ N l, ∫ ω, (ξ N l ω) ^ 2 = s N ^ 2) (hL : SizeTheta A r L d)
    (hk2 : Upper A r (fun N => kf N ^ 2) k) (hc : Upper A r (fun N => mean N ^ 2) c) :
    SplitHyp A r ⟨none, some [(1, [c])]⟩ op p ctx
      ((fun N => ∫ ω, (x0 N ω) ^ 2) :: (fun N => mean N ^ 2 + s N ^ 2) :: qrest)
      (fun N => ∫ ω, (Ops.residualStack (kf N) (x0 N ω) (fun l => mean N + ξ N l ω)) ^ 2) := by
  sorry

end TensorEngine.Rules
