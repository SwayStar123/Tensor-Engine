/- Freshness conditions on the limit Cholesky factor `cholL` of the relu batch program: sufficient proof devices for
   `KinksOK` when B > 1, not claimed necessary (numerically, the kink mass still shrinks where they fail). They are
   implied by `NonDegenerateG` plus the last forward pivot (`fresh_of_nonDegenerate`) and are pivot-like conditions on
   the factor. -/
import TensorEngine.Proofs.BatchLimit.Defs
import TensorEngine.Proofs.Programs.General.X.MDefs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs

namespace Cfg

variable (c : Cfg)

/-- The limit Cholesky entry L*_ij of instruction i on instruction j: the stage-i limit Gram matrix of the inputs, as
    in `NonDegenerateG` (0 across classes and for j > i). -/
def cholL (i j : ℕ) : ℝ :=
  GenX.cholK c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K i i j

/-- **Forward freshness.** At every sub-step s ≥ P some direction w of the Cholesky coordinates gives the forward row
    of s a nonzero component and the rows of the earlier steps' batch sub-steps none (when η ≠ 0). Sufficient; not
    claimed necessary. -/
def FwdFresh : Prop :=
  ∀ s, c.P ≤ s → s < c.nb → ∃ w : ℕ → ℝ,
    (c.η ≠ 0 → ∀ q < c.cut s, c.ex q < c.B →
      ∑ j ∈ Finset.range (c.fIdx q + 1), c.cholL (c.fIdx q) j * w j = 0) ∧
    ∑ j ∈ Finset.range (c.fIdx s + 1), c.cholL (c.fIdx s) j * w j ≠ 0

/-- **Backward freshness.** For every sub-step s ≥ P (the last step's evaluation blocks included) and every set S of
    the previous step's batch sub-steps (any sign pattern) with some ⟨x_q, x_s⟩ ≠ 0, the gram-weighted sum of their
    backward rows has a nonzero entry on a backward use of that step. Sufficient; not claimed necessary. -/
def BwdFresh : Prop :=
  c.η ≠ 0 → ∀ s, c.P ≤ s → s < c.nb → ∀ S : Finset ℕ,
    (∀ q ∈ S, c.cut s - c.P ≤ q ∧ q < c.cut s ∧ c.ex q < c.B) → (∃ q ∈ S, c.gram (c.ex q) (c.ex s) ≠ 0) →
    ∃ q', c.cut s - c.P ≤ q' ∧ q' < c.cut s ∧ c.ex q' < c.B ∧
      ∑ q ∈ S, c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q') ≠ 0

end Cfg

end TensorEngine.BatchLimit
