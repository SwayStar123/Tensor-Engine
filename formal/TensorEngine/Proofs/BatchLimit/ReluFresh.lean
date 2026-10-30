/- Freshness conditions for the relu batch program: sufficient proof devices for `KinksOK` when B > 1, not necessary
   (numerically, the kink mass still shrinks in examples where they fail).

   Both conditions are about the limit Cholesky factor of the batch program's inputs (`cholL`), the same factor whose
   diagonal is the pivot of `NonDegenerateG`. They are weaker than nonzero pivots: a zero pivot inside a step is
   allowed. -/
import TensorEngine.Proofs.BatchLimit.Idx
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

/-- **Forward freshness.** At every sub-step s of a step t ≥ 1 some direction w of the limit Cholesky coordinates
    gives the limit forward row of s a nonzero component while leaving the rows of the batch examples of the earlier
    steps unchanged (when η ≠ 0). In the Gram-Schmidt reading this says that relu(h1_s) is not in the span of their
    features; that reading is not formalized when pivots vanish. Sufficient, not necessary. -/
def FwdFresh : Prop :=
  ∀ s, c.P ≤ s → s < c.nb → ∃ w : ℕ → ℝ,
    (c.η ≠ 0 → ∀ q < c.cut s, c.ex q < c.B →
      ∑ j ∈ Finset.range (c.fIdx q + 1), c.cholL (c.fIdx q) j * w j = 0) ∧
    ∑ j ∈ Finset.range (c.fIdx s + 1), c.cholL (c.fIdx s) j * w j ≠ 0

/-- **Backward freshness.** For every sub-step s of a step t ≥ 1 (the evaluation-only blocks of the last step
    included: the moment ψ_K reads their h1), and every set S of batch sub-steps of
    step t − 1 (a sign pattern of their h1) with some ⟨x_q, x_s⟩ ≠ 0, the gram-weighted sum of their limit backward
    rows has a nonzero entry on a backward use of step t − 1. In the Gram-Schmidt reading, the combination
    Σ_S ⟨x_q, x_s⟩ δh2_q is not in the span of the earlier steps' δh2. Sufficient, not necessary. S ranges over every
    subset, including sign patterns of limit probability 0 (restricting to positive-probability patterns would need
    the stage-a limit law in the statement; such patterns are null pieces in the proof anyway). -/
def BwdFresh : Prop :=
  c.η ≠ 0 → ∀ s, c.P ≤ s → s < c.nb → ∀ S : Finset ℕ,
    (∀ q ∈ S, c.cut s - c.P ≤ q ∧ q < c.cut s ∧ c.ex q < c.B) → (∃ q ∈ S, c.gram (c.ex q) (c.ex s) ≠ 0) →
    ∃ q', c.cut s - c.P ≤ q' ∧ q' < c.cut s ∧ c.ex q' < c.B ∧
      ∑ q ∈ S, c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q') ≠ 0

end Cfg

end TensorEngine.BatchLimit
