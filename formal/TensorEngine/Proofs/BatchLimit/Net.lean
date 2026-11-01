/- The executed batch SGD step and the program's arrays (definitions of the executed side). The per-example network
   and its backward maps are `Sample.lean`. One batch SGD step: learning rate η n on every weight, gradient
   = (1/B) Σ_(b<B) of the per-example gradients. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.BatchLimit.Defs
import TensorEngine.Proofs.BatchLimit.Sample
import TensorEngine.Proofs.Programs.General.X.MDefs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (xM momF gvarsT)

namespace Cfg

variable (c : Cfg)

/-- The example b as an input vector. -/
def inp (b : ℕ) : Fin c.d → ℝ := fun j => c.X b j

section Step

variable {n : ℕ}

/-- U after one batch SGD step (learning rate η n, mean over the B batch examples). -/
def stepU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin c.d → ℝ) (v : Fin n → ℝ) : Fin n → Fin c.d → ℝ :=
  fun i j => U i j - c.η * n * ((1 / (c.B : ℝ)) *
    ∑ b : Fin c.B, netGradU c.act c.dact (c.dl b) W U v (c.inp b) i j)

/-- W after one batch SGD step. -/
def stepW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin c.d → ℝ) (v : Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => W i j - c.η * n * ((1 / (c.B : ℝ)) *
    ∑ b : Fin c.B, netGradW c.act c.dact (c.dl b) W U v (c.inp b) i j)

/-- v after one batch SGD step. -/
def stepV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin c.d → ℝ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => v i - c.η * n * ((1 / (c.B : ℝ)) *
    ∑ b : Fin c.B, netGradV c.act (c.dl b) W U v (c.inp b) i)

end Step

section Arrays

variable {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ)

/-- The G-vars of the batch program at width n. -/
abbrev tG : Fin n → Fin c.K → ℝ := gvarsT c.tMat c.tTr (xM (fun _ => 1) c.tPhi c.tPsi) n c.K Ws

/-- The empirical moments of the program, by index. -/
abbrev tMo : ℕ → ℝ := fun b => momF c.tPsi (c.tG Ws) b

/-- The row of the full array, by index. -/
abbrev tRw (j : Fin n) : ℕ → ℝ := eg (c.tG Ws j)

/-- The executed network's weights after t batch SGD steps, starting from the program's arrays:
    U = [g_0, ..., g_(d-1)], W = W_0 (matrix 0), v = g_d. -/
def tState : ℕ → (Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | 0 => (fun i j => c.tRw Ws i j, blk Ws 0, fun i => c.tRw Ws i c.d)
  | t + 1 => (c.stepU (tState t).2.1 (tState t).1 (tState t).2.2,
      c.stepW (tState t).2.1 (tState t).1 (tState t).2.2,
      c.stepV (tState t).2.1 (tState t).1 (tState t).2.2)

end Arrays

end Cfg

end TensorEngine.BatchLimit
