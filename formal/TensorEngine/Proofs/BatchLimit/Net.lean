/- The executed network and its batch SGD step, and the program's arrays (definitions of the executed side).

   Network x ∈ ℝ^d ↦ f = ⟨v, act(W act(U x)/√n)⟩_n with U : n × d, W : n × n, v : n. Forward: h1 = `Ops.linear 1 U x`,
   h2 = `Ops.linear (1/√n) W act(h1)`, f = `Ops.linear (1/n) [v] act(h2)`. Per-example backward (the derivatives of
   ℓ_b ∘ f, `Grad.lean`): ∂L/∂v_i = ℓ'(f) act(h2_i)/n, ∂L/∂W_ij = δh2_i act(h1_j)/(n √n),
   ∂L/∂U_ij = δx1_i act'(h1_i) x_j / n with δh2 = ℓ'(f) v act'(h2), δx1 = `Ops.linearT (1/√n) W δh2`. One batch SGD
   step: learning rate η n on every weight, gradient = (1/B) Σ_(b<B) of the per-example gradients. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.Defs
import TensorEngine.Proofs.Programs.General.X.MDefs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (xM momF gvarsT)

section Net

variable (act dact : ℝ → ℝ) {n d : ℕ}

/-- First-layer pre-activation h1 = `Ops.linear 1 U x`. -/
def netH1 (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) : Fin n → ℝ := Ops.linear 1 U x

/-- Hidden pre-activation h2 = `Ops.linear (1/√n) W act(h1)`. -/
def netH2 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) W (fun j => act (netH1 U x j))

/-- Output f = `Ops.linear (1/n) [v] act(h2)` (μP readout multiplier 1/n). -/
def netOut (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) : ℝ :=
  Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (fun i => act (netH2 act W U x i)) 0

/-- The backprop signal at h2, scaled by n, for the example's loss derivative `dlb`: δh2 = ℓ'(f) v act'(h2). -/
def netDelta2 (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → ℝ :=
  fun i => dlb (netOut act W U v x) * v i * dact (netH2 act W U x i)

/-- Backprop through Wᵀ: δx1 = `Ops.linearT (1/√n) W δh2`. -/
def netDx1 (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → ℝ :=
  Ops.linearT (1 / Real.sqrt n) W (netDelta2 act dact dlb W U v x)

/-- ∂ℓ(f(x))/∂v_i = ℓ'(f) act(h2_i) / n. -/
def netGradV (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → ℝ :=
  fun i => dlb (netOut act W U v x) * (1 / (n : ℝ)) * act (netH2 act W U x i)

/-- ∂ℓ(f(x))/∂W_ij = δh2_i act(h1_j) / (n √n). -/
def netGradW (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => 1 / (n : ℝ) * netDelta2 act dact dlb W U v x i * act (netH1 U x j) * (1 / Real.sqrt n)

/-- ∂ℓ(f(x))/∂U_ij = δx1_i act'(h1_i) x_j / n. -/
def netGradU (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → Fin d → ℝ :=
  fun i j => 1 / (n : ℝ) * netDx1 act dact dlb W U v x i * dact (netH1 U x i) * x j

end Net

section Coord

variable {act dact : ℝ → ℝ} {n d : ℕ}

lemma netH1_apply (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) : netH1 U x i = ∑ j, U i j * x j := by
  simp [netH1]

lemma netH2_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) :
    netH2 act W U x i = (∑ j, W i j * act (netH1 U x j)) * (1 / Real.sqrt n) := by
  simp [netH2]

lemma netOut_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    netOut act W U v x = (∑ i, v i * act (netH2 act W U x i)) * (1 / (n : ℝ)) := by
  simp [netOut]

lemma netDx1_apply (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) :
    netDx1 act dact dlb W U v x i = (∑ l, netDelta2 act dact dlb W U v x l * W l i) * (1 / Real.sqrt n) := by
  simp [netDx1]

lemma inv_sqrt_mul_inv_sqrt (n : ℕ) : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]

end Coord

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
