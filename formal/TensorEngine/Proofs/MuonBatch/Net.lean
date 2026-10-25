/- The executed network of the batch Muon claim: x ↦ ⟨v, act(W act(U x)/√n)⟩ with U : n x d, W : n x n, v : n, the
   gradients of the batch-mean loss (1/B) Σ_b ℓ_b(f(x_b)), one μP SGD step on U and v (learning rate η n) and one
   executed Muon step on W (`GenX.Muon.muonStep`), and the executed state `muState` after t steps started from the
   program's arrays.

   Per sample (as in `MlpDefs.lean`, input dimension d instead of 2): h1 = `Ops.linear 1 U x`,
   h2 = `Ops.linear (1/√n) W act(h1)`, f = `Ops.linear (1/n) [v] act(h2)`, δh2 = ℓ'(f) v act'(h2),
   δx1 = `Ops.linearT (1/√n) W δh2`, ∂ℓ/∂v_i = ℓ'(f) act(h2_i)/n, ∂ℓ/∂W_ij = δh2_i act(h1_j)/(n√n),
   ∂ℓ/∂U_ik = δx1_i act'(h1_i) x_k/n (`Net`-section theorems below: these are the derivatives of ℓ ∘ f). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.MuonBatch.Defs
import TensorEngine.Proofs.Programs.Muon.Defs

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (muonStep nzExec)

/-! ### One sample -/

section Net

variable (act dact dl : ℝ → ℝ) {n d : ℕ}

/-- First-layer pre-activation h1 = `Ops.linear 1 U x`. -/
def nH1 (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) : Fin n → ℝ := Ops.linear 1 U x

/-- Hidden pre-activation h2 = `Ops.linear (1/√n) W act(h1)`. -/
def nH2 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) W (fun j => act (nH1 U x j))

/-- Output f = `Ops.linear (1/n) [v] act(h2)` (μP readout multiplier 1/n). -/
def nOut (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) : ℝ :=
  Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (fun i => act (nH2 act W U x i)) 0

/-- δh2 = ℓ'(f) v act'(h2) (so ∂L/∂h2 = δh2/n). -/
def nDelta2 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) : Fin n → ℝ :=
  fun i => dl (nOut act W U v x) * v i * dact (nH2 act W U x i)

/-- Backprop through Wᵀ: δx1 = `Ops.linearT (1/√n) W δh2` (so ∂L/∂act(h1) = δx1/n). -/
def nDx1 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) : Fin n → ℝ :=
  Ops.linearT (1 / Real.sqrt n) W (nDelta2 act dact dl W U v x)

/-- ∂ℓ/∂v_i = ℓ'(f) act(h2_i)/n. -/
def nGradV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) : Fin n → ℝ :=
  fun i => dl (nOut act W U v x) * (1 / (n : ℝ)) * act (nH2 act W U x i)

/-- ∂ℓ/∂W_ij = δh2_i act(h1_j)/(n√n). -/
def nGradW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => 1 / (n : ℝ) * nDelta2 act dact dl W U v x i * act (nH1 U x j) * (1 / Real.sqrt n)

/-- ∂ℓ/∂U_ik = δx1_i act'(h1_i) x_k/n. -/
def nGradU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → Fin d → ℝ :=
  fun i k => 1 / (n : ℝ) * nDx1 act dact dl W U v x i * dact (nH1 U x i) * x k

end Net

/-! ### The batch-mean loss: gradients and steps -/

section Batch

variable (C : Cfg) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) {n : ℕ}

/-- Gradient of the batch-mean loss (1/B) Σ_b ℓ_b(f(x_b)) on W (per-sample loss derivatives ℓ'_b = `dl b`). -/
def bGradW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => 1 / (C.B : ℝ) * ∑ b : Fin C.B, nGradW act dact (dl b) W U v (C.x b) i j

/-- Gradient of the batch-mean loss on U. -/
def bGradU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) : Fin n → Fin C.d → ℝ :=
  fun i k => 1 / (C.B : ℝ) * ∑ b : Fin C.B, nGradU act dact (dl b) W U v (C.x b) i k

/-- Gradient of the batch-mean loss on v. -/
def bGradV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => 1 / (C.B : ℝ) * ∑ b : Fin C.B, nGradV act (dl b) W U v (C.x b) i

variable (η : ℝ)

/-- U after one SGD step (learning rate η n). -/
def bStepU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) : Fin n → Fin C.d → ℝ :=
  fun i k => U i k - η * n * bGradU C act dact dl W U v i k

/-- v after one SGD step (learning rate η n). -/
def bStepV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => v i - η * n * bGradV C act dl W U v i

end Batch

/-! ### The executed training -/

section State

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

/-- The executed network's weights (U, W, v) and Muon buffer M after t steps, started from the program's arrays:
    U = [g_0, .., g_(d−1)], W = W_0 (matrix 0), v = g_d, M = 0. U and v: μP SGD (`bStepU`, `bStepV`, learning rate
    η n); W: Muon (`muonStep`) on the gradient of the batch-mean loss. The program's normalisation is `nzExec ε0`. -/
def muState (ε0 : ℝ) :
    ℕ → (Fin n → Fin C.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) × (Fin n → Fin n → ℝ)
  | 0 => (fun i k => muRw C μ ks (nzExec ε0) act dact dl η lam Ws i k, blk Ws 0,
      fun i => muRw C μ ks (nzExec ε0) act dact dl η lam Ws i C.d, fun _ _ => 0)
  | t + 1 =>
      let S := muState ε0 t
      let G := bGradW C act dact dl S.2.1 S.1 S.2.2.1
      (bStepU C act dact dl η S.2.1 S.1 S.2.2.1, (muonStep μ ks lam ε0 S.2.1 G S.2.2.2).1,
       bStepV C act dl η S.2.1 S.1 S.2.2.1, (muonStep μ ks lam ε0 S.2.1 G S.2.2.2).2)

end State

end TensorEngine.Programs.GenX.MuonBatch
