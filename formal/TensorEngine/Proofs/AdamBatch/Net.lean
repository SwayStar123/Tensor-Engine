/- The batch network of `AdamBatch` and its batch-mean gradients.

   Network: x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n (readout multiplier 1/n; U : n × d, W : n × n, v : n; the input
   dimension d is fixed), the executed ops `Ops.linear` / `Ops.linearT`. A batch is B inputs x_b = `xs b`
   (b < B) with per-sample loss derivatives ℓ'_b = `dl b`; the loss is L = (1/B) Σ_b ℓ_b(f(x_b)). Per-sample
   backward maps (as `GenX.netGradU/W/V`, with a general input dimension):
     ∂ℓ_b(f_b)/∂v_i  = ℓ_b'(f_b) act(h2_b,i)/n,   ∂/∂W_ij = δh2_b,i act(h1_b,j)/(n √n),
     ∂/∂U_ij = δx1_b,i act'(h1_b,i) x_b,j / n,
   δh2_b = ℓ_b'(f_b) v act'(h2_b) (scaled by n) and δx1_b = `Ops.linearT (1/√n) W δh2_b`. The batch-mean gradients
   (`gradV`, `gradW`, `gradU`) are the averages of these over b < B (`Grad.lean`: they are the coordinate
   derivatives of L through the executed ops). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpDefs

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

section Net

variable {n d : ℕ} (act dact : ℝ → ℝ)

/-- First-layer pre-activation h1 = `Ops.linear 1 U x`. -/
def bH1 (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) : Fin n → ℝ := Ops.linear 1 U x

/-- Hidden pre-activation h2 = `Ops.linear (1/√n) W act(h1)`. -/
def bH2 (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) W (fun j => act (bH1 U x j))

/-- Output f = `Ops.linear (1/n) [v] act(h2)`. -/
def bOut (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) : ℝ :=
  Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (fun i => act (bH2 act W U x i)) 0

/-- The backprop signal at h2 (times n): δh2 = ℓ'(f) v act'(h2). -/
def bDelta2 (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → ℝ :=
  fun i => dlb (bOut act W U v x) * v i * dact (bH2 act W U x i)

/-- Backprop through Wᵀ: δx1 = `Ops.linearT (1/√n) W δh2`. -/
def bDx1 (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → ℝ :=
  Ops.linearT (1 / Real.sqrt n) W (bDelta2 act dact dlb W U v x)

variable (B : ℕ) (xs : ℕ → Fin d → ℝ) (dl : ℕ → ℝ → ℝ)

/-- The batch-mean gradient in v: (1/B) Σ_b ℓ_b'(f_b) act(h2_b,i)/n. -/
def gradV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => (∑ b ∈ range B, dl b (bOut act W U v (xs b)) * (1 / (n : ℝ)) * act (bH2 act W U (xs b) i)) / B

/-- The batch-mean gradient in W: (1/B) Σ_b δh2_b,i act(h1_b,j)/(n √n). -/
def gradW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => (∑ b ∈ range B, 1 / (n : ℝ) * bDelta2 act dact (dl b) W U v (xs b) i * act (bH1 U (xs b) j)
    * (1 / Real.sqrt n)) / B

/-- The batch-mean gradient in U: (1/B) Σ_b δx1_b,i act'(h1_b,i) x_b,j / n. -/
def gradU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → Fin d → ℝ :=
  fun i j => (∑ b ∈ range B, 1 / (n : ℝ) * bDx1 act dact (dl b) W U v (xs b) i * dact (bH1 U (xs b) i)
    * xs b j) / B

end Net

end TensorEngine.Programs.AdamBatch
