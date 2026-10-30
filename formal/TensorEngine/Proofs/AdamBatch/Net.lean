/- The batch network of `AdamBatch` and its batch-mean gradients.

   Network: x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n (readout multiplier 1/n; U : n × d, W : n × n, v : n; the input
   dimension d is fixed), the executed ops `Ops.linear` / `Ops.linearT`. A batch is B inputs x_b = `xs b`
   (b < B) with per-sample loss derivatives ℓ'_b = `dl b`; the loss is L = (1/B) Σ_b ℓ_b(f(x_b)). Per-sample
   backward maps (the per-sample network is `BatchLimit.netH1` ... `BatchLimit.netDx1`):
     ∂ℓ_b(f_b)/∂v_i  = ℓ_b'(f_b) act(h2_b,i)/n,   ∂/∂W_ij = δh2_b,i act(h1_b,j)/(n √n),
     ∂/∂U_ij = δx1_b,i act'(h1_b,i) x_b,j / n,
   δh2_b = ℓ_b'(f_b) v act'(h2_b) (scaled by n) and δx1_b = `Ops.linearT (1/√n) W δh2_b`. The batch-mean gradients
   (`gradV`, `gradW`, `gradU`) are the averages over b < B of the per-sample maps `BatchLimit.netGradV/W/U`
   (`Grad.lean`: they are the coordinate derivatives of L through the executed ops). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.BatchLimit.Sample

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

section Net

variable {n d : ℕ} (act dact : ℝ → ℝ)

variable (B : ℕ) (xs : ℕ → Fin d → ℝ) (dl : ℕ → ℝ → ℝ)

/-- The batch-mean gradient in v: (1/B) Σ_b ℓ_b'(f_b) act(h2_b,i)/n. -/
def gradV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => (∑ b ∈ range B, BatchLimit.netGradV act (dl b) W U v (xs b) i) / B

/-- The batch-mean gradient in W: (1/B) Σ_b δh2_b,i act(h1_b,j)/(n √n). -/
def gradW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => (∑ b ∈ range B, BatchLimit.netGradW act dact (dl b) W U v (xs b) i j) / B

/-- The batch-mean gradient in U: (1/B) Σ_b δx1_b,i act'(h1_b,i) x_b,j / n. -/
def gradU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : Fin n → Fin d → ℝ :=
  fun i j => (∑ b ∈ range B, BatchLimit.netGradU act dact (dl b) W U v (xs b) i j) / B

end Net

end TensorEngine.Programs.AdamBatch
