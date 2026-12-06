import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.SpanBatch.Defs
import TensorEngine.Proofs.Programs.Muon.Core

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

open TensorEngine.Programs.GenX.Muon (coreIter nsCore gramTr gramN nzExec)


section Row

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ)

/-- Q̂: the Gram matrix ⟨x_r, x_s⟩_n (r, s < N), read from the moments. -/
def gxB (m : ℕ → ℝ) (N : ℕ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun r s => m (C.lay.pIdx (min (r : ℕ) s) (max (r : ℕ) s))

/-- P̂: the Gram matrix ⟨δ_r, δ_s⟩_n (r, s < N), read from the moments. -/
def gdB (m : ℕ → ℝ) (N : ℕ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun r s => m (C.lay.qIdx (min (r : ℕ) s) (max (r : ℕ) s))

/-- The Nesterov coefficients at step w over the first N columns: column p has coefficient
    (1/B)(1 + μ) when p is in step w and (1/B) μ^(w − step(p) + 1) before. -/
def nestB (B : ℕ) (μ : ℝ) (w N : ℕ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.diagonal fun s => (1 / (B : ℝ)) *
    (if (s : ℕ) / B = w then 1 + μ else μ ^ (w - (s : ℕ) / B + 1))

/-- The core R_w of Muon's update at step w: O_w = A R_w Bᵀ/n over the N_w = (w + 1) B columns. -/
def coreB (m : ℕ → ℝ) (w : ℕ) : Matrix (Fin ((w + 1) * C.B)) (Fin ((w + 1) * C.B)) ℝ :=
  coreIter ks nz (gdB C m ((w + 1) * C.B)) (gxB C m ((w + 1) * C.B)) (nestB C.B μ w ((w + 1) * C.B))

/-- The Muon core in the span program's coefficient order. -/
abbrev muCore : SpanBatch.Core C.B := fun m w p q => coreB C μ ks nz m w p q

variable (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ)

abbrev h1B : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ :=
  SpanBatch.h1 C (fun _ => 1) (muCore C μ ks nz) act dact η lam

abbrev h2B : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ :=
  SpanBatch.h2 C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam

abbrev vB : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ :=
  SpanBatch.readout C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam

abbrev d2B : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ :=
  SpanBatch.delta C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam

abbrev muPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  spanInput% C (fun u m p => act (h1B C μ ks nz act dact η lam u m p)) (d2B C μ ks nz act dact dl η lam)

abbrev muPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  SpanBatch.psi C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam

end Row

/-! ### The program's arrays -/

section Arrays

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

/-- The program's input map. -/
abbrev muX : InMap := xM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (muPsi C μ ks nz act dact dl η lam)

/-- The G-vars of the program at width n. -/
abbrev muG : Fin n → Fin C.lay.tK → ℝ :=
  gvarsT C.lay.tMat C.lay.tTr (muX C μ ks nz act dact dl η lam) n C.lay.tK Ws

/-- The empirical moments, by index. -/
abbrev muMo : ℕ → ℝ := fun b => momF (muPsi C μ ks nz act dact dl η lam) (muG C μ ks nz act dact dl η lam Ws) b

/-- The row of the full array, by index. -/
abbrev muRw (j : Fin n) : ℕ → ℝ := eg (muG C μ ks nz act dact dl η lam Ws j)

end Arrays

/-- τ_w = tr(Cᵀ P̂ C Q̂) at step w from the moments: n ‖N_w‖_F² for the Nesterov input N_w. -/
def tauB (C : Cfg) (μ : ℝ) (m : ℕ → ℝ) (w : ℕ) : ℝ :=
  gramTr (gdB C m ((w + 1) * C.B)) (gxB C m ((w + 1) * C.B)) (nestB C.B μ w ((w + 1) * C.B))

/-- The limit of moment b of the program (the row-map integral of the NETSOR⊤+ master theorem). -/
def muMomStar (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) (b : ℕ) : ℝ :=
  SpanBatch.limitMoment C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam b

end TensorEngine.Programs.GenX.MuonBatch
