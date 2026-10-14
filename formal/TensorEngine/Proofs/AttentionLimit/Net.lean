/- The executed attention network: S positions with fixed token representations H_p ∈ ℝ^n (frozen embeddings), one
   causal head, weights W_Q, W_K, W_V, W_O (n x n) and the readout v ∈ ℝ^n, all built from the executed ops
   (`Ops.linear`, `Ops.contract`, `Ops.causalSoftmax`, `Ops.attendMap`) and their executed backward maps
   (`Ops.linearT`, `Ops.attendBackV`/`attendBackP`, `Ops.causalSoftmaxBack`, `Ops.contractBackA`/`contractBackB`):
     Q_p = linear (1/√n) W_Q H_p (K, V alike),  S = contract (1/n) Q K,  P = causalSoftmax S,  A = attendMap P V,
     Y_p = linear (1/√n) W_O A_p,  f_p = linear (1/n) [v] Y_p,  loss Σ_p ℓ_p(f_p), dl p = ℓ_p'.
   (μP scores: 1/n attention scaling, output multiplier 1/n; with iid N(0, 1) weights.) One SGD step has learning rate
   η n on every weight. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Ops.Attention
import TensorEngine.OpsReal

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open Ops

/-- The trained weights. -/
structure NW (n : ℕ) where
  WQ : Fin n → Fin n → ℝ
  WK : Fin n → Fin n → ℝ
  WV : Fin n → Fin n → ℝ
  WO : Fin n → Fin n → ℝ
  v : Fin n → ℝ

variable {S n : ℕ}

/-! ### Forward -/

def nQ (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := fun p => linear (1 / Real.sqrt n) W.WQ (H p)
def nK (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := fun p => linear (1 / Real.sqrt n) W.WK (H p)
def nV (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := fun p => linear (1 / Real.sqrt n) W.WV (H p)

/-- The scores (1/n attention scaling). -/
def nSc (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin S → ℝ := contract (1 / (n : ℝ)) (nQ W H) (nK W H)

def nP (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin S → ℝ := causalSoftmax (nSc W H)

def nA (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := attendMap (nP W H) (nV W H)

def nY (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := fun p => linear (1 / Real.sqrt n) W.WO (nA W H p)

/-- The output at position p (readout multiplier 1/n). -/
def nF (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → ℝ :=
  fun p => linear (1 / (n : ℝ)) (fun _ : Fin 1 => W.v) (nY W H p) 0

/-! ### Backward (the executed backward maps) -/

variable (dl : Fin S → ℝ → ℝ)

/-- ∂L/∂Y_p = ℓ_p'(f_p) v / n. -/
def bY (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := fun p i => dl p (nF W H p) / n * W.v i

def bA (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := fun p => linearT (1 / Real.sqrt n) W.WO (bY dl W H p)

def bV (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := attendBackV (nP W H) (bA dl W H)

def bPm (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin S → ℝ := attendBackP (bA dl W H) (nV W H)

def bSc (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin S → ℝ := causalSoftmaxBack (nSc W H) (bPm dl W H)

def bQ (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := contractBackA (1 / (n : ℝ)) (bSc dl W H) (nK W H)

def bK (W : NW n) (H : Fin S → Fin n → ℝ) : Fin S → Fin n → ℝ := contractBackB (1 / (n : ℝ)) (bSc dl W H) (nQ W H)

/-- ∂L/∂W_Q,ij = Σ_p ∂L/∂Q_p,i H_p,j / √n (similarly K, V). -/
def gWQ (W : NW n) (H : Fin S → Fin n → ℝ) : Fin n → Fin n → ℝ := fun i j => ∑ p, bQ dl W H p i * H p j * (1 / Real.sqrt n)
def gWK (W : NW n) (H : Fin S → Fin n → ℝ) : Fin n → Fin n → ℝ := fun i j => ∑ p, bK dl W H p i * H p j * (1 / Real.sqrt n)
def gWV (W : NW n) (H : Fin S → Fin n → ℝ) : Fin n → Fin n → ℝ := fun i j => ∑ p, bV dl W H p i * H p j * (1 / Real.sqrt n)

/-- ∂L/∂W_O,ij = Σ_p ∂L/∂Y_p,i A_p,j / √n. -/
def gWO (W : NW n) (H : Fin S → Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => ∑ p, bY dl W H p i * nA W H p j * (1 / Real.sqrt n)

/-- ∂L/∂v_i = Σ_p ℓ_p'(f_p) Y_p,i / n. -/
def gv (W : NW n) (H : Fin S → Fin n → ℝ) : Fin n → ℝ := fun i => ∑ p, dl p (nF W H p) * nY W H p i * (1 / (n : ℝ))

/-- One SGD step with learning rate η n on every weight. -/
def nStep (η : ℝ) (W : NW n) (H : Fin S → Fin n → ℝ) : NW n where
  WQ := fun i j => W.WQ i j - η * n * gWQ dl W H i j
  WK := fun i j => W.WK i j - η * n * gWK dl W H i j
  WV := fun i j => W.WV i j - η * n * gWV dl W H i j
  WO := fun i j => W.WO i j - η * n * gWO dl W H i j
  v := fun i => W.v i - η * n * gv dl W H i

/-- The weights moved along a direction D by t (for derivatives). -/
def NW.line (W D : NW n) (t : ℝ) : NW n where
  WQ := fun i j => W.WQ i j + t * D.WQ i j
  WK := fun i j => W.WK i j + t * D.WK i j
  WV := fun i j => W.WV i j + t * D.WV i j
  WO := fun i j => W.WO i j + t * D.WO i j
  v := fun i => W.v i + t * D.v i

/-- The loss Σ_p ℓ_p(f_p). -/
def lossN (ℓ : Fin S → ℝ → ℝ) (W : NW n) (H : Fin S → Fin n → ℝ) : ℝ := ∑ p, ℓ p (nF W H p)

/-- The inner product of the gradient with a direction. -/
def gradDot (W D : NW n) (H : Fin S → Fin n → ℝ) : ℝ :=
  (∑ i, ∑ j, gWQ dl W H i j * D.WQ i j) + (∑ i, ∑ j, gWK dl W H i j * D.WK i j)
    + (∑ i, ∑ j, gWV dl W H i j * D.WV i j) + (∑ i, ∑ j, gWO dl W H i j * D.WO i j) + ∑ i, gv dl W H i * D.v i

end TensorEngine.Programs.AttnNet
