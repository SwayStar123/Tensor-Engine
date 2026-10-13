/- The executed multi-head attention network with a trained embedding: S positions, inputs x_p ∈ ℝ^d (d = vocabulary
   size for one-hot inputs), the embedding E (n x d, H_p = `Ops.linear 1 E x_p`: for one-hot x_p the column of the token),
   H heads each with head_dim = n, per head the matrices W_Q^h, W_K^h, W_V^h, W_O^h (n x n) and the readout v ∈ ℝ^n, all
   built from the executed ops (`Ops.linear`, `Ops.contract`, `Ops.causalSoftmax`, `Ops.attendMap`) and their executed
   backward maps (`Ops.linearT`, `attendBackV`/`attendBackP`, `causalSoftmaxBack`, `contractBackA`/`contractBackB`):
     H_p = linear 1 E x_p,  Z^k_hp = linear (1/√n) W_k^h H_p (k = Q, K, V),  S^h = contract (1/n) Q^h K^h,
     P^h = causalSoftmax S^h,  A^h = attendMap P^h V^h,  Y_p = Σ_h linear (1/√n) W_O^h A^h_p,
     f_p = linear (1/n) [v] Y_p,  loss Σ_p ℓ_p(f_p), dl p = ℓ_p'.
   The sum over heads of the per-head output projections is the output projection of the concatenation of the heads
   (`merge_linear`: `Ops.linear (1/√n) W_O (merge A) = Σ_h linear (1/√n) W_O^h A^h` for W_O : n x (H n) with blocks W_O^h).
   One SGD step has learning rate η n on every weight, the embedding included (the engine's rule for the fixed-fan-in
   input layer: init O(1), lr ∝ width). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Softmax

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Ops

/-- The trained weights. -/
structure NW (H d n : ℕ) where
  E : Fin n → Fin d → ℝ
  WZ : Fin 3 → Fin H → Fin n → Fin n → ℝ
  WO : Fin H → Fin n → Fin n → ℝ
  v : Fin n → ℝ

variable {H S d n : ℕ}

/-! ### Forward -/

/-- The embedding output H_p = E x_p. -/
def nH (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ := fun p => linear 1 W.E (x p)

/-- Q (k = 0), K (k = 1), V (k = 2) of head hd. -/
def nZ (k : Fin 3) (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  fun p => linear (1 / Real.sqrt n) (W.WZ k hd) (nH W x p)

/-- The scores of head hd (1/n attention scaling). -/
def nSc (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin S → ℝ :=
  contract (1 / (n : ℝ)) (nZ 0 hd W x) (nZ 1 hd W x)

def nP (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin S → ℝ := causalSoftmax (nSc hd W x)

def nA (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  attendMap (nP hd W x) (nZ 2 hd W x)

/-- The output projection of head hd. -/
def nYh (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  fun p => linear (1 / Real.sqrt n) (W.WO hd) (nA hd W x p)

/-- The summed head outputs. -/
def nY (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ := fun p i => ∑ hd, nYh hd W x p i

/-- The output at position p (readout multiplier 1/n). -/
def nF (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → ℝ :=
  fun p => linear (1 / (n : ℝ)) (fun _ : Fin 1 => W.v) (nY W x p) 0

/-! ### The concatenated output projection -/

/-- The concatenation of the heads' vectors, `Fin (H * n)`. -/
def mergeH (A : Fin H → Fin n → ℝ) : Fin (H * n) → ℝ :=
  fun j => A (finProdFinEquiv.symm j).1 (finProdFinEquiv.symm j).2

/-- The output projection n x (H n) whose blocks are the W_O^h. -/
def woCat (WO : Fin H → Fin n → Fin n → ℝ) : Fin n → Fin (H * n) → ℝ :=
  fun i j => WO (finProdFinEquiv.symm j).1 i (finProdFinEquiv.symm j).2

/-- `Ops.linear` of the concatenated heads is the sum of the per-head projections. -/
theorem merge_linear (f : ℝ) (WO : Fin H → Fin n → Fin n → ℝ) (A : Fin H → Fin n → ℝ) (i : Fin n) :
    linear f (woCat WO) (mergeH A) i = ∑ hd, linear f (WO hd) (A hd) i := by
  simp only [linear_apply, woCat, mergeH]
  have e : ∑ j : Fin (H * n), WO (finProdFinEquiv.symm j).1 i (finProdFinEquiv.symm j).2
      * A (finProdFinEquiv.symm j).1 (finProdFinEquiv.symm j).2 = ∑ hd, ∑ c, WO hd i c * A hd c := by
    rw [← Equiv.sum_comp finProdFinEquiv, Fintype.sum_prod_type]
    simp
  rw [e, Finset.sum_mul]

/-! ### Backward (the executed backward maps) -/

variable (dl : Fin S → ℝ → ℝ)

/-- ∂L/∂Y_p = ℓ_p'(f_p) v / n (the same for every head). -/
def bY (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ := fun p i => dl p (nF W x p) / n * W.v i

def bA (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  fun p => linearT (1 / Real.sqrt n) (W.WO hd) (bY dl W x p)

def bV (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  attendBackV (nP hd W x) (bA dl hd W x)

def bPm (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin S → ℝ :=
  attendBackP (bA dl hd W x) (nZ 2 hd W x)

def bSc (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin S → ℝ :=
  causalSoftmaxBack (nSc hd W x) (bPm dl hd W x)

def bQ (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  contractBackA (1 / (n : ℝ)) (bSc dl hd W x) (nZ 1 hd W x)

def bK (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  contractBackB (1 / (n : ℝ)) (bSc dl hd W x) (nZ 0 hd W x)

/-- ∂L/∂Z^k_hp: Q (k = 0), K (k = 1), V (k = 2). -/
def bZ (k : Fin 3) (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  match k with
  | 0 => bQ dl hd W x
  | 1 => bK dl hd W x
  | 2 => bV dl hd W x

/-- ∂L/∂H_p = Σ_h Σ_k W_k^hᵀ ∂L/∂Z^k_hp / √n. -/
def bH (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin S → Fin n → ℝ :=
  fun p => fun j => ∑ hd, ∑ k : Fin 3, linearT (1 / Real.sqrt n) (W.WZ k hd) (bZ dl k hd W x p) j

/-- ∂L/∂(W_k^h)_ij = Σ_p ∂L/∂Z^k_hp,i H_p,j / √n. -/
def gWZ (k : Fin 3) (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => ∑ p, bZ dl k hd W x p i * nH W x p j * (1 / Real.sqrt n)

/-- ∂L/∂(W_O^h)_ij = Σ_p ∂L/∂Y_p,i A^h_p,j / √n. -/
def gWO (hd : Fin H) (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => ∑ p, bY dl W x p i * nA hd W x p j * (1 / Real.sqrt n)

/-- ∂L/∂v_i = Σ_p ℓ_p'(f_p) Y_p,i / n. -/
def gv (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin n → ℝ :=
  fun i => ∑ p, dl p (nF W x p) * nY W x p i * (1 / (n : ℝ))

/-- ∂L/∂E_ic = Σ_p ∂L/∂H_p,i x_pc. -/
def gE (W : NW H d n) (x : Fin S → Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun i c => ∑ p, bH dl W x p i * x p c

/-- One SGD step with learning rate η n on every weight (the embedding included). -/
def nStep (η : ℝ) (W : NW H d n) (x : Fin S → Fin d → ℝ) : NW H d n where
  E := fun i c => W.E i c - η * n * gE dl W x i c
  WZ := fun k hd i j => W.WZ k hd i j - η * n * gWZ dl k hd W x i j
  WO := fun hd i j => W.WO hd i j - η * n * gWO dl hd W x i j
  v := fun i => W.v i - η * n * gv dl W x i

/-- The weights moved along a direction D by t (for derivatives). -/
def NW.line (W D : NW H d n) (t : ℝ) : NW H d n where
  E := fun i c => W.E i c + t * D.E i c
  WZ := fun k hd i j => W.WZ k hd i j + t * D.WZ k hd i j
  WO := fun hd i j => W.WO hd i j + t * D.WO hd i j
  v := fun i => W.v i + t * D.v i

/-- The loss Σ_p ℓ_p(f_p). -/
def lossN (ℓ : Fin S → ℝ → ℝ) (W : NW H d n) (x : Fin S → Fin d → ℝ) : ℝ := ∑ p, ℓ p (nF W x p)

/-- The inner product of the gradient with a direction. -/
def gradDot (W D : NW H d n) (x : Fin S → Fin d → ℝ) : ℝ :=
  (∑ i, ∑ c, gE dl W x i c * D.E i c)
    + (∑ k : Fin 3, ∑ hd, ∑ i, ∑ j, gWZ dl k hd W x i j * D.WZ k hd i j)
    + (∑ hd, ∑ i, ∑ j, gWO dl hd W x i j * D.WO hd i j) + ∑ i, gv dl W x i * D.v i

/-! ### Coordinates of the executed maps -/

section Apply

variable (W : NW H d n) (x : Fin S → Fin d → ℝ)

lemma nH_apply (p : Fin S) (i : Fin n) : nH W x p i = ∑ c, W.E i c * x p c := by
  simp [nH]

lemma nZ_apply (k : Fin 3) (hd : Fin H) (p : Fin S) (i : Fin n) :
    nZ k hd W x p i = (∑ j, W.WZ k hd i j * nH W x p j) * (1 / Real.sqrt n) := by
  simp [nZ]

lemma nSc_apply (hd : Fin H) (p q : Fin S) :
    nSc hd W x p q = (∑ c, nZ 0 hd W x p c * nZ 1 hd W x q c) * (1 / (n : ℝ)) := by
  simp [nSc]

lemma nP_apply (hd : Fin H) (p q : Fin S) : nP hd W x p q = causalSoftmaxRow p (nSc hd W x p) q := rfl

lemma nA_apply (hd : Fin H) (p : Fin S) (c : Fin n) :
    nA hd W x p c = ∑ q, nP hd W x p q * nZ 2 hd W x q c := by
  simp [nA, attendMap_apply]

lemma nYh_apply (hd : Fin H) (p : Fin S) (i : Fin n) :
    nYh hd W x p i = (∑ j, W.WO hd i j * nA hd W x p j) * (1 / Real.sqrt n) := by
  simp [nYh]

lemma nY_apply (p : Fin S) (i : Fin n) :
    nY W x p i = ∑ hd, (∑ j, W.WO hd i j * nA hd W x p j) * (1 / Real.sqrt n) := by
  simp [nY, nYh]

lemma nF_apply (p : Fin S) : nF W x p = (∑ i, W.v i * nY W x p i) * (1 / (n : ℝ)) := by
  simp [nF]

lemma bA_apply (hd : Fin H) (p : Fin S) (c : Fin n) :
    bA dl hd W x p c = (∑ i, bY dl W x p i * W.WO hd i c) * (1 / Real.sqrt n) := by
  simp [bA]

lemma bV_apply (hd : Fin H) (q : Fin S) (c : Fin n) :
    bV dl hd W x q c = ∑ p, bA dl hd W x p c * nP hd W x p q := by
  simp [bV]

lemma bPm_apply (hd : Fin H) (p q : Fin S) :
    bPm dl hd W x p q = ∑ c, bA dl hd W x p c * nZ 2 hd W x q c := by
  simp [bPm]

lemma bSc_apply (hd : Fin H) (p q : Fin S) :
    bSc dl hd W x p q = causalSoftmaxBackRow p (nSc hd W x p) (bPm dl hd W x p) q := rfl

lemma bQ_apply (hd : Fin H) (p : Fin S) (c : Fin n) :
    bQ dl hd W x p c = ∑ k, bSc dl hd W x p k * (1 / (n : ℝ)) * nZ 1 hd W x k c := by
  simp [bQ]

lemma bK_apply (hd : Fin H) (q : Fin S) (c : Fin n) :
    bK dl hd W x q c = ∑ p, bSc dl hd W x p q * (1 / (n : ℝ)) * nZ 0 hd W x p c := by
  simp [bK]

lemma bH_apply (p : Fin S) (j : Fin n) :
    bH dl W x p j = ∑ hd, ∑ k : Fin 3, (∑ i, bZ dl k hd W x p i * W.WZ k hd i j) * (1 / Real.sqrt n) := by
  simp [bH]

end Apply

lemma NW.line_zero (W D : NW H d n) : W.line D 0 = W := by
  cases W
  simp [NW.line]

end TensorEngine.Programs.Heads
