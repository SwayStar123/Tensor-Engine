import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.TrainAll

/-! The executed network of `TrainAll.lean` (SGD step, every parameter trained): weights, states, and locality of the head backward. -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

/-- The trained weights: embeddings E_p, readout R, W_Q, W_K, W_V, W_O (n x n). -/
structure TWA (S n : ℕ) where
  E : Fin S → Fin n → Fin n → ℝ
  R : Fin n → Fin n → ℝ
  Q : Fin n → Fin n → ℝ
  K : Fin n → Fin n → ℝ
  V : Fin n → Fin n → ℝ
  O : Fin n → Fin n → ℝ

section Net

variable (S dh m : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

/-- The basis input b: √dh on channel 0 of every block (mean square 1). -/
def bvec : Fin (m * dh) → ℝ := fun i => if ((finProdFinEquiv.symm i).2 : ℕ) = 0 then Real.sqrt dh else 0

variable (W : TWA S (m * dh))

def aX (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) (W.E p) (bvec dh m)
def aRo : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.R (bvec dh m)
def aQ (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.Q (aX S dh m W p)
def aKk (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.K (aX S dh m W p)
def aVv (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.V (aX S dh m W p)

/-- The per-head arrays of head j. -/
def aqj (j : Fin m) : Fin S → Fin dh → ℝ := fun p => hv (aQ S dh m W p) j
def akj (j : Fin m) : Fin S → Fin dh → ℝ := fun p => hv (aKk S dh m W p) j
def avj (j : Fin m) : Fin S → Fin dh → ℝ := fun p => hv (aVv S dh m W p) j

def aOut (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headOut S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j) p

def aY (p : Fin S) : Fin (m * dh) → ℝ := Ops.linear (cn dh m) W.O (aOut S dh m τ W p)

/-- f_p = (1/n) <r, y_p>. -/
def aF (p : Fin S) : ℝ :=
  Ops.linear (1 / ((m * dh : ℕ) : ℝ)) (fun (_ : Fin 1) => aRo S dh m W) (aY S dh m τ W p) 0

/-- ∂L/∂y_p = (f_p − y*_p) r/n and ∂L/∂r = Σ_p (f_p − y*_p) y_p/n. -/
def aBY (p : Fin S) : Fin (m * dh) → ℝ := fun i => (aF S dh m τ W p - ys p) / ((m * dh : ℕ) : ℝ) * aRo S dh m W i
def aBR : Fin (m * dh) → ℝ := fun i => ∑ p, (aF S dh m τ W p - ys p) * aY S dh m τ W p i / ((m * dh : ℕ) : ℝ)

def aBA (p : Fin S) : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.O (aBY S dh m τ ys W p)

def aBQ (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDQ S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j)
    (fun p' => hv (aBA S dh m τ ys W p') j) p
def aBK (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDK S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j)
    (fun p' => hv (aBA S dh m τ ys W p') j) p
def aBV (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headDV S dh τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j)
    (fun p' => hv (aBA S dh m τ ys W p') j) p

/-- ∂L/∂x_p = Σ_Z Zᵀ ∂L/∂z_p / √n. -/
def aBX (p : Fin S) : Fin (m * dh) → ℝ := fun i =>
  Ops.linearT (cn dh m) W.Q (aBQ S dh m τ ys W p) i + Ops.linearT (cn dh m) W.K (aBK S dh m τ ys W p) i
    + Ops.linearT (cn dh m) W.V (aBV S dh m τ ys W p) i

/-- One SGD step with learning rate η n on every parameter. -/
def aStep : TWA S (m * dh) where
  E := fun p i i' => W.E p i i' - η * ((m * dh : ℕ) : ℝ) * (aBX S dh m τ ys W p i * bvec dh m i' * cn dh m)
  R := fun i i' => W.R i i' - η * ((m * dh : ℕ) : ℝ) * (aBR S dh m τ ys W i * bvec dh m i' * cn dh m)
  Q := fun i i' => W.Q i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBQ S dh m τ ys W p i * aX S dh m W p i' * cn dh m
  K := fun i i' => W.K i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBK S dh m τ ys W p i * aX S dh m W p i' * cn dh m
  V := fun i i' => W.V i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBV S dh m τ ys W p i * aX S dh m W p i' * cn dh m
  O := fun i i' => W.O i i' - η * ((m * dh : ℕ) : ℝ) * ∑ p, aBY S dh m τ ys W p i * aOut S dh m τ W p i' * cn dh m

/-- The readout adjoint W_Oᵀ r/√n. -/
def aU : Fin (m * dh) → ℝ := Ops.linearT (cn dh m) W.O (aRo S dh m W)

/-- The executed per-head state of head j. -/
def aState (j : Fin m) : AState S dh :=
  ⟨fun p => hv (aX S dh m W p) j, aqj S dh m W j, akj S dh m W j, avj S dh m W j, hv (aU S dh m W) j⟩

end Net

/-! ### Locality and linearity of the head backward in the incoming gradient -/

section Local

variable {S dh : ℕ} {τ : ℝ} (q kk vv : Fin S → Fin dh → ℝ)

lemma headDS_local {go go' : Fin S → Fin dh → ℝ} (p : Fin S) (h : go p = go' p) (j : Fin S) :
    headDS S dh τ q kk vv go p j = headDS S dh τ q kk vv go' p j := by
  rw [headDS_eq, headDS_eq, h]

lemma headDS_zero {go : Fin S → Fin dh → ℝ} (p : Fin S) (h : go p = fun _ => 0) (j : Fin S) :
    headDS S dh τ q kk vv go p j = 0 := by
  rw [headDS_eq, h]
  simp

/-- The incoming gradient a_p g at position p: the query gradient at p is a_p times that of g. -/
lemma headDQ_unit (a : Fin S → ℝ) (g : Fin dh → ℝ) (p : Fin S) (c : Fin dh) :
    headDQ S dh τ q kk vv (fun p c => a p * g c) p c = a p * headDQ S dh τ q kk vv (fun _ c => g c) p c := by
  unfold headDQ
  simp only [Ops.contractBackA_apply, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [headDS_local q kk vv (go' := fun _ c => a p * g c) p rfl j, headDS_smul (S := S) (dh := dh) (τ := τ) (a p)
    q kk vv (fun _ c => g c)]
  ring

/-- The key gradient of the incoming gradient a_p g is the sum over positions p'' of a_p'' times the key gradient of g
    at position p'' alone. -/
lemma headDK_decomp (a : Fin S → ℝ) (g : Fin dh → ℝ) (p : Fin S) (c : Fin dh) :
    headDK S dh τ q kk vv (fun p c => a p * g c) p c
      = ∑ p'' : Fin S, a p'' * headDK S dh τ q kk vv (fun p' c => if p' = p'' then g c else 0) p c := by
  unfold headDK
  simp only [Ops.contractBackB_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p₁ _ => ?_
  rw [Finset.sum_eq_single p₁]
  · rw [headDS_local q kk vv (go' := fun _ c => a p₁ * g c) p₁ rfl p, headDS_smul (S := S) (dh := dh) (τ := τ) (a p₁)
      q kk vv (fun _ c => g c), headDS_local q kk vv (go := fun p' c => if p' = p₁ then g c else 0)
      (go' := fun _ c => g c) p₁ (by funext c; simp) p]
    ring
  · intro b _ hb
    rw [headDS_zero q kk vv (go := fun p' c => if p' = b then g c else 0) p₁ (by funext c; simp [Ne.symm hb]) p]
    ring
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma headDV_decomp (a : Fin S → ℝ) (g : Fin dh → ℝ) (p : Fin S) (c : Fin dh) :
    headDV S dh τ q kk vv (fun p c => a p * g c) p c
      = ∑ p'' : Fin S, a p'' * headDV S dh τ q kk vv (fun p' c => if p' = p'' then g c else 0) p c := by
  unfold headDV
  simp only [Ops.attendBackV_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p₁ _ => ?_
  rw [Finset.sum_eq_single p₁]
  · simp only [if_pos rfl, if_true]
    ring
  · intro b _ hb
    simp [Ne.symm hb]
  · intro h
    exact absurd (Finset.mem_univ _) h

end Local

end TensorEngine.Blocks
