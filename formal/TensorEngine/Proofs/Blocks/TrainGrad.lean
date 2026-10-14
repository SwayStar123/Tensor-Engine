/- The SGD updates of the executed networks are gradient descent on the loss: the backward maps used by `Blocks.aStep`
   (every parameter trained) and `Blocks.eStep` (W_Q, W_K, W_V, W_O trained, stream and readout frozen) are the gradient
   of the loss Σ_p (f_p − y*_p)²/2. For every direction D, d/dt loss(W + t D) at t = 0 is the inner product of the
   executed gradient with D (`aStep_grad`, `eStep_grad`), by forward-mode differentiation through the executed ops
   (tangents) and the adjoint identities (`head_adj` per head, `AttnNet.lin_adj`, `AttnNet.sum_outer`). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.HeadGrad
import TensorEngine.Proofs.Blocks.TrainAllExec

open Finset

noncomputable section

namespace TensorEngine.Blocks

open Programs

/-! ### Every parameter trained -/

section All

variable {S dh m : ℕ} (τ : ℝ) (ys : Fin S → ℝ)

/-- The weights moved along a direction D by t. -/
def TWA.line (W D : TWA S (m * dh)) (t : ℝ) : TWA S (m * dh) where
  E := fun p i i' => W.E p i i' + t * D.E p i i'
  R := fun i i' => W.R i i' + t * D.R i i'
  Q := fun i i' => W.Q i i' + t * D.Q i i'
  K := fun i i' => W.K i i' + t * D.K i i'
  V := fun i i' => W.V i i' + t * D.V i i'
  O := fun i i' => W.O i i' + t * D.O i i'

lemma TWA.line_zero (W D : TWA S (m * dh)) : W.line D 0 = W := by
  cases W
  simp [TWA.line]

/-- The loss Σ_p (f_p − y*_p)²/2. -/
def lossA (W : TWA S (m * dh)) : ℝ := ∑ p, (aF S dh m τ W p - ys p) ^ 2 / 2

/-- The inner product of the gradient used by `aStep` with a direction. -/
def gradDotA (W D : TWA S (m * dh)) : ℝ :=
  (∑ p, ∑ i, ∑ i', (aBX S dh m τ ys W p i * bvec dh m i' * cn dh m) * D.E p i i')
    + (∑ i, ∑ i', (aBR S dh m τ ys W i * bvec dh m i' * cn dh m) * D.R i i')
    + (∑ i, ∑ i', (∑ p, aBQ S dh m τ ys W p i * aX S dh m W p i' * cn dh m) * D.Q i i')
    + (∑ i, ∑ i', (∑ p, aBK S dh m τ ys W p i * aX S dh m W p i' * cn dh m) * D.K i i')
    + (∑ i, ∑ i', (∑ p, aBV S dh m τ ys W p i * aX S dh m W p i' * cn dh m) * D.V i i')
    + ∑ i, ∑ i', (∑ p, aBY S dh m τ ys W p i * aOut S dh m τ W p i' * cn dh m) * D.O i i'

section Tangent

variable (W D : TWA S (m * dh))

def tX (p : Fin S) (i : Fin (m * dh)) : ℝ := (∑ l, D.E p i l * bvec dh m l) * cn dh m
def tR (i : Fin (m * dh)) : ℝ := (∑ l, D.R i l * bvec dh m l) * cn dh m
def tZ (A DA : Fin (m * dh) → Fin (m * dh) → ℝ) (p : Fin S) (i : Fin (m * dh)) : ℝ :=
  (∑ l, (DA i l * aX S dh m W p l + A i l * tX D p l)) * cn dh m
def tO (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headTan τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j) (fun p' => hv (tZ W D W.Q D.Q p') j)
    (fun p' => hv (tZ W D W.K D.K p') j) (fun p' => hv (tZ W D W.V D.V p') j) p
def tY (p : Fin S) (i : Fin (m * dh)) : ℝ :=
  (∑ l, (D.O i l * aOut S dh m τ W p l + W.O i l * tO τ W D p l)) * cn dh m
def tF (p : Fin S) : ℝ := (∑ i, (tR D i * aY S dh m τ W p i + aRo S dh m W i * tY τ W D p i)) * (1 / ((m * dh : ℕ) : ℝ))

end Tangent

section Forward

variable (W D : TWA S (m * dh))

lemma dX (p : Fin S) (i : Fin (m * dh)) : HasDerivAt (fun t => aX S dh m (W.line D t) p i) (tX D p i) 0 := by
  have h := AttnNet.hd_lin (fun l => W.E p i l) (fun l => D.E p i l) (bvec dh m) (cn dh m)
  simpa [aX, TWA.line, tX] using h

lemma dR (i : Fin (m * dh)) : HasDerivAt (fun t => aRo S dh m (W.line D t) i) (tR D i) 0 := by
  have h := AttnNet.hd_lin (fun l => W.R i l) (fun l => D.R i l) (bvec dh m) (cn dh m)
  simpa [aRo, TWA.line, tR] using h

lemma dZ (A DA : Fin (m * dh) → Fin (m * dh) → ℝ) (p : Fin S) (i : Fin (m * dh)) :
    HasDerivAt (fun t => Ops.linear (cn dh m) (fun i l => A i l + t * DA i l) (aX S dh m (W.line D t) p) i)
      (tZ W D A DA p i) 0 := by
  simp only [Ops.linear_apply]
  have h := (HasDerivAt.fun_sum (u := univ) fun l _ =>
    (AttnNet.hasDerivAt_affine'' (A i l) (DA i l)).mul (dX W D p l)).mul_const (cn dh m)
  simp only [TWA.line_zero] at h
  convert h using 1
  simp [tZ, Finset.sum_add_distrib, add_mul]

lemma dQ (p : Fin S) (i : Fin (m * dh)) :
    HasDerivAt (fun t => aQ S dh m (W.line D t) p i) (tZ W D W.Q D.Q p i) 0 := dZ W D W.Q D.Q p i
lemma dK (p : Fin S) (i : Fin (m * dh)) :
    HasDerivAt (fun t => aKk S dh m (W.line D t) p i) (tZ W D W.K D.K p i) 0 := dZ W D W.K D.K p i
lemma dV (p : Fin S) (i : Fin (m * dh)) :
    HasDerivAt (fun t => aVv S dh m (W.line D t) p i) (tZ W D W.V D.V p i) 0 := dZ W D W.V D.V p i

lemma dO (p : Fin S) (i : Fin (m * dh)) : HasDerivAt (fun t => aOut S dh m τ (W.line D t) p i) (tO τ W D p i) 0 := by
  have h := head_hasDerivAt τ (fun t => aqj S dh m (W.line D t) (finProdFinEquiv.symm i).1)
    (fun t => akj S dh m (W.line D t) (finProdFinEquiv.symm i).1) (fun t => avj S dh m (W.line D t) (finProdFinEquiv.symm i).1)
    (fun p' => hv (tZ W D W.Q D.Q p') (finProdFinEquiv.symm i).1)
    (fun p' => hv (tZ W D W.K D.K p') (finProdFinEquiv.symm i).1)
    (fun p' => hv (tZ W D W.V D.V p') (finProdFinEquiv.symm i).1)
    (fun p' c => dQ W D p' _) (fun p' c => dK W D p' _) (fun p' c => dV W D p' _) p (finProdFinEquiv.symm i).2
  simp only [TWA.line_zero] at h
  exact h

lemma dY (p : Fin S) (i : Fin (m * dh)) : HasDerivAt (fun t => aY S dh m τ (W.line D t) p i) (tY τ W D p i) 0 := by
  have hfun : (fun t => aY S dh m τ (W.line D t) p i)
      = fun t => (∑ l, (W.O i l + t * D.O i l) * aOut S dh m τ (W.line D t) p l) * cn dh m := by
    funext t
    simp [aY, TWA.line]
  rw [hfun]
  have h := (HasDerivAt.fun_sum (u := univ) fun l _ =>
    (AttnNet.hasDerivAt_affine'' (W.O i l) (D.O i l)).mul (dO τ W D p l)).mul_const (cn dh m)
  simp only [TWA.line_zero] at h
  convert h using 1
  simp [tY, Finset.sum_add_distrib, add_mul]

lemma dF (p : Fin S) : HasDerivAt (fun t => aF S dh m τ (W.line D t) p) (tF τ W D p) 0 := by
  have hfun : (fun t => aF S dh m τ (W.line D t) p)
      = fun t => (∑ i, aRo S dh m (W.line D t) i * aY S dh m τ (W.line D t) p i) * (1 / ((m * dh : ℕ) : ℝ)) := by
    funext t
    simp [aF]
  rw [hfun]
  have h := (HasDerivAt.fun_sum (u := univ) fun i _ => (dR W D i).mul (dY τ W D p i)).mul_const (1 / ((m * dh : ℕ) : ℝ))
  simp only [TWA.line_zero] at h
  convert h using 1
  rfl

end Forward

section Adjoint

variable (W D : TWA S (m * dh))

lemma sum4_comm {ι κ : Type*} [Fintype ι] [Fintype κ] (f : ι → κ → ℝ) :
    ∑ a, ∑ b, f a b = ∑ b, ∑ a, f a b := Finset.sum_comm

/-- The per-head reassembly: Σ_p <∂L/∂o_p, o'_p> = Σ_p (<∂L/∂q_p, q'_p> + <∂L/∂k_p, k'_p> + <∂L/∂v_p, v'_p>). -/
lemma heads_adj :
    ∑ p, ∑ l, aBA S dh m τ ys W p l * tO τ W D p l
      = (∑ p, ∑ i, aBQ S dh m τ ys W p i * tZ W D W.Q D.Q p i)
        + (∑ p, ∑ i, aBK S dh m τ ys W p i * tZ W D W.K D.K p i)
        + ∑ p, ∑ i, aBV S dh m τ ys W p i * tZ W D W.V D.V p i := by
  have e : ∀ (F : Fin S → Fin (m * dh) → ℝ), ∑ p, ∑ l, F p l = ∑ j : Fin m, ∑ p, ∑ c : Fin dh, F p (finProdFinEquiv (j, c)) := by
    intro F
    simp_rw [sum_hv]
    rw [Finset.sum_comm]
  rw [e, e, e, e]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h := head_adj τ (aqj S dh m W j) (akj S dh m W j) (avj S dh m W j) (fun p' => hv (tZ W D W.Q D.Q p') j)
    (fun p' => hv (tZ W D W.K D.K p') j) (fun p' => hv (tZ W D W.V D.V p') j) (fun p' => hv (aBA S dh m τ ys W p') j)
  simp only [tO, aBQ, aBK, aBV, mg, Equiv.symm_apply_apply]
  exact h

/-- The adjoint of a trained projection: Σ_p <B_p, Z'_p> = <Σ_p B_p x_pᵀ/√n, DZ> + Σ_p <Zᵀ B_p/√n, x'_p>. -/
lemma proj_adj (A DA : Fin (m * dh) → Fin (m * dh) → ℝ) (B : Fin S → Fin (m * dh) → ℝ) :
    ∑ p, ∑ i, B p i * tZ W D A DA p i
      = (∑ i, ∑ i', (∑ p, B p i * aX S dh m W p i' * cn dh m) * DA i i')
        + ∑ p, ∑ l, Ops.linearT (cn dh m) A (B p) l * tX D p l := by
  have e1 : ∀ p i, B p i * tZ W D A DA p i
      = B p i * ((∑ l, DA i l * aX S dh m W p l) * cn dh m) + B p i * ((∑ l, A i l * tX D p l) * cn dh m) := by
    intro p i
    unfold tZ
    rw [Finset.sum_add_distrib]
    ring
  simp only [e1, Finset.sum_add_distrib]
  congr 1
  · exact AttnNet.sum_outer B (aX S dh m W) DA (cn dh m)
  · refine Finset.sum_congr rfl fun p _ => ?_
    rw [AttnNet.lin_adj]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Ops.linearT_apply]

/-- **The adjoint identity**: Σ_p λ_p f'_p is the inner product of the executed gradient with the direction. -/
theorem adjointA : ∑ p, (aF S dh m τ W p - ys p) * tF τ W D p = gradDotA τ ys W D := by
  -- the readout and the output projection
  have h1 : ∑ p, (aF S dh m τ W p - ys p) * tF τ W D p
      = (∑ i, aBR S dh m τ ys W i * tR D i) + ∑ p, ∑ i, aBY S dh m τ ys W p i * tY τ W D p i := by
    calc ∑ p, (aF S dh m τ W p - ys p) * tF τ W D p
        = ∑ p, ∑ i, ((aF S dh m τ W p - ys p) * aY S dh m τ W p i / ((m * dh : ℕ) : ℝ) * tR D i
            + aBY S dh m τ ys W p i * tY τ W D p i) := by
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [tF, Finset.sum_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          simp only [aBY]
          ring
      _ = (∑ p, ∑ i, (aF S dh m τ W p - ys p) * aY S dh m τ W p i / ((m * dh : ℕ) : ℝ) * tR D i)
            + ∑ p, ∑ i, aBY S dh m τ ys W p i * tY τ W D p i := by
          simp only [Finset.sum_add_distrib]
      _ = _ := by
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun i _ => ?_
          simp only [aBR, Finset.sum_mul]
  have h2 : ∑ i, aBR S dh m τ ys W i * tR D i
      = ∑ i, ∑ i', (aBR S dh m τ ys W i * bvec dh m i' * cn dh m) * D.R i i' := by
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [tR, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i' _ => by ring
  have h3 : ∑ p, ∑ i, aBY S dh m τ ys W p i * tY τ W D p i
      = (∑ i, ∑ i', (∑ p, aBY S dh m τ ys W p i * aOut S dh m τ W p i' * cn dh m) * D.O i i')
        + ∑ p, ∑ l, aBA S dh m τ ys W p l * tO τ W D p l := by
    have e1 : ∀ p i, aBY S dh m τ ys W p i * tY τ W D p i
        = aBY S dh m τ ys W p i * ((∑ l, D.O i l * aOut S dh m τ W p l) * cn dh m)
          + aBY S dh m τ ys W p i * ((∑ l, W.O i l * tO τ W D p l) * cn dh m) := by
      intro p i
      unfold tY
      rw [Finset.sum_add_distrib]
      ring
    simp only [e1, Finset.sum_add_distrib]
    congr 1
    · exact AttnNet.sum_outer (aBY S dh m τ ys W) (aOut S dh m τ W) D.O (cn dh m)
    · refine Finset.sum_congr rfl fun p _ => ?_
      rw [AttnNet.lin_adj]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [aBA, Ops.linearT_apply]
  have h6 : ∑ p, ∑ l, (Ops.linearT (cn dh m) W.Q (aBQ S dh m τ ys W p) l * tX D p l
        + Ops.linearT (cn dh m) W.K (aBK S dh m τ ys W p) l * tX D p l
        + Ops.linearT (cn dh m) W.V (aBV S dh m τ ys W p) l * tX D p l)
      = ∑ p, ∑ i, ∑ i', (aBX S dh m τ ys W p i * bvec dh m i' * cn dh m) * D.E p i i' := by
    refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun l _ => ?_
    rw [← add_mul, ← add_mul]
    simp only [tX, Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i' _ => ?_
    simp only [aBX]
    ring
  rw [h1, h2, h3, heads_adj, proj_adj, proj_adj, proj_adj]
  unfold gradDotA
  rw [← h6]
  simp only [Finset.sum_add_distrib]
  ring

end Adjoint

/-- **The executed backward pass of `aStep` is the gradient of the loss**: for every direction D,
    d/dt Σ_p (f_p(W + t D) − y*_p)²/2 at t = 0 is the inner product of the gradient used by `aStep` with D. -/
theorem aStep_grad (W D : TWA S (m * dh)) :
    HasDerivAt (fun t => lossA τ ys (W.line D t)) (gradDotA τ ys W D) 0 := by
  have h := HasDerivAt.fun_sum (u := univ) fun p _ =>
    (((dF τ W D p).sub_const (ys p)).pow 2).div_const 2
  simp only [TWA.line_zero] at h
  unfold lossA
  rw [← adjointA τ ys W D]
  convert h using 1
  refine Finset.sum_congr rfl fun p _ => ?_
  push_cast
  ring

end All

/-! ### Stream and readout frozen (`eStep`) -/

section Frozen

variable {S dh m : ℕ} (τ : ℝ) (ys : Fin S → ℝ) (x : Fin S → Fin (m * dh) → ℝ)

def TW.line (W D : TW (m * dh)) (t : ℝ) : TW (m * dh) where
  Q := fun i i' => W.Q i i' + t * D.Q i i'
  K := fun i i' => W.K i i' + t * D.K i i'
  V := fun i i' => W.V i i' + t * D.V i i'
  O := fun i i' => W.O i i' + t * D.O i i'

lemma TW.line_zero (W D : TW (m * dh)) : W.line D 0 = W := by
  cases W
  simp [TW.line]

def lossE (W : TW (m * dh)) : ℝ := ∑ p, (eF S dh m τ x W p - ys p) ^ 2 / 2

/-- The inner product of the gradient used by `eStep` with a direction. -/
def gradDotE (W D : TW (m * dh)) : ℝ :=
  (∑ i, ∑ i', (∑ p, eBQ S dh m τ ys x W p i * x p i' * cn dh m) * D.Q i i')
    + (∑ i, ∑ i', (∑ p, eBK S dh m τ ys x W p i * x p i' * cn dh m) * D.K i i')
    + (∑ i, ∑ i', (∑ p, eBV S dh m τ ys x W p i * x p i' * cn dh m) * D.V i i')
    + ∑ i, ∑ i', (∑ p, eBY S dh m τ ys x W p i * eOut S dh m τ x W p i' * cn dh m) * D.O i i'

variable (W D : TW (m * dh))

def tZe (DA : Fin (m * dh) → Fin (m * dh) → ℝ) (p : Fin S) (i : Fin (m * dh)) : ℝ :=
  (∑ l, DA i l * x p l) * cn dh m
def tOe (p : Fin S) : Fin (m * dh) → ℝ :=
  mg fun j => headTan τ (fun p' => hv (eQ S dh m x W p') j) (fun p' => hv (eK S dh m x W p') j)
    (fun p' => hv (eV S dh m x W p') j) (fun p' => hv (tZe x D.Q p') j) (fun p' => hv (tZe x D.K p') j)
    (fun p' => hv (tZe x D.V p') j) p
def tYe (p : Fin S) (i : Fin (m * dh)) : ℝ :=
  (∑ l, (D.O i l * eOut S dh m τ x W p l + W.O i l * tOe τ x W D p l)) * cn dh m
def tFe (p : Fin S) : ℝ := (∑ i, 1 * tYe τ x W D p i) * (1 / ((m * dh : ℕ) : ℝ))

lemma dZe (A DA : Fin (m * dh) → Fin (m * dh) → ℝ) (p : Fin S) (i : Fin (m * dh)) :
    HasDerivAt (fun t => Ops.linear (cn dh m) (fun i l => A i l + t * DA i l) (x p) i) (tZe x DA p i) 0 := by
  have h := AttnNet.hd_lin (fun l => A i l) (fun l => DA i l) (x p) (cn dh m)
  simpa [tZe] using h

lemma dOe (p : Fin S) (i : Fin (m * dh)) :
    HasDerivAt (fun t => eOut S dh m τ x (W.line D t) p i) (tOe τ x W D p i) 0 := by
  have h := head_hasDerivAt τ (fun t p' => hv (eQ S dh m x (W.line D t) p') (finProdFinEquiv.symm i).1)
    (fun t p' => hv (eK S dh m x (W.line D t) p') (finProdFinEquiv.symm i).1)
    (fun t p' => hv (eV S dh m x (W.line D t) p') (finProdFinEquiv.symm i).1)
    (fun p' => hv (tZe x D.Q p') (finProdFinEquiv.symm i).1) (fun p' => hv (tZe x D.K p') (finProdFinEquiv.symm i).1)
    (fun p' => hv (tZe x D.V p') (finProdFinEquiv.symm i).1)
    (fun p' c => dZe x W.Q D.Q p' _) (fun p' c => dZe x W.K D.K p' _) (fun p' c => dZe x W.V D.V p' _)
    p (finProdFinEquiv.symm i).2
  simp only [TW.line_zero] at h
  exact h

lemma dYe (p : Fin S) (i : Fin (m * dh)) :
    HasDerivAt (fun t => eY S dh m τ x (W.line D t) p i) (tYe τ x W D p i) 0 := by
  have hfun : (fun t => eY S dh m τ x (W.line D t) p i)
      = fun t => (∑ l, (W.O i l + t * D.O i l) * eOut S dh m τ x (W.line D t) p l) * cn dh m := by
    funext t
    simp [eY, TW.line]
  rw [hfun]
  have h := (HasDerivAt.fun_sum (u := univ) fun l _ =>
    (AttnNet.hasDerivAt_affine'' (W.O i l) (D.O i l)).mul (dOe τ x W D p l)).mul_const (cn dh m)
  simp only [TW.line_zero] at h
  convert h using 1
  simp [tYe, Finset.sum_add_distrib, add_mul]

lemma dFe (p : Fin S) : HasDerivAt (fun t => eF S dh m τ x (W.line D t) p) (tFe τ x W D p) 0 := by
  have hfun : (fun t => eF S dh m τ x (W.line D t) p)
      = fun t => (∑ i, 1 * eY S dh m τ x (W.line D t) p i) * (1 / ((m * dh : ℕ) : ℝ)) := by
    funext t
    simp [eF]
  rw [hfun]
  have h := (HasDerivAt.fun_sum (u := univ) fun i _ => (dYe τ x W D p i).const_mul 1).mul_const (1 / ((m * dh : ℕ) : ℝ))
  convert h using 1
  rfl

theorem adjointE : ∑ p, (eF S dh m τ x W p - ys p) * tFe τ x W D p = gradDotE τ ys x W D := by
  have h1 : ∑ p, (eF S dh m τ x W p - ys p) * tFe τ x W D p = ∑ p, ∑ i, eBY S dh m τ ys x W p i * tYe τ x W D p i := by
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [tFe, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [eBY]
    ring
  have h3 : ∑ p, ∑ i, eBY S dh m τ ys x W p i * tYe τ x W D p i
      = (∑ i, ∑ i', (∑ p, eBY S dh m τ ys x W p i * eOut S dh m τ x W p i' * cn dh m) * D.O i i')
        + ∑ p, ∑ l, eBA S dh m τ ys x W p l * tOe τ x W D p l := by
    have e1 : ∀ p i, eBY S dh m τ ys x W p i * tYe τ x W D p i
        = eBY S dh m τ ys x W p i * ((∑ l, D.O i l * eOut S dh m τ x W p l) * cn dh m)
          + eBY S dh m τ ys x W p i * ((∑ l, W.O i l * tOe τ x W D p l) * cn dh m) := by
      intro p i
      unfold tYe
      rw [Finset.sum_add_distrib]
      ring
    simp only [e1, Finset.sum_add_distrib]
    congr 1
    · exact AttnNet.sum_outer (eBY S dh m τ ys x W) (eOut S dh m τ x W) D.O (cn dh m)
    · refine Finset.sum_congr rfl fun p _ => ?_
      rw [AttnNet.lin_adj]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [eBA, Ops.linearT_apply]
  have h4 : ∑ p, ∑ l, eBA S dh m τ ys x W p l * tOe τ x W D p l
      = (∑ p, ∑ i, eBQ S dh m τ ys x W p i * tZe x D.Q p i)
        + (∑ p, ∑ i, eBK S dh m τ ys x W p i * tZe x D.K p i)
        + ∑ p, ∑ i, eBV S dh m τ ys x W p i * tZe x D.V p i := by
    have e : ∀ (F : Fin S → Fin (m * dh) → ℝ), ∑ p, ∑ l, F p l
        = ∑ j : Fin m, ∑ p, ∑ c : Fin dh, F p (finProdFinEquiv (j, c)) := by
      intro F
      simp_rw [sum_hv]
      rw [Finset.sum_comm]
    rw [e, e, e, e]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have h := head_adj τ (fun p' => hv (eQ S dh m x W p') j) (fun p' => hv (eK S dh m x W p') j)
      (fun p' => hv (eV S dh m x W p') j) (fun p' => hv (tZe x D.Q p') j) (fun p' => hv (tZe x D.K p') j)
      (fun p' => hv (tZe x D.V p') j) (fun p' => hv (eBA S dh m τ ys x W p') j)
    simp only [tOe, eBQ, eBK, eBV, mg, Equiv.symm_apply_apply]
    exact h
  have h5 : ∀ (DA : Fin (m * dh) → Fin (m * dh) → ℝ) (B : Fin S → Fin (m * dh) → ℝ),
      ∑ p, ∑ i, B p i * tZe x DA p i = ∑ i, ∑ i', (∑ p, B p i * x p i' * cn dh m) * DA i i' :=
    fun DA B => AttnNet.sum_outer B x DA (cn dh m)
  rw [h1, h3, h4, h5, h5, h5]
  unfold gradDotE
  ring

/-- **The executed backward pass of `eStep` is the gradient of the loss** (stream and readout frozen): for every
    direction D in (W_Q, W_K, W_V, W_O), d/dt Σ_p (f_p(W + t D) − y*_p)²/2 at t = 0 is the inner product of the gradient
    used by `eStep` with D. -/
theorem eStep_grad (W D : TW (m * dh)) :
    HasDerivAt (fun t => lossE τ ys x (W.line D t)) (gradDotE τ ys x W D) 0 := by
  have h := HasDerivAt.fun_sum (u := univ) fun p _ =>
    (((dFe τ x W D p).sub_const (ys p)).pow 2).div_const 2
  simp only [TW.line_zero] at h
  unfold lossE
  rw [← adjointE τ ys x W D]
  convert h using 1
  refine Finset.sum_congr rfl fun p _ => ?_
  push_cast
  ring

end Frozen

end TensorEngine.Blocks
