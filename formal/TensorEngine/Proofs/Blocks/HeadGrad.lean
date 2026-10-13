/- The executed per-head backward ops are the adjoint of the head's derivative (forward-mode tangent `headTan`):
   Σ_p Σ_c go_pc (d/dt headOut)_pc = Σ_p Σ_c (headDQ go)_pc (dq)_pc + (headDK go)_pc (dk)_pc + (headDV go)_pc (dv)_pc.
   Used to show that the SGD updates of the executed networks (`TrainExec.lean`, `TrainAllExec.lean`) are the gradient
   of the loss (`TrainGrad.lean`). Built on the generic adjoint lemmas of round 4 (`Programs.AttnNet.back_symm`,
   `contract_adj`, `attend_adj`) and the softmax derivative `softmaxRow_hasDerivAt_curve`. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Backward
import TensorEngine.Proofs.AttentionLimit.Grad

open Finset

noncomputable section

namespace TensorEngine.Blocks

open Programs

variable {S dh : ℕ} (τ : ℝ)

/-- The scores of query p (the executed `Ops.contract τ`). -/
def hScore (q kk : Fin S → Fin dh → ℝ) (p : Fin S) : Fin S → ℝ := fun j => (∑ c, q p c * kk j c) * τ

/-- The tangent of the scores. -/
def hScoreT (q kk tq tk : Fin S → Fin dh → ℝ) (p : Fin S) : Fin S → ℝ :=
  fun j => (∑ c, (tq p c * kk j c + q p c * tk j c)) * τ

/-- The forward-mode tangent of one head's output. -/
def headTan (q kk vv tq tk tv : Fin S → Fin dh → ℝ) (p : Fin S) (c : Fin dh) : ℝ :=
  ∑ j, (Ops.causalSoftmaxBackRow p (hScore τ q kk p) (hScoreT τ q kk tq tk p) j * vv j c
    + Ops.causalSoftmaxRow p (hScore τ q kk p) j * tv j c)

/-- The derivative of a head's output along curves of queries, keys and values. -/
theorem head_hasDerivAt (Q K V : ℝ → Fin S → Fin dh → ℝ) (tq tk tv : Fin S → Fin dh → ℝ) {t₀ : ℝ}
    (hQ : ∀ p c, HasDerivAt (fun t => Q t p c) (tq p c) t₀) (hK : ∀ p c, HasDerivAt (fun t => K t p c) (tk p c) t₀)
    (hV : ∀ p c, HasDerivAt (fun t => V t p c) (tv p c) t₀) (p : Fin S) (c : Fin dh) :
    HasDerivAt (fun t => headOut S dh τ (Q t) (K t) (V t) p c)
      (headTan τ (Q t₀) (K t₀) (V t₀) tq tk tv p c) t₀ := by
  simp_rw [headOut_eq]
  have hs : ∀ j, HasDerivAt (fun t => (∑ c', Q t p c' * K t j c') * τ) (hScoreT τ (Q t₀) (K t₀) tq tk p j) t₀ :=
    fun j => (HasDerivAt.fun_sum (u := univ) fun c' _ => (hQ p c').mul (hK j c')).mul_const τ
  have hP := fun j => AttnNet.softmaxRow_hasDerivAt_curve p j (fun j' t => (∑ c', Q t p c' * K t j' c') * τ)
    (hScoreT τ (Q t₀) (K t₀) tq tk p) hs
  have h := HasDerivAt.fun_sum (u := univ) fun j _ => (hP j).mul (hV j c)
  exact h

/-- **The head backward is the adjoint of the head tangent.** -/
theorem head_adj (q kk vv tq tk tv go : Fin S → Fin dh → ℝ) :
    ∑ p, ∑ c, go p c * headTan τ q kk vv tq tk tv p c
      = (∑ p, ∑ c, headDQ S dh τ q kk vv go p c * tq p c) + (∑ p, ∑ c, headDK S dh τ q kk vv go p c * tk p c)
        + ∑ p, ∑ c, headDV S dh τ q kk vv go p c * tv p c := by
  set P : Fin S → Fin S → ℝ := fun p => Ops.causalSoftmaxRow p (hScore τ q kk p) with hP
  set tP : Fin S → Fin S → ℝ := fun p => Ops.causalSoftmaxBackRow p (hScore τ q kk p) (hScoreT τ q kk tq tk p)
    with htP
  have h1 := AttnNet.attend_adj go P tP vv tv
  have hdv : ∀ q' c, headDV S dh τ q kk vv go q' c = ∑ p, go p c * P p q' := by
    intro q' c
    unfold headDV
    rw [Ops.attendBackV_apply]
    refine Finset.sum_congr rfl fun p _ => ?_
    have h : Ops.contract τ q kk p = hScore τ q kk p := funext fun j => Ops.contract_apply _ _ _ _ _
    congr 1
    show Ops.causalSoftmaxRow p (Ops.contract τ q kk p) q' = _
    rw [h]
  have hDS : ∀ p j, headDS S dh τ q kk vv go p j
      = Ops.causalSoftmaxBackRow p (hScore τ q kk p) (fun j' => ∑ c, go p c * vv j' c) j := by
    intro p j
    unfold headDS
    simp only [Ops.causalSoftmaxBack]
    have h : Ops.contract τ q kk p = hScore τ q kk p := funext fun j => Ops.contract_apply _ _ _ _ _
    rw [h]
    congr 1
    funext j'
    exact Ops.attendBackP_apply _ _ _ _
  have h2 : ∑ p, ∑ q', tP p q' * (∑ c, go p c * vv q' c)
      = ∑ p, ∑ q', headDS S dh τ q kk vv go p q' * hScoreT τ q kk tq tk p q' := by
    refine Finset.sum_congr rfl fun p _ => ?_
    have := AttnNet.back_symm p (hScore τ q kk p) (hScoreT τ q kk tq tk p) (fun j' => ∑ c, go p c * vv j' c)
    simp only [htP, hDS]
    rw [← this]
    exact Finset.sum_congr rfl fun q' _ => mul_comm _ _
  have h3 := AttnNet.contract_adj (fun p j => headDS S dh τ q kk vv go p j) q kk tq tk τ
  have hdq : ∀ p c, headDQ S dh τ q kk vv go p c = ∑ k, headDS S dh τ q kk vv go p k * τ * kk k c := by
    intro p c
    unfold headDQ
    rw [Ops.contractBackA_apply]
  have hdk : ∀ q' c, headDK S dh τ q kk vv go q' c = ∑ p, headDS S dh τ q kk vv go p q' * τ * q p c := by
    intro q' c
    unfold headDK
    rw [Ops.contractBackB_apply]
  have hT : ∀ p, headTan τ q kk vv tq tk tv p = fun c => ∑ q', (tP p q' * vv q' c + P p q' * tv q' c) := fun p => rfl
  simp only [hT]
  rw [h1, h2]
  simp only [hScoreT] at h3 ⊢
  rw [h3]
  simp only [hdq, hdk, hdv]

end TensorEngine.Blocks
