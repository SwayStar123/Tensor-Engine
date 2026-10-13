/- Per-head attention as a block nonlinearity: the executed per-head ops (`Ops.contract`, `Ops.causalSoftmax`,
   `Ops.attendMap`) on the blocks of the query / key / value vectors are pseudo-Lipschitz in the block coordinates
   (the softmax is 2-Lipschitz in the scores; the scores are bilinear; the values enter linearly). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.AttentionLimit.Softmax

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- One head: causal softmax attention over S positions of head_dim dh, with the executed ops. -/
def headOut (S dh : ℕ) (τ : ℝ) (q kk vv : Fin S → Fin dh → ℝ) : Fin S → Fin dh → ℝ :=
  Ops.attendMap (Ops.causalSoftmax (Ops.contract τ q kk)) vv

lemma headOut_eq (S dh : ℕ) (τ : ℝ) (q kk vv : Fin S → Fin dh → ℝ) (p : Fin S) (c : Fin dh) :
    headOut S dh τ q kk vv p c
      = ∑ k, Ops.causalSoftmaxRow p (fun k' => (∑ c', q p c' * kk k' c') * τ) k * vv k c := by
  unfold headOut
  rw [Ops.attendMap_apply]
  refine Finset.sum_congr rfl fun k _ => ?_
  have h : Ops.contract τ q kk p = fun k' => (∑ c', q p c' * kk k' c') * τ :=
    funext fun k' => Ops.contract_apply _ _ _ _ _
  simp only [Ops.causalSoftmax, h]

/-- Pseudo-Lipschitz in the block coordinates: if the query, key and value arrays are functions of a flat vector
    with pseudo-Lipschitz coordinates, so is the head's output. -/
theorem plx_headOut {N S dh : ℕ} (τ : ℝ) (Q K V : (Fin N → ℝ) → Fin S → Fin dh → ℝ)
    (hQ : ∀ p c, PLx (fun v => Q v p c)) (hK : ∀ p c, PLx (fun v => K v p c))
    (hV : ∀ p c, PLx (fun v => V v p c)) (p : Fin S) (c : Fin dh) :
    PLx (fun v => headOut S dh τ (Q v) (K v) (V v) p c) := by
  simp_rw [headOut_eq]
  refine PLx.sum _ fun k _ => ?_
  refine PLx.mul ?_ (hV k c)
  have hs : ∀ k' : Fin S, PLx (fun v => (∑ c', Q v p c' * K v k' c') * τ) := fun k' =>
    PLx.mul_const (PLx.sum _ fun c' _ => (hQ p c').mul (hK k' c')) τ
  refine PLx.comp_lip (g := fun s : Fin S → ℝ => Ops.causalSoftmaxRow p s k) (s := fun k' v => (∑ c', Q v p c' * K v k' c') * τ) 2 ?_ hs
  intro u u'
  exact AttnNet.softmaxRow_lip p k u' u

end TensorEngine.Blocks
