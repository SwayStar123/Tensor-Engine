/- The gradient the shipped Adam is fed is the loss gradient of the executed network (`transformer_adam_gradient`): the
   executed network at the IR's matrices W and vector parameters w is `Weights.ofIR W w`, its loss along any line
   (W + s dW, w + s dw) has at s = 0 the derivative Σ (matrix gradient) · dW + Σ (vector gradient) · dw, with the
   gradients the IR's `mOuterW` / `vOuterW` that `Net.step` hands to Adam. Proof: the loss of `tfF c` is the executed
   loss (forward agreement `ExecFwd`), and its generated gradients are the loss gradients (`tfF_hasDerivAt_lossW`) and
   `tfNet`'s (`mOuterW_eq`, `vOuterW_eq`). -/
import TensorEngine.Proofs.Transformer.ExecFwd
import TensorEngine.Proofs.Transformer.FwdBwd
import TensorEngine.Proofs.Transformer.FwdDiff

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet

variable {c : Cfg} {n : ℕ}

/-- The loss of `tfF c` is the executed network's loss Σ_p ℓ_p(f_p). -/
lemma lossW_eq (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) :
    (tfF c).lossW W w = ∑ p, c.loss p ((Weights.ofIR W w).f p) := by
  refine Finset.sum_congr rfl fun p _ => congrArg (c.loss p) (funext fun o => ?_)
  show (tfF c).net.momW W w ((tfF c).fw ((tfF c).loss (lossIdx c (p, o)))) = _
  rw [tfF_loss, Equiv.symm_apply_apply]
  exact (tfF_momW W w _).trans ((fwd (agree_ofIR W w)).f p o)

/-- **The gradient Adam is fed is the loss gradient of the executed network.** Under ε_norm > 0, act' = `dact`,
    ℓ_p' = `dl`, n > 0 and `NormPos` (every RMS-norm mean square at (W, w) positive: the one kink of the RMS scale),
    the loss Σ_p ℓ_p(f_p) of the executed network `Weights.ofIR` along any line (W + s dW, w + s dw) has at s = 0 the
    derivative Σ mOuterW/(n√n) · dW + Σ vOuterW/n · dw. -/
theorem transformer_adam_gradient (hε : 0 < c.εN) (hact : ∀ u, HasDerivAt c.act (c.dact u) u)
    (hloss : ∀ p f, HasFDerivAt (c.loss p)
      (∑ o, c.dl p f o • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) o) f)
    (hn : 0 < n) (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ)
    (dW : Mat c.L c.H → Fin n → Fin n → ℝ) (dw : Vec c.L c.d c.O → Fin n → ℝ) (hp : NormPos c W w) :
    HasDerivAt (fun s : ℝ => ∑ p, c.loss p ((Weights.ofIR (W + s • dW) (w + s • dw)).f p))
      ((∑ k, ∑ i, ∑ j, (tfNet c).mOuterW W w k i j / (n * Real.sqrt n) * dW k i j) +
        ∑ v, ∑ i, (tfNet c).vOuterW W w v i / n * dw v i) 0 := by
  have h := tfF_hasDerivAt_lossW hε hact hloss hn dW dw hp
  simp only [← lossW_eq] at h ⊢
  simp only [mOuterW_eq, vOuterW_eq]
  exact h

end TensorEngine.Programs.Transformer
