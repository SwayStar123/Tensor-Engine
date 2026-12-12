/- The parameter gradients the IR's Adam is fed are the loss gradient of the executed network
   (`transformer_adam_gradient`): the executed network at the IR's matrices W and vector parameters w is
   `Weights.ofIR W w`; under act' = `dact` off a set K of activation kinks and ℓ_p' = `dl`, its loss Σ_p ℓ_p(f_p)
   along any line (W + s dW, w + s dw) has at s the derivative Σ (matrix gradient) · dW + Σ (vector gradient) · dw
   with the gradients the IR's `mOuterW` / `vOuterW` at that point, except at the times s where some pre-activation
   is in K; the failing times are countable when K is. Proof: the loss of `tfF c` is the executed loss (forward
   agreement `ExecFwd`), its generated gradients are the loss gradients (`FNet.badTimes_subset_hit`, kinks `tfF_kinks`) and `tfNet`'s
   (`mOuterW_eq`, `vOuterW_eq`). The backward signals themselves are not claimed to be loss derivatives. -/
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
  show ∑ p, c.loss p (fun o => (tfF c).net.momW W w ((tfF c).fw (FTag.f ((lossIdx c).symm (lossIdx c (p, o))).1
    ((lossIdx c).symm (lossIdx c (p, o))).2))) = _
  simp only [Equiv.symm_apply_apply]
  refine Finset.sum_congr rfl fun p _ => congrArg (c.loss p) (funext fun o => ?_)
  exact (tfF_momW W w (.f p o)).trans ((fwd (agree_ofIR W w)).f p o)

/-- **The IR's parameter gradients are the loss gradient of the executed network.** Under ε_norm > 0, act Lipschitz
    at the points of K with act' = `dact` off K, ℓ_p' = `dl` and n > 0, the loss Σ_p ℓ_p(f_p) of `Weights.ofIR` along
    any line (W + s dW, w + s dw) has at s the derivative Σ mOuterW/(n√n) · dW + Σ vOuterW/n · dw (at the point of the
    line) unless some pre-activation of the executed network is in K at s; the failing times are countable when K
    is. -/
theorem transformer_adam_gradient {K : Set ℝ} (hε : 0 < c.εN) (hlip : ∀ u ∈ K, LipAt c.act u)
    (hact : ∀ u ∉ K, HasDerivAt c.act (c.dact u) u)
    (hloss : ∀ p f, HasFDerivAt (c.loss p)
      (∑ o, c.dl p f o • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) o) f)
    (hn : 0 < n) (W dW : Mat c.L c.H → Fin n → Fin n → ℝ) (w dw : Vec c.L c.d c.O → Fin n → ℝ) :
    {s : ℝ | ¬ HasDerivAt (fun s : ℝ => ∑ p, c.loss p ((Weights.ofIR (W + s • dW) (w + s • dw)).f p))
      ((∑ k, ∑ i, ∑ j, (tfNet c).mOuterW (W + s • dW) (w + s • dw) k i j / (n * Real.sqrt n) * dW k i j) +
        ∑ v, ∑ i, (tfNet c).vOuterW (W + s • dW) (w + s • dw) v i / n * dw v i) s} ⊆
      {s | ∃ l p i, ((Weights.ofIR (W + s • dW) (w + s • dw)).fwd l).hid p i ∈ K} ∧
    (K.Countable → {s : ℝ | ¬ HasDerivAt
      (fun s : ℝ => ∑ p, c.loss p ((Weights.ofIR (W + s • dW) (w + s • dw)).f p))
      ((∑ k, ∑ i, ∑ j, (tfNet c).mOuterW (W + s • dW) (w + s • dw) k i j / (n * Real.sqrt n) * dW k i j) +
        ∑ v, ∑ i, (tfNet c).vOuterW (W + s • dW) (w + s • dw) v i / n * dw v i) s}.Countable) := by
  have h := (tfF c).badTimes_subset_hit tfF_wf hn (tfF_kinks hε hlip hact hloss) W dW w dw
  simp only [FNet.badTimes, ← lossW_eq, mOuterW_eq, vOuterW_eq] at h ⊢
  exact ⟨fun s hs => tfF_hit (h.1 hs), h.2⟩

end TensorEngine.Programs.Transformer
