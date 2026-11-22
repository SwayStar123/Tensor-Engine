import TensorEngine.Proofs.TP4bLimits.Clip.Tangent

open MeasureTheory ProbabilityTheory Filter

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

open Programs.OuterAS

private def silentSGD : Routine 0 1 :=
  ⟨1, fun _ t g => g (Fin.last t), fun _ _ => 0⟩

private def silentLogit {n : ℕ} (t : ℕ) (z : Draw 0 1 n) : ℝ :=
  finiteNT .unscaled id (fun _ _ => 1) (1/2) silentSGD t z 0

/- [thm:NTlimitWD, TP4b:2389–2399]:
\mathring{\ff}_{t+1} - \mathring{\ff}_{0}&=
  -\eta
  \sum_{s=0}^t (1 - \lambda)^{t-s} \Diag\sum_{l=1}^{L+1}
  \la{d\hh^{l}_{t+1}}
  \Qketdbra{d\hh^{l}_{s}}{\cchi_s}{\xx^{l-1}_{s}}
  {\xx^{l-1}_{t+1}}\ra.
Here L=d=B=1, input 1, φ=id, Q=SGD, ε=0, η=1, λ=1/2, with the prescribed
independent Gaussian NTP weights. The derivative, optimizer and signal are PL.
Every barred update vanishes. The printed right side predicts a zero increment. -/
/-- Decaying both weights of the linear one-hidden-layer MLP multiplies its logit by one quarter. -/
theorem silent_decay_step {n : ℕ} (hn : 0 < n) (z : Draw 0 1 n) :
    silentLogit 1 z - silentLogit 0 z = -(3/4) * silentLogit 0 z := by
  sorry

/-- The discrepancy in [thm:NTlimitWD] has limiting variance 9/16 even with no optimizer update. -/
theorem silent_decay_increment :
    TendstoInDistribution (fun n (z : Draw 0 1 n) => silentLogit 1 z - silentLogit 0 z)
      atTop id (primitiveLaw 0 2) (gaussianReal 0 (9/16)) := by
  sorry

end TensorEngine.TP4bLimits.Clip
