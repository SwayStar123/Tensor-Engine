import TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

open MeasureTheory Filter
noncomputable section

namespace TensorEngine.TP4bLimits

/- [defn:faithful, TP4b:1498–1502] "the input
to $Q_{_{t}}^{l}$ is $\Theta(1)$ for every $l \in [L]$."
Setup 2.3.1 permits the identically zero error signal (a constant loss suffices).
This example applies even to a nonzero input, positive η, nonlinear activation, and NTP. -/
/-- A permitted zero error signal gives exactly zero current optimizer inputs [eqn:abcdupdate]. -/
theorem zero_signal_gradient {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (S : Schedule B) (t : ℕ) (hs : S.error t = fun _ => 0) (l : Layer H) (n : ℕ)
    (z : Draw H d n) : E.gradSize p S t l n z = 0 := by
  simp [Experiment.gradSize, hs, layerSum]

/- [eq:initstable, TP4b:1482–1496] "\hh_{0}^{l},\xx_{0}^{l}=\Theta(1),\forall l\in[L],\quad\text{and}\quad \ff_{0}=O(1)."
[defn:BigO, TP4b:417–428] uses "almost surely" and "for sufficiently large $n$".
One hidden layer, one input 1, squared ReLU, independent Gaussian NTP init.
The derivative 2 max(x,0) is Lipschitz. The activation is nonnegative, preserves
positivity, and has the exact uniform scaled ReLU-square limit. SGD satisfies the
optimizer hypotheses. The NTP table meets eq:actlogitinit including readout equality. -/
/-- Independent widths at NNGP scale have unbounded logits a.s. [lemma:stabilityconditionsinit]. -/
theorem ntp_initial_logits_unbounded :
    ∀ᵐ z ∂widthLaw 0 1, ∀ b : ℕ, ∃ᶠ n in atTop,
      (b : ℝ) < |logits (fun x => (max x 0)^2) (fun _ : Fin 1 => fun _ : Fin 1 => 1)
        (initial (AbcdParam.ntp 1) (z n)) 0| := by
  sorry

end TensorEngine.TP4bLimits
