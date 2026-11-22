import TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

open MeasureTheory Filter Topology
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
  simp [Experiment.gradSize, optimizerInput, Experiment.routine, hs, layerMeanSq, layerSum]

private def probeLogit {n : ℕ} (χ : ℝ) (t : ℕ) (z : Draw 0 1 n) : ℝ :=
  let R : Routine 0 1 := ⟨1, fun _ s g => g (Fin.last s), fun _ _ _ => χ⟩
  NT.output (fun x => (max x 0)^2) (fun _ _ => 1) R t z 0

/- [eq:initstable, TP4b:1482–1496] "\hh_{0}^{l},\xx_{0}^{l}=\Theta(1),\forall l\in[L],\quad\text{and}\quad \ff_{0}=O(1)."
[defn:BigO, TP4b:417–428] uses "almost surely" and "for sufficiently large $n$".
One hidden layer, one input 1, squared ReLU, independent Gaussian NTP init.
The derivative 2 max(x,0) is Lipschitz. The activation is nonnegative, preserves
positivity, and has the exact uniform scaled ReLU-square limit. SGD satisfies the
optimizer hypotheses. NTP has r₁=1/2, r_out=0, outInit=1/2 and both d's equal 1/2.
These satisfy actlogitinit, faithful_init, stable_faithful and nontrivial.

[eqn:kernelupdate, TP4b:1593,1595]
  we say an abcd-parametrization of an $L$-hidden layer MLP \emph{is in the operator regime} if there exists a function $\calK: \R^{\NN} \to \R^\NN$, which we call an \emph{operator}, such that for all training routines and every $t \ge 0$, as width $n\to\infty$,
    \ff_{t+1} - \ff_t - \eta \calK(\ff_t) \asto 0.
The two smooth constant errors share f₀ exactly. At unit rate the first increments
are opposite, with tangent coefficient E[(U₊)⁴]+E[V²(2U₊)²]=3/2+2. -/
/-- NTP witnesses both the a.s. upper-bound obstruction and the need to supply the error to the operator. -/
theorem ntp_initial_logits_unbounded :
    ∀ᵐ z ∂widthLaw 0 1,
      (∀ b : ℕ, ∃ᶠ n in atTop, (b : ℝ) < |probeLogit 1 0 (z n)|) ∧
      Tendsto (fun n => probeLogit 1 1 (z n) - probeLogit (-1) 1 (z n)) atTop (𝓝 (-7)) := by
  sorry

end TensorEngine.TP4bLimits
