import TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import Mathlib.Analysis.SpecialFunctions.Sigmoid

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section
namespace TensorEngine.TP4bLimits

def shiftedSoftplus (b x : ℝ) : ℝ := Programs.GenX.logistic (-(x + b))

/-- One hidden unit's contribution averaged over its two independent Gaussian coordinates. -/
def frozenReadoutStep (b η : ℝ) : ℝ :=
  ∫ u, ∫ v, v * shiftedSoftplus b (u + η * v * Real.sigmoid (u + b))
    ∂gaussianReal 0 1 ∂gaussianReal 0 1

/-- The large-rate intercept also detects nonlinearity when the endpoint slopes agree. -/
theorem softplus_slopes (b : ℝ) :
    let slope := (∫ u, Real.sigmoid (u + b) ∂gaussianReal 0 1) / 2
    HasDerivAt (frozenReadoutStep b) (∫ u, Real.sigmoid (u + b) ^ 2 ∂gaussianReal 0 1) 0 ∧
    Tendsto (fun η => frozenReadoutStep b η / η) atTop (𝓝 slope) ∧
    Tendsto (fun η => frozenReadoutStep b η - η * slope) atTop
      (𝓝 (b * ∫ v : ℝ, max v 0 ∂gaussianReal 0 1)) := by
  sorry

def resonanceParam : AbcdParam 1 := ⟨![0, 1], 0, ![0, 1], 1⟩

def resonanceExperiment (b : ℝ) (hφ : ReluLike (shiftedSoftplus b)) : Experiment 0 1 1 where
  φ := shiftedSoftplus b
  data := fun _ _ => 1
  Q := fun _ t g => g (Fin.last t)
  activation := hφ
  optimizer := ⟨fun _ t => Blocks.PLx.coord (Fin.last t), fun _ _ => rfl⟩
  nonzero := ⟨0, 0, one_ne_zero⟩

/- [TP4b:3259–3264]
  If the last layer update is not maximal and $\delta$ takes one of such values (such as $\delta=1$ when $r_l = 0$ for exactly one $l$), then one can calculate
  \begin{equation}
    \braket{\widehat{W}_{0}^{L+1}}{\tilde{x}_{1}^{L}} \ne
    \partial_\eta \braket{\widehat{W}_{0}^{L+1}}{{x}_{1}^{L}}|_{\eta=0}.
  \end{equation}
  which means that $\mathring f_1$ is not perfectly linear in $\eta$.

  Independent Gaussian input and readout entries, L=d=B=1, input 1, SGD and error −1.
  The hidden step sends U to U+ηVφ′(U). The trained readout is V/n+ηφ(U)/n².
  The second summand vanishes in the width limit for each fixed η. The uniform
  scaled ReLU error is at most t(|b|+log 2), and φ′ is the positive sigmoid. -/
/-- In this executed resonant MLP the slopes agree, but its nonzero intercept excludes an operator. -/
theorem resonant_slopes_can_agree :
    ∃ (b : ℝ) (hφ : ReluLike (shiftedSoftplus b)),
      let E := resonanceExperiment b hφ
      let p := resonanceParam
      b < 0 ∧ ReluAsymptote E.φ 1 ∧ p.InitStable ∧ p.InitFaithful ∧ p.TrainBounds ∧
        p.ActiveOutput ∧ p.r = 0 ∧ E.Resonant p ∧
        (∀ η : ℝ, 0 < η → Vanishes (fun _ z =>
          E.f p (Experiment.singleProbe 0 η) 1 z 0 - E.f p (Experiment.singleProbe 0 η) 0 z 0 -
            frozenReadoutStep b η)) ∧
        Tendsto (fun η => frozenReadoutStep b η / η) atTop (𝓝 (deriv (frozenReadoutStep b) 0)) ∧
        ¬ E.OperatorRegime p := by
  sorry

end TensorEngine.TP4bLimits
