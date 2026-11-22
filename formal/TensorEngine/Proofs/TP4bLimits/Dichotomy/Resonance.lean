import TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section
namespace TensorEngine.TP4bLimits

def shiftedSoftplus (b x : ℝ) : ℝ := Real.log (1 + Real.exp (x+b))

def sigmoidAt (b x : ℝ) : ℝ := (1 + Real.exp (-(x+b)))⁻¹

/-- One hidden unit's contribution averaged over its two independent Gaussian coordinates. -/
def frozenReadoutStep (b η : ℝ) : ℝ :=
  ∫ u, ∫ v, v * shiftedSoftplus b (u + η * v * sigmoidAt b u)
    ∂gaussianReal 0 1 ∂gaussianReal 0 1

/-- The initial slope and the large-rate slope use different moments of the same sigmoid [TP4b:3259–3268]. -/
theorem softplus_slopes (b : ℝ) :
    HasDerivAt (frozenReadoutStep b) (∫ u, sigmoidAt b u ^ 2 ∂gaussianReal 0 1) 0 ∧
    Tendsto (fun η => frozenReadoutStep b η / η) atTop
      (𝓝 ((∫ u, sigmoidAt b u ∂gaussianReal 0 1) / 2)) := by
  sorry

/- [TP4b:3259–3268] "then one can calculate" followed by
\braket{\widehat{W}_{0}^{L+1}}{\tilde{x}_{1}^{L}} \ne
\partial_\eta \braket{\widehat{W}_{0}^{L+1}}{{x}_{1}^{L}}|_{\eta=0}.
Take L=d=B=1, input 1, error −1, SGD, (a,b,c,d)=(0,0,0,1) and (1,0,1,1).
Hence r=0, r_out=1, outInit=1, δ=e_L=1. All three training bounds hold.
The shift below gives a smooth nonnegative increasing activation of uniform ReLU asymptote.
This contradicts the slope test alone. -/
/-- Some admissible shifted softplus has equal slopes at zero and infinity [TP4b:3259–3268]. -/
theorem resonant_slopes_can_agree :
    ∃ b : ℝ, ReluLike (shiftedSoftplus b) ∧
      Tendsto (fun η => frozenReadoutStep b η / η) atTop
        (𝓝 (deriv (frozenReadoutStep b) 0)) := by
  sorry

end TensorEngine.TP4bLimits
