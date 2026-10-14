/- Non-vacuity witness, part 3: the network and its facts (see WitnessNet.lean). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.Gauss
import TensorEngine.Proofs.TrainedRules.WitnessNet

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp TensorEngine.Rules

noncomputable def lay1 : LinLayer Om n1 d0 :=
  { kf := fun _ => 1, sd := fun _ => 1, W0 := fun N i j ω => 1 * Z1 N i j ω, G := fun _ _ _ _ => 0,
    ΔW := fun _ _ _ _ => 0 }
noncomputable def lay2 : LinLayer Om n2 n1 :=
  { kf := fun _ => 1, sd := fun N => N ^ (-(1 / 2 : ℝ)), W0 := fun N i j ω => N ^ (-(1 / 2 : ℝ)) * Z2 N i j ω,
    G := fun _ _ _ _ => 0, ΔW := fun _ _ _ _ => 0 }
noncomputable def lay3 : LinLayer Om n3 n2 :=
  { kf := fun _ => 1, sd := fun N => N ^ (-1 : ℝ), W0 := fun N i j ω => N ^ (-1 : ℝ) * Z3 N i j ω,
    G := fun _ _ _ _ => 0, ΔW := fun _ _ _ _ => 0 }

/-- The network: input 1, biases 0, the three layers above, no training. -/
noncomputable def net : Mlp2Net Om d0 n1 n2 n3 :=
  { X0 := fun _ _ _ => 1, L1 := lay1, B1 := fun _ _ _ => 0, ΔB1 := fun _ _ _ => 0, L2 := lay2,
    B2 := fun _ _ _ => 0, ΔB2 := fun _ _ _ => 0, L3 := lay3, B3 := fun _ _ _ => 0, ΔB3 := fun _ _ _ => 0 }

theorem net_isGauss : Trained.Mlp2IsGauss net Z1 Z2 Z3 :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩

example (N : ℝ) (ω : Om N) (j : Fin (n1 N)) :
    net.y1 N ω j = (∑ k : Fin (d0 N), 1 * ω (Sum.inl (j, k)) * 1) * 1 := by
  simp [Mlp2Net.y1, LinLayer.out, linRV, Ops.linear_apply, net, lay1, LinLayer.W0', Z1]

end TensorEngine.Rules.Trained.Witness
