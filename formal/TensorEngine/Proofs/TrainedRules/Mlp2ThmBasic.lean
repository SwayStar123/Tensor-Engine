/- The part of `Proofs/TrainedRules/Mlp2Thm.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Mlp2
import TensorEngine.Proofs.TrainedRules.Node
import TensorEngine.Proofs.TrainedRules.OpNorm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- On the event E every init matrix has its operator-norm bound |W0 v|^2 <= 64 sd^2 (m + n) |v|^2 (all v). -/
def Mlp2Hop (M : Mlp2Net Ω d0 n1 n2 n3) (E : ∀ N, Set (Ω N)) : Prop :=
  (∀ N, ∀ ω ∈ E N, OpBound (n1 N) (d0 N) (64 * M.L1.sd N ^ 2) (fun i j => M.L1.W0 N i j ω)) ∧
  (∀ N, ∀ ω ∈ E N, OpBound (n2 N) (n1 N) (64 * M.L2.sd N ^ 2) (fun i j => M.L2.W0 N i j ω)) ∧
  (∀ N, ∀ ω ∈ E N, OpBound (n3 N) (n2 N) (64 * M.L3.sd N ^ 2) (fun i j => M.L3.W0 N i j ω))

/-- The hypotheses of the trained network (compare `Mlp2Net.Claims`): the same per-op claims, with each linear
    layer's `TClaims` (operator-norm event E; no independence of the changes from the init weights), the trained
    quantities of layers 1, 2 vanishing off E, the biases' and the integrability hypotheses as before. -/
structure Mlp2TClaims (M : Mlp2Net Ω d0 n1 n2 n3) (A : Finset String) (r : String → ℝ) (E : ∀ N, Set (Ω N)) :
    Prop where
  hx : Upper A r (EQ Ω d0 M.X0) one
  hL1 : TClaims M.L1 A r E M.X0 noChange one one one one one (Mlp2.width 1) [one]
  hL2 : TClaims M.L2 A r E M.h1 M.dh1 (Mlp2.width (-1/2)) (Mlp2.width (-1)) (Mlp2.width (-1)) one (Mlp2.width 1)
    (Mlp2.width 1) [Mlp2.width 1]
  hL3 : TClaims M.L3 A r E M.h2 M.dh2 (Mlp2.width (-1)) (Mlp2.width (-1)) (Mlp2.width (-1)) one (Mlp2.width 1)
    one [Mlp2.width 1]
  hvan : ∀ N, ∀ ω, ω ∉ E N → Mlp2Vanish M N ω
  hB1 : Upper A r (EQ Ω n1 M.B1) one
  hB2 : Upper A r (EQ Ω n2 M.B2) one
  hB3 : Upper A r (EQ Ω n3 M.B3) one
  hΔB1 : Upper A r (EQ Ω n1 M.ΔB1) one
  hΔB2 : Upper A r (EQ Ω n2 M.ΔB2) one
  hΔB3 : Upper A r (EQ Ω n3 M.ΔB3) one
  iB : MsInt Ω n1 M.B1 ∧ MsInt Ω n2 M.B2 ∧ MsInt Ω n3 M.B3 ∧ MsInt Ω n1 M.ΔB1 ∧ MsInt Ω n2 M.ΔB2 ∧
    MsInt Ω n3 M.ΔB3
  iY : MsInt Ω n1 M.y1 ∧ MsInt Ω n1 M.z1 ∧ MsInt Ω n2 M.y2 ∧ MsInt Ω n2 M.z2 ∧ MsInt Ω n3 M.y3
  iD : (∀ c, MsInt Ω n1 (M.dy1 c)) ∧ (∀ c, MsInt Ω n1 (M.dz1 c)) ∧ (∀ c, MsInt Ω n2 (M.dy2 c)) ∧
    (∀ c, MsInt Ω n2 (M.dz2 c)) ∧ (∀ c, MsInt Ω n3 (M.dy3 c))
  iRest : MsInt Ω n1 M.h1 ∧ MsInt Ω n2 M.h2 ∧ MsInt Ω n3 M.z3 ∧ (∀ c, MsInt Ω n1 (M.dh1 c)) ∧
    (∀ c, MsInt Ω n2 (M.dh2 c)) ∧ (∀ c, MsInt Ω n3 (M.dz3 c))

end Mlp2

end TensorEngine.Rules.Trained
