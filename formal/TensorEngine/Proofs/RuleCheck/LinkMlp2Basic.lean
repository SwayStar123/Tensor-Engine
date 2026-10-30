/- The part of `Proofs/RuleCheck/LinkMlp2.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Link5Basic
import TensorEngine.Proofs.RuleCheck.LinkNodeBasic
import TensorEngine.Rules.ExamplesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- A random tensor's channel changes: none (the graph's input). -/
def noChange {n : ℝ → ℕ} : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ := fun _ _ _ _ => 0

/-- A 2-hidden-layer MLP x → W_in → +b_in → relu → W_h1 → +b_h1 → relu → W_out → +b_out with sizes d0 (input),
    n1, n2 (hidden), n3 (output): its input, layers, grown biases B and bias steps ΔB. -/
structure Mlp2Net (Ω : ℝ → Type) (d0 n1 n2 n3 : ℝ → ℕ) where
  X0 : ∀ N, Ω N → Fin (d0 N) → ℝ
  L1 : LinLayer Ω n1 d0
  B1 : ∀ N, Ω N → Fin (n1 N) → ℝ
  ΔB1 : ∀ N, Ω N → Fin (n1 N) → ℝ
  L2 : LinLayer Ω n2 n1
  B2 : ∀ N, Ω N → Fin (n2 N) → ℝ
  ΔB2 : ∀ N, Ω N → Fin (n2 N) → ℝ
  L3 : LinLayer Ω n3 n2
  B3 : ∀ N, Ω N → Fin (n3 N) → ℝ
  ΔB3 : ∀ N, Ω N → Fin (n3 N) → ℝ

namespace Mlp2Net

variable {d0 n1 n2 n3 : ℝ → ℕ} (M : Mlp2Net Ω d0 n1 n2 n3)

/-- A bias's output and change, given its input's. -/
noncomputable def biasOut {n : ℝ → ℕ} (X B : ∀ N, Ω N → Fin (n N) → ℝ) : ∀ N, Ω N → Fin (n N) → ℝ :=
  fun N ω i => Ops.biasAdd (X N ω i) (B N ω i)
noncomputable def biasChg {n : ℝ → ℕ} (X B ΔB : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) :
    Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ :=
  fun c N ω i => Ops.biasAdd (X N ω i + DX c N ω i) (B N ω i + stepIn ΔB c N ω i) - Ops.biasAdd (X N ω i) (B N ω i)
noncomputable def reluOut {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) : ∀ N, Ω N → Fin (n N) → ℝ :=
  fun N ω i => actFn "relu" (X N ω i)
noncomputable def reluChg {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) :
    Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ :=
  fun c N ω i => actFn "relu" (X N ω i + DX c N ω i) - actFn "relu" (X N ω i)

/-! The tensors in the order of `Mlp2.ops` (tensor i + 1 is op i's output) and their changes. -/
noncomputable def y1 := M.L1.out M.X0
noncomputable def dy1 := M.L1.chg M.X0 noChange
noncomputable def z1 := biasOut M.y1 M.B1
noncomputable def dz1 := biasChg M.y1 M.B1 M.ΔB1 M.dy1
noncomputable def h1 := reluOut M.z1
noncomputable def dh1 := reluChg M.z1 M.dz1
noncomputable def y2 := M.L2.out M.h1
noncomputable def dy2 := M.L2.chg M.h1 M.dh1
noncomputable def z2 := biasOut M.y2 M.B2
noncomputable def dz2 := biasChg M.y2 M.B2 M.ΔB2 M.dy2
noncomputable def h2 := reluOut M.z2
noncomputable def dh2 := reluChg M.z2 M.dz2
noncomputable def y3 := M.L3.out M.h2
noncomputable def dy3 := M.L3.chg M.h2 M.dh2
noncomputable def z3 := biasOut M.y3 M.B3
noncomputable def dz3 := biasChg M.y3 M.B3 M.ΔB3 M.dy3

/-- The network's quantities, tensor by tensor (0: the input). -/
noncomputable def q : Nat → ChangeQ
  | 0 => CQ Ω d0 M.X0 noChange
  | 1 => CQ Ω n1 M.y1 M.dy1
  | 2 => CQ Ω n1 M.z1 M.dz1
  | 3 => CQ Ω n1 M.h1 M.dh1
  | 4 => CQ Ω n2 M.y2 M.dy2
  | 5 => CQ Ω n2 M.z2 M.dz2
  | 6 => CQ Ω n2 M.h2 M.dh2
  | 7 => CQ Ω n3 M.y3 M.dy3
  | _ => CQ Ω n3 M.z3 M.dz3

/-- The claims' hypotheses for the whole network, op by op, with the parameterization's scales (the scales the engine
    derives for Adam, `Rules/Examples.lean`): each linear layer's (`LinLayer.Claims`: init rows independent of the
    input and of its changes, GIA; entries of the input and of its changes in L²; fan-in c N^fi; the actions,
    assumed), each bias's (its grown value's and its step's expected mean squares with scale 1), the input's scale 1,
    and the integrability of every tensor's and change's mean square (so no bound holds only because a non-integrable
    function's integral is 0 in Lean). -/
structure Claims (A : Finset String) (r : String → ℝ) : Prop where
  hx : Upper A r (EQ Ω d0 M.X0) one
  hL1 : M.L1.Claims A r M.X0 noChange one one one one one one [one]
  hL2 : M.L2.Claims A r M.h1 M.dh1 (Mlp2.width (-1/2)) (Mlp2.width (-1)) (Mlp2.width (-1)) one (Mlp2.width 1)
    (Mlp2.width (1/2)) [Mlp2.width 1]
  hL3 : M.L3.Claims A r M.h2 M.dh2 (Mlp2.width (-1)) (Mlp2.width (-1)) (Mlp2.width (-1)) one (Mlp2.width 1)
    (Mlp2.width 1) [Mlp2.width 1]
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

end Mlp2Net

theorem EQ_noChange (n : ℝ → ℕ) (c : Fin 4) : EQ Ω n (noChange c) = fun _ => 0 := EQ_zero n

end TensorEngine.Rules
