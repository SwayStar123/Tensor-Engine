/- Training-history lemmas for the 2-hidden-layer ReLU MLP (`Mlp2Net`): given the generic history hypotheses of
   History.lean on each of the three layers (bounded measurable steps and grown parts, init matrices bounded on the
   event E), measurable base pre-activations, L² base activations and L² bias steps, EVERY change tensor's entries, in
   every channel, are in L² (`Mlp2Chg`): the integrability fields of `Mlp2TBase` for a nonzero history. The chain
   follows the network (linear change, bias change, ReLU change, ...); the changes that feed the next layer vanish off E
   by `Mlp2Vanish`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.History
import TensorEngine.Proofs.TrainedRules.Mlp2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.History

open TensorEngine.Rules

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- Every entry of every channel's change tensor of the network is in L². -/
structure Mlp2Chg (M : Mlp2Net Ω d0 n1 n2 n3) : Prop where
  dy1 : ∀ c N i, MemLp (fun ω => M.dy1 c N ω i) 2
  dz1 : ∀ c N i, MemLp (fun ω => M.dz1 c N ω i) 2
  dh1 : ∀ c N i, MemLp (fun ω => M.dh1 c N ω i) 2
  dy2 : ∀ c N i, MemLp (fun ω => M.dy2 c N ω i) 2
  dz2 : ∀ c N i, MemLp (fun ω => M.dz2 c N ω i) 2
  dh2 : ∀ c N i, MemLp (fun ω => M.dh2 c N ω i) 2
  dy3 : ∀ c N i, MemLp (fun ω => M.dy3 c N ω i) 2
  dz3 : ∀ c N i, MemLp (fun ω => M.dz3 c N ω i) 2

/-- **A network with bounded-entry measurable steps has L² changes in every channel.** Hypotheses: the history
    hypotheses of the three layers on E; the trained quantities of layers 1, 2 and the bias steps 1, 2 vanish off E
    (`Mlp2Vanish`); the input, `h1`, `h2` have L² entries; the pre-activations `z1`, `z2` have measurable entries; the
    bias steps have L² entries. -/
theorem mlp2Chg_of_history (M : Mlp2Net Ω d0 n1 n2 n3) {E : ∀ N, Set (Ω N)} (hL1 : HistLayer M.L1 E)
    (hL2 : HistLayer M.L2 E) (hL3 : HistLayer M.L3 E) (hvan : ∀ N ω, ω ∉ E N → Mlp2Vanish M N ω)
    (hX0 : ∀ N j, MemLp (fun ω => M.X0 N ω j) 2) (hh1 : ∀ N j, MemLp (fun ω => M.h1 N ω j) 2)
    (hh2 : ∀ N j, MemLp (fun ω => M.h2 N ω j) 2) (hz1 : ∀ N i, AEStronglyMeasurable (fun ω => M.z1 N ω i) volume)
    (hz2 : ∀ N i, AEStronglyMeasurable (fun ω => M.z2 N ω i) volume)
    (hB1 : ∀ N i, MemLp (fun ω => M.ΔB1 N ω i) 2) (hB2 : ∀ N i, MemLp (fun ω => M.ΔB2 N ω i) 2)
    (hB3 : ∀ N i, MemLp (fun ω => M.ΔB3 N ω i) 2) : Mlp2Chg M := by
  have hnc : ∀ c N j, MemLp (fun ω => (noChange : Fin 4 → ∀ N, Ω N → Fin (d0 N) → ℝ) c N ω j) 2 :=
    fun c N j => MemLp.zero
  have hnz : ∀ c N ω, ω ∉ E N → (noChange : Fin 4 → ∀ N, Ω N → Fin (d0 N) → ℝ) c N ω = 0 := fun _ _ _ _ => rfl
  have a1 : ∀ c N i, MemLp (fun ω => M.dy1 c N ω i) 2 := fun c N i =>
    memLp_chg hL1 M.X0 noChange hX0 hnc hnz c N i
  have a2 : ∀ c N i, MemLp (fun ω => M.dz1 c N ω i) 2 := fun c N i =>
    memLp_biasChg M.y1 M.B1 M.ΔB1 M.dy1 a1 hB1 c N i
  have a3 : ∀ c N i, MemLp (fun ω => M.dh1 c N ω i) 2 := fun c N i => memLp_reluChg M.z1 M.dz1 hz1 a2 c N i
  have z3 : ∀ c N ω, ω ∉ E N → M.dh1 c N ω = 0 := fun c N ω hω => mlp2_dh1_zero M (hvan N ω hω) c
  have a4 : ∀ c N i, MemLp (fun ω => M.dy2 c N ω i) 2 := fun c N i =>
    memLp_chg hL2 M.h1 M.dh1 hh1 a3 z3 c N i
  have a5 : ∀ c N i, MemLp (fun ω => M.dz2 c N ω i) 2 := fun c N i =>
    memLp_biasChg M.y2 M.B2 M.ΔB2 M.dy2 a4 hB2 c N i
  have a6 : ∀ c N i, MemLp (fun ω => M.dh2 c N ω i) 2 := fun c N i => memLp_reluChg M.z2 M.dz2 hz2 a5 c N i
  have z6 : ∀ c N ω, ω ∉ E N → M.dh2 c N ω = 0 := fun c N ω hω => mlp2_dh2_zero M (hvan N ω hω) c
  have a7 : ∀ c N i, MemLp (fun ω => M.dy3 c N ω i) 2 := fun c N i =>
    memLp_chg hL3 M.h2 M.dh2 hh2 a6 z6 c N i
  have a8 : ∀ c N i, MemLp (fun ω => M.dz3 c N ω i) 2 := fun c N i =>
    memLp_biasChg M.y3 M.B3 M.ΔB3 M.dy3 a7 hB3 c N i
  exact ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩

end TensorEngine.Rules.Trained.History
