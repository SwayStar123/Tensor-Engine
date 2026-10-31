/- The engine's soundness statement, as propositions (no proofs here). The pointwise reading ("derive returns exactly
   the exponents under which every tensor is Θ(1) and every update moves its output Θ(1)") is false: stability is
   O(1), and stable maximal points off the engine's point exist (e.g. σ_in < 0 under Adam). What holds is
   lexicographic: the engine's point is the lexicographic maximum, in its order, of the executed feasible set. -/
import Mathlib.Analysis.Calculus.ContDiff.Defs
import TensorEngine.Soundness.Defs

open MeasureTheory

noncomputable section

namespace TensorEngine.Soundness

/-- A graph class's executed semantics and the engine's point. A schema: it constrains nothing by itself (an executed
    semantics for every graph the engine accepts is not defined here); `mlp` is the instance with content. -/
structure Problem (ι : Type*) where
  /-- The engine's maximisation order (`solve._objective_order`). -/
  order : List ι
  /-- The executed feasible set: stability and the stated desiderata, on the executed network. -/
  sem : Set (ι → ℝ)
  /-- The executed maximal-update predicate (`Setup.Maximal`: every weight's local action is Θ_P(1)). -/
  maximal : (ι → ℝ) → Prop
  /-- The engine's point (certified the lexicographic maximum of its own LP: `Solver.Uniqueness.Sound`). -/
  xstar : ι → ℝ

/-- The end goal's shape: x* is executed-maximal and the lexicographic maximum of the executed feasible set in the engine's
    order (so it is feasible, and every feasible point raising the first coordinate where it differs is rejected). No
    order-independence is claimed: the order is part of the statement (the gauge-orbit clauses of
    `Solver.Uniqueness.Sound` have no executed counterpart here). -/
def EndGoal {ι : Type*} (G : Problem ι) : Prop := G.maximal G.xstar ∧ LexMax G.sem G.order G.xstar

/-! ### Stage 1: the depth-k MLP, one step -/

/-- The engine's order on `model_zoo.models.mlp(k, act, biases=False)`: per weight in graph order, σ then μ. -/
def order (k : ℕ) : List (Coord k) := (List.finRange (k + 1)).flatMap fun l => [(l, .sigma), (l, .mu)]

/-- The engine's point (`derive_for(mlp(k, act, biases=False), SGD or ADAM)`, the same for both): W_in (0, 0), the
    hidden weights (-1/2, -1), W_out (-1, -1). Over ℚ so that `tests/test_claims_soundness.py` can print it. -/
def xstarQ (k : ℕ) : Coord k → ℚ
  | (l, .sigma) => if l = 0 then 0 else if l = Fin.last k then -1 else -1 / 2
  | (l, .mu) => if l = 0 then 0 else -1

def xstar (k : ℕ) (c : Coord k) : ℝ := xstarQ k c

/-- The engine's gradient entry exponent at x* (`ParamResult.grad`, equal to `grad_peak` = max(grad, grad_init) here):
    -1, and 0 for W_out. SGD's lr reads `grad_peak` (μ - grad_peak), Adam's ε reads `grad`. -/
def gradExpQ (k : ℕ) (l : Fin (k + 1)) : ℚ := if l = Fin.last k then 0 else -1

def gradExp (k : ℕ) (l : Fin (k + 1)) : ℝ := gradExpQ k l

/-- The MLP instance at one setup. -/
def mlp {k d : ℕ} (S : Setup k d) : Problem (Coord k) := ⟨order k, S.SemS, S.Maximal, xstar k⟩

/-- Hypotheses of Stage 1. Non-vacuous: φ = tanh, arctan or id, ℓ = squared loss with a target ≠ 0 or logistic loss,
    any input ≠ 0, any positive constants (`hyp_arctan` is the proved instance). -/
structure Hyp {k d : ℕ} (S : Setup k d) : Prop where
  depth : 1 ≤ k
  input : S.x ≠ 0
  mono : StrictMono S.φ
  /-- With `mono`, every layer's activation keeps a positive correlation with its update, so the readout's coherent
      term (what pins σ_out = -1) has one sign at every constant. The engine states no such condition: for monotone
      non-odd φ it can vanish at one constant (φ = 1 + logsigmoid, k = 2; findings 2026-10-31 'The readout's
      coherent term can vanish for a monotone non-odd activation'). -/
  odd : Function.Odd S.φ
  smooth : ContDiff ℝ 1 S.φ
  /-- φ' vanishes only on a null set: otherwise a fat Cantor zero set of φ' near 0 lets a tiny hidden init kill every
      gradient below it, and a larger input step is then stable. -/
  derivNull : volume {y | deriv S.φ y = 0} = 0
  lip : ∃ L, LipschitzWith L S.φ
  lipDeriv : ∃ L, LipschitzWith L (deriv S.φ)
  loss : ContDiff ℝ 1 S.ℓ
  /-- The output is O(n^-1/2) at x*: its loss derivative is Θ(1). -/
  loss0 : deriv S.ℓ 0 ≠ 0
  /-- The output has a density at every p: the step is nonzero almost surely. -/
  lossNull : volume {y | deriv S.ℓ y = 0} = 0
  consts : ∀ i, 0 < S.c i
  eps : 0 < S.ε₀

/-- Stage 1: for every depth k ≥ 1, input, activation, loss, optimizer (normalised SGD, Adam's first step) and constants meeting
    `Hyp`: the end goal; x* is already the lexicographic maximum of the stability set alone (the desiderata are not
    active in this class, so this does not test their encoding); and the gradient's RMS at x* is Θ_P(n^gradExp), the
    exponent the shipped lr and ε read. Open: the shipped deterministic lr and ε give x*'s step with a random
    constant (lr) and a random ε₀ tending to deterministic ones, so transferring the lexicographic claim to them needs
    these bounds uniformly over compact sets of constants. -/
def Stage1 : Prop :=
  ∀ (k d : ℕ) (S : Setup k d), Hyp S →
    EndGoal (mlp S) ∧ LexMax {p | S.Stable p} (order k) (xstar k) ∧
      ∀ l, ThetaP (law k d) (S.gradRms (xstar k) l) (gradExp k l)

-- Stage 2 (T steps, T fixed): probes at every step t ≤ T, Adam's moments with fixed β's; the same x*.
-- Stage 3 (residual depth α): a second ray L → ∞ (joint in n, L), residual branches scaled L^-α; x* gains the
-- engine's L-exponents (block multipliers, lr, ε) and the order puts the stream's change before each block.

end TensorEngine.Soundness
