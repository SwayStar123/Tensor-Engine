/- The 2-hidden-layer ReLU MLP corollary with its per-op claim bundles discharged by the links, except the update's
   and the grown part's actions (`LinLayer.Claims.actions`, assumed). The quantities are those of random tensors on a
   probability space Ω N for each N (their expected mean squares), at a hybrid base point (the model's convention):
   each linear layer at its init weights W0, each zero-initialised bias at its grown value B (any vector with the
   grown scale), the activations of that network, and the changes per channel at that point. What remains as
   hypotheses are the proven claims' own hypotheses (the init rows independent of their inputs and of the inputs'
   changes, orthogonal entries, the scales of the parameters), the actions, and integrability. The independence of
   the init rows from the changes is the gradient-independence assumption (Yang's GIA): it does not hold for a
   network actually trained by backpropagation (an earlier layer's step depends on the later init weights through
   the backward pass), so this is the corollary under GIA, not for an actual trained network. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.ConcreteModel
import TensorEngine.Proofs.RuleCheck.LinkMlp2Basic
import TensorEngine.Proofs.RuleCheck.LinkNode

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

namespace Mlp2Net

variable {d0 n1 n2 n3 : ℝ → ℕ} (M : Mlp2Net Ω d0 n1 n2 n3)

/-! The tensors in the order of `Mlp2.ops` (tensor i + 1 is op i's output) and their changes. -/

end Mlp2Net

/-- **The engine's derived scales bound the 2-hidden-layer ReLU MLP with Adam under gradient independence**, the
    per-op claims discharged by the proven claim identities except the update's and the grown part's actions (assumed):
    given the network's claims' hypotheses (`Mlp2Net.Claims`: independence of each init row from its input and from the
    input's changes (GIA, false for a network trained by backpropagation), orthogonal entries, the scales, the actions,
    integrability), every tensor's expected mean square at the base point (linear layers at their init weights,
    biases at their grown value) and its change per channel are at most a constant times width^(2e) for the exponent e
    the engine derives (`Mlp2.vals`). -/
theorem mlp2_relu_adam_bounds_real (hr : ∀ a, 0 ≤ r a) {d0 n1 n2 n3 : ℝ → ℕ} (M : Mlp2Net Ω d0 n1 n2 n3)
    (hM : M.Claims A r) : ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (M.q i) Mlp2.vals[i] := by
  obtain ⟨iB1, iB2, iB3, iΔ1, iΔ2, iΔ3⟩ := hM.iB
  obtain ⟨iy1, iz1, iy2, iz2, iy3⟩ := hM.iY
  obtain ⟨idy1, idz1, idy2, idz2, idy3⟩ := hM.iD
  have i0 : ∀ c, MsInt Ω d0 (noChange c) := fun c N => by simp [noChange, Ops.meanSquare_eq]
  refine mlp2_relu_adam_sound hr M.q Mlp2.vals [] 1 Mlp2.evaluate_eq ⟨hM.hx, ?_, ?_, ?_, ?_⟩ fun j hj => ?_
  · intro N _; show EQ Ω d0 (noChange 0) N = 0; rw [EQ_noChange]
  · intro N _; show EQ Ω d0 (noChange 1) N = 0; rw [EQ_noChange]
  · intro N _; show EQ Ω d0 (noChange 2) N = 0; rw [EQ_noChange]
  · intro N _; show EQ Ω d0 (noChange 3) N = 0; rw [EQ_noChange]
  have hlen : Mlp2.ops.length = 8 := rfl
  rw [hlen] at hj
  match j, hj with
  | 0, _ =>
    exact nodeHyp_linear_real (op := (Mlp2.ops[0]'(by decide)).op) (ctx := (Mlp2.ops[0]'(by decide)).ctx)
      rfl rfl rfl rfl rfl
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
        · rfl)
      (propagationGain_all (by decide +kernel) (by decide +kernel)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) (by decide +kernel) hr M.L1 M.X0
      noChange hM.hL1 rfl
  | 1, _ =>
    exact nodeHyp_biasZero_real (op := (Mlp2.ops[1]'(by decide)).op) (ctx := (Mlp2.ops[1]'(by decide)).ctx) rfl
      M.y1 M.B1 M.ΔB1 M.dy1 iy1 iB1 iΔ1 idy1 hM.hB1 hM.hΔB1
  | 2, _ =>
    exact nodeHyp_relu_real (op := (Mlp2.ops[2]'(by decide)).op) (p := none) (ctx := (Mlp2.ops[2]'(by decide)).ctx)
      rfl rfl M.z1 M.dz1 iz1 idz1
  | 3, _ =>
    exact nodeHyp_linear_real (op := (Mlp2.ops[3]'(by decide)).op) (ctx := (Mlp2.ops[3]'(by decide)).ctx)
      rfl rfl rfl rfl rfl
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
        · rfl)
      (propagationGain_all (by decide +kernel) (by decide +kernel)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) (by decide +kernel) hr M.L2 M.h1
      M.dh1 hM.hL2 rfl
  | 4, _ =>
    exact nodeHyp_biasZero_real (op := (Mlp2.ops[4]'(by decide)).op) (ctx := (Mlp2.ops[4]'(by decide)).ctx) rfl
      M.y2 M.B2 M.ΔB2 M.dy2 iy2 iB2 iΔ2 idy2 hM.hB2 hM.hΔB2
  | 5, _ =>
    exact nodeHyp_relu_real (op := (Mlp2.ops[5]'(by decide)).op) (p := none) (ctx := (Mlp2.ops[5]'(by decide)).ctx)
      rfl rfl M.z2 M.dz2 iz2 idz2
  | 6, _ =>
    exact nodeHyp_linear_real (op := (Mlp2.ops[6]'(by decide)).op) (ctx := (Mlp2.ops[6]'(by decide)).ctx)
      rfl rfl rfl rfl rfl
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
        · rfl)
      (propagationGain_all (by decide +kernel) (by decide +kernel)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) (by decide +kernel) hr M.L3 M.h2
      M.dh2 hM.hL3 rfl
  | 7, _ =>
    exact nodeHyp_biasZero_real (op := (Mlp2.ops[7]'(by decide)).op) (ctx := (Mlp2.ops[7]'(by decide)).ctx) rfl
      M.y3 M.B3 M.ΔB3 M.dy3 iy3 iB3 iΔ3 idy3 hM.hB3 hM.hΔB3
  | n + 8, h => exact absurd h (by omega)

end TensorEngine.Rules
