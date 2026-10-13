/- The trained 2-hidden-layer ReLU MLP + Adam: the engine's exponents bound every tensor's quantity and each channel's
   change on the operator-norm event, without gradient independence (`rule_model_mlp2_trained`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Mlp2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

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

/-- **The engine's derived scales bound the TRAINED 2-hidden-layer ReLU MLP with Adam** (no gradient independence):
    for every network M of the shape (layers, biases, steps, grown parts: any random tensors) satisfying
    `Mlp2TClaims` on an event E, every tensor's expected mean square at the base point and each channel's change
    (zero off E) is at most a constant times width^(2e) for the exponent e the engine derives (`Mlp2.vals`). -/
theorem mlp2_relu_adam_trained (hr : ∀ a, 0 ≤ r a) {E : ∀ N, Set (Ω N)} (M : Mlp2Net Ω d0 n1 n2 n3)
    (hop : Mlp2Hop M E) (hM : Mlp2TClaims M A r E) : ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (M.q i) Mlp2.vals[i] := by
  obtain ⟨iB1, iB2, iB3, iΔ1, iΔ2, iΔ3⟩ := hM.iB
  obtain ⟨iy1, iz1, iy2, iz2, iy3⟩ := hM.iY
  obtain ⟨idy1, idz1, idy2, idz2, idy3⟩ := hM.iD
  have i0 : ∀ c, MsInt Ω d0 (noChange c) := fun c N => by simp [noChange, Ops.meanSquare_eq]
  refine mlp2_relu_adam_sound hr M.q Mlp2.vals [] 1 Mlp2.evaluate_eq ⟨hM.hx, ?_, ?_, ?_⟩ fun j hj => ?_
  · intro N _; show EQ Ω d0 (noChange 0) N = 0; rw [EQ_noChange]
  · intro N _; show EQ Ω d0 (noChange 1) N = 0; rw [EQ_noChange]
  · intro N _; show EQ Ω d0 (noChange 2) N = 0; rw [EQ_noChange]
  have hlen : Mlp2.ops.length = 8 := rfl
  rw [hlen] at hj
  match j, hj with
  | 0, _ =>
    exact nodeHyp_linear_trained (op := (Mlp2.ops[0]'(by decide)).op) (ctx := (Mlp2.ops[0]'(by decide)).ctx)
      (pg := Exp.one) rfl rfl rfl rfl rfl (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
      (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) (by decide +kernel)
      hr M.L1 M.X0 noChange hop.1 (fun c N ω _ => rfl) hM.hL1
  | 1, _ =>
    exact nodeHyp_biasZero_real (op := (Mlp2.ops[1]'(by decide)).op) (ctx := (Mlp2.ops[1]'(by decide)).ctx) rfl
      M.y1 M.B1 M.ΔB1 M.dy1 iy1 iB1 iΔ1 idy1 hM.hB1 hM.hΔB1
  | 2, _ =>
    exact nodeHyp_relu_real (op := (Mlp2.ops[2]'(by decide)).op) (p := none) (ctx := (Mlp2.ops[2]'(by decide)).ctx)
      rfl rfl M.z1 M.dz1 iz1 idz1
  | 3, _ =>
    exact nodeHyp_linear_trained (op := (Mlp2.ops[3]'(by decide)).op) (ctx := (Mlp2.ops[3]'(by decide)).ctx)
      (pg := Mlp2.width (1/2)) rfl rfl rfl rfl rfl
      (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
      (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) (by decide +kernel)
      hr M.L2 M.h1 M.dh1 hop.2.1 (fun c N ω hω => mlp2_dh1_zero M (hM.hvan N ω hω) c) hM.hL2
  | 4, _ =>
    exact nodeHyp_biasZero_real (op := (Mlp2.ops[4]'(by decide)).op) (ctx := (Mlp2.ops[4]'(by decide)).ctx) rfl
      M.y2 M.B2 M.ΔB2 M.dy2 iy2 iB2 iΔ2 idy2 hM.hB2 hM.hΔB2
  | 5, _ =>
    exact nodeHyp_relu_real (op := (Mlp2.ops[5]'(by decide)).op) (p := none) (ctx := (Mlp2.ops[5]'(by decide)).ctx)
      rfl rfl M.z2 M.dz2 iz2 idz2
  | 6, _ =>
    exact nodeHyp_linear_trained (op := (Mlp2.ops[6]'(by decide)).op) (ctx := (Mlp2.ops[6]'(by decide)).ctx)
      (pg := Mlp2.width 1) rfl rfl rfl rfl rfl
      (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
      (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) (by decide +kernel)
      hr M.L3 M.h2 M.dh2 hop.2.2 (fun c N ω hω => mlp2_dh2_zero M (hM.hvan N ω hω) c) hM.hL3
  | 7, _ =>
    exact nodeHyp_biasZero_real (op := (Mlp2.ops[7]'(by decide)).op) (ctx := (Mlp2.ops[7]'(by decide)).ctx) rfl
      M.y3 M.B3 M.ΔB3 M.dy3 iy3 iB3 iΔ3 idy3 hM.hB3 hM.hΔB3
  | n + 8, h => exact absurd h (by omega)

end Mlp2

end TensorEngine.Rules.Trained
