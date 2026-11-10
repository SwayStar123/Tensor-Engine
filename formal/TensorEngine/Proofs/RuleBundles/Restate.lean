/- The rule-level corollaries restated with the derived bundles (round 4): `attn_plain_adam_bounds` and
   `deep_adam_bounds` (Proofs/RuleCheck/ConcreteAttn.lean, ConcreteDeep.lean) with their `AttendClaims` and
   `ResidualClaims` hypotheses replaced by the REAL attention row (`AttendReal`) and the REAL residual stacks
   (`ResidualReal`) whose quantities they are (`q i = ...`: the graph's tensor quantities are those of the real
   objects; the representative branch's are the layer averages, the values' the key average). Each also states the
   evaluator's run (`EvaluatesTo`) whose values bound the real network.

   Remaining hypotheses, besides the other per-op bundles (unchanged, derived separately by Link3-9 / LinkBundles):
   * attention: the weights a random probability row independent of the values; the values' second moment
     key-independent, cross products at most rho with the common part at most Km N^-eff of the second moment
     (value independence: NOT a worst case); the product bounds p1-p3 of the random mean squares in the change
     (independence or concentration: the gradient-independence assumption, which fails for a trained network);
   * residual: the branches orthogonal to the start and to each other (the forward identity), and per channel the
     depth sum bound `hDsum`: coherent L² (unconditional) for shared / local, orthogonal L (needs
     E⟨ΔB_l, ΔB_l'⟩ = 0) for the prop channel as the engine reads it. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleBundles.Deep
import TensorEngine.Proofs.RuleCheck.ConcreteDeep

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- **`attn_plain_adam_bounds` with the attention bundle derived** (new hypotheses: the real attention row `R` whose
    quantities are tensors 7 (weights), 5 (values) and 8 (output)). Gap: attend's overlap branch
    (`Assumptions.across_overlaps`) has no soundness theorem; the model reads it through `coherentEnd`. -/
theorem attn_plain_adam_bounds_derived (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hembed : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hembed_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hln : NormClaims A r (q 1) (q 2) one one)
    (hW_q : LinearInitClaims A r (q 2) (q 3) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hW_k : LinearInitClaims A r (q 2) (q 4) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hW_v : LinearInitClaims A r (q 2) (q 5) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hscores : ContractClaims A r (q 3) (q 4) (q 6) one one one)
    (hprobs : SoftmaxClaims A r (q 6) (q 7) (Attn.seq 1))
    {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {T d : ℝ → ℕ}
    (R : AttendReal A r (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) Ω T d)
    (h7 : q 7 = R.D.qP) (h5 : q 5 = R.D.qV) (h8 : q 8 = R.D.qZ)
    (hmerge : ReshapeClaims A r (q 8) (q 9))
    (hW_o : LinearInitClaims A r (q 9) (q 10) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hres : AddClaims A r (q 1) (q 10) (q 11))
    (hres_low : ∃ c : ℝ, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → c * (q 1).1 N ≤ (q 11).1 N)
    (hln_f : NormClaims A r (q 11) (q 12) one one)
    (hunembed : LinearInitClaims A r (q 12) (q 13) (Attn.width (-1)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width 1) [Attn.width 1]) :
    EvaluatesTo 1 Attn.ops Attn.vals ∧ ∀ i (hi : i < Attn.vals.length), ChangeR A r (q i) Attn.vals[i] := by
  have hattn : AttendClaims A r (q 7) (q 5) (q 8) (Attn.seq 1) one (Attn.seq 1) := by
    rw [h7, h5, h8]; exact R.claims.coherent hr
  exact ⟨Attn.evaluates, attn_plain_adam_bounds hr q hx hxl hembed hembed_low hln hW_q hW_k hW_v hscores hprobs hattn
    hmerge hW_o hres hres_low hln_f hunembed⟩

/-- **`deep_adam_bounds` with the attention and both residual bundles derived** (new hypotheses: the real attention
    row, and the two real residual stacks, the attention sublayers' (tensors 2, 13, 14) and the MLP sublayers'
    (14, 18, 19), over L = c_L N^depth blocks with the branch multiplier depth^-1 and the engine's depth sums). -/
theorem deep_adam_bounds_derived (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hembed : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hembed_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hstream : StreamClaims A r (q 1) (q 2))
    (hln_attn : NormClaims A r (q 2) (q 3) one one) (hln_attn_low : NormLower A r (q 3) one)
    (hW_q : LinearInitClaims A r (q 3) (q 4) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hW_q_low : LinearInitLower A r (q 3) (q 4) (Deep.width (-1/2)) one (Deep.width 1))
    (hW_k : LinearInitClaims A r (q 3) (q 5) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hW_k_low : LinearInitLower A r (q 3) (q 5) (Deep.width (-1/2)) one (Deep.width 1))
    (hW_v : LinearInitClaims A r (q 3) (q 6) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hq_norm : NormClaims A r (q 4) (q 7) one one) (hk_norm : NormClaims A r (q 5) (q 8) one one)
    (hscores : ContractClaims A r (q 7) (q 8) (q 9) one one one)
    (hprobs : SoftmaxClaims A r (q 9) (q 10) one)
    {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {T d : ℝ → ℕ}
    (R : AttendReal A r one one one Ω T d)
    (h10 : q 10 = R.D.qP) (h6 : q 6 = R.D.qV) (h11 : q 11 = R.D.qZ)
    (hmerge : ReshapeClaims A r (q 11) (q 12))
    (hW_o : LinearInitClaims A r (q 12) (q 13) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    {n1 Lb1 n2 Lb2 : ℝ → ℕ}
    (R1 : ResidualReal A r (Deep.depth (-1)) (Deep.depth 1) Deep.ods Ω n1 Lb1)
    (h2 : q 2 = R1.D.qx) (h13 : q 13 = R1.D.qb) (h14 : q 14 = R1.D.qz)
    (hln_mlp : NormClaims A r (q 14) (q 15) one one)
    (hW_up : LinearInitClaims A r (q 15) (q 16) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hact : ReluClaims A r (q 16) (q 17))
    (hW_down : LinearInitClaims A r (q 17) (q 18) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (R2 : ResidualReal A r (Deep.depth (-1)) (Deep.depth 1) Deep.ods Ω n2 Lb2)
    (h14' : q 14 = R2.D.qx) (h18 : q 18 = R2.D.qb) (h19 : q 19 = R2.D.qz)
    (hln_f : NormClaims A r (q 19) (q 20) one one)
    (hunembed : LinearInitClaims A r (q 20) (q 21) (Deep.width (-1)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width 1) [Deep.width 1]) :
    EvaluatesTo 1 Deep.ops Deep.vals ∧ ∀ i (hi : i < Deep.vals.length), ChangeR A r (q i) Deep.vals[i] := by
  have hattn : AttendClaims A r (q 10) (q 6) (q 11) one one one := by
    rw [h10, h6, h11]; exact R.claims
  have hres_attn : ResidualClaims A r (q 2) (q 13) (q 14) (Deep.depth (-1)) (Deep.depth 1) Deep.ods := by
    rw [h2, h13, h14]; exact R1.claims
  have hres_mlp : ResidualClaims A r (q 14) (q 18) (q 19) (Deep.depth (-1)) (Deep.depth 1) Deep.ods := by
    rw [h14', h18, h19]; exact R2.claims
  exact ⟨Deep.evaluates, deep_adam_bounds hr q hx hxl hembed hembed_low hstream hln_attn hln_attn_low hW_q hW_q_low
    hW_k hW_k_low hW_v hq_norm hk_norm hscores hprobs hattn hmerge hW_o hres_attn hln_mlp hW_up hact hW_down hres_mlp
    hln_f hunembed⟩

/-- **`deep_adam_bounds` with the engine's depth readings discharged**: the residual sums need no depth-sum hypothesis
    for the coherent channels (shared, local: L², any blocks), and ONE orthogonality hypothesis each for the
    propagated change (prop channel: E cross(ΔB_l, ΔB_l') = 0, l ≠ l'; the engine's L reading). -/
theorem deep_adam_bounds_derived_orth (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hembed : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hembed_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hstream : StreamClaims A r (q 1) (q 2))
    (hln_attn : NormClaims A r (q 2) (q 3) one one) (hln_attn_low : NormLower A r (q 3) one)
    (hW_q : LinearInitClaims A r (q 3) (q 4) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hW_q_low : LinearInitLower A r (q 3) (q 4) (Deep.width (-1/2)) one (Deep.width 1))
    (hW_k : LinearInitClaims A r (q 3) (q 5) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hW_k_low : LinearInitLower A r (q 3) (q 5) (Deep.width (-1/2)) one (Deep.width 1))
    (hW_v : LinearInitClaims A r (q 3) (q 6) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hq_norm : NormClaims A r (q 4) (q 7) one one) (hk_norm : NormClaims A r (q 5) (q 8) one one)
    (hscores : ContractClaims A r (q 7) (q 8) (q 9) one one one)
    (hprobs : SoftmaxClaims A r (q 9) (q 10) one)
    {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {T d : ℝ → ℕ}
    (R : AttendReal A r one one one Ω T d)
    (h10 : q 10 = R.D.qP) (h6 : q 6 = R.D.qV) (h11 : q 11 = R.D.qZ)
    (hmerge : ReshapeClaims A r (q 11) (q 12))
    (hW_o : LinearInitClaims A r (q 12) (q 13) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    {n1 Lb1 n2 Lb2 : ℝ → ℕ}
    (R1 : ResidualBase A r (Deep.depth (-1)) (Deep.depth 1) Ω n1 Lb1)
    (hp1 : ∀ N l l', l ≠ l' → ∫ ω, cross (fun i => R1.D.DB 2 N l ω i) (fun i => R1.D.DB 2 N l' ω i) = 0)
    (h2 : q 2 = R1.D.qx) (h13 : q 13 = R1.D.qb) (h14 : q 14 = R1.D.qz)
    (hln_mlp : NormClaims A r (q 14) (q 15) one one)
    (hW_up : LinearInitClaims A r (q 15) (q 16) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hact : ReluClaims A r (q 16) (q 17))
    (hW_down : LinearInitClaims A r (q 17) (q 18) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (R2 : ResidualBase A r (Deep.depth (-1)) (Deep.depth 1) Ω n2 Lb2)
    (hp2 : ∀ N l l', l ≠ l' → ∫ ω, cross (fun i => R2.D.DB 2 N l ω i) (fun i => R2.D.DB 2 N l' ω i) = 0)
    (h14' : q 14 = R2.D.qx) (h18 : q 18 = R2.D.qb) (h19 : q 19 = R2.D.qz)
    (hln_f : NormClaims A r (q 19) (q 20) one one)
    (hunembed : LinearInitClaims A r (q 20) (q 21) (Deep.width (-1)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width 1) [Deep.width 1]) :
    EvaluatesTo 1 Deep.ops Deep.vals ∧ ∀ i (hi : i < Deep.vals.length), ChangeR A r (q i) Deep.vals[i] :=
  deep_adam_bounds_derived hr q hx hxl hembed hembed_low hstream hln_attn hln_attn_low hW_q hW_q_low hW_k hW_k_low
    hW_v hq_norm hk_norm hscores hprobs R h10 h6 h11 hmerge hW_o (R1.toDeep hp1) h2 h13 h14 hln_mlp hW_up hact
    hW_down (R2.toDeep hp2) h14' h18 h19 hln_f hunembed

end TensorEngine.Rules.Bundles
