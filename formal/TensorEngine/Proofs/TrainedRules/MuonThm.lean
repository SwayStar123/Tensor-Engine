/- The trained 2-hidden-layer ReLU MLP with Muon: the engine's exponents (`Mlp2.vals`, the same as Adam's) bound every
   tensor and change on the operator-norm event, for any training history, with the update's actions derived from the
   executed Muon step. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.ConcreteMuon
import TensorEngine.Proofs.RuleCheck.LinkNode
import TensorEngine.Proofs.TrainedRules.Mlp2ThmBasic
import TensorEngine.Proofs.TrainedRules.MuonMlp
import TensorEngine.Proofs.TrainedRules.MuonThmBasic
import TensorEngine.Proofs.TrainedRules.NodeModelClaims

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- **The trained MLP with Muon: no gradient independence, no assumed actions** (plain Muon, `MlpMuon.ops`). -/
theorem mlp2_relu_muon_trained (hr : ∀ a, 0 ≤ r a) {E : ∀ N, Set (Ω N)} (M : Mlp2Net Ω d0 n1 n2 n3)
    (hop : Mlp2Hop M E) (hM : Mlp2TBase M A r) (hvan : ∀ N, ∀ ω, ω ∉ E N → Mlp2Vanish M N ω)
    (hMu : Mlp2Muon M A r) : ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (M.q i) Mlp2.vals[i] := by
  obtain ⟨hg0, hgH, hg6, hp0, hpH, hp6⟩ := MlpMuon.side
  have hDz0 : ∀ c N ω, ω ∉ E N → (noChange : Fin 4 → ∀ N, Ω N → Fin (d0 N) → ℝ) c N ω = 0 := fun _ _ _ _ => rfl
  have hDz1 : ∀ c N ω, ω ∉ E N → M.dh1 c N ω = 0 := fun c N ω hω => mlp2_dh1_zero M (hvan N ω hω) c
  have hDz2 : ∀ c N ω, ω ∉ E N → M.dh2 c N ω = 0 := fun c N ω hω => mlp2_dh2_zero M (hvan N ω hω) c
  have hi0 : ∀ c, MsInt Ω d0 (noChange c) := fun c N => by simp [noChange, Ops.meanSquare_eq]
  obtain ⟨iB1, iB2, iB3, iΔ1, iΔ2, iΔ3⟩ := hM.iB
  obtain ⟨iy1, iz1, iy2, iz2, iy3⟩ := hM.iY
  obtain ⟨idy1, idz1, idy2, idz2, idy3⟩ := hM.iD
  refine (evaluate_sound hr M.q (MlpMuon.net none (Ex.width (-1/2))) 1 Mlp2.vals [] 1 MlpMuon.evaluate_eq
    (fun i hi => ?_) fun j hj => ?_).1
  · have hi0' : i = 0 := by omega
    subst hi0'
    refine ⟨hM.hx, ?_, ?_, ?_, ?_⟩
    · intro N _; show EQ Ω d0 (noChange 0) N = 0; rw [EQ_noChange]
    · intro N _; show EQ Ω d0 (noChange 1) N = 0; rw [EQ_noChange]
    · intro N _; show EQ Ω d0 (noChange 2) N = 0; rw [EQ_noChange]
    · intro N _; show EQ Ω d0 (noChange 3) N = 0; rw [EQ_noChange]
  rw [MlpMuon.len] at hj
  match j, hj with
  | 0, _ =>
    exact nodeHyp_linear_trained (op := ((MlpMuon.net none (Ex.width (-1/2)))[0]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net none (Ex.width (-1/2)))[0]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl rfl rfl
      (MlpMuon.rankOf_net none "W_in" (Or.inl rfl) _ rfl rfl)
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) hg0
        · rfl)
      (propagationGain_all (by rfl) (by rfl) hp0)
      (shareOf_all (by rfl) (by rfl)) hr M.L1 M.X0 noChange hop.1 hDz0
      (TBase.toClaims hM.hL1 (actionsHyp_of_muon_layer hr hM.hL1 hg0 hop.1 hDz0 hMu.1)) rfl
  | 1, _ =>
    exact nodeHyp_biasZero_real (op := ((MlpMuon.net none (Ex.width (-1/2)))[1]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net none (Ex.width (-1/2)))[1]'(by rw [MlpMuon.len]; omega)).ctx) rfl
      M.y1 M.B1 M.ΔB1 M.dy1 iy1 iB1 iΔ1 idy1 hM.hB1 hM.hΔB1
  | 2, _ =>
    exact nodeHyp_relu_real (op := ((MlpMuon.net none (Ex.width (-1/2)))[2]'(by rw [MlpMuon.len]; omega)).op)
      (p := none) (ctx := ((MlpMuon.net none (Ex.width (-1/2)))[2]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl
      M.z1 M.dz1 iz1 idz1
  | 3, _ =>
    exact nodeHyp_linear_trained (op := ((MlpMuon.net none (Ex.width (-1/2)))[3]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net none (Ex.width (-1/2)))[3]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl rfl rfl
      (MlpMuon.rankOf_net none "W_h1" (Or.inr (Or.inl rfl)) _ rfl rfl)
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) hgH
        · rfl)
      (propagationGain_all (by rfl) (by rfl) hpH)
      (shareOf_all (by rfl) (by rfl)) hr M.L2 M.h1 M.dh1 hop.2.1 hDz1
      (TBase.toClaims hM.hL2 (actionsHyp_of_muon_layer hr hM.hL2 hgH hop.2.1 hDz1 hMu.2.1)) rfl
  | 4, _ =>
    exact nodeHyp_biasZero_real (op := ((MlpMuon.net none (Ex.width (-1/2)))[4]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net none (Ex.width (-1/2)))[4]'(by rw [MlpMuon.len]; omega)).ctx) rfl
      M.y2 M.B2 M.ΔB2 M.dy2 iy2 iB2 iΔ2 idy2 hM.hB2 hM.hΔB2
  | 5, _ =>
    exact nodeHyp_relu_real (op := ((MlpMuon.net none (Ex.width (-1/2)))[5]'(by rw [MlpMuon.len]; omega)).op)
      (p := none) (ctx := ((MlpMuon.net none (Ex.width (-1/2)))[5]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl
      M.z2 M.dz2 iz2 idz2
  | 6, _ =>
    exact nodeHyp_linear_trained (op := ((MlpMuon.net none (Ex.width (-1/2)))[6]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net none (Ex.width (-1/2)))[6]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl rfl rfl
      (MlpMuon.rankOf_net none "W_out" (Or.inr (Or.inr rfl)) _ rfl rfl)
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) hg6
        · rfl)
      (propagationGain_all (by rfl) (by rfl) hp6)
      (shareOf_all (by rfl) (by rfl)) hr M.L3 M.h2 M.dh2 hop.2.2 hDz2
      (TBase.toClaims hM.hL3 (actionsHyp_of_muon_layer hr hM.hL3 hg6 hop.2.2 hDz2 hMu.2.2)) rfl
  | 7, _ =>
    exact nodeHyp_biasZero_real (op := ((MlpMuon.net none (Ex.width (-1/2)))[7]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net none (Ex.width (-1/2)))[7]'(by rw [MlpMuon.len]; omega)).ctx) rfl
      M.y3 M.B3 M.ΔB3 M.dy3 iy3 iB3 iΔ3 idy3 hM.hB3 hM.hΔB3
  | n + 8, h => exact absurd h (by omega)

end Mlp2

end TensorEngine.Rules.Trained
