/- The trained 2-hidden-layer ReLU MLP trained by Adam: no gradient independence AND no assumed actions. The update
   structure's actions are derived from the executed Adam step (`Actions.actions_of_adam`: entries of the step bounded by
   a constant of the betas for every gradient sequence, so the step and the grown part act with the aligned gain on
   any input and change). What remains hypotheses are the forward claims at the base point, the sizes and scales, the
   integrability, and the shape of the trajectory (the step and grown part are Adam's executed directions of arbitrary
   gradient sequences with learning-rate bounds of the model's scales). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.Headline
import TensorEngine.Proofs.TrainedRules.ActionsTrained

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Base

variable {m nn : ℝ → ℕ}

/-- `TClaims` without its `actions` field, with the changes' entries in L² (so their mean squares are integrable). -/
structure TBase (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (σ k fi fo : Exp) : Prop where
  hm : ∀ N, 0 < m N
  hnn : ∀ N, 0 < nn N
  hn : ThetaSize A r nn fi
  hmN : ThetaSize A r m fo
  hW2 : ∀ N i j, MemLp (L.W0 N i j) 2
  hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2
  hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2
  horth : ∀ N i j j', j ≠ j' → ∫ ω, L.W0 N i j ω * L.W0 N i j' ω = 0
  hsd : ∀ N i j, ∫ ω, (L.W0 N i j ω) ^ 2 = L.sd N ^ 2
  hind : ∀ N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => X N ω j)
  hs : Upper A r (fun N => L.sd N ^ 2) σ
  hk2 : Upper A r (fun N => L.kf N ^ 2) k

theorem TBase.toClaims {L : LinLayer Ω m nn} {X : ∀ N, Ω N → Fin (nn N) → ℝ}
    {DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ} {σ k fi fo μ gr : Exp} {gs : List Exp} {E : ∀ N, Set (Ω N)}
    (hb : TBase L A r X DX σ k fi fo) (ha : ActionsHyp L A r X DX μ gr gs) :
    TClaims L A r E X DX σ μ gr k fi fo gs :=
  ⟨hb.hm, hb.hnn, hb.hn, hb.hmN, hb.hW2, hb.hX2, hb.horth, hb.hsd, hb.hind, hb.hs, hb.hk2,
    fun c => msInt_of_memLp nn (DX c) (hb.hD2 c), ha⟩

/-- A layer's update is Adam's: the step at count t ≥ 1 is ΔW = −η_t adamDir of each entry's gradient sequence (any
    sequence) and the grown part the sum of the earlier steps, with learning rates at most ηm in absolute value,
    ηm^2 of the scales μ and gr; Adam's hyperparameters 0 ≤ β₁, β₁² < β₂ < 1, ε ≥ 0; entries measurable. -/
def AdamLayer (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ) (μ gr : Exp) : Prop :=
  ∃ (b1 b2 ε : ℝ) (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ),
    0 ≤ b1 ∧ b1 ^ 2 < b2 ∧ b2 < 1 ∧ 0 ≤ ε ∧ 1 ≤ t ∧ (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) ∧
    (∀ N ω i j, L.ΔW N ω i j = -(η t N) * Actions.adamDir b1 b2 ε (g N ω i j) t) ∧
    (∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * Actions.adamDir b1 b2 ε (g N ω i j) s) ∧
    (∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume) ∧
    (∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume) ∧
    Upper A r (fun N => ηm N ^ 2) μ ∧ Upper A r (fun N => ηm N ^ 2) gr

/-- **A trained layer's actions from Adam's executed step**, no independence: the field `ActionsHyp` with the
    update gains `[fi]` (the model's gains for the sign structure with one position, and for the aligned one). -/
theorem actionsHyp_of_adam_layer {L : LinLayer Ω m nn} {X : ∀ N, Ω N → Fin (nn N) → ℝ}
    {DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ} {σ k fi fo μ gr : Exp} {E : ∀ N, Set (Ω N)}
    (hb : TBase L A r X DX σ k fi fo)
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * L.sd N ^ 2) (fun i j => L.W0 N i j ω))
    (hDz : ∀ c N ω, ω ∉ E N → DX c N ω = 0) (hAd : AdamLayer L A r μ gr) :
    ActionsHyp L A r X DX μ gr [fi] := by
  obtain ⟨b1, b2, ε, g, t, η, ηm, hb1, hb12, hb2, hε, ht, hη, hΔ, hG, hΔm, hGm, hmu, hgr⟩ := hAd
  exact actionsHyp_of_zeroInit L X DX
    (Actions.actions_of_adam (zeroInit L) X DX hb.hm hb.hnn hb.hX2 hb.hD2 (zeroInit_memLp L)
      (zeroInit_indep L DX) hΔm hGm hb1 hb12 hb2 hε g t ht η ηm hη hΔ hG hmu hgr (upperSum_sq_fanin hb.hn))
    (msInt_init_of_event L E DX hb.hm hb.hnn hb.hD2 hb.hW2 hop hDz)

end Base

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- `Mlp2TClaims` without the three layers' `actions`. -/
structure Mlp2TBase (M : Mlp2Net Ω d0 n1 n2 n3) (A : Finset String) (r : String → ℝ) : Prop where
  hx : Upper A r (EQ Ω d0 M.X0) one
  hL1 : TBase M.L1 A r M.X0 noChange one one one (Mlp2.width 1)
  hL2 : TBase M.L2 A r M.h1 M.dh1 (Mlp2.width (-1/2)) one (Mlp2.width 1) (Mlp2.width 1)
  hL3 : TBase M.L3 A r M.h2 M.dh2 (Mlp2.width (-1)) one (Mlp2.width 1) one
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

/-- All three layers' updates are Adam's, with the engine's scales (step / grown ηm^2: W_in 1, W_h1 width^-1,
    W_out width^-1). -/
def Mlp2Adam (M : Mlp2Net Ω d0 n1 n2 n3) (A : Finset String) (r : String → ℝ) : Prop :=
  AdamLayer M.L1 A r one one ∧ AdamLayer M.L2 A r (Mlp2.width (-1)) (Mlp2.width (-1)) ∧
  AdamLayer M.L3 A r (Mlp2.width (-1)) (Mlp2.width (-1))

/-- **The trained MLP with Adam: no gradient independence, no assumed actions.** The conclusion of
    `mlp2_relu_adam_trained` from `Mlp2TBase`, the operator-norm event, the vanishing off E and that each layer's
    step and grown part are Adam's. -/
theorem mlp2_relu_adam_trained_adam (hr : ∀ a, 0 ≤ r a) {E : ∀ N, Set (Ω N)} (M : Mlp2Net Ω d0 n1 n2 n3)
    (hop : Mlp2Hop M E) (hM : Mlp2TBase M A r) (hvan : ∀ N, ∀ ω, ω ∉ E N → Mlp2Vanish M N ω)
    (hAd : Mlp2Adam M A r) : ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (M.q i) Mlp2.vals[i] := by
  have hDz0 : ∀ c N ω, ω ∉ E N → (noChange : Fin 3 → ∀ N, Ω N → Fin (d0 N) → ℝ) c N ω = 0 := fun _ _ _ _ => rfl
  refine mlp2_relu_adam_trained hr M hop ⟨hM.hx, ?_, ?_, ?_, hvan, hM.hB1, hM.hB2, hM.hB3, hM.hΔB1, hM.hΔB2,
    hM.hΔB3, hM.iB, hM.iY, hM.iD, hM.iRest⟩
  · exact TBase.toClaims hM.hL1
      (actionsHyp_of_adam_layer hM.hL1 hop.1 hDz0 hAd.1)
  · exact TBase.toClaims hM.hL2
      (actionsHyp_of_adam_layer hM.hL2 hop.2.1 (fun c N ω hω => mlp2_dh1_zero M (hvan N ω hω) c) hAd.2.1)
  · exact TBase.toClaims hM.hL3
      (actionsHyp_of_adam_layer hM.hL3 hop.2.2 (fun c N ω hω => mlp2_dh2_zero M (hvan N ω hω) c) hAd.2.2)

end Mlp2

end TensorEngine.Rules.Trained
