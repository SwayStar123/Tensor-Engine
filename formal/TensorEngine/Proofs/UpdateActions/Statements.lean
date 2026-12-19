/- The statements of the area's claims about a linear layer, as named Props (`tensor_engine/claims/update_actions.py`
   states them in words and refers to these by name), each proved from the lemmas of this directory. `LayerCtx` is the
   layer's typing context shared by every statement: sizes positive, the input's and the changes' entries in L²,
   the init rows independent of the changes (only for the integrability of the init part's action), measurable
   step and grown-part entries. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.UpdateActions.AdamClaims
import TensorEngine.Proofs.UpdateActions.AdamSharp
import TensorEngine.Proofs.UpdateActions.EntriesRule
import TensorEngine.Proofs.UpdateActions.Muon
import TensorEngine.Proofs.UpdateActions.Sgd
import TensorEngine.Proofs.UpdateActions.SignCoherence

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp Claims

/-- The layer's typing context (`LinLayer.Claims` without its scales and its `actions`). -/
structure LayerCtx {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] {m nn : ℝ → ℕ} (L : LinLayer Ω m nn)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) : Prop where
  hm : ∀ N, 0 < m N
  hn : ∀ N, 0 < nn N
  hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2
  hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2
  hW2 : ∀ N i j, MemLp (L.W0 N i j) 2
  hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j)
  hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume
  hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume

/-- Adam's executed step and grown part act with the aligned gain (`actions_of_adam`). -/
def AdamActionsStatement : Prop :=
  ∀ {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (A : Finset String) (r : String → ℝ) {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}, LayerCtx L X DX →
    ∀ {b1 b2 ε : ℝ} (hf_optimizer_betas : 0 ≤ b1), b1 ^ 2 < b2 → ∀ (hf_optimizer_betas : b2 < 1) (hf_nonnegative_eps : 0 ≤ ε),
    ∀ (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (t : ℕ) (hd_step_count : 1 ≤ t)
      (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ),
    (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) →
    ∀ (hd_update_step : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * adamDir b1 b2 ε (g N ω i j) t)
      (hd_grown_sum : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * adamDir b1 b2 ε (g N ω i j) s),
    Upper A r (fun N => ηm N ^ 2) μ → Upper A r (fun N => ηm N ^ 2) gr →
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs → ActionsField L A r X DX μ gr gs

theorem adamActionsStatement_holds : AdamActionsStatement := by
  intro Ω _ _ A r m nn L X DX μ gr gs hc b1 b2 ε hb1 hb hb2 hε g t ht η ηm hη hΔ hG hmu hgr hgs
  exact actions_of_adam L X DX hc.hm hc.hn hc.hX2 hc.hD2 hc.hW2 hc.hindD hc.hΔm hc.hGm hb1 hb hb2 hε g t ht η ηm hη hΔ hG
    hmu hgr hgs

/-- Adam's step and grown part with the Cauchy-Schwarz constant (`actions_of_adam_cs`): no relation between β₁ and β₂. -/
def AdamCsActionsStatement : Prop :=
  ∀ {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (A : Finset String) (r : String → ℝ) {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}, LayerCtx L X DX →
    ∀ {b1 b2 ε : ℝ} (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1), 0 < b2 →
    ∀ (hf_optimizer_betas : b2 < 1) (hf_nonnegative_eps : 0 ≤ ε),
    ∀ (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (t : ℕ) (hd_step_count : 1 ≤ t)
      (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ),
    (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) →
    ∀ (hd_update_step : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * adamDir b1 b2 ε (g N ω i j) t)
      (hd_grown_sum : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * adamDir b1 b2 ε (g N ω i j) s),
    Upper A r (fun N => ηm N ^ 2) μ → Upper A r (fun N => ηm N ^ 2) gr →
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs → ActionsField L A r X DX μ gr gs

theorem adamCsActionsStatement_holds : AdamCsActionsStatement := by
  intro Ω _ _ A r m nn L X DX μ gr gs hc b1 b2 ε hb1 hb1' hb2 hb2' hε g t ht η ηm hη hΔ hG hmu hgr hgs
  exact actions_of_adam_cs L X DX hc.hm hc.hn hc.hX2 hc.hD2 hc.hW2 hc.hindD hc.hΔm hc.hGm hb1 hb1' hb2 hb2' hε g t ht
    η ηm hη hΔ hG hmu hgr hgs

/-- Lion's / sign descent's executed step and grown part act with the aligned gain (`actions_of_lion`). -/
def LionActionsStatement : Prop :=
  ∀ {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (A : Finset String) (r : String → ℝ) {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}, LayerCtx L X DX →
    ∀ (b1 b2 : ℝ) (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (t : ℕ) (hd_step_count : 1 ≤ t),
    ∀ (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ),
    (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) →
    ∀ (hd_update_step : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * lionDir b1 b2 (g N ω i j) t)
      (hd_grown_sum : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * lionDir b1 b2 (g N ω i j) s),
    Upper A r (fun N => ηm N ^ 2) μ → Upper A r (fun N => ηm N ^ 2) gr →
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs → ActionsField L A r X DX μ gr gs

theorem lionActionsStatement_holds : LionActionsStatement := by
  intro Ω _ _ A r m nn L X DX μ gr gs hc b1 b2 g t ht η ηm hη hΔ hG hmu hgr hgs
  exact actions_of_lion L X DX hc.hm hc.hn hc.hX2 hc.hD2 hc.hW2 hc.hindD hc.hΔm hc.hGm b1 b2 g t ht η ηm hη hΔ hG
    hmu hgr hgs

/-- Muon's executed step and grown part act with the flat gain (`actions_of_muon`). -/
def MuonActionsStatement : Prop :=
  ∀ {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (A : Finset String) (r : String → ℝ) {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}, LayerCtx L X DX →
    ∀ (ks : ℕ) (eps : ℝ → ℝ) (hf_nonnegative_eps : ∀ N, 0 ≤ eps N)
      (d : ∀ N, Ω N → ℕ → Fin (m N) → Fin (nn N) → ℝ) (t : ℕ) (hd_step_count : 1 ≤ t),
    ∀ (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ), (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) →
    ∀ (hd_update_step : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * Ops.orthogonalise ks (eps N) (d N ω t) i j)
      (hd_grown_sum : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * Ops.orthogonalise ks (eps N) (d N ω s) i j),
    ∀ (rk : ℝ → ℝ), (∀ N : ℝ, 1 ≤ N → 0 < rk N) →
    Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N)) μ →
    Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N)) gr →
    UpperSum A r (fun N => (nn N : ℝ) ^ 2 / rk N) gs → ActionsField L A r X DX μ gr gs

theorem muonActionsStatement_holds : MuonActionsStatement := by
  intro Ω _ _ A r m nn L X DX μ gr gs hc ks eps heps d t ht η ηm hη hΔ hG rk hrk hmu hgr hgs
  exact actions_of_muon L X DX hc.hm hc.hn hc.hX2 hc.hD2 hc.hW2 hc.hindD hc.hΔm hc.hGm ks eps heps d t ht η ηm hη hΔ hG
    rk hrk hmu hgr hgs

/-- SGD with momentum: the aligned gain, given the gradients' scale (`actions_of_sgd`). -/
def SgdActionsStatement : Prop :=
  ∀ {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (A : Finset String) (r : String → ℝ) {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}, LayerCtx L X DX →
    ∀ {b : ℝ}, 0 ≤ b → b ≤ 1 → ∀ (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (γ : ℝ → ℝ), Nonneg γ →
    ∀ (t : ℕ) (hd_step_count : 1 ≤ t), (∀ N ω k, k < t → ∑ i, ∑ j, g N ω i j k ^ 2 ≤ m N * nn N * γ N) →
    ∀ (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ), (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) →
    ∀ (hd_update_step : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * sgdBuf b (g N ω i j) t)
      (hd_grown_sum : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * sgdBuf b (g N ω i j) s),
    Upper A r (fun N => ηm N ^ 2 * γ N) μ → Upper A r (fun N => ηm N ^ 2 * γ N) gr →
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs → ActionsField L A r X DX μ gr gs

theorem sgdActionsStatement_holds : SgdActionsStatement := by
  intro Ω _ _ A r m nn L X DX μ gr gs hc b hb0 hb1 g γ hγ t ht hg η ηm hη hΔ hG hmu hgr hgs
  exact actions_of_sgd L X DX hc.hm hc.hn hc.hX2 hc.hD2 hc.hW2 hc.hindD hc.hΔm hc.hGm hb0 hb1 g γ hγ t ht hg η ηm hη hΔ hG
    hmu hgr hgs

/-- The sign structure's diluted gain n²/P + n from the coherence hypotheses (`actions_of_sign_coherent`). -/
def SignCoherentActionsStatement : Prop :=
  ∀ {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (A : Finset String) (r : String → ℝ) {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}, LayerCtx L X DX →
    ∀ (bμ bG P : ℝ → ℝ), (∀ N : ℝ, bμ N ≤ bG N) →
    (∀ N ω i j, |L.ΔW N ω i j| ≤ bμ N) → (∀ N ω i j, |L.G N ω i j| ≤ bG N) → (∀ N : ℝ, 1 ≤ N → 0 < P N) →
    (∀ N i, iIndepFun (fun j ω => (X N ω j, L.ΔW N ω i j))) →
    ∀ (hp_independence_across_positions_and_weak_correlation_in_a_trained_network :
      ∀ N i j, (∫ ω, L.ΔW N ω i j * X N ω j) ^ 2 ≤ bμ N ^ 2 / P N * ∫ ω, X N ω j ^ 2),
    (∀ N i, iIndepFun (fun j ω => (DX 0 N ω j, L.ΔW N ω i j))) →
    ∀ (hp_independence_across_positions_and_weak_correlation_in_a_trained_network :
      ∀ N i j, (∫ ω, L.ΔW N ω i j * DX 0 N ω j) ^ 2 ≤ bG N ^ 2 / P N * ∫ ω, DX 0 N ω j ^ 2),
    (∀ c N i, iIndepFun (fun j ω => (DX c N ω j, L.G N ω i j))) →
    ∀ (hp_independence_across_positions_and_weak_correlation_in_a_trained_network :
      ∀ c N i j, (∫ ω, L.G N ω i j * DX c N ω j) ^ 2 ≤ bG N ^ 2 / P N * ∫ ω, DX c N ω j ^ 2),
    Upper A r (fun N => bμ N ^ 2) μ → Upper A r (fun N => bG N ^ 2) gr →
    UpperSum A r (fun N => (nn N : ℝ) ^ 2 / P N + nn N) gs → ActionsField L A r X DX μ gr gs

theorem signCoherentActionsStatement_holds : SignCoherentActionsStatement := by
  intro Ω _ _ A r m nn L X DX μ gr gs hc bμ bG P hbb hΔb hGb hP hindX hcohX hindD0 hcohD0 hindG hcohG hmu hgr hgs
  exact actions_of_sign_coherent L X DX hc.hm hc.hn hc.hX2 hc.hD2 hc.hW2 hc.hindD hc.hΔm hc.hGm bμ bG P hbb hΔb hGb hP
    hindX hcohX hindD0 hcohD0 hindG hcohG hmu hgr hgs

/-- The engine's update gains (`updateGains`) cover the scales the actions are derived with: the aligned gain
    (n²), the sign gain (n² when the positions are bounded; n²/P + n in general) and the flat gain (n²/rank). -/
def GainsCoverStatement : Prop :=
  ∀ (A : Finset String) (r : String → ℝ) (nn : ℝ → ℕ) (fi fo pos : Exp) (rk : Option RankSetting) (gs : List Exp),
    SizeUpper A r nn fi →
    (∀ (hd_update_gains : updateGains fi fo "aligned" pos rk = pure gs), UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs) ∧
    (∀ P : ℝ → ℝ, (∀ a, 0 ≤ r a) → ∀ (hd_position_scale : ∀ N : ℝ, 1 ≤ N → P N = N ^ val A r pos),
      (∀ (hd_update_gains : updateGains fi fo "sign" pos rk = pure gs),
        UpperSum A r (fun N => (nn N : ℝ) ^ 2 / P N + nn N) gs) ∧
      (∀ Cp : ℝ, (∀ N : ℝ, 1 ≤ N → P N ≤ Cp) →
        ∀ (hd_update_gains : updateGains fi fo "sign" pos rk = pure gs), UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs)) ∧
    ((∀ a, 0 ≤ r a) → ∀ (hd_update_gains : updateGains fi fo "flat" pos rk = pure gs),
      UpperSum A r (fun N => (nn N : ℝ) ^ 2 / flatRank A r fi fo rk N) gs)

theorem gainsCoverStatement_holds : GainsCoverStatement := by
  intro A r nn fi fo pos rk gs hn
  refine ⟨fun h => upperSum_sq_aligned h hn, fun P hr hP => ⟨fun h => upperSum_sq_signGain hr h hn hP,
    fun Cp hCp h => upperSum_sq_sign hr h hn hP hCp⟩, fun hr h => upperSum_flat hr h hn⟩

end TensorEngine.Rules.Actions
