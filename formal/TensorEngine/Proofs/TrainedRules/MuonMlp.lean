/- The trained 2-hidden-layer ReLU MLP trained by Muon (`MlpMuon.ops`, plain Muon): no gradient independence and no
   assumed actions. Each matrix's step and grown part are `Ops.orthogonalise` directions of arbitrary matrices
   (`Actions.actions_of_muon`: the executed Newton-Schulz direction has operator norm at most 1.21 for every input), so
   they act on any input and change with the flat gain n^2 / min(n, m); the init part acts by its own operator norm. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.AdamMlp
import TensorEngine.Proofs.RuleCheck.ConcreteMuon

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Muon

variable {m nn : ℝ → ℕ}

/-- The layer's update is Muon's: the step at count t ≥ 1 is ΔW = −η_t `Ops.orthogonalise ks eps d_t` of an arbitrary
    matrix d_t (the optimizer's Nesterov combination of gradient and momentum: any), the grown part the sum of the
    earlier steps, |η_s| ≤ ηm; with the rank scale rk = min(n, m), the flat entry scale (1.21 ηm)^2 rk / (m n) has
    the scales μ and gr. -/
def MuonLayer (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ) (μ gr : Exp) : Prop :=
  ∃ (ks : ℕ) (eps : ℝ → ℝ) (d : ∀ N, Ω N → ℕ → Fin (m N) → Fin (nn N) → ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ),
    (∀ N, 0 ≤ eps N) ∧ 1 ≤ t ∧ (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) ∧
    (∀ N ω i j, L.ΔW N ω i j = -(η t N) * Ops.orthogonalise ks (eps N) (d N ω t) i j) ∧
    (∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * Ops.orthogonalise ks (eps N) (d N ω s) i j) ∧
    (∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume) ∧
    (∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume) ∧
    Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * min (nn N : ℝ) (m N) / (m N * nn N)) μ ∧
    Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * min (nn N : ℝ) (m N) / (m N * nn N)) gr

/-- The flat update's gain n^2 / min(n, m) for sizes n = Θ(N^fi), m = Θ(N^fo) has the scale of the model's flat gains. -/
theorem upperSum_flat_sizes (hr : ∀ a, 0 ≤ r a) {fi fo pos : Exp} {gs : List Exp}
    (hug : (updateGains fi fo "flat" pos none).run {} = .ok (gs, {})) (hn : ThetaSize A r nn fi)
    (hmN : ThetaSize A r m fo) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2 / min (nn N : ℝ) (m N)) gs := by
  obtain ⟨c1n, c2n, hc1n, hc2n, hn'⟩ := hn
  obtain ⟨c1m, hc1m, hml⟩ := hmN.lower
  refine updateGains_flat_sound_sizes hr fi fo pos none gs {} {} hug _ (fun N => N ^ val A r fi)
    (fun N => N ^ val A r fo) (fun N => min (N ^ val A r fi) (N ^ val A r fo)) (fun _ => 1) (fun N _ => rfl)
    (fun N _ => rfl) (fun N _ => rfl) (fun N _ => rfl) (c2n ^ 2 / min c1n c1m) fun N hN => ?_
  have hN0 : (0 : ℝ) < N := by linarith
  have ha : 0 < N ^ val A r fi := Real.rpow_pos_of_pos hN0 _
  have hb : 0 < N ^ val A r fo := Real.rpow_pos_of_pos hN0 _
  have hc0 : 0 < min c1n c1m := lt_min hc1n hc1m
  have hq : 0 < min (N ^ val A r fi) (N ^ val A r fo) := lt_min ha hb
  have hmin : min c1n c1m * min (N ^ val A r fi) (N ^ val A r fo) ≤ min (nn N : ℝ) (m N) := by
    refine le_min ?_ ?_
    · exact (mul_le_mul (min_le_left _ _) (min_le_left _ _) hq.le hc1n.le).trans (hn' N hN).1
    · exact (mul_le_mul (min_le_right _ _) (min_le_right _ _) hq.le hc1m.le).trans (hml N hN)
  simp only [Option.isSome_none, Bool.false_eq_true, if_false, add_zero]
  have hpos : 0 < min c1n c1m * min (N ^ val A r fi) (N ^ val A r fo) := mul_pos hc0 hq
  have hnn2 : (nn N : ℝ) ^ 2 ≤ (c2n * N ^ val A r fi) ^ 2 :=
    pow_le_pow_left₀ (Nat.cast_nonneg _) (hn' N hN).2 2
  calc (nn N : ℝ) ^ 2 / min (nn N : ℝ) (m N)
      ≤ (c2n * N ^ val A r fi) ^ 2 / (min c1n c1m * min (N ^ val A r fi) (N ^ val A r fo)) :=
        div_le_div₀ (by positivity) hnn2 hpos hmin
    _ = _ := by rw [mul_pow]; field_simp

/-- **A trained layer's actions from Muon's executed step**, no independence: `ActionsHyp` with the model's flat gains. -/
theorem actionsHyp_of_muon_layer (hr : ∀ a, 0 ≤ r a) {L : LinLayer Ω m nn} {X : ∀ N, Ω N → Fin (nn N) → ℝ}
    {DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ} {σ k fi fo μ gr pos : Exp} {gs : List Exp} {E : ∀ N, Set (Ω N)}
    (hb : TBase L A r X DX σ k fi fo) (hug : (updateGains fi fo "flat" pos none).run {} = .ok (gs, {}))
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * L.sd N ^ 2) (fun i j => L.W0 N i j ω))
    (hDz : ∀ c N ω, ω ∉ E N → DX c N ω = 0) (hMu : MuonLayer L A r μ gr) :
    ActionsHyp L A r X DX μ gr gs := by
  obtain ⟨ks, eps, d, t, η, ηm, heps, ht, hη, hΔ, hG, hΔm, hGm, hmu, hgr⟩ := hMu
  have hrk : ∀ N : ℝ, 1 ≤ N → 0 < min (nn N : ℝ) (m N) := fun N _ => by
    have h1 : (0 : ℝ) < nn N := by exact_mod_cast hb.hnn N
    have h2 : (0 : ℝ) < m N := by exact_mod_cast hb.hm N
    exact lt_min h1 h2
  exact actionsHyp_of_zeroInit L X DX
    (Actions.actions_of_muon (zeroInit L) X DX hb.hm hb.hnn hb.hX2 hb.hD2 (zeroInit_memLp L)
      (zeroInit_indep L DX) hΔm hGm ks eps heps d t ht η ηm hη hΔ hG (fun N => min (nn N : ℝ) (m N)) hrk hmu hgr
      (upperSum_flat_sizes hr hug hb.hn hb.hmN))
    (msInt_init_of_event L E DX hb.hm hb.hnn hb.hD2 hb.hW2 hop hDz)

end Muon

end TensorEngine.Rules.Trained
