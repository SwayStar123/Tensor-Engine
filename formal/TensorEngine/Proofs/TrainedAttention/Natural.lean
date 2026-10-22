/- The natural form of the trained attention theorems (formalization round 5, area TrainedAttention): the steps and grown
   parts of every matrix are the executed Adam directions of ARBITRARY gradient sequences (their entry bounds
   `Cond.eE` … follow from `abs_adamDir_le_cs`, and the gains' step bounds likewise), the init matrices are Gaussian
   (`GaussEv`: the operator-norm event of each, `Cond.opE` … follow), and the event E is any measurable set inside the
   Gaussian operator-norm event and the base point's lower-bound event (`low`). What remains hypotheses: the structural
   facts (sizes positive, multipliers, ε ≥ 0, gains' base bounds, the query row), the base point's forward claims
   (`fS`, `fZ`, `fU`), integrability, and the lower bounds of the two norms' inputs on E. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.NaturalBasic
import TensorEngine.Proofs.UpdateActions.AdamClaims
import TensorEngine.Proofs.TrainedAttention.Finding
import TensorEngine.Proofs.TrainedRules.Gauss
import TensorEngine.Proofs.UpdateActions.AdamSharp

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

/-! ### Adam's executed directions have bounded entries -/

theorem adamMat_entries {m nn : ℕ} {dW G : Fin m → Fin nn → ℝ} {b1 b2 ε : ℝ} {t : ℕ} {η : ℕ → ℝ}
    (h : AdamMat dW G b1 b2 ε t η) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t)
    (ηm : ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → |η s| ≤ ηm) :
    (∀ i j, |dW i j| ≤ ηm * Actions.adamCSMax b1 b2 t) ∧
    (∀ i j, |G i j| ≤ t * ηm * Actions.adamCSMax b1 b2 t) := by
  obtain ⟨g, hΔ, hG⟩ := h
  have hB : 0 ≤ Actions.adamCSMax b1 b2 t :=
    (Real.sqrt_nonneg _).trans (Actions.adamCS_le_adamCSMax le_rfl)
  have hm0 : 0 ≤ ηm := le_trans (abs_nonneg _) (hη t ht le_rfl)
  refine ⟨fun i j => ?_, fun i j => ?_⟩
  · rw [hΔ, abs_mul, abs_neg]
    exact mul_le_mul (hη t ht le_rfl) ((Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε _ ht).trans (Actions.adamCS_le_adamCSMax le_rfl)) (abs_nonneg _) hm0
  · rw [hG, abs_neg]
    calc |∑ s ∈ Finset.Ico 1 t, η s * Actions.adamDir b1 b2 ε (g i j) s|
        ≤ ∑ s ∈ Finset.Ico 1 t, |η s * Actions.adamDir b1 b2 ε (g i j) s| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _s ∈ Finset.Ico 1 t, ηm * Actions.adamCSMax b1 b2 t := Finset.sum_le_sum fun s hs => by
          rw [abs_mul]
          have hs' := Finset.mem_Ico.1 hs
          exact mul_le_mul (hη s hs'.1 hs'.2.le) ((Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε _ hs'.1).trans (Actions.adamCS_le_adamCSMax hs'.2.le)) (abs_nonneg _) hm0
      _ = (t - 1 : ℕ) * (ηm * Actions.adamCSMax b1 b2 t) := by simp
      _ ≤ t * ηm * Actions.adamCSMax b1 b2 t := by
          have : ((t - 1 : ℕ) : ℝ) ≤ t := by exact_mod_cast Nat.sub_le t 1
          have := mul_nonneg hm0 hB
          nlinarith

theorem adamVec_entries {n : ℕ} {dΓ : Fin n → ℝ} {b1 b2 ε : ℝ} {t : ℕ} {η : ℕ → ℝ} (h : AdamVec dΓ b1 b2 ε t η)
    (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t) (ηm : ℝ)
    (hη : |η t| ≤ ηm) : ∀ i, |dΓ i| ≤ ηm * Actions.adamCSMax b1 b2 t := by
  obtain ⟨g, hΔ⟩ := h
  have hB : 0 ≤ Actions.adamCSMax b1 b2 t :=
    (Real.sqrt_nonneg _).trans (Actions.adamCS_le_adamCSMax le_rfl)
  have hm0 : 0 ≤ ηm := le_trans (abs_nonneg _) hη
  intro i
  rw [hΔ, abs_mul, abs_neg]
  exact mul_le_mul hη ((Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε _ ht).trans (Actions.adamCS_le_adamCSMax le_rfl)) (abs_nonneg _) hm0

/-! ### the network -/

section Net

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {V H D T : ℝ → ℕ} (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N))

variable {p : Par} {Ze : ∀ N, Fin (H N * D N) → Fin (V N) → Ω N → ℝ}
  {Zq Zk Zv Zo : ∀ N, Fin (H N * D N) → Fin (H N * D N) → Ω N → ℝ} {Zu : ∀ N, Fin (V N) → Fin (H N * D N) → Ω N → ℝ}

/-- **`Cond` on the event**: from the structural facts, Adam's executed steps, the Gaussian init and the event inside
    the Gaussian operator-norm event and the lower-bound event. -/
theorem cond_of_natural (hS : Struct net p) (hA : AdamNet net p) (hG : GaussInit net p Ze Zq Zk Zv Zo Zu)
    {E : ∀ N, Set (Ω N)} (hE : ∀ N, E N ⊆ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N) :
    ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, Cond p N (net N ω) := by
  intro N hN ω hω
  obtain ⟨hgauss, hlow⟩ := hE N hω
  obtain ⟨⟨⟨⟨⟨gE, gQ⟩, gK⟩, gV⟩, gO⟩, gU⟩ := hgauss
  obtain ⟨b1, b2, ε, t, hb1, hb1', hb2, hb2', hε, ht, ⟨sE, aE⟩, ⟨sQ, aQ⟩, ⟨sK, aK⟩, ⟨sV, aV⟩, ⟨sO, aO⟩, ⟨sU, aU⟩, ⟨_, sG, aG⟩,
    ⟨_, sF, aF⟩⟩ := hA.b
  have ent : ∀ {m nn : ℕ} {dW G : Fin m → Fin nn → ℝ} {a g : ℝ → ℝ} (s : Sched b1 b2 t a g),
      AdamMat dW G b1 b2 ε t (fun k => s.η k N) → (∀ i j, |dW i j| ≤ a N) ∧ ∀ i j, |G i j| ≤ g N := by
    intro m nn dW G a g s h
    have := adamMat_entries h hb1 hb1' hb2 hb2' hε ht (s.ηm N) (fun k hk1 hk2 => s.hη k hk1 hk2 N)
    rw [s.ha N, s.hg N]
    exact this
  obtain ⟨hV, hH, hD⟩ := hS.pos N hN
  obtain ⟨mke, mkq, mkk, mkv, mko, mku, mκ⟩ := hS.mult N hN ω
  have gv : ∀ {n : ℕ} {dΓ : Fin n → ℝ} {a g : ℝ → ℝ} (s : Sched b1 b2 t a g),
      AdamVec dΓ b1 b2 ε t (fun k => s.η k N) → ∀ i, |dΓ i| ≤ a N := by
    intro n dΓ a g s h
    have := adamVec_entries h hb1 hb1' hb2 hb2' hε ht (s.ηm N) (s.hη t ht le_rfl N)
    rw [s.ha N]
    exact this
  have opb : ∀ {m nn : ℕ} (Z : Fin m → Fin nn → ℝ) (sd : ℝ), (∀ w : Fin nn → ℝ, ∑ i, (∑ j, Z i j * w j) ^ 2 ≤
      64 * ((nn : ℝ) + m) * ∑ j, w j ^ 2) → OpB m nn (64 * sd ^ 2) (fun i j => sd * Z i j) := by
    intro m nn Z sd h w
    have e : ∑ i, (∑ j, sd * Z i j * w j) ^ 2 = sd ^ 2 * ∑ i, (∑ j, Z i j * w j) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      have : ∑ j, sd * Z i j * w j = sd * ∑ j, Z i j * w j := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
      rw [this]; ring
    rw [e]
    have := h w
    calc sd ^ 2 * ∑ i, (∑ j, Z i j * w j) ^ 2
        ≤ sd ^ 2 * (64 * ((nn : ℝ) + m) * ∑ j, w j ^ 2) := mul_le_mul_of_nonneg_left this (sq_nonneg sd)
      _ = 64 * sd ^ 2 * ((m : ℝ) + nn) * ∑ j, w j ^ 2 := by ring
  have mk : ∀ {m nn : ℕ} (W Z : Fin m → Fin nn → ℝ) (sd : ℝ), (∀ i j, W i j = sd * Z i j) →
      (∀ w : Fin nn → ℝ, ∑ i, (∑ j, Z i j * w j) ^ 2 ≤ 64 * ((nn : ℝ) + m) * ∑ j, w j ^ 2) →
      OpB m nn (64 * sd ^ 2) W := by
    intro m nn W Z sd hW h
    have : W = fun i j => sd * Z i j := by funext i j; exact hW i j
    rw [this]
    exact opb Z sd h
  refine ⟨⟨hV, hH, hD⟩, ⟨mke, mkq, mkk, mkv, mko, mku, mκ⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_⟩
  · exact mk _ (fun i j => Ze N i j ω) _ (fun i j => hG.e N ω i j) gE
  · exact mk _ (fun i j => Zq N i j ω) _ (fun i j => hG.q N ω i j) gQ
  · exact mk _ (fun i j => Zk N i j ω) _ (fun i j => hG.k N ω i j) gK
  · exact mk _ (fun i j => Zv N i j ω) _ (fun i j => hG.v N ω i j) gV
  · exact mk _ (fun i j => Zo N i j ω) _ (fun i j => hG.o N ω i j) gO
  · exact mk _ (fun i j => Zu N i j ω) _ (fun i j => hG.u N ω i j) gU
  · exact ent sE (aE N ω)
  · exact ent sQ (aQ N ω)
  · exact ent sK (aK N ω)
  · exact ent sV (aV N ω)
  · exact ent sO (aO N ω)
  · exact ent sU (aU N ω)
  · exact ⟨(hS.gains N hN ω).1, gv sG (aG N ω), (hS.gains N hN ω).2, gv sF (aF N ω)⟩
  · exact hS.eps N hN ω
  · exact hlow
  · exact hS.xpos N hN
  · exact hS.last N hN ω

end Net

end TensorEngine.Rules.TrainedAttn
