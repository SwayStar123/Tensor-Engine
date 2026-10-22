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
import TensorEngine.Proofs.TrainedAttention.Finding
import TensorEngine.Proofs.TrainedRules.Gauss
import TensorEngine.Proofs.UpdateActions.AdamSharp

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

/-! ### Adam's executed directions have bounded entries -/

/-- A matrix's step at count t ≥ 1 is dW = -η_t adamDir(g_ij) and its grown part G = -Σ_{1 ≤ s < t} η_s adamDir_s(g_ij)
    for some gradient sequence g_ij of each entry (any sequence: not required to be gradients of anything). -/
def AdamMat {m nn : ℕ} (dW G : Fin m → Fin nn → ℝ) (b1 b2 ε : ℝ) (t : ℕ) (η : ℕ → ℝ) : Prop :=
  ∃ g : Fin m → Fin nn → ℕ → ℝ,
    (∀ i j, dW i j = -(η t) * Actions.adamDir b1 b2 ε (g i j) t) ∧
    (∀ i j, G i j = -∑ s ∈ Finset.Ico 1 t, η s * Actions.adamDir b1 b2 ε (g i j) s)

/-- A gain's step at count t ≥ 1 is dΓ = -η_t adamDir(g_i). -/
def AdamVec {n : ℕ} (dΓ : Fin n → ℝ) (b1 b2 ε : ℝ) (t : ℕ) (η : ℕ → ℝ) : Prop :=
  ∃ g : Fin n → ℕ → ℝ, ∀ i, dΓ i = -(η t) * Actions.adamDir b1 b2 ε (g i) t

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

/-- One parameter group's learning-rate schedule and its entry bounds: η_s at width N with |η_s| ≤ ηm, and the entry
    bounds a = ηm · adamCSMax (step) and g = t ηm · adamCSMax (grown part) of the model's `Par`. -/
structure Sched (b1 b2 : ℝ) (t : ℕ) (a g : ℝ → ℝ) where
  η : ℕ → ℝ → ℝ
  ηm : ℝ → ℝ
  hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N
  ha : ∀ N, a N = ηm N * Actions.adamCSMax b1 b2 t
  hg : ∀ N, g N = t * ηm N * Actions.adamCSMax b1 b2 t

/-- **The trained network's updates are Adam's**: every matrix (embed, W_q, W_k, W_v, W_o, unembed) and both gains'
    steps are the executed Adam directions of arbitrary gradient sequences, with learning-rate schedules bounded by
    `ηm` whose entry bounds are the model's `Par` entries. -/
structure AdamNet (p : Par) : Prop where
  b : ∃ (b1 b2 ε : ℝ) (t : ℕ), 0 ≤ b1 ∧ b1 < 1 ∧ 0 < b2 ∧ b2 < 1 ∧ 0 ≤ ε ∧ 1 ≤ t ∧
    (∃ s : Sched b1 b2 t p.aE p.gE, ∀ N ω, AdamMat (net N ω).dWe (net N ω).Ge b1 b2 ε t (fun k => s.η k N)) ∧
    (∃ s : Sched b1 b2 t p.aQ p.gQ, ∀ N ω, AdamMat (net N ω).dWq (net N ω).Gq b1 b2 ε t (fun k => s.η k N)) ∧
    (∃ s : Sched b1 b2 t p.aK p.gK, ∀ N ω, AdamMat (net N ω).dWk (net N ω).Gk b1 b2 ε t (fun k => s.η k N)) ∧
    (∃ s : Sched b1 b2 t p.aV p.gV, ∀ N ω, AdamMat (net N ω).dWv (net N ω).Gv b1 b2 ε t (fun k => s.η k N)) ∧
    (∃ s : Sched b1 b2 t p.aO p.gO, ∀ N ω, AdamMat (net N ω).dWo (net N ω).Go b1 b2 ε t (fun k => s.η k N)) ∧
    (∃ s : Sched b1 b2 t p.aU p.gU, ∀ N ω, AdamMat (net N ω).dWu (net N ω).Gu b1 b2 ε t (fun k => s.η k N)) ∧
    (∃ (g : ℝ → ℝ) (s : Sched b1 b2 t p.aG g), ∀ N ω, AdamVec (net N ω).dΓ b1 b2 ε t (fun k => s.η k N)) ∧
    (∃ (g : ℝ → ℝ) (s : Sched b1 b2 t p.aGf g), ∀ N ω, AdamVec (net N ω).dΓf b1 b2 ε t (fun k => s.η k N))

/-- The structural facts of the realisation, on every draw (deterministic): sizes, multipliers, ε, the gains' base
    values, the query row. -/
structure Struct (p : Par) : Prop where
  pos : ∀ N : ℝ, 1 ≤ N → 0 < V N ∧ 0 < H N ∧ 0 < D N
  mult : ∀ N : ℝ, 1 ≤ N → ∀ ω, (net N ω).ke = p.ke N ∧ (net N ω).kq = p.kq N ∧ (net N ω).kk = p.kk N ∧
    (net N ω).kv = p.kv N ∧ (net N ω).ko = p.ko N ∧ (net N ω).ku = p.ku N ∧ (net N ω).κ = p.κ N
  eps : ∀ N : ℝ, 1 ≤ N → ∀ ω, 0 ≤ (net N ω).eps ∧ 0 ≤ (net N ω).epsf
  gains : ∀ N : ℝ, 1 ≤ N → ∀ ω, (∀ i, |(net N ω).Γ i| ≤ p.γ N) ∧ (∀ i, |(net N ω).Γf i| ≤ p.γf N)
  xpos : ∀ N : ℝ, 1 ≤ N → 0 < p.xl N ∧ 0 < p.xlf N
  last : ∀ N : ℝ, 1 ≤ N → ∀ ω, ∀ k, k ≤ (net N ω).qr

/-- The init matrices are `sd · Z` for each matrix's Gaussian array Z (the law is needed only for the probability of the
    event). -/
structure GaussInit (p : Par) (Ze : ∀ N, Fin (H N * D N) → Fin (V N) → Ω N → ℝ)
    (Zq Zk Zv Zo : ∀ N, Fin (H N * D N) → Fin (H N * D N) → Ω N → ℝ)
    (Zu : ∀ N, Fin (V N) → Fin (H N * D N) → Ω N → ℝ) : Prop where
  e : ∀ N ω i j, (net N ω).We i j = p.sE N * Ze N i j ω
  q : ∀ N ω i j, (net N ω).Wq i j = p.sQ N * Zq N i j ω
  k : ∀ N ω i j, (net N ω).Wk i j = p.sK N * Zk N i j ω
  v : ∀ N ω i j, (net N ω).Wv i j = p.sV N * Zv N i j ω
  o : ∀ N ω i j, (net N ω).Wo i j = p.sO N * Zo N i j ω
  u : ∀ N ω i j, (net N ω).Wu i j = p.sU N * Zu N i j ω

/-- The base point's lower-bound event: the norms' inputs have mean square at least xl, xlf. -/
def LowEv (p : Par) (N : ℝ) : Set (Ω N) :=
  {ω | (∀ s, p.xl N ≤ meanSquare (H N * D N) ((net N ω).h s)) ∧ p.xlf N ≤ meanSquare (H N * D N) (net N ω).res}

/-- The operator-norm event of all six init matrices. -/
def GaussAll (Ze : ∀ N, Fin (H N * D N) → Fin (V N) → Ω N → ℝ)
    (Zq Zk Zv Zo : ∀ N, Fin (H N * D N) → Fin (H N * D N) → Ω N → ℝ)
    (Zu : ∀ N, Fin (V N) → Fin (H N * D N) → Ω N → ℝ) (N : ℝ) : Set (Ω N) :=
  Trained.GaussEv Ze N ∩ Trained.GaussEv Zq N ∩ Trained.GaussEv Zk N ∩ Trained.GaussEv Zv N ∩
    Trained.GaussEv Zo N ∩ Trained.GaussEv Zu N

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

/-- **The trained attention block with Adam and Gaussian init (head_dim growing, bounded heads)**: every hypothesis of
    `attnHd_adam_trained` about the init matrices and the steps is DERIVED (`cond_of_natural`): E is any measurable
    event inside the Gaussian operator-norm event of the six init matrices and the base point's lower-bound event. -/
theorem attnHd_adam_trained_natural {A : Finset String} {r : String → ℝ} {β KS KZ KU : ℝ}
    (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T (Attn.width 1) (Attn.width (-1)))
    (hS : Struct net p) (hA : AdamNet net p) (hG : GaussInit net p Ze Zq Zk Zv Zo Zu)
    {E : ∀ N, Set (Ω N)} (hmeas : ∀ N, MeasurableSet (E N))
    (hE : ∀ N, E N ⊆ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N)
    (hB : BaseOnly A r p V H D T net E β KS KZ KU) (hH : ∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ β) :
    ∃ M0 M1 : ℝ, Realised A r p V H D T net E β KS M0 M1 ∧ BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < AttnHd.vals.length),
        ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) AttnHd.vals[i] :=
  attnHd_adam_trained hr S ⟨hB, hmeas, cond_of_natural net hS hA hG hE⟩ hH

/-- **The heads-growing block with Adam and Gaussian init**: as `attn_plain_adam_trained` with `Cond` derived
    (`cond_of_natural`); the per-head conditions `HeadSup` and the uniform score bounds M0, M1 stay HYPOTHESES (see
    `heads_concentration`). -/
theorem attn_plain_adam_trained_natural {A : Finset String} {r : String → ℝ} {β KS KZ KU : ℝ}
    (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T one one)
    (hS : Struct net p) (hA : AdamNet net p) (hG : GaussInit net p Ze Zq Zk Zv Zo Zu)
    {E : ∀ N, Set (Ω N)} (hmeas : ∀ N, MeasurableSet (E N))
    (hE : ∀ N, E N ⊆ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N)
    (hB : BaseOnly A r p V H D T net E β KS KZ KU)
    (hhead : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N,
      HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N (net N ω)) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    Realised A r p V H D T net E β KS M0 M1 ∧ BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < Attn.vals.length), ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) Attn.vals[i] :=
  attn_plain_adam_trained hr S ⟨hmeas, cond_of_natural net hS hA hG hE, hhead, hB.fS, hB.fZ, hB.fU, hB.iZ, hB.iO, hB.iR,
    hB.iY, hB.hβ, hB.hKS, hB.hKZ, hB.hKU⟩ M0 M1 hM0 hM1

/-- The Gaussian operator-norm event of the six init matrices has complement probability at most the sum of the
    six matrices' (9 e^-8)^(m + n) (independent standard Gaussian entries, `Trained.measure_gaussEv_compl`). -/
theorem gaussAll_compl_le
    (hindE : ∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (V N) => Ze N q.1 q.2))
    (hlawE : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hindQ : ∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zq N q.1 q.2))
    (hlawQ : ∀ N i j, HasLaw (Zq N i j) (gaussianReal 0 1))
    (hindK : ∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zk N q.1 q.2))
    (hlawK : ∀ N i j, HasLaw (Zk N i j) (gaussianReal 0 1))
    (hindV : ∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zv N q.1 q.2))
    (hlawV : ∀ N i j, HasLaw (Zv N i j) (gaussianReal 0 1))
    (hindO : ∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zo N q.1 q.2))
    (hlawO : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (hindU : ∀ N, iIndepFun (fun q : Fin (V N) × Fin (H N * D N) => Zu N q.1 q.2))
    (hlawU : ∀ N i j, HasLaw (Zu N i j) (gaussianReal 0 1)) (N : ℝ) :
    volume (GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ≤
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (V N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + V N)) := by
  have e : (GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ = (Trained.GaussEv Ze N)ᶜ ∪ (Trained.GaussEv Zq N)ᶜ ∪
      (Trained.GaussEv Zk N)ᶜ ∪ (Trained.GaussEv Zv N)ᶜ ∪ (Trained.GaussEv Zo N)ᶜ ∪ (Trained.GaussEv Zu N)ᶜ := by
    simp only [GaussAll, Set.compl_inter]
  rw [e]
  refine le_trans (measure_union_le _ _) (add_le_add ?_ (Trained.measure_gaussEv_compl Zu hindU hlawU N))
  refine le_trans (measure_union_le _ _) (add_le_add ?_ (Trained.measure_gaussEv_compl Zo hindO hlawO N))
  refine le_trans (measure_union_le _ _) (add_le_add ?_ (Trained.measure_gaussEv_compl Zv hindV hlawV N))
  refine le_trans (measure_union_le _ _) (add_le_add ?_ (Trained.measure_gaussEv_compl Zk hindK hlawK N))
  exact le_trans (measure_union_le _ _) (add_le_add (Trained.measure_gaussEv_compl Ze hindE hlawE N)
    (Trained.measure_gaussEv_compl Zq hindQ hlawQ N))

end Net

end TensorEngine.Rules.TrainedAttn
