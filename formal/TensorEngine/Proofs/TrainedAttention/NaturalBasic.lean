/- The part of `Proofs/TrainedAttention/Natural.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedAttention.Quant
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

/-- A matrix's step at count t ≥ 1 is dW = -η_t adamDir(g_ij) and its grown part G = -Σ_{1 ≤ s < t} η_s adamDir_s(g_ij)
    for some gradient sequence g_ij of each entry (any sequence: not required to be gradients of anything). -/
def AdamMat {m nn : ℕ} (dW G : Fin m → Fin nn → ℝ) (b1 b2 ε : ℝ) (t : ℕ) (η : ℕ → ℝ) : Prop :=
  ∃ g : Fin m → Fin nn → ℕ → ℝ,
    (∀ i j, dW i j = -(η t) * Actions.adamDir b1 b2 ε (g i j) t) ∧
    (∀ i j, G i j = -∑ s ∈ Finset.Ico 1 t, η s * Actions.adamDir b1 b2 ε (g i j) s)

/-- A gain's step at count t ≥ 1 is dΓ = -η_t adamDir(g_i). -/
def AdamVec {n : ℕ} (dΓ : Fin n → ℝ) (b1 b2 ε : ℝ) (t : ℕ) (η : ℕ → ℝ) : Prop :=
  ∃ g : Fin n → ℕ → ℝ, ∀ i, dΓ i = -(η t) * Actions.adamDir b1 b2 ε (g i) t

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
  postDivisor : ∀ N : ℝ, 1 ≤ N → ∀ ω,
    (∀ s c, 0 < meanSquare (H N * D N) (fun i => (net N ω).h s i + (net N ω).dh c s i) + (net N ω).eps) ∧
    ∀ c, 0 < meanSquare (H N * D N) (fun i => (net N ω).res i + (net N ω).dres c i) + (net N ω).epsf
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
