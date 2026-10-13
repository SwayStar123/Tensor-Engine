/- The Gaussian attention witness (formalization round 6, area TrainedAttention), part 1: the network.

   Ray: one axis `width` with rate 1. Sizes: T ≥ 2 positions holding T DISTINCT tokens (vocabulary V = T, token s at
   position s), H ≥ 2 heads (both fixed; `Cfg`), head dimension D = ⌈N⌉ + 1 (d_model = H D = Θ(N)), the query row the
   last. Probability space: the six init arrays
   (embedding d_model × V, W_q, W_k, W_v, W_o d_model × d_model, unembedding V × d_model) are independent standard
   Gaussian arrays (`gaussPi` of the sum type of their coordinates), scaled by the engine's init scales (embedding 1,
   hidden N^(-1/2), readout N^(-1)); score multiplier κ = 1/D; both RMS norms have gain 1 and ε = 1. The training history
   is nonzero for every matrix and gain (two Adam steps of the constant gradient 1, learning rate 1 for the embedding and
   gains, 1/N for the six hidden / readout matrices: the engine's Adam learning rates). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedAttention.GaussLin
import TensorEngine.Proofs.TrainedAttention.Natural

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

/-- The ray: one scaling axis, width, growing as N. -/
abbrev A : Finset String := {"width"}
def r : String → ℝ := fun _ => 1

/-- The Adam learning-rate scale of the hidden / readout matrices: 1/N (non-negative for every N). -/
noncomputable def ee (N : ℝ) : ℝ := |N⁻¹|

theorem r_nonneg : ∀ a, 0 ≤ r a := fun _ => zero_le_one

/-- The shape of the witness: `Tn ≥ 2` positions with `Tn` distinct tokens and `Hn ≥ 2` heads, both fixed along the
    ray. (A class so that every definition and lemma below is stated once for all shapes.) -/
class Cfg where
  Tn : ℕ
  Hn : ℕ
  hT : 2 ≤ Tn
  hH : 2 ≤ Hn

variable [Cfg]

def V : ℝ → ℕ := fun _ => Cfg.Tn
def H : ℝ → ℕ := fun _ => Cfg.Hn
noncomputable def D : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
def T : ℝ → ℕ := fun _ => Cfg.Tn

/-- The coordinates of the six Gaussian arrays. -/
abbrev Idx (N : ℝ) : Type :=
  (Fin (H N * D N) × Fin (V N)) ⊕ ((Fin (H N * D N) × Fin (H N * D N)) ⊕ ((Fin (H N * D N) × Fin (H N * D N)) ⊕
    ((Fin (H N * D N) × Fin (H N * D N)) ⊕ ((Fin (H N * D N) × Fin (H N * D N)) ⊕ (Fin (V N) × Fin (H N * D N))))))

/-- The probability space of width N: the coordinates, independent standard Gaussians. -/
abbrev Om (N : ℝ) : Type := Idx N → ℝ

noncomputable instance (N : ℝ) : MeasureSpace (Om N) := { volume := gaussPi (Idx N) }
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (Om N)) := by
  show IsProbabilityMeasure (gaussPi (Idx N))
  infer_instance

theorem volume_eq (N : ℝ) : (volume : Measure (Om N)) = gaussPi (Idx N) := rfl

/-! ### the Gaussian arrays -/

def Ze (N : ℝ) (i : Fin (H N * D N)) (j : Fin (V N)) (ω : Om N) : ℝ := ω (Sum.inl (i, j))
def Zq (N : ℝ) (i j : Fin (H N * D N)) (ω : Om N) : ℝ := ω (Sum.inr (Sum.inl (i, j)))
def Zk (N : ℝ) (i j : Fin (H N * D N)) (ω : Om N) : ℝ := ω (Sum.inr (Sum.inr (Sum.inl (i, j))))
def Zv (N : ℝ) (i j : Fin (H N * D N)) (ω : Om N) : ℝ := ω (Sum.inr (Sum.inr (Sum.inr (Sum.inl (i, j)))))
def Zo (N : ℝ) (i j : Fin (H N * D N)) (ω : Om N) : ℝ :=
  ω (Sum.inr (Sum.inr (Sum.inr (Sum.inr (Sum.inl (i, j))))))
def Zu (N : ℝ) (i : Fin (V N)) (j : Fin (H N * D N)) (ω : Om N) : ℝ :=
  ω (Sum.inr (Sum.inr (Sum.inr (Sum.inr (Sum.inr (i, j))))))

/-! ### the parameters -/

/-- The engine's scales for this graph (as upper bounds), the Adam learning rates of the history, the lower bounds. -/
noncomputable def p : Par where
  ke := fun _ => 1
  kq := fun _ => 1
  kk := fun _ => 1
  kv := fun _ => 1
  ko := fun _ => 1
  ku := fun _ => 1
  κ := fun N => 1 / (D N : ℝ)
  sE := fun _ => 1
  sQ := fun N => (Real.sqrt N)⁻¹
  sK := fun N => (Real.sqrt N)⁻¹
  sV := fun N => (Real.sqrt N)⁻¹
  sO := fun N => (Real.sqrt N)⁻¹
  sU := fun N => N⁻¹
  aE := fun _ => 2
  aQ := fun N => 2 * ee N
  aK := fun N => 2 * ee N
  aV := fun N => 2 * ee N
  aO := fun N => 2 * ee N
  aU := fun N => 2 * ee N
  gE := fun _ => 4
  gQ := fun N => 4 * ee N
  gK := fun N => 4 * ee N
  gV := fun N => 4 * ee N
  gO := fun N => 4 * ee N
  gU := fun N => 4 * ee N
  aG := fun _ => 2
  aGf := fun _ => 2
  γ := fun _ => 1
  γf := fun _ => 1
  xl := fun _ => 1 / 2
  xlf := fun _ => 1 / 16

/-! ### the realisation -/

/-- The query position: the last one (the causal row attends all T keys). -/
def qpos (N : ℝ) : Fin (T N) := ⟨Cfg.Tn - 1, by have := Cfg.hT; show Cfg.Tn - 1 < Cfg.Tn; omega⟩

/-- The witness realisation at width N and draw ω: the six init matrices are the scaled Gaussian arrays, the history
    of every matrix is `-(lr)/2` on every entry (step and grown part) and the gains' step is `-lr/2`. -/
noncomputable def inst (N : ℝ) (ω : Om N) : Inst (V N) (H N) (D N) (T N) where
  tok := fun s => ⟨s.1, s.2⟩
  qr := qpos N
  ke := p.ke N
  We := fun i j => p.sE N * Ze N i j ω
  Ge := fun _ _ => -1 / 2
  dWe := fun _ _ => -1 / 2
  eps := 1
  Γ := fun _ => 1
  dΓ := fun _ => -1 / 2
  kq := p.kq N
  Wq := fun i j => p.sQ N * Zq N i j ω
  Gq := fun _ _ => -(ee N) / 2
  dWq := fun _ _ => -(ee N) / 2
  kk := p.kk N
  Wk := fun i j => p.sK N * Zk N i j ω
  Gk := fun _ _ => -(ee N) / 2
  dWk := fun _ _ => -(ee N) / 2
  kv := p.kv N
  Wv := fun i j => p.sV N * Zv N i j ω
  Gv := fun _ _ => -(ee N) / 2
  dWv := fun _ _ => -(ee N) / 2
  κ := p.κ N
  ko := p.ko N
  Wo := fun i j => p.sO N * Zo N i j ω
  Go := fun _ _ => -(ee N) / 2
  dWo := fun _ _ => -(ee N) / 2
  epsf := 1
  Γf := fun _ => 1
  dΓf := fun _ => -1 / 2
  ku := p.ku N
  Wu := fun i j => p.sU N * Zu N i j ω
  Gu := fun _ _ => -(ee N) / 2
  dWu := fun _ _ => -(ee N) / 2

noncomputable def net : ∀ N, Om N → Inst (V N) (H N) (D N) (T N) := inst

end TensorEngine.Rules.TrainedAttn.Gw
