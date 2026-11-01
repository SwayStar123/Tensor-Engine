/- Semantics of the engine's soundness statement (`Soundness/Statement.lean`): rates in probability as the width
   n → ∞, lexicographic maxima, and the executed depth-k MLP (no biases, scalar output) at exponents p, from a
   product-Gaussian init through one SGD or Adam step on one input. No proofs here. -/
import Mathlib.Analysis.Calculus.Deriv.Basic
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.Programs.Training.Defs

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Soundness

/-! ### Rates in probability and lexicographic maxima -/

section Rates

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-- `X = O_P(n^e)` under the width-indexed laws `μ`: one-sided (the upper tail of `X / n^e` is bounded), the
    statement for the nonnegative quantities it is used on. -/
def BigOP (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) (e : ℝ) : Prop :=
  Programs.Tight μ fun n ω => X n ω / (n : ℝ) ^ e

/-- `X ≳ Y` in probability: for some `b > 0`, `X < b Y` has probability at most `δ` eventually. -/
def AboveP (μ : ∀ n, Measure (Ω n)) (X Y : ∀ n, Ω n → ℝ) : Prop :=
  ∀ δ : ENNReal, 0 < δ → ∃ b : ℝ, 0 < b ∧ ∀ᶠ n in atTop, μ n {ω | X n ω < b * Y n ω} ≤ δ

/-- `X = Θ_P(n^e)`. -/
def ThetaP (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) (e : ℝ) : Prop :=
  BigOP μ X e ∧ AboveP μ X fun n _ => (n : ℝ) ^ e

end Rates

/-- `y ∈ S`, and every `p ∈ S` agreeing with `y` on the first `j` coordinates of `order` is at most `y` at the next
    (`Solver.LexMax`, over any set). -/
def LexMax {ι : Type*} (S : Set (ι → ℝ)) (order : List ι) (y : ι → ℝ) : Prop :=
  y ∈ S ∧ ∀ (j : ℕ) (hj : j < order.length), ∀ p ∈ S, (∀ i ∈ order.take j, p i = y i) →
    p order[j] ≤ y order[j]

/-! ### The executed depth-k MLP -/

/-- The optimizer of the step. -/
inductive Opt
  | sgd
  | adam

/-- The step direction of a gradient entry `g` of a weight with gradient RMS `r`: SGD's `g / r` or Adam's first step
    `g / (|g| + ε₀ r)` (`adamDir`). -/
def Opt.dir (ε₀ r g : ℝ) : Opt → ℝ
  | .sgd => g / r
  | .adam => Programs.Training.adamDir (ε₀ * r) g

/-- A weight's two exponents: init std `sigma` (entries `c n^σ Z`) and update size `mu` (step entries of RMS
    `≍ c n^μ`), the engine's gauge-invariant (σ, μ) in its multiplier-free gauge. -/
inductive Kind
  | sigma
  | mu
  deriving DecidableEq

/-- Exponent coordinates: weight `l` (0 = W_in, 1 … k-1 = the hidden ones, k = W_out) and kind. -/
abbrev Coord (k : ℕ) := Fin (k + 1) × Kind

/-- Weight entries at width n: W_in (n × d), the k - 1 hidden weights (n × n), W_out (1 × n). -/
abbrev Par (k d n : ℕ) := (Fin n × Fin d) ⊕ (Fin (k - 1) × Fin n × Fin n) ⊕ Fin n

/-- iid N(0, 1) entries: the draw `Z` behind the init. -/
abbrev law (k d n : ℕ) : Measure (Par k d n → ℝ) := Programs.stdG (Par k d n)

variable {k d n : ℕ}

/-- The weight an entry belongs to. -/
def layer : Par k d n → Fin (k + 1)
  | .inl _ => 0
  | .inr (.inl (m, _, _)) => ⟨m + 1, by omega⟩
  | .inr (.inr _) => Fin.last k

/-- Root mean square of a vector (0 for the empty one). -/
def rms {w : ℕ} (v : Fin w → ℝ) : ℝ := Real.sqrt ((∑ i, v i ^ 2) / w)

/-- The entries of weight `l`. -/
def entries (l : Fin (k + 1)) : Finset (Par k d n) := Finset.univ.filter fun e => layer e = l

/-- Root mean square of weight `l`'s entries of θ. -/
def layerRms (θ : Par k d n → ℝ) (l : Fin (k + 1)) : ℝ :=
  Real.sqrt ((∑ e ∈ entries l, θ e ^ 2) / (entries l : Finset (Par k d n)).card)

/-- What a run is executed with besides the exponents: input, activation, loss, optimizer and constants (`c (l, sigma)`
    init std, `c (l, mu)` step size, `ε₀` Adam's ε relative to the gradient's RMS, or to `n^g` in `shipStep`). -/
structure Setup (k d : ℕ) where
  x : Fin d → ℝ
  φ : ℝ → ℝ
  ℓ : ℝ → ℝ
  opt : Opt
  c : Coord k → ℝ
  ε₀ : ℝ

/-- The computed tensors: hidden pre-activations, activations, the output. -/
inductive Tensor (k : ℕ)
  | pre (m : Fin k)
  | act (m : Fin k)
  | out

/-- Its width: n, or 1 for the output. -/
def Tensor.dim (n : ℕ) : Tensor k → ℕ
  | .out => 1
  | _ => n

/-- The tensor weight `l` writes (h_l, or the output). -/
def Tensor.of (l : Fin (k + 1)) : Tensor k := if h : l.val < k then .pre ⟨l, h⟩ else .out

/-- What the engine bounds, per draw: each tensor at init and its change over the step, and each weight's local
    action ΔW·u(θ₀) on its init input. -/
inductive Probe (k : ℕ)
  | init (t : Tensor k)
  | change (t : Tensor k)
  | action (l : Fin (k + 1))

namespace Setup

variable (S : Setup k d)

/-- Hidden pre-activations with weights from `θW` and layer inputs computed at `θx`: h_0 = W_in x, h_{m+1} =
    W_{h,m} φ(h_m); `θW = Δθ, θx = θ₀` gives each weight's local action. -/
def pre (θW θx : Par k d n → ℝ) : ℕ → Fin n → ℝ
  | 0 => Ops.linear 1 (fun i a => θW (.inl (i, a))) S.x
  | m + 1 =>
    if h : m < k - 1 then Ops.linear 1 (fun i j => θW (.inr (.inl (⟨m, h⟩, i, j)))) (S.φ ∘ pre θx θx m)
    else 0

/-- The output (length 1), with the same convention. -/
def out (θW θx : Par k d n → ℝ) : Fin 1 → ℝ :=
  Ops.linear 1 (fun _ j => θW (.inr (.inr j))) (S.φ ∘ S.pre θx θx (k - 1))

/-- The loss gradient at θ: each entry's partial derivative of `ℓ(f(θ))` (what autograd returns). -/
def grad (θ : Par k d n → ℝ) (e : Par k d n) : ℝ :=
  deriv (fun t => S.ℓ (S.out (Function.update θ e (θ e + t)) (Function.update θ e (θ e + t)) 0)) 0

/-- The init θ₀ = c n^σ Z of a draw Z. -/
def init (p : Coord k → ℝ) (z : Par k d n → ℝ) : Par k d n → ℝ :=
  fun e => S.c (layer e, .sigma) * (n : ℝ) ^ p (layer e, .sigma) * z e

/-- One step from θ: `-c n^μ` times the step direction (`Opt.dir`). Weight `l`'s step has entry RMS `≍ c n^μ`
    whatever the gradient's scale: μ is the update size, not an lr exponent. -/
def step (p : Coord k → ℝ) (θ : Par k d n → ℝ) (e : Par k d n) : ℝ :=
  -(S.c (layer e, .mu) * (n : ℝ) ^ p (layer e, .mu)) *
    S.opt.dir S.ε₀ (layerRms (S.grad θ) (layer e)) (S.grad θ e)

/-- A tensor's entries in the network at θ. -/
def value (θ : Par k d n → ℝ) : (t : Tensor k) → Fin (t.dim n) → ℝ
  | .pre m => S.pre θ θ m
  | .act m => S.φ ∘ S.pre θ θ m
  | .out => S.out θ θ

/-- A probe's root mean square over the step θ₀ → θ₁. -/
def probeAt (θ₀ θ₁ : Par k d n → ℝ) : Probe k → ℝ
  | .init t => rms (S.value θ₀ t)
  | .change t => rms fun i => S.value θ₁ t i - S.value θ₀ t i
  | .action l => if l.val < k then rms (S.pre (θ₁ - θ₀) θ₀ l) else rms (S.out (θ₁ - θ₀) θ₀)

/-- A probe at exponents `p`, as a width-indexed random variable of the draw Z (law `law k d n`). -/
def probe (p : Coord k → ℝ) (q : Probe k) : ∀ n, (Par k d n → ℝ) → ℝ := fun _ z =>
  let θ₀ := S.init p z
  S.probeAt θ₀ (θ₀ + S.step p θ₀) q

/-- The shipped step: `step` with the gradient's RMS replaced by `n^g` (the engine's gradient exponent `g`), i.e. the
    engine's deterministic hyperparameters: SGD at lr `c n^(μ - g)` on the raw gradient, Adam's first step at lr `c n^μ`
    with ε = `ε₀ n^g`. -/
def shipStep (g : Fin (k + 1) → ℝ) (p : Coord k → ℝ) (θ : Par k d n → ℝ) (e : Par k d n) : ℝ :=
  -(S.c (layer e, .mu) * (n : ℝ) ^ p (layer e, .mu)) * S.opt.dir S.ε₀ ((n : ℝ) ^ g (layer e)) (S.grad θ e)

/-- A probe after the shipped step. -/
def shipProbe (g : Fin (k + 1) → ℝ) (p : Coord k → ℝ) (q : Probe k) : ∀ n, (Par k d n → ℝ) → ℝ := fun _ z =>
  let θ₀ := S.init p z
  S.probeAt θ₀ (θ₀ + S.shipStep g p θ₀) q

/-- The RMS of weight `l`'s gradient at init. -/
def gradRms (p : Coord k → ℝ) (l : Fin (k + 1)) : ∀ n, (Par k d n → ℝ) → ℝ := fun _ z =>
  layerRms (S.grad (S.init p z)) l

/-- Stability: every probe is O_P(1). -/
def Stable (p : Coord k → ℝ) : Prop := ∀ q, BigOP (law k d) (S.probe p q) 0

/-- The engine's desiderata, executed: no tensor's change or weight's local action is small next to `min(init, 1)`,
    and where φ saturates every activation's input has trained scale Θ(1). -/
def Desired (p : Coord k → ℝ) : Prop :=
  (∀ t, AboveP (law k d) (S.probe p (.change t)) fun n z => min (S.probe p (.init t) n z) 1) ∧
  (∀ l, AboveP (law k d) (S.probe p (.action l)) fun n z => min (S.probe p (.init (.of l)) n z) 1) ∧
  ((∃ M, ∀ y, |S.φ y| ≤ M) → ∀ m, AboveP (law k d)
    (fun n z => max (S.probe p (.init (.pre m)) n z) (S.probe p (.change (.pre m)) n z)) fun _ _ => 1)

/-- The semantic feasible set: executed stability and the executed desiderata. -/
def SemS : Set (Coord k → ℝ) := {p | S.Stable p ∧ S.Desired p}

/-- Maximal update: every weight's local action is Θ_P(1). -/
def Maximal (p : Coord k → ℝ) : Prop := ∀ l, ThetaP (law k d) (S.probe p (.action l)) 0

end Setup

end TensorEngine.Soundness
