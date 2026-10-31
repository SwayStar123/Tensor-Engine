/- The end-goal statements of task 44 (plan §1.3) about the executed transformer of `Transformer/Net.lean` trained
   by the shipped Adam, under the network's own initialization (embedding, matrices and readout iid N(0, 1), gains 1,
   zero Adam moments): (G1) the width limit exists, (G2) the maximal update is attained, (G3) W_Q / W_K and the
   attention pattern do not move at step 1. Definitions only; the proofs are later items of the plan (§4). -/
import TensorEngine.Proofs.Transformer.Net
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Programs.General.X.YLogistic
import TensorEngine.OpsReal.Gelu

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Transformer

open Stab

variable (c : Cfg)

/-- The network's init law at width n: the random entries iid N(0, 1). -/
def law (n : ℕ) : Measure (Ent c n → ℝ) := stdG (Ent c n)

/-- Y converges in probability (n → ∞, under `law`) to some constant. -/
def Converges (Y : (n : ℕ) → (Ent c n → ℝ) → ℝ) : Prop := ∃ a, CvP (law c) Y a

/-- Y converges in probability (n → ∞, under `law`) to some positive constant. -/
def ConvergesPos (Y : (n : ℕ) → (Ent c n → ℝ) → ℝ) : Prop := ∃ a, 0 < a ∧ CvP (law c) Y a

/-- Σ_p ms(own update of group g at step t + 1, position p) from the init θ. -/
def ownMs (g : Group c.L c.H) (t : ℕ) (n : ℕ) (θ : Ent c n → ℝ) : ℝ :=
  ∑ p, ms ((netW θ t).own (netW θ (t + 1)) g p)

/-- (G1) The width limit exists. Under `Reg` only, for every L, H, S, d, O, inputs and loss: at every step t the
    outputs f_tpo, every layer's and head's scores and attention weights, ms(x_ltp) and ms of every group's own update
    at step t + 1 (position p) converge in probability to constants; so does every degree-1 pseudo-Lipschitz average
    (1/n) Σ_i F(fields_i) of the width-n fields (`Fld`) at any steps. Verifies: `derive_for` + `parameterize` on
    `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM (per-group init / lr / eps width exponents,
    residual L^-1 and scores n^-1 factors) gives a finite width limit of the executed network trained by the shipped
    Adam. Does not verify: any depth scaling (L is fixed: the L^-1 of the residual and the epsilons are constants
    here, plan §1.4), that the limit is nonzero (G2). -/
def LimitStatement : Prop :=
  ∀ c : Cfg, Reg c →
    (∀ t : ℕ,
      (∀ p o, Converges c fun _ θ => (netW θ t).f p o) ∧
      (∀ l h p q, Converges c fun _ θ => ((netW θ t).fwd l).sc h p q) ∧
      (∀ l h p q, Converges c fun _ θ => ((netW θ t).fwd l).P h p q) ∧
      (∀ l p, Converges c fun _ θ => ms ((netW θ t).x l p)) ∧
      ∀ g p, Converges c fun _ θ => ms ((netW θ t).own (netW θ (t + 1)) g p)) ∧
    ∀ {D : ℕ} (sel : Fin D → Fld c.L c.H c.S c.O × ℕ) (F : (Fin D → ℝ) → ℝ) (K : ℝ),
      Limits.PseudoLipschitz F K 1 →
      Converges c fun n θ => (∑ i, F fun k => (netW θ (sel k).2).fld (sel k).1 i) / n

/-- The witness losses, by ℓ'(y, f) per output coordinate: squared (f − y) and logistic with label y. -/
inductive Loss : Type
  | squared
  | logistic

/-- ℓ'(y, f) of a witness loss. -/
def Loss.deriv : Loss → ℝ → ℝ → ℝ
  | .squared, y, f => f - y
  | .logistic, y, f => GenX.ylogistic y f

/-- The feature-learning witness (plan §1.3): orthonormal inputs, act gelu or tanh with dact its executed VJP at
    dy = 1, a squared or logistic loss with some nonzero label, c₀ ≠ 0, εN > 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, every epsilon
    and every base lr (the lr ratios r_g of `Cfg.scaleLr`) positive. Any L, H, S, d, O. -/
structure Witness : Prop where
  tokens : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0
  act : (c.act = Ops.gelu ∧ ∀ z, c.dact z = Ops.geluVjp 1 z) ∨ (c.act = Ops.tanhAct ∧ ∀ z, c.dact z = Ops.tanhVjp 1 z)
  loss : ∃ (ℓ : Loss) (y : Fin c.S → Fin c.O → ℝ), (∃ p o, y p o ≠ 0) ∧ c.dl = fun p f o => ℓ.deriv (y p o) (f o)
  c₀ : c.c₀ ≠ 0
  εN : 0 < c.εN
  β₁ : 0 ≤ c.β₁ ∧ c.β₁ < 1
  β₂ : 0 < c.β₂ ∧ c.β₂ < 1
  eps : ∀ g, 0 < c.eps g
  lr : ∀ g, 0 < c.lr g

/-- The base lrs η · r_g. -/
def Cfg.scaleLr (η : ℝ) : Cfg := { c with lr := fun g => η * c.lr g }

/-- (G2) The maximal update is attained. At the witness, for every T there is η₀ > 0 such that for every base lr
    η ∈ (0, η₀), every step 1..T, layer and head, Σ_p ms(own update) has a positive limit for W_O, W_down, the
    embedding (ΔE x_p), the final gain and the readout (ΔR z_p / n). Verifies: the engine's maximal-update desideratum
    (recipe 3: each update moves its layer's output by Θ(1)) for these groups under the exponents of `derive_for` +
    `parameterize` on `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM, i.e. the lr and eps exponents
    are not too small. Does not verify: η ≥ η₀ (positivity can fail at isolated η, plan §2.3), W_Q / W_K (G3), W_V,
    W_up, the block gains (`FeatureLearningStretchStatement`), the Θ(1/L) size per block (fixed L, plan §1.4). -/
def FeatureLearningStatement : Prop :=
  ∀ c : Cfg, Witness c → ∀ T : ℕ, ∃ η₀ > 0, ∀ η, 0 < η → η < η₀ → ∀ t < T,
    (∀ l h, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.mat (.o l h)) t)) ∧
    (∀ l, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.mat (.down l)) t)) ∧
    ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) .embed t) ∧
    ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) .gainF t) ∧
    ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) .readout t)

/-- (G2, stretch) The same as `FeatureLearningStatement` for W_V, W_up and the attention / MLP norm gains, whose
    gradients reach them through a transposed use (W_Oᵀ, W_downᵀ, plan §3.4 E). Same verification target. -/
def FeatureLearningStretchStatement : Prop :=
  ∀ c : Cfg, Witness c → ∀ T : ℕ, ∃ η₀ > 0, ∀ η, 0 < η → η < η₀ → ∀ t < T,
    (∀ l h, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.mat (.v l h)) t)) ∧
    (∀ l, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.mat (.up l)) t)) ∧
    (∀ l, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.gainA l) t)) ∧
    ∀ l, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.gainM l) t)

/-- (G3) W_Q, W_K and the attention pattern do not move at step 1. Under `Reg` only, at every lr, in every layer and
    head: the step-1 own updates of W_Q and W_K vanish (Σ_p ms → 0), the step-1 scores → 0 and the step-1 attention
    weights → causal-uniform (1/(p+1) on keys q ≤ p). The step-0 loss gradient at the attention weights is odd under
    R → −R while V is even, so it vanishes in the limit and Adam (ε > 0) maps it to a vanishing update (plan §2.1).
    Verifies: where the engine's maximal-update envelope for W_Q / W_K is NOT attained at step 1 (its stated
    alignment fails there); W_Q / W_K at step ≥ 2 are open (plan §5). -/
def QKStep1Statement : Prop :=
  ∀ c : Cfg, Reg c → ∀ l h,
    CvP (law c) (ownMs c (.mat (.q l h)) 0) 0 ∧
    CvP (law c) (ownMs c (.mat (.k l h)) 0) 0 ∧
    ∀ p q, CvP (law c) (fun _ θ => ((netW θ 1).fwd l).sc h p q) 0 ∧
      CvP (law c) (fun _ θ => ((netW θ 1).fwd l).P h p q) (if q ≤ p then 1 / ((p : ℝ) + 1) else 0)

end TensorEngine.Programs.Transformer
