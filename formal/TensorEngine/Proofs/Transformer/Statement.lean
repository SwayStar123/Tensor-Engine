/- The end-goal statements about the executed transformer of `Transformer/Net.lean` trained by the shipped Adam, under
   the network's own initialization (embedding, matrices and readout iid N(0, 1), gains 1, zero Adam moments):
   (G1) the width limit exists (`LimitStatement`, proved by `transformer_adam_limit`), (G2) positive own updates below
   a base lr η₀ at the witness for every group but W_Q / W_K (γ_A only when H ≥ 1) (`FeatureLearningStatement`,
   `transformer_adam_feature_learning`), (G3) W_Q / W_K and the attention pattern do not move at step 1
   (`QKStep1Statement`, `transformer_adam_qk_step1_law`). The witness: `Witness.lean`. -/
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Transformer.Net
import TensorEngine.Proofs.Transformer.Witness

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

/-- (G1) The width limit exists: under `Reg` only, at every step the outputs, scores, attention weights, ms of the
    stream and of every group's own update, and every degree-1 pseudo-Lipschitz field average converge in probability.
    Verifies that the engine's init, lr, residual and score factors are not too large (fixed L); ε > 0 at its exponent
    is a hypothesis (`Reg`). With G2 this gives Θ(1) for the G2 groups only. -/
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

/-- (G2) At the witness (`Witness`: squared, logistic or softmax cross-entropy loss), for every T there is a
    non-constructive η₀ > 0 (depending on T and the config) such that for η ∈ (0, η₀) and t < T, every group but W_Q /
    W_K (γ_A when H ≥ 1) has an own update whose Σ_p ms has a positive limit. Verifies the lr exponents are not too
    small and the ε exponents not too large (lower side), for these groups; the steps ≥ 2 follow from step 1 by
    continuity in η (at η → 0 every step's Adam direction is the step-1 direction). -/
def FeatureLearningStatement : Prop :=
  ∀ c : Cfg, Witness c → ∀ T : ℕ, ∃ η₀ > 0, ∀ η, 0 < η → η < η₀ → ∀ t < T,
    (∀ l h, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.mat (.o l h)) t)) ∧
    (∀ l h, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.mat (.v l h)) t)) ∧
    (∀ l, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.mat (.down l)) t)) ∧
    (∀ l, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.mat (.up l)) t)) ∧
    ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) .embed t) ∧
    (0 < c.H → ∀ l, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.gainA l) t)) ∧
    (∀ l, ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) (.gainM l) t)) ∧
    ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) .gainF t) ∧
    ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η) .readout t)

/-- (G3) Under `Reg`, at every lr: step-1 W_Q / W_K own updates and scores → 0, weights → causal-uniform. A width limit
    at fixed ε₀: the step-1 W_Q / W_K gradient is at the init (incoherent, ~n^-1/2 smaller) scale, below the training
    scale the engine's ε rule tracks (`gradient_scale = TRAINING`, `ATTEND_BACKWARD_PROBS`), so Adam damps it. Heuristic
    estimate (not proved): the normalised update is ~ C/(ε₀ √n), C = O(1), so the statement binds only for n ≳ (C/ε₀)²,
    astronomically large at the default ε₀ = 1e-12; at practical widths the step-1 update is plausibly sign-like. -/
def QKStep1Statement : Prop :=
  ∀ c : Cfg, Reg c → ∀ l h,
    CvP (law c) (ownMs c (.mat (.q l h)) 0) 0 ∧
    CvP (law c) (ownMs c (.mat (.k l h)) 0) 0 ∧
    ∀ p q, CvP (law c) (fun _ θ => ((netW θ 1).fwd l).sc h p q) 0 ∧
      CvP (law c) (fun _ θ => ((netW θ 1).fwd l).P h p q) (if q ≤ p then 1 / ((p : ℝ) + 1) else 0)

end TensorEngine.Programs.Transformer
