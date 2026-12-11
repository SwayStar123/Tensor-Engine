/- The L-layer pre-norm transformer: its hyperparameters, parameter groups, the per-group Adam
   gauge and the regularity hypotheses of the width limit. The network itself is `Transformer/Net.lean`.

   Lean gauge of the engine's ADAM rules for `deep_transformer(qk_norm=False, scale_heads=False)` (`derive_for` +
   `parameterize`): every n × n matrix W = √n W̃ has iid N(0, 1) entries and multiplier 1/√n, the readout
   R = n R̃ has iid N(0, 1) entries and multiplier 1/n, the embedding has iid N(0, 1) entries and multiplier 1, gains
   start at 1. Width-n learning rates and epsilons are `lrN` and `epsN` of the base constants `lr g`, `eps g`. -/
import TensorEngine.Proofs.Programs.Adam.Defs

noncomputable section

namespace TensorEngine.Programs.Transformer

/-- The trained n × n matrices: per layer l and head h, W_Q, W_K, W_V, W_O; per layer, the MLP's up and down. -/
inductive Mat (L H : ℕ) : Type
  | q (l : Fin L) (h : Fin H)
  | k (l : Fin L) (h : Fin H)
  | v (l : Fin L) (h : Fin H)
  | o (l : Fin L) (h : Fin H)
  | up (l : Fin L)
  | down (l : Fin L)
  deriving DecidableEq, Fintype

/-- The parameter groups, each with its own lr and epsilon: the embedding, a matrix, the attention / MLP norm gain of
    layer l, the final norm gain and the readout. -/
inductive Group (L H : ℕ) : Type
  | embed
  | mat (m : Mat L H)
  | gainA (l : Fin L)
  | gainM (l : Fin L)
  | gainF
  | readout
  deriving DecidableEq

/-- The hyperparameters: depth L, heads H, positions S, input dimension d, outputs O, the inputs x_p, the losses
    ℓ_p (`loss p f` at the output vector f) and their derivatives ℓ_p' (`dl p f`, the gradient of ℓ_p at f), the activation and its derivative, the
    base residual constant c₀ (factor c₀/L), the norm epsilon, Adam's β's and each group's base lr and epsilon. Weight
    decay is not modelled. -/
structure Cfg where
  L : ℕ
  H : ℕ
  S : ℕ
  d : ℕ
  O : ℕ
  x : Fin S → Fin d → ℝ
  loss : Fin S → (Fin O → ℝ) → ℝ
  dl : Fin S → (Fin O → ℝ) → Fin O → ℝ
  act : ℝ → ℝ
  dact : ℝ → ℝ
  c₀ : ℝ
  εN : ℝ
  β₁ : ℝ
  β₂ : ℝ
  lr : Group L H → ℝ
  eps : Group L H → ℝ

namespace Cfg

variable (c : Cfg)

/-- The residual factor c₀/L (engine: `res_attn` = `res_mlp` = L^-1). -/
def res : ℝ := c.c₀ / c.L

/-- Width-n learning rates in the Lean gauge, from the engine's lr exponents:
    - embedding: η (lr n^0);
    - matrix: η/√n (lr n^-1 on W̃ = W/√n);
    - gains: η (lr n^0);
    - readout: η (lr n^-1 on R̃ = R/n). -/
def lrN (n : ℕ) : Group c.L c.H → ℝ
  | .mat m => c.lr (.mat m) / Real.sqrt n
  | g => c.lr g

/-- Width-n epsilons in the Lean gauge, from the engine's eps exponents (ε tracks the gradient, which this gauge
    divides by √n for a matrix and by n for the readout):
    - embedding: ε/n (eps n^-1);
    - matrix: ε/(L n √n) (eps L^-1 n^-1);
    - attention / MLP gains: ε/(L n) (eps L^-1 n^-1);
    - final gain: ε/n (eps n^-1);
    - readout: ε/n (eps n^0). -/
def epsN (n : ℕ) : Group c.L c.H → ℝ
  | .mat m => c.eps (.mat m) / (c.L * n * Real.sqrt n)
  | .gainA l => c.eps (.gainA l) / (c.L * n)
  | .gainM l => c.eps (.gainM l) / (c.L * n)
  | g => c.eps g / n

/-- Group g's Adam hyperparameters at width n for `AttentionAdam.matrixStep`, which reads β₁, β₂ and ε (its lr is an
    explicit argument). -/
def adam (n : ℕ) (g : Group c.L c.H) : AdamMlp.Cfg :=
  ⟨c.act, c.dact, fun _ => 0, 0, c.β₁, c.β₂, c.epsN n g⟩

/-- The base lrs η · r_g. -/
def scaleLr (η : ℝ) : Cfg := { c with lr := fun g => η * c.lr g }

end Cfg

variable (c : Cfg)

/-- The regularity hypotheses of the width limit: ℓ_p' Lipschitz, act Lipschitz, act' bounded and
    Lipschitz, εN > 0, 0 < β₂ < 1, every group epsilon > 0. The lrs and c₀ are arbitrary. -/
structure Reg : Prop where
  dl : ∀ p, ∃ K, LipschitzWith K (c.dl p)
  act : GenX.Lip c.act
  dact : GenX.Lip c.dact
  dactB : ∃ B, ∀ z, |c.dact z| ≤ B
  εN : 0 < c.εN
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  eps : ∀ g, 0 < c.eps g

end TensorEngine.Programs.Transformer
