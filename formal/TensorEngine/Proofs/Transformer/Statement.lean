/- The end-goal statements of task 44 (plan §1.3) about the executed transformer of `Transformer/Net.lean` trained
   by the shipped Adam, under the network's own initialization (embedding, matrices and readout iid N(0, 1), gains 1,
   zero Adam moments): (G1) the width limit exists, (G2) the maximal update is attained below a base lr η₀ for W_O,
   W_down, E, γ_F and R, (G3) W_Q / W_K and the attention pattern do not move at step 1. Definitions, and that the
   witness is regular (`Witness.reg`); the proofs are later items of the plan (§4). -/
import TensorEngine.Proofs.Transformer.Net
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Programs.General.X.YLogistic
import TensorEngine.Proofs.Coefficients.ActSups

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
    (1/n) Σ_i F(fields_i) of the width-n fields (`Fld`, forward and n-scaled backward) at any steps. The scalar
    conjuncts except the own-update ms follow from the field averages. Verifies the upper side of the exponents of
    `derive_for` + `parameterize` on `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM: per-group init,
    lr and eps, residual L^-1 and scores n^-1 are not too large for the executed network trained by the shipped Adam
    (a finite limit also holds for too-small exponents; Θ(1) is G1 with G2). Does not verify any depth scaling (L is
    fixed: the L^-1 of the residual and the epsilons are constants here, plan §1.4). -/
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

/-- The feature-learning witness (plan §1.3): orthonormal inputs (so d ≥ S), act gelu or tanh with dact its executed
    VJP at dy = 1, a squared or logistic loss with some nonzero label (so S, O ≥ 1), c₀ ≠ 0, εN > 0, 0 ≤ β₁ < 1,
    0 < β₂ < 1, every epsilon and every base lr (the lr ratios r_g of `Cfg.scaleLr`) positive; L and H arbitrary. -/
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

/-- (G2) The maximal update is attained below η₀. At the witness, for every T there is η₀ > 0, depending on T and
    the whole config (L, H, S, inputs, loss, ε's, β's, lr ratios), such that for every base lr η ∈ (0, η₀), every step
    1..T, layer and head, Σ_p ms(own update) has a positive limit (of order η² there) for W_O, W_down, the embedding
    (ΔE x_p), the final gain and the readout (ΔR z_p / n). The per-layer content is W_O and W_down; E, γ_F and R are
    top-of-network facts (the readout's positivity does not involve the blocks). Own updates, not stream movement:
    the stream moves by Θ(1) through the trained embedding alone. Verifies the lower side of the exponents of
    `derive_for` + `parameterize` on `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM: the lr exponents
    are not too small and the eps exponents not too large (the maximal-update desideratum, recipe 3; the upper side is
    G1). Does not verify: η ≥ η₀ (positivity can fail at isolated η, plan §2.3), W_Q / W_K (G3), W_V, W_up, the block
    gains (`FeatureLearningStretchStatement`), the Θ(1/L) size per block (fixed L, plan §1.4). -/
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
    weights → causal-uniform (1/(p+1) on keys q ≤ p). Mechanism (plan §2.1): under R → −R the step-0 backward is odd
    and V even, so dP₀ = ⟨∂L/∂A, V⟩ → 0 and Adam (ε > 0) gives a vanishing Q / K update; then under
    W_Q^{lh} → −W_Q^{lh} the step-1 query is odd and the key even, so s₁ → 0. Verifies where the engine's W_q / W_k
    rules rest on a failing assumption at step 1: `Assumptions.activation_alignment` = ALIGNED (dq · k adds
    coherently) and the stated "tested-use noncancellation" (here the aggregate gradient is 0). Step ≥ 2 is open
    (plan §5). -/
def QKStep1Statement : Prop :=
  ∀ c : Cfg, Reg c → ∀ l h,
    CvP (law c) (ownMs c (.mat (.q l h)) 0) 0 ∧
    CvP (law c) (ownMs c (.mat (.k l h)) 0) 0 ∧
    ∀ p q, CvP (law c) (fun _ θ => ((netW θ 1).fwd l).sc h p q) 0 ∧
      CvP (law c) (fun _ θ => ((netW θ 1).fwd l).P h p q) (if q ≤ p then 1 / ((p : ℝ) + 1) else 0)

/-! ### The witness is regular -/

/-- A map acting coordinatewise by Lipschitz maps is Lipschitz (sup norm). -/
lemma lipschitzWith_coord {O : ℕ} {g : Fin O → ℝ → ℝ} (hg : ∀ o, GenX.Lip (g o)) :
    ∃ K, LipschitzWith K fun (f : Fin O → ℝ) o => g o (f o) := by
  choose L hL0 hL using hg
  have hs : 0 ≤ ∑ o, L o := Finset.sum_nonneg fun o _ => hL0 o
  refine ⟨(∑ o, L o).toNNReal, LipschitzWith.of_dist_le_mul fun f f' => ?_⟩
  rw [Real.coe_toNNReal _ hs]
  refine (dist_pi_le_iff (mul_nonneg hs dist_nonneg)).2 fun o => ?_
  rw [Real.dist_eq]
  calc |g o (f o) - g o (f' o)| ≤ L o * |f o - f' o| := hL o _ _
    _ ≤ L o * dist f f' := by
        rw [← Real.dist_eq]
        exact mul_le_mul_of_nonneg_left (dist_le_pi_dist f f' o) (hL0 o)
    _ ≤ (∑ o, L o) * dist f f' :=
        mul_le_mul_of_nonneg_right (Finset.single_le_sum (fun o _ => hL0 o) (Finset.mem_univ o)) dist_nonneg

/-- ℓ'(y, ·) of a witness loss is Lipschitz. -/
lemma Loss.lip (ℓ : Loss) (y : ℝ) : GenX.Lip (ℓ.deriv y) := by
  cases ℓ
  · exact ⟨1, zero_le_one, fun a b => by simp [Loss.deriv]⟩
  · exact GenX.lip_ylogistic y

/-- The witness satisfies the hypotheses of the width limit (G1). -/
theorem Witness.reg {c : Cfg} (hw : Witness c) : Reg c := by
  obtain ⟨ℓ, y, -, hdl⟩ := hw.loss
  have hact : GenX.Lip c.act ∧ GenX.Lip c.dact ∧ ∃ B, ∀ z, |c.dact z| ≤ B := by
    rcases hw.act with ⟨ha, hd⟩ | ⟨ha, hd⟩
    · obtain ⟨-, hb, hl⟩ := Coefficients.gelu_sups
      rw [ha, funext hd]
      exact ⟨⟨5 / 4, by norm_num, Gelu.gelu_lipschitz⟩, ⟨4 / 5, by norm_num, hl⟩, ⟨5 / 4, hb⟩⟩
    · obtain ⟨hder, hb, hl⟩ := Coefficients.tanh_sups
      rw [ha, funext hd]
      exact ⟨⟨1, zero_le_one, Gelu.abs_sub_le_of_deriv' hder hb⟩, ⟨4 / 5, by norm_num, hl⟩, ⟨1, hb⟩⟩
  refine ⟨fun p => ?_, hact.1, hact.2.1, hact.2.2, hw.εN, hw.β₁.1, hw.β₁.2, hw.β₂.1, hw.β₂.2, hw.eps⟩
  rw [hdl]
  exact lipschitzWith_coord fun o => ℓ.lip (y p o)

end TensorEngine.Programs.Transformer
