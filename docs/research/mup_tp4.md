# Tensor Programs IV — Feature Learning in Infinite-Width Neural Networks (μP)

## Citation
- Greg Yang, Edward J. Hu. *Feature Learning in Infinite-Width Neural Networks* (Tensor Programs IV). ICML 2021.
- arXiv:2011.14522 (v3, Jul 2022). Code: github.com/edwardjhu/TP4.
- Scope: SGD only, MLPs in the main text; general architectures sketched in App. C. Adam/adaptive optimizers are
  handled later in TP IVb (Yang & Littwin 2023) and the practical table is in TP V (Yang et al. 2022) — those are
  referenced below as "external" where needed, not derived in this paper.

## Core idea (one paragraph)
Parameterize every weight tensor by three width exponents (a, b, c): a multiplier n^{-a}, an init std n^{-b}, and a
global SGD learning rate n^{-c}. Require (i) stability: activations Θ(1) at init and O(1) during training, logits O(1);
(ii) nontriviality: the function changes in O(1) training time. Inside that polyhedron, the dynamics are one of exactly
two kinds ("Dynamical Dichotomy"): either features evolve (feature-learning limit, r = 0) or the network is a kernel
machine (kernel regime, r > 0) — never both. SP and NTP are kernel regimes once LR is set small enough to be stable.
μP is the unique stable abc-parameterization in which **every** weight is "updated maximally" (its update contributes
Θ(1) to its layer output) and the readout is also "initialized maximally". The infinite-width limit of any abc-param
is computed mechanically by writing training as a Tensor Program and applying the Master Theorem: every vector has
~iid coordinates, inner products of correlated vectors obey a Law of Large Numbers (sum ~ n), products with fresh
Gaussian matrices obey a CLT (sum ~ √n).

## Notation
- MLP: h¹ = W¹ξ, x^l = φ(h^l), h^{l+1} = W^{l+1} x^l, f = W^{L+1} x^L. Input dim d and output dim fixed; width n → ∞.
- W^l = n^{-a_l} w^l, w^l ~ N(0, n^{-2 b_l}), SGD LR = η n^{-c}.
- "v has coordinate size Θ(n^α)" means ‖v‖²/n = Θ(n^{2α}) (RMS convention — the same RMS convention used by all later papers).

## The exact rules

### abc values of known parameterizations (paper Table 1)
| param | a_1 | a_l (2..L) | a_{L+1} | b_1 | b_l (2..L) | b_{L+1} | c | r |
|---|---|---|---|---|---|---|---|---|
| SP (PyTorch fan-in init) | 0 | 0 | 0 | 0 | 1/2 | 1/2 | 1 (needed for stability) | 1/2 |
| NTP | 0 | 1/2 | 1/2 | 0 | 0 | 0 | 0 | 1/2 |
| MFP (L=1 only) | 0 | – | 1 | 0 | – | 0 | −1 | 0 |
| **μP** | **−1/2** | **0** | **1/2** | **1/2** | **1/2** | **1/2** | **0** | **0** |

For all four: 2a_{L+1}+c = 1 and a_{L+1}+b_{L+1}+r = 1 (both readout conditions tight). SP with LR Θ(1) is unstable
(logits blow up like n^{1−c} after one step); SP/NTP stable ⇒ kernel regime.

### Symmetry (Eq. 5) — the key reparameterization identity for SGD
For any θ: (a_l, b_l) → (a_l + θ, b_l − θ) together with a per-layer LR exponent c_l → c_l − 2θ leaves the training
trajectory of f invariant. (Gradient w.r.t. w scales by n^{-θ}; ΔW = n^{-a}Δw picks up n^{-2θ}.)
- For **Adam-type** (scale-invariant) updates the compensating LR shift is c_l → c_l − θ (only one factor, because the
  update does not depend on gradient magnitude) — this is from TP IVb, not this paper, but the engine must encode
  the optimizer-dependent symmetry. Also Adam ε must shift by n^{-θ} (it lives in gradient units).

### Stability characterization (Thm 3.3) — inequalities on (a, b, c)
Define r := min(a_{L+1}+b_{L+1}, 2a_{L+1}+c) + c − 1 + min_{l=1..L} [2a_l + 𝟙(l=1)].
Stable iff
1. init: a_1 + b_1 = 0; a_l + b_l = 1/2 for l ∈ [2, L]; a_{L+1} + b_{L+1} ≥ 1/2.
2. features don't blow up: r ≥ 0.
3. logits don't blow up: 2a_{L+1} + c ≥ 1 and a_{L+1} + b_{L+1} + r ≥ 1.
- Nontrivial (Thm 3.4) iff a_{L+1}+b_{L+1}+r = 1 **or** 2a_{L+1}+c = 1.
- Feature learning ⇔ feature-kernel evolution ⇔ r = 0 (Thm 3.6). Kernel regime ⇔ r > 0 (Thm 3.8).
- Corollary 3.10: in any feature-learning limit, f_0 → 0 at init (readout is "too small" at init — why μP zero-init of
  the readout is harmless / common).

### Per-layer maximal update (Prop 5.3, 5.5, Thm 5.6)
- Per hidden/input layer l: r_l := min(a_{L+1}+b_{L+1}, 2a_{L+1}+c) + c − 1 + 2a_l + 𝟙(l=1).
  W^l is updated maximally (ΔW^l x^{l−1} = Θ(1)) iff r_l = 0. r = min_l r_l.
- Readout: updated maximally iff 2a_{L+1}+c = 1; initialized maximally iff a_{L+1}+b_{L+1}+r = 1.
- μP: all r_l = 0, readout both updated and initialized maximally. Unique stable abc with this property.

### Derivation of r_l (heuristic, Sec 5.3) — the core "propagation" rule
- One step: ΔW = −η n^{-c} n^{-2a} dh xᵀ (outer product of backprop signal and input).
- Next forward pass contributes ΔW x̃ = −η n^{1−c−2a} (xᵀx̃ / n) dh. xᵀx̃/n → R ≠ 0 by LLN because x and x̃ are
  **correlated** (same weights produced them) — this is the "alignment" assumption: ΔW's row space aligns with the
  incoming activations ⇒ factor n (not √n).
- dh has the size of the last-layer weights: Θ(n^{-(a_{L+1}+b_{L+1})} + n^{-(2a_{L+1}+c)}) (init term + updated term).
- So ΔW x̃ = Θ(n^{-r_l}); the first layer gets the extra 𝟙(l=1) because its input dim is fixed (xᵀx̃ is Θ(1), not Θ(n)).

### μP in "multiplier-free" form (apply the SGD symmetry to set every a = 0)
| tensor | init variance | SGD LR |
|---|---|---|
| input weights W¹ (fan-in fixed) | Θ(1) | Θ(n) |
| input/hidden biases | Θ(1) | Θ(n) (App C.1: a_b = −1/2, b_b = 1/2) |
| hidden weights | 1/n | Θ(1) |
| output weights | 1/n² | Θ(1/n) |
| output bias | Θ(1) | Θ(1) (a = b = 0) |
Equivalent to the multiplier form: input multiplier √n with var 1/n; output multiplier 1/√n with var 1/n; c = 0.
(This matches the later "η ∝ fan_out/fan_in for SGD" rule of the preconditioned-optimizer paper.)

### General architectures (App C.1)
- Every tensor gets its own (a_W, b_W); b_W = 1/2 always; c = 0.
- p_W := lim log_n #(W) ∈ {0, 1, 2} (number of width-scaling dims).
- Non-output tensors: a_W = −1 + p_W/2 ⇒ matrices (p=2): a = 0; vectors/biases/input weights (p=1): a = −1/2;
  fully fixed-size tensors (p=0): a = −1.
- Output weight matrix (output dim fixed): a_W = 1/2. Output bias: a_W = 0.
- Uniqueness statement generalizes: μP is the unique stable abc with all tensors updated maximally and all readouts
  initialized maximally. (Attention's 1/d_head logit scaling is from TP V, not here.)

## Assumptions the derivation relies on (→ engine config knobs)
1. **Width-only limit**: depth L, batch size, number of steps t all Θ(1) in n. Training time independent of width.
   (knob: `time_regime = "finite_steps"`)
2. **First-step/one-sample sufficiency**: the exponents derived from step 1 with batch 1 persist for all t = O(1)
   (proved via Master Theorem). Batch size is generalized "straightforwardly" (footnote 16).
3. **Alignment / LLN**: updates are correlated with the current activations, so ΔW x sums coherently (factor n); fresh
   random matrices act CLT-like (factor √n). This dichotomy (LLN vs CLT per contraction) is the atomic rule.
4. **Nonlinearity**: classification theorems need tanh or smooth-ReLU (σ-gelu) (Assumption 3.1); for linear φ the
   dichotomy fails. Limit derivation only needs pseudo-Lipschitz φ with polynomially bounded weak 2nd derivative.
5. **No exact cancellation** of terms of equal order (generic position).
6. **Gaussian iid init** (or pseudo-Lipschitz images of Gaussians). Mean-field-style 1/n² inits of middle layers
   are "stuck".
7. **Loss**: C¹ in the prediction; loss derivative χ = Θ(1) (holds since f = O(1)).
8. Optimizer = SGD (vanilla). Adam/momentum/wd not treated here.

## What the engine must encode to reproduce this paper
- **Scale algebra**: every tensor/edge carries an exponent vector over the scaling axes (here only n). Quantities:
  forward RMS of activations, backward RMS of gradients (dh), RMS of parameter, RMS of update.
- **Primitive: dense contraction y = W x over a width-scaling dim k**:
  - W independent of x (init): y_RMS = W_RMS · x_RMS · √k (CLT).
  - W correlated with x (update ΔW built from x, or readout after training): y_RMS = ΔW_RMS · x_RMS · k (LLN).
  - Contraction over a fixed dim: factor 1 (this is the 𝟙(l=1) term).
- **Primitive: elementwise nonlinearity**: preserves the exponent (Θ(1) in, Θ(1) out), backward multiplies by φ'(h) = Θ(1).
- **Primitive: multiplier** n^{-a}: adds −a to forward exponent and to the backward gradient wrt the stored param.
- **Optimizer rule (SGD)**: Δw = −η n^{-c} ∇_w L; ∇_w L = n^{-a} · (dh ⊗ x) ⇒ ΔW = n^{-a}Δw.
- **Constraints to solve**: activations at init Θ(1) (b from CLT), logits O(1), each ΔW^l x Θ(1) (maximal), readout
  update Θ(1) (maximal), readout init as large as allowed. This is a small linear program over exponents; μP is the
  vertex where every "update maximally" constraint is tight.
- **Gauge fixing**: the (a, b, c) symmetry means the LP has a 1-D family per tensor; the engine must pick a gauge
  (e.g. "no multipliers", "unit init" as in u-μP, or "global LR") and report the family.
- **Classification output**: compute r and r_l so the engine can label a user's parameterization as unstable / kernel /
  feature-learning, and name which layers are under-updated (r_l > 0) — useful diagnostics.

## Empirical claims worth reproducing (validation targets)
- Max stable LR: SP ∝ 1/width, μP ∝ Θ(1) (2-hidden-layer ReLU MLP, CIFAR-10, square loss; widths are not stated in
  the TeX, `docs/papers/tp4.md:460`).
- SP after one step with LR Θ(1): logits grow like Θ(n) (with LR 1/√n: Θ(√n)) — easy unit test of the scale engine.
- NTK features: ‖Δx‖_RMS = Θ(n^{-1/2}) after O(1) steps; μP: Θ(1).
- Word2Vec (text8) and Omniglot MAML: μP infinite-width limit (computed exactly for linear 1-hidden-layer nets via
  the (d+d_o)-dimensional "diagonal init" reduction) beats NTK/GP and finite-width nets; finite width approaches the
  μP limit as width grows ("wider is better" under μP).
- Linear 1-hidden-layer μP limit reduces to a width-(d + d_o) network with diagonal init (Thm D.1) — exact reference
  solution to test an infinite-width simulator.

## Limitations / hand-waving / disagreements
- SGD only; Adam's different symmetry and ε handling come from TP IVb. Complete(d)P/CompleteP rely on TP IVb for
  ε "matching the gradient scale".
- Only O(1) training time; says nothing about token-horizon or batch scaling (addressed by SDE rules in Complete(d)P).
- Only width; depth is Θ(1). Residual depth scaling (α ∈ [1/2, 1]) comes from TP VI / Bordelon et al. / CompleteP.
- Classification theorems require specific nonlinearities; results for ReLU are via a smooth approximation.
- "Maximal" is defined per step in the n→∞ sense; at finite width and late training the relevant scale can drift
  (the preconditioned-optimizer paper shows this for high-stable-rank updates; GQA-μP shows RMS-of-activation
  coordinate checks can pass while spectral conditions fail).
- Batch-size >1 and momentum declared "straightforward" but not derived here.
- App C.1 rules are stated, not proved in detail for attention; the attention 1/d scaling is external (TP V).
