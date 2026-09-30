# μnit Scaling (μS): Simple and Scalable FP8 LLM Training

## Citation
- Title: *μnit Scaling: Simple and Scalable FP8 LLM Training*
- Authors: Saaketh Narayan, Abhay Gupta, Mansheej Paul, Davis Blalock (Databricks Mosaic Research)
- arXiv:2502.05967v3 [cs.LG], 5 Jun 2025; ICML 2025 (PMLR 267).
- Stack: MosaicML LLMFoundry / Composer / Streaming; Triton kernel fusing clip + FP8 cast + transpose.

## Core idea (one paragraph)
μS is a stripped-down u-μP designed for *all* hidden linear layers to run in FP8 with *static* scales and
no dynamic (amax) scaling, at 1B–13B scale, with only three HPs (η, λ, τ). It keeps the unit-scaling
gauge of u-μP (unit-variance init, 1/sqrt(fan_in) static multiplier in each hidden matmul, μP-derived
LR scaling 1/sqrt(fan_in) for hidden weights via abc-symmetry) but replaces the delicate parts of u-μP
(per-op fitted scale constants, τ_l running schedules, many α HPs, 1/sqrt(fan_out) embedding LR) with
blunt architectural invariants: **Res-Post-LayerNorm** (the norm is the *last* op of each residual branch)
plus a **fixed variance-preserving residual mix** x ← sqrt(1−τ)·x + sqrt(τ)·branch. This makes the residual
stream exactly unit-variance *throughout training*, not just at init, which is what u-μP lacked and why
u-μP had to keep "critical" matmuls in BF16. The paper also gives a first-principles analysis of why
softmax attention outputs lose variance with sequence position (~1/k) and why real text breaks the iid fix.

## Exact rules and formulas

### Table 1 — components of μS
| Modification | Rule |
|---|---|
| Linear layer scaling | static 1/sqrt(fan_in) applied in **both** fwd and bwd pass; LM head uses 1/fan_in (μP readout) |
| Res-Post-LayerNorm | LayerNorm is the last op in each residual branch, not the first |
| "Fixed" residual | fixed constant τ, x_{l+1} = sqrt(1−τ)·x_l + sqrt(τ)·f(x_l) (Eq. 11) |
| Unit-variance init | all linear weights ~ variance 1 |
| FP8 hidden layers | E4M3 weights & activations, E5M2 gradients; clip BF16 to FP8 max before cast; embedding table and LM head stay BF16 |
| LR (η) scaling | η constant for input & output layers; hidden η_new = η_base · sqrt(d_base)/sqrt(d_new) |
| Weight decay (λ) | fully decoupled WD (not multiplied by η); optimal λ constant with width |

### Table 2 — μS scaling rules (Adam-like optimizers)
| | Input layer | Final layer | Hidden layers |
|---|---|---|---|
| Init var | 1 | 1 | 1 |
| Output multiplier | 1 | 1/fan_in | 1/sqrt(fan_in) |
| Adam-like LR | 1 | 1 | 1/sqrt(fan_in) |
(LayerNorm params: constant LR.) Compare u-μP: identical except u-μP input LR = η/sqrt(fan_out),
u-μP has fitted attention / SwiGLU / CE scale factors, depth factors, and uses forward-scale constraints
with a separate 1/sqrt(fan_out) backward scale for the output layer.

### Derivation of the LR rule via abc-symmetry (Eq. 13–17)
W_0 ~ N(0, b²);  Y = a·X W_t;  W_{t+1} = W_t + c·Φ_t(∇L_0..∇L_t).
For Adam-like Φ, invariant under a ← aθ, b ← b/θ, c ← c/θ.
μP hidden: a=1, b=1/sqrt(fan_in), c=1/fan_in. Choose θ = 1/sqrt(fan_in):
  a = 1/sqrt(fan_in),  b = 1,  c = 1/sqrt(fan_in).
So once init var = 1 and output mult = fan_in^{-1/2} are fixed (unit scaling), the LR exponent −1/2 is
"uniquely determined" (App. A.1.1). Transfer: η_new = η_base·sqrt(d_base/d_new) for hidden only.

### Attention variance analysis (Prop. 2.1, Eq. 2–8, App. A.2)
Setting: x ∈ R^k with x_i iid N(0,1) (logits), V ∈ R^{k×m} with independent entries, μ_V=0, σ_V²=1;
s = softmax(x), a = sᵀV.
- n_i = e^{x_i} lognormal: μ_n = e^{1/2}, σ_n² = e(e−1); d = Σ n_j: μ_d = k e^{1/2}, σ_d² = k e(e−1);
  Cov[n_i, d] = σ_n² = e(e−1) (App. A.2: cross terms vanish by independence).
- Delta-method (first-order Taylor for ratio n/d):
  μ_s = 1/k (exact, since Σ s = 1);
  σ_s² ≈ σ_n²/μ_d² + μ_n²σ_d²/μ_d⁴ − 2 μ_n Cov[n,d]/μ_d³ = (e−1)/k² − (e−1)/k³.
- μ_a = 0; σ_a² = Σ_i (σ_s²σ_V² + σ_s²μ_V² + σ_V²μ_s²) = e/k − (e−1)/k² ≈ 1/k for k ≫ 1.
- Causal mask: token at position k attends over k logits ⇒ output variance ∝ 1/k, decaying along sequence.
- Square-root softmax fix: for independent V rows, Var(Σ c_i V_i) = Σ c_i² v_i = ‖c‖²; with c_i = sqrt(s_i),
  ‖c‖² = Σ s_i = 1 ⇒ variance-preserving. (Paper's Eq. 8 writes ‖c‖₂ where ‖c‖₂² is meant — harmless typo.)
  Attention_sqrt(Q,K,V) = sqrt(softmax(QKᵀ/sqrt(d_k))) V   (Eq. 9).
- Empirics (Fig. 2): standard attention σ decays with position but *more slowly* than predicted; sqrt-softmax
  σ *grows* with position in real data (predicted flat). Cause: value tokens in text are strongly correlated
  (repeated tokens; Fig. 3 cosine similarity), so the iid assumption fails; the effect is input-dependent.
- Resolution adopted: **not** sqrt-softmax; instead Res-Post-LN normalizes each branch output so the
  residual stream sees unit variance regardless of position/correlation.

### Residual schemes (Eq. 10–12)
- standard:     x_{l+1} = x_l + f(x_l)
- fixed(τ):     x_{l+1} = sqrt(1−τ)·x_l + sqrt(τ)·f(x_l)
- running-mean: x_{l+1} = sqrt(l/(l+1))·x_l + sqrt(1/(l+1))·f(x_l)
All weighted sums satisfy a² + b² = 1 (variance-preserving for independent unit-variance inputs).
Fixed > running-mean > standard for 100-layer models (Fig. 5, τ = 0.1). With Res-Post-LN, f(x_l) = LN(g(x_l))
has unit RMS exactly (per token), so the stream stays unit-variance to the extent x_l and f(x_l) decorrelate.
Contribution of the embedding after L merges (in variance): (1−τ)^L; branch l contributes τ(1−τ)^{L−l}
(exponential recency weighting). Running-mean gives equal weight 1/(L+1) to every term.

### τ vs depth (App. A.3, Fig. 9)
Joint sweep of (τ, η, λ), widths 256–2048, depths 20–100, 10.5B tokens, batch 256, seq 4096; "optimal subset"
= within 0.25% of best loss. τ* ≈ 0.3–0.37 at depth 20, ≈ 0.18–0.2 at 40, ≈ 0.17–0.2 at 60, ≈ 0.15 at 80,
≈ 0.1 at 100; independent of width. Used values: depth 4 → τ=0.4; 1B (24 layers) τ=0.3; 3B (32) 0.3;
7B (32) 0.3; 13B (40) 0.2. Observation (mine): τ*·L ≈ 7–10 across depths, i.e. τ* ≈ c/L ⇒ (1−τ)^L ≈ e^{−c}
is roughly depth-invariant — the variance-share analogue of depth-μP's 1/sqrt(L) branch multiplier.

### Lion as "Adam-like" (App. A.4, Eq. 24–26)
Write both as θ_{t+1} = θ_t − η (β₁ m_t + (1−β₁) g_t)/sqrt(s_t), with
s_t^Adam = β₂ v_t + (1−β₂) g_t² + ε,  s_t^Lion = c_t² where c_t = β₁m_t + (1−β₁)g_t (sign(c) = c/sqrt(c²)).
Hence the coordinatewise-normalized TP analysis (TP-V App. J.1.3) applies ⇒ same μP LR exponents.
(All experiments use Lion with fully decoupled WD, cosine to 10%.)

### Training configs (Table 4)
| Model | Params | Tokens | Steps | Batch | Seq | Width | Depth | Heads | τ |
|---|---|---|---|---|---|---|---|---|---|
| 1B | 1.6B | 31.5B | 7.5k | 1024 | 4096 | 2048 | 24 | 16 | 0.3 |
| 3B | 3.0B | 62.9B | 15k | 1024 | 4096 | 2560 | 32 | 20 | 0.3 |
| 7B | 7.3B | 140.0B | 16.7k | 2048 | 4096 | 4096 | 32 | 32 | 0.3 |
| 13B | 13.6B | 260.1B | 31k | 2048 | 4096 | 5120 | 40 | 40 | 0.2 |
~20 tokens/param. Base width 256 for η, λ sweeps (powers of 2). Transfer rules used:
SP: η_new = η_base·d_base/d_new (all layers), λ_new = 0.5 λ_base (their SP heuristic);
μS: hidden η_new = η_base·sqrt(d_base/d_new), other layers η_new = η_base, λ_new = λ_base.

### Activation choice (App. A.7)
FP8 E4M3 underflow of activation outputs: GELU up to ~30% of FFN-down inputs underflow during training,
SiLU ~7%, ReLU ≤ 0.04%. FP8-vs-BF16 loss gap is ~2× larger with GELU/SiLU than ReLU, but GELU gives the
lowest absolute loss, so μS uses GELU. Mechanism: smooth activations produce many tiny negative values
(tail approaching 0 from below) that fall under E4M3's min subnormal.

## Geometric view
- **Same gauge as u-μP**: unit-RMS weights (B=1) + static 1/sqrt(fan_in) multiplier = the hidden matmul is
  a "cosine-like" operator: y_i = sqrt(fan_in)·⟨w_i/‖w_i‖, x/‖x‖⟩ when rows and inputs have RMS 1,
  so output RMS ≈ 1 iff w_i and x are nearly orthogonal (random) — alignment during training raises it.
- **Norms as scale projectors**: Res-Post-LN projects every branch output onto the sphere of radius
  sqrt(d) (per token, affine disabled/enabled aside); the residual update sqrt(1−τ)x + sqrt(τ)u with
  ‖x‖≈‖u‖≈sqrt(d) and x⊥u keeps ‖x_{l+1}‖ ≈ sqrt(d). This is a geodesic-like step on the hypersphere
  of radius sqrt(d) with "angle" arcsin(sqrt(τ)) when u ⊥ x — structurally close to nGPT/hypersphere
  networks, but approximate (no renormalization of the stream itself, so correlation of x and u drifts ‖x‖).
- **Unit scale during training, not just at init**: the only tensors whose scale is actively controlled at
  runtime are branch outputs (via LN); weights and intra-branch activations are still free to drift, but the
  inputs to every branch are the unit-RMS stream. This is the property that makes *all* hidden layers FP8-able.
- **FP8 geometry**: E4M3 range ~[2^-9 subnormal, 448]; E5M2 ~[2^-16, 57344]. Unit RMS puts the bulk in the
  high-resolution middle; remaining failure modes are tails: outliers (clip to max instead of inf/NaN) and
  near-zero mass from smooth activations (underflow).
- **Optimizer geometry**: Lion's update is sign(·), i.e. steepest descent under ℓ∞ on each tensor; it is
  exactly 0-homogeneous in the gradient (no ε), so the abc-symmetry is exact and gradient scale is
  irrelevant except for underflow in E5M2 grads.

## What an automatic derivation engine must encode
1. **Constraint policy "same static scale fwd and bwd"**: μS uses a single 1/sqrt(fan_in) for both passes
   (simplest valid choice under the cut-edge rule; no separate grad_x = 1/sqrt(fan_out)). Engine should
   support policies {forward-scale, geometric-mean, independent-when-cut-edge} and report the resulting
   backward RMS mismatch (e.g. FFN-down with fan_in=4d, fan_out=d: backward off by sqrt(fan_out/fan_in)=1/2
   before the next norm).
2. **abc gauge solver**: given optimizer homogeneity k (Lion/Adam: 0) and the chosen gauge (B=1,
   A=fan_in^{-1/2}), derive C exponents from the μP (or spectral) target; produce transfer formula
   η_new/η_base = (d_base/d_new)^{1/2} for hidden, 1 for input/output.
3. **Variance-preserving merge ops** with a merge-policy parameter: fixed τ, running-mean, u-μP τ_l schedule,
   or depth-scaled τ = c/L. The engine should compute the stream's composition weights
   w_l = sqrt(τ)·(1−τ)^{(L−l)/2} and expose "effective depth" diagnostics.
4. **Placement-aware norms**: know that a norm at the end of a branch makes the merge inputs exactly unit
   (0-homogeneous sink), so no correlation modelling is needed for the stream; a pre-norm placement instead
   requires the u-μP τ_l bookkeeping and suffers correlation-driven drift (App. L of u-μP).
5. **Attention statistics module**: analytic delta-method moments for softmax of Gaussian logits
   (μ_s = 1/k, σ_s² ≈ (e−1)/k² − (e−1)/k³ at unit logit variance; generalize to logit variance v: lognormal
   moments e^{v/2}, e^{v}(e^{v}−1)), causal averaging over positions, and a correlation parameter ρ between
   value tokens (Var = Σc_i² + ρ Σ_{i≠j}c_ic_j). This explains both the 1/k decay and its failure on text.
6. **Precision planner**: per tensor, predicted RMS and tail mass vs format range → choose E4M3/E5M2/BF16;
   include activation-function underflow fraction for Gaussian inputs (computable: P(|f(x)| < min_subnormal)).
   Clip-to-max before cast as default.
7. **Empirical constants**: τ*(depth) table/fit (≈ c/L with c≈7–10), Lion-as-Adam equivalence, λ transfer
   (constant with fully decoupled WD) — flagged empirical.

## Empirical claims worth reproducing (validation targets)
- 4-layer models, widths 256→8192, 10k steps, batch 64, seq 1024, Lion: μS optimal η and λ constant across
  32× width; SP η* ∝ 1/width (Fig. 6). λ* fairly stable for both.
- 100-layer models: μS with Res-Post-LN ≈ SP Pre-LN convergence; μS Res-Post-LN beats μS Pre-LN (Fig. 4b,c);
  fixed(τ=0.1) beats running-mean beats standard residual (Fig. 5).
- Attention output σ vs position (Fig. 2): standard decays ~1/sqrt(k) for iid values; observed decays slower;
  sqrt-softmax flat for iid, increasing on real text.
- 1B/3B/7B/13B, all hidden layers FP8 with static scales: μS FP8 final loss within ~0.01 of μS BF16
  (e.g. 13B: 2.108 BF16 vs 2.119 FP8; 7B: 2.216 vs 2.226), μS ≤ SP loss at every size; SP FP8 (TE) diverged
  at 13B (loss 2.211, broken evals).
- Hyperparameters transferred from width 256 to 5120 (20×).
- Throughput: μS FP8 25–33% faster than BF16, 1–6% faster than TransformerEngine FP8 (64 H100s).
- Unit Scaling (original) diverges early at 7B FP8 while μS converges (App. A.5, Fig. 10).
- μS models have no residual-stream outliers in block inputs (App. A.6), unlike SP.
- FP8 underflow: GELU ~30%, SiLU ~7%, ReLU ~0.04% of FFN-down inputs (App. A.7).

## Limitations, open questions, suspicious points
- **Lion argument is loose**: Lion is sign(β₁m + (1−β₁)g) with a *different* β for the momentum update
  (β₂) than for the interpolation (β₁); Eq. 24/26 conflate them. The conclusion (coordinatewise
  0-homogeneous update ⇒ Adam-like μP exponents) is right, but the second-moment framing is cosmetic.
- **"Uniquely determined" LR**: only given the μP target for Adam-like optimizers with ε negligible; the
  exponent differs for SGD-type (1-homogeneous) or for spectral optimizers (Muon: different fan ratio).
- **Input-layer LR constant** conflicts with u-μP's empirical 1/sqrt(fan_out); nobody resolves this. With
  Lion (sign updates) the embedding update per row is exactly ±η, which may be why constant works here.
- **τ is a depth-dependent HP chosen from a sweep**, not derived. The exponential recency weighting of a
  fixed τ means very deep nets effectively forget early layers ((1−τ)^L ≈ e^{−7..−10} in variance);
  τ ≈ c/L would make it a transferable constant — untested by the paper.
- **Res-Post-LN changes the model class**: the stream is never normalized directly and branch inputs are
  un-normalized stream states; the equivalence with a pre-norm model is lost (unlike u-μP's exact
  reparametrization). Also normalization after the branch makes the branch's own output scale (and hence the
  down-projection weight norm) irrelevant — a scale-invariance the optimizer/WD interacts with.
- **Confounded comparison with u-μP**: μS vs u-μP differ in optimizer (Lion vs Adam), activation (GELU vs
  SwiGLU), norm placement, clipping, attention scaling (1/sqrt(d) vs 1/d); "all hidden layers FP8" cannot be
  attributed to one change. No ablation of u-μP + Res-Post-LN.
- **Backward unit scale not guaranteed**: using 1/sqrt(fan_in) in the backward pass leaves grad_x RMS off by
  sqrt(fan_out/fan_in) per matmul; relies on LN Jacobians and E5M2 range to absorb it. Weight-gradient
  scaling not specified.
- **Only η and λ transfer shown across width**; depth transfer is handled by τ tables, not transfer; batch
  size and duration transfer not studied.
- Sequence-length dependence of attention variance is handled by normalization, not a scaling rule;
  long-context behaviour and the correlation model remain open.
