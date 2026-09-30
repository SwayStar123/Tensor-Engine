# Function-Space Learning Rates (FSLR) and FLeRM

## Citation
- Title: *Function-Space Learning Rates*
- Authors: Edward Milsom, Ben Anson, Laurence Aitchison (University of Bristol)
- arXiv:2502.17405v2 [stat.ML], 22 May 2025; ICML 2025 (PMLR 267).
- Code: github.com/edwardmilsom/function-space-learning-rates-paper

## Core idea (one paragraph)
Instead of *deriving* per-layer LR scaling analytically (μP, depth-μP, Modula), *measure* how much each
parameter tensor's update changes the network output — the layerwise function-space learning rate
‖Δ_ℓ f‖_RMS — and then set parameter-space LRs so these match the values recorded in a small base model.
Measuring it naïvely needs N·K backward passes; they reduce it to one extra forward+backward pass on a
random projection of the outputs (Monte-Carlo, Hutchinson-style), and further reduce variance by assuming a
Kronecker-factored covariance of the per-element contributions, needing only R+1 scalar EMAs per rank-R
tensor. FLeRM (Function-space Learning Rate Matching): record ‖Δ_ℓ f‖ in the base model, then in the scaled
model set η_ℓ = η_0 · ‖Δ_ℓ f‖^base / ‖Δ_ℓ f‖^current (with the update computed at LR=1). This gives LR
transfer across width, depth (with a block-splitting heuristic), init scale, and LoRA rank, for Adam and
several other optimizers, with no architecture-specific derivation.

## Exact rules and formulas

### Definitions (Sec. 3.1)
- f_{nk}: output logit k for datapoint n in a minibatch of N, K outputs.
- First-order change due to an update ΔW^ℓ of tensor ℓ:
  Δ_ℓ f_{nk} = Σ_{ij} ΔW^ℓ_{ij} · ∂f_{nk}/∂W^ℓ_{ij}          (Eq. 1)   (a JVP: J_ℓ · vec(ΔW^ℓ))
- Layerwise function-space LR:
  ‖Δ_ℓ f‖²_RMS = (1/(NK)) Σ_{nk} (Δ_ℓ f_{nk})²             (Eq. 2)
- Note: first-order, per-tensor in isolation (cross-layer interactions and second-order terms ignored).

### Monte-Carlo estimator (Eq. 3–7)
- φ = (1/sqrt(NK)) Σ_{nk} ω_{nk} f_{nk},   ω_{nk} ~ N(0,1) iid   (random projection of outputs).
- Δ_ℓ φ = Σ_{ij} ΔW_{ij} ∂φ/∂W_{ij} = Σ_{nk} ω_{nk} Δ_ℓ f_{nk}/sqrt(NK)   (one backward pass of φ gives it
  for *all* ℓ simultaneously).
- Δ_ℓ φ ~ N(0, ‖Δ_ℓ f‖²_RMS)  ⇒ estimate ‖Δ_ℓ f‖² as the variance of Δ_ℓ φ over draws of ω.

### Kronecker-factored variance reduction (Sec. 3.2)
- Z_{ij} = ΔW_{ij} · ∂φ/∂W_{ij} (elementwise update × φ-gradient), Δ_ℓ φ = Σ_{ij} Z_{ij}.   (Eq. 8)
- ‖Δ_ℓ f‖² = Var[Δ_ℓ φ] = Σ_{ij,i'j'} Cov[Z_{ij}, Z_{i'j'}].                      (Eq. 9)
- Z is zero-mean Gaussian (linear in ω). Assume Cov[Z_ij, Z_i'j'] = U_{ii'} V_{jj'} (matrix-normal).
  Then E[ZZᵀ] = U tr(V), E[ZᵀZ] = V tr(U), tr(U)tr(V) = E‖Z‖_F², and
  ‖Δ_ℓ f‖² = E[Σ_k (Σ_i Z_{ik})²] · E[Σ_k (Σ_j Z_{kj})²] / E[‖Z‖_F²].           (Eq. 14–17)
  Only three scalar expectations (Eq. 18), each O(numel) to compute.
- Tensors of rank D (App. B, tensor-normal with one covariance per mode):
  ‖Δ_ℓ f‖² ≈ Π_{d=1}^{D} E[Z.sum(d).square().sum()] / E[Z.square().sum()]^{D−1}   (Eq. 28)
  i.e. D+1 scalar EMAs per tensor; compute in log-domain for stability.
- Bias/variance (App. C.6, Fig. 15): "no assumption" = unbiased but high variance; iid assumption
  (Var = Σ Var Z_ij) = tiny variance but large bias; KFAC = small bias, much lower variance.
- Readout layer f_n = W_L h_n + b_L (App. D): Z^{(W_L)}_{ij} = W-update_{ij}·(1/sqrt(NK)) Σ_n ω_{ni} h_{nj}
  depends on a single ω per row ⇒ rows independent ⇒ U diagonal ⇒
  ‖Δ_{W_L} f‖² = E[Σ_{jj'} (ZᵀZ)_{jj'}] = E[Σ_i (Σ_j Z_ij)²]  (Eq. 32).
  Bias b_L: Z_i independent ⇒ ‖Δf‖² = E[Σ_i Z_i²]; diagonal and iid assumptions coincide here (Eq. 34–35).

### Algorithm 1 (recording in red / FLeRM in blue)
Per step t: standard forward, loss, backward; save W_buffer ← W; optimizer step with base LR (recording)
or with per-layer {η^ℓ} (FLeRM).
Every 100 steps (plus EMA warm-up on ~40 batches at the start):
  ω ~ N(0,1); f' = f(X') on a *fresh* batch; φ = (1/sqrt(NK)) Σ ω f'; g^ℓ = ∂φ/∂W^ℓ;
  ΔW^ℓ = (W^ℓ − W^ℓ_buffer)/η^ℓ      (the update implied by LR = 1, so EMAs are LR-schedule-invariant);
  Z^ℓ = g^ℓ ⊙ ΔW^ℓ;
  EMA_Z2 ← (1−β)EMA_Z2 + β Σ Z²;  EMA_ZZT ← … + β Σ_k(Σ_i Z_ik)²;  EMA_ZTZ ← … + β Σ_k(Σ_j Z_kj)²;
  ‖Δ_ℓ f‖^{(t)} = sqrt(EMA_ZZT · EMA_ZTZ / EMA_Z2)  (bias-corrected EMAs; β = 0.9 in the paper's notation);
  FLeRM: η^ℓ ← η_0 · ‖Δ_ℓ f‖^{(base,t)} / ‖Δ_ℓ f‖^{(t)}.                         (Eq. 19)
Main experiments: set η^ℓ once after warm-up and keep fixed; periodic re-matching (every 100 steps) gives
nearly identical results (App. C.2). Schedules: record base scheduled/initial LR ratio and apply it as the
schedule of the target function-space LR (App. C.8).

### Depth heuristic (Sec. 3.3)
If the scaled model has m× as many residual blocks, each of the m copies of a base block's parameter gets
target ‖Δf‖^base / m (the base block's function-space LR split evenly). Embedding and readout keep their base
function-space LRs (not diluted). Ablation (App. C.4): diluting embedding/readout with depth destroys depth
transfer (consistent with Modula's "mass" argument).

### Models / setup
- ResMLP: 4 residual blocks (one linear each), width 128×mult, no norms, CIFAR-10 flattened, 50 epochs.
- Transformer: 2 blocks, d_model 128, d_ff 512, 2 heads (all ×width mult), QK-LayerNorm, LN affine off;
  variants PostNorm Norm(x+f(x)), PreNorm x+f(Norm(x)), PreNormPostMod x+Norm(f(x)); ~1/10 WikiText-103,
  GPT-2 tokenizer, batch 20, seq 256, 1 epoch; widest ~814M params.
- Init: Kaiming (variance gain/fan_in; gain 2 for ReLU, 1 otherwise), biases 0. Depth invariance at init by
  1/sqrt(L) — folded into weights for ResMLP; as a forward multiplier on branches for transformers
  (needed for PreNormPostMod since the post-branch norm erases weight scale).
- Adam default betas/eps, constant LR (cosine checked in App. C.8). Train loss averaged over last 200 batches.
- LoRA: GPT-2 and Llama-3.2-1B, rank 2..32, W = BA with B=0 init (so ∂/∂A = 0 at step 1 → ‖Δf‖=0 →
  division by zero; workaround: warm up at iteration 5, set LRs at iteration 6).

## Geometric view
- **Which norm**: FSLR measures updates in the *output (logit) space* with the RMS norm over (datapoints ×
  logits) — i.e. the first-order pushforward J_ℓ ΔW_ℓ. It is the "function-space metric" in which μP's goal
  (Θ(1) change of the output from every layer) is stated; μP achieves it analytically under the
  large-width, near-init, alignment assumptions; FLeRM enforces the *base-model values* empirically at any
  point in training and for any architecture/optimizer.
- **Relation to abc-symmetry / gauge**: ‖Δ_ℓ f‖ is gauge-invariant (depends only on the effective update of
  the effective weight and the network function), so matching it removes the gauge ambiguity automatically:
  FLeRM gives init-scale invariance (Fig. 4) exactly because a rescaled init in a normalized network changes
  parameter-space LR requirements but not function-space ones.
- **Relation to Modula "mass"**: the per-layer function-space LR at step one is the analogue of Modula's
  mass (the fraction of total feature change attributed to a module); FLeRM measures masses from a base
  model rather than asking the user to set them. Uniform masses (App. C.3 ablation) still transfer but
  lose some loss — so Adam's *learned* allocation across layers is informative.
- **Observed dynamics under Adam with constant LR (Fig. 1, 6)**: FSLRs fall monotonically for all layers
  except the input embedding (which rises in transformers), i.e. Adam implements an implicit function-space
  LR decay. Layer types form clean bands; second FFN matrix has the largest FSLR, ~10× the readout layer.
- **What it does not see**: internal feature change. Two parameterizations can have equal output-space
  change per layer but different hidden-feature movement (e.g. SP-like readout with lazy features vs μP).
  FLeRM matches the former only. FLeRM also never touches init scale / multipliers.

## What an automatic derivation engine must encode
1. **FSLR as a runtime oracle/diagnostic**: implement the estimator generically over the computation graph —
   one backward of a random output projection gives all layers; accumulate D+1 scalar EMAs per tensor;
   special-case readout layers (row independence) and biases (diagonal). Use it to
   (a) *verify* derived scaling rules: per-layer ‖Δ_ℓ f‖ at LR=1·rule should be width-invariant (and the
   depth-summed value depth-invariant); (b) *calibrate* empirical constants the analysis can't supply
   (attention/gating fits, embedding LR exponent, τ); (c) *drive* an online controller (see 5).
2. **Exact alternative**: Δ_ℓ f is a JVP; forward-mode AD gives it exactly (zero variance) at the cost of one
   JVP per tensor group (or batched), vs. the MC/KFAC reverse-mode estimator that gets all layers at once
   with bias/variance. The engine should choose per budget; exact JVPs are ideal for verification tests.
3. **Linearity bookkeeping**: ‖Δ_ℓ f‖ is linear in the LR for first-order updates, so the LR that hits a
   target is η = target/‖Δ_ℓ f‖(LR=1). For optimizers whose update is 0-homogeneous in the gradient (Adam
   without ε, Lion, sign, Muon) the LR=1 update ΔW = (W_new−W_old)/η is well-defined; for weight-decay or
   ε-dominated regimes the implied update is not purely proportional — the engine should separate the
   gradient-driven update from decay before dividing by η.
4. **Depth-splitting policy**: represent function-space LR "budgets" per module type; when depth grows,
   split the hidden-block budget across copies (1/m each) while keeping embedding/readout budgets fixed.
   Note FLeRM splits the *RMS* budget by 1/m, not 1/sqrt(m): if the m copies' output changes add
   coherently (aligned), the total hidden-block change stays constant; if they are independent it shrinks as
   1/sqrt(m). Depth-μP's 1/sqrt(L) branch multiplier with Adam's 1/sqrt(L) LR corresponds to the aligned
   case. The split exponent encodes an alignment assumption and should be an engine parameter.
5. **Bridge to parameter-free step sizes**: FSLR provides the natural "units" for a Prodigy/D-adaptation
   style controller: estimate the distance-to-solution D per module *in function space*, or use the base
   model's FSLR trajectory as the target and adapt parameter-space η_ℓ online. Their finding that one-shot
   matching at step ~40 suffices suggests the scale ratios are set early (consistent with μP), while the
   *global* schedule is what a Prodigy-like estimator must supply.
6. **Width-scaling invariants to test**: with Kaiming init + FLeRM, optimal η_0 fixed across 32× width for
   ResMLP and transformers; the engine's analytic rules (u-μP/μS) should reproduce the ratios
   ‖Δ_ℓ f‖^{scaled}/‖Δ_ℓ f‖^{base} ≈ 1 without measurement — this is a clean pass/fail test.

## Empirical claims worth reproducing (validation targets)
- Width ×1..×32: optimal LR shift removed/greatly reduced for ResMLP and all three transformer norm variants;
  FLeRM improves loss at high width for transformers (Fig. 2).
- Depth ×2^0..×2^6 blocks (ResMLP; transformers over a smaller range of multipliers): FLeRM aligns optima; PostNorm instability threshold
  stays at the base-model LR instead of shifting left; PreNormPostMod already depth-invariant and FLeRM
  preserves it (Fig. 3).
- Init scale ×4^-2..×4^4 in PreNormPostMod (all learnable blocks followed by LN): standard training's loss
  and optimal LR vary wildly; FLeRM makes curves coincide (Fig. 4).
- LoRA rank 2→32: standard optimal LR for B rises >10× (Llama-3.2-1B); FLeRM with rank-2 base aligns them
  (Fig. 5); LR for A barely matters (App. C.5).
- Periodic vs one-shot matching: near-identical (App. C.2).
- Equal-FSLR ablation (C.3): transfer retained, slightly worse loss; equal-and-diluted (C.4): depth transfer
  lost for PreNormPostMod but deepest model marginally better.
- Works with SGD+momentum (noisy for transformers, clean for ResMLP), SignSGD, AdamW, Adamax, Adagrad (C.11).
- FSLR trajectories: monotone decay under constant-LR Adam except embeddings; FF2 ≫ readout (Fig. 1).
- Estimator: KFAC variant has much lower variance than unbiased, much lower bias than iid (Fig. 15).

## Limitations, open questions, suspicious points
- **First-order, per-layer**: ignores cross-layer interaction and curvature; large-LR regimes (edge of
  stability) are exactly where first-order predictions fail, yet the optimal LR often sits near there.
- **Output-only metric**: does not control feature learning inside the network; it cannot distinguish μP
  from a lazy/NTK-like regime that happens to give the same output change. Init-scale and multiplier choices
  remain external (they keep Kaiming init, whose readout is not μP's).
- **Requires a trained base model per LR value** (recording is repeated for every η_0 in the sweep, 8 seeds
  averaged) — the HP sweep cost is still paid at base scale, plus recording overhead.
- **Depth heuristic is ad hoc** (1/m split of RMS budget); authors admit a better scheme could improve
  performance; deepest-model results depend on it.
- **Scale of experiments is small** (2-block transformers, ≤814M params mostly from width, 1/10 of
  WikiText-103, constant LR, batch 20); no large-scale LLM validation, no FP8/low-precision interplay.
- **KFAC assumption** (matrix-normal Z) is a modelling choice with unquantified bias for attention/conv
  weights; tensor extension assumes separable covariance across all modes.
- **Degenerate cases**: zero-initialized factors (LoRA B=0) give ‖Δf‖=0; needs warm-up hacks. Same will
  happen with zero-init readouts (common in μP implementations) and zero-init residual branches.
- **EMA estimates vs changing LR** handled by using LR=1-implied updates, but weight decay and Adam ε make
  the update not exactly proportional to η; not discussed.
- Not compared head-to-head with μP/u-μP on the same model, so it is unclear whether matching measured FSLRs
  beats analytically correct scaling when the latter is available.
