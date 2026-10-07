# nGPT — Normalized Transformer with Representation Learning on the Hypersphere

## Citation
- Title: *nGPT: Normalized Transformer with Representation Learning on the Hypersphere*
- Authors: Ilya Loshchilov, Cheng-Ping Hsieh, Simeng Sun, Boris Ginsburg (NVIDIA)
- ICLR 2025; arXiv: 2410.01131v2 (23 Apr 2025). Reference code: github.com/NVIDIA/ngpt
  (nanoGPT re-impl.; external code, not checked in `docs/papers/`).
- Precursor: Loshchilov 2023 "Weight norm control" (arXiv 2311.11446).

## Core idea (one paragraph)
Put *everything* of embedding dimension on the unit hypersphere S^{d-1}: rows of input/output embedding
tables, every "embedding-dimension" vector inside every weight matrix (W_q, W_k, W_v, W_o, W_u, W_nu,
W_oMLP), and the residual hidden state h itself. All matrix-vector products then become cosine
similarities in [-1, 1]; magnitude information is reintroduced only through a small set of learnable
per-channel scale vectors (s_qk, s_u, s_nu, s_z). The residual stream is re-interpreted as an optimizer
on the sphere: each block proposes a target point h_A = Norm(block(h)), and h moves toward it with a
learnable per-dimension step ("eigen learning rate" alpha, a diagonal variable metric), followed by
renormalization (= retraction). All norm layers (RMSNorm/LN), weight decay and LR warm-up are removed;
after every optimizer step all constrained vectors are renormalized. Reported: 4x / 10x / 20x fewer
tokens to reach GPT's loss at context 1k / 4k / 8k (0.5B and 1B models, OpenWebText).

## Exact rules / formulas

### Summary table (Table 1)
| Baseline GPT | nGPT |
|---|---|
| h_A <- ATTN(RMSNorm(h)) | h_A <- Norm(ATTN(h)) |
| h <- h + h_A | h <- Norm(h + alpha_A ⊙ (h_A - h)) |
| h_M <- MLP(RMSNorm(h)) | h_M <- Norm(MLP(h)) |
| h <- h + h_M | h <- Norm(h + alpha_M ⊙ (h_M - h)) |
| final RMSNorm(h) | none (h already on sphere) |
| params unconstrained | after each step, all matrices/embeddings normalized along embedding dim |
Norm(x) = x/||x||_2 (no learnable gain, no mean-centering).

### Residual update as optimization on the sphere
SLERP(a,b;alpha) = sin((1-alpha)theta)/sin(theta) a + sin(alpha theta)/sin(theta) b, theta = arccos(a·b)  (Eq. 6)
Approximated by LERP(a,b;alpha) = (1-alpha) a + alpha b  (Eq. 7)  =>  a <- a + alpha (b - a)  (Eq. 8)
Generalize with g = a - b and a variable metric B: a <- a - alpha B g (Eq. 9); B diagonal, nonneg =>
alpha ∈ R^{d_model}_{>=0} ("eigen learning rates"). Then Eqs. 10-11:
    h <- Norm(h + alpha_A ⊙ (h_A - h)),   h_A = Norm(ATTN(h))
    h <- Norm(h + alpha_M ⊙ (h_M - h)),   h_M = Norm(MLP(h))
Riemannian version (App. A.4): tangent projection of g = h - h_A is g_proj = h (h^T h_A) - h_A, giving
    h <- Norm(h - B_A (h (h^T h_A) - h_A))
Empirically the h^T h_A factor is negligible, so Eqs. 10-11 are used.
Sign symmetry (A.2): alpha_i and row i of W_o can flip jointly; unconstrained alpha gives same results;
|alpha| used in forward. Nonconvex quasi-Newton interpretation of negative diag(B^-1) mentioned.

### Attention
Baseline: q = h W_q, k = h W_k, v = h W_v; softmax(q k^T / sqrt(d_k) + M) v; h_A = concat(heads) W_o.
nGPT:
- W_q, W_k, W_v, W_o normalized along embedding dimension (each d_model-vector unit norm).
- q <- Norm(q) ⊙ s_qk,  k <- Norm(k) ⊙ s_qk   (Eqs. 15-16), s_qk ∈ R^{d_k} per head (one vector
  suffices since it multiplies elementwise inside the dot product). The paper does not establish whether this
  normalization is applied before or after RoPE.
- Softmax scale changed from 1/sqrt(d_k) to **sqrt(d_k)**: for unit q,k the dot product has variance
  1/d_k, so multiplying by sqrt(d_k) restores unit variance. (Equivalently scale 1 with s_qk init d_k^{1/4}.)

### MLP (SwiGLU)
Baseline: u = h W_u, nu = h W_nu, SwiGLU(u,nu) = u ⊙ SiLU(nu), h_M = SwiGLU W_oMLP.
nGPT: W_u, W_nu normalized along embedding dim; then
    u  <- u ⊙ s_u                        (Eq. 20)
    nu <- nu ⊙ s_nu ⊙ sqrt(d_model)      (Eq. 21)
Reason (A.1): entries of nu are cosines of d_model-dim vectors; E|cos| = sqrt(2/pi)/sqrt(d_model)
≈ 0.7979/sqrt(d_model), so SiLU would operate in its linear regime (SiLU(x) ≈ x/2); multiplying by
sqrt(d_model) restores unit variance so the nonlinearity is actually used. Output invariant to scalar
rescaling of u (followed by Norm).

### Logits
z = E_output h (cosines in [-1,1]);  z <- z ⊙ s_z,  s_z ∈ R^V learnable (per-vocab temperature).

### Effective-LR reparametrization of scale vectors (Sec. 2.5)
Each learnable scale vector s_a is stored as a parameter initialized to s_a,scale and used in the
forward pass as  s_eff = s_stored * (s_a,init / s_a,scale).
With Adam, per-element step ≈ lr (m/sqrt(v) ≈ ±1), so the step on s_eff is lr * s_init/s_scale.
Choosing s_init = 1, s_scale = 1/sqrt(d_model) gives an effective LR of lr*sqrt(d_model) on s_eff,
matching the *relative* step of normalized matrix entries (magnitude ~1/sqrt(d_model), absolute step lr
=> relative step lr*sqrt(d_model)). This is exactly a muP-style per-parameter LR multiplier implemented
via an abc-reparametrization.

### Recipe (Sec. 2.6) with defaults
1. Remove all normalization layers.
2. After each training step (optionally also in the forward pass) normalize E_in, E_out, W_q, W_k, W_v,
   W_o, W_u, W_nu, W_oMLP along the embedding dimension.
3. Residual updates Eqs. 10-11 with alpha_A (and alpha_M): alpha_init = 0.05 (~1/n_layers),
   alpha_scale = 1/sqrt(d_model).
4. Softmax scale sqrt(d_k); q/k normalization with s_qk_init = 1, s_qk_scale = 1/sqrt(d_model).
5. s_u, s_nu: init = 1, scale = 1.
6. s_z: init = 1, scale = 1/sqrt(d_model).
7. No weight decay, no LR warm-up.
Implementation warning: also normalize the copies of parameters that the optimizer holds (e.g. fp32
master weights) — a common bug.

### Setup (App. A.6, Tables 2-3)
- 0.5B: 24 layers, d=1024, 16 heads; 1B: 36 layers, d=1280, 20 heads; d_k = d/n_heads; d_MLP = 4d.
  Params 468.4M / 1026.1M (nGPT adds ~0.2–0.4M scale params).
- GPT: AdamW, wd 0.1, 2000 warm-up steps, cosine to 0, init std 0.02. The paper reports an additional
  output-projection scaling but does not establish its direction.
- nGPT: Adam (wd 0), 0 warm-up, cosine to 0, init std 1/sqrt(d_model) (irrelevant: renormalized).
- OpenWebText, LLaMA-2 tokenizer (32k), global batch 512 sequences, context 1k/4k/8k, bf16, 64 A100s,
  Megatron-LM-based; RoPE base 10000. Only the initial LR is tuned for both models (A.7): optimal LRs
  "similar" for GPT and nGPT at equal loss; longer runs prefer lower LR.
- A.7: 1B@8k nGPT was LR-sensitive; fixed by changing the alpha parametrization from 1/sqrt(d_model) to
  0.1, which slows Adam's effective LR on alpha by ~3x (text is internally inconsistent on whether this
  is alpha_init or alpha_scale, and on the direction of the ratio — see limitations).

## Geometric view
- **Parameter manifold**: each weight matrix is on an *oblique manifold* (product of unit spheres), one
  S^{d_model-1} per embedding-dimension vector (rows of E, columns of W_q/W_k/W_v/W_u/W_nu viewed as
  d_model-vectors, rows of W_o/W_oMLP). Entry RMS = 1/sqrt(d_model), ||W||_F = sqrt(#vectors). The spectral
  norm is NOT controlled (only column/row norms), but condition numbers empirically stay small.
- **Activation manifold**: the residual stream h lives on S^{d_model-1} exactly (unit L2 norm,
  i.e. RMS 1/sqrt(d_model)). Block outputs are also normalized. So nGPT is "unit scaling in the unit-norm
  convention": every tensor has known norm, and the sqrt(d) factors (softmax sqrt(d_k), nu*sqrt(d_model),
  s_z ~ O(60) learned) are conversions between unit-L2-norm and unit-RMS conventions.
- **Optimizer geometry**: plain Adam (elementwise sign-like, l_inf geometry) + projection. The Adam
  step is not projected onto the tangent space before retraction; the retraction removes the radial part
  only implicitly (first order, same as HyperP Thm 1). No update normalization => relative step per vector
  = lr * ||adam_dir||/1 ≈ lr*sqrt(d_model) per unit vector — width-dependent! (muP for Adam would want
  per-entry step ~1/d_in; here relative change per row is lr*sqrt(d) because ||sign vector|| = sqrt(d).)
  No LR-transfer analysis is given.
- **Residual as optimizer**: depth-wise updates are LERP steps of size alpha (per-dim) toward block
  proposals; learned alpha ~0.2–0.35 — much larger than Depth-muP's 1/sqrt(L) in cosine terms, and
  alpha mean decreases with depth (0.25 @24 layers -> 0.20 @36 layers for attention), consistent with a
  weak 1/L-ish trend but not measured systematically.
- **Relation to muP / spectral condition**: unit-norm rows with unit-norm inputs give per-output cosines
  ~1/sqrt(d) (CLT for random) up to 1 (aligned). The explicit sqrt(d) re-multipliers encode the random
  (CLT) regime; after training, alignment can make these O(sqrt(d)) larger -> this is precisely the muP
  "alignment" issue, handled here by the Norm() after every block (activations can never blow up), not
  by init/multiplier choice.

## What an automatic derivation engine must encode to reproduce nGPT
1. **Manifold types**: `UnitSphere(dim=d_model)` for activations; `Oblique(axis=embedding)` for matrices
   (row- or column-wise unit norm, axis inferred from which index contracts with / writes into the
   residual stream). Engine must infer "embedding dimension" axis per matrix from graph connectivity.
2. **Normalization convention algebra**: track per tensor (norm, RMS, dim) and auto-insert conversion
   constants: unit-norm vector of dim n has RMS n^{-1/2}. Dot product of two independent unit vectors
   in dim n has std n^{-1/2} => logits need sqrt(n) (softmax), nonlinearity inputs need sqrt(n) (SiLU),
   LM logits need learned temperature. Rule: "before any non-homogeneous nonlinearity (SiLU, softmax,
   sigmoid), rescale input to unit RMS". Homogeneous ones (ReLU, linear) don't care.
3. **Retraction node**: Norm() after residual update; engine should treat Norm as the retraction of the
   activation manifold and know its Jacobian (I - h h^T)/||u|| (projection onto tangent / scale-invariance).
4. **Residual interpolation primitive**: h' = Norm((1-alpha) h + alpha h_B), with h, h_B unit vectors.
   For uncorrelated h, h_B: ||(1-alpha)h + alpha h_B|| = sqrt((1-alpha)^2 + alpha^2) — engine can derive
   that the displacement angle per block is ≈ arctan(alpha/(1-alpha)) and total drift over L blocks.
5. **Adam effective-LR rule for scale params**: for an Adam-like optimizer (per-element step ~lr),
   relative update of a param of magnitude m is lr/m. The engine should compute per-param LR multipliers
   (or equivalently the s_init/s_scale reparametrization) that equalize relative updates across params:
   multiplier = m_param / m_reference. nGPT's reference is matrix entries with m = 1/sqrt(d_model).
6. **Post-step projection of optimizer state**: engine-generated training code must project master
   weights (and arguably momentum, which nGPT doesn't) after each step.
7. **Invariances**: output invariant to scale of u (because of Norm) and to sign flips alpha_i <-> row_i(W_o);
   engine can detect scale-invariant params (followed by Norm) and conclude that their LR only matters
   relative to their norm (the "effective LR = lr/||w||^2" rule for scale-invariant weights).

## Empirical claims / validation targets
- Tokens to reach GPT's final val loss: ~4x fewer (1k ctx), ~10x (4k), ~20x (8k), for 0.5B and 1B.
  1B@4k: nGPT at 20k iterations ≈ GPT at 200k iterations (~400B tokens).
- Per-step time overhead: +80% (4k), +60% (8k) (unfused norms; 6 norms/layer). Remove QK-norm -> 12%
  faster (0.657 s -> 0.576 s/step), +0.12% val loss. SLERP instead of LERP -> +10% time, -0.08% loss.
- Downstream (ARC-e, HellaSwag, WinoGrande, WSC273, LAMBADA) improve in step with loss; BLEU WMT14 fr-en
  few-shot too.
- Condition numbers of attention matrices: GPT up to ~1e4–1e6 in early layers (rank collapse), nGPT
  ~O(1–10). Embedding norms fixed; pairwise dot products of nGPT embeddings lower than GPT's.
- Learned eigen LRs: alpha_A ≈ 0.25 (0.5B) -> 0.20 (1B); alpha_M ≈ 0.37 -> 0.32. s_qk mean ~1.4–1.5;
  s_u ~1.1–1.5, s_nu ~1.1–2; s_z ~60 (mean), distributions shift with context/tokens.
- Ablations (0.5B, ctx 1k, lr 1e-3, 100k iters, ~52B tokens; baseline val 2.252, acc 54.44):
  individual scalar substitutions cost ≤ +0.3% loss; making all scales scalar costs +0.62%;
  fixing s_qk = s_u = s_nu = 1 still within +0.2%;
  bad s_z init (s_init = sqrt(d)) or s_scale = 1 degrade up to +3.12%.
- Length extrapolation (PG19, 1K->32K): nGPT perplexity stays flat without RoPE changes; removing QK-norm
  hurts extrapolation substantially though in-distribution loss is unchanged.

## Limitations, open questions, suspicious points
- **Baseline strength**: GPT baseline with init 0.02, AdamW wd 0.1, 2000 warm-up, only LR tuned, on
  OpenWebText; speedup magnitudes (esp. 20x at 8k) are likely inflated relative to modern tuned baselines
  (independent re-implementations of nGPT have generally reported much smaller gains; treat 4-20x as
  unverified). Wall-clock gain is much smaller than token gain due to +60-80% step time.
- **No scaling/transfer theory**: only 2 model sizes, no width/depth LR-transfer study, no batch/horizon
  law. With plain Adam and entry scale 1/sqrt(d), relative per-vector update grows ~sqrt(d)*lr — so LR
  should NOT transfer across widths without an extra 1/sqrt(d) (or update normalization à la HyperP).
- **Adam + projection without tangent projection / update normalization**: the radial component of the
  Adam step is simply discarded; effective step size depends on the angle between step and weight.
  Momentum/second-moment states are not transported.
- **LERP vs SLERP and per-dim alpha**: a per-coordinate alpha followed by Norm is not a geodesic step;
  "variable-metric optimizer" is an interpretation, not a derivation. Riemannian correction h^T h_A
  "negligible" — asserted empirically only.
- **Oblique vs spectral control**: unit rows/columns bound entries and the Frobenius norm, not ||W||_2;
  low condition numbers are observed, not enforced.
- **Internal inconsistencies**: Sec. 2.6 says alpha_init = 0.05 with alpha_scale = 1/sqrt(d_model), but
  A.7 says the default was 1/sqrt(d_model) and was "increased" to 0.1, and that this reduces the
  effective LR by (1/sqrt(d))/0.1 ≈ 3 (that ratio is ≈0.28 for d=1280; the intended factor is
  0.1/(1/sqrt(1280)) ≈ 3.6, which applies if alpha_scale changed from 1/sqrt(d) to 0.1). Verify in code.
- The sqrt(d_model) factor on nu is justified by random-vector statistics; after training cosines are
  not random (learned s_nu ≈ 1.1–2 compensates).
- s_z ≈ 60 learned: logits range is bounded by |s_z| — the bounded-logit story relies on s_z not growing
  (it grows with tokens/context per Fig. 15).
- Removing warm-up is presented as a benefit; its necessity was not ablated for nGPT.
