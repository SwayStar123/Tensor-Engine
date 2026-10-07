# DeepSeek-V4.1-Flash — what is architecturally new vs DeepSeek-V4

## Citation and provenance
- **Not checked against `docs/papers/`: no reference file exists for this paper or the ancillary sources below.**
- Title: *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*. DeepSeek-AI (591 authors listed).
  arXiv 2609.19969v1 (submitted 17 Sep 2026). Release note: api-docs.deepseek.com/news/news260910.
  Weights/code (MIT): huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash — `config.json`, `inference/{model,kernel,engram,vision,generate}.py`,
  `DeepSeek_V41_Tech_Report.pdf` (same report).
- Comparison base: *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*, arXiv 2606.19348 (26 Apr 2026);
  HF `deepseek-ai/DeepSeek-V4-Flash` and `-V4-Pro` `config.json`. (A separate note covers V4 itself.)
- Provenance warning: every fact below was read through a summarising fetch tool (arXiv HTML, HF raw files), not from the PDF
  text itself. Config values were returned as verbatim JSON and are the most reliable; paper equations/sentences are the
  tool's quotes. Items tagged **[verify]** should be re-read in the PDF / `model.py` before an engine rule depends on them.
  Items tagged **[my analysis]** are mine, not the paper's. UNKNOWN = not obtainable from the sources fetched.
  Section numbers below are the paper's (2.1 overview, 2.1.1 multimodal, 2.2 CED, 2.3 CSA2, 2.4 extensions, 2.5 optimisation, 4 pre-training).
- Builds on: V4 (CSA/HCA hybrid attention, mHC, Muon, FP4 experts, sqrt-softplus noaux_tc MoE), Engram (conditional memory,
  separate paper, ref not fetched), DeepSeek sparse attention/lightning indexer lineage, Moonlight update-RMS matching (0.2 -> 0.18).

## Core idea (one paragraph)
V4.1-Flash keeps V4's skeleton (MQA with 1 shared KV head of dim 512, low-rank Q, grouped output projection, sliding window
n_win=128, mHC residual with n=4 doubly-stochastic streams, fine-grained MoE with sqrt-softplus routing, Muon) and changes
**where the global KV comes from**. The 40-layer stack is split into a 20-layer *encoder* and a 20-layer *decoder*; the decoder's global
(compressed/sparse) KV is not computed from each decoder layer's own hidden state but projected from the **encoder's final hidden state
H_{L/2}** (Sec 2.2). Prefill tokens therefore only need layers 0-19 (8B active), generated tokens need all 40 (16B active). On top, **CSA2** lets
groups of layers *share* one main-KV tensor and one set of top-k indices (Full / Reindex / Reuse modes, Sec 2.3.1), removes HCA entirely,
adds a two-level (block candidate -> top-k) indexer, and stores main KV in FP4. Net: global KV 890 B/token = ~1/4 of V4-Flash
(abstract; Fig. 1b), persistent (SSD/host) KV ~1/8 via *SWA bounded replay*. Orthogonal additions: Engram n-gram memory, DSpark speculative
drafter (replaces joint MTP), vision tower, Sinkhorn-balanced optimiser for embeddings/head, head-wise Muon.

## Architecture, exact (V4.1-Flash; config.json unless a paper section is cited)

### Backbone shape (config `text_config`, paper 2.1 / Sec 4 "Model Architecture Setup")
    hidden_size d = 5120              num_hidden_layers L = 40 (20 encoder + 20 decoder), +3 DSpark/"nextn" blocks (num_nextn_predict_layers=3)
    num_attention_heads = 64          head_dim = 512 (n_h*head_dim = 32768 = 6.4 d)      num_key_value_heads = 1 (MQA, shared K=V latent)
    qk_rope_head_dim = 64 (partial RoPE on the last 64 of 512 dims, code: apply_rotary_emb(q[..., -rd:]))
    q_lora_rank = 1280 (= d/4)        o_groups = 8, o_lora_rank = 1024  (wo_a: block-diagonal 8 x [4096 -> 1024]; wo_b: 8192 -> 5120)
    vocab = 129280, untied embedding/head, hidden_act silu, swiglu_limit = 10
    rms_norm_eps = 1e-20 (V4: 1e-6)   attention_bias false, attention_dropout 0, initializer_range 0.02 (HF key; real init UNKNOWN)
    max_position 1,048,576; rope_theta 10000 (SWA/uncompressed), compress_rope_theta 160000 (compressed entries),
    YaRN factor 16, beta_fast 32, beta_slow 1, original_max 65536 (identical to V4)
    quantization: FP8 weights block 32x32 (V4: 128x128), scale ue8m0, experts FP4 (QAT), KV FP4 (below)
Parameter counts: 552B "backbone", 8B active in prefill, 16B active in decode; Engram adds 196B (2 modules) (abstract, 2.1, 2.4.2).
[my analysis] per-layer check: one SwiGLU expert = 3*5120*2304 = 35.4M; (384 routed + 1 shared) = 13.6B/layer; x40 = 545B; attention
~127M/layer (wq_a 6.6M + wq_b 41.9M + wkv 2.6M + wo_a 33.6M + wo_b 41.9M); + embedding & head 2*0.66B  => ~552B. So the 552B excludes Engram
(total ~750B). Active/layer = 7*35.4M + ~127M = 375M => 20 layers = 7.5B (prefill, ~8B), 40 layers = 15B + head (~16B). Confirms 8B/16B = "half the
layers / all the layers", i.e. encoder and decoder layers are the same shape.

### Causal encoder-decoder (CED), Sec 2.2 (eq. 1)
- Encoder = bottom L/2 layers (ids 0-19); each computes its own KV from its own hidden state H_l.
- Decoder = top L/2 layers (ids 20-39). For global attention their K/V entries are **not** from H_l but
      C_l = H_{L/2} W^{KV}_l ,   Z_l = H_{L/2} W^{Z}_l ,   l > L/2          (C = KV entries, Z = compression weights; "layer-dependent projection weights")
  Local (SWA) K/V of every layer, decoder included, stay conventional: computed from the layer's own H_l (so decoder SWA KV needs decoder hidden states).
- Queries of every layer (encoder and decoder) come from its own H_l. So the decoder is *causal self-attention whose global memory is the encoder's
  final stream*; there is no separate sequence and no bidirectionality (hence "causal"). Same tokens, position-aligned memory.
- Prefill = run layers 0-19, write all global KV for decoder layers from H_20, then **SWA bounded replay**: the decoder SWA KV needs hidden states of
  the last n_win tokens only, so only the last n_win=128 prompt tokens are pushed through the decoder (Sec 2.2; Sec 3.2.2: "replay the last n_win tokens of the
  cached prefix ... regenerate only SWA KV, reusing the cached global KV"). Cost O(NL) -> O(NL/2 + n_win L/2). Decode = single token through all 40 layers.
- Training objective for CED: NOT STATED (paper search returned "not found"); presumably standard next-token loss through all 40 layers on all tokens
  [my analysis]. Whether training emulates replay (decoder SWA context truncated to the last 128 tokens) is UNKNOWN; see Critiques.
- Code observation [verify]: the fetched `inference/model.py` `Transformer.forward` is a plain loop over `self.layers`, single `h` stream, no
  encoder-state tensor passed to `Attention.forward(x, start_pos)`; KV caches are per layer. Consistent with the paper in this way [my analysis]:
  `kv_source_layer_ids = [2, 8, 14, 20]` and layer 20's *input* IS H_{L/2}; the only decoder layer with its own `wkv` (a "Full" layer) is 20, and layers
  21-39 *reuse* its KV (Reindex/Reuse). So "projected from H_{L/2}" is literally "wkv applied to layer 20's input", and the per-decoder-layer W^{KV}_l of eq. (1)
  exists only for the 1 decoder KV-source layer in the shipped config. The released reference path does not implement prefill-skips-decoder or bounded
  replay (deployment features in vLLM/SGLang/kernel stack, not in the demo code).

### CSA2 vs CSA (Sec 2.3, 2.3.1, 2.3.2)
Pure CSA2; **HCA (m'=128) removed** (Sec 1 diff list). V4 used alternating CSA(m=4, overlapping 2m=8-source windows) and HCA (m'=128).
- Compression ratio per layer (config `compress_ratios`, 43 entries = 40 + 3 drafter blocks):
      ids 0-1: 0 (SWA only) | ids 2-19: 2 (encoder, 18 layers) | ids 20-39: 1 (decoder, 20 layers) | ids 40-42: 0 (drafter blocks, SWA)
  m=2 non-overlapping softmax pooling in the encoder; m=1 in the decoder = no sequence compression (a "compressor" of group size 1; softmax over one
  element is 1). V4: m=4 overlapped (each entry from 2m tokens, with absolute positional bias in the pooling softmax) and m'=128.
- CSA2 simplifications: (i) overlap removed; (ii) absolute positional embedding inside compression removed; (iii) **indexer K is a projection of the main KV entry**
  (`k = k_norm(wk(latent))`, stored FP4) instead of CSA's separate compression path from hidden states.
- Compression operator (V4 formula, code form for V4.1): C_i^comp = sum_j softmax_j(Z_j + bias) (.) C_j over the group
  (code: `kv = (kv * score.softmax(dim=2)).sum(dim=2)`, then `self.norm(kv)`; fp32 `kv_state`/`score_state` buffers carry partial groups in decode) [verify bias term for V4.1].
- Per-layer modes (statically configured; all modes compute their own main Q and SWA KV):
  * **Full**: computes own main KV (`wkv`), own indexer Q, indexer K from main KV, runs indexer -> fresh top-k.
  * **Reindex**: reuses the latest main KV and its indexer K; computes own indexer Q, rescores, fresh top-k.
  * **Reuse**: reuses latest main KV *and* latest top-k indices; no indexer Q, no scoring.
- Layer assignment, derived from config and 2.1 text (consistent with `kv_source_layer_ids=[2,8,14,20]`, `index_source_layer_ids=[2,8,14,20,24,28,32,36]`, `candidate_source_layer_id=20`):
      encoder ids 2-19: three groups of six: [2..7] Full@2, Reuse 3-7; [8..13] Full@8; [14..19] Full@14.
      decoder ids 20-39: five groups of four: [20..23] Full@20 (+3 Reuse); [24..27] Reindex@24 (+3 Reuse); Reindex@28, @32, @36.
  Hence only **4 distinct global KV tensors** exist per token: 3 encoder ones at m=2 (N/2 entries each, from H_2, H_8, H_14 inputs) and 1 decoder one at m=1 (N entries, from H_20).
- Hierarchical Sparse Indexer (2.3.2): layer 20 scores all causally visible positions, takes top-512, and also block-max pools scores (block 8), keeps the top 2048 blocks
  -> 16384 candidate positions (`candidate_topk_blocks=2048`, `candidate_block_size=8`). Layers 24/28/32/36 score only that pool and select top-512. Per-query indexing
  cost becomes independent of N after the first scan.
- Indexer: `index_n_heads=32` (V4-Flash 64), `index_head_dim=128`, `index_topk=512` (V4-Flash 512, V4-Pro 1024). Score (V4 form; code agrees):
      I_{t,s} = sum_h w_{t,h} * ReLU(q_{t,h} . K_s^I),   index_score = (relu(einsum(q, k)) * weights).sum(heads), top-k, masked causally.
  Attention then runs over {selected main-KV entries} U {SWA KV of the last 128 tokens}, with the V4 per-head learnable **attention sink**
  (denominator + exp(z'_h); code: `self.attn_sink`, passed to `sparse_attn`), softmax scale = head_dim^-1/2 (code), shared KV head, partial RoPE (compressed entries use
  theta=160000 + YaRN; SWA uses theta=10000, no YaRN, code `precompute_freqs_cis`).
- FP4 main KV (2.4.4): E2M1 values + one E4M3 scale per 16 channels (NVFP4 without the second-level global scale); range 448*6=2688 vs bound: trained RMSNorm weight max ~11,
  post-norm KV latent L2-norm ~ sqrt(512) so |entry| <= ~22.6, observed max ~10. Applied post-RoPE, to RoPE and non-RoPE dims alike; QAT in post-training; SWA KV stays FP8.
  (V4: BF16 RoPE dims + FP8 rest.)
- 890 B/token [my analysis, reconstruction, not in paper]: entry = 512 FP4 (256 B) + 32 scales = 288 B. Encoder 3 sources x 1/2 entry x 288 = 432 B; decoder 1 x 288 = 288 B; sum 720 B.
  Indexer K 128-d FP4: with 64 B + 4 B scale = 68 B, sources 3 x 1/2 + 1 = 2.5 entries = 170 B => 890 B exactly. Plausible but the 68 B indexer-entry layout is a guess [verify in `kernel.py`].

### MoE (2.1, Sec 4; config)
384 routed + 1 shared expert, top-6, expert dim 2304, every layer MoE (no dense layers), SwiGLU with clamp: `up in [-10,10]`, `gate <= 10`, scoring `sqrtsoftplus`,
`noaux_tc` bias top-k selection (bias only for selection, unbiased scores as weights), `norm_topk_prob=True`, `routed_scaling_factor=1.5`.
Gate code: `weights = scores.gather(topk); weights /= weights.sum()+1e-20; weights *= route_scale`; output = shared + sum_k weights_k E_k(x).
- Encoder vs decoder MoE: no difference in config (single set of keys) => identical. The drafter has its own MoE: 128 routed, top-3 (`dspark_*`).
- vs V4: 384 experts (= V4-Pro; V4-Flash 256), expert dim 2304 (Flash 2048, Pro 3072), route scale 1.5 (= V4-Flash; Pro 2.5). `num_hash_layers` (V4: 3 hash-routed layers) is **absent** from the
  V4.1 config -> hash routing apparently removed/default off [UNKNOWN which; verify `Gate`/`MoE` code].
- New: **modality-specific correction biases** (separate `bias_vl` for image tokens, selected by `image_mask`; selected by token type; updated independently from their own expert loads).
- Balancing: auxiliary-loss-free bias update speed 0.001 (text and image), plus a sequence-level balance loss weight 1e-4 (Sec 4).

### Residual: mHC (2.4.1) and norms
- mHC kept: n=hc_mult=4 streams, 20 Sinkhorn-Knopp iterations, eps 1e-6. Stream X_l in R^{n x d}: X_{l+1} = B_l X_l + C_l F_l(A_l X_l), (A,B,C)=H(X_l), B doubly stochastic
  (Sinkhorn on exp(B~)), A = sigma(A~), C = 2 sigma(C~) (V4 formulas; V4.1 `hc_attn_fn` shape [(2+n)n, n d] = [24, 4d], scale [3], base [24]; coefficients from RMSNorm(vec X) projected, fp32).
- **Single-Pass mHC** (new): input mixing uses the *previous* block's coefficient:
      X_{l+1} = B_l X_l + C_l F_l(A_{l-1} X_l),  (A_l,B_l,C_l) = H(X_l)
  removing the reduce-then-reuse dependency, enabling one fused pass (traffic (2n+2)d vs V4's (4n+4)d). "Negligible performance degradation". The shift is implemented in `Block.forward` (`x = hc_pre(x, pre_mix)` with `pre_mix`
  returned by the previous sublayer). Pre-training keeps the multi-kernel (unfused) implementation of the shifted rule [verify: sentence is ambiguous on whether pre-training used the shifted rule; code says the architecture is shifted].
- Norms: RMSNorm pre-sublayer (`attn_norm`, `ffn_norm`), RMSNorm on q-latent (`q_norm`), KV latent (`kv_norm`), indexer K (`k_norm`), compressor output; V4's argument "no QK-Clip needed since q/kv are RMS-normed" carries over. Final: `hc_pre`
  collapse -> `norm` -> head. Embedding is repeated n times to start the streams.
- MTP: **not used in backbone pre-training** (Sec 2.1: "We omit the MTP module during backbone pre-training"); replaced by DSpark (V4: 1 MTP layer trained jointly, V3 strategy).

### Engram (2.4.2) — new
2 modules at layers 1 and 14 (0-indexed), 196B total; n-gram orders {2,3,4}, 8 hash heads, head_dim 256 (2048 per order), ~16M-row tables per (order, head) with distinct prime sizes
(`engram_num_embeddings = [384006168, 384016682]` = 3*8*16M; x256 dims x2 = 196B, [my analysis] consistent). FP8 tables, no short causal conv (dropped vs original). Lookup is hash-deterministic -> host-memory RDMA
prefetch. Code (`engram.py`): `kv = wkv(embed(hash_ids))`; `key` per stream, `dot = <h, q_w*k_w*key> / (rms(h) rms(key) sqrt(d))`; `gate = sigmoid(sign(dot) sqrt(max(|dot|, clamp)))`;
`h <- h + gate * value` added to every mHC stream; masked off for image tokens. LR x5 for Engram tables.

### DSpark drafter (2.4.3) — replaces MTP
3 blocks (`num_nextn_predict_layers=3`, ids 40-42, ratio 0 = pure SWA 128), block of 5 draft positions in one pass (`dspark_block_size=5`), Markov head (`dspark_markov_rank=256`), confidence head, input = mean-over-streams hidden
states of backbone layers 37-39 (`dspark_target_layer_ids`); drafter MoE 128 experts top-3. Trained **after** pre-training with frozen backbone; in post-training trained alongside, no gradient into the backbone.

### Vision (2.1.1, Sec 4; config `vision_config`)
DeepSeek-ViT, from scratch: 32 layers, d=1024, 16 heads, MLP 2816 (SwiGLU), patch 14 via a **linear** patch embedding (not conv, "for Muon compatibility"), RMSNorm, **2D-RoPE** (arbitrary resolution), up to ~1344x1344.
3x3 pixel-unshuffle (downsample_ratio 3, 9x fewer tokens, `max_image_tokens=1024` = (1344/14)^2/9), 2-layer MLP projector with hidden 5120 -> backbone d=5120. Visual embeddings are **inserted at image-token positions of the input
embedding sequence** and processed jointly (no cross-attention, no separate vision stream; code asserts image spans are prefilled in one chunk). Pre-training of the tower: SigLIP sigmoid loss on ~47B pairs at 224 px, then autoregressive with a 4B MoE LLM on 236B tokens at 544-1344 px;
in backbone pre-training the tower is frozen until the LR-decay stage (final norm + projector trainable), then unfrozen at reduced LR. Data 45T tokens, text:multimodal = 7:1.

### Optimisation and parameterisation (2.5, Sec 4) — new vs V4 flagged
| item | V4.1-Flash | V4 |
|---|---|---|
| Muon on | all backbone linear weights, Engram projections, VL projector, ViT | all non-(embedding, head, mHC static, RMSNorm) modules |
| head-wise Muon | **Q and K weights split by head, one NS preconditioner per head** (wq_b: 64 x [1280x512]) | vanilla (UNKNOWN for K) |
| update-RMS match | `O = NS(.) * sqrt(max(n,m)) * gamma`, **gamma = 0.18** (entry-RMS = 0.18, shape independent; same LR as AdamW) | same form (Alg. 1); value not found [verify] |
| Muon momentum / WD | 0.95 / 0.1 decoupled, Nesterov | UNKNOWN |
| NS coefficients | not stated in V4.1 fetch; V4: hybrid 10 steps (8 x (3.4445,-4.7750,2.0315) then 2 x (2,-1.5,0.5)) [assume same, verify] | as left |
| embedding / head / Engram tables | **Sinkhorn-balanced update** (new, below), Nesterov momentum, no WD, K=11, tau=1e-3, eps=1e-20, gamma=0.18 | AdamW |
| AdamW | norms + non-matrix params; betas (0.9, 0.95), **eps 1e-20**, WD 0.1 (not on biases/scales) | UNKNOWN |
| LR | warmup 2000 steps to **2.6e-4**; constant to 28T tokens; cosine to **2.6e-5** by 40T; constant 2.6e-5 to 45T; one LR for Muon (via gamma) and AdamW; Engram x5 | UNKNOWN |
| batch | fixed **100.6M tokens** (= 96 Mi); seq 64K from scratch (sparse attention trained from scratch), 1M from 34T tokens | UNKNOWN |
| init | `initializer_range 0.02` in config; paper gives **no init std** | UNKNOWN |
Sinkhorn-balanced update (Alg., 2.5): `M = b M + (1-b) G; Ghat = b M + (1-b) G`; rho_i = ||Ghat_i||_2; zero rows with rho_i <= tau * mean(rho); then K (odd, 11) alternating row-l2 / column-l2 normalisations;
`Delta = sqrt(n) * U^(K)` (unit row RMS); `W <- W - gamma*eta*Delta`. Approx row-RMS = column-RMS = 1 ("one row = one token/n-gram identity; one column = one feature"). Chosen to cut optimiser-state memory vs Adam (one momentum, no second moment).

**CSA2 and its indexer are trained from the start of pretraining** (checked 2026-10-03 against the arXiv HTML v1, §4, verbatim): "During pre-training, we train DeepSeek-V4.1-Flash on a large-scale multimodal corpus comprising 45T tokens. Sparse attention is trained from scratch at a sequence length of 64K, without any dense attention warmup stages." (V4 had a 1T-token dense warm-up, see the V4 note §F.)

## V4 vs V4.1-Flash diff table
| item | V4-Flash (config / paper) | V4-Pro | V4.1-Flash |
|---|---|---|---|
| total / active params | 284B / 13B | 1.6T / 49B | 552B backbone (+196B Engram) / 8B prefill, 16B decode |
| layers, d | 43, 4096 | 61, 7168 | 40 (20 enc + 20 dec), 5120 |
| heads x head_dim, KV heads | 64 x 512, 1 | 128 x 512, 1 | 64 x 512, 1 |
| q_lora / o_groups x o_lora | 1024 / 8 x 1024 | 1536 / 16 x 1024 | 1280 / 8 x 1024 |
| global attention | CSA (m=4, overlap 2m, abs. pos. bias) + HCA (m'=128) alternating; first 2 layers SWA-only (Flash), pattern `[0,0,4,128,4,128,...,4,0]` | `[128,128,4,128,...,4,0]` | **pure CSA2**: 2 SWA, 18 enc m=2 (no overlap), 20 dec m=1; no HCA |
| KV source | each layer computes its own | same | **4 source layers** (2, 8, 14 enc; 20 dec, fed by H_{L/2}); other layers reuse (Reuse/Reindex) |
| top-k indices | per layer | per layer | per layer group; Reuse layers share; hierarchical candidate pool (2048 x 8) |
| indexer | 64 heads x128, top-k 512; K from separate compression | 64 x128, top-k 1024 | 32 x128, top-k 512; K = projection of main KV |
| KV cache | BF16 RoPE dims + FP8 rest | same | FP4 main KV (E2M1 + E4M3/16ch), FP8 SWA; 890 B/token (~1/4); persistent ~1/8 (bounded replay) |
| sliding window | 128 | 128 | 128, decoder SWA bounded replay |
| MoE | 256 routed, top-6, 1 shared, dim 2048, scale 1.5, 3 hash layers | 384, top-6, dim 3072, scale 2.5, 3 hash | 384, top-6, 1 shared, dim 2304, scale 1.5, no hash key; modality biases |
| router | sqrtsoftplus, noaux_tc | same | same (+ `bias_vl`) |
| residual | mHC n=4, 20 Sinkhorn iters (multi-pass) | same | mHC n=4, 20 iters, **single-pass (A_{l-1})** |
| RMSNorm eps | 1e-6 | 1e-6 | **1e-20** |
| MTP | 1 layer, joint | 1 | none in pre-training; **DSpark** 3 blocks, post-trained, frozen backbone |
| extra memory | none | none | **Engram** 196B at layers 1, 14 |
| vision | none | none | DeepSeek-ViT 32L/1024, 2D-RoPE, 3x3 unshuffle, 2-layer MLP |
| embedding/head optimiser | AdamW | AdamW | Sinkhorn-balanced momentum |
| Q/K Muon | vanilla | vanilla | head-wise |
| weight quant | FP8 128x128 blocks, FP4 experts | same | FP8 32x32 blocks, FP4 experts |
| pre-train tokens | 32T | 33T | 45T (7:1 text:MM) |

## Engine requirements (each new mechanism as a general primitive)
1. **Multi-consumer tensors (cross-layer KV/index reuse).** A tensor (K/V latent, indexer K, top-k mask) produced once and read by c layers; its producing parameters (`wkv`, `wk`, compressor `wgate`) receive
   gradient sum_{consumers} G_c. Primitive = "fan-out node with multiplicity c". Rules to derive: (a) backward: gradient of the shared parameter scales like c under aligned (LLN) consumers, sqrt(c) under independent; (b) update response: an
   orthogonalised/scale-invariant update has size independent of c, but the *function-space* effect is felt at all c consumers, so total loss sensitivity ~ c (alignment-knob); (c) depth: with group size fixed (c=6 enc, 5 dec) c = O(1), no change in exponents; if
   c grows with L the shared parameter needs LR ~ 1/c. This is the same machinery as weight tying and as a shared residual-scaled branch; **no new subsystem** if graph edges can have fan-out > 1 with a per-edge multiplier.
   Tracked in the engine as a symbolic power "multiplicity" on the producer, not an axis.
2. **Encoder/decoder split.** Both halves have identical layer shapes and scale together (1:1), so one depth axis L with a *phase* index suffices; equal-width => no second width axis. A general model with different widths would need two width axes
   (or an axis ratio r = d_dec/d_enc held constant) and the memory interface (`wkv` of the first decoder layer maps d_enc -> 512) is then a rectangular matrix whose fan_in is an encoder axis. Requirement: stream-to-memory "bridge" = ordinary linear from the final encoder stream (fan_in d), no residual multiplier,
   output normalised by `kv_norm`. Depth-mu-P residual factor applies to each half's blocks, but the bridge branch is *not* a residual branch: H_{L/2} receives gradient from (i) the whole decoder residual path and (ii) the KV bridges, summed.
3. **Output-normalised matrices are scale-invariant (gauge).** `wq_a->q_norm`, `wkv->kv_norm`, indexer `wk->k_norm`, compressor output norm: outputs are RMS-normalised, so init scale is a pure gauge and the effective LR on such W goes as 1/||W||^2 (same structure as nGPT/sphere); WD interacts. The engine's geometry layer
   already has "free vs sphere" manifolds; it needs to *derive* that a parameter followed by RMSNorm is scale-invariant (structure, not role). Relevant also for mHC coefficient projections (RMSNorm(vec X) @ W then sigmoid/Sinkhorn).
4. **Softmax pooling (compression m=2, m=1).** C^comp = sum_j softmax_j(Z_j+b) C_j: convex combination of group members; init-scale constant = 1/sqrt(effective sample size) = 1/sqrt(1/sum s_j^2) for independent C_j (m=2 uniform: 1/sqrt2... under equal weights output RMS = RMS(C)/sqrt(2));
   m=1 degenerates to identity. Correlated adjacent tokens break independence: flag like causal attention. Quadrature/closed form: the unit-scaling constant needs the pooling weights' distribution (softmax of Gaussian scores).
5. **Sparse top-k attention.** Attention over a fixed number of keys k_eff = 512 + 128 (window) independent of N. Softmax-attention scale rules with N replaced by k_eff; selection is a non-differentiable mask (indexer receives gradient only through whatever auxiliary path DeepSeek uses: UNKNOWN [verify]). Engine: attention primitive with `keys_attended` as a symbolic quantity (min(N, k)), and a "selection" primitive with zero backward.
6. **Attention geometry.** n_h*head_dim = 6.4 d (inner width independent of model width), shared K=V (MQA, 1 head), per-head learnable sink in the denominator, attention-sink + score scale head_dim^-1/2 (not 1/head_dim): engine needs the attention inner width as its own axis, MQA sharing as a fan-out (see 1: the single KV latent is consumed by 64 heads), and the sink as a constant added to the softmax denominator (scale: it matters only when logit scale ~ 1).
7. **Grouped (block-diagonal) output projection.** `wo_a` = 8 independent [4096 -> 1024] blocks then `wo_b` [8192 -> 5120]: a block-diagonal linear is g independent matrices with fan_in = n_h*head_dim/g; engine must take fan_in per block (not total). Same for head-wise Muon (per-head [1280x512] blocks): optimizer transform must use the *block* operator norm (sqrt(max(n,m)) with block dims), derived from "Muon on a block-structured parameter".
8. **mHC with a one-block lag.** Stream expansion by constant n=4; B doubly stochastic => ||B||_2 <= 1 (norm-preserving by construction); C = 2 sigma(.) and A = sigma(.) are bounded gates. Single-pass adds a delay in the coefficient used for input mixing; for scale rules the lag is irrelevant (A is a bounded gate), but the engine's graph must allow a "coefficient from a different position in the stream" edge without treating it as a different primitive.
9. **Engram (hashed n-gram embedding + gated injection).** Sparse lookup (embedding family: input is one-hot over ~384M rows, ell_inf input norm), followed by a projection (`wkv`) and a normalised-dot gate: gate = sigmoid(signed sqrt(|dot|)), added to all n streams. Embedding-style rule (row update independent of fan-in); gate input is dot/(sqrt d * rms*rms) = O(1) by construction (a cosine), so the injection scale is gauge-fixed. Needs "gated additive injection into the stream" with a Theta(1) bounded gate (like a residual block with learned multiplier 1.0 init-gate sigmoid(sqrt(clamp)): value at dot=0 is a constant set by `clamp_value` UNKNOWN).
10. **Sinkhorn-balanced optimiser (new optimiser calculus entry).** Update direction with row-RMS and column-RMS both ~1: scale-invariant in gradient magnitude (like sign/Muon), update RMS per entry = gamma regardless of gradient sparsity or token frequency, zero rows masked by `rho_i <= tau*mean`. [my analysis] This is approximately steepest descent under a norm mixing row-l2 and column-l2 constraints (between Scion's RowNorm and ColNorm LMOs for embedding/head); for the engine: step norm = per-row l2 with column balancing, structure = "Sinkhorn(K odd)". Interacts with the exposure rule: a token seen once gets the same row step as a frequent token, so data-exposure (B*a/N) enters only through how often the row is non-masked.
11. **Update-RMS matching with fixed gamma across shapes (0.18) and one LR.** Entry-RMS of the Muon update = gamma for every shape, same as AdamW (Moonlight). In engine terms this is a Adam-like entrywise-O(1) update, so under the aligned/LLN update assumption the pre-activation change scales like fan_in * eta * gamma: this is *not* mu-P-width-transferable by itself (needs eta ~ 1/fan_in), and V4.1 publishes no width sweep. The engine should derive and report the implied per-layer function-space LR rather than assume the recipe transfers.
12. **Router output scale.** `weights` sum to 1 (norm_topk_prob) times `routed_scaling_factor` 1.5, plus unscaled shared expert: output RMS depends on k only through expert-output correlation (sum_k w_k E_k; independent => ~1/sqrt(k) shrinkage, correlated => 1). Needs the same "gate normalisation" rule as HyperP SqrtGate; compare derivations. Modality-dependent bias is a data-conditioned selection (no scale effect, only load).
13. **Training/inference function mismatch (bounded replay).** The deployed function differs from the trained one unless training truncates decoder SWA context identically [UNKNOWN]; the engine analyses the trained function only, but should flag the replay as a deployment approximation.

## Published hyperparameters for comparison with an engine derivation
- Width 5120, depth 40 (20/20), 64 heads x 512 (inner 32768), MQA, q_lora 1280, o 8 x 1024, MoE 384+1, top-6, dim 2304, sparsity 6/384, route scale 1.5, swiglu clamp 10, mHC n=4, Sinkhorn 20.
- Optimiser: Muon momentum 0.95, WD 0.1, update RMS gamma 0.18, AdamW (0.9,0.95), eps 1e-20, WD 0.1; LR 2.6e-4 -> 2.6e-5; batch 100.6M tokens; seq 64K -> 1M; 45T tokens (2000-step warmup).
- Targets for the engine: (a) does the derived hidden-matrix LR (Muon with entry-RMS gamma) ~ constant or ~ 1/fan_in at d=5120 vs V4-Flash d=4096? (V4's LR not found, so cannot test the ratio); (b) AdamW eps 1e-20 and rms_norm_eps 1e-20 mean the epsilon-placement gauge is irrelevant in fp32 (eps never binds), contrast Complete(d)P's eps findings; (c) embedding/head LR = same 2.6e-4 with Sinkhorn gamma 0.18 (row-RMS gamma per row, so embedding row change = eta*gamma per entry, d entries -> row norm sqrt(d) * eta*gamma) vs hidden; (d) mHC coefficient scale constants; (e) KV latent magnitude: post-RMSNorm L2 ~ sqrt(512), trained RMSNorm weight max ~ 11 (observed in training; a gauge-fixed scale to test against the engine's kv_norm gain rule).

## Verify against code / UNKNOWN
- CED training objective, loss weighting, whether bounded replay is simulated in training (decoder SWA context truncation): UNKNOWN. [verify in PDF Sec 4/3.2.2]
- Whether the paper's per-decoder-layer W_l^{KV}, W_l^{Z} (eq. 1) exist for more than layer 20: shipped config says kv sources are only {2,8,14,20}; Reindex/Reuse layers reuse. [verify `model.py` `Attention`, `kernel.py`]
- Compressor details for V4.1 (positional bias term, how m=1 handled, `wgate` shape); indexer training signal (how the non-differentiable top-k path is trained); indexer-K cache byte layout (890 B reconstruction above).
- V4.1 init std/scheme, mHC init (alpha scalars, static S matrices), Muon NS coefficients/steps for V4.1, head-wise Muon implementation (K weight = single `wkv`?), Muon LR multiplier for mHC/Engram, V4 LR/batch/WD for a direct comparison: UNKNOWN (V4 numbers not retrievable from the fetched excerpt either).
- Hash-routing layers in V4.1 (config key absent), balance details per encoder/decoder, DSpark loss weights, Engram `clamp_value`, `wkv` Engram shapes.
- Active-parameter definition: whether 16B/8B include embeddings/head/Engram lookups (my arithmetic: embeddings+head ~ included in decode).
- The fetch tool judged the released `model.py` a "pure decoder-only single stack" with per-layer caches; this must be reconciled by reading the file (deployment kernels may implement CED outside `inference/model.py`).

## Critiques
- "Encoder-decoder" is a misnomer relative to the classic form: same sequence, causal, equal-width, identical layer shapes; the only structural asymmetry is that decoder layers' global K/V come from H_{L/2} (via one source layer) instead of their own stream. It is better described as "KV bottleneck at mid-depth + prefill-skips-upper-half" (an inference-cost architecture). Quality implication: the decoder cannot refine global memory with its own deeper features for *past* tokens, only for the current query.
- Bounded replay is an approximation unless the decoder SWA context of the first replayed token is accounted for: at decoder layer l the SWA KV of token N-128 depends on the layer-(l-1) states of tokens N-256..N-128, which are never computed in prefill. Either decoder SWA KV of those tokens is approximated or training masks it identically: paper does not say.
- Many reported gains (890 B/token, 1/8 persistent) are deployment/accounting claims, with no ablation tables found for CED, cross-layer reuse, single-pass mHC or FP4 (the fetch of Sec 2-4 returned none). Treat the architecture as a recipe, not a validated ablation.
- Optimiser recipe is Adam-matched (gamma 0.18, one LR 2.6e-4), not mu-P; no width/depth transfer evidence is given. A conventional mu-P derivation would predict a 1/fan_in LR on hidden matrices for fixed update entry-RMS: this is a direct engine-vs-recipe comparison, not a claim of error (alignment assumptions may differ with 1M-token training and Muon's flat spectrum).
- eps = 1e-20 for AdamW and RMSNorm eliminates epsilon from the gauge discussion, but also removes any protection in bf16 paths; they rely on fp32 norms and clamps (swiglu_limit 10).
