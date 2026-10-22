# DeepSeek-V4 (Pro and Flash) — frontier architecture note

## Citation
- **Checked against `docs/papers/deepseek_v4.md` and `docs/papers/deepseek_v32.md`.**
- Title: *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. DeepSeek-AI (319 authors).
  arXiv 2606.19348v1 (cs.CL). The abs page lists a submission date of "April 26, 2026", which does not match the
  2606 prefix of the ID; treat the date as unverified. Section/equation numbers below are from the arXiv HTML v1.
- Released code (primary): huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference (`model.py`, `kernel.py`,
  `config.json`, `convert.py`, `generate.py`). The paper says (Sec. 2.3) the code "specify[ies] more details
  unambiguously". Inference only: **no training code, no init code, no optimizer code**.
- Configs (primary): `config.json` of DeepSeek-V4-Pro and DeepSeek-V4-Flash on Hugging Face (HF key names below).
  The Pro values were cross-checked against `inference/config.json` (raw download); Flash values come from the raw
  Flash `config.json` (list lengths, `index_topk`, `routed_scaling_factor` re-checked by download).
- Builds on: mHC, Xie et al., arXiv 2512.24880 (*mHC: Manifold-Constrained Hyper-Connections*); HC, Zhu et al.
  2025 (arXiv 2409.19606); DeepSeek-V3 (arXiv 2412.19437: MLA, DeepSeekMoE, aux-loss-free bias, MTP, init 0.006,
  grad-clip 1.0); DeepSeek-V3.2 (arXiv 2512.02556: DSA lightning indexer, indexer KL loss); Muon (Jordan 2024),
  Moonlight/Kimi K2 (Liu et al. 2025: RMS matching, QK-Clip); DeepSeekMoE (Dai 2024); Hash layers (Roller 2021).
- Every fact below is tagged `[P§x]` = V4 paper section, `[C]` = HF config key, `[M]` = `inference/model.py`,
  `[K]` = `inference/kernel.py`, `[V3]`/`[V3.2]`/`[mHC]` = those papers. Anything else is **UNKNOWN** or marked
  *(my analysis)*. No secondary blog was used as a source of fact.

## Core idea (one paragraph)
A 1M-context MoE whose three architectural changes vs V3 are: (1) **hybrid compressed attention** — CSA
(compress every m=4 tokens with learned softmax pooling, then lightning-indexer top-k) interleaved with HCA
(compress every m'=128, dense over compressed entries), both single-KV-head MQA with shared K=V, a 128-token
sliding-window branch, attention sink, per-head q RMSNorm, partial RoPE, grouped low-rank output projection;
(2) **mHC** residual: n_hc=4 streams with a Sinkhorn doubly-stochastic mixing matrix and sigmoid read/write
vectors; (3) **Muon** for almost all matrices with RMS-matched updates so the AdamW lr/wd are reused. MoE keeps
DeepSeekMoE but swaps sigmoid router for sqrt(softplus), adds hash routing in the first 3 layers, drops node-limited
routing. Stability is bought by param-free QK RMSNorm (no QK-Clip), SwiGLU clamping, and "anticipatory routing".
Scale: Pro 1.6T total/49B active/33T tokens; Flash 284B/13B/32T [P§4.2.1, §4.2.2].

## Model configuration (both sizes)
| Quantity | Flash | Pro | Source |
|---|---|---|---|
| layers (excl. MTP) | 43 | 61 | C `num_hidden_layers`, P§4.2.1 |
| hidden d | 4096 | 7168 | C `hidden_size` |
| vocab / tied emb | 129280 / no | same | C `vocab_size`, `tie_word_embeddings=false` |
| query heads n_h / KV heads | 64 / 1 | 128 / 1 | C `num_attention_heads`, `num_key_value_heads` |
| head dim c (incl. 64 RoPE dims) | 512 | 512 | C `head_dim`, `qk_rope_head_dim=64` |
| query latent d_c (`q_lora_rank`) | 1024 | 1536 | C |
| out groups g / d_g (`o_lora_rank`) | 8 / 1024 | 16 / 1024 | C `o_groups`, `o_lora_rank` |
| per-group out fan-in c·n_h/g | 4096 | 4096 | derived (64·512/8, 128·512/16) |
| CSA compress m / HCA m' | 4 / 128 | 4 / 128 | C `compress_ratios`, P§4.2.1 |
| indexer heads n_h^I / dim c^I / top-k | 64 / 128 / 512 | 64 / 128 / 1024 | C `index_*`, P§4.2.1 |
| sliding window n_win | 128 | 128 | C `sliding_window` |
| layer pattern (ratio per layer) | L0,L1 = 0 (pure SWA); L2.. alternate 4,128,4,128,...; L42=4 | L0,L1 = 128 (HCA); L2.. alternate 4,128,...; L60=4 | C `compress_ratios` (44 / 62 entries: last entry 0 = MTP block) |
| routed experts / top-k / shared | 256 / 6 / 1 | 384 / 6 / 1 | C `n_routed_experts`, `num_experts_per_tok`, `n_shared_experts` |
| expert hidden (routed and shared) | 2048 | 3072 | C `moe_intermediate_size`; M `Expert`/`MoE` (shared uses same inter dim) |
| MoE in all layers; hash layers | all 43; first 3 | all 61; first 3 | P§4.2.1, C `num_hash_layers` (no dense FFN layer at all) |
| router score / `routed_scaling_factor` | sqrtsoftplus / 1.5 | sqrtsoftplus / 2.5 | C `scoring_func`, `routed_scaling_factor` |
| `swiglu_limit` | 10 | 10 | C; M `Expert.forward` |
| MTP depth | 1 | 1 | C `num_nextn_predict_layers`, P§4.2.1 |
| mHC n_hc / Sinkhorn iters / `hc_eps` | 4 / 20 / 1e-6 | same | C `hc_mult`, `hc_sinkhorn_iters`, `hc_eps` |
| RMSNorm eps | 1e-6 | 1e-6 | C `rms_norm_eps` |
| RoPE | theta 10000 (SWA-only layers, no YaRN); `compress_rope_theta` 160000 + YaRN factor 16, orig. 65536, beta_fast 32, beta_slow 1 (all layers with ratio>0) | same | C; M `Attention.__init__` |
| max context | 1,048,576 | 1,048,576 | C `max_position_embeddings` |
| `initializer_range` | 0.02 | 0.02 | C (HF template key; **not used by `model.py`**; see UNKNOWN) |

## Exact rules / formulas

### A. Compressed attention (shared by CSA and HCA)
Per layer (`Attention` in M), x = attn_norm(hc_pre output):
1. Query: `qr = q_norm(wq_a(x))` (d→d_c, learned RMSNorm, eps 1e-6); `q = wq_b(qr)` reshaped to (n_h, 512);
   then **parameter-free per-head RMSNorm** `q *= rsqrt(mean(q^2)+eps)`; RoPE on last 64 dims. [M, P§2.3.3]
2. Window KV: `kv = kv_norm(wkv(x))` (d→512, ONE head, learned-weight RMSNorm); RoPE on last 64; the same tensor is
   key and value. The last n_win=128 positions are kept uncompressed. [M]
3. Compressed KV (Compressor), per layer with ratio r in {4,128}:
   - Linear maps `wkv`, `wgate`: d→coff·512 (fp32 params, fp32 compute), coff = 2 if r==4 else 1; learned
     positional bias `ape` in R^{r × coff·512}. [M `Compressor`]
   - HCA (r=m'=128, no overlap): `S = softmax_over_block(Z + B)` per channel, `C_i = sum_j S_j ⊙ C_j` over the r
     tokens of block i. [P eq. 20-23, M]
   - CSA (r=m=4, overlapped): each output i pools 2m entries — the m current-block entries (from one half of the
     2·512 projection) and the m previous-block entries (the other half), single softmax over the 2m entries per
     channel (previous block of block 0 = -inf logits / zero values). [P eq. 9-12, M `overlap_transform`]
   - Then `kv = RMSNorm(kv)` (learned weight, applied **after** pooling in the code; the paper text says the
     normalisation is applied "just before the core attention", which is equivalent in effect), RoPE on last 64
     dims using position of the block start (`freqs_cis[:cutoff:ratio]`). [M]
   - Entry i exists only for tokens t with floor(t/r) > i, i.e. causal at block granularity. [P§2.3.1, M]
4. Selection. HCA: all visible compressed entries. CSA: lightning indexer top-k (below). Window entries are always
   included; the final index set is `window ∪ selected`. [M `get_window_topk_idxs`, `get_compress_topk_idxs`]
5. Core attention [K `sparse_attn_kernel`]: logits `q·kv / sqrt(512)` (scale `head_dim^-0.5`), **one joint softmax
   over window + compressed entries**, with a learnable per-head sink: denominator gets `+ exp(attn_sink[h])`
   (init UNKNOWN), values = keys (MQA, K=V, 512-dim including the RoPE dims). [P eq. 27, M, K]
6. Output: inverse RoPE (position -i) on o's last 64 dims; reshape heads into g groups; `wo_a` per group
   (4096→1024, bf16, no nonlinearity); concatenate g·1024; `wo_b` (g·1024→d). **No sigmoid/output gating.** [M]

Indexer (CSA layers only) [M `Indexer`, P eq. 13-17]:
- `q^I = wq_b(qr)` with the SAME latent `qr` as the main query, → 64 heads × 128; RoPE on last 64 dims, then
  randomised-Hadamard-style rotation `hadamard_transform(x, scale=128^-0.5)` and FP4 simulation.
- Indexer keys: its own Compressor (r=4, overlap, head dim 128, Hadamard-rotated, FP4-quantised).
- `w^I = weights_proj(x) * (128^-0.5 · 64^-0.5)` (per-head, token-dependent, can be negative), 64 values.
- `I_{t,s} = sum_h w^I_{t,h} · ReLU(q^I_{t,h} · K^IComp_s)`, `topk(I_{t,:}, min(index_topk, #visible))`.
- Training signal for the indexer: **not stated in V4**. In `model.py` the score only feeds `topk`, so no LM-loss
  gradient reaches the indexer parameters through selection; V3.2 trained it with
  `KL(p_t || softmax(I_t))`, p = L1-normalised head-summed main attention, indexer input detached [V3.2 §2.1.1,
  eq. 3-4]. V4 only says a short stage "warm[s] up the lightning indexer" before sparse training [P§4.2.2].
  Assume V3.2's KL loss (**verify**).

Compression as a linear operator (engine view): with weights frozen, `C^Comp = P_{S} C`, where each output
row is a data-dependent convex combination over r (or 2r) positions per channel, followed by RMSNorm. At
`Z+B ≈ const` the pooled RMS of independent unit-RMS inputs is `1/sqrt(r)` (`1/sqrt(2r)` for CSA); the post-pool
RMSNorm erases that scale, so the pooling weights set only the *direction*.

### B. MoE [P§2.1, M `Gate`/`Expert`/`MoE`, V3 §2.1.2]
- `s = sqrt(softplus(W_g x))` (fp32). Selection score `s + b` (b: per-expert fp32 bias, trained by the V3 sign rule:
  after each step b_i -= γ if overloaded, += γ if underloaded, γ=0.001 [P§4.2.2, V3 eq. 16]); top-6.
- Gate value uses the **unbiased** s: `g_i = s_i / sum_{j in topk} s_j × route_scale` (route_scale 1.5 Flash / 2.5 Pro).
- Expert: `w2( silu(min(w1 x, 10)) ⊙ clip(w3 x, -10, 10) )`, computed in fp32; the gate value multiplies before `w2`.
- `y = sum_{i in topk} g_i E_i(x) + E_shared(x)` (shared weight exactly 1, same width as one routed expert).
  Routed weights sum to route_scale, so the routed:shared coefficient ratio is 1.5:1 (Flash) / 2.5:1 (Pro).
- Hash layers (first 3, all layers are MoE): experts = frozen int table `tid2eid[token_id]` (vocab × 6, not
  trainable, construction UNKNOWN); no bias; gate values still `sqrtsoftplus(W_g x)` normalised × route_scale.
  The miniature replica takes this table as input; its registry bundles an explicitly synthetic balanced cyclic
  schedule, which is not a claim about the unpublished table or token-frequency exposure.
- Balance: aux-loss-free bias (above) plus sequence-wise loss `α Σ_i f_i P_i`, `α = 1e-4`, `f_i = (N_r/(K_r T))
  Σ_t 1[i in topk]`, `P_i = (1/T) Σ_t s_i/Σ_j s_j` [V3 eq. 17-20, α from P§4.2.2]. Node-limited routing removed.
- Anticipatory Routing (stability): routing indices at step t computed from parameters θ_{t-Δt} (cached in advance);
  triggered on-demand after a loss spike with short rollback, ~20% overhead while active. Δt UNKNOWN. [P§4.2.3]

### C. mHC residual stream [P§2.2, M `Block.hc_pre/hc_post`, K `hc_split_sinkhorn_kernel`, mHC §4.2]
State X_l ∈ R^{4×d}. Embedding output is copied to all 4 streams, unscaled (`h.unsqueeze(2).repeat(...)`) [M].
Every sublayer (attention and FFN are separate mHC layers, each with its own parameters) does
`X' = B X + C^T F(A X)` with (paper eq. 1-8):
- `x̂ = RMSNorm(vec(X))` with **no learned weight** (`x * rsqrt(mean(x^2)+eps)`), vec in R^{4d}.
- raw mixes (24 numbers = n² + 2n): `mixes = hc_fn @ x̂`, `hc_fn ∈ R^{24 × 4d}` (fp32) = [W^pre | W^post | W^res].
  `Ã = α_pre·mixes[0:4] + S_pre`, `C̃ = α_post·mixes[4:8] + S_post`, `B̃ = α_res·Mat(mixes[8:24]) + S_res`;
  `hc_scale ∈ R^3` = (α_pre, α_post, α_res), `hc_base ∈ R^24` = static biases S (all fp32) [M].
- `A = σ(Ã) + hc_eps` (read vector, in (0,1)); `C = 2σ(C̃)` (write vector, in (0,2)) [K].
- `B`: Sinkhorn on `exp(B̃)`. Code: row-softmax + eps, then column normalise `/(colsum+eps)`, then 19 more
  (row, column) rounds, **ending with a column normalisation** (20 iterations total); eps=1e-6 in every divide [K].
  Paper eq. 8 writes `T_r(T_c(.))` (column first, ends with rows). `hc_post` computes
  `out_k = post_k · F + sum_j comb[j,k] · X_j`, so after the final column step each *output* stream's mixing weights
  sum to 1 exactly and rows only approximately (eps-level + finite-iteration error).
- Layer input is `attn_norm / ffn_norm (RMSNorm, learned weight)` applied to `A X` (a pre-norm block on the
  contracted stream), so the scale of A is erased at the sublayer input; the output re-enters through C.
- Output head: `pre = σ(hc_head_fn x̂ · hc_head_scale + hc_head_base) + eps` (4 weights, one scale), contract the
  4 streams, final RMSNorm (`norm`, learned), untied fp32 `lm_head`. No logit scaling or softcapping in the code.
- Init (mHC paper, 3B/9B/27B models): gating factors α = 0.01 [mHC App. A.1 Table 5]. Static-bias init and
  `hc_fn` init: UNKNOWN (V4 says only "initialized to small values" for α [P§2.2]).
- mHC theory claims: ‖B‖_2 ≤ 1, set closed under products, composite stays doubly stochastic. Measured: max gain
  of the composite mapping ≈ 3000 for unconstrained HC, reduced "by three orders of magnitude" for mHC because the
  finite-iteration Sinkhorn is not exactly doubly stochastic [mHC §5, Fig. 3/7]; the specific value 1.6 appears
  only in a secondary summary (secondary-only: search-result snippet of a Substack summary), not verified.
  Overhead 6.7% of an overlapped 1F1B stage [P§3.4.2, mHC].
- There is **no depth multiplier L^-α anywhere** in the block: branch outputs enter with learned `C ∈ (0,2)`.

### D. MTP [M `MTPBlock`, P§2.1, V3]
One module: `x = e_proj(enorm(embed(ids))) [broadcast over streams] + h_proj(hnorm(h_streams))`, then one full Block
(layer id = n_layers, ratio 0 = sliding-window-only attention, MoE with score routing, not hash), then its own
`hc_head`, `norm` and the shared embedding/lm_head. Loss weight λ = 0.3, dropped to 0.1 at the start of lr decay
[P§4.2.2].

### E. Optimizer [P§2.4, Alg. 1, §4.2.2]
Partition: **AdamW** for embedding, prediction head, mHC static biases and gating factors, all RMSNorm weights;
**Muon** for everything else (this includes the router `W_g`, mHC `hc_fn` projections, all attention/expert
matrices, `wkv/wgate` of compressors, indexer projections, MTP `e_proj/h_proj` — read literally; the paper never
lists `attn_sink`, `ape`, `weights_proj` explicitly, **UNKNOWN**). §4.2.2 repeats the AdamW list *without* mHC
parameters — a paper inconsistency.
Muon step per "logically independent weight" W ∈ R^{n×m} (Alg. 1):
```
M_t = mu·M_{t-1} + G_t                       (mu = 0.95)
O'_t = HybridNS(mu·M_t + G_t)                (Nesterov)
O_t  = O'_t · sqrt(max(n,m)) · gamma         (gamma s.t. RMS(O_t)=0.18)
W_t  = W_{t-1}(1 - eta·lambda) - eta·O_t     (lambda = 0.1, decoupled)
```
Hybrid Newton–Schulz, 10 iterations of `M ← aM + b(MM^T)M + c(MM^T)^2 M` after `M/‖M‖_F`:
steps 1-8 `(a,b,c)=(3.4445,-4.7750,2.0315)`, steps 9-10 `(2,-1.5,0.5)` (stabilises singular values at 1) [P eq. 28].
Check *(my analysis)*: a+b+c = 0.7010 for the first set (singular values land near, not at, 1) and 1.0 with zero
slope at 1 for the second (f(x)=2x-1.5x³+0.5x⁵, f(1)=1, f'(1)=0).
RMS fact *(my analysis)*: for a full-rank orthogonalised O' (all min(n,m) singular values 1),
RMS(O') = 1/sqrt(max(n,m)); hence `O` has RMS = gamma = 0.18 for every shape (the Moonlight rule with 0.2 → 0.18) and
**spectral norm ‖O‖_2 = gamma·sqrt(max(n,m))**, which grows with width.
AdamW: β=(0.9, 0.95), **ε = 1e-20**, wd 0.1 [P§4.2.2]. Same wd/lr scalar for both Muon and AdamW groups (the
point of RMS matching). Whether wd is applied to embeddings/norm gains: UNKNOWN. No QK-Clip: param-free q RMSNorm and
normalised KV "effectively prevent attention logits from exploding" [P§2.4].
Grad clipping, init std: not given in V4; V3 used clip 1.0 and std 0.006 for *all* learnable parameters
[V3 §4.2]; V4 says unspecified details follow V3 [P§2] **but** V4's different optimizer/norm structure makes
carry-over unverified.

### F. Schedule and data [P§4.2.2]
| | Flash | Pro |
|---|---|---|
| tokens | 32T | 33T |
| peak lr (Muon = AdamW) | 2.7e-4 | 2.0e-4 |
| end lr (cosine decay near end) | 2.7e-5 | 2.0e-5 |
| warmup | linear, 2000 steps | same |
| batch (tokens) | ramp up to 75.5M, then constant | ramp up to 94.4M max |
| seq length | 4K → 16K → 64K → 1M | same |
| dense attention before sparse | first 1T tokens | "longer stage" (UNKNOWN length) |
| sparse attention | introduced at 64K, after a short indexer warm-up | same two-stage |
| bias update speed γ / seq-wise α | 0.001 / 1e-4 | same |
| MTP weight | 0.3, then 0.1 at lr decay | same |
**CSA / HCA / indexer are pretraining components, not post-training additions** (checked 2026-10-03 against the arXiv HTML v1, §4.2.2, verbatim): "As for the setups of sparse attention, we first warmup the model with dense attention for the first 1T tokens, and introduce sparse attention at the sequence length of 64K and keep sparse attention during the rest of the training. When introducing attention sparsity, we first set a short stage to warm up the lightning indexer in CSA, and then train the model with sparse attention for most of the training." So top-k sparse attention covers ~31 of Flash's 32T pretraining tokens (unlike V3.2-Exp, where DSA was added to a dense V3.1 checkpoint). Whether the 1T-token "dense" warm-up already uses the compressed (CSA/HCA) KV with all entries selected, or uncompressed full attention, is not stated (UNKNOWN).

Constant lr for most of training (WSD-like: warmup, stable, cosine to 10%). Precision: V3-style FP8 mixed
precision implied (UNKNOWN for V4 pretraining); routed-expert weights shipped as FP4 (MXFP4, 1×32 blocks, E8M0
scales), FP4 QAT for experts and the indexer QK path in **post**-training only [P§5.2.1, C `expert_dtype`].
Sample-level attention masking (no cross-document attention) in pretraining [P§4.1].

## Engine requirements (candidate general primitives)
Each item: what the rule must know. Discrete/non-differentiable parts flagged **[ND]**.
1. **Sequence pooling by learned softmax weights** (`Compressor`): out_i = Σ_j softmax_j(Z_j + B_j) ⊙ C_j over a
   fixed block (r or overlapped 2r), per channel. Forward scale = (RMS of softmax weights)·input RMS ∈
   [1/sqrt(r), 1]; weights are data-dependent (Z = H W^Z, W^Z ∈ Muon group). Needs: a "convex pooling" primitive
   (sum of r terms with weights summing to 1 — contrast the unit-scaling "sum of independent terms" rule where
   weights satisfy Σw²=1), plus the fact that a following RMSNorm removes the scale. Positions = a fixed linear
   (up to the softmax) map along the sequence axis; engine axis kinds: batch / sequence / feature.
2. **Top-k selection gate [ND]** (indexer): index = argsort over ReLU-weighted bilinear scores; the selected set is
   a hard mask on the attention support. No gradient through the index; the indexer is trained by a separate
   KL objective (V3.2) or not at all through the LM loss. Rule needs: support size k (not sequence length) is the
   softmax fan-in at long context: attention fan-in = n_win + min(k, visible) = 128 + 512 (Flash) / 128 + 1024 (Pro)
   for CSA; 128 + n/128 for HCA (**grows with context**). Scaling-axis question: "fan-in" of the softmax mixture is
   a compile-time constant for CSA and a duration/context axis for HCA.
3. **Shared-KV MQA with 1 KV head, K=V, 512-dim**: value = key ⇒ output lies in the span of normalised keys; output
   RMS ≤ RMS(kv_norm weight). Needs: tied K/V tensors (one parameter group `wkv`, one RMSNorm) and attention
   logit scale `1/sqrt(c)` with q param-free RMS-normalised (|q|_rms = 1) and k RMS = |kv_norm.weight|: logits
   bounded by `sqrt(c)·g`, typical `g·O(1)`. **This is neither 1/d (μP) nor unnormalised 1/sqrt(d): engine must
   treat it as "normalised-q·normalised-k, scale 1/sqrt(c)" and derive the logit scale from the norm types.**
4. **Param-free RMSNorm** on q (per head) and learned-weight RMSNorm on kv/qr/x: norm rule resets forward scale to 1
   (weight γ ⇒ output RMS γ) and gives backward 1/σ(input). The param-free variant has no gain parameter at all.
5. **Attention sink**: softmax with an extra learnable logit z'_h in the denominator only; output =
   Σ_s a_s v_s with Σ a_s < 1. Needs: "softmax with absorbing slot" so attention output can shrink to 0.
6. **Partial RoPE with inverse rotation on the output**: 64 of 512 dims; rotation is an isometry (scale-neutral);
   engine can model as a norm-preserving elementwise-pair op on a slice, and YaRN as a per-position fixed
   isometry. Per-layer RoPE theta/YaRN differs between SWA-only layers and compressed layers (graph-structure
   dependent — role derived from `compress_ratio`, not from names).
7. **Grouped (block-diagonal) low-rank output projection** `wo_a` (g groups, fan-in 4096 → rank 1024, no
   nonlinearity) then `wo_b` (fan-in g·1024). Needs: block-diagonal-then-dense factorisation as two linear
   primitives with an explicit bottleneck dim (1024 fixed across Flash/Pro, so the bottleneck is a *non-scaling*
   dimension while d and n_h scale); per-group fan-in c·n_h/g = 4096 in both models.
8. **Low-rank Q** (`wq_a` d→d_c, norm, `wq_b` d_c→n_h·c): d_c scales 1024→1536 with d (4096→7168).
9. **MoE with sqrt(softplus) router, top-k=6 of N, route_scale, bias-balanced** [ND top-k]:
   per-expert data exposure `B·k/N` = `B·6/256` (Flash), `B·6/384 = B/64` (Pro); the shared expert sees B.
   Gate values normalise to Σ=route_scale (1.5 / 2.5) → routed output RMS for uncorrelated experts
   ≈ route_scale·sqrt(Σ ĝ²) with ĝ the normalised weights (1/sqrt(k)·route_scale if uniform: 0.61 / 1.02 for k=6),
   shared weight 1. Compare HyperP SqrtGate (RMS k-invariant); here route_scale is a hand constant — a derivation
   target ("what route_scale makes routed ≈ shared RMS?": solves to ≈ sqrt(k) = 2.45, between published 1.5 and 2.5;
   *my analysis*, assumes uncorrelated unit-RMS experts and uniform ĝ).
   The bias `b` is a non-gradient state updated by sign rule (an optimizer on a discrete-objective: counts).
10. **Hash routing [ND, frozen]**: expert set = f(token id), uncorrelated with content; expert exposure follows the
    token-frequency distribution (Zipfian), not uniform B·k/N. Gate weights still gradient-trained.
11. **SwiGLU clamping**: `up ∈ [-10,10]`, `gate ≤ 10` (one-sided on the pre-silu gate) — a hard bound on the
    expert hidden activation; piecewise-linear, zero gradient past the clamp. Engine needs: elementwise clip
    primitive with 1-D Gaussian integral constants (E[clip(z)²], clip-probability) for unit-scaling; at init
    pre-activations are O(1) so clamps are inactive and the rule reduces to plain SwiGLU.
12. **mHC (n-stream residual)**: stream tensor with an extra "stream" axis of fixed size 4. Rules needed:
    (a) B doubly stochastic ⇒ ‖B‖_2 = 1 (J = I if converged to identity; otherwise strictly < 1 on the mean-zero
    subspace), column sums 1, so the stream *mean* is conserved and the mean-zero part contracts;
    (b) A ∈ (0,1)^4 read vector, C ∈ (0,2)^4 write vector are sigmoids of (α·dynamic + static) ⇒ bounded, positive;
    (c) the dynamic part is α_r (init 0.01) × (RMS-normalised-stream) · hc_fn (a Muon matrix 24 × 4d) — a *tiny*
    gated data-dependent perturbation of the static value; (d) parameters live in fp32 and static ones are AdamW.
    The stream expansion factor n_hc is an architectural constant independent of width — a **new scaling-axis
    kind**: "bounded-gain residual width" that does not enter the fan-in count of inner layers (layer input is the
    contracted d-vector `A X`, then RMSNorm).
13. **Residual depth scaling without L^-α**: the only depth control is the learned C ∈ (0,2) and B's
    non-expansiveness. The engine's Depth-μP rule (branch multiplier L^-α, matching lr) has no slot to apply to
    except C's bias init (UNKNOWN). Either the post-mix bias init is depth-scaled (unpublished) or depth transfer is
    carried by norm + bounded gain. Derivation target.
14. **Muon with RMS matching γ=0.18**: update descriptor: homogeneity degree 0 in the gradient; direction = polar
    factor; step size normalised to RMS 0.18 (not to Frobenius norm relative to the weight as in HyperP/MuonH, and
    not spectral-normalised). Spectral norm of update = γ·sqrt(max(n,m)): the engine must derive the lr width
    exponent from this (see table below). Weight decay is decoupled, no retraction: the weight norm is set by the
    lr/wd balance, not by a manifold.
15. **Anticipatory routing** (stale routing indices θ_{t-Δt}): an optimizer-level delayed-gate transform; effect on
    scaling rules: none derivable; record as a stability knob.
16. **Hadamard rotation before low-precision quantisation** (indexer): isometry; irrelevant to scale rules, relevant
    to precision modelling only.
17. **MTP head sharing embedding/head**: weight sharing across two call sites doubles gradient contributions to the
    embedding/head (graph-structure derivable).
18. **Sample-level attention masking, block-causal compressed visibility** (`floor(t/r)`): position-structured
    support masks; engine's sequence-structure annotation needs "block-causal at granularity r" for the pooled axis.

## Published hyperparameters to compare against engine derivations
Everything the paper discloses (no per-group lr multipliers, no width-dependent multipliers, no per-group init):

| Parameter group | Optimizer | lr | wd | init | multiplier | ε / other | Source |
|---|---|---|---|---|---|---|---|
| all Muon matrices (attention, experts, router W_g, mHC `hc_fn`, compressor/indexer matrices, MTP projections) | Muon, mu=0.95, Nesterov, NS 10 (8+2) | peak 2.7e-4 (Flash) / 2.0e-4 (Pro), same for all shapes | 0.1 | **UNKNOWN** (V3: std 0.006; HF key 0.02 unverified) | update RMS fixed 0.18 | no ε | P§2.4, §4.2.2 |
| embedding, lm_head | AdamW (0.9, 0.95) | same peak lr | 0.1 (UNKNOWN whether applied) | UNKNOWN | none (no 1/width head multiplier visible in `model.py`) | ε=1e-20 | P§2.4, §4.2.2, M `ParallelHead` |
| RMSNorm gains (x, q-latent, kv, compressor, enorm/hnorm) | AdamW | same | UNKNOWN | 1 (code default, `torch.ones`) | — | ε=1e-20 | M `RMSNorm` |
| mHC static bias `hc_*_base`, scales `hc_*_scale` | AdamW | same | UNKNOWN | α=0.01 (mHC paper); bias UNKNOWN | — | ε=1e-20 | P§2.4, mHC Table 5 |
| router bias b | sign update, γ=0.001 | n/a | n/a | 0 (UNKNOWN) | — | — | P§4.2.2, V3 |
| `attn_sink`, `ape` | UNKNOWN (Muon vs AdamW) | — | — | UNKNOWN | — | — | M |
| residual multiplier | learned C=2σ(·) | — | — | UNKNOWN | no L^-α | — | M, K |
| attention scale | fixed | — | — | — | 512^-0.5 with RMS-normalised q and learned-norm k | — | M, K |
| router scale | fixed | — | — | — | 1.5 (Flash), 2.5 (Pro) | — | C |

Checks the engine can run against these *(my analysis; mark mismatch as finding)*:
- **Width scaling of the Muon lr.** With RMS-matched updates, ‖ΔW‖_2 = lr·γ·sqrt(max(n,m)); a hidden matrix needs
  output change Θ(1) so spectral-condition lr ∝ 1/sqrt(width) (square hidden). Published Pro/Flash lr ratio
  2.0/2.7 = 0.741 vs sqrt(4096/7168) = 0.756 (−2%). Confounds: depth 61 vs 43, batch 94.4M vs 75.5M, tokens, expert
  width changes. Weak evidence only; the paper does not claim this rule. Engine-derived exponent should predict ≈ −1/2.
- **Weight-decay equilibrium.** Decoupled wd with RMS-γ updates: if update directions across steps are uncorrelated,
  `RMS(W)_eq ≈ γ·sqrt(η/(2λ))` = 0.18·sqrt(2.7e-4/0.2) = 6.6e-3 (Flash), 5.7e-3 (Pro): width-independent per-entry
  RMS (compare V3 init std 0.006), time constant 1/(ηλ) ≈ 3.7e4 steps ≪ total steps (~3-4e5 estimated from
  tokens/batch). Correlated updates would give a larger norm. Testable against released weights' per-matrix RMS.
- **ε**: AdamW ε=1e-20 means "ε-free" Adam in the sense of the engine's `η + g − max(g, ε)` calculus: ε is far
  below any gradient entry for non-underflowing parameters (check fp32 gradient floor for embedding rows of rare
  tokens, where the gradient can be exactly 0).
- **Pool scale**: at init the CSA/HCA pooled-KV pre-norm RMS predicted 1/sqrt(2m)=0.354 / 1/sqrt(m')=0.088; inspect
  released weights' `ape` / `wgate` statistics to see how far training moves from uniform weights.
- **mHC init**: if `S_res` init is 0, `B` at init is the uniform matrix (1/4)·11ᵀ (every layer averages the four
  streams); with `S_post = 0`, C = 1 on all streams; with `S_pre = 0`, A = 0.5. Whether the released weights'
  biases look like this (or identity-like) is checkable from the released checkpoint.
- **Router scale** vs derived `sqrt(k)` (item 9 above).
- **Per-group constants**: the engine's per-group lr constants (project finding) have no published counterpart here —
  DeepSeek uses ONE lr for all groups, so a V4-style recipe is a test of whether RMS-matched Muon + AdamW-on-RMS
  indeed collapses per-group constants.

## Validation targets (for the engine)
1. Reproduce the Muon update geometry: spectral norm γ·sqrt(max(n,m)), RMS γ for any shape; conformance tests
   against `HybridNewtonSchulz` (coefficients above; singular values after 10 iterations ∈ ~[0.7, 1.2] for
   the first set alone, → 1 after the last two) using `torch_optim.orthogonalise` extended with the hybrid schedule.
2. mHC conformance: forward/backward gain of a stack of L Sinkhorn-projected layers equals 1 in the mean direction
   and contracts the zero-mean subspace; vary iteration count (20 vs ∞) and eps to bound the finite-size deviation from 1
   (mHC paper: max composite gain ~3000 for HC, three orders lower for mHC).
3. Softmax-pooling conformance: pooled RMS ∈ [1/sqrt(r), 1] as a function of weight entropy; backward scale to Z.
4. Sink-attention conformance: output RMS shrink factor `Σ a_s/(Σ a_s + e^{z'})`.
5. Shared K=V attention: logit scale 1/sqrt(512) with q param-free RMS, kv learned RMS g, bounded logits sqrt(512)·g.
6. MoE exposure and scale: per-expert token count B·k/N; routed output RMS vs route_scale; hash layers' Zipf
   exposure.
7. Coordinate check on a miniature V4-like model (e.g. d∈{256,512,1024}, 8 layers, CSA m=4/HCA m'=16, n_hc=4)
   using the Muon-γ rule; check that one global lr transfers across width with the engine's derived exponent (predicts
   −1/2 for hidden Muon matrices); compare against "lr constant with width" (what a naive reading of "same lr for
   Muon and AdamW" suggests) to see which the data support.

## Limitations, open questions, suspicious points ("verify against code" flags)
- **UNKNOWN (not in the paper or inference code):** parameter init (all groups, incl. mHC biases, `attn_sink`,
  `ape`, router, `hc_fn`, `wo_a/wo_b`); gradient clipping value; whether weight decay applies to embeddings/norms;
  AdamW/Muon assignment for `attn_sink`, `ape`, `weights_proj`; Muon granularity for fused/grouped weights
  (`wo_a` as one stored matrix of g·1024 rows; compressor `wkv` with overlap stored as 2·512 rows; per-expert);
  dense-attention token count for Pro; Δt of anticipatory routing; the indexer training loss in V4 (V3.2: KL);
  hash table construction; pretraining precision details; `initializer_range=0.02` is an HF config key not used by
  the released `model.py` and may be a template default.
- Paper/code differences to track: (i) Sinkhorn order (paper `T_r∘T_c`, column first, ends with rows; kernel: row
  softmax first, ends with columns) and eps usage; (ii) KV RMSNorm placed after pooling in code vs "before core
  attention" in the text; (iii) paper's C^a/C^b label ↔ code's first/second projection half are swapped (code: previous-
  block entries use the first 512 dims, current-block the last 512); (iv) paper §2.4 puts mHC static params on AdamW
  but §4.2.2 omits them; (v) `compress_ratios` has L+1 entries (the trailing 0 is the MTP block, which is
  sliding-window only).
- The paper's speed claims (27%/10% FLOPs, 10%/7% KV vs V3.2) and ~2% KV vs BF16 GQA-8 at 1M are
  inference-efficiency numbers, not quality-per-FLOP evidence. No scaling-law or ablation evidence for
  CSA/HCA/mHC is in the V4 paper itself (mHC ablations are in the mHC paper at 3B-27B).
- The paper states that Anticipatory Routing and SwiGLU clamping work but that "underlying principles remain
  insufficiently understood" [P§6]: instability traced to MoE outliers with routing as an amplifier. An engine that
  predicts which scale/precision invariants break (outlier growth in expert hidden activations as routing sharpens)
  would be a real result; currently no rule produces it.
- Hybrid NS coefficients: the 8 "fast" steps use the Jordan quintic whose fixed point is ≈ 0.70 (not 1), which
  injects an O(30%) shape error in singular values before the last two steps repair it; effect on update RMS
  matching γ=0.18 is therefore only exact in the idealised full-rank limit (measure: RMS of O' on random Gaussian
  matrices of the real shapes).
- RMS matching to γ=0.18 assumes the orthogonalised update has min(n,m) unit singular values; for wide/tall
  matrices with rank deficiency (e.g. the 24 × 4d mHC projection, router W_g 384 × 7168, `wo_a` groups 1024 × 4096)
  the effective RMS differs; the code of the optimizer is not released, so the true rule is **UNKNOWN**.
- Muon on the 24-row mHC projection `hc_fn` and on the 384-row router: min(n,m) = 24 / 384 ≪ max, so the update
  spectral norm γ·sqrt(max) = 0.18·sqrt(28672) = 30 (mHC, Pro) vs 0.18·sqrt(7168) = 15 (router) — very different
  update "sizes" per row from the other matrices; whether this matters for their static-vs-dynamic balance is
  untested (*my analysis*, assumes no special handling).
