# Kimi K3 — Hybrid KDA/Gated-MLA, Attention Residuals, Stable LatentMoE, SiTU-GLU, Per-Head Muon

**Not checked against `docs/papers/`: no reference file exists for this paper or the ancillary sources below.**

Source tags used below (every fact carries one):
- [K3] = *Kimi K3: Open Frontier Intelligence* technical report, `github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf` (PDF read directly; section/equation numbers are the report's).
- [CFG] = `huggingface.co/moonshotai/Kimi-K3/raw/main/config.json`, key `text_config.*` (primary; real released config).
- [KL] = Kimi Linear, arXiv 2510.26692. [AR] = Attention Residuals, arXiv 2603.15031. [LM] = LatentMoE (NVIDIA), arXiv 2601.18089.
- [K2] = Kimi K2 tech report, arXiv 2507.20534. [MS] = Muon is Scalable, arXiv 2502.16982.
- [3P] = third-party reading of the code (sglang-jax PR #1559, llama.cpp PR #26185). These are *secondary-only* for implementation details the report omits.
- [calc] = my arithmetic / analysis (not from a source). UNKNOWN = not obtainable from the sources above.

The HF repo ships only the multimodal wrapper (`modeling_kimi_k3.py`: MoonViT3d, projector, input merging) and `configuration_kimi_k3.py`. The text backbone is `modeling_kimi_linear.KimiLinearModel` per `auto_map` in [CFG] and was NOT in the K3 repo file tree, so no K3 text-model reference code was read. Everything about code-level text-model behaviour is [3P].

## Citation
- Title: *Kimi K3: Open Frontier Intelligence* — Kimi Team (Moonshot AI), tech report, July 2026 (benchmarks dated 23 Jul 2026). Weights: `moonshotai/Kimi-K3` (Kimi K3 License).
- Component papers: Kimi Linear / KDA (arXiv 2510.26692); Attention Residuals (arXiv 2603.15031); LatentMoE (arXiv 2601.18089, Elango et al.); Kimi K2 / MuonClip (arXiv 2507.20534); Muon is Scalable (arXiv 2502.16982); DeepSeek-V3 aux-loss-free routing; Quantile Balancing is new in [K3] §2.3.3 (after refs [113],[114] of the report).
- Not a muP-family paper: it publishes an architecture and a recipe, with **no hyperparameter-transfer theory**. The engine-relevant content is the set of primitives and the optimizer/recipe choices.

## Core idea (one paragraph)
2.8T-total / 104B-active native-multimodal MoE ([K3] Abstract; Table 1: 2.78T, 104.2B) whose architecture "scales information flow along sequence, depth and width" ([K3] §2): sequence = hybrid 3 KDA : 1 Gated-MLA (NoPE everywhere, no explicit positional encoding), depth = Block Attention Residuals replacing the plain residual stream with learned softmax mixing over block sums, width = Stable LatentMoE (896 routed experts in a 3584-wide latent space, top-16, 2 full-width shared experts, RMSNorm before the up-projection, SiTU-GLU, Quantile-Balancing router bias). Optimizer is Muon with per-head orthogonalisation plus K2's QK-Clip, weight decay 0.1, cosine schedule. Claimed ≈2.5× scaling-efficiency over K2, bundled with data/recipe changes ([K3] §3.2, Fig. 7); no per-component attribution in [K3] (components: AttnRes ≈1.25× compute [AR §5.1; abstract-level claim], Kimi Linear ≈1.16× [KL §5.3]).

## Published architecture table (verified)
Values from [CFG] unless stated; [K3] Table 1 agrees where it overlaps.

| quantity | value | source |
|---|---|---|
| layers | 93 (layer 1 dense FFN, 2..93 MoE) | CFG `num_hidden_layers=93`, `first_k_dense_replace=1`, `moe_layer_freq=1`; K3 Tab.1 |
| hidden size d | 7168 | CFG `hidden_size`; K3 Tab.1 |
| layer pattern | 69 KDA + 24 Gated-MLA; MLA at 1-indexed layers 4,8,...,92 and an extra MLA at 93 | CFG `linear_attn_config.full_attn_layers/kda_layers`; K3 §2.1 ("additional Gated MLA at the end") |
| heads | 96 (KDA and MLA), `num_key_value_heads=96` | CFG |
| KDA head_dim | 128 (d_k = d_v = 128), short-conv kernel 4 | CFG `linear_attn_config.head_dim`, `short_conv_kernel_size`; KL §3.2 |
| KDA decay lower bound | g_min = -5.0, full-rank output gate | CFG `gate_lower_bound`, `use_full_rank_gate`; K3 Eq. 5-6 |
| MLA | q_lora_rank 1536, kv_lora_rank 512, qk_nope 128, qk_rope 64, v_head 128; `mla_use_nope=true`, `mla_use_output_gate=true` | CFG |
| experts | 896 routed, top-16, 2 shared, `moe_intermediate_size` 3072 | CFG; K3 Tab.1 |
| latent MoE width | `routed_expert_hidden_size` 3584 (0.5 d), `latent_moe_use_norm=true` | CFG; K3 Tab.1 |
| router | sigmoid scores, `moe_renormalize=true`, `routed_scaling_factor=1.0`, `topk_method=noaux_tc`, 1 group | CFG; K3 Eq. 13 |
| dense layer FFN width | `intermediate_size` 33792 | CFG |
| SiTU | `activation_situ_beta` 4.0 (gate), `activation_situ_linear_beta` 25.0 (up) | CFG; K3 §2.3.2 |
| AttnRes | `attn_res_block_size` 12; "8 blocks of 12 layers, partial final block, 9 sources counting embedding" | CFG; K3 §2.2 |
| vocab / embeddings | 163840, untied (`tie_word_embeddings=false`) | CFG |
| RMSNorm eps | 1e-5 | CFG `rms_norm_eps` |
| context | `max_position_embeddings` 1048576; trained 8K -> 64K in pretrain, 256K -> 1M in cooldown | CFG; K3 §3.4 |
| MTP | 1 MTP layer per K3 Tab.1 and §4.1.4, but CFG `num_nextn_predict_layers=0` (released config omits it; mismatch unexplained) | K3 vs CFG |
| `initializer_range` | 0.02 in config; whether it was the training init is UNKNOWN | CFG |
| quantisation (serving only) | MXFP4 weights / MXFP8 acts for MoE experts via QAT from SFT onward; attention, shared experts, latent projections, routers stay high precision | K3 §4.1.4; CFG `quantization_config.ignore` |

Parameter-count sanity check [calc]: routed experts 92 layers x 896 x 3 x (3584x3072) = 2.72T; latent projections 92 x 2 x 7168x3584 = 4.7B; shared experts (assumed 2 x width-3072 SwiGLU-type at full d) 12.2B; KDA 69 x ~445M = 30.7B (q,k,v,g,o at 7168x12288 plus a small forget-gate factorisation); MLA 24 x ~232M = 5.6B; embeddings+head 2.4B; dense layer 0.7B. Sum ~2.78T, matching [K3] Tab.1's 2.78T. Active (16 experts) ~103.7B vs published 104.2B. So the config reading above (3-matrix experts, shared experts of width 3072 at full d, router reads full d) is consistent with the headline numbers.

## Exact rules / formulas

### 1. Kimi Delta Attention (KDA) — [K3] §2.1.1, Eq. 1-6; [KL] §3
Single head; x_t in R^d; q_t,k_t in R^{d_k}, v_t in R^{d_v}; state S_t in R^{d_k x d_v}.

    S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T ,      o~_t = S_t^T q_t        (Eq. 1)
    q_t^h, k_t^h = L2Norm(Swish(ShortConv(W_{q/k}^h x_t)))                        (Eq. 2)
    v_t^h        = Swish(ShortConv(W_v^h x_t))
    beta_t^h     = Sigmoid(W_beta^h x_t)                    in (0,1)  (scalar per head)
    z_t^h        = W_up W_down x_t + b^h                    in R^{d_k} (low-rank decay logits, bias per head)
    g_t^h        = g_min * Sigmoid(exp(A^h) * z_t^h)        in (g_min, 0)^{d_k},  g_min = -5      (Eq. 5, K3)
    alpha_t^h    = exp(g_t^h)                               in (e^-5, 1)^{d_k}
    y_t          = W_o [ Sigmoid(W_g x_t) (.) RMSNorm_head(o~_t) ]  (Eq. 6, K3: W_g FULL rank)
- K3 change vs Kimi Linear: bounded log-decay g = g_min sigmoid(e^A z) instead of -e^A softplus(z) (unbounded) so chunkwise 1/cumulative-decay stays within BF16 (tile of 16 tokens: cumulative log-decay in (-80,0)) ([K3] Eq. 5, Fig. 3). Per-step retention > e^-5 ~ 6.7e-3. Output gate low-rank (KL Eq. 10, rank like the forget gate) -> full-rank (K3 Eq. 6; [3P] `g_proj` [12288,7168]).
- Init stated in [K3]: A^h = 0 (so e^A = 1), per-head bias b^h "initialized following [64,24,140]" (Kimi Linear / GDN / Mamba-2) — exact b init UNKNOWN here. Weight init of other KDA matrices UNKNOWN.
- Forget-gate low-rank is rank = head_dim in Kimi Linear ([KL] §3.2: "rank equal to the head dimension"); [3P] has `f_a_proj/f_b_proj`. K3 rank not stated explicitly -> assume 128, flagged.
- Delta rule = online SGD on L_t(S)=1/2||S^T k_t - v_t||^2 with step beta_t ([KL] §2); Diag(alpha) is channel-wise weight decay of the fast weights (GDN scalar -> KDA per-channel). With ||k_t||=1 the transition (I - beta k k^T) is a contraction (eigenvalues 1-beta along k, 1 elsewhere) — the stated reason for L2Norm is "eigenvalue stability" ([KL] §3.2, citing the DeltaNet-parallelisation paper).
- Chunkwise form ([K3] Eq. 3-4): O_[t] = (Gamma (.) Q_[t]) S_[t] + Tril((Q Gamma)(K / Gamma)^T) V_[t], V_[t] = U_[t] - W_[t] S_[t] (UT transform from [KL]). State size is d_k x d_v = 128 x 128 per head, independent of length.
- Positional information: KDA layers provide it implicitly via decay; no RoPE anywhere ([K3] §2.1.2, §3.4).

### 2. Gated MLA — [K3] §2.1.2, Eq. 7
    c_t = W_c x_t  (kv_lora 512; q through q_lora 1536);   content k,v reconstructed by up-projections (DeepSeek-V2 MLA)
    y_t = W_o [ Sigmoid(W_g x_t) (.) o~_t ]      (Eq. 7; W_g full rank, channel-wise (96x128 = 12288 gate channels), [3P] `g_proj`)
- NoPE in all MLA layers: no positional encoding on q or k ([K3] §2.1.2, `mla_use_nope=true`); motivation: avoids retuning RoPE base/YaRN at context extension.
- Attention output kept in FP32 in training (biased rounding fix, [K3] §2.1.2).
- OPEN: [CFG] still lists `qk_rope_head_dim=64` and [3P] reports `q_b_proj [18432,1536]` = 96 x 192, i.e. q head width 128+64 even though NoPE. Whether the 64 "rope" dims are kept as ordinary un-rotated content dims (logit scale 1/sqrt(192)) or dropped is UNKNOWN (verify against `modeling_kimi_linear.py`).
- Hybrid pattern: 3 KDA : 1 MLA ([K3] §2.1; [KL] Table 1 ablation: 3:1 best).

### 3. Attention Residuals (Block AttnRes) — [K3] §2.2, Eq. 8-10; [AR] §3
Full AttnRes: for layer l, pseudo-query q_l = w_l in R^d (learned, decoupled from the layer's input), keys = values over sources:

    v_0 = h_1 (token embedding),  v_i = f_i(h_i) (output of layer i, 1 <= i <= l-1);   k_i = v_i       (Eq. 8)
    phi(q,k) = exp(q^T RMSNorm(k));   alpha_{i->l} = phi(q_l,k_i) / sum_{j=0}^{l-1} phi(q_l,k_j)      (Eq. 9)
    h_l = sum_{i=0}^{l-1} alpha_{i->l} v_i                                                              (replaces h_l = h_{l-1} + f_{l-1}(h_{l-1}))
Block AttnRes: partition L layers into N blocks of S=L/N; b_n = sum_{j in B_n} f_j(h_j) (plain sum inside a block); b_0 = h_1 (embedding). For the i-th layer of block n:
    V = [b_0,...,b_{n-1}]                   if i = 1
    V = [b_0,...,b_{n-1}, b_n^{i-1}]        if i >= 2   (b_n^{i-1} = partial sum of block n so far)   (Eq. 10)
The final output stage aggregates all N block representations ([K3] §2.2). Softmax is over sources, jointly normalised; RMSNorm on keys only (values are raw sums), so large-magnitude sources cannot dominate the weights.
- K3 setting: "8 blocks with 12-layer size, partial final block, 9 total blocks counting the embedding" ([K3] §2.2; [CFG] `attn_res_block_size=12`). 93 = 7x12 + 9. The report counts a block as 12 *transformer layers* (confirmed by [3P]: "checkpoints every `attn_res_block_size` layers", candidates at depth d = floor(d/12)+1; prefix sum resets at checkpoints).
- Granularity [3P only]: two AttnRes modules per layer (before the mixer, before the MoE) plus one after the last layer before the output norm = 187 modules; each module = RMSNorm + a d->1 linear (the pseudo-query as `attn_res_proj`). The [K3] text says only "each layer".
- Init ([AR] §5): ALL pseudo-queries zero ("must be initialized to zero") so the initial weights are uniform = equal-weight average over available sources. [K3] does not restate it; assume same (flag).
- [AR] ablations: softmax beats sigmoid (1.737 vs 1.741 loss), RMSNorm on keys helps (1.737 -> 1.743 without), per-head depth mixing no gain, dense per-layer (d x d) projection slightly better but costs; N ~ 8 recovers most of the benefit.
- Motivation: PreNorm hidden-state magnitude grows O(L), diluting layers; Block AttnRes "confines this growth within each block ... bounded periodic pattern" ([AR] §5, training dynamics paragraph).
- Parameters: one RMSNorm (+gain) and one d-vector per module. Negligible.

### 4. Stable LatentMoE — [K3] §2.3, Eq. 11-14; [LM] §3
    z   = W_down x in R^{ell},  ell = 3584 (routed_expert_hidden_size)         (full d = 7168 -> ell)
    s   = Sigmoid(W_r x)  in R^{896}   (router reads FULL-width x, [K3] Eq. 11 T_k(x); [3P] agrees)
    T   = argtopk(s + b, k=16);  p_j = s_j / sum_{r in T} s_r    (b enters selection only, not p)   (Eq. 13)
    u   = sum_{j in T} p_j E_j^routed(z),    each E_j acts on R^ell with hidden 3072 (gate, up: ell->3072; down: 3072->ell)
    y   = sum_{m=1}^{2} E_m^shared(x)  +  W_up RMSNorm(u)                                           (Eq. 11)
- "Normalized LatentMoE": RMSNorm between aggregation and up-projection is the K3 addition to [LM] (§2.3.1). It "consistently improves validation loss and downstream benchmarks". Motivation: routed path = W_down -> gated multi-branch expert FFN -> W_up is "nearly four consecutive matrix multiplications", ill-conditioned, exploding activations at 2.8T ([K3] §2.3).
- LatentMoE principle ([LM] §3): routed expert width d -> ell cuts routed parameter loads and all-to-all by d/ell = 2; spend it on 2x more experts and 2x higher top-k ([LM] Eq. 2 "accuracy-optimal" variant). K2->K3: experts 384 -> 896 (2.33x), top-k 8 -> 16 (2x), expert hidden 2048 -> 3072, shared experts 1 -> 2 ([K3] Tab. 1). Sparsity 896/16 = 56.
- `routed_scaling_factor = 1.0` ([CFG]): no HyperP-style SqrtGate and no K2-style scaling constant; output scale after the norm is independent of top-k and of the gate magnitudes by construction.
- Quantile Balancing (QB), router-bias update ([K3] §2.3.3, Eq. 14; App. C-D): target load q = m k / n tokens/expert; with cutoff tau_i^(t) = (k+1)-th largest biased score of token i,
      b_j^(t+1) <- - quantile_{1-k/n}( s_{:,j} - tau^(t) ),    b <- b - mean(b)
  = exact coordinate minimiser of the dual of the balanced-assignment LP (App. C); sign-SGD on the same dual recovers DeepSeek-V3's fixed-step bias update, so QB has no learning-rate-like hyperparameter. Estimated from a per-expert histogram (B~1000 bins, one integer all-reduce per layer per step, error <= bin width). Bias takes effect on the next step; frozen at inference. The router weight W_r gets gradient only through p.

### 5. SiTU-GLU — [K3] §2.3.2, Eq. 12, App. B
    SiTU-GLU(x) = [ beta_1 tanh(W_g x / beta_1) (.) Sigmoid(W_g x) ] (.) [ beta_2 tanh(W_u x / beta_2) ],   beta_1 = 4, beta_2 = 25
i.e. gate = beta_1 tanh(a/beta_1) sigma(a), up = beta_2 tanh(b/beta_2) (matches [3P]: `gate = beta*tanh(gate/beta)*sigmoid(gate)`, `up = linear_beta*tanh(up/linear_beta)`). Matches SwiGLU to first order at the origin and recovers it as beta_1,beta_2 -> inf; bounded |SiTU-GLU| < beta_1 beta_2 = 100 (Eq. 19). Smooth cap chosen over hard clamp because gradients stay nonzero. Used in all FFNs/experts (K2 used SwiGLU).

### 6. Optimizer, recipe — [K3] §2.5, §3.3; [K2] §2.1; [MS] §2.2
- Muon on all matrix parameters (momentum, Newton-Schulz). **Per-Head Muon** ([K3] §2.5): momentum matrices of Q, K, V projections are partitioned along the head dimension and each head's block is orthogonalised separately (instead of the full Q/K/V matrix). Rationale: heads with larger gradient scale otherwise dominate the shared update direction. Slightly cheaper (NS on tall blocks).
- Update-RMS matching ([MS] Eq. 4, Lemma 1): for a full-rank [A,B] matrix, orthogonalised update has RMS 1/sqrt(max(A,B)); step is `W <- W - eta (0.2 * sqrt(max(A,B)) * NS(M) + lambda W)` so every matrix has update RMS ~ 0.2 = AdamW's typical RMS. [K2] Alg. 1 line 5-6 uses the same rule. Whether K3's per-head blocks use max(A,B) of the block (128 x 7168 -> 7168) or of the full matrix (12288 x 7168 -> 12288) is UNKNOWN [calc: differs by sqrt(12288/7168) = 1.31 per head].
- **QK-Clip** (K2 "weight-clipping mechanism", reused by K3 [K3] §3.3): per head h, max logit S_max^h = (1/sqrt(d)) max_{batch,i,j} q_i^h . k_j^h; if S_max^h > tau: eta_h = tau / S_max^h; W_qc^h, W_kc^h <- sqrt(eta_h) x; W_qr^h <- eta_h x; shared rotary key W_kr untouched ([K2] §2.1, Alg. 1; naive form W_q <- eta^alpha W_q, W_k <- eta^(1-alpha) W_k, alpha=0.5). K2: tau = 100 ("clamping S_max to 100", [K2] App. D); 12.7% of heads ever triggered, fully inactive after 70k steps. K3's tau and whether it is applied at all in KDA layers (which have no softmax logits) is UNKNOWN; with MLA now NoPE there is no rope component to clip.
- Weight decay 0.1 throughout; cosine schedule with 1% linear warmup ([K3] §3.3). K3 "scaling-law study consistently favors cosine decay over WSD" with an independent hyperparameter search per schedule: the two schedules have markedly different optimal peak LR and batch size ([K3] §3.2). (K2 and Kimi Linear used WSD.) Peak LR, batch size, total tokens, TPP, init: **UNKNOWN (not in [K3]; Table of tuned values not published).**
- Pretrain context 8K -> 64K, then cooldown 256K -> 1M, no positional-encoding change ([K3] §3.4).
- Native-multimodal: vision tower MoonViT-V2 (27 layers, 401M params, from scratch with next-token loss, RMSNorm, no biases) because SigLIP-initialised tower showed higher grad norms and spikes ([K3] §2.4, Fig. 6).

## Published hyperparameters available for comparison
| model | optimizer | peak LR | batch | schedule | WD | source |
|---|---|---|---|---|---|---|
| Kimi K2 (1.04T/32.6B) | MuonClip (tau 100) | 2e-4 (const 10T tok, cosine to 2e-5 over 5.5T) | 67M tok | WSD, 500-step warmup | 0.1 | [K2] §2.5 |
| Kimi Linear 48B | MuonClip | 1.1e-3 | 32M tok | WSD | - | [KL] §5.4.1 (1.4T tok runs, 4096 ctx) |
| Kimi K3 | Per-Head Muon + clip | UNKNOWN | UNKNOWN | cosine, 1% warmup | 0.1 | [K3] §3.3 |
Kimi Linear scaling-law grid, tuned per size (MoE 8/64, Muon, 4096 ctx; [KL] Table 2): (hidden, layers, heads, tokens, LR, batch) = (1216,16,16,38.8B,2.006e-3,336), (1376,18,18,59.8B,1.790e-3,432), (1536,20,20,85.2B,1.617e-3,512), (1632,22,22,102.5B,1.486e-3,576), (1776,24,24,128.0B,1.371e-3,640). [calc] log-log fit: LR ~ hidden^-1.005 (or ~ depth^-0.94); but hidden, depth, tokens and batch co-vary, so this is confounded. It is nonetheless consistent with the engine's expectation (Muon with RMS-matched update ~ AdamW-like, hidden-matrix LR ~ 1/width at fixed aspect). Do not use as ground truth (see "published rules are references").

## Geometric view (what each mechanism is, in the engine's terms) [calc unless tagged]
- Operator norms: per-head Muon is steepest descent for the norm ||W||_{(inf,2)} = max_h ||W_h||_op over the head blocks, i.e. a Scion-style LMO with block structure instead of one spectral ball; each head's update then has all singular values equal (Frobenius^2 = d_h per head) independent of that head's gradient scale. Full-matrix Muon corresponds to a single spectral norm over all heads.
- Scale-invariance (gauge) directions created by the architecture: (i) L2Norm on q,k makes W_q, W_k invariant to global scale *up to* the Swish+ShortConv that precedes it (Swish is not homogeneous, so scale changes the operating regime of Swish, not exact invariance); (ii) head-wise RMSNorm on o~ removes the output scale of the recurrence, so W_v scale and the 1/sqrt(d_k) retrieval factor do not propagate forward (gradients to W_v scale as 1/||o~||); (iii) RMSNorm(u) before W_up makes the routed branch invariant to a common scale of the experts' output weights (gauge between expert-down scale and RMSNorm gain/W_up); (iv) AttnRes keys are RMSNorm-ed, so the logit is invariant to source magnitude (v is not).
- Homogeneity degree of the routed branch (stability diagnostic): W_down (1) x gated-GLU (2, bilinear in the expert inputs) x expert-down (1) x W_up (1) = degree 5 in a uniform weight scale before the RMSNorm, degree 1 after; K3 reports the un-normalised version explodes ([K3] §2.3).
- SiTU-GLU interpolates two homogeneity regimes: pre-activations << (4, 25): ~ SwiGLU (a*sigma(a)*b, degree 2); >> caps: bounded (degree 0), derivative -> 0. At Theta(1) pre-activations (what a stable parameterisation gives) it is SwiGLU plus O(sigma^2/beta^2) corrections; the caps act only on outliers.
- Delta rule state is an inner optimiser (normalised-LMS on fast weights): beta in (0,1) is a bounded step, k unit-norm makes it a normalised step, Diag(alpha) is decay. This is an optimizer *inside the forward pass*, with its own "learning rate" beta set by a sigmoid, not by the outer parameterisation.

## What an automatic derivation engine must encode to cover K3
Each item = a candidate **general** primitive/transform with the rule it needs (no K3-specific code; names are role-free).
1. **Gated linear recurrence with rank-1 (delta) state update** (`KDA`). Needs: (a) a sequence/context axis (K3 trains 8K -> 1M and claims extrapolation without PE edits) distinct from width/depth/batch/duration; (b) forward scale of o~: o_j = sum_s w_s (q . k_s) v_{s,j} with unit-norm q,k, so |q . k_s| ~ d_k^-1/2 for independent directions, effective memory T_eff <= 1/(1 - alpha_bar), giving |o~| ~ |v| sqrt(beta^2 T_eff / d_k) in the incoherent regime [calc, independence assumption: q and k come from the same input stream, so correlated -> must flag]; (c) contraction property: ||I - beta k k^T||_op = 1 for ||k||=1, beta in [0,2]; with alpha_max < 1 the state is bounded by beta ||v|| / (1 - alpha_max) in Frobenius norm [calc]; with alpha = 1 no uniform bound derived here (UNKNOWN); (d) update response of W_q/W_k/W_v/W_beta/W_alpha/A through a *scan* (long-horizon coherent accumulation: LLN vs CLT over T_eff steps); (e) the bounded-decay reparametrisation (g_min = -5) is a pure numerical choice, but it fixes the minimum per-step retention (6.7e-3), i.e. a maximum forgetting rate — an O(1) constant the engine should report as an input, not derive.
2. **Output gate and head-wise norm after a mixer** (`Gated` + `RMSNorm`): y = W_o[sigmoid(W_g x) (.) RMSNorm(o)] — rule: gate in (0,1) with init logits Theta(1) gives gate Theta(1); RMSNorm erases the incoming scale (cuts the forward dependency, rescales gradients by 1/||o||). General for MLA, KDA and any other mixer.
3. **Softmax mixing over depth sources** (`DepthMix`/AttnRes): h_l = sum_i alpha_il v_i with alpha = softmax_i(w_l . RMSNorm(v_i)), w_l in R^d zero-init. Rules: (a) forward: convex combination, so |h_l| <= max_i |v_i| and does NOT accumulate across blocks — depth enters only through the S layers summed *inside* a block (S = L/N grows with L if N~8 is held fixed, [AR]); the plain Depth-muP residual factor L^-alpha therefore attaches to the within-block sum, not to the cross-block mix; (b) backward: gradient into source i from layer l is scaled by alpha_il (1/#sources at init), so total gradient into b_n ~ sum_{l after n} 1/m_l — logarithmic rather than linear in sources [calc, uniform-init]; (c) the pseudo-query is a d -> 1 readout of an RMS-normalised input: zero init (an *exact-zero* init rule the engine must be able to express, as in muP zero-readout), update rule is that of a fan_in = d readout, so Delta-logit = Theta(1) needs per-entry LR ~ 1/d under sign/spectral-like updates [calc]; (d) a general `convex_mix(sources)` node also covers HyperP/nGPT-style learned-step residuals as the special case N = 1 plus a scalar. This changes the engine's residual abstraction from "x + f(x)" to "weighted combination of earlier tensors".
4. **Factorised sparse expert layer** (`LatentMoE`): down-proj (d -> ell), top-k routing over N experts with scores normalised over the selected set, expert MLP at width (ell, 3072), weighted sum, RMSNorm, up-proj (ell -> d), plus shared experts at full d. Rules needed: each routed expert's data exposure is B k / N = B/56 *provided routing is balanced*, which QB enforces by construction (so the exposure exponent is exact, unlike aux-loss routing); the sum of normalised gates is 1 so |u| is independent of k before the norm, and the norm makes the output independent of k and expert scale, so no SqrtGate-type rule is needed; the three widths (d, ell, expert hidden) are independent scaling dims — the engine's width axis must allow several coupled dimensions with stated ratios (here ell = d/2, expert hidden = 3072 = 0.43 d). Router: logits W_r x with sigmoid and bias-excluded gradient: a "selection parameter" with no gradient (b) whose rule is a constraint solve, not an optimizer step.
5. **Two-input bounded activation** (`SiTU`): unit-scaling/gain constants by 1-D (and 2-D) Gaussian quadrature as in the elementwise-nonlinearity rule; both E[f^2] and E[f'] needed; the caps define a scale-dependent regime change at pre-activation RMS ~ 4 and ~ 25, which the engine can flag as "stable parameterisation keeps it in the SwiGLU regime".
6. **Optimizer-calculus transforms**: (a) `BlockSpectral(blocks=heads)` for per-head Muon: update-norm per block, update RMS rule 0.2 sqrt(max(block dims)) vs the full matrix — block vs full rule is a derived (not chosen) choice; (b) `RMSMatch(0.2)` as the AdamW-equivalence gauge (already in the engine's Muon descriptor if present); (c) `ProductClip(W_q, W_k; S_max <= tau)`: a data-dependent retraction on a *product* of two parameters (bilinear form), split sqrt/sqrt (alpha = 0.5); it is a norm-ball constraint on a function-space statistic, not on a single tensor — a new transform type; it self-deactivates, so it should not appear in the steady-state derivation but bounds logit growth; tau is an undetermined O(1) constant ([K2]: 100); (d) `QuantileBias` for routers (above). (e) Weight decay with Muon: rule 6 of the recipe applies unchanged (lambda = 0.1 as a published constant).
7. **Scale-invariant parameters and effective LR**: because q,k (L2Norm), expert outputs (RMSNorm(u)), AttnRes keys (RMSNorm) are scale-invariant, weight norm growth under Muon (+WD 0.1) implicitly anneals their angular step — same mechanism as the project's hypersphere finding; the engine should tag such parameters (it can derive the tag from graph structure: a parameter whose only path to the loss passes through a homogeneous-degree-0 map).

## Empirical claims / validation targets
Mismatch with an engine derivation is a finding to investigate (engine bug vs different assumption vs paper), not something to patch.
1. Conformance test per new primitive at several sizes (d_k, T, heads): KDA forward `|o~|` and `|y|` scaling, gradient into W_v/W_q/W_k/W_beta/W_alpha at init; AttnRes weights uniform at zero init, gradient to the pseudo-query at init; SiTU forward/backward vs SwiGLU at Theta(1) preactivations; LatentMoE: routed-branch RMS before/after the norm vs top-k; QB: loads equal to mk/n after one update.
2. Reproduce the analytical quantities from [K3]: tile-level cumulative log-decay bound (-80, 0) = 16 x g_min; |SiTU-GLU| < 100; per-step retention > e^-5; QB equilibration within a few steps.
3. Compare with published tables: engine hidden-matrix LR exponent for RMS-matched Muon vs the fitted LR ~ hidden^-1.0 from [KL] Table 2 (confounded; report the engine value and the confound, not an agreement claim); K2 -> K3 changes (61 -> 93 layers at fixed width 7168) test depth-direction predictions only (width unchanged).
4. Per-head vs full-matrix Muon: measure per-head update RMS and function-space LR of Q/K/V under both; the engine's block-vs-full normalisation should be derivable and testable (heads with unequal gradient scale: full-matrix NS update RMS per head varies, per-head equalises).
5. Depth: with Block AttnRes (N~8) vs plain residual, does the engine's Depth-muP exponent (within-block) transfer across L = 12, 24, 48, 96 at fixed N? Prediction: yes if the factor attaches to within-block sum; plain-residual rule would over- or under-damp.
6. Detectors: QK-Clip must be shown to fire at different times per head (K2: 12.7% heads ever, then none) — a detector that always fires is not informative.
7. A minimal reproduction exists at ~155M params (`gavmc/Mini-K3`, [3P], unverified) — usable only as a convenience for architecture plumbing, not as evidence.

## Limitations, open questions, suspicious points
- Report omits what the engine most needs: peak LR, batch size, token count, init distribution, QK-Clip tau, per-component ablations, and the tuned scaling-law table (stated to exist: [K3] §3.2). The 2.5x is bundled and rests on one fitted curve pair (Fig. 7).
- Report vs config: MTP count 1 (Tab. 1, §4.1.4) vs `num_nextn_predict_layers=0`; `qk_rope_head_dim=64` with NoPE; `initializer_range=0.02` (HF default-like, may be unused).
- AttnRes at K3: block counting by "12 layers" and per-sublayer application are from [3P], not [K3] text; the [AR] reference code counts sublayers (block_size // 2 layers per block), so a different convention is easy to confuse. Verify against `modeling_kimi_linear.py` / vLLM `kimi_k3` before encoding.
- "Weight-clipping mechanism introduced in Kimi K2" ([K3] §3.3) is not defined in K3; whether it still acts on W_q/W_k of MLA only, and whether any analogue exists for KDA (q,k L2-normalised so logits are bounded by construction: |q.k| <= 1) is UNKNOWN. [calc] Since q,k are unit-norm the KDA read cannot blow up through logit growth, which may be why only MLA layers would need clipping.
- Delta-rule state bound with alpha -> 1 is not derived here. Key correlations (causal, same input stream) violate the independence assumption used in the d_k^-1/2 overlap estimate; any engine rule built on it must state that approximation.
- Per-head Muon is described in two sentences; the choice of RMS scale constant per block is not stated.
- AttnRes + Muon + weight decay interplay is unstudied: the pseudo-queries are a zero-init d -> 1 map; under Muon (a matrix optimizer) they are vectors, so they presumably go to the AdamW group — UNKNOWN which optimizer handles them (also norm gains, router bias is non-gradient).
- [3P] numeric claims (e.g. 187 AttnRes modules, 37% mixing-weight error without HIGHEST precision on TPU) come from unreviewed PR descriptions; used only to disambiguate conventions.
