# Qwen3.8-Flash-Next: On the Design of Qwen3.8-Next Architecture
Qwen Team technical report, 2026-08-26 · official source (not on arXiv):
`https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf` (read 2026-11-26)
· SHA-256 `04f263446d74a35cb7cea368574e0c561f3b05c133be2c777ac884404063655d`.
Released code and configuration: HF `Qwen/Qwen3.8-Flash-Next` at revision `812d96e10a0dd82b69d749e68693698cf6c36daa`
(`config.json` SHA-256 `889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b`, model card `README.md`
`5c151489c5de6ba51318e5e03d9ffb80622f118b37e7af550a6c174c5a9fe104`) and `transformers==5.20.2`
`models/qwen4_exp/modeling_qwen4_exp.py` (the pinned corpus version).

Anchors: `[p6, Eq. 13]` is the report's printed page and equation; `[cfg: key]` the released `text_config`;
`[hf:N]` a line of the pinned `modeling_qwen4_exp.py`; `[card]` the model card. The extracted PDF text is an aid; the
PDF is authoritative.

## 1. Scope

Qwen3.8-Flash-Next is a 125B-total, 6B-active MoE with a further 51B of n-gram embedding tables held off the
accelerator, and a vision encoder [p1, Abstract; card]. The hosted **Qwen3.8-Flash** is "the official version based on
Qwen3.8-Flash-Next" with production features (1M context by default, built-in tools) [card]; no separate Flash
architecture is published, so this note covers Next. It is an architecture and recipe report: it fits a hyperparameter
scaling law but states no per-parameter width or depth rule [pp16-19, Section 3.2].

## 2. Architecture

- Width 2560, 48 layers as 12 x (3 x (Gated DeltaNet -> MoE), 1 x (QSA -> MoE)) [card; cfg: `layer_types`,
  `full_attention_interval` 4]; vocabulary 248320, untied head [cfg: `tie_word_embeddings` false].
- **Gated DeltaNet** (GDN) [p3, Fig. 2; p4, Eqs. 1-11]: q, k, v from projections through a short causal conv (kernel 4
  [cfg: `linear_conv_kernel_dim`]) and SiLU, q / k L2-normalised; $\beta_t=\sigma(W_\beta x_t)$,
  $\alpha_t=\exp[-\exp(A)\,\mathrm{softplus}(W_\alpha x_t+b_\alpha)]$ per head; $o_t=W_o[\sigma(W_z x_t)\odot
  \mathrm{RMSNorm}(y_t)]$, a sigmoid gate in place of GDN's SiLU [p4]. 16 q / k heads and 48 v heads of dim 128 [card];
  the code repeats each q / k head over its 3 v heads [hf:574-575]. $A$ is initialised $\log U(0.01,16)$ per head and
  $b_\alpha$ to 1 [hf:488, 1331].
- **Qwen Sparse Attention** (QSA) [pp5-7, Eqs. 12-16]: 24 query heads, 2 KV heads, head dim 256, partial RoPE on 64
  dims [card; cfg: `partial_rotary_factor` 0.25]; per-head q / k RMSNorm and a sigmoid output gate from a second half of
  the query projection [hf:810-889]. The indexer is an MQA of 4 query heads and one key head of dim 128 with RMSNorm and
  partial RoPE on 64 dims; keys are average-pooled over blocks of r = 4 before their RMSNorm and RoPE at the block's start
  [p6, Eqs. 12-14; p7]; $I_{ib}=\sum_h \mathrm{ReLU}(\langle q_{ih},\bar k_b\rangle)$ over fully observed blocks, top
  $\lceil K/r\rceil$ blocks with K = 2048 expanded to tokens, plus the tail tokens of the incomplete block, always
  included [p6, Eqs. 15-16; p7]. The code scales the score by $d_I^{-1/2}$ [hf:746]; the report's Eq. 15 has no
  scale (9a). Four indexer heads were chosen by ablation [p9].
- QSA enters at continued pre-training (256K context): first the indexer alone is distilled from the dense attention
  (KL, 1000 steps, lr 1e-3), then everything trains jointly for 8000 steps at lr 2.5e-5 [pp6-7, Eqs. 17-20].
  Pre-training used dense full attention with RoPE [p1, Abstract; p4]. MTP's attention is QSA too [p7].
- **MoE** in every layer: 512 experts, 10 routed + 1 shared, expert and shared width 640 [card]; softmax router,
  top-k renormalised [hf:963-966]; the shared expert is scaled by $\sigma(w^\top x)$ [hf:987]; aux-loss coefficient 1e-3
  [cfg: `router_aux_loss_coef`].
- **Gated Residual** (GR) [pp10-12, Eqs. 30-34]: $n_r=4$ branches [p11]; per sublayer a per-branch RMSNorm with its
  own gain (Eq. 30), an elementwise read gate $G=\sigma(W_u\,\mathrm{SiLU}(W_d\,\mathrm{vec}\hat R/n_r))$ of rank
  r = d/8 (Eq. 31), the input $x=\frac1{n_r}\sum_i G_i\odot\hat R_i$ (Eq. 32) and the write
  $R_i'=R_i+s_i y$, $s=2\sigma(W_w\mathrm{vec}\hat R/n_r)$ (Eqs. 33-34). No $H^{res}$, no static terms, standard random
  initialisation [p11]; GR replaces the block's pre-norm [p12]. The code repeats the embedding into the 4 branches
  [hf:1471] and reads them once more without a write before the head, with no final norm [hf:1484].
- **Normalisation**: zero-centred RMSNorm, gain $1+w$ with $w=0$ at init, "consistently applied to all other RMSNorm
  layers" [p4; hf:162, 1335]. The GDN output norm is the exception in code (9a).
- **N-gram embedding** at layer 2 only [p15, Section 2.3.1; cfg: `ple_layer_ids` [2]]: bigram and trigram heads, 8 per
  order, hashed into tables of prime sizes near $2\cdot10^7$ [cfg: `ngram_size`, `heads_per_ngram`,
  `ngram_vocab_size_base`; hf:1071-1170]. The code projects the concatenated lookups to one value and a key per branch,
  gates the value by each branch's normalised state, and adds a dilated depthwise conv (zero init) [hf:1174-1248,
  1351]; the report does not describe this projection.
- **MTP**: one layer, "trained with multi-steps" [card; cfg: `mtp`]. The released code ignores MTP weights
  [hf:1313], so its structure is not public.
- Context 262,144 natively, up to 1M [card].

## 3. Optimizer and recipe

- Muon on the 2-D linear maps: attention q / k / v / o, GDN input and output projections, routed and shared expert
  fc1 / fc2, the n-gram key and value projections [p16, Section 3.1]. Nesterov momentum $\mu=0.95$, update scaled by
  $0.2\sqrt{\max(A,B)}$ (the Moonlight RMS match), Polar Express coefficients, 8 Newton-Schulz steps, normalisation eps
  1e-14 [p2; p16].
- Fused matrices are split before orthogonalisation: qkv and GDN input per head, fc1 into gate and up [p16].
- AdamW on the input embedding, the head, the router, GR's two low-rank projections ("very elongated shape"), the GDN
  decay and beta projections (one scalar per head), and the output gates (attention gate, GDN z) [p16]. The n-gram
  tables run Adam without weight decay [p16].
- No batch-size warmup; batch and lr from a refitted scaling law, validated at 10.8B-A0.89B (B = 25.2M) and 156B-A7B
  (B = 8.4M, lr 1.76e-3) [pp16-19, Figs. 8-9, Table 10]. The reported sweeps and stress tests clip the gradient norm at
  0.5 [p18; p20].
- `initializer_range` 0.02 [cfg]; the code draws experts and router from N(0, 0.02) [hf:1305-1351].

## 4. What the source does not say

The production lr, batch size, token count, weight decay value and schedule; any width / depth / expert exponent; the
optimizer of GR's write projection $W_w$, the shared-expert gate and the QSA indexer; whether the indexer's KL gradient
reaches the backbone; MTP's structure.

## 9. Audit notes

### 9a. Source issues

- VERIFIED: the report says zero-centred RMSNorm is applied to all RMSNorm layers [p4] and labels the GDN output
  norm "Zero-Centered RMSNorm" [p3, Fig. 2], while the code's `Qwen4ExpTextRMSNormGated` has a plain gain initialised to 1
  [hf:171-174]. Equal at init; they differ under weight decay (towards 0 vs towards 1).
- VERIFIED: Eq. 15 sums ReLU scores with no scale [p6]; the code divides by $\sqrt{d_I}$ [hf:746]. A constant: the top-k is
  unchanged, but it is a temperature on Eq. 20's Softmax(I) KL target.

### 9b. Repository notes

- The replica `experiments/models/qwen.py` traces with dense attention (the pre-training architecture). Its stand-ins
  each replace a form the frontend refuses (pinned in `tests/test_qwen_flash_next.py`; docs/todo.md P0.10.3):
  `bounded_decay` for GDN's $\exp(-e^A\mathrm{softplus}(\cdot))$ (as `experiments/models/llama.py`); per-head
  parameter stacks for the projections read after GR (a feature split after the branch mean is refused); no n-gram
  layer (token-id arithmetic is refused). The QSA layer refuses at the block-to-token expansion of its selection.
- The engine's structural Muon / AdamW assignment (`geometry.BLOCK_UNIT_RMS`, RMS-matched Muon at the source's 0.2)
  agrees with the source on the embedding, the head, every vector and the Muon matrices of Section 3.1. It puts GR's
  $W_d$ / $W_u$ and both output gates on Muon, and the router too while experts grow with width (the replica's experts
  axis), where the source uses AdamW (docs/findings.md 2026-11-26). The source's reasons are shape and ablation, not
  structure; the engine is not changed to match. The GDN decay / beta projections are no comparison: fused in the
  replica they are a matrix whose fans both grow, split per head as in the source they are vectors.
