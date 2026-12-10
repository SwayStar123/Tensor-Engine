# Worker G: grounding of the trained-CLT conditions on the three release models

Conventions: `M:` = origin/master, `PA:` = origin/pro-answers (both fetched). No code was run; nothing below is measured.
"Engine output not committed" = no per-parameter derivation of that model is in the repo (only the toy `moe` golden), so
exponents for the release models must be produced by a cloud run; I only cite what is committed.

## 1. Which classes / configs are the release models

Release-gate table: `M:experiments/demos/PROTOCOL.md:26-33` (Llama ready; V4.1 and K3 "not ready", gates `tests/known_misses.py`,
todo R9/O21). `M:docs/todo.md:10-33` (R1). Optimizer arm: `M:experiments/demos/PROTOCOL.md:60-65`: Engine arm = `derive_for` under
Adam (AdamW beta (0.9,0.95), eps 1e-8 base, wd 0.1), MultiplierFree gauge, ratios along width/batch/tokens. SP/muP arms irrelevant here.

**Dense Llama.** `M:experiments/models/llama.py:129` `Llama(width, depth, vocab, seq, head_dim=64, qk_norm=True, mixers=("attention",))`
(built `M:experiments/release/arms.py:56`, `:340`; `cfg.head_dim=64`, `M:experiments/release/sweep.py:79`). Demo: depth 4 (fixed, not traced),
vocab 50304, seq 1024, widths 256..2048, proxy d256 (`PROTOCOL.md:38-41`). Block `llama.py:102`: pre-RMSNorm, `Attention` (:22: heads=width//64,
kv_heads=max(1,heads//4), wq,wk,wv,wo bias-free, per-head parameter-free `F.rms_norm` on q,k (:42-43), `rotary`, SDPA causal, default scale
1/sqrt(64), GQA), SwiGLU hidden 11*width//4 (:93), untied `tok`, `out`.

**DeepSeek-V4.1-Flash (reduced).** `M:experiments/models/deepseek.py:362` `DeepSeekV41(width, depth, experts, granularity=1, vocab, dims, sparse_moe, indexer_loss, headwise_muon=False)`.
Release build: `M:experiments/release/arms.py:57-64` `DeepSeekV41(cfg.width, cfg.depth, cfg.experts, vocab=cfg.vocab, dims=Dims(**cfg.dims), sparse_moe=fast, indexer_loss=...)`;
`headwise_muon` NOT set (the Adam release arm; `deepseek_v41_headwise` is a separate replica in `M:experiments/models/frontier.py:29`).
`Dims` (`M:experiments/release/sweep.py:70-78`, `DEEPSEEK_DIMS`): head_dim 64, rotary_dim 16, index_dim 32, index_heads 4, window 128, topk_encoder 64,
topk_decoder 128, groups 2; experts 8, k=2, route_scale 1.5 (`deepseek.py:102`), mHC STREAMS=4 (`:47`). Depth L = enc blocks = dec blocks, proxy (width 512, depth 2)
(`sweep.py:64`). Vocab 50304, seq 1024 (trace seq 512: `M:experiments/release_models.py:11-12,38-44`). Tiny conformance replica `REPLICAS["deepseek_v41"]`
(`frontier.py:22-24`): `Dims()` defaults head_dim 16, index_dim 8, index_heads 2, window 8, topk 4/8; axes width (64,128), depth (1,2), experts (4,8), granularity (1,2).
The release model is the raised-Dims one; conformance/gate tests use the tiny one (same graph shape, different fixed sizes).

**Kimi K3 (reduced).** No release-run config exists (PROTOCOL.md:253 "not priced"; todo R1: "runner config ... after R9"). The model is
`M:experiments/models/kimi.py:235` `KimiK3(width, depth, experts, vocab=256, attnres=True, granularity=1, kda_layers=3)`; the reduced registry entry
`M:experiments/models/frontier.py:41-44`: `KimiK3(width, depth, experts, granularity=granularity, kda_layers=1)` (1 KDA + 1 Gated-MLA layer per block), defaults
width 64, depth 2, experts 4, granularity 1 (`MOE_DEFAULTS`, :14). Fixed sizes `kimi.py:39-42`: HEAD_DIM 16, KV_RANK 16, DECAY_RANK 8, KERNEL 4; LatentMoE k=2.
Optimizer arms for K3 are Muon-family (Per-Head Muon, `M:experiments/frontier_rules.py:33-38`); no AdamW release arm is committed.

## 2. Parameter / matmul families (growing vs fixed dims)

Notation: d = width (growing). "grow" / "fixed" refer to the engine's trace axes (width, depth, experts, granularity); heads = d/head_dim grows (head_dim fixed).
Init law = as built in the module (the engine overrides it per its rules; engine rule only quoted where committed, see section 4).

### 2a. Llama (`llama.py`)
| tensor | shape (out x in) | grow | fixed | init as built |
|---|---|---|---|---|
| tok | vocab x d | d (out) | vocab (in, one-hot) | nn.Embedding N(0,1) |
| wq | heads*64 x d | both | per-head 64 | nn.Linear default (uniform, std 1/sqrt(3d)); engine overrides |
| wk, wv | (heads/4)*64 x d | both (ratio 1/4 fixed) | 64 | same |
| wo | d x heads*64 | both | | same |
| w1,w3 / w2 | 11d/4 x d / d x 11d/4 | both | | same |
| out | vocab x d | d (in) | vocab (out) | same |
| RMSNorm gains | d | d | | 1 |
Fixed: positions T, vocab, head_dim 64, depth, kv ratio 4. No bias, no mHC, no experts.

### 2b. DeepSeek-V4.1 (release Dims)
| tensor | shape | grow | fixed | init as built |
|---|---|---|---|---|
| embed | vocab x d | d | vocab | N(0,1) |
| attn.wq_a | d/2 x d | both (latent=d/2) | | Linear default |
| attn.wq_b | heads*64 x d/2 | both | 64 | Linear default (headwise: per-head N(0,1/latent)) |
| attn.wkv | 64 x d | fan-in | fan-out 64 | Linear default; then kv_norm (RMSNorm(64)) |
| attn.wkv_c, wgate_c | 64 x d (coff 1; V4.1 has no overlap/ape) | fan-in | fan-out 64 | Linear default; pool (softmax over ratio) then c_norm |
| wkv_global | 64 x d | fan-in | 64 | Linear default; kv_global_norm |
| indexer.wq | 4*32 x d/2 | fan-in (latent) | fan-out 128 | Linear default; q then `rms_norm` over index_dim 32 |
| indexer.wk | 32 x 64 | none | both fixed | Linear default; `rms_norm` over 32 |
| indexer.weights | 4 x d | fan-in | fan-out 4 | Linear default |
| sink | heads | heads | | zeros |
| out.wo_a | groups(2) x d/4 x (heads*64/2) | rank, per | groups | N(0,1/per) |
| out.wo_b | d x 2*d/4 | both | | Linear default |
| moe.router | 8 x d | fan-in | experts 8 | Linear default |
| moe.w_gate,w_up | 8 x d/2 x d | ff=d/2, d | experts | N(0,1/d) |
| moe.w_down | 8 x d x d/2 | | experts | N(0,2/d) |
| moe.shared_* | d/2 x d, d x d/2 | both | | Linear default |
| balance (buffer) | 8 | | | zeros, never updated (sec 5) |
| mHC fn | 24 x 4d | fan-in | fan-out 24 | Linear default, input `rms_norm(vec X)` |
| mHC alpha_pre/post/res | 1 | | scalars | 0.01 constant |
| mHC base_pre/post/res | 4, 4, 4x4 | | | zeros |
| Collapse fn/alpha/base | 4 x 4d / 1 / 4 | fan-in | | Linear default / 0.01 / zeros |
| enc/dec norms, final norm, head | | | | RMSNorm gain 1; head vocab x d |
Fixed (do not scale with width): index_dim 32, index_heads 4, head_dim 64, rotary 16, window 128, topk 64/128, groups 2, experts 8, k 2, ratio 2/1, mHC n=4, vocab, positions.
Growing: d, latent d/2, heads=d/64, expert hidden d/2, shared hidden d/2, wo rank d/4, wo per-group heads*64/2.
(`deepseek.py:102-134, :155-190, :200-267, :62-81, :300-312, :362-391`.)

### 2c. Kimi K3 reduced (`kimi.py`; HEAD_DIM 16, KV_RANK 16, DECAY_RANK 8)
| tensor | shape | grow | fixed | init |
|---|---|---|---|---|
| KDA wq,wk,wv (`per_head`, :50) | heads x 16 x d | heads, d | 16 | N(0,1/d) |
| KDA q/k/v_conv | heads x 16 x 4 | heads | 16, 4 | N(0,1/4) |
| KDA b_proj | heads x d | both | | Linear default |
| KDA f_down, f_up | 8 x d ; heads*16 x 8 | fan-in d; fan-out heads*16 | fan-out 8 / fan-in 8 | Linear default |
| KDA f_bias | heads x 16 | heads | 16 | N(0,1) (O(1) iid) |
| KDA A | heads x 1 | heads | | ones |
| KDA g_proj, o_proj | heads*16 x d ; d x heads*16 | both | | Linear default |
| MLA wq_a, wq_b | d/2 x d ; heads x 16 x d/2 | | 16 | Linear default ; N(0,2/d) |
| MLA wkv_a | 16 x d | fan-in | fan-out 16 | Linear default, then kv_norm(16) |
| MLA wk_b, wv_b | heads x 16 x 16 | heads | both 16 (not a growing matrix) | N(0,1/16) |
| MLA gate, wo | heads*16 x d ; d x heads*16 | both | | Linear default |
| MoE w_down, w_up | d/2 x d ; d x d/2 | both | | Linear default |
| MoE router | E x d | fan-in | E | Linear default, sigmoid scores |
| MoE w_gate,w_in,w_out | E x ff x d/2 ; E x d/2 x ff | latent d/2, ff=d/2/g | E | N(1/latent), N(1/ff) |
| MoE norm (RMSNorm(latent)), shared 2x SiTUGLU(d, d/2) | | | | |
| balance | E | | | zeros, never updated |
| q_mixer, q_out (AttnRes pseudo-queries) | d | d | | zeros |
| embed, head, RMSNorm gains | | | | as Llama |
Fixed: HEAD_DIM 16, KV_RANK 16, DECAY_RANK 8, KERNEL 4, E, k=2, positions, vocab, depth sources.

## 3. Nonlinearities, smoothness, kinks, and their LEVEL

Smoothness class: PC^{1,1} = C^1 with locally (polynomially weighted) Lipschitz gradient (`PA:results/pro_answers/P452/T4a.md` Thm A statement, Row A).
All "smooth" entries below are C^infinity or at least C^{1,1} on the range reached; verified from the formulas, not by tests.

| op | where | class | note |
|---|---|---|---|
| SiLU | SwiGLU (all), KDA v/q/k, V4.1 experts | C^inf | |
| sigmoid | KDA beta, gate, MLA gate, K3 router scores, mHC pre/post/collapse | C^inf | |
| tanh, SiTU `4 tanh(a/4) sigmoid(a) * 25 tanh(b/25)` (`kimi.py:45`) | K3 experts | C^inf | product of smooth |
| bounded_decay `exp(-5 sigmoid(x))` (`activations.py:152`) | KDA decay | C^inf, bounded | executed with a float32 cap (`DECAY_CONTRACTION`, :149) that is inert unless exp(.)>1-2^-24 (never: max exp(-5*0)... value <= 1 is reached only as sigmoid->0; the cap is a numerical contraction, not a kink of the exact map) |
| softplus (`F.softplus`) and sqrt_softplus (`activations.py:189`) | V4.1 router scores | exact map C^inf | sp(x)>0 everywhere so sqrt(sp) is analytic. s'=sigma(x)/(2 sqrt(sp)): ~e^{x/2}/2 as x->-inf, ~1/(2 sqrt x) as x->+inf; s'' also ->0 at both ends; hence s is C^{1,1} (indeed all derivatives bounded) on all of R, not only O(1) args. Executed `F.softplus` switches to identity at 20 (jump ~2e-9, a numerical artifact; `activations.py:503-507` states it) |
| softmax, `sink_softmax` | attention, pooling (`pool`), sink | C^inf over fixed key sets | sink logit zeros-init |
| RMSNorm / `F.rms_norm` / `F.normalize` | q,k, kv, c_norm, indexer q,k, KDA q,k,o, mHC input, final norms | C^inf at positive energy | eps = dtype eps (positive); KDA output norm (`kimi.py:78`) default eps. Smooth only while energy > 0 (RMSNorm of a vector with fixed dim 16/32/64 of CLT-scale random entries: energy O(1)>0 a.s.) |
| `sinkhorn` (`torch_ops.py:62`) | mHC B | C^inf | `softmax(logits)+1e-6`, then 20 alternating normalisations with +eps: all denominators positive |
| `delta_rule` scan | KDA | polynomial in (q,k,v,decay,beta) | no kink |
| `rotary`, `short_conv`, grouped_linear, SDPA causal mask | | linear / smooth; causal and window masks are position-only (deterministic) | |
| **`relu`** (`deepseek.py:187`) | indexer score `relu(q.k/sqrt(32))` | kink at 0 | see level below |
| **top-k selection** `keymask(.,"topk",selector=index)` (:246) | compressed-key selection, enc 64 / dec 128 of T/ratio keys | piecewise constant, discontinuous | selector gets no gradient through it (`keymask.py` docstring); its own KL objective (`:250-262`, trained with `indexer_loss=True`) |
| **top-k routing** `route(.., k=2, bias=balance)` | V4.1 MoE (8 experts), K3 MoE | discontinuous in the logits (re-selection) | weights s_e/sum_sel s: smooth given the selection |
| keymask "window"/"blocks" | | deterministic position masks | not kinks in the data |
| `sparse_swiglu_route` | training executor | same function as dense route | |
Dense Llama: NO relu / top-k / kink anywhere (SDPA causal mask is positional). Kimi K3: no relu; only routing top-k.

**Levels.**
* Router logits `Linear(d, E)(x)` (E=8 fixed, T tokens fixed): a contraction over the growing d of a fixed set of (token, expert) pairs -> **scalar-level**: each logit l_{te} is one TP scalar (a width sum), the finite family {l_{te}} is a finite random vector in the limit. Top-k acts on a fixed finite index set (experts) for each token. Same for K3 (`kimi.py:166`).
* Indexer scores `s_{h,t,j} = q_{th}.k_j / sqrt(32)`: q_{th,c} (c<=32) = (indexer.wq qr)_{hc}: a growing-dim (latent) contraction into a fixed output -> scalar-level pieces; the 32-dim dot is over a FIXED index_dim (so index_dim is NOT a growing contraction; the score is a finite sum of scalar-level terms). relu then acts on a scalar-level argument; `mix(w, relu(s))` over 4 fixed heads; top-k over T/ratio keys of the resulting scalar `index_{tj}`. So relu and top-k are both **scalar-level** (finite index set tokens x heads x keys). Not row-level: no width index i survives (width contracted into the finite c<=32 / h<=4 / expert axes). Keys: V4.1 `k = rms_norm(wk(kv_c.detach()))` with wk 64->32 both fixed and kv_c itself a normalised fan-in readout (wkv_c: d -> 64): per-token random objects of fixed dimension.
  Consequence: the args are in-law random quantities (see sec 4: normalised outputs of readout-like matrices are O(1) random, scale-free), with a continuous (Gaussian-mixture) law: atomless margins at init.
* Attention logits in Llama / V4.1 / K3-MLA: `q^h . k^h / sqrt(head_dim)`, contraction over the FIXED head_dim; the head index h grows. These are Nonlin/Outer-type on head-indexed vectors (q_c, k_c for c<=head_dim are 64 separate TP vectors indexed by h), so smooth softmax over fixed keys: no kink (V4.1: only via mask/top-k above). **Row-level** objects only enter as smooth maps. The softmax is smooth, so nothing here is a kink. (The engine itself states this reading: `M:tensor_engine/assumptions.py:1844-1856` HEAD_AVERAGED_SCORES: "growing retained score axis (heads, positions) at a fixed contracted size d".)
* There is no pair-level kink and no row-level kink in any release model: every kink argument (router logit, indexer score, relu input) is scalar-level. (Check for the provers: `relu` of `scores` in the indexer takes the pair (h,t,j) fixed; the "row" is a width-free fixed index. If one instead views indexer rows as `qr` coordinates the width has already been contracted.)
* The only width-indexed discontinuity candidate is `sparse_swiglu_route`'s selection per token: fixed (token, expert) set -> scalar-level.

## 4. Engine's treatment of router / indexer / attention scales

**Router (MoE).** Matrix with growing fan-in d, FIXED fan-out E: readout-like. Committed output: toy `M:tests/golden/derivation/moe.txt` (not a release model): `param W_router: sigma=n^-1 mu=n^-1 grad=experts^(-1/2) granularity^-1` (L4 and L213) and `forward W_router: n^(-1/2)` (L15, L224); `forward scores: 1`. The issues line (L84, L233) says its init "is held at n^-1, the product of its per-axis rules ... below the largest init its uses' fans keep stable, min(experts^(1/2) granularity^(1/2) n^-1, n^(-1/2))". The same readout rule gives `unembed` sigma n^-1 (L11).
=> **Router logits at init are n^{-1/2} * (random O(1) Gaussian), jointly Gaussian across tokens (covariance = limit Gram of x, same N(0,E x^2) per expert, independent across experts)**. So the TP limit (scale 1) of the logits is deterministic zero, all experts tied; the selection is nevertheless determined by the n^{-1/2}-scale fluctuation (top-k is scale invariant: top-k(l) = top-k(sqrt(n) l), and sqrt(n) l_{te} -> a random Gaussian in law, not a TP scalar). After one step the engine says the router's logit change is Theta(1) (`M:docs/findings.md:390-393`: "the engine's router (margin n^-1/2, step Theta(1)) re-selects a rising fraction"; and L33 `delta W_router: 1`). Hence init selection = random O(1)-in-law tie-breaking; post-step selection = Theta(1) deterministic-given-data logit change plus an n^{-1/2} tie-breaking perturbation. The engine states `route margin`, `boundary avoidance`, `two-scale selection`, `balanced exposure` etc. (stated list, moe.txt L231-ish) and never reads the selection as a TP scalar. Scores `sqrt_softplus(l)` at l = n^{-1/2} g: -> sqrt(log 2) deterministic at scale 1 (all scores equal), normalised weights 1/k -> equal, so the routed sum has Theta(1) *deterministic weights* 1/k times scale at init.
(For the release V4.1 and K3 the same router primitive and readout rule apply; per-model numbers: engine output not committed.)

**Indexer scores.** The engine reads output-normalised matrices as gauge (`M:docs/research/frontier_deepseek_v41_flash.md:187`: "wq_a->q_norm, wkv->kv_norm, indexer wk->k_norm ... init scale is a pure gauge"). Thus q = rms_norm(indexer.wq qr) is O(1) random (scale-free) whatever the init scale. Scores = q.k/sqrt(32): O(1) random in law, so `relu`'s argument has a continuous density at 0 at init (positive density, atomless). Committed numbers for the indexer: none (engine output not committed). The index weights `w = weights(x)` (d->4, no norm): by the readout rule n^{-1/2}.

**Attention logits.** Llama: SDPA default scale 1/sqrt(64) with qk-norm (`llama.py:42-48`); scores = 64-term fixed dot of unit-RMS head vectors / 8: O(1), NOT vanishing. V4.1: scale head_dim^-1/2 (`deepseek.py:241`), q RMS-normed, kv RMS-normed (MQA, one shared K=V head). K3 MLA: SDPA default 1/sqrt(16), q = grouped_linear(q_norm(...)) not RMS-normed per head. K3 KDA: L2-normalised q,k -> unit vectors, delta rule, no softmax. **Important discrepancy with the brief:** none of the replicas has logits scaled 1/n over a growing contraction, so `H_unif` (scores -> 0, uniform attention) as defined in the P450/P452 examples does not hold literally in these replicas; per-head logits are O(1) random per head. See sec 6 caveat.

**H definitions (not present as a formal definitions block; the usages are):**
* H_sym: `PA:results/pro_answers/P452/T1.md:20`: "**Gaussian readout**: R_0 iid N(0, sigma^2), independent of everything else (H_sym)"; consequence `PA:results/pro_answers/P450/T1c.md:54`: "under H_sym, every scalar gate, depth logit and router logit (L1)" has zero-limit init gradient (NA_0(iii) violated).
* H_unif: `PA:results/pro_answers/P450/T1c.md:257-258` (C9): "Under H_unif the init score gradient has limit 0. The step-1 W_Q, W_K updates are signs of sqrt(n)-scale fluctuations: in law." Model: `PA:.../round2/scripts/e/ce1_open.py:2` "Self-attention (H_unif: scores <W_Q x_p, W_K x_q>/n)" (1/n over a growing contraction, so scores -> 0, uniform attention); T1b hypothesis list (`PA:results/pro_answers/P450/T1b.md:180`) lists "H_ind, H_unif, H_eps".
* H_ind: `PA:results/pro_answers/P450/T1b.md:254`: "Fresh W_Q, W_K at init (H_ind), so kappa, q are Gaussian N(0, sigma^2_{K,Q} Gamma_x)".
* H_eps: `PA:results/pro_answers/P450/T1c.md:141`: "H_eps: needed for the formula only. If eps > 0 relative to G_0, replace sign by the damped map G_0/(|G_0|+eps)"; `T1b.md` row: "H_eps per tensor at its own scale; in-law cells need sqrt(n) eps_n -> 0" (`P450.md` table row "H_eps").

## 5. The `balance` buffer

`deepseek.py:118` and `kimi.py:159`: `register_buffer("balance", torch.zeros(experts))`; used only as `bias=self.balance` in `route` (selection on s+b, no gradient; `route.py` docstring and `SELECTION_BIAS` stated, `route.py:346-352`). A search of `experiments/` and `tensor_engine/` on origin/master (`balance`, `named_buffers`, `observe`, `AuxFree`) finds **no code that updates it in any release or replica training path**: `experiments/release/train.py` has no balancing step; `premises.py:34` only hashes buffers into the init digest. So **in every committed run `balance` is identically 0.** The library modules that would update a bias exist but are not used by the replicas (`M:tensor_engine/torch_routing.py:80-104`): `AuxFreeBias.observe`: `bias += step * sign(target - counts)`, `counts = bincount` (integer loads), `target = index.numel()/experts` (so sign of an integer count minus a real target; zero only when equal); `QuantileBalancing.observe` is a quantile of scores (not integer counts). `kimi.py:14` comment: "Quantile Balancing sets it outside the gradient" (K3 paper, not implemented). If a real update were enabled, it is a function of the run's integer loads (a discontinuous, step-history-dependent buffer): outside the TP class; the engine states `BALANCED_EXPOSURE` and `SELECTION_BIAS` for it.

## 6. Zero-limit-gradient sources (init gradient limit 0) and (RS) consequences

Definition source: `PA:results/pro_answers/P452/T4b.md` Remark (iii) (Sec 2) and Sec 8: "A CLT-scale gradient under fixed eps~ moves its tensor by O(n^{-1/2}), so a later MatMul input is x + O(n^{-1/2}) D and s^2 = 0 ... So (RS) fails when a tensor's update is damped and no undamped update upstream moves the later MatMul input, and the rate is then not proved". Sec 8 item 5 lists as zero-limit init gradients: "H_sym gates, W_Q / W_K under H_unif, targets at the limit output". T4a Sec 3.1 (`PA:.../T4a.md:170-176`): "a scalar gate under H_sym, or W_Q / W_K under H_unif when nothing else moves a downstream MatMul input ... This vanishing-source case is not covered."

Candidate zero-limit-gradient tensors in the release models (my classification from the graph: parameter with no growing dim whose gradient is a forward-times-backward width average, odd in the Gaussian readout; or a tensor whose zero-init makes its logit exactly zero):

| model | tensor | why zero-limit | which later MatMul input moves only through it |
|---|---|---|---|
| all | final-norm / head: not a source | | |
| V4.1 | mHC `base_pre/post/res`, `alpha_*` | scalar/vector gate params; at init pre = sigmoid(0.01 mix + 0) = 1/2+, post = 1, B = Sinkhorn of equal logits (uniform 1/4): gradient wrt a gate is a width average of backward x forward => zero limit (H_sym type, `T1c.md:54`) | every sublayer's A X read and C (x) F write; B X mixing. But X itself moves through the (undamped?) branch weights, so downstream MatMul inputs also move through W_branch updates: (RS) may still hold there; open per site |
| V4.1 | mHC `fn` (4d -> 24) | readout-like, output multiplied by alpha=0.01 constant and fed to sigmoid/Sinkhorn: gradient factors through the zero-limit gate gradients | the coefficient path only |
| V4.1 | Collapse `fn,alpha,base` | same | final stream mix before the head |
| V4.1, K3 | router `W_router` (readout-like, fan-out E) | logits n^{-1/2} (sec 4); gradient wrt logits is s' * <dy, v_e - u> (`route.py` docstring), a width contraction => zero limit under H_sym ("router logits" are named in `T1c.md:54`); engine golden `grad W_router: experts^(-1/2) granularity^-1` (moe.txt L80) is the engine's entrywise reading, not a statement of the TP-scalar limit | the routed expert-weight mixing; selection is not a MatMul input |
| V4.1 | `sink` (zeros, vector over heads) | logit shift of a softmax: gradient = -p_sink <p, dP>: width-averaged forward x backward | attention output scale only |
| V4.1 | indexer.wq/wk/weights | trained only through the indexer's own KL objective (inputs detached): gradient from a different loss, entries not zero-limit; but its outputs affect only the top-k selection, i.e. no MatMul input moves through it except via the discontinuous selection | selection only |
| K3 | `q_mixer`, `q_out` (AttnRes pseudo-queries, zeros) | logit = <q, RMSNorm(v_s)> = 0 at init; gradient entries = (scalar logit gradient, a width average odd in R) x key entries: zero-limit common factor; spec says "AttnRes logits (K3) ... regime (b)" (`PA:results/specs/p450_followups_v2.md` Task 3 "Release models") | every depth read (read = alpha-weighted source sum; a read input is moved by the block weights too) |
| K3 | KDA `f_bias` (O(1) random iid per channel), `A` (ones), `b_proj`, `f_down/f_up` | gates through bounded sigmoid/exp: gate gradient is a width average of backward.forward -> zero limit for A, b_proj direction? (A: scalar per head, a vector over heads that is width-indexed -> not scalar. Per-head scalar over a growing head index: gradient = sum over 16 channels fixed x tokens: not an average over width. So NOT zero-limit.) Classification needs the engine's own "in-law sources" pass (spec 3a `in_law_sources`, not implemented in master) | |
| Llama | none of the head-local params are scalars; wq/wk: see caveat | | |
**Caveat that provers must settle (potentially contradicts spec v2 "W_Q/W_K under H_unif for all three")**: in the replicas head_dim is FIXED and heads GROW, so wq/wk have both dims growing and each head's logit is an O(1) sum over fixed 64 coordinates. Their entrywise gradient G_{(h,c),j} = sum_t g_{t,hc} z_{tj} has the same entry scale as any hidden matrix's gradient (g_{t,hc} is O(1) per entry; it is odd under R but nonzero per entry); only averages over h vanish. Under Adam at fixed eps~ these matrices move by Theta(eta) per entry, coherently with z (the same Outer instruction as any hidden matrix), not damped. I did not find the engine run that decides this; `M:docs/findings_log.md:2726-2744` says "W_q / W_k under Adam move at mu from step 1 (-1.001 to -1.046 against -1.0, steps 1-4)" (a transformer with this head layout, measured exponents of the update), consistent with undamped movement. The statement in the task ("W_Q/W_K move only through damped zero-limit-gradient sources, H_unif") should therefore be re-checked per model: it holds for scores scaled 1/n over a growing contraction (the P450 H_unif model), and may fail for the replicas' fixed-head_dim attention. Open item for provers: decide (RS) for wq/wk on the limit Grams of the replica graph.

## 7. Adam eps regimes and optimizers per group

Engine eps rule (`M:tensor_engine/solve.py:3756-3830`, `size_eps`; `M:tensor_engine/assumptions.py:895-923`): eps is "sized at the smallest gradient of its run (both gradient scales ... so it damps no step". So eps's width exponent = min over init-scale and trained-scale gradient readings; where the init reading is below the trained one, `EPS_BELOW_TRAINED_GRADIENT` is stated: "eps falls relative to [the trained gradient] along width: ... n^(e_min - e_trained)", i.e. eps~ = eps_n/s_n(trained) -> 0 (regime (a)/(b) of the spec), "a stated departure from eps tracking the quantity it is added to". `EPS_DAMPED_ONSET` states where a step may still be damped. Spec v2 Task 3b (`PA:results/specs/p450_followups_v2.md` lines 35-98): "ε's exponent moves only where an exact order below every reading is derived"; the release models' in-law sources are labelled "regime (b)" (eps ~ sigma of the CLT-scale gradient).
Hence: **eps~ is a fixed positive constant only for tensors whose init-scale and trained-scale gradient readings share an exponent and eps is sized at it; eps~ -> 0 (eps below the trained gradient) wherever the init gradient reading is smaller than the trained one**, e.g. in the toy `moe` Adam golden: `W_router`: grad exponent n^0 (L213) but eps `experts^(-1/2) granularity^-1 n^(-1/2)` (table L303, L324): eps~ ~ n^{-1/2} -> 0, and `W_router` carries the stated `eps below the trained gradient` (stated list L231). Other toy rows are matched: embed eps n^-1 = grad n^-1; W_gate eps experts^(-1/2) granularity^(-1/2) n^-1 vs grad min(.., n^-1); unembed eps 1 vs grad 1. For the release models the per-group eps rows are not committed (engine output not committed): a cloud run of `experiments.release_models.release("deepseek_v41")` / `derive_for` is needed. Statement for the protocol's actual number: eps = 1e-8 at the proxy, scaled by the derived power of width only (PROTOCOL.md:60-63); so at any fixed width the run has eps~ = const; the transfer asks eps~ -> const as width grows only where the exponent matches the trained gradient's.
Optimizer: release engine arm = AdamW (beta (0.9,0.95), wd 0.1) on every tensor of Llama and DeepSeek (no Muon in the release arm; `headwise_muon` replicas and K3's Muon arms are frontier checks: `M:experiments/frontier_rules.py:33-38`, `M:tests/frontier_replicas_shared.py:137-148`). K3: Muon/Moonlight/HyperP arms (no Adam arm committed for K3 in the release); Muon needs the (H-Mu) route of C2.
So D0 (C2) holds on tensors whose eps exponent equals the trained gradient exponent; fails (eps~ -> 0) on tensors with `EPS_BELOW_TRAINED_GRADIENT` stated (the router in the golden).

## 8. Yang-Littwin, Tensor Programs IVb, arXiv:2308.01814

Fetched through `WebFetch` of https://arxiv.org/html/2308.01814 (the PDF was binary). The fetch tool summarises with a small model and refused long verbatim quotes (125-char limit), so what follows is **not a verbatim transcription**; I quote only the short fragments it returned as exact and paraphrase the rest. Section numbers below are the ones the fetched text showed. Provers should re-read Sections 2.6.1, 2.6.3, 2.6.4 of the HTML to confirm.
* **Definition 2.6.1 (Sec 2.6.1, Eq 2.17), OuterNonlin:** "choose integer r >= 0 and function psi: R^{|x|(r+1)+l} -> R; append to x the vector" y with entries
  `y_alpha = (1/n^r) sum_{beta_1..beta_r = 1}^{n} psi(x_alpha; x_{beta_1}; ...; x_{beta_r}; c)`, where x_gamma is the gamma-th row of x (all vectors so far) and c the scalars; "We call r+1 the order of psi in this context." (The returned text also says the instruction does not directly turn scalars into scalars.)
* **Definition 2.6.5 (Sec 2.6.3), ket rule:** "If x is generated by OuterNonlin as in Eq. 2.17, then |x> := f(|x>)" where f(y) is the expectation of psi(y; |x>^1; ...; |x>^r; c_hat), the |x>^i iid copies of the ket and c_hat the limit of the scalars. 
* **Theorem 2.6.10 (Sec 2.6.4), Master Theorem:** "Consider a NE (x) OR^T program with (Gaussian) Setup 2.6.3 or (non-Gaussian) Setup 2.6.4"; scalars c -> c_hat almost surely. It is stated for scalars; the vector-level convergence is referenced to Lemma 4.8.2 (Chapter 4, not read).
* **Comparison with `PA:results/pro_answers/P452/T4a.md` Sec 1, instruction (O)** (lines "(O) Y(omega; mu) = integral psi(X(omega; mu), X(omega'; mu); theta(mu)) mu(d omega')"): 
  - MATCHES: r = 1: `y_alpha = (1/n) sum_beta psi(x_alpha, x_beta; c)` <-> `Y(omega) = E_{omega'} psi(X(omega), X(omega'); theta)`; the limit rule (expectation over an independent copy of the ket evaluated at the limiting scalars c_hat) is the same formula at mu = P with X-hat(omega) as the ket realisation; the transposed form is a swap of arguments in both.
  - DIFFERS: (i) IVb allows general order r+1 (r summed indices); T4a's (O) and Lemma R+ restrict to one summed index (r=1) ("Outer instructions have one summed index", T4a Sec 0 R+ row). So T4a covers a subset of IVb's NE (x) OR^T. (ii) IVb's x_alpha is the full row of all earlier vectors, psi takes all of them and the scalars c; T4a's X is "a finite tuple of earlier vectors" and theta(mu) a scalar vector: same content. (iii) IVb's limit is a statement about kets (random variables, iid copies) and a.s. convergence of scalars; T4a re-expresses programs as measure programs at the empirical measure P_n of iid rows (Lemma R+), with limit = TP recursion at mu = P (identified "directly, no Master Theorem"), and adds hypotheses IVb's statement does not contain here (Gaussian matrices, PC^{1,1} kernels, (RS), fixed constants). (iv) Regularity of psi in IVb (the setup's pseudo-Lipschitz-type assumption) was not returned by the fetch; not compared. (v) IVb Theorem 2.6.10 gives only scalars' a.s. convergence; T4a's centred CLT / rate are additional results (not in IVb).
  So: the definition and the limit rule for r=1 match; the T4a theorems are not consequences of IVb's Master Theorem alone.

## 15 facts the provers need
1. Release models: dense Llama (`llama.py:129`, head_dim 64, depth 4), `DeepSeekV41` with raised `Dims` (head 64, index_dim 32 x 4 heads, window 128, topk 64/128, 8 experts k=2, 4 mHC streams, Adam arm), K3 reduced `KimiK3(kda_layers=1, attnres=True)` (replica only, Muon arms; no release run).
2. heads = d/head_dim GROWS in all three; head_dim, index_dim, index_heads, KV_RANK, experts, k, top-k counts, window, positions, vocab, mHC n=4, depth sources are FIXED.
3. Dense Llama contains no relu, top-k or kink; K3 only the router top-k; V4.1 has router top-k, indexer relu and indexer top-k.
4. Every kink argument (router logit, indexer score, relu input) is scalar-level (fixed finite index set; width already contracted); there is no row-level or pair-level kink in any release model.
5. SiLU, sigmoid, tanh, SiTU, bounded_decay, softmax, Sinkhorn(softmax+eps), delta rule, RMSNorm (positive eps) are smooth; sqrt(softplus) is C^{1,1} (indeed C^inf, bounded derivatives) on all of R (softplus>0); executed softplus has a 2e-9 numerical threshold jump.
6. Routers are readout-like (fixed fan-out E): engine init sigma n^-1, logits n^{-1/2} * (jointly Gaussian O(1)); TP limit of logits at init is deterministic 0 (all tied), selection set by the sqrt(n)-fluctuation; scores sqrt(softplus(0)) equal, weights 1/k.
7. After one step the engine reads the router logit change as Theta(1) (margin n^-1/2, step Theta(1): `docs/findings.md:390-393`); top-k selection then rests on a two-scale (n^{-1/2} vs Theta(1)) ranking.
8. Normalised outputs of fixed-fan-out matrices (indexer q,k; wkv, wkv_c, c_norm inputs; MLA kv; mHC input) are scale-free O(1) in-law random vectors of fixed dimension (RMSNorm gauge): indexer scores are O(1) random, with a continuous law at 0.
9. Attention logits are O(1) at init in all replicas (fixed head_dim, 1/sqrt(head_dim), qk-norm); they are NOT the 1/n-scaled H_unif scores. Whether W_Q/W_K are "damped-only" is therefore doubtful and must be decided on limit Grams (engine's `HEAD_AVERAGED_SCORES` states the head-averaging reading).
10. H_sym = Gaussian readout (P452 T1:20); scalar gates, depth logits and router logits have zero-limit init gradient (T1c:54). H_unif = scores <W_Q x, W_K x>/n -> 0 (E_symmetry ce1_open.py:2; T1c:257). H_ind = fresh independent W_Q, W_K (T1b:254).
11. `balance` is never updated anywhere in master (identically zeros); the unused library updater is `bias += step*sign(target-counts)` with integer bincount loads (`torch_routing.py:100-104`).
12. Release engine arm optimizer: AdamW (0.9,0.95), eps 1e-8 base, wd 0.1, on all tensors; eps scaled only by the derived width exponent; eps is sized at the smallest init/trained gradient reading, so eps~ -> 0 wherever init gradient order < trained (stated `EPS_BELOW_TRAINED_GRADIENT`, e.g. toy `W_router`: eps n^-1/2 vs grad n^0).
13. Per-parameter release-model derivation outputs are not committed (only toy `moe`/Llama-toy goldens); eps/sigma tables for the release models need a cloud run.
14. IVb Def 2.6.1/2.6.5 (OuterNonlin, order r+1; ket = E psi over iid kets at c_hat) agrees with T4a (O) for r = 1; T4a restricts to r = 1 and adds Gaussian/PC^{1,1}/(RS) hypotheses; IVb's Master Theorem is scalar-only (verbatim text unconfirmed, fetch was summarised).
15. Spec v2 labels V4.1/K3 in-law sources (routers, mHC scalars, AttnRes logits) "regime (b)"; D0 (C3) fails for V4.1/K3 on top-k and relu (scalar-level kinks), (C4) is undecided for W_Q/W_K, (C2) holds only where eps exponent equals the trained gradient exponent.
