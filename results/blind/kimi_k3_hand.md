# Kimi K3 — blind calculation, before derivation

Checkout c75872cfbf3b8e52011a9d0abf264aab9b899aae. Inputs: CLAUDE.md, replica source/config, gauge, objective and forward interface, and paper notes. No derivation output, golden or test expectation used.

## Experiment and conventions

* experiments/release/replica_gate.py:measure uses ADAM, via tests/coverage_replica.py:14–32 (builder/config only). experiments/models/frontier.py REDUCED["kimi_k3"] builds experiments/models/kimi.py:KimiK3 with one KDA then one GatedMLA per Block AttnRes block, **each** with a LatentMoE. Not KDAOnly or the residual variant. Three KDAs instead changes constants. The gate measures width at fixed depth; I extrapolate separately in block count L, not layers per block. The published optimizer case in experiments/frontier_rules.py is a different run. docs/papers/kimi_k3.md §§1–5 (report pp4–6,10–11) supports bounded decay, AttnRes and per-head Muon in the report, not any scaling rule for this gate.
* n = width; heads n/16, MLA query latent, MoE latent and expert hidden grow linearly. Fixed 16 channels/head, KV rank 16, decay rank 8, kernel 4, vocab 256, 4 experts, top 2, granularity 1, two shared experts. Hold examples and positions (gate 2×64), time horizon, moment clocks, constants and active fractions fixed. Assume some non-first positions, active coordinates and nontrivial signal. The gate doesn't specify a loss in its trace. I condition gradient powers on a standard order-one per-logit seed (e.g. mean cross-entropy over fixed tokens); an undeclared loss cannot itself determine epsilon. Multiplying loss by C multiplies all eps by C.
* A power p means proportional to n^p (or L^p), not its reciprocal. abc: stored random std n^(-b), forward factor n^(-a), LR n^(-c); choose a=0, multiplier-free, including the head. All **parameter** forward exponents (0,0). Use AdamW with eps outside sqrt, decay term -ηλW; not coupled L2. Init "1" for unit gains denotes actual constant one, not a random draw; zero means exact zero. No trainable balance buffer, key normalization gain, headwise output RMS gain or SDPA temperature.
* Checked docs/papers/tp5.md §Table 3 (TP5.tex:427–458), transformer examples :1141–1250 and desiderata :2441–49: distinguish variance from std, outputs bounded not necessarily nonvanishing. docs/papers/adamw_wd.md §§1–4 (L:350–380,388–413,868–877) for AdamW and the fixed decay-timescale alternative; complete_d_p.md §§3–4 (app:169,179,185, tab:39–55) for matching eps to gradients and the plain residual comparator only. docs/papers/attnres.md §§1–2 (ar:18–34,50–73, exp:5–8) supplies the uniform zero-query architecture, **not** a depth scaling theorem. The following extensions are mine.

## Local calculation

Centered independent fresh rows and distinct output projections, bounded moments and nondegenerate RMS, weak enough correlations for square-root cancellation of fresh sums (conditional on their inputs); no cancellation among competing leading gradient paths. Fixed-dimensional smooth operations and their derivatives cost no powers; ignore normalization floors, extreme small denominators, saturation, precision and masked-out gradients. Generic tangent component survives RMS/L2 projections. Treat the bounded KDA scan at fixed sequence length as a finite computation, not a long-time limit. Fixed top-k support in differentiation, nondegenerate normalized weights, balanced exposure, ignore discrete switches in linear response. No hidden head sum in a per-head weight. The scalar A per head multiplies only 16 coordinates.

For input RMS one and fan F, independent init gives √F σ, but the update on an example in the batch contracts like Fη: the moment-normalized row has order-one entries and nonzero overlap with this input (for one position, sign(g_i x_j)x_j gives sign(g_i)|x_j|). This needs a fixed effective number of examples, **not** an independent random step. Thus σ=F^(-1/2), η=1/F for an ordinary hidden projection. The untied readout must also tolerate a feature change aligned with its initial rows, Fσ at most constant: take σ=η=1/n, initial logits order n^(-1/2). With fixed vocab, this seeds hidden cotangents of size 1/n. A wide-to-wide transpose contributes √n times n^(-1/2); gradients per entry are output cotangent times input. A wide bank fed by a shared fixed latent instead backprops √n times 1/n = n^(-1/2) to that latent at random init, since the finite-input weights are order one. Same contraction for a router derivative against independent expert contrasts. Centering over selected experts removes the common mode, not the contrast. This is a **first-gradient** computation: condition on hidden Jacobians and use a fresh independent head; no assumption that learned contrasts stay independent of the loss.

Eps tracks RMS(g) since m and √v have that scale. Decay convention: match **output effect**, i.e., ηλ times the order-one hidden feature to the targeted local step, not ηλσ to η. Equivalently λ=F for wide-input maps and 1 for fan fixed; for a small/zero readout apply this to its learned size (keep a constant shrinkage fraction when local target is one). For vectors normally excluded from decay this is the exponent *if enabled*. Exact zero decay stays zero.

### Width predictions

Columns are powers. W = local stable-at-init calculation with **hot** fixed bottlenecks (order-one logits/latents); see S below for aligned feature motion. Names under blocks.*.layers.*; K = first mixer, M = second. Every named linear/norm includes its .weight. Same rule for both MoEs.

|parameters|init std/value|mult|η|eps at init|λ|
|---|---:|---:|---:|---:|---:|
|embed|0|0|0|-1|0|
|norm (final), norm1, norm2, moe.norm, M.q_norm|one|0|0|-1|0|
|head|-1|0|-1|0|1|
|K.wq,wk,wv; b_proj,g_proj,o_proj|-1/2|0|-1|-1|1|
|K.q_conv,k_conv,v_conv,f_bias|0|0|0|-1|0|
|K.A|one|0|0|-1|0|
|K.f_down|-1/2|0|-1|-1/2|1|
|K.f_up|0|0|0|-1|0|
|M.wq_a,wq_b,gate,wo|-1/2|0|-1|-1|1|
|M.wkv_a|-1/2|0|-1|-1/2|1|
|M.kv_norm|one|0|0|-1/2|0|
|M.wk_b,wv_b|0|0|0|-1|0|
|moe.w_down,w_up,w_gate,w_in,w_out; shared.{0,1}.{w1,w2,w3}|-1/2|0|-1|-1|1|
|moe.router|-1/2|0|-1|-1/2|1|
|q_mixer,q_moe,q_out (multiple sources)|zero|0|-1|-1/2|1|

First block first q_mixer sees only embedding: softmax identically 1; gradient zero, no maximal LR/eps/decay inferred for that instance. More generally conditional on live paths.

**W vs S is important.** W gives exact local powers under CLT and assumes no O(1) alignment of a *preceding* feature change with a hot bottleneck's initial rows. It is not generically safe for end-to-end Adam. If a finite scalar z=W x has δz~1/√n and W~1/√n, then Wᵀδz competes with the ordinary 1/n backward path. A sign step on x (including pre-norm gain times input) can align with W, giving W Δx~√n. For strong μP stability I would instead impose **S**: σ=n^-1 on f_down, router and wkv_a as on head, η=n^-1 still; accept small initial values (router sigmoid still order one, f_bias supplies decay variation, KV RMS removes overall scale). Compare docs/papers/mup_moe.md Table 1 L:204,208 router after absorbing multiplier versus complete_mue.md L:383–388 hot router. Neither covers all these bottlenecks. In S:
* f_down and router eps still n^-1/2 at first gradient, f_up eps n^-3/2 because its input is small. A unit f_up step is maximal for the *subsequent* order-one input; at init its isolated action shrinks. Decay powers unchanged on the learned scale.
* kv_norm sees normalized activations, eps n^-1/2; wkv_a eps n^0 at init from the √n RMS Jacobian, assuming negligible floor even here. Its raw update moves a small latent to order one and its normalized change is bounded but not linearized. With fixed floor at arbitrarily large n this convention fails. An alternative is to allow a large raw latent under the norm, which no longer enforces raw stability.
* On **trained**, coherently aligned wide-to-finite gradients, n terms of size 1/n can sum to one. Then f_down, router, wkv_a (order-one latent), kv_norm and live pseudo-query eps can all have width power 0, and f_up returns to -1. This is an upper/typical-training alternative, not what the independent head gives at step zero. No single eps necessarily tracks both.

## Depth calculation (powers add independently to width in the wide-first regime)

Literal model D: let m~L sources for a bulk block or output. At q=0, the raw read is S/m, S=E+Σ b_j including partial if present. Independent centered unit block outputs give RMS(S)=√m. Pre-RMS converts this to S/√m, not S/m; its derivative w.r.t. each b is of order L^-1/2. No extra scalar on the blocks in D. Assume bounded transport over macroscopic fractions of depth (no additional powers from later Jacobian products), and coherent addition of trained changes to the common stream. Each block thus needs Δb~L^-1/2 to contribute 1/L. The backward signal in a bulk block carries L^-1/2. At the embedding assume critical early transport: the summed early paths compensate direct dilution, e.g. squared backward gains ∏(1+1/j)~L from first to last; target order-one embedding motion. Without that assumption embedding eps is not determined by the bulk argument (direct path alone L^-1/2). Normalizing the stream before every sublayer is essential. This is an idealized depth limit above the normalization floor; discontinuous rerouting, random gains different from critical at the boundary, or loss of coherence can change it.

Alternative C: explicit α=1 stable residual budget: multiply every **branch contribution** (including partial) by 1/L relative to the embedding before reading; this is not in the raw torch formula. Then S=E+Σ b_j/L has order-one RMS, read RMS~1/L, normalized sensitivity to each branch L^-1, embedding order one. Each branch can move by one; ε carries 1/L. More generally α≥1/2 yields η~L^(α-1), eps~L^-α when S stays order one. This uses a branch factor, not a second parameter multiplier. Assume RMS floors negligible on scaled keys/values too. No paper here fixes which depth convention to use.

Query calculation: for normalized read r=RMSNorm(S) write t for its downstream cotangent width 1/n, depth factor d (1 for output, L^-1/2 D or L^-1 C for bulk). At q=0,
  
    grad_q = Σ_i k_i <P t, v_i> / RMS(S),   k_i=RMSNorm(v_i),

where P removes radial motion (hence no softmax common term), v_i includes any branch scaling. For random init the dot is a CLT not an aligned sum. In D each score derivative has scale d/√(nL), summing about L independent key directions gives eps d/√n. For n≫L, sign(grad_q) has overlap ~1/√L with an individual key; score motion η n/√L. Assume roughly orthogonal sources, exchangeable contrasts, fixed positions and well-spread sign direction. To move the normalized read by the target order via scores multiply the usual 1/n LR by √L (and for a block by L^-1/2). If L≫n the random score noise η√n competes; do not extend the monomial blindly. In C the embedding score derivative is suppressed by the small angle O(1/√L) of S from E after radial projection; the L other terms of order d/(L√n) together are comparable. Hence eps d/√(nL); a single embedding score has order-one overlap, giving η=1/n to keep all contrasts bounded. Initial feature motion from bounded scores then vanishes in depth; on learned coherent sums the angle can become order one. In either case choose decay for q on the size learned from its own steps, ηλ constant.

|group|init|parameter mult|η D / C|eps D / C|λ D / C|
|---|---:|---:|---:|---:|---:|
|embed, final norm, head|0|0|0 / 0|0 / 0|0 / 0|
|all K, M, both MoEs, norm1/2 (including finite bottlenecks)|0|0|-1/2 / 0|-1/2 / -1|0 / 0|
|live q_mixer,q_moe|zero|0|0 / 0|-1/2 / -3/2|0 / 0|
|q_out|zero|0|1/2 / 0|0 / -1/2|-1/2 / 0|

Depth init 0 means no change to the width table. D query decay is relative to the dense score-action step, not entrywise matching to zero. A depth-independent shrinkage **timescale** on ordinary hidden weights instead of matching local feature effects would add +1/2 to λ in D. Bulk powers need not apply to a fixed-index early read with O(1) sources. These are conditional scaling calculations, not a proof of a uniform infinite-depth or joint limit.
