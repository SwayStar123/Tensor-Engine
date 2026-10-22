# Kimi K3: Open Frontier Intelligence
Kimi Team technical report, July 2026 · official source:
`https://raw.githubusercontent.com/MoonshotAI/Kimi-K3/3cb39dfd32e51c3328e2e4b4af21341247d06c43/k3_tech_report.pdf`
· SHA-256 `86fb82a63ced501f0c3f4f404c0c6fa88a7a6cfac17aae81fd1a8f455998067c`

Anchors use the report's printed page and equation/section numbers: `[p5, Eq. 5]`, for example. The locally extracted
text is only an aid; the PDF is authoritative.

## 1. Scope and architecture

Kimi K3 is a 2.78T-total, 104.2B-active native-multimodal MoE [p1, Abstract; p11, Table 1]. Its decoder interleaves
three Kimi Delta Attention (KDA) layers with one Gated MLA layer, uses Attention Residuals across depth, and uses a
Stable LatentMoE with SiTU-GLU [pp3-8, Sections 2.1-2.3]. The report gives architecture constants and a training
recipe, not asymptotic parameterization rules.

## 2. Bounded KDA decay

KDA applies a channel-wise retention $\alpha_t$ “before applying the Delta Rule update” [p4, Eqs. 1-4]. Kimi K3 maps the
decay logit to
$$g_t^h=g_{\min}\operatorname{Sigmoid}(e^{A_h}z_t^h),\qquad
\alpha_t^h=\exp(g_t^h),$$
with fixed $g_{\min}=-5$ and $A_h$ initialized to zero [p5, Eq. 5]. Thus each coordinate obeys
$e^{-5}<\alpha_{t,j}^h<1$ [p5]. The reason stated is numerical: over a 16-token tile the cumulative log-decay stays in
$(-80,0)$, bounding reciprocal rescaling below $e^{80}$ and enabling dense Tensor Core computation [p5].

“After applying RMSNorm independently to each head,” KDA applies a full-rank sigmoid output gate [p5, Eq. 6].

## 3. Attention Residuals

The report adopts AttnRes's learned pseudo-query, keys/values from prior layer outputs, RMS-normalized-key softmax, and
weighted value read [p6, Eqs. 8-9]. Block AttnRes sums outputs within blocks and reads completed blocks plus the current
partial block; the final output reads all blocks [p6, Eq. 10]. Kimi K3 uses eight blocks of size 12, producing a partial
final block and nine stored sources when the embedding is counted [p6]. The report does not itself state the pseudo-query
initialization; that zero-init rule is stated in the AttnRes source (`docs/papers/attnres.md`).

## 4. Per-Head Muon and recipe

For Q, K, and V projections, Kimi K3 partitions momentum matrices by head and applies Newton--Schulz orthogonalization
to each head block separately rather than to the full projection matrix [p10, Section 2.5]. The report motivates this as
equalizing update scale across heads, but gives no asymptotic scaling derivation [p10]. Training uses Per-Head Muon,
Kimi K2's “weight clipping strategy,” cosine decay with 1% linear warmup, and weight decay 0.1 [p11, Section 3.3].
Table 1 lists hidden dimension 7,168 and 96 attention heads [p11, Table 1]. The report does not give KDA's head
dimension; `text_config.linear_attn_config.head_dim` is 128 in the [pinned released configuration](https://huggingface.co/moonshotai/Kimi-K3/resolve/f831ab66814297da540d832a5235f8e904f29d06/config.json).

## 5. What the source does not say

It does not specify how Kimi K2's clipping is specialized to KDA, state that pseudo-queries are zero-initialized, derive
learning-rate exponents, or say that head count must scale with width. Those claims require respectively the K2 report,
the AttnRes paper, or an explicit engine/model assumption.

## 9. Audit notes

### 9a. Source issues

No internal contradiction relevant to the audited engine rules was found.

### 9b. Repository disagreements

None in the checked bounded-decay and architectural attributions. The engine correctly treats fixed head dimension with
growing head count as its tested K3 regime rather than a rule claimed by the report.
