# An Empirical Study of μP Learning Rate Transfer
arXiv 2404.05728v6 · Lucas Lingle · source: references/papers/mup_lr_empirical/neurips_2024.tex (the only `\documentclass` file; it contains the whole paper and appendix, bibliography is neurips_2024.bbl)

Anchor convention: `[tex:N]` = line N of `neurips_2024.tex`, relative to `references/papers/mup_lr_empirical/`. Table numbers are not stated in the source; labels are `\label{...}`.

## 1. Scope and setting

- Architecture: decoder-only pre-norm transformer (MHA then MLP residual blocks, LayerNorm before each block and before the unembedding in the notation of Section 2; experiments use non-parametric RMSNorm by default) [tex:89-126, tex:180].
- Optimizer: AdamW, $\beta_1=0.9,\ \beta_2=0.98,\ \epsilon=10^{-9}$, weight decay 0.0, gradient clip 1.0 in the ablations [tex:183]. The Lion optimizer is one ablation [tex:265].
- Scaling axis: **width only** (model width $M$). Depth fixed at $L=24$ (ablations) or $L=12$ (large run). Depth-$\mu$P is not used because it "requires only one linear layer stacked per residual block, while transformers use two" [tex:129]. A $L=96$ run exists with zero-initialized residual blocks [tex:626-643].
- Only the **base learning rate** $\alpha$ is transferred [tex:162]. Everything is empirical: no theorem. The paper asks whether the LR optimum found at width 128 predicts the optimum at larger widths (grid is 4x wide in LR, powers $2^{-2j}$) [tex:187].
- Token budgets: up to 33B tokens for the ablations and 190B for the large run [tex:73]; Everett et al. use 6B [tex:355].
- Data: C4, T5 tokenizer, context 256 [tex:171]. Single seed for all main results (same seed everywhere); three-seed repeats only for $M=128$ (appendix) [tex:174, tex:553-597].

## 2. Notation and definitions

- $V$ vocabulary, $C$ context length, $M$ model width, $H$ heads, $D$ head width, $F$ MLP hidden width, $L$ depth, $\phi$ elementwise activation [tex:89-113].
- Embedding $\mathbf W^E\in\mathbb R^{V\times M}$, $\mathbf X^0_i=\mathbf W^E_{z_i}$ [tex:92]. Per-head $\mathbf W^{AQ},\mathbf W^{AK},\mathbf W^{AV}\in\mathbb R^{M\times D}$; $\mathbf W^{AO}\in\mathbb R^{HD\times M}$ [tex:100, tex:111]. MLP $\mathbf W^{FI}\in\mathbb R^{M\times F}$, $\mathbf W^{FO}\in\mathbb R^{F\times M}$ [tex:113]. Unembedding $\mathbf W^U\in\mathbb R^{M\times V}$ [tex:121].
- Layer [tex:96-98]:
$$\mathbf X^\ell=\mathbf X^{\ell-1}+\text{MHA}(\mathbf X^{\ell-1})+\text{MLP}(\mathbf X^{\ell-1}+\text{MHA}(\mathbf X^{\ell-1})).$$
- Attention [tex:101-109]: $\mathbf Y=\text{LayerNorm}(\mathbf X)$, $\mathbf Q=\mathbf Y\mathbf W^{AQ}$, $\mathbf K=\mathbf Y\mathbf W^{AK}$, $\mathbf V=\mathbf Y\mathbf W^{AV}$, $\mathbf S=\tau^{-1}\mathbf Q\mathbf K^\top+\mathbf M$, $\mathbf P=\text{Softmax}(\mathbf S)$, $\mathbf O=\mathbf P\mathbf V$. $\tau^{-1}>0$ "typically set to $1/\sqrt D$"; $\mathbf M$ causal mask [tex:110].
- MLP [tex:114-117]: $\mathbf Y=\text{LayerNorm}(\mathbf X)$, $\mathbf O=\phi(\mathbf Y\mathbf W^{FI})\mathbf W^{FO}$.
- Output [tex:122-126]: $\mathbf Y=\text{LayerNorm}(\mathbf X^L)$, $\mathbf U=\text{Softmax}(\mathbf Y\mathbf W^U)$; loss $-\frac1C\sum_{i=0}^{C-1}\log\mathbf U_{i,\mathbf z_{i+1}}$.
- $P=128$ proxy width (base width); $\alpha$ = **base learning rate**, "the learning rate for all parameters when $M=P$" [tex:158].
- $\Theta$: $f=\Theta(g)$ iff $\exists x_0,c,C>0$ with $cg\le f\le Cg$ for $x>x_0$ [tex:132].
- Default sizes: $HD=M$, $F=4M$ [tex:158]; $D=128$, $H=M/D$ [tex:180].
- "Transfer" mark (check/cross) in tables: the optimal $\alpha$ of the $M=128$ run matches the optimum at larger widths (as stated in the text for each row; the criterion is not formalized). "Independent weight decay": decay coefficient $\lambda s_t$ instead of $\eta\lambda s_t$ ($\eta$ = LR of the tensor, $s_t$ schedule) [tex:237].

## 3. Assumptions

- $\mu$P with i.i.d. Gaussian init and Adam is taken from Yang et al. 2022 (TP5) [tex:131]; rules are "a special case of those in Appendix B.1" of TP5 [tex:158].
- Head width $D$ is fixed across widths, so "any constant $\tau^{-1}\ne0$ technically complies with $\mu$P" [tex:160]. The paper then shows the constant matters in practice [tex:160, tex:218-220].
- Weight decay and multiplicative nonlinearities are not covered by the TP5 rules; the paper tests them empirically [tex:84].

## 4. Rules / parameterization tables

### 4.1 $\mu$P scaling rules for transformers (`rules-table`) [tex:134-156]

Caption: "$\mu$P scaling rules for transformers; a rule for attention scale is detailed in the main text." Columns 1-2 "Init Variance ($\Theta$)", "Adam LR ($\Theta$)"; columns 3-4 "Init Variance (Exact)", "Adam LR (Exact)" [tex:140]. The exact columns are what the experiments use. Text [tex:131] calls the first three columns the general $\mu$P Adam rules for transformers. Hidden-weight Adam LR is always $\Theta(1/\text{fan-in})$ in the $\Theta$ columns.

| Param [line] | Init var ($\Theta$) | Adam LR ($\Theta$) | Init var (exact) | Adam LR (exact) |
|---|---|---|---|---|
| $\mathbf W^E$ [142] | $1$ | $1$ | $1$ | $\alpha$ |
| $\mathbf W^{AQ}$ [144] | $1/M$ | $1/M$ | $1/M$ | $\alpha P/M$ |
| $\mathbf W^{AK}$ [145] | $1/M$ | $1/M$ | $1/M$ | $\alpha P/M$ |
| $\mathbf W^{AV}$ [146] | $1/M$ | $1/M$ | $1/M$ | $\alpha P/M$ |
| $\mathbf W^{AO}$ [147] | $1/(HD)$ | $1/(HD)$ | $1/M$ | $\alpha P/M$ |
| $\mathbf W^{FI}$ [149] | $1/M$ | $1/M$ | $1/M$ | $\alpha P/M$ |
| $\mathbf W^{FO}$ [150] | $1/F$ | $1/F$ | $0.25/M$ | $\alpha P/M$ |
| $\mathbf W^U$ [152] | $1/M^2$ | $1/M$ | $1/M^2$ | $\alpha P/M$ |

Notes from the text [tex:158]: the exact rules were chosen "to make the initialization similar to a standard parameterization (only the unembedding initialization differs), and to make learning rates as uniform as possible (only the embedding learning rate differs)". With $HD=M$, $F=4M$ the exact column's $0.25/M$ is $1/F$.

### 4.2 Other prescriptions stated in text

- Attention scale: $\mu$P uses $\tau^{-1}=\Theta(1/D)$; the paper uses $\tau^{-1}=1/D$ ("in preliminary experiments we observed only a small improvement from using smaller multiples of $1/D$") [tex:160].
- Biases (when present): LR $\Theta(1)$ "following TP5", so exact LR $\alpha$ [tex:197].
- RMSNorm gains (when present): "$\alpha=\Theta(1)$ learning rate scaling for the gains as dictated by TP5" [tex:206]; the scalar-gain variant is also tested [tex:204].
- Default norm: non-parametric RMSNorm; no biases; RoPE on queries and keys; ReLU MLP activation [tex:180].
- Absolute scaling variant [tex:533-535]: hidden-weight LR $\eta=\alpha/\texttt{fan\_in}$ instead of $\alpha P/M$ (relative to the proxy); "equivalent up to architecture-dependent constants", but hidden LRs are no longer equal across tensors.
- Batch-size rule [tex:274, tex:280]: for a $4\times$ smaller batch (same tokens) every LR in the table is multiplied by $0.5$; for a $4\times$ larger batch by $2$ (citing You et al. 2020, Malladi et al. 2022).
- Weight decay: standard (library) AdamW applies $\eta\lambda s_t$; independent WD applies $\lambda s_t$ [tex:237]. No width scaling of $\lambda$ is prescribed; $\lambda$ is a fixed constant in all experiments (0.1 standard; $10^{-3},10^{-4},10^{-5}$ independent) [tex:241, tex:599-624].
- SwiGLU: $F=5M$ (MLP has $7.5M^2$ parameters) [tex:253]. Multi-query attention: $F=5M$ [tex:261]. Squared-ReLU: no stated change.
- Embedding normalization: nonparametric RMSNorm on embeddings; LRs and init unchanged [tex:246].
- Zero-initialized queries: $\mathbf W^{AQ}=0$ at init [tex:212].
- Standard unembedding init: variance $1/M$ ("STP") instead of $1/M^2$ [tex:224].

## 5. Theorems, lemmas, propositions, corollaries

None in the source.

## 6. Derivation logic / heuristics

None derived. Rationales offered:
- Why attention scale might not matter: with $D$ fixed across $M$, $1/\sqrt D$ vs $1/D$ "can be treated as a constant multiplier" [tex:218]. The experiments contradict this expectation (Section 7) [tex:220].
- Weight decay: the library form's effective decay $\eta\lambda$ changes with width because $\eta$ does; independent WD advocated by Wortsman et al. 2023 and Littwin & Yang 2023 [tex:237]. Heuristic strategy proposed: train the proxy without decay, apply decay to the target only [tex:242].
- Multiplicative nonlinearities are "superlinear" and "may create outliers that interfere" with transfer (TP5) [tex:252]; observed not to.
- Low-precision caveat for attention scale: constant multiplier choice "may impact learning rate transfer from very narrow widths $M$ when training in low-precision formats" [tex:220].

## 7. Empirical claims

Setup [tex:176-183]: $L=24$, $M\in\{128,512,2048\}$ (4.7M to 1.2B non-embedding parameters), $D=128$, $F=4M$, $2^{18}$ tokens/batch, float32 params, bfloat16 activations and gradients, 125K steps, 10K warmup then linear decay to zero. LR sweep $\alpha\in\{2^{-2j}:1\le j\le5\}=\{2^{-10},\dots,2^{-2}\}$ [tex:187]. Validation loss at best checkpoint [tex:173]. Optimal $\alpha$ for the baseline: $2^{-6}$ at every width.

### 7.1 Ablation table `mu-table` [tex:374-449] (caption: validation losses; best in bold)

Columns $\alpha=2^{-10},2^{-8},2^{-6},2^{-4},2^{-2}$; then Transfer mark. Row "Our Baseline $\mu$P" etc. List below is `M=128 / 512 / 2048`, each with the five losses; **bold** marked with `*`.

| Ablation [line] | M | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ | Transfer |
|---|---|---|---|---|---|---|---|
| Baseline $\mu$P [384-386] | 128 | 3.846 | 3.743 | *3.695 | 3.884 | 4.143 | yes |
| | 512 | 3.114 | 2.993 | *2.953 | 3.221 | 3.506 | |
| | 2048 | 2.711 | 2.553 | *2.511 | 2.563 | 3.244 | |
| Projection biases [388-390] | 128 | 3.838 | 3.735 | *3.705 | 3.911 | 4.269 | yes |
| | 512 | 3.108 | 2.986 | *2.947 | 2.970 | 3.557 | |
| | 2048 | 2.710 | 2.552 | *2.529 | 2.672 | 3.418 | |
| Vector RMSNorm params [392-394] | 128 | 3.842 | 3.744 | 3.689 | *3.670 | 3.681 | **no** |
| | 512 | 3.101 | 2.992 | 2.951 | *2.950 | 3.412 | |
| | 2048 | 2.692 | *2.553 | 2.609 | 2.605 | 3.169 | |
| Scalar RMSNorm params [396-398] | 128 | 3.843 | 3.749 | 3.692 | *3.670 | 4.471 | **no** |
| | 512 | 3.106 | 3.000 | 2.961 | *2.959 | 3.515 | |
| | 2048 | 2.704 | 2.570 | *2.525 | 2.542 | 3.334 | |
| Zero query init [400-402] | 128 | 3.836 | 3.743 | *3.694 | 3.877 | 4.167 | yes |
| | 512 | 3.115 | 2.992 | *2.949 | 3.135 | 3.532 | |
| | 2048 | 2.711 | 2.553 | *2.510 | 2.551 | 3.272 | |
| Standard attention scale [404-406] | 128 | 3.836 | *3.758 | 3.905 | 4.140 | 4.597 | **no** |
| | 512 | 3.104 | 2.993 | *2.962 | 3.449 | 4.184 | |
| | 2048 | 2.706 | 2.555 | *2.525 | 3.306 | 7.280 | |
| Standard unembedding init [408-410] | 128 | 3.861 | 3.765 | *3.699 | 3.896 | 4.161 | yes |
| | 512 | 3.119 | 2.990 | *2.951 | 3.265 | 3.582 | |
| | 2048 | 2.716 | 2.554 | *2.509 | 2.564 | 7.471 | |
| Cosine schedule [412-414] | 128 | 3.846 | 3.743 | *3.695 | 3.906 | 4.143 | yes |
| | 512 | 3.114 | 2.995 | *2.955 | 3.225 | 3.506 | |
| | 2048 | 2.712 | 2.558 | *2.518 | 2.572 | 3.244 | |
| Weight decay (standard AdamW, $\lambda=0.1$) [416-418] | 128 | 3.760 | *3.679 | 3.694 | 3.741 | 4.011 | **no** |
| | 512 | 3.057 | 2.963 | *2.957 | 3.139 | 3.373 | |
| | 2048 | 2.686 | 2.535 | *2.502 | 3.123 | 6.594 | |
| Embedding normalization [420-422] | 128 | 3.834 | 3.743 | *3.693 | 4.012 | 4.120 | yes |
| | 512 | 3.115 | 2.993 | *2.954 | 3.028 | 3.506 | |
| | 2048 | 2.710 | 2.553 | *2.512 | 2.564 | 7.316 | |
| SwiGLU [424-426] | 128 | 3.800 | 3.740 | *3.715 | 4.090 | 7.024 | yes |
| | 512 | 3.070 | 2.975 | *2.953 | 3.175 | 6.863 | |
| | 2048 | 2.677 | 2.536 | *2.505 | 2.553 | 4.571 | |
| Squared ReLU [428-430] | 128 | 3.808 | 3.735 | *3.686 | 3.999 | 4.484 | yes |
| | 512 | 3.071 | 2.964 | *2.929 | 3.184 | 7.299 | |
| | 2048 | 2.666 | 2.516 | *2.482 | 2.532 | 3.259 | |
| Lion [432-434] | 128 | *3.708 | 3.736 | 4.057 | 4.344 | 10.380 | **no** |
| | 512 | 2.952 | *2.947 | 3.416 | 3.961 | 10.285 | |
| | 2048 | 2.519 | *2.511 | 3.151 | 10.377 | 10.377 | |
| Multi-query attention [436-438] | 128 | 3.811 | 3.708 | *3.667 | 3.881 | 4.121 | yes |
| | 512 | 3.101 | 2.979 | *2.940 | 3.187 | 3.518 | |
| | 2048 | 2.715 | 2.564 | *2.521 | 2.546 | 3.257 | |
| 4x smaller batch [440-442] | 128 | 3.855 | 3.774 | *3.736 | 3.945 | 4.104 | yes |
| | 512 | 3.120 | 3.011 | *2.977 | 3.024 | 3.521 | |
| | 2048 | 2.714 | 2.568 | *2.527 | 2.549 | 3.223 | |
| 4x larger batch [444-446] | 128 | 3.844 | 3.735 | *3.697 | 3.716 | 10.380 | yes |
| | 512 | 3.141 | 2.990 | *2.965 | 3.305 | 10.373 | |
| | 2048 | 2.745 | 2.556 | *2.541 | 2.697 | 7.197 | |

Text claims per ablation:
- Baseline: optimum $2^{-6}$ transfers across all three widths; the smallest model's $\alpha$ "directly predicts the optimum" for models over an order of magnitude larger [tex:193]. Verified with bf16 mixed precision [tex:191].
- Biases: transfer holds, but biases "do not reliably improve quality" over baseline [tex:199].
- Parametric RMSNorm (vector or scalar gains, LR $\Theta(1)$ per TP5): optimum does not transfer [tex:206]. Also, at the optimal $\alpha$ trainable gains harm quality of the largest models relative to the baseline; suggests omitting gains [tex:208].
- Zero query init: transfers; "slight yet consistent improvement in loss" [tex:214].
- Standard attention scale $1/\sqrt D$: "quite suboptimal", worse than baseline, and optimum from $M=128$ not transferred [tex:220]. Same lack of transfer at $D=32$ (Section 7.2). Resolved with float32 plus 3-seed average, but not with 3 seeds alone [tex:220, tex:560].
- Standard unembedding init ($1/M$): transfers [tex:226]. (Everett et al. 2024 report a similar result [tex:226].)
- Cosine vs linear schedule: both perform similarly; transfer holds [tex:232].
- Weight decay (standard form, $\lambda=0.1$): $\alpha$ does not transfer from $M=128$ to larger; but the optimum between the two larger models is unchanged and matches the no-WD baseline optimum [tex:241]. Proposed heuristic: omit WD in the proxy, apply to the target.
- Embedding normalization: transfers; "improvement in model quality over the baseline is negligible" [tex:248]. Lower init variances for embeddings "harmed stability" with the width-constant embedding LR [tex:248].
- SwiGLU and Squared ReLU: both allow transfer, "despite the presence of the multiplicative interactions" [tex:255].
- Multi-query attention: compatible [tex:263].
- Lion (hidden LR $\propto 1/M$ like $\mu$P Adam): $\alpha$ did not transfer from $M=128$; optimum $2^{-8}$ is preserved between the two larger models [tex:269]. Three-seed averaging at $M=128$ restores transfer [tex:269, tex:561].
- 4x smaller / larger batch with LRs scaled by $0.5\times$ / $2\times$: transfer holds [tex:276, tex:282].

### 7.2 Extra heads, $D=32$ (`extra-heads-table`, $L=24$) [tex:451-481]

Columns as above ($2^{-10},\dots,2^{-2}$), only $M=128,512$:

| Group [line] | M | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ | Transfer |
|---|---|---|---|---|---|---|---|
| Baseline $\mu$P [466-467] | 128 | 3.813 | 3.720 | *3.678 | 3.997 | 7.519 | yes |
| | 512 | 3.106 | 2.985 | *2.951 | 3.005 | 6.962 | |
| STP attention scale [469-470] | 128 | 3.798 | *3.716 | 3.865 | 4.105 | 7.273 | **no** |
| | 512 | 3.097 | 2.986 | *2.958 | 3.451 | 7.158 | |
| Decoupled weight decay [472-473] | 128 | 3.722 | *3.650 | 3.660 | 3.708 | 3.919 | **no** |
| | 512 | 3.049 | 2.951 | *2.945 | 3.218 | 3.414 | |
| Lion [475-476] | 128 | 3.676 | *3.666 | 4.092 | 10.380 | 10.380 | yes |
| | 512 | 2.943 | *2.942 | 3.421 | 10.373 | 10.373 | |

Claim [tex:481]: $D=32$ "did not qualitatively alter our transfer results, with the exception of the Lion optimizer experiment, where transfer now appears to work." (The row label in the table is "Decoupled Weight Decay"; the text elsewhere calls the library version standard WD.)

### 7.3 Standard parameterization (STP) [tex:284-306, tex:483-505]

STP transformer: trainable biases, parametric RMSNorm, attention scale $1/\sqrt D$, unembedding variance $1/M$, one Adam LR $\eta$ for all tensors [tex:287]. `sp-table` [tex:289-304], LR $\eta\in\{2^{-10},2^{-8},2^{-6},2^{-4},2^{-2}\}$:

| M | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ |
|---|---|---|---|---|---|
| 128 [299] | 3.841 | 3.757 | *3.706 | 3.879 | 4.030 |
| 512 [300] | 3.013 | *2.967 | 2.987 | 3.383 | 7.403 |
| 2048 [301] | *2.738 | 2.902 | 7.247 | 7.477 | 7.314 |

`sp-highres-table` [tex:488-503] ($L=24$), LR $2^{-13},\dots,2^{-4}$ (ten columns):

| M | $2^{-13}$ | $2^{-12}$ | $2^{-11}$ | $2^{-10}$ | $2^{-9}$ | $2^{-8}$ | $2^{-7}$ | $2^{-6}$ | $2^{-5}$ | $2^{-4}$ |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 [498] | 4.187 | 4.036 | 3.917 | 3.841 | 3.792 | 3.757 | 3.726 | *3.706 | 3.724 | 3.879 |
| 512 [499] | 3.264 | 3.127 | 3.051 | 3.013 | 2.988 | 2.967 | *2.961 | 2.987 | 3.185 | 3.383 |
| 2048 [500] | 2.623 | *2.574 | 2.605 | 2.738 | 2.739 | 2.902 | 2.853 | 7.247 | 7.142 | 7.477 |

Claims [tex:306, tex:505]: for all sizes the best STP loss exceeds the best baseline $\mu$P loss; optimal LR shows no transfer and is not linear on a log-log scale; at $M=2048$ the STP optimum is worse than the standard-attention-scale or parametric-RMSNorm ablations alone and worse than baseline $\mu$P. Suggested cause: width-constant embedding LR, nonparametric RMSNorm and $\mu$P attention scale help [tex:306].

### 7.4 Scaling up [tex:308-340]

$L=12$, $M\in\{128,512,2048,8192\}$ (about 2M, 40M, 600M, 10B non-embedding parameters), zero-initialized queries, Squared ReLU, $2^{21}$ tokens/batch, 90K steps; AdamW $\beta_1=0.9,\ \beta_2=0.95,\ \epsilon=10^{-8}$, "decoupled weight decay $\lambda=0.1$" (which form is meant: see 9a item 3), clip 1.0 [tex:313-316]. `largescale-table` [tex:318-334], $\alpha\in\{2^{-8},2^{-6},2^{-4}\}$:

| Params | M | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ |
|---|---|---|---|---|
| 2M [328] | 128 | 3.791 | *3.766 | 3.814 |
| 40M [329] | 512 | 3.016 | *2.983 | 3.004 |
| 600M [330] | 2048 | 2.513 | *2.459 | 2.466 |
| 10B [331] | 8192 | 2.238 | *2.167 | 2.169 |

`largescale-highres-table` ($L=12$) [tex:510-528], $\alpha\in\{2^{-8},\dots,2^{-4}\}$:

| Params | M | $\lambda$ | $2^{-8}$ | $2^{-7}$ | $2^{-6}$ | $2^{-5}$ | $2^{-4}$ |
|---|---|---|---|---|---|---|---|
| 2M [520] | 128 | 0.0 | 3.870 | 3.843 | 3.819 | *3.803 | 3.805 |
| 2M [522] | 128 | 0.1 | 3.791 | 3.768 | *3.766 | 3.773 | 3.814 |
| 40M [523] | 512 | 0.1 | 3.016 | 2.996 | *2.983 | 2.985 | 3.004 |
| 600M [524] | 2048 | 0.1 | 2.513 | 2.477 | 2.459 | *2.456 | 2.466 |
| 10B [525] | 8192 | 0.1 | 2.238 | 2.190 | 2.167 | *2.161 | 2.169 |

Claims [tex:336-340]: optimum transfers from a model "4000x smaller" at the coarse granularity; at $2\times$ granularity there is "a slight drift in the optimum $\alpha$ as a function of model width" (from $2^{-6}$ at $M=128,512$ to $2^{-5}$ at $M=2048,8192$ with $\lambda=0.1$); the same drift appeared with this WD form in the ablations; the no-WD proxy ($M=128$, optimum $2^{-5}$) transfers better to the largest WD model. Emergent outliers (reported at about 7B in other work) "do not significantly interfere" at this scale. Suggested future fixes: independent WD, Lion, Adam-only methods from Littwin & Yang 2023, Everett et al. 2024.

### 7.5 Independent weight decay (`iwd-table`, $L=24$) [tex:599-624]

LR $\alpha\in\{2^{-10},2^{-8},2^{-6},2^{-4}\}$:

| $\lambda$ | M | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ |
|---|---|---|---|---|---|
| $10^{-3}$ [611-613] | 128 | 3.864 | 3.728 | 3.673 | *3.666 |
| | 512 | 3.270 | 3.089 | *2.997 | 3.312 |
| | 2048 | 2.948 | 2.730 | *2.646 | 2.647 |
| $10^{-4}$ [615-617] | 128 | 3.759 | 3.684 | *3.661 | 3.936 |
| | 512 | 3.031 | 2.959 | *2.927 | 3.311 |
| | 2048 | 2.626 | 2.535 | *2.498 | 2.528 |
| $10^{-5}$ [619-621] | 128 | 3.835 | 3.734 | *3.689 | 3.877 |
| | 512 | 3.094 | 2.984 | *2.946 | 3.211 |
| | 2048 | 2.682 | 2.543 | *2.503 | 2.542 |

Claim [tex:239]: the optimal $(\alpha,\lambda)$ appears to transfer; at fixed $\lambda=10^{-3}$ the optimal $\alpha$ alone did not (possible instabilities in larger models).

### 7.6 Absolute scaling (`abs-baseline-table`, $L=24$) [tex:530-551]

Hidden LR $=\alpha/\texttt{fan\_in}$; $\alpha\in\{2^{-1},2^{1},2^{3},2^{5}\}$:

| M | $2^{-1}$ | $2^{1}$ | $2^{3}$ | $2^{5}$ |
|---|---|---|---|---|
| 128 [546] | 3.687 | *3.664 | 3.677 | 4.191 |
| 512 [547] | 2.986 | *2.950 | 2.966 | 3.579 |
| 2048 [548] | 2.588 | *2.538 | 3.029 | 3.776 |

Transfer: yes (optimum $2^1$ at all three widths).

### 7.7 Three-seed repeats at $M=128$ (`multiseed-table`, $L=24$, mean $\pm$ std over 3 seeds) [tex:553-597]

| Group [line] | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ |
|---|---|---|---|---|---|
| Baseline $\mu$P, D=128 [574] | 3.840 ± 0.006 | 3.744 ± 0.003 | *3.695 ± 0.002 | 3.908 ± 0.013 | 4.195 ± 0.045 |
| Baseline $\mu$P, D=32 [575] | 3.813 ± 0.001 | 3.713 ± 0.004 | *3.695 ± 0.037 | 3.901 ± 0.002 | 7.589 ± 0.380 |
| Projection biases [576] | 3.838 ± 0.002 | 3.744 ± 0.007 | *3.702 ± 0.002 | 3.806 ± 0.077 | 5.317 ± 1.717 |
| Vector RMSNorm params [577] | 3.833 ± 0.007 | 3.743 ± 0.002 | 3.689 ± 0.003 | *3.677 ± 0.007 | 3.845 ± 0.086 |
| Scalar RMSNorm params [578] | 3.835 ± 0.007 | 3.750 ± 0.001 | 3.694 ± 0.003 | *3.679 ± 0.004 | 4.218 ± 0.166 |
| Zero query init [579] | 3.837 ± 0.003 | 3.743 ± 0.002 | *3.692 ± 0.001 | 3.909 ± 0.030 | 4.358 ± 0.350 |
| STP Attn, D=128 [580] | 3.832 ± 0.003 | *3.756 ± 0.002 | 3.893 ± 0.032 | 4.147 ± 0.022 | 8.990 ± 1.303 |
| STP Attn, D=32 [581] | 3.797 ± 0.004 | *3.717 ± 0.003 | 3.829 ± 0.016 | 4.108 ± 0.013 | 8.338 ± 1.778 |
| STP Attn, D=128, fp32 [582] | 3.831 ± 0.002 | 3.755 ± 0.001 | *3.719 ± 0.004 | 4.106 ± 0.029 | 4.918 ± 0.286 |
| STP Attn, D=32, fp32 [583] | 3.795 ± 0.005 | 3.716 ± 0.004 | *3.685 ± 0.003 | 4.094 ± 0.003 | 5.675 ± 0.042 |
| STP unembedding init [584] | 3.853 ± 0.006 | 3.755 ± 0.008 | *3.699 ± 0.002 | 3.940 ± 0.057 | 4.154 ± 0.016 |
| Cosine schedule [585] | 3.840 ± 0.005 | 3.745 ± 0.003 | *3.696 ± 0.002 | 3.916 ± 0.014 | 4.195 ± 0.045 |
| Weight decay [586] | 3.750 ± 0.008 | *3.681 ± 0.005 | 3.691 ± 0.001 | 3.752 ± 0.003 | 4.003 ± 0.009 |
| Emb normalization [587] | 3.836 ± 0.002 | 3.744 ± 0.003 | *3.698 ± 0.004 | 4.049 ± 0.038 | 4.178 ± 0.065 |
| SwiGLU [588] | 3.801 ± 0.003 | 3.741 ± 0.002 | *3.722 ± 0.008 | 4.064 ± 0.047 | 6.566 ± 0.506 |
| Squared ReLU [589] | 3.806 ± 0.005 | 3.732 ± 0.002 | *3.695 ± 0.008 | 3.976 ± 0.056 | 5.177 ± 0.921 |
| Lion, D=128 [590] | 3.706 ± 0.002 | *3.693 ± 0.009 | 4.074 ± 0.025 | 6.546 ± 3.318 | 10.382 ± 0.006 |
| Lion, D=32 [591] | *3.674 ± 0.002 | 3.688 ± 0.049 | 4.084 ± 0.002 | 10.382 ± 0.006 | 10.382 ± 0.006 |
| Multi-query attn [592] | 3.801 ± 0.006 | 3.713 ± 0.006 | *3.673 ± 0.005 | 3.947 ± 0.058 | 4.135 ± 0.028 |
| 4x larger batch [593] | 3.846 ± 0.004 | 3.741 ± 0.007 | *3.694 ± 0.008 | 4.901 ± 2.033 | 10.382 ± 0.006 |
| 4x smaller batch [594] | 3.857 ± 0.005 | 3.774 ± 0.002 | *3.735 ± 0.001 | 3.965 ± 0.012 | 4.126 ± 0.005 |

Claims [tex:558-562]: for parametric RMSNorm, standard attention scale, and weight decay, the 3-seed $M=128$ optimum still does not match the larger-width optima of `mu-table`; for STP attention scale at $D\in\{32,128\}$, float32 resolves the lack of transfer; Lion at $D=128$: transfer is resolved with three seeds alone; Lion at $D=32$: optimum unclear because of high standard error at some $\alpha$.

### 7.8 Deeper models (`deep-table`, $L=96$, zero-initialized residual blocks) [tex:626-643]

$\alpha\in\{2^{-11},2^{-9},2^{-7},2^{-5}\}$:

| M | $2^{-11}$ | $2^{-9}$ | $2^{-7}$ | $2^{-5}$ |
|---|---|---|---|---|
| 128 [639] | 3.565 | 3.495 | *3.456 | 3.640 |
| 512 [640] | 2.894 | 2.789 | *2.753 | 2.848 |

No accompanying text claim in the source; the appendix section is referenced from the footnote at [tex:179] ("We consider using $4\times$ deeper models briefly"). "Zero-initialized residual blocks" is stated in the caption only; the mechanism (which weights) is not specified.

### 7.9 Summary conclusions [tex:359-361]

Transfer worked "in most cases", not with trainable RMSNorm parameters or the standard attention scale; workarounds: nonparametric RMSNorm and $1/D$ attention scale (both also improve performance); standard WD can prevent transfer; omitting decay from the proxy or independent WD helps; $\mu$P (as used) beats STP with parametric RMSNorm and standard attention scale; $\mu$-transfer from a 2M model approximately predicts the optimum at 10B with slight drift.

## 8. Reference code pointers

- Codebase: `https://github.com/lucaslingle/mu_transformer` [tex:174]. Implementation: Jax/Flax, TPU V3 pod slices with 128-256 cores, FSDP strategy (Xu et al. 2021) [tex:169-170]. Bitwise-deterministic data pipeline similar to Megatron [tex:173]. No pseudocode in the paper.

## 9. Notes (ours, not the paper's)

### 9a. Errors / typos / inconsistencies in the paper

1. **VERIFIED, table numbering.** The text refers to "Table 2" for the LR formulas / "the setting in Table 2" [tex:246, tex:274, tex:280], but the rules table (`rules-table`, [tex:134]) is the first float in the document, so it is Table 1 in the compiled numbering. The referenced rules are those of `rules-table`; this is a stale reference.
2. **Not an error: "4000x smaller".** [tex:336, tex:361]. Non-embedding parameters scale as $M^2L$ and $M$ goes $128\to8192$, so the ratio is $64^2=4096$; the "2M ... 10B" labels [tex:313, tex:328-331] are rounded ($12LM^2$ gives 2.36M and 9.66B).
3. **Terminology note, not an error: "decoupled weight decay".** [tex:84] uses "decoupled weight decay" for Loshchilov's AdamW, i.e. the library $\eta\lambda s_t$ form defined at [tex:237], as distinct from what the paper calls "independent" weight decay ($\lambda s_t$). So [tex:316] and the "Decoupled Weight Decay" row label at [tex:472] denote the library form, consistent with the drift discussion [tex:338-340].
5. **SUSPECTED, mixed-sign transfer criterion.** Table marks are not defined. For "Vector RMSNorm params" the 512 optimum is $2^{-4}$ by a margin of 0.001 over $2^{-6}$ (2.950 vs 2.951) [tex:393], and for "Lion" the 128 optimum is $2^{-10}$ against $2^{-8}$ at larger widths [tex:432-434]. The marks are the author's judgement.
6. **NIT.** Text [tex:197] says biases' learning rate "under $\mu$P is given as $\Theta(1)$". Table `rules-table` has no row for biases or gains [tex:139-153].

### 9b. Discrepancies between this paper and our files

Our files that discuss the same rules: `tests/references.py` (TP5_TABLE3 at 15-23, COMPLETE_D_P_TRANSFORMER at 49-62), `docs/papers/tp5.md`, `docs/research/lr_large_scale.md`, `docs/papers/adamw_wd.md`. No file in `docs/research` mentions this paper (grep for "Lingle", "2404.05728"); `docs/papers/adamw_wd.md:85` cites it as "lingle2024largescale" for "$\mu$P LR scaling breaks under AdamW".

1. **RMSNorm gain LR.** `tests/references.py:57-59` records Complete(d)P gain LR as width-independent (`ln_attn0`, `q_norm0`, `ln_f`: `adam_lr` = ONE), and `tests/references.py:20` records the TP5 bias LR as ONE. Lingle's measured result is that trainable RMSNorm gains with LR $\Theta(1)$ (and base LR $\alpha$) do **not** transfer the optimal LR [tex:206, tex:392-398]. Our records make the gain Adam LR width-independent: `tests/references.py:57-59` (`ln_attn0`, `q_norm0`, `ln_f` all ONE) and `docs/papers/completep.md`'s Pre-LN and Final-LN LR rows ($\eta_\text{base}$). Lingle's failure of the $\Theta(1)$ gain LR to transfer, for both vector and scalar gains [tex:206, tex:392-398], is therefore a genuine unexplained tension. Other setup differences: fixed depth ($L=24$), no QK-norm, bf16. $\epsilon$ is not the explanation: `tests/references.py:63-70` records gain gradients of about $0.044/n$ at init (about $3\times10^{-4}$ at $M=128$, $2\times10^{-5}$ at $M=2048$), and Lingle's $\epsilon=10^{-9}$ [tex:183] is 4-5 orders below that. This is not a refutation of the engine rules.
2. **Adam $\epsilon$.** Lingle uses fixed $\epsilon=10^{-9}$ in all width-scaling runs (and $10^{-8}$ in the large run) [tex:183, tex:316]; `tests/references.py:25-28` and `docs/research/lr_large_scale.md:34-35` record $\epsilon\propto1/m_N$ for hidden weights. The paper's transfer results are for fixed $\epsilon$ and do not test an $\epsilon$ rule.
3. **Unembedding init and LR.** Lingle `rules-table` gives unembedding init variance $1/M^2$ and LR $\alpha P/M$ [tex:152]; `tests/references.py:17,20` TP5 output init std exponent $-1$ (variance $M^{-2}$), `adam_lr` exponent $-1$: consistent. Lingle's ablation shows init variance $1/M$ also transfers [tex:224-226, tex:408-410], which is not a statement our files record. `docs/research/lr_large_scale.md:33-34` lists Complete(d)P's unemb init $\times m_N^{-2}$ (variance), consistent with Lingle's baseline.
4. **Embedding.** Lingle: embedding init variance $1$, LR $\alpha$ width-independent [tex:142]; consistent with `tests/references.py:53` (`embed`, `adam_lr` ONE) and the TP5 input row (`:20`). `tests/references.py:34` ($u$-$\mu$P) records embedding LR $1/\sqrt{\text{fan-out}}$ as an empirical choice; Lingle's embedding normalization ablation reports instability for lower embedding init variance with the constant embedding LR [tex:248].
5. **Attention scale.** `docs/papers/tp5.md:283` and `docs/research/u_mup.md:80` record $1/d_{head}$ attention. Lingle's ablation shows that at fixed $D$ the choice $1/\sqrt D$ vs $1/D$ still matters empirically for transfer [tex:220], although he expected only a constant multiplier [tex:218]; neither of our files records this empirical finding. Not a contradiction with TP5's theory.
6. **Weight decay.** `docs/papers/adamw_wd.md:85` attributes Lingle's observation "$\mu$P LR scaling breaks under AdamW" to $\tau_\text{iter}$ changing with width at fixed $\lambda$. Lingle's evidence is [tex:241, tex:416-418] ($M=128$ optimum differs from larger widths, larger-width optimum matches the no-WD baseline) and independent WD [tex:239, tex:611-621]. Lingle gives no mechanism; the adamw_wd attribution is the other paper's interpretation. Lingle prescribes no width scaling of $\lambda$ (fixed values, [tex:241]); `docs/research/lr_large_scale.md:35` records Complete(d)P's hidden WD $\times m_N$.
7. **Batch size (consistent).** Lingle's $4\times$ batch rule (LR $\times0.5$ for $4\times$ smaller, $\times2$ for $4\times$ larger [tex:274, tex:280]) matches `CLAUDE.md` derivation step 7 (LR $\propto\sqrt{B/D}$).

Nothing else in Lingle's rules table has a counterpart in our files that disagrees.
