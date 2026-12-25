# Quantifying Hyperparameter Transfer and the Importance of Embedding Layer Learning Rate
arXiv 2605.21486v1 · Dayal Singh Kalra, Maissam Barkeshli · source: references/papers/transfer_embedding_lr/main.tex (one TeX file; figures are PDFs)

Anchor convention: `[main:N]` = `main.tex:N`. "(figure)" values are printed only in the source's figure PDFs (read with `pdftotext`); they have no TeX line and are not anchored claims.

## 1. Scope and setting

- Decoder-only GPT: 12 blocks, no biases, context 1024, vocab 50304, FineWeb-Edu [main:792-794]; width $n\in[128,2048]$ by adding heads, head dimension $d=64$ [main:796]. Embedding/output tying is not stated.
- AdamW $\beta_1=0.9,\beta_2=0.95,\epsilon=10^{-8}$; warmup-stable-decay 20/60/20 [main:798]; peak $\eta$ and $\lambda$ swept per width [main:800].
- Fixed-step: 10,000 steps, batch 1024. Fixed TPP: 20 tokens per parameter, batch 256 [main:802].
- Only width is parameterized [main:248]; CNN/CIFAR with Adam as a side check [main:1111]. One seed, fixed depth [main:765].

## 2. Notation and definitions

- $\mathbf h^{(l+1)}=n^{-a_l}W^{(l+1)}\phi(\mathbf h^{(l)})$; $W^{(l)}\sim\mathcal N(0,n^{-2b_l})$ (**variance**); $\eta^{(l)}=\eta n^{-c_l}$; $\lambda^{l}=\lambda n^{-d_l}$ [main:251-259].
- **Weight decay is decoupled and multiplied by the layer lr**: $\Delta\theta_l=-\eta_l\phi(g_l)-\eta_l\lambda_l\theta_l$, $\phi$ = identity (SGD) or $m/(\sqrt v+\epsilon)$ (Adam) [main:1779-1781]. The WD column $n^{-d}$ of every table is the strength $\lambda_l$, not $\eta_l\lambda_l$; $d_l=-c_l$ makes the per-step relative shrink $\eta_l\lambda_l$ width-independent [main:259, 285, 1783].
- Loss predictability error $\mathcal E$: mean squared residual of the joint model over (lr, width) [main:399]. Loss degradation $\mathcal R(\infty)=L^*(\infty)-L^*_{\rm best}(\infty)$ [main:371]. Robustness exponent $\kappa=\alpha-2\beta+\gamma$, "robust" iff $\le0$ [main:422].
- Ansatz, $\nu=\log_2\eta$ [main:357]: $L^*(n)=L^*(\infty)+An^{-\alpha}$ [main:325]; $\eta^*(n)=\eta^*(\infty)+B'n^{-\beta}$, $0<\eta^*(\infty)<\infty$, $\beta>0$ [main:331, 334]; $\nu^*(n)\approx\nu^*(\infty)+Bn^{-\beta}$ [main:360]; $H(n)=Cn^\gamma$ [main:385].

## 3. Assumptions

- $\mu$P derivation: finitely many steps as $n\to\infty$, full alignment, fixed dataset [main:272].
- $\|x\|=\Theta(1)$ [main:1363]; $\|\nabla_f\ell\|=\Theta(1)$ [main:1426]; dataset averaging and the three-term superposition add no width scaling [main:1466, 1554]; Adam's normalized update has $\Theta(1)$ entries [main:1658].
- Full alignment: $\rho_w=\rho_v=\sigma_w=\sigma_v=\omega_v=1$ [main:1882-1885]; $\omega_w=1/2$ is forced [main:1878]. The final conditions make all three terms $\Theta(1)$, stronger than the max condition [main:1591, 1918-1935].
- Multi-step: persistent weight and activation (SGD: also gradient) scales; $T=\Theta_n(1)$ [main:1954-1993].

## 4. Rules / parameterization tables

### 4.1 SP and $\mu$P for AdamW, $a=0$ form [main:221-237]

Cells are multiplier $n^{-a}$ / **variance** $n^{-2b}$ / lr $n^{-c}$ / WD strength $n^{-d}$. SP is *defined* with $1/$fan-in variance and $\eta_l=\eta/n$ for all layers [main:281]. $\mu$P is cited (Yang) and re-derived in the appendix.

| layer | SP | $\mu$P | anchor |
|---|---|---|---|
| Embedding | $1$ / $1$ / $1/n$ / $n$ | $1$ / $1$ / $1$ / $1$ | [main:224, 232] |
| Hidden | $1$ / $1/n$ / $1/n$ / $n$ | $1$ / $1/n$ / $1/n$ / $n$ | [main:225, 233] |
| Last | $1$ / $1/n$ / $1/n$ / $n$ | $1$ / $1/n^2$ / $1/n$ / $n$ | [main:226, 234] |
| LayerNorm | lr $1/n$ | lr $1$ | [main:227, 235] |
| Attention scale | $1/\sqrt d$ | $1/d$ | [main:229, 237] |

- LayerNorm: init $\gamma=1,\beta=0$, no multiplier, no decay [main:2075].
- Proposed minimal rule (**SP+Embd**): SP with embedding lr $\Theta(1)$ under AdamW [main:561]. Theory gives only the first-layer condition $a_u+c_u=0$ [main:1674]; that it suffices is empirical (width only). Its decay is not stated (the convention of section 2 would give $\lambda_{\rm emb}\propto n^0$).
- $\epsilon=10^{-8}$ and betas fixed at all widths [main:798]; no $\epsilon$ rule (noted only as breaking the gauge [main:1945]). No depth, batch, context or head-dimension width rule.

### 4.2 Derived conditions (appendix)

| condition | SGD | Adam | anchor |
|---|---|---|---|
| init | $a_u+b_u=0$, $a_w+b_w=\tfrac12$, $a_v+b_v\ge\tfrac12$ | same | [main:1816-1818] |
| first | $2a_u+c_u+a_v+b_v=0$ | $a_u+c_u=0$ | [main:1825, 1839] |
| middle (full alignment) | $2a_w+c_w+a_v+b_v=1$ | $a_w+c_w=1$ | [main:1918, 1923] |
| last (full alignment) | $a_v+b_v=1$, $2a_v+c_v=1$ | $a_v+b_v=1$, $a_v+c_v=1$ | [main:1929-1935] |
| LayerNorm | $c_{\rm LN}=0$ | $c_{\rm LN}=0$ | [main:2084] (see 9a.5) |
| decay | $c_l+d_l=0$ | same | [main:1783, 1855] |
| gauge | $a{+}\Delta,\ b{-}\Delta,\ c{-}2\Delta,\ d{+}2\Delta$ | $a{+}\Delta,\ b{-}\Delta,\ c{-}\Delta,\ d{+}\Delta$ | [main:1644, 1770, 1790-1792] |

- Without full alignment, the middle and last conditions are a max over three terms [main:1826-1835, 1840-1849].
- Attention $1/d^\alpha$ (in head dimension): $\alpha=\tfrac12$ at random init, $1$ under full alignment [main:2060-2062].

### 4.3 Gauge-equivalent $\mu$P implementations [main:2012-2037]

Cells are mult / var / lr / WD strength. All rows satisfy 4.2 (recomputed).

| implementation, layer | SGD | Adam | anchor |
|---|---|---|---|
| No multipliers, first | $1/1/n/\tfrac1n$ | $1/1/1/1$ | [main:2020] |
| middle | $1/\tfrac1n/1/1$ | $1/\tfrac1n/\tfrac1n/n$ | [main:2021] |
| last | $1/\tfrac1{n^2}/\tfrac1n/n$ | $1/\tfrac1{n^2}/\tfrac1n/n$ | [main:2022] |
| No LR scaling, first | $\sqrt n/\tfrac1n/1/1$ | $1/1/1/1$ | [main:2025] |
| middle | $1/\tfrac1n/1/1$ | $\tfrac1n/n/1/1$ | [main:2026] |
| last | $\tfrac1{\sqrt n}/\tfrac1n/1/1$ | $\tfrac1n/1/1/1$ | [main:2027] |
| Canonical, first | $\sqrt n/\tfrac1n/1/1$ | $\sqrt n/\tfrac1n/\tfrac1{\sqrt n}/\sqrt n$ | [main:2030] |
| middle | $1/\tfrac1n/1/1$ | $1/\tfrac1n/\tfrac1n/n$ | [main:2031] |
| last | $\tfrac1{\sqrt n}/\tfrac1n/1/1$ | $\tfrac1{\sqrt n}/\tfrac1n/\tfrac1{\sqrt n}/\sqrt n$ | [main:2032] |
| "CompleteP", first | $1/1/n/\tfrac1n$ | $1/1/1/1$ | [main:2035] |
| middle | $1/\tfrac1n/1/1$ | $1/\tfrac1n/\tfrac1n/n$ | [main:2036] |
| last | $\tfrac1n/1/n/\tfrac1n$ | $\tfrac1n/1/1/1$ | [main:2037] |

### 4.4 Weight tying ($V=U^\top$, separate $a_u,a_v$) (derived)

- Init $a_v+b_u\ge\tfrac12$ [main:2120]. First: SGD $a_u+c_u+a_v=0$, Adam $a_u+c_u=0$ [main:2127, 2141].
- Full alignment: middle $2a_w+c_w+a_v+b_u=1$ (SGD), $a_w+c_w=1$ (Adam); last $a_v+b_u=1$ with $2a_v+c_u=1$ (SGD), $a_v+c_u=1$ (Adam) [main:2195-2221].
- Adam example (mult / var / lr / WD): $U$ $1/1/1/1$; $W$ $1/\tfrac1n/\tfrac1n/n$; output $U^\top$ $\tfrac1n/1/1/1$ [main:2242-2244].
- Tied SP has $\Theta(\sqrt n)$ logits at init [main:2232] and needs a $1/n$ output multiplier besides the $\Theta(1)$ embedding lr [main:757].

### 4.5 Compute-optimal decay (heuristic, "not well motivated" [main:1140])

With $T\propto n^2$, try $\lambda=\Theta(1/n^2)$ (global $\lambda$; equivalently $\eta_l\lambda_l=\Theta(1/n^2)$) so that $\eta\lambda T=\Theta(1)$ [main:712, 1138].

## 5. Theorems, lemmas, propositions, corollaries

None. Desiderata: $\|h_0\|,\|z_0\|=\Theta(1)$, $\|f_0\|=\mathcal O(1)$ [main:1297]; $\|\Delta h_1\|,\|\Delta z_1\|,\|\Delta f_1\|=\Theta(1)$ (RMS norms) [main:1308].

## 6. Derivation logic / heuristics

- Three-layer linear net, RMS norms, first step, alignment exponents [main:1211, 1484-1492]; Adam update norm is $\Theta(n^{-c_l})$ [main:1660].
- LayerNorm: assumes $\Theta(1)$ entrywise output gradient, hence $c_{\rm LN}=0$ [main:2082-2084].
- Embedding and LayerNorm involve no sum over width, so lr $\Theta(1)$ [main:294].

## 7. Empirical claims

### 7.1 Fitting procedure

Runs within $1.35\times$ the per-width best loss [main:838]; cubic smoothing spline per width [main:839]; $\nu^*$ law fit linearly in $\nu$ with $\beta\ge0$ [main:846]; Huber $\delta=10^{-3}$, 200 random initializations [main:859]; exponents capped at 2.0 [main:860]. For near-constant $\nu^*$, a $\beta_{\min}$ scan replaces a degenerate $\beta\to0$ fit by the large-$\beta$ one [main:892-904]. $\beta,\kappa,\mathcal R$ come from the separate fits, not the joint fit [main:914].

### 7.2 Fitted values, fixed-step (figure, not claims: `figures/transfer-framework/scaling-laws/`, `transfer-curves/`)

No $\beta$ is stated in the TeX. 7 widths (128-2048); one $\lambda$ per row. $L^*(\infty)=\mathcal R(\infty)+2.204$ or $2.205$ except SP+LN (1.534).

| setting | $\lambda$ | $\alpha$ | $\beta$ | $\gamma$ | $\nu^*(\infty)$ | $B$ | $\kappa$ | $\mathcal E$ | $\mathcal R(\infty)$ |
|---|---|---|---|---|---|---|---|---|---|
| $\mu$P | .006 | .479 | 1.647 | .110 | -1.70 | -.330 | -2.705 | .0034 | .241 |
| SP | .001 | .550 | 2.000 | -.113 | -.24 | -.068 | -3.562 | .0110 | .442 |
| SP+Embd | .001 | .493 | 1.504 | .182 | .17 | .040 | -2.333 | .0005 | .268 |
| SP+Attn | .001 | .609 | .043 | .087 | -14.57 | 15.228 | .611 | .0098 | .578 |
| SP+LN | .001 | .413 | .428 | .291 | 1.13 | -7.515 | -.153 | .1967 | .000 |
| SP+Last | .001 | .692 | 1.400 | -.200 | -.87 | 1.191 | -2.308 | .0104 | .576 |
| $\mu$P-Embd | .006 | .680 | .003 | -.604 | 110.95 | -113.894 | .069 | .0261 | .588 |
| $\mu$P-Attn | .006 | .586 | .034 | .339 | -17.31 | 15.731 | .856 | .0128 | .403 |
| $\mu$P-LN | .001 | .509 | 1.645 | .181 | .11 | -.199 | -2.601 | .0008 | .332 |
| $\mu$P-Last | .006 | .436 | 2.000 | .137 | -1.78 | -.380 | -3.427 | .0111 | .147 |

### 7.3 Other claims

- SP's $\mathcal E$ is about $3\times$ $\mu$P's [main:527]; SP+Embd matches $\mu$P, $\mu$P-Embd degrades [main:561].
- $1/d$ added to SP or removed from $\mu$P gives $\kappa>0$; LN lr $\Theta(1)$ in SP worsens instability, $\Theta(1/n)$ in $\mu$P is negligible; last-layer init negligible [main:563-567].
- Switching embedding lr mid-run at $n=768$: early training matters most [main:590-598]; freezing the embedding hurts $\mu$P more than SP [main:602].
- CNN/CIFAR, Adam: first-layer lr $\Theta(1)$ removes SP's optimal-lr drift [main:1117-1121].
- Decay: at fixed step $\mathcal R(\infty)$ grows with $\lambda$ [main:672]; at fixed TPP $\kappa\to\approx0$ as $\lambda$ grows [main:708].
- Warmup of 1-5% destroys transfer; 20% used [main:1164-1170].

## 8. Reference code pointers

No code URL; built on nanoGPT [main:792].

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, normalized curvature prefactor.** With $\nu-\nu^*(\infty)=Bn^{-\beta}\tilde\nu$, `eq:full_model` gives $\tilde L=1+\frac{CB^2}{2A}n^{\kappa}(\tilde\nu-1)^2$; the paper prints $\frac{C}{2AB^2}$ [main:415]. The exponent is right.
2. **VERIFIED (figure), all four $\kappa$ quoted in the text differ from the figures.** $\mu$P -2.640 [main:348] vs -2.705; SP -3.505 [main:932] vs -3.562; SP+Attn .509 vs .611 and $\mu$P-Attn .881 vs .856 [main:938]. The figures agree with $\alpha-2\beta+\gamma$ of their own panels to .001.
3. **VERIFIED (figure), the "small correction" premise [main:364] fails for the small-$\beta$ fits.** At $n=128$, $|Bn^{-\beta}|\approx13.3$ ($\mu$P-Attn), 112 ($\mu$P-Embd, with $\eta^*(\infty)=2^{111}$), in $\log_2\eta$. Their $\beta,\kappa$ are not convergence rates.
4. **VERIFIED (figure), $\beta$ of SP and $\mu$P-Last is the cap 2.0** [main:860], so their $\kappa$ depends on the cap.
5. **VERIFIED, the LayerNorm premise is false under the paper's own $\mu$P scaling.** $\partial f/\partial z=n^{-a_v}V$ has entries $\Theta(n^{-(a_v+b_v)})=\Theta(1/n)$ [main:1420, 1929], not $\Theta(1)$ [main:2082]. Adam's $c_{\rm LN}=0$ survives (normalized update); SGD needs $c_{\rm LN}=-1$, against "for both SGD and Adam" [main:2084].
6. **VERIFIED, the attention change is not a width effect here.** $d=64$ at every width [main:796], so $1/d$ vs $1/\sqrt d$ is a constant factor 8.
7. **VERIFIED, $T\propto n^2$ is only asymptotic.** [main:1138, 1999] take parameters $\propto n^2$, but the embedding's $50304n$ exceeds the blocks' $\approx144n^2$ for $n\lesssim350$ and is still 13-15% of the total at $n=2048$ (with or without a separate output matrix).
8. **VERIFIED (figure), $\mathcal R(\infty)=0$ of SP+LN is a clamp of $-0.67$.** Every other row implies $L^*_{\rm best}\approx2.204$, above SP+LN's $L^*(\infty)=1.534$, contrary to the definition [main:369-371] and not "near zero" [main:486].
9. NITs: $B=B'/(\eta^*(\infty)\ln2)$ for $\nu=\log_2\eta$, not $B'/\eta^*(\infty)$ [main:363]; 8 widths stated [main:805], 7 in figure legends; SP+LN's $\mathcal E$ is $18\times$ SP's in the figures, "roughly $10\times$" [main:943].

### 9b. Discrepancies between this paper and our files

- Engine comparison (`TRANSFER_EMBEDDING_MUP`, `tests/test_mlp_width.py`): the $\mu$P rows [main:232-234] (init variance, AdamW lr, decay strength for embedding, hidden and last layer) are the engine's multiplier-free AdamW rules, including $\lambda_l\propto n$ on hidden and last layers (lr·wd width-free). Its LayerNorm lr and attention-scale rows are not recorded. The SP rows and SP+Embd are not parameterizations the engine derives; the fitted finite-width law is not a coefficient.

## Literal TeX excerpts

Verbatim TeX lines (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated; a row starting with `&` has its parameterization or implementation name in an earlier cell.

`main.tex`:

```tex
\caption{Comparison of Standard (SP) and Maximal Update Parameterization ($\mu$P) for AdamW. Weight decay is scaled with the learning rate so that its contribution to the weight update, $\eta \cdot \lambda \cdot \theta$, remains $\Theta(1)$ across widths. } % [main:214]
Parameterization & Layer & Multiplier $(n^{-a})$ & Variance $(n^{-2b})$ & LR $(n^{-c})$ & WD $(n^{-d})$ \\ % [main:221]
& Embedding & $1$ & $1$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:224]
& Hidden & $1$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:225]
& Last & $1$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:226]
& LayerNorm & $-$ & $-$ & $\nicefrac{1}{n}$ & $-$ \\ % [main:227]
& Attention scale & $\nicefrac{1}{\sqrt{d}}$ & $-$ & $-$ & $-$ \\ % [main:229]
& Embedding & $1$ & $1$ & $1$ & $1$ \\ % [main:232]
& Hidden & $1$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:233]
& Last & $1$ & $\nicefrac{1}{n^2}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:234]
& LayerNorm & $-$ & $-$ & $1$ & $-$ \\ % [main:235]
& Attention scale & $\nicefrac{1}{d}$ & $-$ & $-$ & $-$ \\ % [main:237]
$\mathbf{h}^{(l+1)} = n^{-a_l} {W}^{(l+1)}\phi(\mathbf{h}^{(l)}),$ % [main:252]
The exponent $b_l$ scales the initialization variance $W^{(l)} \sim \mathcal{N}(0, n^{-2b_l})$. % [main:255]
The exponent $c_l$ scales the layer-wise learning rate $\eta^{(l)} = \eta \cdot n^{-c_l}$, where $\eta$ is the global learning rate. % [main:257]
Finally, the exponent $d_l$ scales the weight decay strength $\lambda^l = \lambda \cdot n^{-d_l}$ such that the product $\eta^l \cdot \lambda^l$ is width-independent. % [main:259]
To this end, SP is defined with a weight initialization variance of $\Theta(\nicefrac{1}{\text{fan-in}})$, and a global learning rate $\eta_l = \eta \cdot n^{-1}$ for all layers. Note that we choose a convention where we peel off a $1/n$ factor in the learning rate, which differs from other conventions. % [main:281]
Weight decay strength $\lambda$ is scaled with learning rate so that its contribution to the weight update, $\eta \lambda {\theta}$, is $\Theta(1)$ in both parameterizations. % [main:285]
L^*(n) = L^*(\infty) + A n^{-\alpha}, % [main:325]
\eta^*(n) = \eta^*(\infty) + B' n^{-\beta}, % [main:331]
(c) Loss curves in the normalized coordinates (\Cref{equation:normalized_coordinates}), with $\kappa = -2.640$ indicating robust transfer. % [main:348]
= \nu^*(\infty) + \log\left( 1+ \frac{B' n^{-\beta}}{\eta^*(\infty)} \right) \approx \nu^*(\infty) + B n^{-\beta}, \nonumber % [main:360]
where $B = B' / \eta^*(\infty)$. % [main:363]
\mathcal{E} = \frac{1}{N_\nu N_n} \sum_{i,j}^{N_\nu, N_n}\left[L(\nu_i; n_j) - \hat{L}(\nu_i; n_j) \right]^2. % [main:399]
\tilde{L}(n) = 1 + \frac{C}{2A B^2} n^{\alpha - 2\beta + \gamma} \left(\tilde{\nu}(n) - 1 \right)^2. % [main:415]
\kappa = \alpha - 2\beta + \gamma \leq 0. % [main:422]
The embedding layer learning rate emerges as the most critical modification (\Cref{fig:transfer_curves_embd}): training SP with an $\Theta(1)$ embedding layer learning rate (SP+Embd) matches $\mu$P across metrics, while training $\mu$P with $\Theta(\nicefrac{1}{n})$ embedding layer learning rate ($\mu$P-Embd) degrades it. % [main:561]
We scale the embedding dimension (width) $n \in [128, 2048]$ by increasing the number of heads, while keeping the head dimension fixed at $d = 64$. % [main:796]
We train the models using AdamW ($\beta_1 = 0.9, \beta_2 = 0.95, \epsilon = 10^{-8}$) with a Warmup-Stable-Decay (WSD) schedule~\citep{hu2024minicpm} ($20\%$ warmup, $60\%$ stable, $20\%$ decay). % [main:798]
In the fixed-step setting, we train the models for $10,000$ steps with a batch size of $1024$ ($\approx 1$M tokens per step), corresponding to a total of approximately $10$B tokens. By comparison, in the compute-optimal setting (fixed token-per-parameter), we scale training tokens proportional to the number of parameters, with a ratio of $20$ tokens per parameter following~\cite{hoffmann2022an}. To ensure that small models are trained for a sufficient number of steps, we reduce the batch size to $256$ ($\approx 0.25$M tokens). % [main:802]
For each width, we retain runs with loss within $f = 1.35\times$ the per-width optimal loss $L^*(n)$ to focus the analysis on the landscape around the minimum. The threshold $f$ is chosen to avoid unstable and divergent runs while retaining as many data points as possible. % [main:838]
We fit all scaling laws using a Huber loss objective with $\delta = 10^{-3}$ to improve robustness to outliers and $200$ random initializations to avoid local minima in the non-convex scaling law fits. % [main:859]
We additionally cap all scaling exponents at $2.0$, which serves as a practical proxy for exponents running to infinity and prevents spuriously large values that can make comparisons across parameterization unreliable. % [main:860]
\paragraph{SP vs. $\mu$P.} As described in \Cref{section:mup_sp}, $\mu$P and SP are surprisingly similar across most metrics (\Cref{fig:transfer_curves_mup_appendix,fig:transfer_curves_sp}). Despite being more unstable (a $3\times$ larger loss predictability error), SP exhibits a large negative robustness exponent $\kappa = -3.505$. SP thus has the right ingredients for reliable transfer but is held back by training instability. % [main:932]
The effect of $\nicefrac{1}{d}$ attention scaling is more subtle. Training SP with $\nicefrac{1}{d}$ attention scaling (SP+Attn) does not improve stability (\Cref{fig:transfer_curves_sp_attn}): the loss predictability error $\mathcal{E}$ remains similar to SP, $\mathcal{R}(\infty)$ is slightly worse, and instabilities worsen at large widths. Most notably, $\kappa$ becomes positive ($\kappa = 0.509$), indicating that transfer becomes brittle. A similar degradation is observed when training $\mu$P with $\nicefrac{1}{\sqrt{d}}$ attention scaling ($\mu$P-Attn) (\Cref{fig:transfer_curves_mup_sp_attn}): $\mathcal{E}$ is similar to SP, the optimal learning rate decreases with width, and $\kappa = 0.881$, making transfer unreliable. % [main:938]
In the compute-optimal (fixed TPP) setting, the number of training steps scales as $T \propto n^2$, which violates $\mu$P's assumption of $\Theta(1)$ training steps compared to width. This makes the standard weight decay convention $\eta \cdot \lambda = \Theta(1)$ inadequate, as we observed in \Cref{section:wd_and_tpp} where transfer robustness $\kappa$ degrades with increasing weight decay. A natural scaling, motivated by \cite{bergsma2025power}, is to scale weight decay strength as $\lambda = \Theta(\nicefrac{1}{n^2})$ so that the scale of weight decay's cumulative contribution over $T = \Theta(n^2)$ steps $\eta \lambda T$ remains $\Theta(1)$ across widths. % [main:1138]
a_l \to a_l + \Delta_l, \qquad b_l \to b_l - \Delta_l, \qquad c_l \to c_l - 2\Delta_l, \nonumber % [main:1644]
The normalized update $m_l / (\sqrt{v_l} + \epsilon)$ has $\Theta_n(1)$ entries. This is a reasonable assumption as $m_l$ scales as $g_l$ and $v_l$ scales as $g_l^2$ entrywise, so $m_l/\sqrt{v_l}$ behaves like a sign-magnitude normalization independent of the gradient width scaling. % [main:1658]
\boxed{a_u + c_u = 0.} % [main:1674]
a_l \to a_l + \Delta_l, \qquad b_l \to b_l - \Delta_l, \qquad c_l \to c_l - \Delta_l, \nonumber % [main:1770]
\Delta \theta_l = -\eta_l\, \phi(g_l) - \eta_l \lambda_l\, \theta_l, % [main:1779]
\boxed{c_l + d_l = 0.} % [main:1783]
d_l \to d_l + \zeta \Delta_l, % [main:1790]
where $\zeta = 2$ for SGD and $\zeta = 1$ for Adam. % [main:1792]
$a_u + b_u = 0$ \\[0.3em] % [main:1816]
$a_w + b_w = 1/2$ \\[0.3em] % [main:1817]
$a_v + b_v \geq 1/2$ % [main:1818]
$r_{u,1} = 2a_u + c_u + a_v + b_v = 0$ \\[0.6em] % [main:1825]
\rho_{w,1} - 2a_w - c_w - a_v - b_v \\ % [main:1827]
\omega_{w,1} - \tfrac{1}{2} \\ % [main:1828]
\sigma_{w,1} - 2a_w - c_w - a_v - b_v % [main:1829]
\rho_{v,1} - 2a_v - c_v \\ % [main:1832]
\omega_{v,1} - a_v - b_v \\ % [main:1833]
\sigma_{v,1} - 2a_v - c_v % [main:1834]
$r_{u,1} = a_u + c_u = 0$ \\[0.6em] % [main:1839]
\rho_{w,1} - a_w - c_w \\ % [main:1841]
\omega_{w,1} - \tfrac{1}{2} \\ % [main:1842]
\sigma_{w,1} - a_w - c_w % [main:1843]
\rho_{v,1} - a_v - c_v \\ % [main:1846]
\omega_{v,1} - a_v - b_v \\ % [main:1847]
\sigma_{v,1} - a_v - c_v % [main:1848]
\rho_{w,1} = \rho_{v,1} = \sigma_{w,1} = \sigma_{v,1} = \omega_{v,1} = 1. % [main:1884]
& 2a_w + c_w + a_v + b_v = 1 \\ % [main:1918]
& a_w + c_w = 1 \\ % [main:1923]
& a_v + b_v = 1 \\ % [main:1929]
& 2a_v + c_v = 1 \\ % [main:1930]
& a_v + b_v = 1 \\ % [main:1934]
& a_v + c_v = 1 \\ % [main:1935]
& & Mult. & Var. & LR & WD & Mult. & Var. & LR & WD \\ % [main:2016]
& & $(n^{-a})$ & $(n^{-2b})$ & $(n^{-c})$ & $(n^{-d})$ & $(n^{-a})$ & $(n^{-2b})$ & $(n^{-c})$ & $(n^{-d})$ \\ % [main:2017]
\multirow{3}{*}{\shortstack{No multipliers \\ \citep{hayou2025optimalembeddinglearningrate}}} % [main:2019]
& First & $1$ & $1$ & $n$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ & $1$ \\ % [main:2020]
& Middle & $1$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:2021]
& Last & $1$ & $\nicefrac{1}{n^2}$ & $\nicefrac{1}{n}$ & $n$ & $1$ & $\nicefrac{1}{n^2}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:2022]
\multirow{3}{*}{No LR scaling} % [main:2024]
& First & $\sqrt{n}$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ & $1$ & $1$ & $1$ \\ % [main:2025]
& Middle & $1$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $\nicefrac{1}{n}$ & $n$ & $1$ & $1$ \\ % [main:2026]
& Last & $\nicefrac{1}{\sqrt{n}}$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ \\ % [main:2027]
\multirow{3}{*}{\shortstack{Canonical \\ \citep{yang21feature}}} % [main:2029]
& First & $\sqrt{n}$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $\sqrt{n}$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{\sqrt{n}}$ & $\sqrt{n}$ \\ % [main:2030]
& Middle & $1$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:2031]
& Last & $\nicefrac{1}{\sqrt{n}}$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $\nicefrac{1}{\sqrt{n}}$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{\sqrt{n}}$ & $\sqrt{n}$ \\ % [main:2032]
\multirow{3}{*}{\shortstack{CompleteP \\ \citep{dey2025dontlazycompletepenables}}} % [main:2034]
& First & $1$ & $1$ & $n$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ & $1$ \\ % [main:2035]
& Middle & $1$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:2036]
& Last & $\nicefrac{1}{n}$ & $1$ & $n$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ \\ % [main:2037]
During training, $Q$ and $K$ should develop correlations between them. Under the full alignment assumption (analogous to \Cref{assumption:mup_full_alignment}), $\| Q K^\top\| = \Theta_d(d)$, giving $\alpha = 1$, which is the $\mu$P prescription~\cite{yang21feature}. % [main:2062]
The LayerNorm parameters are deterministically initialized as $\gamma_i = 1, \beta_i = 0$, which gives $\|\mathrm{LN}(\mathbf{x})\|_0 = \Theta_n(1)$ at initialization. There is no forward-pass multiplier $a_{\mathrm{LN}}$, and weight decay is typically not applied to LayerNorm parameters, so only the learning rate exponent $c_{\mathrm{LN}}$ remains to be determined. % [main:2075]
where $\nabla_{\mathrm{LN}} \ell^\mu := \nabla_{\mathrm{LN}(\mathbf{x}^\mu)} \ell(f(\mathbf{x}^\mu), \mathbf{y}^\mu)$ denotes the gradient of the per-example loss with respect to the LayerNorm output. Assuming $\|\nabla_{\mathrm{LN}} \ell^\mu\|, \|\hat{\mathbf{x}}^\mu\| = \Theta_n(1)$ entrywise, we get $\|g_{\boldsymbol{\gamma}}\|, \|g_{\boldsymbol{\beta}}\| = \Theta_n(1)$. % [main:2082]
Since the gradients are $\Theta_n(1)$, for both SGD and Adam, the parameter updates at the first step satisfy $\|\Delta \boldsymbol{\gamma}_1\| = \|\Delta \boldsymbol{\beta}_1\| = \Theta_n(n^{-c_{\mathrm{LN}}})$. The resulting output update $\Delta \mathrm{LN}_1(\mathbf{x}) = \hat{\mathbf{x}} \odot \Delta \boldsymbol{\gamma}_1 + \Delta \boldsymbol{\beta}_1$ inherits this scaling. Requiring $\|\Delta \mathrm{LN}_1(\mathbf{x})\| = \Theta_n(1)$ yields $c_{\mathrm{LN}} = 0.$ % [main:2084]
$a_v + b_u \geq 1/2$ % [main:2120]
$r_{u,1} = a_u + c_u + a_v = 0$ \\[0.6em] % [main:2127]
$r_{u,1} = a_u + c_u = 0$ \\[0.6em] % [main:2141]
& 2a_w + c_w + a_v + b_u = 1 % [main:2195]
& a_w + c_w = 1 % [main:2203]
& a_v + b_u = 1 \\ % [main:2212]
& 2a_v + c_u = 1 % [main:2213]
& a_v + b_u = 1 \\ % [main:2220]
& a_v + c_u = 1 % [main:2221]
In this case, a naive SP implementation with $\nicefrac{1}{\text{fan-in}}$ initialization and a global learning rate of $\nicefrac{1}{n}$ would not only train the embedding layer slowly, but also have $\Theta(\sqrt{n})$ logits at initialization. % [main:2232]
First ($U$) & $1$ & $1$ & $1$ & $1$ \\ % [main:2242]
Middle ($W$) & $1$ & $\nicefrac{1}{n}$ & $\nicefrac{1}{n}$ & $n$ \\ % [main:2243]
Last ($U^\top$) & $\nicefrac{1}{n}$ & $1$ & $1$ & $1$ \\ % [main:2244]
```
