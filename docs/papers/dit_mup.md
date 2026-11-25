# Scaling Diffusion Transformers Efficiently via $\mu$P
arXiv 2505.15270v3 · Chenyu Zheng, Xinyu Zhang, Rongzhen Wang, Wei Huang, Zhi Tian, Weilin Huang, Jun Zhu, Chongxuan Li · source: references/papers/dit_mup/arxiv_seed.tex (main file: `00README.json` lists `arxiv_seed.tex` with `"usage":"toplevel"`; it `\input`s `math_commonds.tex`, which only defines notation [L:74]; v3 dated Oct. 31, 2025 [L:127]; accepted at NeurIPS 2025 [L:131])

Anchor convention: `[L:N]` = `[tex: arxiv_seed.tex:N]`, relative to `references/papers/dit_mup/`. Lines starting with `%` in the TeX are commented out and are not part of the paper; they are not transcribed. Paper labels are given as `label`. Notation macros (`math_commonds.tex`): `\vx`=$\boldsymbol x$, `\vW`=$\boldsymbol W$ etc. (bold vectors and matrices), `\cN`=$\mathcal N$, `\R`=$\mathbb R$, `\V`=$\mathbb V$, `\E`=$\mathbb E$ [`math_commonds.tex:34,92,95-129,142-144`]; `\hl{x}`=purple text, `\ll{x}`=gray text, used in tables [L:181-182]; `\nexor`$=\textsc{Ne}\otimes\textsc{or}\top$ [L:79].

## 1. Scope and setting

- Architectures: diffusion Transformers U-ViT, DiT, PixArt-$\alpha$ and MMDiT (adaLN blocks, adaLN-single with gate-shift-scale table, cross-attention, joint attention with QK-norm, long skip connections) [L:252-258, L:695-911].
- Optimizer: Adam/AdamW, with the Adam $\epsilon$ assumed zero in the theory ("which is very small in practice (e.g. $10^{-8}$)" [L:586]).
- Scaling axes: width $n$ by increasing the number of attention heads with the head dimension fixed [L:269-271]. Batch size and training steps are validated empirically as axes along which the optimal base hyperparameters stay the same, but no rule scales with them [L:274-279, L:305-307]. Depth is not discussed.
- Theory: a representability theorem (forward pass of each diffusion Transformer is a $\textsc{Ne}\otimes\textsc{or}\top$ program), after which the standard $\mu$P table of Tensor Programs applies unchanged (Table 1). The $\mu$P table itself is taken from the Tensor Programs series, not derived here.
- Empirical: HP transfer across width, batch size and steps on ImageNet DiT; DiT-XL-2-$\mu$P 2.9x faster convergence; PixArt-$\alpha$ 0.04B to 0.61B; MMDiT 0.18B to 18B.

## 2. Notation and definitions

- $abc$-parameterization [L:212, L:596]: $n$ network width; each weight $\boldsymbol W=\phi_Wn^{-a_W}\widetilde{\boldsymbol W}$, trainable $\widetilde W_{ij}\sim\mathcal N(0,\sigma_W^2n^{-2b_W})$, learning rate $\eta_Wn^{-c_W}$. Width-independent $\phi_W,\sigma_W,\eta_W$ are the **base HPs** [L:212].
- Weight types [L:655]: input weights $d_\mathrm{in}=\Theta(1)$, $d_\mathrm{out}=\Theta(n)$; hidden weights $d_\mathrm{in}=\Theta(n)$, $d_\mathrm{out}=\Theta(n)$; output weights $d_\mathrm{in}=\Theta(n)$, $d_\mathrm{out}=\Theta(1)$; scalar weights $d_\mathrm{in}=\Theta(1)$, $d_\mathrm{out}=\Theta(1)$; $n,d_\mathrm{in},d_\mathrm{out}$ = model width, fan-in, fan-out.
- Practical implementation [L:271]: replace the width $n$ by the width ratio $n/n_\mathrm{base}$ (fixed base width $n_\mathrm{base}$) where $\mu$P and SP differ. Example: hidden matrix with base HPs $\phi_W,\sigma_W^2,\eta$: $\boldsymbol W=\phi_W\widetilde{\boldsymbol W}$, $\widetilde{\boldsymbol W}\sim\mathcal N(0,\sigma_W^2/n)$ "as in SP", learning rate $\eta n_\mathrm{base}/n$ "rather than $\eta/n$". Output weights initialised to zero ($\sigma_\mathrm{out}^2=0$) following Yang et al. [L:271].
- $\textsc{Ne}\otimes\textsc{or}\top$ Program [L:599-620]: built inductively from initial matrices/vectors/scalars with three operators, $n$ the width $\to\infty$:
  - `Avg`: for an existing vector $\boldsymbol x\in\mathbb R^n$ append the scalar $\frac1n\sum_{\alpha=1}^nx_\alpha\in\mathbb R$ [L:604-607].
  - `MatMul`: for an existing matrix $\boldsymbol W\in\mathbb R^{n\times n}$ and vector $\boldsymbol x\in\mathbb R^n$ append $\boldsymbol W\boldsymbol x\in\mathbb R^n$ or $\boldsymbol W^\top\boldsymbol x\in\mathbb R^n$ [L:609-612].
  - `OuterNonlin`: for integers $k,l\ge0$, aggregate $k$ existing vectors and $l$ existing scalars to $\boldsymbol X\in\mathbb R^{n\times k}$, $\boldsymbol c\in\mathbb R^l$; with integer $r\ge0$ and pseudo-Lipschitz $\psi:\mathbb R^{k(r+1)+l}\to\mathbb R$ append the vector $\boldsymbol y\in\mathbb R^n$, $y_\alpha=\frac1{n^r}\sum_{\beta_1,\dots,\beta_r=1}^n\psi(\boldsymbol X_{\alpha:};\boldsymbol X_{\beta_1:};\dots;\boldsymbol X_{\beta_r:};\boldsymbol c^\top)$; $r+1$ is the *order* of $\psi$ [L:614-618].
- Elementary notation for the proofs [L:676-678]: lightface scalars, lowercase bold vectors, uppercase bold matrices; $\boldsymbol A_{k:},\boldsymbol A_{:k},A_{ij}$ row, column, entry; $[n]=\{1,\dots,n\}$.
- $\mu$Transfer terminology [L:210-213, L:279-283]: proxy model (width $n_\mathrm{proxy}$, batch $B_\mathrm{proxy}$, steps $T_\mathrm{proxy}$), target model (width $n_\mathrm{target}$, $B_\mathrm{target}$, $T_\mathrm{target}$), both parameterized by $\mu$P with the same $n_\mathrm{base}$. "Base HP transferability" = the models at different widths (or batch sizes, steps) share approximately the same optimal base HPs [L:279].
- Tuning-cost ratio (eq. `eqn: cost ratio`) [L:371-375]: $\texttt{ratio}=\dfrac{RS_\mathrm{proxy}E_\mathrm{proxy}}{S_\mathrm{target}E_\mathrm{target}}=\dfrac{RS_\mathrm{proxy}B_\mathrm{proxy}T_\mathrm{proxy}}{S_\mathrm{target}B_\mathrm{target}T_\mathrm{target}}$; $R$ number of HP search trials, $S$ number of parameters, $E$ epochs, $B$ batch size, $T$ iterations.

## 3. Assumptions

- **Assumption** (`ass`) [L:688-692]: "constant dimensions (fixed during scaling the width of neural networks) are 1, which includes data dimension, label dimension, patch size, frequency embedding size of time embedding, dimension of attention head, and so on. We also assume the width of different layers is the same $n$ and do not consider bias parameters here." Used by all proofs; the paper states the technique extends to finite fixed dimensions $\ge1$ and non-uniform widths (Section 2.9 of Tensor Programs IVb) [L:693].
- Adam $\epsilon=0$ in the theory [L:586].
- The $\mu$P table applies only to architectures whose forward pass is expressible as a $\textsc{Ne}\otimes\textsc{or}\top$ program [L:250].
- Head dimension fixed and number of heads scaled; attention logit scaling $\boldsymbol q^\top\boldsymbol k/\sqrt d$ kept (the $1/d$ modification used by Yang et al. to scale head dimension is not used) [L:269-271 incl. footnote].
- Experiments: constant learning rate, no schedule, no weight decay for DiT [L:298]; MMDiT with a warm-up then constant schedule [L:447].

## 4. Rules / parameterization tables

### 4.1 Table 1 (`tab: standard mup`), main text [L:178-198]

Caption [L:185]: "$\mu$P for (diffusion) Transformers with Adam/AdamW optimizer. We use purple text to highlight the differences between $\mu$P and standard parameterization (SP) in practice (e.g., Kaiming initialization), and gray text to indicate the SP settings. Formal definitions of the weight type are provided in Appendix `app: TP background`." Entries are purple for $\mu$P; the SP value is in parentheses (gray) where it differs.

| | Input weights | Hidden weights | Output weights |
|---|---|---|---|
| $a_W$ [L:192] | $0$ | $0$ | $1$ (SP: $0$) |
| $b_W$ [L:193] | $0$ | $1/2$ | $0$ (SP: $1/2$) |
| $c_W$ [L:194] | $0$ | $1$ (SP: $0$) | $0$ |

### 4.2 Table `tab: standard mup app` (appendix) [L:630-649]

Same caption plus "We do not contain the scalar weights in the main text because they do not exist in DiT" [L:637]. Columns: Input | Hidden | Output | Scalar weights.

| | Input weights | Hidden weights | Output weights | Scalar weights |
|---|---|---|---|---|
| $a_W$ [L:643] | $0$ | $0$ | $1$ (SP: $0$) | $0$ |
| $b_W$ [L:644] | $0$ | $1/2$ | $0$ (SP: $1/2$) | $0$ |
| $c_W$ [L:645] | $0$ | $1$ (SP: $0$) | $0$ | $0$ |

The appendix states [L:655] that this table is the $\mu$P of any architecture representable by a $\textsc{Ne}\otimes\textsc{or}\top$ program (Lemma below).

### 4.3 Other hyperparameters (Appendix `app: mup of other HPs`) [L:662-671]

"We mainly focus on the HPs that occur in the main text":
- Gradient clip: the clip value should be held constant with respect to width.
- Warm-up iteration: held constant with respect to width.
- Weights of different losses (e.g. REPA loss, noise schedule): held constant with respect to width.
- Weight decay: "For coupled weight decay (e.g., Adam), the weight decay value can not be transferred. For decoupled weight decay (e.g., AdamW), the weight decay value should be held constant with respect to width."

### 4.4 Implementation recipe [L:271]

Hidden weight at width $n$ with base HPs $(\phi_W,\sigma_W^2,\eta)$: $\phi_W$ multiplier, init $\mathcal N(0,\sigma_W^2/n)$, learning rate $\eta\,n_\mathrm{base}/n$. Output weights: zero initialization ($\sigma_\mathrm{out}^2=0$) [L:271]; the output multiplier is $\phi_\mathrm{out}$ with $a_W=1$ (Table 1). (Our reading, not stated in the paper: under $n\to n/n_\mathrm{base}$ this is a width factor $n_\mathrm{base}/n$.) Fixed base widths used: $n_\mathrm{base}=288$ (4 heads, head dim 72) for DiT and PixArt-$\alpha$ [L:296, L:364]; $n_\mathrm{base}=1920$ for MMDiT [L:449].

### 4.5 Batch size, duration, depth, momentum, $\epsilon$

None in the source (no scaling rule for batch size or steps; they are shown empirically not to move the optimal base learning rate when above a minimum; $\epsilon=0$ in the theory).

## 5. Theorems, lemmas, propositions, corollaries

- **Theorem 1** (`thm: mup of dit`, "$\mu$P of diffusion Transformers, proof in Appendix `app: proof`") [L:252-255, restated L:683-685]: "The forward passes of mainstream diffusion Transformers (U-ViT, DiT, Pixart-$\alpha$, and MMDiT) can be represented within the $\textsc{Ne}\otimes\textsc{or}\top$ Program. Therefore, their $\mu$P matches the standard $\mu$P presented in Table 1 [Table `tab: standard mup app` in the appendix version]."
  Proof idea [L:256, L:695-911]: by Lemma (below) it suffices to write each forward pass with `Avg`, `MatMul`, `OuterNonlin` (and scalar functions via Lemma `lemma:transform_scalars`). Modules already shown representable in Tensor Programs I (Yang 2019: MLP Program 1, CNN with pooling Program 7, layer norm Program 9, multi-head attention Program 10, cited) are reused. Only the new modules are written out: for DiT the embedders (patch embedding as a one-layer CNN `OuterNonlin`, fixed positional embedding added by `OuterNonlin`, timestep frequency embedding via scalar-to-scalar lemma plus a two-layer MLP, label embedding), the sum $\boldsymbol c=\boldsymbol t^\mathrm{embed}+\boldsymbol y^\mathrm{embed}$, adaLN (SiLU then six `MatMul`s giving $\boldsymbol\theta,\boldsymbol\beta,\boldsymbol\gamma$ for attention and MLP), layer norm via `Avg`, `OuterNonlin`, `Avg`, `OuterNonlin`, modulation $\gamma x^\mathrm{norm}+\beta$ and gating $x+\theta x^\mathrm{attn}$ by `OuterNonlin`, attention (keys, queries, values by `MatMul`; $\psi=k_\alpha q_\alpha v_\alpha$ with head dimension 1), MLP with GeLU, final adaLN layer and linear projection [L:701-829]. PixArt-$\alpha$: adaLN-single (timestep embedding MLP outputs shared gate/shift/scale through six `MatMul`s), the gate-shift-scale table (added by $\psi(a,b)=a+b$), and cross-attention [L:837-872]. U-ViT: only new operator is the long skip connection (concatenation plus linear projection written as $\widetilde h^m=W^mh^m$, $\widetilde h^s=W^sh^s$, sum by `OuterNonlin`) [L:880-886]. MMDiT: joint attention with QK-norm, written with `MatMul` for $\boldsymbol k,\boldsymbol q,\boldsymbol v$, `OuterNonlin` $\psi_1(a,b)=ab/|a|$ for QK-norm and $\psi_2(a,b,c,d,e)=abc+ade$ for the joint mixing, `MatMul` for output projections [L:893-910].
- **Lemma** (scalars-to-scalars transformation is representable by the $\textsc{Ne}\otimes\textsc{or}\top$ Program; Lemma 2.6.2 in Littwin and Yang 2023 = TP4b, cited) [L:624-627]: "If $\psi:\mathbb R^l\to\mathbb R$ is a pseudo-Lipschitz function and $\boldsymbol c$ are the collected scalars in a $\textsc{Ne}\otimes\textsc{or}\top$ program, then $\psi(\boldsymbol c)\in\mathbb R$ can be introduced as a new scalar in the program."
- **Lemma** ($\mu$P of representable architecture; "Definition 2.9.12 in" TP4b, cited) [L:657-660]: "If the forward pass of an architecture can be represented by a $\textsc{Ne}\otimes\textsc{or}\top$ program, its $\mu$P formulation follows the scaling rules in Table `tab: standard mup app` (equivalent to Table 1 in the main text)." Background statement [L:653]: for architectures expressible as such a program and trained by adaptive optimizers (Adam, AdamW), Littwin and Yang prove "the existence of a unique, optimal scaling rule - Maximal Update Parametrization ($\mu$P) - under which features in each layer evolve independently of width and at maximal strength. Otherwise, feature evolution in some layers will either explode or vanish in the infinite-width limit".
- No other theorem, proposition or corollary.

## 6. Derivation logic / heuristics

1. Standard $\mu$P (Table 1) is taken from Tensor Programs [L:210-213, L:653-655]; the paper's contribution is checking representability (Theorem 1) and then applying "existing practical methodologies" [L:258].
2. Why heads rather than head dimension [L:269]: citing Bordelon et al. 2024, when the head dimension tends to infinity "multi-head self-attention can collapse to single-head self-attention", scaling the number of heads preserves expressivity; empirically large-scale models favor increasing the number of heads. Hence head dimension fixed.
3. HP transfer verification procedures are Algorithms `alg: HP across width`, `alg: HP across batch size`, `alg: HP across steps` and the $\mu$Transfer algorithm `alg: mutransfer` (Algorithm 1 of Yang et al. 2022) [L:920-995]; see Section 8.
4. Observation motivating the later MMDiT choices: under $\mu$P the optimum in DiT/PixArt is near the maximum stable learning rate, "aligns with empirical findings ... for standard neural networks trained for multiple epochs" (larger learning rates add gradient noise toward flatter minima) [L:307]; in single-epoch MMDiT pretraining the optimum is not near the maximum stable value [L:488]. Gradient clipping: "$\mu$P favors a larger clipping value, as aggressive clipping can undermine the maximal update property" [L:488].

## 7. Empirical claims

### 7.1 DiT-$\mu$P on ImageNet (Section 4) [L:285-346; App. E.2 L:1035-1325]
- Setup [L:292-300]: ImageNet 1.28M images, $256\times256$; architecture = DiT-XL-2 except width; head dimension 72, number of heads varied; $n_\mathrm{base}=288$ (4 heads); AdamW with constant learning rate, no schedule, no weight decay (as in the original DiT); original DiT-XL-2 lr $10^{-4}$, batch 256; metrics FID, sFID, Inception Score, precision, recall on 50K samples without classifier-free guidance. Sweeps: base learning rate $\{2^{-13},2^{-12},2^{-11},2^{-10},2^{-9}\}$ across widths (144, 288, 576; i.e. 2, 4, 8 heads), batch sizes (128, 256, 512) and steps (100K, 150K, 200K); defaults width 288, batch 256, 200K steps [L:305, L:327]. Computational cost: 104 A100-80GB hours for the width-288, batch-256, 200K-step run; about 224 A100-80GB days to reproduce DiT-XL-2-$\mu$P pretraining [L:1324-1325].
- Claim [L:307]: "the optimal base learning rate $2^{-10}$ generally transfers across scaling dimensions when some minimum width (e.g. 144), batch size (e.g., 256), and training steps (e.g., 150K) are satisfied". Best base learning rate by FID-50K from Tables `tab: dit lr transfer width/bs/step` [L:1047-1139]:

| Axis | value | best $\log_2\mathrm{lr}$ (FID-50K) | other entries |
|---|---|---|---|
| width | 144 | $-10$ (88.89) | $-9$ NaN; $-11$: 91.88; $-12$: 93.61; $-13$: 102.99 |
| width | 288 | $-10$ (61.65) | $-9$ NaN; $-11$: 63.85; $-12$: 65.99; $-13$: 79.17 |
| width | 576 | $-10$ (43.73) | $-9$ NaN; $-11$: 45.00; $-12$: 50.30; $-13$: 66.20 |
| batch | 128 | $-11$ (73.47) | $-10$: 74.54; $-12$: 76.98; $-13$: 88.79; $-9$ NaN |
| batch | 256 | $-10$ (61.65) | (same as width 288) |
| batch | 512 | $-10$ (53.72) | $-9$: 53.90; $-11$: 54.36; $-12$: 57.60; $-13$: 72.09 |
| steps | 100K | $-9$ (74.40) | $-10$: 75.35; $-11$: 78.57; $-12$: 84.74; $-13$: 102.79 |
| steps | 150K | $-10$ (67.48) | $-9$: 70.44; $-11$: 69.61; $-12$: 72.72; $-13$: 88.05 |
| steps | 200K | $-10$ (61.65) | $-9$ NaN |

  (FID-50K only; the tables also report sFID, IS, precision, recall.)
- Base output multiplier sweep $\phi_\mathrm{out}$, $\log_2\phi_\mathrm{out}\in\{-6,-4,-2,0,2,4,6\}$ across widths, batch sizes, steps (Figure `figures: DiT mup out`, Tables `tab: dit out transfer width/bs/step` [L:1141-1278]); claim: "approximately transferable". Best FID-50K by setting: width 144: $\log_2\phi_\mathrm{out}=4$ (88.68; $0$: 88.89); width 288: $4$ (59.85; $0$: 61.65; $6$ NaN); width 576: $2$ (41.93; $-2$: 42.75; $0$: 43.73); batch 128: $4$ (73.19); batch 512: $0$ (53.72; $6$ NaN); steps 100K: $-2$ (72.09); 150K: $4$ (67.32; $0$: 67.48); 200K: $4$ (59.85). $\log_2\phi_\mathrm{out}=-6$ is much worse everywhere (e.g. width 288: 134.82).
- Scaling performance [L:335-346, L:1282-1320]: DiT-XL-2-$\mu$P (width 1152, batch 256, base lr $2^{-10}$ transferred, FID evaluated every 400K steps, without cfg) reaches the original DiT's 7M-step FID (9.62, reported in the DiT paper) at 2.4M steps: "2.9x faster convergence" (and slightly better). FID-50K by iteration (original DiT-XL-2 reproduced by the authors vs DiT-XL-2-$\mu$P): 0.1M 48.17 vs 44.15; 0.4M 20.38 vs 18.63; 0.8M 14.73 vs 12.91; 1.2M 12.78 vs 11.25; 1.6M 11.79 vs 10.16; 2M 10.97 vs 9.72; 2.4M 10.75 vs 9.44; original at 7M: 9.62 (value from the DiT paper, marked `*` in the TeX).

### 7.2 PixArt-$\alpha$-$\mu$P on SA-1B (Section 5.1) [L:353-436, L:1330-1402]
- Setup [L:360-368]: SAM/SA-1B 11M images with SAM-LLaVA captions, $256\times256$; target = PixArt-$\alpha$ 0.61B; proxy = 0.04B (16 heads $\to$ 4 heads, head dim 72, $n_\mathrm{base}=$ proxy width 288); target trained 30 epochs at batch $176\times32$ (about 59K steps), proxy 5 epochs at batch $176\times8$ (about 39K steps); only the base learning rate searched, over $\{2^{-13},\dots,2^{-9}\}$ (five proxy trials); metrics FID-30K and CLIP score on MJHQ-30K and MS-COCO-30K, GenEval (533 prompts); cfg 4.5.
- Base lr search (Table `tab: pixart search` [L:389-406]; training loss / GenEval / FID-30K MS-COCO / FID-30K MJHQ): $2^{-9}$ NaN; $2^{-10}$: 0.1493 / 0.083 / 47.46 / 47.71; $2^{-11}$: 0.1494 / 0.078 / 49.24 / 46.31; $2^{-12}$: 0.1504 / 0.030 / 66.77 / 63.36; $2^{-13}$: 0.1536 / 0.051 / 60.28 / 60.93. "Overall, the base learning rate of $2^{-10}$ yields the best performance. Interestingly, this optimal learning rate matches that of DiT-$\mu$P" [L:381].
- Comparison (Table `tab: pixart pretraining full` [L:1371-1402]; GenEval / MJHQ FID-30K / MJHQ CLIP / COCO FID-30K / COCO CLIP): epoch 6: PixArt-$\alpha$ 0.14 / 43.19 / 25.16 / 42.25 / 27.02 vs $\mu$P 0.17 / 34.24 / 25.99 / 32.62 / 28.16; epoch 10: 0.19 / 38.36 / 25.78 / 34.58 / 28.12 vs 0.20 / 33.35 / 26.25 / 29.68 / 28.87; epoch 16: 0.22 / 36.19 / 26.21 / 33.71 / 28.35 vs 0.23 / 32.28 / 26.67 / 28.03 / 29.45; epoch 20: 0.20 / 35.68 / 26.54 / 30.13 / 28.81 vs 0.23 / 33.42 / 26.83 / 29.05 / 29.53; epoch 26: 0.18 / 38.39 / 26.44 / 34.98 / 29.17 vs 0.28 / 32.34 / 27.17 / 27.59 / 29.83; epoch 30: 0.15 / 42.71 / 26.25 / 37.61 / 28.91 vs 0.26 / 29.96 / 27.13 / 25.84 / 29.58. Claims [L:383-385]: $\mu$P consistently outperforms; baseline degrades after 20 epochs (overfitting) while $\mu$P keeps improving; "we strongly recommend practitioners align the evaluation of proxy models and that of the target model" with respect to cfg.
- Cost: $\texttt{ratio}=\frac{5\times0.04B\times5}{0.61B\times30}\approx5.5\%$ [L:375, L:1337].

### 7.3 MMDiT-$\mu$P to 18B (Section 5.2) [L:438-538, L:1405-1474]
- Setup [L:445-456]: internal dataset of 820M image-text pairs, $256\times256$; baseline MMDiT-18B width 5120, depth 16, flow-matching loss plus REPA loss, AdamW, batch 4096, 200K iterations, constant schedule with warm-up; proxy MMDiT-$\mu$P 0.18B (1% of target), width 512 (fewer attention heads), $n_\mathrm{base}=1920$; proxy trained 30K steps at batch 4096; 80 random-search trials over four base HPs sampled uniformly: base lr in $[2.5\times10^{-5},2.5\times10^{-3}]$, gradient clipping in $[0.01,100]$, REPA loss weight in $[0.1,1]$, warm-up iterations in $[1,20\mathrm{K}]$; selection by training loss envelope.
- Result of the search [L:488]: base lr $2.5\times10^{-4}$ (envelope near it "stable and close to optimal"; unlike DiT/PixArt "not close to the maximum stable value"); gradient clip 1 ("deviates from the common practice of using a small value (e.g., 0.1)"); REPA weight about 0.5; warm-up has a negligible effect, default 1K used. Human-expert HPs [L:1410]: lr $2\times10^{-4}$, gradient clip 0.1, REPA weight 0.5, warm-up 1K; cost "roughly 5 times the cost of full pretraining" [L:447, L:1410].
- Proxy duration check (Table `tab: long search` [L:1416-1428]): 100K-step proxy runs, training loss by base lr: $10^{-4}$: 0.185028; $2\times10^{-4}$: 0.184505; $2.5\times10^{-4}$: 0.184423 (best); $4\times10^{-4}$: 0.184436; $8\times10^{-4}$: 0.185562.
- Tuning cost [L:1434-1436]: $\frac{80\times0.18B\times30K+5\times0.18B\times100K}{18B\times200K}=14.5\%$ of one pretraining run; $14.5\%/5\approx3\%$ of the human tuning cost.
- Results: GenEval (Table `tab: mmdit geneval details` [L:493-508]): Overall MMDiT-18B 0.8154 vs $\mu$P 0.8218; Single 99.38 vs 99.38; Two 93.69 vs 94.44; Counting 81.88 vs 79.69; Colors 88.03 vs 88.83; Position 57.5 vs 62.25; Color Attribution 68.75 vs 68.5. Human evaluation (Table `tab: eval of MMDiT` [L:523-535]): 150 prompts, on average five binary alignment checks, 10 experts, three images per prompt, 22,500 tests; alignment accuracy 0.703 (baseline) vs 0.715 ($\mu$P). Training loss: $\mu$P consistently lower than baseline after 15K steps (Figs. `fig: MMDiT mup curve`, `fig: mmdit loss full`).

### 7.4 Discussion claims [L:540-544]
"a proxy model width of 256-512 and a proxy dataset size of 1/10-1/6 of the full pretraining data are sufficient for stable HP transfer in diffusion Transformers" (not tested for optimality: stated limitation); future: linear transformers, MoE, Muon, WSD schedule.

## 8. Reference code pointers

- Project page / code: https://github.com/ML-GSAI/Scaling-Diffusion-Transformers-muP [L:130]. `microsoft/mup` (MIT) listed among assets [L:1029]; DiT, PixArt-alpha, ADM `guided-diffusion` evaluation code, GenEval, MJHQ-30K, SA-1B, MS-COCO, ImageNet listed in the license table [L:1011-1033]; FID etc. via the ADM codebase [L:1040].
- Algorithms [L:920-995] (all paper pseudocode; "$\mu$P$(\lambda,n_\mathrm{base},n)$" = actual HP at width $n$):
  - Algorithm `alg: HP across width` [L:920-937]: input widths $\{n_i\}_{i=1}^P$, base HPs $\{\lambda_j\}_{j=1}^R$, other fixed base HPs $\boldsymbol\theta$, batch size $B$, iterations $T$, $n_\mathrm{base}$; for each $(i,j)$: $\lambda_{ij}\leftarrow\mu\mathrm{P}(\lambda_j,n_\mathrm{base},n_i)$, $\boldsymbol\theta_i\leftarrow\mu\mathrm{P}(\boldsymbol\theta,n_\mathrm{base},n_i)$, train the $n_i$-width model with $B,T,\lambda_{ij},\boldsymbol\theta_i$, evaluate score $s_{ij}$; $\lambda_i^*=\arg\max_{\lambda_j}\{s_{ij}\}_{j=1}^R$; return whether the $\lambda_i^*$ are approximately the same.
  - Algorithm `alg: HP across batch size` [L:940-957] and `alg: HP across steps` [L:959-976]: identical with the model width fixed at $n$ and $\{B_i\}$ resp. $\{T_i\}$ varied.
  - Algorithm `alg: mutransfer` ($\mu$Transfer, Algorithm 1 of Yang et al.) [L:979-995]: for $j=1..R$: $\boldsymbol\theta_{\mathrm{proxy},j}\leftarrow\mu\mathrm{P}(\boldsymbol\theta_j,n_\mathrm{base},n_\mathrm{proxy})$; train the proxy with $B_\mathrm{proxy},T_\mathrm{proxy}$; score $s_j$; $\boldsymbol\theta^*=\arg\max_{\boldsymbol\theta_j}s_j$; $\boldsymbol\theta_\mathrm{target}\leftarrow\mu\mathrm{P}(\boldsymbol\theta^*,n_\mathrm{base},n_\mathrm{target})$; train the target with $B_\mathrm{target},T_\mathrm{target}$; return the trained target.
- Figure `fig: dit mup` (`figs/implementation.pdf`) shows the DiT-$\mu$P implementation with $abc$ values by weight type [L:227]; a PDF figure, not in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **Scope note, abstract overstates (not an internal contradiction).** [L:307] says the optimal base learning rate $2^{-10}$ transfers once batch size $\ge256$ and steps $\ge150$K; Table `tab: dit lr transfer bs` [L:1089-1090] has batch 128 best at $2^{-11}$ (FID 73.47 vs 74.54), and Table `tab: dit lr transfer step` [L:1119-1120] has 100K steps best at $2^{-9}$ (74.40 vs 75.35). The tables match the stated minimums exactly (width 144, batch 256, steps 150K; at batch 512 the $2^{-9}$ and $2^{-10}$ FIDs are 53.90 vs 53.72). Only the abstract and Section 1 say "robust HP transferability" across widths, batch sizes and steps without the minimums [L:124, L:171]. At 200K steps (the default) $2^{-9}$ diverges (NaN [L:1131]) while at 100K it is the best [L:1119].
2. **VERIFIED, arithmetic and ratios.** $\frac{5\times0.04\times5}{0.61\times30}=0.0546$ (5.5%) [L:1337]; $\frac{80\times0.18\times30+5\times0.18\times100}{18\times200}=\frac{522}{3600}=0.145$ [L:1434]; $14.5\%/5=2.9\%\approx3\%$ [L:1436]; $7\mathrm{M}/2.4\mathrm{M}=2.92$ [L:345]. All consistent. The DiT comparison of "2.9x" compares the $\mu$P run at 2.4M steps (FID 9.44) to the *reported* 7M-step baseline FID 9.62 [L:1315-1316], while the authors' own reproduced baseline at 2.4M steps has FID 10.75 [L:1314]; the speedup is relative to the paper's reported number, not to their reproduction at 7M (not run).
3. **AMBIGUITY, "rigorous proof" scope (proof under a simplifying assumption; extension argued by citation).** The abstract and Section 1 say they "rigorously prove that $\mu$P of mainstream diffusion Transformers ... aligns with that of the vanilla Transformer" [L:124, L:169]. What is proved is representability under the Assumption `ass` [L:688-692] (all constant dimensions equal 1, same width in all layers, no biases). In the programs, attention is written with head dimension 1 and no softmax ($\psi=k_\alpha q_\alpha v_\alpha$ [L:774]), delegated to Program 10 of Tensor Programs I, while experiments use head dimension 72 or larger. The paper states this extends to finite fixed dimensions [L:693]; the step from these schematic programs to the real softmax-attention and QK-norm modules is argued by citation, not shown.
4. **Derived note (ours, not a paper error): $n_\mathrm{base}$ vs proxy width for MMDiT.** For DiT and PixArt-$\alpha$ the base width equals the proxy width (288) [L:296, L:364]; for MMDiT the proxy has width 512 but $n_\mathrm{base}=1920$ [L:449], so the proxy runs with multiplier $n_\mathrm{base}/n=3.75$ on hidden learning rates. Under the paper's implementation rule (hidden learning rate $\eta\,n_\mathrm{base}/n$ [L:271]) the base HPs for MMDiT are therefore defined at width 1920, and the reported base lr $2.5\times10^{-4}$ [L:488] is the hidden-weight learning rate at width 1920, not the learning rate of the proxy runs (that would be $2.5\times10^{-4}\times1920/512$ for hidden weights) nor the target's ($\times1920/5120$). The paper does not state the resulting actual learning rates.
5. **VERIFIED, notation.** The base HP is $\sigma_W$ in [L:212, L:596] but $\sigma_W^2$ in the implementation paragraph [L:271] ("base HPs $\phi_W,\sigma_W^2,\eta$"). Cosmetic.

### 9b. Discrepancies between this paper and our files

No note in `docs/research/` is about this paper (searched for "DiT", "diffusion", "MMDiT", "PixArt", "adaLN", "U-ViT", "2505.15270"; the only hits are `complete_mue.md:125` and `complete_mue.md:135`, which describe Complete-$\mu$E's own diffusion proxy, and `complete_d_p.md:139`, which is the SDE sense of "diffusion"). `tests/references.py` has no entry for this paper but records the same width table from Tensor Programs V in a different gauge:

- `tests/references.py:20-25` `TP5_TABLE3` (all multipliers 1): init std input $1$, hidden $n^{-1/2}$, output $n^{-1}$; Adam lr input $1$, hidden $n^{-1}$, output $n^{-1}$ (bias like input). This paper's Table 1 [L:190-195] is the same rule written with an output multiplier $a_W=1$: converting the output row $(a,b,c)=(1,0,0)$ with the Adam symmetry $(a,b,c)\to(a+\theta,b-\theta,c-\theta)$ at $\theta=-1$ (stated in `docs/research/mup_tp4.md:43-45`: for Adam-type updates the compensating learning-rate shift is $c_l\to c_l-\theta$) gives $(0,1,1)$, i.e. init std $n^{-1}$ and Adam lr $n^{-1}$, as in `TP5_TABLE3`. Hidden $(0,1/2,1)$: init std $n^{-1/2}$, lr $n^{-1}$, input $(0,0,0)$: both match. No mismatch.
- This paper's $\epsilon=0$ assumption [L:586] means no $\epsilon$ rule, so the $\epsilon$ columns in `tests/references.py` (Complete(d)P, `tests/references.py:30-33`) have no counterpart here.
- Not recorded in our files: the paper's rules that gradient clip, warm-up iterations and loss weights are width-constant [L:667-669] and that coupled weight decay does not transfer while decoupled weight decay is held constant [L:670]. For comparison, the present repository's weight-decay notes (`docs/research/preconditioned_transfer.md:91-98`) find independent WD $\propto1/\mathrm{width}$ empirically for matrix-preconditioned optimizers; this paper's statement is a direct $\mu$P rule for AdamW, with no experiment on weight decay (the DiT runs use none [L:298]).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`dit_mup/arxiv_seed.tex`:

```tex
Given scaling the number of heads, we implement the $\mu$P of diffusion Transformers following the standard procedure in~\cite{DBLP:journals/corr/yang-TP5}.\footnote{To scaling head dimension, \citet{DBLP:journals/corr/yang-TP5} additionally change the calculation of attention logit from $\vq^\top\vk/\sqrt{d}$ to $\vq^\top\vk/{d}$, where query $\vq$ and key $\vk$ have dimension $d$. We do not use this modification~\cite{DBLP:conf/nips/BordelonCP24-transformer}.} Specifically, we replace the vanilla width $n$ in the $abc$-parameterization (see Section~\ref{sec: Preliminary}) with the width ratio $n / n_{\mathrm{base}}$ when standard parameterization (SP) and $\mu$P differ in Table~\ref{tab: standard mup}, where $n_{\mathrm{base}}$ is a fixed base width. This implementation remains consistent with Table~\ref{tab: standard mup} since $n_{\mathrm{base}}$ is a constant. For example, for a hidden weight matrix $\vW$ with width $n$ and base HPs $\phi_W,\sigma^2_W,\eta$ (maybe searched from proxy model), we set $\vW = \phi_W \widetilde{\vW}$ with initial $\widetilde{\vW} \sim \cN(0, \sigma^2_W/n)$, as in SP. In contrast, its learning rate is $\eta n_{\mathrm{base}} / n$ rather than $\eta / n$, where $\mu$P differs from SP. Finally, we also follow the suggestion from~\cite{DBLP:journals/corr/yang-TP5} to initialize the output weights by zero (i.e., $\sigma^2_{\mathrm{out}} = 0$). % [L:271]
We assume that constant dimensions (fixed during scaling the width of neural networks) are 1, which includes data dimension, label dimension, patch size, frequency embedding size of time embedding, dimension of attention head, and so on. % [L:690]
```
