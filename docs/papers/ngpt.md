# nGPT: Normalized Transformer with Representation Learning on the Hypersphere
arXiv 2410.01131v2 · Ilya Loshchilov, Cheng-Ping Hsieh, Simeng Sun, Boris Ginsburg (NVIDIA) · source: references/papers/ngpt/iclr2025_conference.tex (the only top-level `\documentclass` file; it `\input`s `math_commands.tex` [tex:7], `ablation_init.tex`, `ablation_scalar.tex`, `ablation_norm.tex` [tex:685-687] and `analysis.tex` [tex:698])

Anchor convention: `[tex:N]` = `iclr2025_conference.tex:N`; `[init:N]`, `[scalar:N]`, `[norm:N]`, `[analysis:N]` = `ablation_init.tex`, `ablation_scalar.tex`, `ablation_norm.tex`, `analysis.tex`. All relative to `references/papers/ngpt/`. Text wrapped in `\newtext{...}` is review-period additions (macro `\newtext{#1}` = `#1`, [tex:49]); it is transcribed like normal text.

## 1. Scope and setting

- Architecture: decoder-only transformer ("the extension to encoder-decoder and cross-attention is straightforward") [tex:102]; all RMSNorm/LayerNorm layers removed [tex:292]; all embedding-dimension vectors of all matrices and the hidden state kept at unit L2 norm [tex:57]. Attention with RoPE and SwiGLU MLP; $d_k=d_\text{model}/n_\text{heads}$, $d_\text{MLP}=4d_\text{model}$ [tex:536-538].
- Optimizer: plain Adam (AdamW with weight decay 0); the paper does not otherwise change the optimizer; "after each training step" the matrices are renormalized [tex:293, tex:555].
- Scaling axes: the paper studies only two model sizes (0.5B: 24 layers, $d_\text{model}=1024$; 1B: 36 layers, $d_\text{model}=1280$) and three context lengths (1k, 4k, 8k) and token budgets [tex:533-534, tex:326]. There is no width/depth/batch/duration hyperparameter-transfer theory.
- Proved vs empirical: no theorems. The design is motivated by a geometric/variable-metric-optimiser interpretation and a few heuristic variance arguments; everything else is empirical (OpenWebText).

## 2. Notation and definitions

Macros (`math_commands.tex`): `\vX` = $\bm X$ (bold vector), e.g. `\vh`$=\bm h$, `\vq`, `\vk`, `\vs`, `\vz`, `\vu`; `\mW`$=\bm W$, `\mE`$=\bm E$, `\mB`$=\bm B$, `\mM`$=\bm M$ (bold matrices) [math_commands.tex:216-241, 282-303]. `\newtext{#1}`=`#1`.

- $\bm h\in\mathbb R^{d_\text{model}}$ hidden state; $\bm h_\text{A}$, $\bm h_\text{M}$ outputs of attention and MLP blocks.
- $\mE_\text{input},\mE_\text{output}\in\mathbb R^{V\times d_\text{model}}$ input and output embedding matrices (not tied unless stated) [tex:114].
- Baseline attention matrices $\mW_q,\mW_k,\mW_v\in\mathbb R^{d_\text{model}\times d_k}$, $\mW_o$ (stated as $\in\mathbb R^{n_\text{heads}\times d_k\times d_\text{model}}$) [tex:213, tex:223]; MLP $\mW_u,\mW_\nu\in\mathbb R^{d_\text{model}\times d_\text{MLP}}$, $\mW_{o\text{MLP}}\in\mathbb R^{d_\text{MLP}\times d_\text{model}}$ [tex:255, tex:259].
- $\text{Norm}(\bm x)=\bm x/\|\bm x\|_2$ "normalizes any vector $\bm x$ to have unit norm, and, unlike RMSNorm or LayerNorm, does not introduce any element-wise scaling factors" [tex:199]. RMSNorm in the baseline normalises to norm $\sqrt{d_\text{model}}$ then scales each dimension by a learnable vector, typically initialised to 1 [tex:158].
- Eigen learning rates $\bm\alpha_\text{A},\bm\alpha_\text{M}\in\mathbb R_{\ge0}^{d_\text{model}}$: "diagonal of $\mB$ times the learning rate $\alpha$" [tex:185-186, tex:199].
- Scaling factors (learnable): $\bm s_{qk}\in\mathbb R^{d_k}$ per head [tex:243], $\bm s_u,\bm s_\nu\in\mathbb R^{d_\text{MLP}}$ [tex:267], $\bm s_z\in\mathbb R^V$ [tex:145]. Appendix text also writes $\bm s_v$ for $\bm s_\nu$ [tex:678, tex:693].
- Adam-effective-LR reparametrisation [tex:285]: for any trainable scaling vector $\bm s_a$ two scalars $\bm s_{a,init}$ and $\bm s_{a,scale}$ are used. "When initializing $\bm s_a$ as a trainable parameter, its initial value is set to $\bm s_{a,scale}$. However, during the forward pass we restore its actual value by multiplying $s_{a,init}/s_{a,scale}$." This "allows us to control the effective learning rate for $\bm s_a$ by adjusting $\bm s_{a,scale}$, while keeping the global learning rate unchanged." Example: $\bm s_{a,init}=1$, $\bm s_{a,scale}=1/\sqrt{d_\text{model}}$ "ensures that this parameter is updated with the same effective learning rate as other normalized parameters in the network."
- SLERP [tex:166] (Eq. `eq:slerp`):
  $$\text{SLERP}(\bm a,\bm b;\alpha)=\frac{\sin((1-\alpha)\theta)}{\sin\theta}\bm a+\frac{\sin(\alpha\theta)}{\sin\theta}\bm b,\quad\theta=\arccos(\bm a\cdot\bm b),\ \alpha\in[0,1].$$
  LERP [tex:170] (Eq. `eq:lerp`): $\text{LERP}(\bm a,\bm b;w)=(1-\alpha)\bm a+\alpha\bm b$ (the paper writes the argument as $w$ but uses $\alpha$ in the formula).
- Adam [tex:276-279]: $\bm m\leftarrow\beta_1\bm m+(1-\beta_1)\bm g$, $\bm v\leftarrow\beta_2\bm v+(1-\beta_2)\bm g^2$, $\bm\theta\leftarrow\bm\theta-\alpha\bm m/(\sqrt{\bm v}+\epsilon)$, with $\beta_1<\beta_2$; here $\alpha$ is the scheduled learning rate (same letter as the eigen learning rates).

## 3. Assumptions

None stated as formal assumptions. Informal ones used:
- Random-vector statistics for normalised vectors: the dot product of two (random) unit vectors in $\mathbb R^{d_k}$ has variance $1/d_k$ [tex:245]; elements of $\bm\nu$ are dot products of $d_\text{model}$-dimensional unit vectors, bounded in $[-1,1]$, with "expected absolute value (when they are random)" given as $\frac{2}{\pi}\frac1{\sqrt{d_\text{model}}}\approx\frac{0.7979}{\sqrt{d_\text{model}}}$ [tex:434]; each normalised vector has per-element variance $1/d_\text{model}$ [tex:434].
- Adam: $m/\sqrt v\approx\pm1$ so that $\alpha$ is the effective per-step magnitude [tex:281, quoting the Adam paper].
- SLERP can be approximated by LERP ("Our experiments suggest") [tex:168].
- The $\bm h^\top\bm h_\text{M}$ (Riemannian correction) term is negligible ("Our experimental results suggest") [tex:508].

## 4. Rules / parameterization tables

### Table 1 (`table_summary`): Transformer vs. Normalized Transformer [tex:70-97]

| Transformer | Normalized Transformer |
|---|---|
| $\bm h_\text{A}\leftarrow\text{ATTN}(\text{RMSNorm}(\bm h))$ | $\bm h_\text{A}\leftarrow\text{Norm}(\text{ATTN}(\bm h))$ |
| $\bm h\leftarrow\bm h+\bm h_\text{A}$ | $\bm h\leftarrow\text{Norm}(\bm h+\bm\alpha_\text{A}(\bm h_\text{A}-\bm h))$ |
| $\bm h_\text{M}\leftarrow\text{MLP}(\text{RMSNorm}(\bm h))$ | $\bm h_\text{M}\leftarrow\text{Norm}(\text{MLP}(\bm h))$ |
| $\bm h\leftarrow\bm h+\bm h_\text{M}$ | $\bm h\leftarrow\text{Norm}(\bm h+\bm\alpha_\text{M}(\bm h_\text{M}-\bm h))$ |
| Final: $\bm h\leftarrow\text{RMSNorm}(\bm h)$ | (empty) |
| "All parameters of matrices and embeddings are unconstrained." | "After each batch pass, all matrices and embeddings are normalized along their embedding dimension. The hidden state updates are controlled by learnable vectors of eigen learning rates $\bm\alpha_\text{A}$ and $\bm\alpha_\text{M}$." |

The product $\bm\alpha(\cdot)$ is element-wise (per embedding dimension) [tex:185, tex:386].

### Summary of modifications (recipe) [tex:289-299] ("Summary of modifications", `section_summary`)

1. Remove all normalization layers such as RMSNorm or LayerNorm [tex:292].
2. After each training step (and, optionally, during the forward pass), normalize $\mE_\text{input},\mE_\text{output},\mW_q,\mW_k,\mW_v,\mW_o,\mW_u,\mW_\nu,\mW_{o\text{MLP}}$ along their embedding dimension [tex:293].
3. Replace the baseline updates (Eq. `eq:ATTN`, `eq:MLP`) by Eq. `eq:ATTNnew2`, `eq:MLPnew2` [tex:195-198]:
   $$\bm h\leftarrow\text{Norm}(\bm h+\bm\alpha_\text{A}(\bm h_\text{A}-\bm h)),\qquad\bm h\leftarrow\text{Norm}(\bm h+\bm\alpha_\text{M}(\bm h_\text{M}-\bm h)),$$
   with $\bm\alpha_\text{A}$ (and also $\bm\alpha_\text{M}$) treated with $\bm\alpha_{\text{A},init}=0.05$ ("in order of $1/n_{layers}$") and $\bm\alpha_{\text{A},scale}=1/\sqrt{d_\text{model}}$ [tex:294].
4. Change the softmax scaling factor in attention from $1/\sqrt{d_k}$ to $\sqrt{d_k}$. Implement the rescaling and normalisation (normalisation here is optional) of $\bm q$ and $\bm k$ as in Eq. `eq:qkscaling1`, `eq:qkscaling2` [tex:240-241]:
   $$\bm q\leftarrow\text{Norm}(\bm q)\,\bm s_{qk},\qquad\bm k\leftarrow\text{Norm}(\bm k)\,\bm s_{qk},$$
   with $\bm s_{qk}$ treated with $\bm s_{qk,init}=1$, $\bm s_{qk,scale}=1/\sqrt{d_\text{model}}$ [tex:295].
5. MLP rescaling Eq. `eq:mlpscaling1`, `eq:mlpscaling2` [tex:269-270]:
   $$\bm u\leftarrow\bm u\,\bm s_u,\qquad\bm\nu\leftarrow\bm\nu\,\bm s_\nu\sqrt{d_\text{model}},$$
   with $\bm s_u$ (and also $\bm s_\nu$) treated with $\bm s_{u,init}=1$ and $\bm s_{u,scale}=1$ [tex:296]. SwiGLU $=\bm u\cdot\text{SiLU}(\bm\nu)$ [tex:257]. "The output of the MLP block is invariant to rescaling of $\bm u$ by a scalar" [tex:272].
6. Logit rescaling Eq. `eq:sscalingnew` [tex:147]: $\bm z\leftarrow\bm z\,\bm s_z$ with $\bm s_{z,init}=1$, $\bm s_{z,scale}=1/\sqrt{d_\text{model}}$ [tex:297]. Unscaled logits $\bm z=\mE_\text{output}\bm h$ are cosines in $[-1,1]$ [tex:129, tex:144].
7. "Remove weight decay and learning rate warmup." [tex:298]

### Other parameter / hyperparameter statements

- Normalisation axis: $\mW_q,\mW_k,\mW_v,\mW_o$ "along their embedding dimension" so dot products with $\bm h$ are cosine similarities in $[-1,1]$ [tex:236]; $\mW_u,\mW_\nu$ "along the embedding dimension" [tex:266]; embedding matrices normalised after each step [tex:117].
- Attention softmax scale: baseline $1/\sqrt{d_k}$ accounts for the variance of unnormalised dot products; for normalised $\bm q,\bm k$ the variance is $1/d_k$, so the scaling should be $\sqrt{d_k}$; "If the softmax scaling factor is set to 1, this is equivalent to initializing the scaling factors $\bm s_{qk}$ at $d_k^{1/4}$" [tex:245].
- Eigen-LR positivity: main text constrains $\bm\alpha\ge0$ ($|\bm\alpha|$ used in the forward pass); unconstrained gives the same results (sign flips of $\bm\alpha_i$ and row $i$ of $\mW_o$ cancel) [tex:439-441].
- Initialisation: all matrix parameters $\sim\mathcal N(0,\sigma^2)$ with $\sigma=0.02$ for GPT and $1/\sqrt{d_\text{model}}$ for nGPT; "The standard deviation for the output matrices was scaled by a factor of $\sqrt{2\times n_\text{layer}}$, as suggested by Radford et al. 2019"; "The initialization of matrix parameters is not important for nGPT because they are normalized afterwards." RoPE base 10000. [tex:566]. Direction of the $\sqrt{2n_\text{layer}}$ factor (multiply or divide) is not stated.
- Optimiser table (Table `table_optimization_params`) [tex:548-564]:

| Optimization parameter | GPT | nGPT |
|---|---|---|
| Optimizer | AdamW | Adam (AdamW with weight decay 0.0) |
| Weight decay | 0.1 | 0.0 |
| Warmup steps | 2000 | 0 |
| LR schedule | Cosine annealing | Cosine annealing |
| Initial LR | problem-specific | problem-specific |
| Final LR | 0 | 0 |

- Model table (Table `table_model_params`) [tex:525-544]:

| Model parameter | 0.5B | 1.0B |
|---|---|---|
| Layers $n_\text{layers}$ | 24 | 36 |
| $d_\text{model}$ | 1024 | 1280 |
| Heads | 16 | 20 |
| $d_k$ | $d_\text{model}/n_\text{heads}$ | $d_\text{model}/n_\text{heads}$ |
| $d_\text{MLP}$ | $4d_\text{model}$ | $4d_\text{model}$ |
| Params GPT | 468.2M | 1025.7M |
| Params nGPT | 468.4M | 1026.1M |

- Riemannian variant (not used in experiments) [tex:493-503]: with $\bm g=\bm h-\bm h_\text{A}$ treated as a Euclidean gradient, tangent projection (Eq. `eq:gproj`)
  $$\bm g_\text{proj}\leftarrow\bm h(\bm h^\top\bm h_\text{A})-\bm h_\text{A},$$
  equal to $\bm g$ when $\bm h^\top\bm h_\text{A}=1$ and varying between $\bm h-\bm h_\text{A}$ (aligned) and $-\bm h_\text{A}$ (orthogonal), giving (Eq. `eq:ATTNnew3`, `eq:MLPnew3`)
  $$\bm h\leftarrow\text{Norm}(\bm h-\mB_\text{A}(\bm h(\bm h^\top\bm h_\text{A})-\bm h_\text{A})),\qquad\bm h\leftarrow\text{Norm}(\bm h-\mB_\text{M}(\bm h(\bm h^\top\bm h_\text{M})-\bm h_\text{M})).$$
- No LR, width, depth, batch or duration scaling rule is given. "The initial learning rate is the only hyperparameter we tune for both GPT and nGPT" [tex:573]; "the optimal learning rates for GPT and nGPT tend to be similar for the same values of the validation loss. Longer runs ... typically requires lower initial learning rates" [tex:573]. The numeric LR sweep is only in Fig. `figure_lrs` (image `figlrs.eps`, not in the TeX).

## 5. Theorems, lemmas, propositions, corollaries

None in the source. The paper contains no numbered theorem, lemma, proposition or corollary environment (grep for `\begin{theorem` etc. finds none).

## 6. Derivation logic / heuristics

1. Embeddings/logits: similarity of unconstrained embeddings is inaccurate, so embeddings are normalised after each step; logits become cosines in $[-1,1]$ which limit the softmax temperature, so a learnable per-vocabulary scale $\bm s_z$ is added (in line with Hoffer et al. 2018) [tex:116-117, tex:144-145].
2. Residual update as geodesic/variable-metric step [tex:164-199]: SLERP between $\bm a=\bm h$ and the block's suggestion $\bm b$; approximated by LERP $\bm a\leftarrow\bm a+\alpha(\bm b-\bm a)$ (Eq. `eq:geberalupdate`); with $\bm g=\bm a-\bm b$ and a matrix $\mB$ (quasi-Newton: inverse-Hessian approximation) the step is $\bm a\leftarrow\bm a-\alpha\mB\bm g$; diagonal non-negative $\mB$ makes $\alpha\mB$ a vector $\bm\alpha$ ("eigen learning rates"). Norm is the retraction of Riemannian optimisation [tex:199].
3. Attention: normalising $\mW_{q,k,v,o}$ bounds each element of $\bm q,\bm k$ but their norms can still vary and RoPE distorts them, so $\bm q,\bm k$ are also normalised and rescaled by $\bm s_{qk}$ [tex:236-243]; softmax scale $\sqrt{d_k}$ restores unit variance of the dot product [tex:245].
4. MLP: normalised $\mW_u,\mW_\nu$ make $\bm u,\bm\nu$ cosine similarities; elements of $\bm\nu$ would be $O(1/\sqrt{d_\text{model}})$ so SiLU would sit in its linear regime ($\text{SiLU}(x)\approx x/2$ for small $x$); multiplying by $\sqrt{d_\text{model}}$ restores unit variance "suitable for the sigmoid part of SiLU" [tex:434]. SiLU has minimum $\approx-0.278$ at $x\approx-1.278$ [tex:434].
5. Adam effective LR [tex:281-285]: since Adam's step is about $\alpha$ regardless of gradient scale, a parameter of size $\theta_i=0.01$ doubles in 10 steps at LR 0.001 while $\theta_i=1.0$ takes 1000 steps; hence the $s_{init}/s_{scale}$ reparametrisation controls the effective LR per scaling vector.
6. $\bm\alpha_{init}=0.05$ is "in order of $1/n_{layers}$" [tex:294].
7. Weight decay: "The normalization renders weight decay unnecessary" [tex:65].
8. ReZero comparison [tex:446-463]: ReZero $\bm h\leftarrow\bm h+\alpha\bm h_\text{T}$ (scale invariant to a joint rescaling of $\alpha$ and the output projection); nGPT's update $\bm h\leftarrow\text{Norm}(\bm h+\bm\alpha_\text{T}(\text{Norm}(\bm h_\text{T})-\bm h))$ (Eq. `eq:ourupdate`) is invariant to rescaling of the output projection and so $\bm\alpha$ measures the block's contribution. NormFormer comparison [tex:466-474].

## 7. Empirical claims

Setup [tex:303, tex:517-566, tex:676]: OpenWebText, LLaMA-2 tokenizer (32k), 64 A100 GPUs, "Global batch size is 512", matrices stored in bfloat16, Megatron-LM-based internal library; a re-implementation on nanoGPT is public. No seeds or error bars are mentioned. Only the initial LR is tuned (same 0.5B/1k-context sweeps first, then reduced).

- **Acceleration** [tex:314, tex:326]: 1B model, 4k context: after 20k iterations nGPT reaches the validation loss GPT reaches after 200k iterations ("approximately 400 billion tokens"), a 10x speedup. Training the 0.5B and 1B models is approximately 4x, 10x, 20x faster (in tokens) at 1k, 4k, 8k context. Downstream-task figures show the same pattern; some saturation for the longest nGPT runs [tex:329]. Time per step is higher by 80% (4k) and 60% (8k) [tex:314, tex:513].
- **Embedding/condition-number inspection** [tex:380-383]: nGPT embeddings have fixed norm (by design), GPT's vary; GPT attention matrices have much higher condition numbers and degenerate to low rank; post-training renormalisation of GPT matrices lowers but does not close the gap.
- **Eigen learning rates** [tex:386]: the network learns modest steps (20%-30%); average $\bm\alpha_\text{A}$ decreases from 0.25 (0.5B, 24 layers) to 0.20 (1B, 36 layers); $\bm\alpha_\text{M}$ from 0.37 to 0.32. For $\alpha_{\text{A},i}=0.2$ the update is $h_i\leftarrow(1-0.2)h_i+0.2h_{\text{A},i}$ [tex:386].
- **Scaling factors** [tex:388, tex:697]: $\bm s_u$, $\bm s_\nu$, $\bm s_{qk}$ stable across layers; $\bm s_z$ characterised by its mean (temperature), higher for longer context, larger model, more tokens. $\bm s_{qk}$ stable under all conditions with high density near 0 (attention sparsity).
- **Ablations** [tex:676, tex:678-683], all 0.5B, 1k context, LR $1\times10^{-3}$, 100k iterations ($\sim$52B tokens); baseline: average accuracy 54.44%, validation loss 2.252.
  - Table `ablation-init` [init:1-28] ($d_\text{model}=1024$; first row of each section is the default; the validation-loss column is relative to baseline for non-baseline rows; Mean($\bm s$) is the mean learned value):

| factor | $s_{init}$ | $s_{scale}$ | Mean($\bm s$) | Avg. Acc (%) | Valid. loss |
|---|---|---|---|---|---|
| $\bm s_{qk}$ | 1 | $1/\sqrt{d_\text{model}}$ | 1.51 | 54.44 | 2.252 |
| $\bm s_{qk}$ | 0.33 | $1/\sqrt{d_\text{model}}$ | 1.36 | 54.67 | -0.33% |
| $\bm s_{qk}$ | 0.05 | $1/\sqrt{d_\text{model}}$ | 1.01 | 53.69 | -0.09% |
| $\bm s_{qk}$ | 1 | 1 | 1.38 | 54.19 | -0.09% |
| $\bm s_{qk}$ | 0.33 | 1 | 1.11 | 54.89 | -0.08% |
| $\bm s_{qk}$ | 0.05 | 1 | 0.29 | 52.41 | +1.94% |
| $\bm s_u$ & $\bm s_v$ | 1 | 1 | 1.24 & 1.12 | 54.44 | 2.252 |
| $\bm s_u$ & $\bm s_v$ | $1/\sqrt{d_\text{model}}$ | 1 | 0.03 & 0.03 | 53.51 | +0.92% |
| $\bm s_u$ & $\bm s_v$ | 1 | $1/\sqrt{d_\text{model}}$ | 2.75 & 11.2 | 53.90 | +0.05% |
| $\bm s_u$ & $\bm s_v$ | $1/\sqrt{d_\text{model}}$ | $1/\sqrt{d_\text{model}}$ | 0.40 & 0.25 | 54.39 | +0.48% |
| $\bm s_z$ | 1 | $1/\sqrt{d_\text{model}}$ | 60.8 | 54.44 | 2.252 |
| $\bm s_z$ | $\sqrt{d_\text{model}}$ | $1/\sqrt{d_\text{model}}$ | 106.1 | 52.60 | +1.06% |
| $\bm s_z$ | 1 | 1 | 23.6 | 52.71 | +3.12% |
| $\bm s_z$ | $\sqrt{d_\text{model}}$ | 1 | 63.6 | 51.84 | +1.66% |

  (Cell colours in the TeX, green/red for better/worse than baseline, are not reproduced.)
  - Table `ablation-scalar` [scalar:1-25] (mean values across layers; "vector" = learned per-element vector, "scalar" = single learned scalar, "value" = fixed):

| $\bm s_{qk}$ | $\bm s_u$ & $\bm s_v$ | $\bm s_z$ | $\alpha_A$ & $\alpha_M$ | Avg. Acc (%) | Valid. loss |
|---|---|---|---|---|---|
| vector = 1.47 | vector = 1.12 & 1.24 | vector = 60.80 | vector = 0.22 & 0.33 | 54.44 | 2.252 |
| scalar = 1.49 | vector = 1.13 & 1.23 | vector = 62.11 | vector = 0.22 & 0.33 | 54.05 | +0.22% |
| vector = 1.46 | scalar = 1.46 | vector = 60.70 | vector = 0.22 & 0.33 | 54.23 | +0.07% |
| vector = 1.47 | vector = 1.12 & 1.24 | scalar = 95.65 | vector = 0.22 & 0.33 | 53.69 | +0.20% |
| vector = 1.40 | vector = 1.13 & 1.13 | vector = 60.90 | scalar = 0.30 & 0.36 | 54.86 | +0.22% |
| scalar = 1.51 | scalar = 1.47 | vector = 61.18 | vector = 0.22 & 0.32 | 54.52 | +0.17% |
| scalar = 1.52 | scalar = 1.68 | scalar = 96.65 | vector = 0.22 & 0.30 | 52.59 | +0.30% |
| scalar = 1.49 | scalar = 1.17 | scalar = 88.64 | scalar = 0.30 & 0.37 | 53.61 | +0.62% |
| value = 1.00 | vector = 1.12 & 1.15 | vector = 60.69 | vector = 0.24 & 0.35 | 54.17 | +0.11% |
| vector = 1.45 | value = 1.00 | vector = 61.53 | vector = 0.23 & 0.35 | 55.51 | +0.05% |
| value = 1.00 | value = 1.00 | vector = 61.26 | vector = 0.24 & 0.36 | 53.63 | +0.20% |
| value = 1.00 | value = 1.00 | scalar = 96.15 | vector = 0.22 & 0.35 | 53.37 | +0.40% |

  Text claim [tex:681]: "most changes result in only negligible degradation ($\le0.3\%$) in validation loss"; fixing $\bm s_{qk}$, $\bm s_u$, $\bm s_v$ still gives comparable results. Main text: "fixed (non-learnable) values for $\bm s_{qk},\bm s_u,\bm s_\nu$ and a single global learnable value for $\bm s_z$ leads to only a slight degradation" [tex:392].
  - Table `ablation-norm` [norm:1-24]: training time per step / avg acc / val loss: Baseline nGPT 0.657 s / 54.44 / 2.252; (1) remove QK-norm 0.576 s / 54.71 / +0.12%; (2) replace LERP with SLERP 0.726 s / 54.80 / -0.08%. Text: removing QK-norm saves 12% time per step, SLERP costs 10% more [tex:683]. The commented-out rows of this table (e.g. removing the transformation-input norm: 54.23, +0.09%) are not part of the compiled table [norm:15-20].
- **Length extrapolation** [tex:652-669]: nGPT keeps stable PG19 perplexity (1K to 32K) beyond training length without RoPE changes; nGPT without QK-norm extrapolates worse though in-distribution loss/accuracy are the same; remaining gap to GPT attributed partly to low-rank attention matrices of GPT (weight decay induces low rank, Kobayashi et al. 2024).
- **Initial LR selection** [tex:573-576]: first on 0.5B/1k, then fewer runs. 1B nGPT with 8k context became LR-sensitive; "smoothness of the hyperparameter curves can be restored ... by increasing $\bm\alpha_{\text{A,init}}$ and $\bm\alpha_{\text{M,init}}$ from their default value of $1/\sqrt{d_{model}}$ to 0.1. This change decreases the effective learning rate of Adam on these variables by a factor of $(1/\sqrt{d_{model}})/0.1\approx3$."
- **Analysis of scaling parameters** [tex:693-697, analysis:39]: histograms across context length, model size, LR, tokens; defaults "context length 1K, model size 0.5B, learning rate $2.0\times10^{-3}$, training tokens 52B". $\bm\alpha_A,\bm\alpha_M$ stable across LRs, shift right with longer context/more tokens, mean smaller in larger models.
- **Time cost** [tex:513-515]: nGPT has 6 normalisation steps per layer (2 on $\bm q,\bm k$) instead of 2.

## 8. Reference code pointers

- Public re-implementation on nanoGPT: `https://github.com/NVIDIA/ngpt` (qualitatively replicates the internal experiments, "should not be used in production"); experiments themselves used an internal Megatron-LM-based library [tex:568].
- Implementation warning [tex:568]: "when implementing nGPT in training libraries, one should make sure that not only instantiated model parameters are normalized but also the ones which are used by the optimizer. Missing the latter is a common bug."
- No pseudocode in the paper.

## 9. Notes (ours, not the paper's)

### 9a. Errors / inconsistencies in the paper

- VERIFIED: $\alpha_{init}$ default. The recipe gives $\bm\alpha_{\text{A},init}=0.05$, $\bm\alpha_{\text{A},scale}=1/\sqrt{d_\text{model}}$ [tex:294], but Appendix A.7 calls $1/\sqrt{d_\text{model}}$ the "default value" of $\bm\alpha_{\text{A,init}}$ and $\bm\alpha_{\text{M,init}}$ [tex:575]. $1/\sqrt{d_\text{model}}$ is 0.031 (1024) or 0.028 (1280), not 0.05.
- SUSPECTED: direction/size of the stated effective-LR change [tex:576]. By the paper's own mechanism [tex:285] the actual value is $s_\text{stored}\cdot s_{init}/s_{scale}$, so at fixed $s_{scale}$ the absolute Adam step on the actual value scales with $s_{init}/s_{scale}$; raising $\alpha_{init}$ from $1/\sqrt{d}$ to 0.1 would raise it by $0.1\sqrt d\approx3.2$-$3.6$ ($d=1024,1280$), not lower it by $(1/\sqrt d)/0.1$ (which is $\approx0.31$-$0.28$, i.e. "3" only as an inverse). The stated factor and direction instead fit changing $\alpha_{scale}$ (from $1/\sqrt d$ to 0.1): the step then scales with $s_{init}/s_{scale}$, down by $(1/\sqrt d)/0.1$. Raising $\alpha_{init}$ at fixed scale multiplies the absolute step by $0.1\sqrt d$ (3.2 / 3.58) and leaves the step relative to the value of $\bm\alpha$ unchanged.
- VERIFIED (typo): $\mathbb E[|\cos\theta|]=\frac2\pi\frac1{\sqrt{d_\text{model}}}\approx\frac{0.7979}{\sqrt{d_\text{model}}}$ [tex:434]: $2/\pi=0.6366$; $0.7979=\sqrt{2/\pi}$, so the closed form should read $\sqrt{2/\pi}/\sqrt{d_\text{model}}$ (the numeric value is the correct one for random unit vectors, $E|z|=\sqrt{2/\pi}$ for $z\sim\mathcal N(0,1)$ scaled by $1/\sqrt d$).
- VERIFIED (notation): in the appendix the MLP rescaling is written about "each element $x$ of the vector $\bm v$" and "rescale $\bm v$ by $\sqrt{d_{model}}$" [tex:427, tex:434], while the main text names this vector $\bm\nu$ [tex:270]; $\bm s_\nu$ is also written $\bm s_v$ [tex:678]. LERP is defined with argument $w$ but the formula uses $\alpha$ [tex:170]. $\alpha$ denotes both Adam's learning rate [tex:279] and the eigen learning rate [tex:185].
- VERIFIED (tables): the baseline run's mean $\bm s_{qk}$ is 1.51 in `ablation-init` [init:9] but 1.47 in `ablation-scalar` [scalar:9]; the mean $(\bm s_u,\bm s_v)$ is written "1.24 & 1.12" in [init:16] and "1.12 & 1.24" in [scalar:9]. The same baseline run (val loss 2.252, acc 54.44) is reported in both, so one of the orderings/values differs.
- VERIFIED (settings): the ablation runs state LR $1\times10^{-3}$ [tex:676] whereas the `analysis` figure caption gives the default setting (context 1K, 0.5B, 52B tokens) with learning rate $2.0\times10^{-3}$ [analysis:39]. They may be different runs but are described with the same other settings.
- VERIFIED (text vs table): [tex:681] says "most changes result in only negligible degradation ($\le0.3\%$)"; the all-scalar row has +0.62% and a fixed-value row with scalar $\bm s_z$ has +0.40% [scalar:16, scalar:21].
- VERIFIED (shape): $\mW_O\in\mathbb R^{n_\text{heads}\times d_k\times d_\text{model}}$ [tex:223] vs. use as $\text{Concat}(\text{head}_1,\dots)\mW_o$ [tex:221], which needs $(n_\text{heads}d_k)\times d_\text{model}$.
- Ambiguity: "scaled by a factor of $\sqrt{2\times n_\text{layer}}$" [tex:566] does not say multiply or divide; the cited GPT-2 practice is dividing the std by that factor. Irrelevant for nGPT (renormalised) but relevant to the GPT baseline's init.
- Ambiguity: "Global batch size is 512" [tex:522] has no unit (sequences or tokens); 512 sequences $\times$ 4k $\times$ 200k iterations $\approx$ 419B tokens matches the "approximately 400 billion tokens" of [tex:314], so sequences is implied.
- Ambiguity: the paper does not say whether Norm on $\bm q,\bm k$ is applied before or after RoPE; it says RoPE "further distorts $\bm q$ and $\bm k$" and they should be normalised "additionally" [tex:238].

### 9b. Discrepancies with our files

Compared against `docs/research/ngpt.md` and `tests/references.py` `NGPT_SCALARS`: the inits agree with the engine; the effective lr of $\alpha$, $\bm s_{qk}$, $\bm s_z$ relative to the matrices ($s_{init}/s_{scale}\propto\sqrt{d_{model}}$, [tex:285]) is a `KNOWN_DISAGREEMENTS` entry against the engine's $n$ (findings 2026-10-25).

- `docs/research/ngpt.md:52` says $\bm q,\bm k$ normalisation is "Applied after RoPE". The paper does not state the order (see 9a).
- `docs/research/ngpt.md:61` writes $E|\cos|=\sqrt{2/\pi}/\sqrt{d_\text{model}}$; the paper writes $\frac2\pi\frac1{\sqrt{d_\text{model}}}$ [tex:434]. Our note silently corrects the paper's typo.
- `docs/research/ngpt.md:94` says GPT output projections are "/sqrt(2 n_layer)"; the paper says "scaled by a factor of $\sqrt{2\times n_\text{layer}}$" without direction [tex:566].
- `docs/research/ngpt.md:96` says global batch is 512 "sequences"; the paper gives no unit [tex:522].
- `docs/research/ngpt.md:164` says "replacing vectors by learned scalars <= +0.3% loss"; the paper's all-scalars row is +0.62% [scalar:16] (the $\le0.3\%$ claim is for most changes [tex:681]).
- `docs/research/ngpt.md:185-188` (alpha_init inconsistency and the effective-LR direction) agree with the paper's text and with 9a above. Our note says the intended factor is 3.6 "which applies if alpha_scale changed from $1/\sqrt d$ to 0.1"; the paper's own formula [tex:285] gives $0.1\sqrt d$ if $\alpha_{init}$ changes at fixed $\alpha_{scale}$ (9a).
- `docs/research/ngpt.md:106-107` and `:112-117` (oblique manifold, relative step $\propto\sqrt{d_\text{model}}\,\text{lr}$, "No LR-transfer analysis") are our own interpretation; the paper makes no manifold, relative-step or transfer statement.
- `docs/research/ngpt.md:74-76` (the $s_{init}/s_{scale}$ trick is "exactly a muP-style per-parameter LR multiplier") is our interpretation; the paper only says it controls the effective learning rate [tex:285].
- `docs/research/ngpt.md:161` quotes learned means "$s_u\sim1.1$-$1.5$, $s_\nu\sim1.1$-$2$"; the compiled tables give $\bm s_u$/$\bm s_v$ means 1.12-1.68 and 1.13-1.24 (vector rows) and 11.2 for one non-default init [init:18]; the 1.1-2 range may come from the figures (`newparamsmean.eps`, not checked).
- Our note's remaining recipe, equations (6)-(11), (15)-(16), (20)-(21), Table 2-3 values, ablation numbers (baseline 2.252/54.44, +3.12%, time 0.657/0.576 s, +0.12%, +10%) match the TeX.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`ngpt/iclr2025_conference.tex`:

```tex
In nGPT, for any trainable vector of scaling parameters such as $\vs_a$, we use two scalars $\vs_{a,init}$ and $\vs_{a,scale}$. When initializing $\vs_a$ as a trainable parameter, its initial value is set to $\vs_{a,scale}$. However, during the forward pass we restore its actual value by multiplying $ s_{a,init}/s_{a,scale}$. This allows us to control the effective learning rate for $\vs_{a}$ by adjusting $\vs_{a,scale}$, while keeping the global learning rate unchanged. For example, setting $\vs_{a,init}=1$ and $\vs_{a,scale}=1/\sqrt{d_{model}}$ ensures that this parameter is updated with the same effective learning rate as other normalized parameters in the network. % [tex:285]
\item Replace the update equations \ref{eq:ATTN} and \ref{eq:MLP} by equations \ref{eq:ATTNnew2} and \ref{eq:MLPnew2}, where $\bm{\alpha}_{\text{A}}$ (and also $\bm{\alpha}_{\text{M}}$) is treated with $\bm{\alpha}_{\text{A},init}=0.05$ (in order of $1/n_{layers}$) and $\bm{\alpha}_{\text{A},scale}=1/\sqrt{d_{model}}$. % [tex:294]
\item Change the softmax scaling factor in attention from $1/\sqrt{d_k}$ to $\sqrt{d_k}$. Implement the rescaling and normalization (normalization here is optional) of $\vq$ and $\vk$ as in equations \ref{eq:qkscaling1} and \ref{eq:qkscaling2}, where $\vs_{qk}$ is treated with $\vs_{qk,init}=1$ and $\vs_{qk,scale}=1/\sqrt{d_{model}}$. % [tex:295]
\item Implement the rescaling of logits using equation \ref{eq:sscalingnew}, where $\vs_z$ is treated with $\vs_{z,init}=1$ and $\vs_{z,scale}=1/\sqrt{d_{model}}$. % [tex:297]
```
