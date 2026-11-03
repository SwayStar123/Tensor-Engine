# u-μP: The Unit-Scaled Maximal Update Parametrization
arXiv 2407.17465v3 · Charlie Blake, Constantin Eichenberg, Josef Dean, Lukas Balles, Luke Y. Prince, Björn Deiseroth, Andres Felipe Cruz-Salinas, Carlo Luschi, Samuel Weinbach, Douglas Orr · source: references/papers/u_mup/main_arxiv.tex. It is the only `\documentclass` file (NeurIPS-2024 style with the `preprint` option, main_arxiv.tex:8); it `\input`s `arXiv/sections/{0_abstract,...,7_conclusions}` (main_arxiv.tex:148-155) and, after `\appendix`, `arXiv/sections/{A,...,L}_*` (main_arxiv.tex:167-178). The code listings in `arXiv/code/*.py` are `\codefig`-included minted listings.

Anchor convention: `[sN:L]` = line L of `arXiv/sections/N_*.tex` for the main-text sections N = 0..7; `[sA:L]`...`[sL:L]` = line L of `arXiv/sections/A_*.tex`...`L_*.tex`; `[code:file:L]` = `arXiv/code/<file>`; `[main:L]` = main_arxiv.tex. All paths are relative to `references/papers/u_mup/`. Paper table/figure numbers are not printed in the TeX, so items are identified by their `\label`s. Macros (main_arxiv.tex:42-59): `\mup`=µP, `\umup`=u-µP, `\mut`=µTransfer, `\mutable`=µTransferable, `\fanin`=$\mathrm{fan\text-in}$, `\fanout`=$\mathrm{fan\text-out}$, `\depth`=$\mathrm{depth}$, `\basewidth`, `\basefanin`, `\basefanout`, `\basedepth` = the same words prefixed "base-", `\initstd`=$\sigma_{\mathrm{init}}$, `\one`=$\scriptstyle 1$, `\batchsize`=$\mathrm{batch\text-size}$.

## 1. Scope and setting

- Subject: a parametrization of Llama-style decoder-only Transformers that combines µP (width-scaling rules, Adam) with Unit Scaling (unit-variance activations, weights, gradients at init), plus a new hyperparameter (HP) set, a new embedding-LR rule, an FP8 scheme, and a sweep strategy [s0:3-6, s1:31]. Designed and validated only on Llama-style architectures; "may not be applicable or effective on other models" [sC:3].
- Optimizer: Adam/AdamW (all LR rules are "Adam LR"); "Other optimizer scaling rules can be determined by the same process" [sC:16]. abc-symmetry is stated for Adam [s2:34].
- Scaling axes: width (µP rules); depth via depth-µP residual rule [s2:32, s4:52]; steps, batch size, depth, sequence length are tested empirically for LR transfer, not parametrized [s5:35-49, sA:254].
- Proved vs empirical: no theorems except a residual-network equivalence Lemma [sF:85-87]. Unit-scaling factors are derived analytically for matmul and empirically fitted for attention and gated SiLU [sB:94, 112]. The embedding-LR rule is empirical: "We offer no theoretical justification" [s4:203].
- Initialization-time property: unit scale is only guaranteed at init [sE:63, s7:6].

## 2. Notation and definitions

- Weight definition, abc-parametrization (eq `eq:abc`, [s2:14-22]): $w_0\sim\mathcal N(0,B_W^2)$, $W_t=A_W\cdot w_t$, $w_{t+1}=w_t+C_W\cdot\Phi_t(\nabla\mathcal L_0,\dots,\nabla\mathcal L_t)$, with $\Phi_t$ the weight update from previous loss gradients. A scheme is defined by how $A_W,B_W,C_W$ change with width, via width-dependent factors $a_W,b_W,c_W$ with $A_W\propto a_W$, $B_W\propto b_W$, $C_W\propto c_W$ [s2:28].
- **abc-symmetry** (eq `eq:abc_symmetry`, [s2:34-38]): "For a fixed $\theta>0$, the behavior of a network trained with Adam is invariant to changes of the kind" $A_W\leftarrow A_W\cdot\theta,\ B_W\leftarrow B_W/\theta,\ C_W\leftarrow C_W/\theta$ (reproduced from TP5 Section J.2.1). It "is a key component in developing u-µP".
- Weight types [s2:43 caption of `table:mup`]: determined by whether $\fanin$ and $\fanout$ both depend on width (hidden), only $\fanout$ does (input), or only $\fanin$ (output); $\fanin$ is always a multiple of width here.
- µTransferable HPs ("transferable") [s2:64]: HPs whose optimal values are expected to transfer across axes such as width and depth; all function as multipliers $\alpha_W,\sigma_W,\eta_W$ with $A_W\propto\alpha_W$, $B_W\propto\sigma_W$, $C_W\propto\eta_W$, specified by the user rather than depending on width. Per-tensor LR multipliers on top of a global $\eta$ are $\hat\eta_W$ [s4:186]; the embedding one is $\hat\eta_{\mathrm{emb}}$.
- Base shape [s2:68]: $\basewidth$, $\basedepth$ (non-transferable): the µP rules for the model are divided by those of a fixed-shape model at base width/depth so that µP and SP agree at that shape. Absolute expressions (eq `eq:abc_mup_absolute`, [s2:71-77]): $A_W\leftarrow\alpha_W\frac{a_W}{a_{W_\mathrm{base}}}$, $B_W\leftarrow\sigma_W\frac{b_W}{b_{W_\mathrm{base}}}$, $C_W\leftarrow\eta_W\frac{c_W}{c_{W_\mathrm{base}}}$.
- Unit Scaling [s2:97-103]: static factors, found from an analysis of expected tensor statistics at init, chosen to give unit variance of activations, weights and gradients; matmul factor $1/\sqrt{d_\fanin}$. Each op has forward scale $\alpha$ and backward scales $\beta_i$ on the gradient of each input $i$ [sB:76]. (This $\alpha,\beta$ is distinct from the HP multipliers $\alpha_W$.)
- **Unit Scaling matmul** [sE:44-61]: $X\in\mathbb R^{d_\mathrm{batch}\times d_\fanin}$, $W\in\mathbb R^{d_\fanin\times d_\fanout}$, i.i.d. centered Gaussians $X_{ij}\sim\mathcal N(0,\sigma_X^2)$, $W_{jk}\sim\mathcal N(0,\sigma_W^2)$; $\sigma(\operatorname{matmul}(X,W)_{ik})=\sqrt{d_\fanin}\,\sigma_W\sigma_X$, so with $\sigma_W=\sigma_X=1$, $\operatorname{u-matmul}(X,W)=\operatorname{matmul}(X,W)/\sqrt{d_\fanin}$.
- Three scaling factors per linear layer [sE:78]: $\frac1{\sqrt{d_\fanin}},\frac1{\sqrt{d_\fanout}},\frac1{\sqrt{d_\batchsize}}$ (forward, input-gradient, weight-gradient).
- **Constraints / cut-edge rule** [sH:5-11]: for each op $f(x;\theta)\to y$ one chooses how to scale $y$, $\nabla_x$, $\nabla_\theta$. A "cut-edge" is an edge whose deletion increases the number of connected components of the forward computational graph (nodes = ops, edges = op outputs); transformer examples given: output of embedding gather, output of a residual add, output of final norm, output token logits, weights. For a cut-edge input there is no need to constrain the output scale and the input-gradient scale to be equal; for all other input edges (inputs to a residual add, intermediates on a residual branch) they must be constrained equal. The Unit Scaling paper used the geometric mean; u-µP uses the forward scale [sB:139-147].
- Scale of a tensor in figures [s5:99]: $\mathrm{RMS}=\sqrt{\sigma^2+\mu^2}$.
- **Homogeneity** [sG:14]: $f$ is $k$-homogeneous if $f(\alpha x)=\alpha^kf(x)$; a pre-scale multiplier of a unary $k$-homogeneous op ($k>0$) can be propagated; norms are 0-homogeneous.
- Residual network (eqs `eq:resnet_a,b,c`, [sF:21-26]): $R_0(x)=r_0x$; $R_l(x)=r_lf_l(R_{l-1}(x))+R_{l-1}(x)$, $l=1..L$; $R_{L+1}(x)=f_{L+1}(R_L(x))$ with all $f_l$ zero-homogeneous ($f_l(\lambda x)=f_l(x)$, pre-norm). Hatted network (eqs `eq:umup_resnet_a..d`, [sF:72-78]): $\hat R_0=x$, $\hat R_l=\frac{\tau_l}{\sqrt{\tau_l^2+1}}f_l(\hat R_{l-1})+\frac1{\sqrt{\tau_l^2+1}}\hat R_{l-1}$, $\hat R_{L+1}=f_{L+1}(\hat R_L)$, $\tau_l^2=\frac{r_l^2}{\sum_{i=0}^{l-1}r_i^2}$.
- Transformer residual HPs [sF:129-136]: $r_l=\alpha_\mathrm{emb}$ ($l=0$), $\alpha_\mathrm{attn\text-residual}$ ($l$ odd), $\alpha_\mathrm{ffn\text-residual}$ ($l$ even, $l>0$); $\ell=\lfloor\frac{l-1}2\rfloor$.
- **Transfer error** (Algorithm `alg:transfer_error`, [sA:209-226]): for a "fixed" HP with candidate values $F=\{f_1..f_n\}$ and a "transfer" HP with values $T=\{t_1..t_m\}$ and loss $L:F\times T\to\mathbb R$: $\mathrm{err}\gets0$; $f^*,t^*\gets\operatorname{argmin}(L)$; for each $f\ne f^*$: $t\gets\operatorname{argmin}(L(f,\cdot))$, $\mathrm{err}\mathrel{+}=L(f^*,t)-L(f^*,t^*)$; return $\mathrm{err}/(n-1)$.
- `log_interpolate`$(\alpha,b_\mathrm{upper},b_\mathrm{lower})=e^{\alpha\log b_\mathrm{upper}+(1-\alpha)\log b_\mathrm{lower}}$ [sB:100].
- "Independent search" and "random search": [s4:220], [sA:231-243] (summarized in Sections 6 and 7).

## 3. Assumptions

- Unit-scaling factor derivation: every input to an op has zero mean, unit variance and uncorrelated elements at initialization, gradients likewise [sE:44-51, sL:15]; "The distributional assumptions made here hold at initialization, but do not over training" [sE:63]. App. L states that this fails after causal near-uniform attention (correlated tokens), giving scale growth with depth [sL:15-21].
- Pre-norm structure: all residual-branch functions $f_l$ are zero-homogeneous [sF:27]; the residual-equivalence Lemma does not need $f_l$ to be unit-scaled [sF:89].
- Training-setup prerequisites for effective µTransfer [sC:5-11, s3:28]: remove trainable parameters from normalization layers; use independent AdamW weight decay; train in the under-fitting regime (avoid data repetition).
- Architecture: Llama (PreNorm, RMSNorm without parameters, SwiGLU, RoPE, untied embeddings) [sA:17].
- Theory behind µP is "not covered", only its scaling rules [sE:5]. depth-µP is assumed whenever µP is mentioned [s2:32]; "transformers don't attain depth-transfer under depth-µP" so depth transfer is not expected to be strong [s5:37 footnote].
- Per-tensor $\hat\eta_W$ are dropped, accepting loss of expressivity [s4:186].
- The forward-scale constraint is justified by "disparity not large" (empirical) [sB:143].

## 4. Rules / parameterization tables

### 4.1 `table:mup` (µP scaling rules), [s2:40-62]

Caption [s2:43]: "The scaling rules defining µP. The type of a weight is determined by whether fan-in & fan-out both depend on width (hidden), only fan-out does (input), or only fan-in (output). Hence fan-in is always a multiple of width here." Rows are ABC-multipliers of µP (width-dependent factors $a_W,b_W,c_W$).

| Row | Input | Hidden | Output |
|---|---|---|---|
| parameter ($a_W$) [s2:53] | $1$ | $1$ | $1/\fanin(W)$ |
| initialization ($b_W$) [s2:55] | $1$ | $1/\sqrt{\fanin(W)}$ | $1$ |
| Adam LR ($c_W$) [s2:57] | $1$ | $1/\fanin(W)$ | $1$ |

### 4.2 `table:mup_umup_schemes` (µP with extended HPs vs u-µP), [s4:33-69]

Caption [s4:35]: "The definition of u-µP, along with an implementation of µP (assuming the *extended* HP set in `table:hp_sets`). u-µP aims to simplify µP and provide the benefits of Unit Scaling." Columns: Input | Hidden | Output under the heading "Weight Type", plus a separate "Residual" column [s4:40-42].

| Scheme | ABC-multiplier | Input | Hidden | Output | Residual |
|---|---|---|---|---|---|
| µP [s4:45] | parameter ($A_W$) | $\alpha_\mathrm{emb}$ | $1$ (or $\alpha_\mathrm{attn}$) | $\alpha_\mathrm{out}\frac{\basefanin}{\fanin}$ | $\sqrt{\frac{\basedepth}{\depth}}$ (footnote *) |
| µP [s4:47] | initialization ($B_W$) | $\sigma_\mathrm{init}$ | $\sigma_\mathrm{init}\sqrt{\frac{\basefanin}{\fanin}}$ | $\sigma_\mathrm{init}$ | --- |
| µP [s4:49] | Adam LR ($C_W$) | $\eta\,\hat\eta_\mathrm{emb}$ | $\eta\,\frac{\basefanin}{\fanin}$ | $\eta$ | $\sqrt{\frac{\basedepth}{\depth}}$ |
| u-µP [s4:52] | parameter ($A_W$) (footnote †) | $1$ | $\frac1{\sqrt{\fanin}}$ | $\frac1{\fanin}$ (footnote ‡) | $\frac1{\sqrt{\depth}}$ (footnote *) |
| u-µP [s4:54] | initialization ($B_W$) | $1$ | $1$ | $1$ | --- |
| u-µP [s4:56] | Adam LR ($C_W$) | $\eta\,\frac1{\sqrt{\fanout}}$ | $\eta\,\frac1{\sqrt{\fanin}}$ | $\eta$ | $\frac1{\sqrt{\depth}}$ |

Footnotes [s4:61-65]: (*) "Residual multipliers are applied to the end of each branch, rather than the output of linear layers." (†) "u-µP's $\alpha$ HPs are associated with operations, not weights, so are not included here (see Section 4.3)." (‡) "To maintain unit scale we apply $1/\sqrt{\fanout}$ scaling in the backward pass (see `app:cut_edge_rule`)." The same scheme must be combined with the unit-scaled non-matmul ops of `tab:ops_compendium` [s4:31].

### 4.3 `table:mup_to_umup_1` (intermediate scheme after dropping $\sigma_W$, base-fan-in; $\alpha_W$ moved to ops, $\hat\eta_\mathrm{emb}$ removed), [sI:7-28]

Caption [sI:9]: "An intermediate scheme resulting from dropping those HPs from µP which are not needed under u-µP." Residual rules "in accordance with depth-µP" included although the standard µP implementation does not use them [sI:5]. Columns: Input | Hidden | Output | Residual.

| ABC-multiplier | Input | Hidden | Output | Residual |
|---|---|---|---|---|
| parameter ($A_W$) [sI:18] | $1$ | $1$ | $\frac1{\fanin}$ | $\frac1{\sqrt{\depth}}$ (footnote *, not printed in this table) |
| initialization ($B_W$) [sI:20] | $1$ | $\frac1{\sqrt{\fanin}}$ | $1$ | --- |
| Adam LR ($C_W$) [sI:22] | $\eta$ | $\eta\,\frac1{\fanin}$ | $\eta$ | $\frac1{\sqrt{\depth}}$ |

### 4.4 Derivation of the u-µP hidden/output/input rows [s4:11-31]

- Hidden weights after dropping HPs, eq `eq:mup_comparison` [s4:14-20]: $A_W\leftarrow1,\ B_W\leftarrow\frac1{\sqrt{\fanin}},\ C_W\leftarrow\eta\frac1{\fanin}$.
- Shifting by $\sqrt{\fanin}$ with abc-symmetry, eq `eq:mup_comparison_2` [s4:22-28]: $A_W\leftarrow\frac1{\sqrt{\fanin}},\ B_W\leftarrow1,\ C_W\leftarrow\eta\frac1{\sqrt{\fanin}}$.
- Input weights: unit init and unit multiplier "appropriate (as input layers here are embedding lookups, not matmuls)" [s4:11]; LR changes from $c_W\leftarrow1$ to $c_W\leftarrow1/\sqrt{\fanout}$ [s4:31, footnote: "a slight deviation from the Maximal Update Parametrization"].
- Output weights: unit init, parameter multiplier $A_W\leftarrow1/\fanin$ kept in the forward pass; "In the backward pass this mis-scaling would propagate, so we apply the desired $\leftarrow1/\sqrt{\fanin}$ factor" [s4:29] (the table footnote ‡ says $1/\sqrt{\fanout}$; see 9a), valid because of the cut-edge rule.

### 4.5 `tab:ops_compendium` (unit-scaled ops), [sB:4-69]

Caption [sB:6]: "Implementations of unit-scaled ops, building on Table A.2. from the Unit Scaling paper. These are considered part of u-µP and should be used in the place of standard operations." Columns: Op | Unit Scaling factors.

| Op [line] | Factors |
|---|---|
| $\operatorname{matmul}(x,w)=xw$ [16-18] | $\alpha=\frac1{\sqrt{\fanin}},\ \beta_x=\frac1{\sqrt{\fanout}},\ \beta_w=\frac1{\sqrt{\batchsize}}$ |
| $\operatorname{attention}(q,k,v)=\mathrm{softmax}\big(\alpha_\mathrm{attn}\,d_\mathrm{head}^{-1}(qk^\top)\odot c_\mathrm{mask}\big)v$ [21-27] | $\alpha=\beta_q=\beta_k=\beta_v=1/\operatorname{log\_interpolate}\Big(\frac1{1+\frac{4d_\mathrm{head}}{\alpha_\mathrm{attn}^2}},1,\sqrt{\frac{\log(s)}s}\Big)$ |
| $\operatorname{gated\_silu}(x_\mathrm{in},x_\mathrm{gate})=x_\mathrm{in}\odot x_\mathrm{gate}\odot\operatorname{sigmoid}(\alpha_\mathrm{ffn\text-act}x_\mathrm{gate})$ [30-36] | $\alpha=\beta_{x_\mathrm{in}}=\beta_{x_\mathrm{gate}}=1/\operatorname{log\_interpolate}\Big(\frac1{1+\frac1{\alpha_\mathrm{ffn\text-act}^2}},\frac1{\sqrt2},\frac12\Big)$ |
| $\operatorname{residual\_add}(x_\mathrm{resid.},x_\mathrm{skip})=a\,x_\mathrm{resid.}+b\,x_\mathrm{skip}$ [39-45] | $a=\frac\tau{\sqrt{\tau^2+1}},\ b=\frac1{\sqrt{\tau^2+1}}$ (full details incl. $\tau$ depending on $\alpha_\mathrm{res}$, $\alpha_\mathrm{res\text-attn\text-ratio}$ in `subsubsec:umup_residual_in_full`) |
| $\operatorname{softmax\_xent}(x,t)=\operatorname{log\_softmax}(\alpha_\mathrm{loss\text-softmax}x)_t$ [48-53] | $\alpha=1,\ \beta=s/\sqrt{s-1}$ |
| $\operatorname{RoPE}(x)$ [56-58] | $\alpha=\beta=1$ (no scaling) |
| $\operatorname{RMSNorm}(x)$ (non-trainable) [61-63] | $\alpha=\beta=1$ (no scaling) |

Text details: attention uses $1/d_\mathrm{head}$ (µP) not $1/\sqrt{d_\mathrm{head}}$ and has a causal mask [sB:84-91]; the attention-scale model is empirical ("more accurate than any mathematically-derived rule", [sB:94]) with $\sigma(\operatorname{attention})=\operatorname{log\_interpolate}(\frac1{1+4d_\mathrm{head}/\alpha_\mathrm{attn}^2},1,\sqrt{\log(s)/s})$ [sB:95-97], scaling rule = divide by it in forward and backward [sB:102]. Gated-SiLU scale model [sB:112-116] is also empirical. Residual multiplier backward application is delayed to the base of the branch (following Unit Scaling Fig. 3c) [sB:127]. Scale constraints: use the forward scale instead of the geometric mean, because (1) disparities are empirically small, (2) strict forward unit scale gives each $\alpha$ HP the interpretation "std of the input to this op" [sB:139-147].

### 4.6 `table:hp_sets` (HPs by scheme), [s4:151-175]

Caption [s4:153]: "Typical transformer HPs used under different schemes. *Basic* HPs in **bold** are considered most impactful and are commonly swept. *Extended* HPs in non-bold are not always swept, often set heuristically or dropped." Bold entries: $\eta$ (all three columns), $\sigma_\mathrm{init}$, $\alpha_\mathrm{emb}|\eta_\mathrm{emb}$ (the µP column).

| Row [line] | SP | µP | u-µP |
|---|---|---|---|
| 1 [158] | **$\eta$** | **$\eta$** | **$\eta$** |
| 2 [160] | $\sigma\text{-scheme}$ | **$\sigma_\mathrm{init}$** | (empty) |
| 3 [162] | (empty) | **$\alpha_\mathrm{emb}|\eta_\mathrm{emb}$** | $\alpha_\mathrm{ffn\text-act}$ |
| 4 [164] | (empty) | $\alpha_\mathrm{attn}$ | $\alpha_\mathrm{attn\text-softmax}$ |
| 5 [166] | (empty) | $\alpha_\mathrm{out}$ | $\alpha_\mathrm{res}$ |
| 6 [168] | (empty) | $\basewidth$ | $\alpha_\mathrm{res\text-attn\text-ratio}$ |
| 7 [170] | (empty) | $\basedepth$ | $\alpha_\mathrm{loss\text-softmax}$ |

HP placement is in `tab:ops_compendium` [s4:177]; derivation in `tab:scale_prop` ([sG:18-68], Section 6), transcribed here.

`tab:scale_prop` [sG:18-68]. Caption [sG:19]: "A walkthrough of the Llama architecture, showing how our $\alpha_\mathrm{attn\text-softmax}$, $\alpha_\mathrm{ffn\text-act}$ and $\alpha_\mathrm{loss\text-softmax}$ multipliers are derived via an analysis of scale-propagation." Columns: Op | Scale propagation behavior.

| Op [line] | Scale propagation behavior |
|---|---|
| Embedding [28] | The embedding multiplier can be absorbed in the residual multipliers (`subsubsec:improved_residual_HPs`), so none is required here. |
| Attention RMSNorm [30] | 0-homogeneous, so start over. |
| Query & key projection [32] | Both linear, scale propagated; no multipliers required. |
| Query-key matmul [34] | Linear; as query and key come from the same input, 2-homogeneous w.r.t. that input; propagates scale. |
| Softmax [36] | Non-homogeneous; its pre-op scale becomes the first multiplier $\alpha_\mathrm{attn\text-softmax}$. |
| Value [38] | Linear, propagates scale. |
| Softmax-value matmul [40] | Linear, propagates scale. |
| Attention projection [42] | Linear, at the end of the attention residual path; no more multipliers in the attention block. |
| Residual add [44] | Non-unary, so it receives the second and third multipliers $\alpha_\mathrm{res},\alpha_\mathrm{res\text-attn\text-ratio}$ (justified in the next section). |
| FFN RMSNorm [46] | 0-homogeneous, start over. |
| FFN input scale [48] | Input layer linear, propagates scale. |
| Sigmoid input [50] | Non-homogeneous; fourth multiplier $\alpha_\mathrm{ffn\text-act}$. |
| SiLU weight [52] | Linear, propagates scale. |
| Product [54] | Entry-wise multiplication of the outputs of sigmoid, input layer and SiLU weight is homogeneous, propagates scale. |
| FFN output [56] | Linear, at the end of the residual path; no more multipliers in the FFN residual block. |
| Residual add [58] | See above. |
| Output RMSNorm [60] | 0-homogeneous, start over. |
| Output head [62] | Linear, propagates scale. |
| Loss [64] | Cross-entropy is non-homogeneous; final multiplier $\alpha_\mathrm{loss\text-softmax}$. |
### 4.7 u-µP residual scheme [sG:218-264], `subsubsec:umup_residual_in_full`

General pre-norm Transformer (eq `eq:final_full_residual_eq`, [sG:222-228]): $R_0(x)=c\,x$; $R_l(x)=a_lf_l(R_{l-1}(x))+b_lR_{l-1}(x)$, $l=1..L$; $R_{L+1}(x)=f_{L+1}(R_L(x))$; $f_l$ alternate self-attention and feed-forward.
- µP baseline HPs $(\alpha_\mathrm{emb},\alpha_\mathrm{attn\text-residual},\alpha_\mathrm{ffn\text-residual})$ implemented (with depth-µP branch scaling) as [sG:230-240]: $a_l=\frac{\alpha_\mathrm{attn\text-residual}}{\sqrt{L/2}}$ ($l$ odd, attention), $a_l=\frac{\alpha_\mathrm{ffn\text-residual}}{\sqrt{L/2}}$ ($l$ even, feed-forward); $b_l=1$; $c=\alpha_\mathrm{emb}$.
- u-µP HPs $(\alpha_\mathrm{res},\alpha_\mathrm{res\text-attn\text-ratio})$ (eq `eq:final_full_residual_multipliers`, [sG:242-263]): $a_l^2=\frac{\tau_l^2}{\tau_l^2+1}$; $b_l^2=\frac1{\tau_l^2+1}$; $c=1$;
$$\tau_l^2=\begin{cases}\dfrac{\hat\alpha_a^2}{\frac L2+\ell\hat\alpha_a^2+\ell\hat\alpha_f^2}&l\text{ odd}\\[2ex]\dfrac{\hat\alpha_f^2}{\frac L2+(\ell+1)\hat\alpha_a^2+\ell\hat\alpha_f^2}&l\text{ even}\end{cases},\quad\ell=\Big\lfloor\frac{l-1}2\Big\rfloor,$$
$\hat\alpha_a^2=\alpha_\mathrm{res\text-attn\text-ratio}^2\hat\alpha_f^2$, $\hat\alpha_f^2=\frac2{\alpha_\mathrm{res\text-attn\text-ratio}^2+1}\alpha_\mathrm{res}^2$. Claimed properties [sG:264]: $\mathrm{Var}$ of each $R_l(x)$ is 1 at init; HPs interpretable; as expressive as the baseline.
- Standard-transformer closed form for $\tau_l^2$ (no depth-µP) [sF:141-149]: $l$ odd: $\frac{\alpha_\mathrm{attn\text-residual}^2}{\alpha_\mathrm{emb}^2+\ell\alpha_\mathrm{attn\text-residual}^2+\ell\alpha_\mathrm{ffn\text-residual}^2}$; $l$ even: $\frac{\alpha_\mathrm{ffn\text-residual}^2}{\alpha_\mathrm{emb}^2+(\ell+1)\alpha_\mathrm{attn\text-residual}^2+\ell\alpha_\mathrm{ffn\text-residual}^2}$.
- Reparametrization of $(\alpha_e,\alpha_a,\alpha_f)\to(\alpha_r,\alpha_\rho)$ [sG:154-212], where $\alpha_r=\alpha_\mathrm{res}$, $\alpha_\rho=\alpha_\mathrm{res\text-attn\text-ratio}$ [sG:123-127]. Non-unit-scaled: $\alpha_\rho=\frac{\alpha_a}{\alpha_f}\frac{\sigma_a}{\sigma_f}$; $\alpha_r=\sqrt{\frac{\alpha_\rho^2+1}2}\frac{\sigma_f}{\sigma(x)}\frac{\alpha_f}{\alpha_e}$; $\alpha_a=\alpha_\rho\alpha_f\frac{\sigma_f}{\sigma_a}$; $\alpha_f=\alpha_r\alpha_e\frac{\sigma(x)}{\sigma_f}\sqrt{\frac2{\alpha_\rho^2+1}}$ [sG:169-180]. Unit-scaled ($\sigma(x)=\sigma_a=\sigma_f=1$), eqs `eq:us_residual_eqs_a,b,c` [sG:205-212]: $\hat\alpha_a=\alpha_\rho\hat\alpha_f$; $\hat\alpha_f=\alpha_r\sqrt{\frac2{\alpha_\rho^2+1}}$; $\hat\alpha_e=1$ (hats = terms divided through by $\alpha_e$, valid by zero-homogeneity of the final post-residual layer [sG:181-189]).

### 4.8 Embedding LR rule [s4:197-203]

µP's rule $c_\mathrm{emb}=1$ replaced by $c_\mathrm{emb}=1/\sqrt{\fanout}$ (embedding LR multiplier scales as $\sqrt{\basewidth/\mathrm{width}}$ in the figure caption [s4:212]). Keeps the optimum of $\hat\eta_\mathrm{emb}$ constant across width [s4:201].

### 4.9 Training-setup tables

`tab:experiment_defaults` [sA:7-59] (default/proxy setting; cells as printed):

| Item | Value |
|---|---|
| Dataset | WikiText-103 |
| Sequence length | 256 |
| Vocab size | 32000 |
| Training set tokens | 138M |
| Architecture | Llama (Transformer, PreNorm, RMSNorm, SwiGLU, RoPE, "untied" embeddings), non-trainable RMSNorm parameters |
| Width | 256 (scaled up to 4096) |
| Depth | 4 |
| Number of heads | 4 (scaled up to 64) |
| Head dimension | 64 |
| Total parameters | 19.5M (scaled up to 1.07B) |
| Batch size | 64 |
| Training steps | 8192 (0.97 epochs) |
| LR schedule | Cosine to 10%, 2000 steps warm-up |
| Optimizer | AdamW $(\beta_1,\beta_2,\epsilon)=(0.9,0.999,10^{-8})$ |
| Weight decay | $2^{-13}$, independent |
| Dropout | 0.0 |
| µP HP search range | $\eta\in[2^{-10},2^{-6}]$; $\hat\eta_\mathrm{emb}\in[2^0,2^8]$; $\sigma_\mathrm{init},\alpha_\mathrm{emb},\alpha_\mathrm{attn},\alpha_\mathrm{output}\in[2^{-2},2^2]$ |
| u-µP HP search range | $\eta\in[2^{-1},2^3]$; $\alpha_\mathrm{attn}\in[2^{-2},2^2]$; $\alpha_\mathrm{residual},\alpha_\mathrm{residual\text-attn\text-ratio},\alpha_\mathrm{ffn\text-act},\alpha_\mathrm{output}\in[2^{-3},2^3]$ |
| µP HP defaults | $\sigma_\mathrm{init}=\alpha_\mathrm{emb}=\alpha_\mathrm{attn}=\alpha_\mathrm{output}=\hat\eta_\mathrm{emb}=1$ |
| u-µP HP defaults | $\alpha_\mathrm{residual}=\alpha_\mathrm{residual\text-attn\text-ratio}=\alpha_\mathrm{ffn\text-act}=\alpha_\mathrm{output}=\alpha_\mathrm{attn}=1$ |

`tab:large_scale_experiment_defaults` [sA:353-381]: Dataset SlimPajama; sequence length 4096; vocab 65536; training set tokens 600B; Llama as above; width [2048, 3072, 4096] (1024 for proxy model); depth [16, 24, 32] (8 for proxy); heads [16, 24, 32] (8 for proxy); head dimension 128; total parameters [1.07B, 3.12B, 6.98B]; batch size 1024; training steps 72000 (~300B tokens; 20000 for proxy); LR schedule cosine to 10%, 500 warm-up steps; AdamW $(0.9,0.95,10^{-8})$; weight decay $2^{-13}$ independent; dropout 0.0. Mixed precision: FP32 optimizer states sharded with ZeRO stage 1, BF16 weights, FP8 per Section 4.2; embedding, readout, norm, activation in BF16; Flash Attention in FP32 [sA:383].

`table:experiments:tpv_vs_llama_settings` [sA:81-109] (TP5 setting vs "Standard Llama"): Dataset wikitext-2 | wikitext-103; Vocab 33278 | 32000; Nsteps 10000 | 8192; Batch size 20 | 64; Optimizer adam | adamw; LR schedule constant | cosine; Weight decay 0 | 0.00012; Positional encoding absolute | rotary; Norm layer_norm | rms_norm; Dropout 0.2 | 0; NLayers 2 | 4; Gated FFN False | True; Activation relu | swish; FFN ratio 4 | 2.75; Final norm False | True; Base depth 1 | 4; Zero-init readout True | False.

`table:mup_hps` [sE:11-36] (sweeps in the literature, columns: model | proxy/target tokens | proxy/target model size | sweep size | base width | HPs swept): T.P.V WMT14: 100% | 7.1% | 64 | ? | $\eta,\alpha_\mathrm{out},\alpha_\mathrm{attn}$; T.P.V BERT-large: 10% | 3.7% | 256 | ? | $\eta,\eta_\mathrm{emb},\alpha_\mathrm{out},\alpha_\mathrm{attn},\alpha_\mathrm{LN},\alpha_\mathrm{bias}$; T.P.V GPT-3: 1.3% | 0.6% | 350 | ? | $\eta,\sigma,\alpha_\mathrm{emb},\alpha_\mathrm{out},\alpha_\mathrm{attn},\alpha_\mathrm{pos}$; MiniCPM: 0.008% | 0.45% | 400 | 256 | $\eta,\sigma,\alpha_\mathrm{emb},\alpha_\mathrm{residual}$; Cerebras-GPT: 1.1% | 1.5% | 200 | 256 | $\eta,\sigma,\alpha_\mathrm{emb}$; SµPar: 6.6% | 6.4% | 350 | 256 | $\eta,\sigma,\alpha_\mathrm{emb}$. (The "?" base width is a single multirow cell spanning the three T.P.V rows.)

`table:formats` [sJ:17-35] (Format | E | M | |max| | |min normal| | |min subnormal| | FLOPS vs TF32): FP32 | 8 | 23 | $3.4\times10^{38}$ | $1.2\times10^{-38}$ | $1.4\times10^{-45}$ | $<1\times$; TF32 | 8 | 10 | $3.4\times10^{38}$ | $1.2\times10^{-38}$ | $1.1\times10^{-41}$ | $1\times$; BF16 | 8 | 7 | $3.4\times10^{38}$ | $1.2\times10^{-38}$ | $9.2\times10^{-41}$ | $2\times$; FP16 | 5 | 10 | 65504 | $6.1\times10^{-5}$ | $6.0\times10^{-8}$ | $2\times$; FP8 E5 | 5 | 2 | 57344 | $6.1\times10^{-5}$ | $1.5\times10^{-5}$ | $4\times$; FP8 E4 | 4 | 3 | 448 | $1.6\times10^{-2}$ | $2.0\times10^{-3}$ | $4\times$.

### 4.10 FP8 scheme [s4:117-133]

- Non-critical matmuls (query, key, value, FFN input layer(s)): input and weight cast to `E4M3`; gradient w.r.t. output to `E5M2`; in the forward and the two backward matmuls; accumulate into higher precision [s4:127].
- Critical tensors (inputs to the attention dense projection and the final FFN matmul, and the decoder-head weight) plus embedding, residual addition and nonlinearities stay in higher precision; optimizer states FP32 [s4:123, s4:129]. About 70% of transformer-block matmul computations are native FP8 [s4:133]. Casting critical tensors to `E5M2` is possible in small scale but showed instabilities at large scale; `E4M3` for gradients works in small scale only [s4:131].
- Base-shape HPs are not included in u-µP [s4:195]. No rule for biases or trainable norm parameters is given (the recipe removes trainable norm parameters [sC:8]; Llama has no biases).

## 5. Theorems, lemmas, propositions, corollaries

- **Lemma** `lem:residual_symmetry` [sF:85-87]: "Consider $R_l$, $\hat R_l$ defined as in eq. `eq:resnet_b` and eq. `eq:umup_resnet_b` respectively. Then $\hat R_l=R_l/\sqrt{\sum_{i=0}^lr_i^2}$ for all $l=0,\dots,L$." Proof idea [sF:97-121]: induction; base $l=1$ with $\tau_1=r_1/r_0$ gives $(r_1f_1(x)+r_0x)/\sqrt{r_0^2+r_1^2}$; step uses $f_l$'s zero-homogeneity to replace $f_l(\hat R_{l-1})$ by $f_l(R_{l-1})$ and the induction hypothesis $\hat R_{l-1}=R_{l-1}/\sqrt{\sum_{i<l}r_i^2}$. Consequence [sF:91]: since $f_{L+1}$ is zero-homogeneous, $\hat R_{L+1}=R_{L+1}$, so the unit-scaled network is mathematically equivalent to the original. "Remarkably, this result does not assume the individual network operations $f_l$ actually satisfy Unit Scaling" [sF:89].
- **Unit-scale sufficient condition** [sF:52-55]: $a_l^2+b_l^2=1$ gives unit-scaled $\hat R_l$ if $f_l$ and $\hat R_{l-1}$ are unit-scaled; the ratio-preserving constraint $a_l/b_l=\tau_l$ fixes $a_l,b_l$ uniquely up to sign [sF:58-69].
- **Scale growth in pre-norm** [sF:30-37]: $\sigma(R_l)=\sqrt{r_l^2\sigma(f_l)^2+\sigma(R_{l-1})^2}>\sigma(R_{l-1})$ (eq `eq:residual_non_unit_scale`), and $\sigma_{l-1}^2=\sum_{i=0}^{l-1}r_i^2$ under unit-scaled $f_l$ and $\sigma(x)=1$ [sF:58-61].
- **Reparametrization expressivity** [sG:202]: any $(\alpha_r,\alpha_\rho)$ maps back to an equivalent $(\alpha_e,\alpha_a,\alpha_f)$ giving the same $R_{L+1}(x)$.
- **HP-placement principle** [sG:14-16] (argument, no formal statement): a pre-scale multiplier $\alpha$ of unary $f$ ($h\mapsto f(\alpha h)$) propagates through the network if $f$ is $k$-homogeneous, $k>0$; iterate until the next op is non-homogeneous (the accumulated scale is absorbed into the pre-op scale of that op, introducing a multiplier), non-unary (end of a residual path; absorbed into the residual add multiplier) or 0-homogeneous (the scale disappears, start over). Applied to Llama in `tab:scale_prop`.
- **Cut-edge rule** [sH:5-11]: see Section 2. Argument: summing a rescaled branch gradient with an unscaled skip gradient gives $\nabla_x$ wrong by more than a constant factor unless the output scale and input-gradient scale of ops on the branch are equal ($s=1$).
- **Hyperparameter interdependence** (empirical, [s5:9-11]): see Section 7.

## 6. Derivation logic / heuristics

1. Unit Scaling needs unit init ($B_W\leftarrow1$) and matmul factor $A_W\leftarrow1/\sqrt{\fanin}$ [s4:9]. Start from µP with the extended HP set (top half of `table:mup_umup_schemes`) [s4:9].
2. Drop $\sigma_W$ and $\basefanin$, associate $\alpha_W$ with functions instead of weights ⇒ intermediate scheme `table:mup_to_umup_1` [s4:11, sI:5].
3. Input: unit init and multiplier already unit-scaled. Hidden: abc-symmetry with shift $\sqrt{\fanin}$ gives $(A,B,C)=(\frac1{\sqrt{\fanin}},1,\frac\eta{\sqrt{\fanin}})$ [s4:21-28]. Output: keep $1/\fanin$ forward multiplier (no downstream matmul), fix backward scale; valid by the cut-edge rule [s4:29].
4. Input LR changed to $1/\sqrt{\fanout}$ [s4:31, s4:197-203], empirically.
5. HP criteria [s4:142-149]: minimal cardinality; maximal expressivity (relaxed in practice); minimal interdependency; interpretability. Three steps [s4:179-186]: (i) use abc-symmetry to drop $\sigma_W$ (set $\theta=\sigma_W$) leaving $\alpha_W,\eta_W$; (ii) merge $\alpha_W$ that combine multiplicatively (e.g. $\operatorname{std}(x_\mathrm{attn})\propto\alpha_{W_Q}\alpha_{W_K}$ ⇒ one $\alpha_\mathrm{attn\text-softmax}$ on the operation) and attach all $\alpha$ to non-homogeneous ops unless unary and $k$-homogeneous ($k\ge0$); (iii) use a single global $\eta$, group $\alpha$ across layers, justified by `app:umup_lr_mults`. $\sigma_\mathrm{init}$ grouping criticized because a global $\sigma$ acts linearly on the FFN swish input ($\operatorname{std}(x_\mathrm{swish})\propto\sigma_{W_\mathrm{gate}}$) and quadratically on attention logits ($\operatorname{std}(x_\mathrm{attn})\propto\sigma_{W_Q}\sigma_{W_K}$) [s3:38]; and the relative update size is $\eta_W/\sigma_W$, coupling the two [s3:40].
6. Residual: pre-norm scale growth ⇒ equivalent reparametrization with $a_l^2+b_l^2=1$ and ratio $\tau_l$ preserved (Lemma); then replace $(\alpha_e,\alpha_a,\alpha_f)$ by interpretable ratios $(\alpha_r,\alpha_\rho)$ [sF, sG:112-264].
7. Interpretability [s4:194]: $\alpha_\mathrm{loss\text-softmax}$ defines the (inverse of) softmax temperature for a unit-scaled input; $\alpha_\mathrm{res}$ defines the contribution of residual connections to output scale; $\alpha_\mathrm{res\text-attn\text-ratio}$ the relative attention vs FFN contribution.
8. Search: LR sweep, then 1D sweeps of other HPs in parallel, combine best [s4:220, sA:235-241]; LR-only sweep ("surprisingly effective") because unit scale appears near-optimal [s4:220, s5:24-26].
9. Low precision: µP "only ensures that activations are of order $\Theta(1)$" ignoring constants and weight/gradient scaling [s4:119]; unit scale at all tensors enables a simple cast. Critical tensors identified empirically [s4:123, sA:292-304].

## 7. Empirical claims

Setup [s5:5, sA:5-59]: Llama on WikiText-103, proxy width 256, depth 4, 8192 steps, batch 64, sequence length 256, non-trainable RMSNorm, independent AdamW, under-fitting regime (settings in 4.9). µP and u-µP runs share this code base (the TP5 codebase) [sA:5].

- **Failure modes of µTransfer** (Fig. `fig:experiments:tpv_setup`, [s3:15-33]): (a) TP5 setup (constant LR, many epochs) gives strong transfer; (b) standard Llama setup breaks LR transfer across width; (c) fixed by non-parametric norms and independent weight decay; the dominant effect is a narrower learning basin from non-parametric RMSNorm [sA:68]. Ablation [sA:112-120]: flat basins/poor transfer are due to the combination of larger dataset (<1 epoch) and stronger Llama model.
- **HP interdependence** (Fig. `fig:experiments:transfer_error`, [s5:9-19], mult grids [sA:189-207]): 2D sweeps over every HP pair; HPs not swept are 1, $\eta=2^{-7.5}$ (µP), $2^{1.5}$ (u-µP), $\hat\eta_\mathrm{emb}=2^4$ (µP) [sA:191]. Average transfer error: µP 0.03, u-µP 0.005. µP couplings visible e.g. $(\hat\eta_\mathrm{emb},\sigma_\mathrm{init})$ and $(\eta,\alpha_\mathrm{attn})$ [sA:193, 198]. The paper notes the difference may also be influenced by the flatness of the optimum [sA:193].
- **HP search** (Fig. `fig:fig1`(a), [s5:21-31], [sA:231-243]): random search 339 runs on the width-256 proxy vs independent search (LR sweep 9 runs; 1D sweeps 330 runs; combine 6 runs). Claims: for u-µP the LR-sweep phase alone reaches near-optimal loss; µP needs non-LR HPs swept; µP's "combined mults" phase causes the loss to spike due to HP dependencies.
- **Transfer** (Fig. `fig:fig1`(b), `fig:lr_transfer`, `fig:experiments:hp_transfer_over_width`, [s5:35-49], [sA:249-277]): optimal LR constant across width for u-µP (best LR at width 256 ~ optimal at 4096); small drift with steps and batch size, larger with depth; optimal non-LR HPs ≈ constant across width and close to 1; µP's $\hat\eta_\mathrm{emb}$ and $\sigma_\mathrm{init}$ transfer poorly; u-µP width 2048 matches µP width 4096. For steps, batch size, depth transfer all HPs are 1 except LR; reducing steps fixes warmup at 2000 steps and decays to 10%; LR grid step $2^{1/2}$, 3 runs per point; shaded 95% CI of the mean [sA:251-252, s5:61]. Sequence length transfer (Fig. `lr_transfer_over_seqlen`, [sA:254-258]): u-µP better and more consistent than µP. Depth is the least reliable axis; recommendation: proxies differ mostly in width, moderately in steps and batch size, least in depth [s5:40, sC:22].
- **Embedding LR** (Fig. `fig:umup:emb_lr_rule`, [s4:197-214]): constant embedding LR rule leads to poor transfer of $\hat\eta_\mathrm{emb}$ across width; rule $1/\sqrt{\fanout}$ keeps it constant; the new rule attains at width 2048 the loss the constant rule attains at 4096.
- **Per-tensor LRs** (Fig. `fig:additional_experiments:lr_mults`, [sA:178-187]): at the u-µP width-256 optimum with global LR $2^{1.5}$, per-tensor LR multipliers $\eta_W$ give little gain (tuning embedding is the most promising).
- **Setup validation** [sA:122-173]: repeated data (WikiText-103 up to 4 epochs vs SlimPajama <1 epoch) does not change basins; shortening warmup narrows basins without changing the optimum at 8192 steps; cosine decay to 0 vs 10% gives slightly better results for large LRs, minimal effect on transfer.
- **Numerics** (Figs. `numerics:scale`, `rms_during_training`, `scale_scaling`, [s5:65-100], [sA:292-325]): u-µP tensors start with RMS near 1 and remain in E4M3 range after training; µP gradients/weights have low RMS (FP8 underflow risk); scale growth of critical tensors (attention out projection input, FFN down projection input, decoder weight); main driver of end-training RMS is LR (explodes to the right of the optimal LR basin), stable as width, depth, steps, batch size increase. Proof of concept: FP8 u-µP model, 8k steps, HPs from the proxy, small degradation vs FP32; critical tensors can be `E5M2`, gradients `E4M3` at that scale [s5:73].
- **Large scale** [s5:105-117], `tab:large_scale_experiment_defaults`: 1B, 3B, 7B u-µP models on 300B SlimPajama tokens, FP8 vs BF16 vs SP baseline (Pythia init, Llama-3 LR scheme scaling inversely with width, 3e-4 at 7B). Independent search on the proxy (8 layers, width 512 noisy; width 1024 clearer): important HPs $\eta$ and $\alpha_\mathrm{res\text-attn\text-ratio}$; optimum $\eta=2^{3.5}$, $\alpha_\mathrm{res\text-attn\text-ratio}=2^{-2.0}$; other HPs at default 1. All FP8 runs converge with no significant loss degradation vs BF16; u-µP has a higher loss than SP for most of training that catches up late. Large runs needed "lightweight dynamic re-scaling" of two operations [sC:29].
- **0-shot results at 7B**, `tab:eval_results` [s5:162-176] (Scheme | Format | MMLU | HellaSwag | OpenBook QA | PIQA | TriviaQA | WinoGr; bold = best as printed):

| Scheme | Format | MMLU | HellaSwag | OpenBook QA | PIQA | TriviaQA | WinoGr |
|---|---|---|---|---|---|---|---|
| SP | BF16 | 29.6 | 52.4 | 27.8 | 76.5 | 22.2 | 63.3 |
| u-µP | BF16 | 29.0 | **53.4** | **31.6** | 77.1 | **23.4** | 63.7 |
| u-µP | FP8 | **31.2** | **53.4** | 29.6 | **77.6** | 21.3 | **65.7** |

- **HP sweep literature** (`table:mup_hps`, Section 4.9): sweeps use 64-400 runs; the paper argues µP HP dependencies make random search necessary [s2:84].
- **Matmul throughput** [sK:21]: scaled vs unscaled matmul on H100 PCIe loses 30% (FP8), 20% (FP16), 10% (FP32) utilization in a naive PyTorch implementation; recoverable for FP8 by passing the scale as the scale of one input tensor; `torch._scaled_mm` always computes amax [sK:23].
- **Depth growth of attention-output scale** (Fig. `fig:acts-grads-rms`, [sL:11-21]): in a unit-scaled 4-layer width-256 Llama only attention outputs after the first layer are not unit-scaled; with all multipliers 1 and $1/d$ attention scaling, attention probabilities are effectively uniform and causal masking gives a running mean along the sequence (correlated tokens), so variance grows with depth; skip-stream variance grows and final-norm Jacobian rescales gradients. Left to future work.
- Experiments are Llama-only, no seeds count stated beyond "3 runs for each point" in the LR-transfer grids [sA:252].

## 8. Reference code pointers

- Library: `https://github.com/graphcore-research/unit-scaling` (PyTorch, `unit_scaling.functional` with ops per `tab:ops_compendium`; parameters tagged by `mup_type` ("bias", "norm", "weight", "output") via an extended `torch.nn.Parameter`; the library applies the LR rules of `table:mup_umup_schemes` as a pre-optimizer transformation modifying each parameter's LR; a demo notebook at `.../examples/demo.ipynb`) [sD:3-13]. Large-scale training code `https://github.com/Aleph-Alpha/scaling` and checkpoints `https://huggingface.co/Aleph-Alpha` [s5:105 footnote]. The library makes constraint selection an explicit step with defaults (weight gradients are generally cut-edges, so unconstrained) [sD:11]; default constraint `"to_output_scale"` preserves the forward-pass scale and equalizes forward and backward scales [sD:47].
- `[code:umup_example.py:1-8]`:
```python
import unit_scaling as uu
import unit_scaling.functional as U

model = uu.Linear(20, 10)
opt = uu.optim.AdamW(model.parameters(), lr=1.0)
opt.zero_grad()
U.mse_loss(model(input_), target).backward()
opt.step()
```
- `[code:umup_extension_hardtanh.py:1-12]`:
```python
import torch
from math import e, erf, pi, sqrt
from unit_scaling.constraints import apply_constraint
from unit_scaling.scale import scale_fwd, scale_bwd

def hardtanh(x, constraint="to_output_scale"):
    y_scale = 1 / sqrt(1 - sqrt(2/(pi*e)))
    grad_scale = 1 / sqrt(erf(1/sqrt(2)))
    y_scale, grad_scale = apply_constraint(constraint, y_scale, grad_scale)
    x = scale_bwd(x, grad_scale)
    y = torch.nn.functional.hardtanh(x)
    return scale_fwd(y, y_scale)
```
  Pattern [sD:37-41]: (1) compute forward and backward scales independently from unit-scaled Gaussian inputs; (2) apply the optional constraint with `apply_constraint`; (3) `scale_bwd` on inputs, `scale_fwd` on outputs.
- `[code:umup_testing_hardtanh.py:1-5]`:
```python
x = torch.randn(2**20, requires_grad=True)
y = hardtanh(x, None)
y.backward(torch.randn_like(y))
assert abs(y.std() - 1) < 0.01
assert abs(x.grad.std() - 1) < 0.01
```
- `[code:base_shapes.py:1-7]` (the `mup` library base-shape usage criticized in [s3:48-51]):
```python
import mup

proxy_model = MupModel(d_model=128, ...)       # proxy width
base_model = MupModel(d_model=256, ...)        # base width
mup.set_base_shapes(proxy_model, base_model)   # re-initialize proxy_model
```
- `[code:scaled_matmul.py:1-7]` (per-tensor-scaled FP8 matmul pseudocode, [sJ:50]):
```python
a = scale(A)
b = scale(B)
A = to_fp8(A / a)
B = to_fp8(B / b)
C = (a * b) * matmul(A, B)
```
- Unit-scaled op unit test: random inputs and gradients, `constraint=None` allows independent forward and backward scaling [sD:47].
- Application recipe [sC:13-30]: (1) replace ops and optimizers with u-µP versions, unit-variance init, Adam(W) with the scaling rules of Section 4.2 (reference to `sec:umup:emb_lr_rule`); (2) pick HPs from `table:hp_sets` ("We recommend the extended set, though a basic LR sweep can be effective"); (3) choose proxy config (width most reliable, steps/batch size moderate, depth modest; keep warm-up steps constant and always decay to the same final LR when varying steps); (4) independent HP search; (5) train the target model, FP8 by casts on matmul inputs.
- Unit Scaling application steps [sE:71-76]: scale parameter inits to zero mean unit variance; replace operations with unit-scaled equivalents (loss, matmuls, residual-adds especially); constrain scales of ops that must have equal forward/backward factors; place `.to(fp8)` casts on matmul inputs.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, output-layer backward factor.** The body text says the output layer's backward scaling is "the desired $\leftarrow1/\sqrt{\fanin}$ factor" [s4:29], whereas the Table footnote ‡ says "$1/\sqrt{\fanout}$ scaling in the backward pass" [s4:65], and the matmul rule has $\beta_x=1/\sqrt{\fanout}$ for the input gradient [sB:18] (the input gradient contracts over fan-out, [sE:78]). Recompute: $\nabla_x=\nabla_yW^\top$ contracts over fan-out, so unit std needs $1/\sqrt{\fanout}$. The footnote and `tab:ops_compendium` are right and the text has a slip. Also [sF:91] writes $\sum_{i=0}^{l}$ where $\sum_{i=0}^{L}$ is meant.
2. **VERIFIED, undefined symbol.** $s$ appears in `tab:ops_compendium` for attention ($\sqrt{\log(s)/s}$, [sB:27, 96]) and for softmax_xent ($\beta=s/\sqrt{s-1}$, [sB:53]) and is not defined in any included section (grep for `s =`/"sequence length" finds only the experiment tables). It is presumably sequence length for attention and vocabulary size (number of classes) for the loss; not stated.
3. **VERIFIED, HP-name inconsistencies.** (i) The attention HP is $\alpha_\mathrm{attn}$ in `tab:ops_compendium` [sB:25-27] but $\alpha_\mathrm{attn\text-softmax}$ in the text and `table:hp_sets` [sB:90, s4:164]. (ii) The u-µP search ranges/defaults in `tab:experiment_defaults` list $\alpha_\mathrm{output}$, $\alpha_\mathrm{attn}$, $\alpha_\mathrm{residual}$, $\alpha_\mathrm{residual\text-attn\text-ratio}$ [sA:40-41, 50-54], but `table:hp_sets` for u-µP has $\alpha_\mathrm{ffn\text-act},\alpha_\mathrm{attn\text-softmax},\alpha_\mathrm{res},\alpha_\mathrm{res\text-attn\text-ratio},\alpha_\mathrm{loss\text-softmax}$ and no $\alpha_\mathrm{out}$ [s4:157-170]. The sweep lists contain $\alpha_\mathrm{output}$ but no $\alpha_\mathrm{loss\text-softmax}$, and the paper does not say they are the same HP. SUSPECTED (our reading): $\alpha_\mathrm{output}=\alpha_\mathrm{loss\text-softmax}$ and $\alpha_\mathrm{attn}=\alpha_\mathrm{attn\text-softmax}$.
4. **VERIFIED, notation slip in proof.** The base case of the Lemma proof writes $\tau_l$ [sF:101] where $\tau_1=r_1/r_0$ is meant (the preceding line [sF:99] says so).
5. **SUSPECTED, meaning of "depth".** Table 2's residual column uses $1/\sqrt{\depth}$ and the appendix writes the branch multiplier as $\alpha/\sqrt{L/2}$ where $L$ counts residual branches (attention and FFN alternate, [sG:144, sF:19, sF:129-136]); with "Depth 4" in `tab:experiment_defaults` [sA:19] this is consistent only if $\depth=L/2$ = number of Transformer blocks. The paper never states this.
6. **VERIFIED, cosmetic.** `\log_interpolate`'s first argument is named $\alpha$ [sB:100], colliding with the op scale $\alpha$ of the same table; "$k$-homogeneous for $k\ge0$" [s4:183, sG:3] vs "$k>0$" [sG:14] for propagating scale (0-homogeneous ops annihilate scale rather than propagate it, as `tab:scale_prop` says [sG:30]). "Table A.2" in the `tab:ops_compendium` caption refers to the Unit Scaling paper.
7. **SUSPECTED, "u-µP width 2048 matches µP width 4096" vs embedding-rule claim.** [s5:44] compares u-µP 2048 with µP 4096; [s4:201] says the same loss at 2048 vs 4096 for the new vs the constant embedding rule. Both may hold, but the second concerns two embedding rules, not two schemes; attribution of the improvement "primarily" to the embedding LR rule [s5:44] is not isolated by an ablation of the other differences.
8. **SUSPECTED, abc-symmetry scope.** The symmetry is stated for Adam without caveat [s2:34]; it is exact only in real arithmetic with $\epsilon\to0$ (our reading: `eq:abc_symmetry` shifts the update scale by $1/\theta$ and a finite Adam $\epsilon$ is not scaled). The symmetry statement does not mention $\epsilon$.

### 9b. Discrepancies between this paper and our files

Compared against `docs/research/u_mup.md` and `tests/references.py` (`U_MUP`, lines 31-36). Both match the paper's rules except as listed.

1. **Gauge of the µP row in `tests/references.py` vs `table:mup`.** `TP5_TABLE3` (references.py:20-25) records output init std $n^{-1}$, multiplier 1, Adam LR $n^{-1}$; this paper's `table:mup` has output ($A,B,C$) = ($1/\fanin$, $1$, $1$) [s2:53-57]; they are related by $\theta=1/n$ in the abc-symmetry [s2:34-38] ($A\theta=n^{-1}$, $B/\theta$, $C/\theta$: $n^{-1}/n^{-1}=1$), so they agree (not a mismatch). Hidden ($1$, $n^{-1/2}$, $n^{-1}$) and input ($1,1,1$) agree directly.
2. `tests/references.py:81-85` `U_MUP`: input multiplier $1$, hidden $n^{-1/2}$, output $n^{-1}$, hidden `unit_adam_lr` $n^{-1/2}$, output $1$, input $n^{-1/2}$ — all match `table:mup_umup_schemes` [s4:52, 56] (input $1/\sqrt{\fanout}$ with fan-out = width). It does not record the output backward factor ($1/\sqrt{\fanout}$, footnote ‡ [s4:65]) nor init std (all 1, [s4:54]).
3. `docs/research/u_mup.md:36-41, 47-49, 52-56` (tables): every cell matches `table:mup` [s2:53-57] and `table:mup_umup_schemes` [s4:45-56], including footnotes (note lines 58-61 ↔ [s4:61-65]).
4. `docs/research/u_mup.md:59, 70` (output backward factor $1/\sqrt{\text{fan-out}}$): follows footnote ‡ [s4:65]; the paper's body text says $1/\sqrt{\fanin}$ [s4:29] (9a item 1). Our note is consistent with the matmul rule [sB:18], not with the body text.
5. `docs/research/u_mup.md:32` ("exact for Adam only when ε→0") and `:270-271` add a caveat the paper does not state [s2:34] (9a item 8). Not a contradiction.
6. `docs/research/u_mup.md:80-88` (attention and gated-SiLU factors): match [sB:21-27, 30-36, 95-97, 113-116]. The note's attribution of $s$ as sequence length (line 82) and vocabulary size (line 92) is the note's own reading (9a item 2).
7. `docs/research/u_mup.md:243` states the optimal LR is constant "across widths 128→4096"; the TeX states the proxy width 256 scaled up to 4096 [sA:18] and the transfer figure uses width 256 as the proxy [s1:8]; 128 is not in the text (it may be in the figure). `:247` (steps 4k-32k, batch 32-256, depth 1-16) is figure-only in the TeX and not verifiable from it.
8. `docs/research/u_mup.md:64-66` calls the intermediate scheme "Table 11"; the TeX uses the label `table:mup_to_umup_1` [sI:10] and printed numbers are not in the source. Contents match [sI:18-22].
9. `docs/research/u_mup.md:253-254` (Fig. 2: TP-V setting shows transfer; Llama breaks it; non-parametric norms + independent WD restore it) matches [s3:28]; `:259` ("μnit Scaling uses c_emb = 1") and `tests/references.py:149-153` (`KNOWN_DISAGREEMENTS`: "muS also uses a constant") are claims about another paper, not checkable here.
10. `docs/research/u_mup.md:7` (arXiv date "10 Jan 2025", "Venue not stated in the PDF") cannot be checked from the TeX; the TeX uses the NeurIPS 2024 style with the `preprint` option [main:8].

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`u_mup/arXiv/sections/4_the_unit-scaled_maximal_update_parametrization.tex`:

```tex
& \multicolumn{2}{c}{\multirow{2}{*}[-0.2em]{ABC-multiplier}} & & Weight Type \vspace{0.2em} & & \multirow{2}{*}[-0.2em]{Residual} % [s4:40]
\\\cline{4-6} % [s4:41]
\rule{0pt}{1em} & & & Input & Hidden & Output & % [s4:42]
\\ % [s4:43]
& parameter\textsuperscript{†} & ($A_W$) & $1$ & $\frac 1 {\sqrt{\fanin}}$ & $\frac 1 {\fanin}$\textsuperscript{‡} & $\frac 1 {\sqrt{\depth}}$\textsuperscript{*} % [s4:52]
\rule{0pt}{1.2em}\\[0.75em] % [s4:53]
\textbf{\umup} & initialization & ($B_W$) & $1$ & $1$ & $1$ & --- % [s4:54]
\\[0.65em] % [s4:55]
& Adam LR & ($C_W$) & $\eta \, \frac 1 {\sqrt{\fanout}}$ & $\eta \, \frac 1 {\sqrt{\fanin}}$ & $\eta$ & $\frac 1 {\sqrt{\depth}}$\phantom{\textsuperscript{*}} % [s4:56]
\\[0.25em] % [s4:57]
```

`u_mup/arXiv/sections/B_additional_unit_scaled_ops.tex`:

```tex
$\operatorname{attention}(q,k,v)=$ % [sB:21]
& % [sB:22]
$\alpha=\beta_q=\beta_k=\beta_v =$ % [sB:23]
\\ % [sB:24]
$\quad \mathrm{softmax}\left(\alpha_{\mathrm{attn}} \,d_{\mathrm{head}}^{-1}\, (q k^\top)\, \odot c_\textrm{mask}\right) v$ % [sB:25]
& % [sB:26]
$\quad 1/ \operatorname{log\_interpolate}\Bigl(\frac{1}{1 + \frac{4 d_{\mathrm{head}}}{\alpha_{\mathrm{attn}}^2}}, 1, \sqrt{\frac{\log(s)}{s}}\Bigr)$ % [sB:27]
```
