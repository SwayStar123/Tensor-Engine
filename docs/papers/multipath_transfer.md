# Hyperparameter Transfer Laws for Non-Recurrent Multi-Path Neural Networks

arXiv 2602.07494v2 · Shenxi Wu, Haosong Zhang, Xingjian Ma, Shirui Bian, Yichi Zhang, Xi Chen, Wei Lin · source: references/papers/multipath_transfer/icml2026.tex (main file; it `\input`s only `math_commands.tex`, macros)

Anchor convention: `[m:N]` = line N of `icml2026.tex`. Commented-out text (an older experiments section [m:642-928], an older conclusion [m:1112-1133], extra ResNet/ImageNet appendices [m:2794-2925]) is not transcribed.

## 1. Scope and setting

- Claim: CNNs, ResNets and Transformers share a leading-order depth law $L^{-3/2}$ for one base learning rate, $L$ = an architecture-dependent "effective depth" [m:118-129].
- "Non-recurrent multi-path": feedforward computation graphs with multiple parallel paths and branch aggregation (skips; attention and FFN branches) [m:242-248].
- Optimizer in the theory: one (S)GD step at initialization with one base $\eta$, $\theta^+=\theta-\eta\nabla_\theta\mathcal L_{\mathcal B}$ [m:401-409]. Adam and Muon are future work [m:1172-1174]; Adam appears only in ablations [m:1104-1105].
- Scaling axis: depth only. Width, boundary and batch terms enter only as prefactor corrections (CNN) [m:512-535]. No rule for width, batch size, duration, heads, vocabulary, $\epsilon$ or weight decay.
- Status: the CNN, ResNet and Transformer results are stated as propositions with appendix proofs resting on weak-dependence assumptions [m:1700-1707, 2143-2170, 2355-2421]; experiments are one-epoch LR grid searches [m:936-950].

## 2. Notation and definitions

- **Effective depth** $L$: the number of "sequential update-bearing units along the input–output backbone after contracting fixed local branch templates" [m:280-283]. An affine or convolutional map plus pointwise nonlinearity is one unit; each residual aggregation is one unit; fixed $O(1)$ structure inside a branch is absorbed; reshaping, pooling, concatenation and normalization add none [m:283-290].
  - MLP/CNN: $z^{(\ell)}=W^{(\ell)}\sigma(z^{(\ell-1)})$, $\ell=1..L$ [m:309-317].
  - ResNet: $L_\text{Res}=m+K$, $m$ plain units (stem and head count here), $K$ residual blocks, along the minimal path [m:571-581].
  - Transformer: a block is two units (attention, FFN), $L_\text{tr}=2D+O(1)$ for $D$ blocks [m:385-390].
- $q:=\mathbb E[\sigma'(Z)^2]$, $Z\sim\mathcal N(0,1)$; ReLU $q=1/2$ [m:298-300].
- $S_\ell(\eta):=\mathbb E[(\Delta_Bz^{(\ell)}_i(x))^2]$, the linearized one-step pre-activation change [m:417-443].
- **Arithmetic-mean μP (AM-μP)**: $\bar S=\frac1L\sum_{\ell=1}^LS_\ell$; $\eta^\star$ is defined by $\bar S(\eta^\star)=1$ [m:462-469]. Layers need not have equal $S_\ell$ [m:478-481].
- $f\propto g$: $f/g\to\kappa\in(0,\infty)$ [m:168].

## 3. Assumptions

- Stride 1, homogeneous channels/grid/kernel, circular padding in the main CNN derivation [m:319-342].
- Mean-field pre-activations $O(1)$; gates asymptotically independent of tangent products [m:300-307, 2143-2170].
- CNN second term: $A^{(\ell)}=O(\eta^2\ell^2)$ by "weak-correlation/diagonal-dominance bounds (the same heuristic used in the sequential analysis)" [m:1692-1710].
- Loss in the proofs: MSE $\frac1{2M_{L+1}}\|z^{(L+1)}-y\|^2$ with $\mathbb Ey=0$, independent of the network [m:1489-1496]; the experiments' cross-entropy is argued to change only the prefactor [m:2958-2989].
- **LayerNorm-stabilized tangent propagation** (`ass:tr-branch`): for directions in units $\le h$, $\mathbb E[\frac1n\langle\Phi_{\ell:h}v_1,\Phi_{\ell:h}v_2\rangle\mid\mathcal F_h]=\rho_{\ell:h}\frac1n\langle v_1,v_2\rangle+r_{\ell:h}$ with $0<c_\Phi\le\rho_{\ell:h}\le C_\Phi$ uniformly in depth, $|r|\le\varepsilon_n\|v_1\|\|v_2\|/n$, and negligible overlap variance [m:2371-2421].

## 4. Rules / parameterization tables

One rule, one global rate: $\eta(L)=\eta(L_0)\,(L/L_0)^{-3/2}$ [m:1140-1145], calibration to be kept within one optimizer and schedule family [m:1170-1172].

| Parameter | Init variance | Forward multiplier | SGD lr |
|---|---|---|---|
| MLP/CNN weights, CNN linear head [m:302-307, 341] | $1/(q\,\text{fan\_in})$ | none stated | base $\eta=\kappa L^{-3/2}$ [m:512-535] |
| Plain units, stem, head of a ResNet [m:366, 583] | $1/(q\,\text{fan\_in})$ | none stated | base $\eta=\Theta(L_\text{Res}^{-3/2})$ [m:598-602] |
| ResNet residual-branch weights [m:359-365] | $1/(q\,K\,n_\text{in})$ ("equivalently" fan-in init with branch weights scaled by $K^{-1/2}$) | see note | same base $\eta$ |
| Transformer attention, FFN, patch projections [m:392-393, 620-633] | fan-in; **no depth factor** | none stated | base $\eta=\Theta(L_\text{tr}^{-3/2})$ |
| Positional embedding, class token; LayerNorm [m:394-395] | small truncated normal; unit gain, zero bias | — | same base $\eta$ |

Note: the ResNet experiment says branch conv weights are "multiplied by $1/\sqrt K$" [m:1052].

Not specified: any per-parameter lr, width factor, output-head multiplier, $\epsilon$, weight decay, momentum or Adam rule.

## 5. Propositions, lemmas, corollaries

- **AM uniqueness** (A1): permutation invariance, scale equivariance, merge consistency (groups replaceable by copies of their mean) and $\mathcal M(c,..,c)=c$ force the arithmetic mean [m:1330-1367]. Geometric and harmonic means are argued against [m:1388-1422].
- **Prop. CNN** (`prop:cnn-lr`): $\eta_\star=\kappa L^{-3/2}\big(1+O(\max_\ell 1/C_\ell+\max_\ell\text{bdry}(\Lambda_\ell,\mathcal K_\ell)+1/B)\big)$ [m:512-535]; proof [m:1433-1985]; stated for any pointwise $\sigma$, while the overlap lemma used assumes ReLU [m:1513].
- **Prop. ResNet** (`prop:resnet-lr`): $\eta_\star(L_\text{Res})=\Theta(L_\text{Res}^{-3/2})$ [m:591-605]; proof [m:1988-2236].
- **Prop. Transformer** (`prop:tr-lr`): $\eta_\star(L_\text{tr})=\Theta(L_\text{tr}^{-3/2})$ under §3's assumption [m:619-636]; proof [m:2239-2612], post-norm, pre-norm "analogous" [m:2590-2610].
- **Top-layer reduction** (`lem:cnn-top-reduction`, ReLU, circular): $\mathbb E[T_h(\mu_1,\mu_2)\mid z^{(\ell)}]=T_\ell(\mu_1,\mu_2)$ for $h>\ell$, $T_h=\frac1{M_h}\sum_a\partial_{\mu_1}z^{(h)}_a\partial_{\mu_2}z^{(h)}_a$ [m:1499-1592]. Proved.
- **A/B split** (`lem:cnn-ab`): $\mathbb E(\Delta z^{(\ell)}_a)^2=A^{(\ell)}+B^{(\ell)}$, $B^{(\ell)}=\sigma_y^2\,\mathbb E\sum_{\mu_1,\mu_2}\eta_{\mu_1}\eta_{\mu_2}\partial_{\mu_1}z^{(\ell)}_a\partial_{\mu_2}z^{(\ell)}_aT_{L+1}(\mu_1,\mu_2)$ [m:1623-1676].
- Padding, mini-batch ($\mathbb E\bar\xi\bar\zeta=\mathbb E\xi\,\mathbb E\zeta+\mathrm{Cov}/B$) and finite-channel ($O(1/C)$) lemmas [m:1782-1976]; a remark: if the mean-gradient term vanishes, the prefactor "may acquire a $\sqrt B$ dependence" [m:1877-1884].
- **Residual recursion** (`lem:resnet-scaling`): for $z^{(\ell)}=z^{(\ell-1)}+W^{(\ell)}\sigma(z^{(\ell-1)})$, $\mathrm{Var}W=c/(Kn)$: $\mathbb E[T_\ell\mid\mathcal F_{\ell-1}]=T_{\ell-1}+\frac cK\tilde T_{\ell-1}$ ($\tilde T$ = gated overlap) [m:1998-2117]; so the propagation factor is $(1+cq/K)^\ell\le e^{cq}$ [m:2173-2195].
- **LayerNorm Jacobian**: $\|J_\text{LN}\|_\text{op}\le2\gamma_\text{max}/s(x)$ [m:2262-2330].

## 6. Derivation logic

1. Sum over parameter pairs in layers $h_1,h_2\le\ell$: "the same overlap-counting argument as in the sequential case" gives $B^{(\ell)}=\kappa_0\eta^2\sum_{h_1,h_2\le\ell}\min\{h_1,h_2\}=\Theta(\eta^2\ell^3)$ [m:1713-1740]. The counting itself is not derived in this source.
2. $A=O(\eta^2\ell^2)$ is subleading, so $\bar S=\Theta(\eta^2L^3)$ and $\eta_\star=\Theta(L^{-3/2})$ [m:1700-1769].
3. ResNet: propagation across a residual block is an $O(1)$ factor, so "the same decomposition" keeps $\Theta(\eta^2K^3)$ [m:2207-2229]; mixed backbones replace $K$ by $m+K$ [m:2231-2236].
4. Transformer: the bounded $\Phi_{\ell:h}$ changes overlaps only by constants, so again $\Theta(\eta^2L_\text{tr}^3)$ [m:2523-2586].

## 7. Empirical claims

- CIFAR-10/100 and an ImageNet subset; CNN, ResNet, ViT; $\eta^\star$ = one-epoch training-loss minimizer of a log grid; fit $\log_{10}\eta^\star=\beta_0+\alpha\log_{10}L$, three seeds, weighted; cross-entropy [m:936-950]. SGD without momentum [m:971, 1018].
- Baselines (CIFAR-10 / CIFAR-100 / ImageNet): CNN $-1.339/-1.392/-1.329$; ResNet $-1.435/-1.355/-1.567$; ViT (Post-LN) $-1.441/-1.371/-1.178$ [m:969-987].
- ResNet experiment: $L$ = number of residual blocks ($3\times3$ conv, 64 channels) [m:1052].
- Ablations: CNN GELU $-1.379$, Adam $-1.207$; ResNet BatchNorm $-1.701$, dropout $-1.568$, Adam $-1.269$; ViT ImageNet Pre-LN $-1.131$ [m:2626-2650].
- CNN kernel sizes 3/4/5: $\hat\alpha\in\{-1.74,-1.44,-1.46\}$ [m:2673-2677]; ViT widths 288/384/480, epochs 1-3: $-1.207$ to $-1.647$ [m:2691-2713]; audio sweep $-1.578$ [m:2756-2776].
- GELU's slightly steeper fit is attributed to finite depth/width corrections under He variance ($\mathbb E\phi'(Z)^2\approx0.456$) [m:2926-2955].
- Zero-shot (ViT/CIFAR-10, source $D_0=12$, three epochs): median log-LR error $0.314\to0.057$ decades; lower loss than unscaled transfer on 6/7 depths [m:2715-2754].

## 8. Reference code pointers

None: the source links no repository.

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies

1. **VERIFIED: the ResNet law is $K^{-1}$, not $K^{-3/2}$, for the paper's own model** (fixed $m$).
   - Step that fails: the proof [m:2211-2229] does no overlap count for residual blocks. It takes the sequential $\Theta(\eta^2K^3)$ (from $\sum\min\{h_1,h_2\}$, [m:1713-1740]) and carries it over because Corollary `cor:resnet-r-factor` [m:2172-2195] changes the propagation of $T_\ell$ only by $O(1)$. That corollary bounds the mean $\mathbb E[T_\ell]$; it does not give the count.
   - Recomputation: one SGD step gives $\Delta z^{(\ell)}=-\eta\sum_{h\le\ell}\|\sigma(z^{(h-1)})\|^2J_{\ell h}J_{\ell h}^\top g_\ell$, $J_{\ell h}=\partial z^{(\ell)}/\partial z^{(h)}$, $g_\ell=\partial\mathcal L/\partial z^{(\ell)}$. With $\mathrm{Var}W=c/(Kn)$ [m:2008-2014] the Jacobians' spread stays bounded uniformly in depth (our premise, stronger than the corollary's mean bound), so each of the $\ell$ terms is $\Theta(\eta)$ per entry. Every term has a non-negative product with $g_\ell$, so they do not cancel: $S_\ell=\Theta(\eta^2\ell^2)$, $\bar S=\Theta(\eta^2K^2)$, $\eta_\star=\Theta(K^{-1})$.
   - Probe (`experiments/multipath_resnet_lr.py`, exact linearized step; ReLU, $c=2$, one input, MSE$/2n$, $n=2048$, $K=4,8,16,32,64,128$, seeds 0-2): local exponents of $\bar S^{-1/2}$ are $-1.25,-1.24,-1.02,-1.03,-0.97$; label part of the gradient alone $-1.18,-1.13,-0.98,-0.99,-0.98$. Control, plain linear stack, label part ($n=1024$, $K\le64$, 32 seeds): $-1.20,-1.38,-1.44,-1.51$, against $-1.22,-1.34,-1.42,-1.46$ from $\bar S\propto$ mean of the $\sum\min$ count.
2. **SUSPECTED: the Transformer law fails for the same reason.** If each unit's own update is $\Theta(\eta)$ and propagation is bounded uniformly in depth (`ass:tr-branch` [m:2371-2421]), the triangle inequality gives $|\Delta z^{(\ell)}|=O(\eta\ell)$, so $\bar S=O(\eta^2L^2)$, with no source for the extra $\ell$ in $\sum\min\{h_1,h_2\}$ [m:2536-2547]. The assumption is an expectation over forward tangent directions and says nothing about the gradients, so this is not a proof.
3. **VERIFIED: a factor $1/M_{L+1}$ is missing from $B$.** $\partial_\mu\mathcal L=\frac1{M_{L+1}}\sum_tg_t\partial_\mu z_t$ [m:1664-1672] and $\mathbb E[y_ty_s]=\sigma_y^2\delta_{ts}$ give $\sigma_y^2T_{L+1}/M_{L+1}$; the lemma has $\sigma_y^2T_{L+1}$ [m:1636-1648].
4. **SUSPECTED: $A=O(\eta^2\ell^2)$ [m:1700-1707] is not negligible.** In a plain ReLU stack ($M_{L+1}=n$) the output (non-label) part of the gradient is 8× the label part in $\bar S$ at $L=4$, more beyond, and grows faster: local exponents of $\eta_\star$ $-1.8$ to $-2.2$ ($n=1024$, $L$ 4..64, 32 seeds) and $-1.54$ to $-3.0$ ($n=2048$, $L$ 4..128, 3 seeds), while the label part is consistent with $-3/2$ (noisy, $-1.2$ to $-2.0$). Finite widths only; same probe (`seq-relu`).
5. **SUSPECTED: the $1+O(1/B)$ correction [m:525-532]** — if the labels of a batch are independent (as noise labels independent of the network would be), the leading label term $B^{(\ell)}$ itself scales as $1/B$, i.e. $\eta_\star\propto\sqrt B$. That is the degenerate case the paper's own remark allows [m:1877-1884] (the label part has zero mean gradient). The source does not say how labels are sampled across a batch.
6. **SUSPECTED: "equivalently" [m:364, 596-598] covers two different SGD runs.** [m:583-586] speaks of "a multiplicative $K^{-1/2}$ scaling on the residual branch" and [m:1052] of weights "multiplied by $1/\sqrt K$". For $w=a\,u$ with SGD on $u$, $\Delta w=-\eta a^2\nabla_w\mathcal L$: a runtime multiplier $K^{-1/2}$ and an init-only $K^{-1/2}$ need base rates differing by a factor $K$. If only the init is scaled the statement is true; the source does not say which the experiments ran.
7. **VERIFIED: ablation mean.** The nine values of [m:2636-2648] average $-1.356$, not $-1.39$ [m:1099].
8. **VERIFIED: "both bringing the exponent closer to $-1.5$"** [m:1108]: baseline $-1.435$ is $0.065$ from $-1.5$, BatchNorm $-1.701$ is $0.201$, dropout $-1.568$ is $0.068$: both are farther.
9. **VERIFIED: depth convention.** ResNet depth is $m+K$ with stem and head in $m$ [m:577-581]; the experiment takes $L=K$ [m:1052]. (The zero-shot table implies $L_\text{tr}=2D+2$, not stated.)
10. **VERIFIED: not width-robust for a fixed output size**, against [m:478]. With fan-in init, a fixed number of classes and one SGD rate, the hidden-layer gradient is $\Theta(n^{-1/2})$ per entry and $\Delta z=-\eta\,g\,\|x\|^2=\Theta(\eta\sqrt n)$.

### 9b. Against our files

- **ResNet $-3/2$: PAPER ERROR** (9a item 1). Under the paper's own model and criterion $\eta_\star\propto K^{-1}$.
- **Open: the measurements.** The measured ResNet exponents ($-1.36$ to $-1.57$ [m:969-987]) sit nearer $-3/2$ than $-1$. They are one-epoch loss-minimising rates [m:936-950], not the maximal-update rate; nothing here shows why the two should differ, so 9a item 1 corrects the derivation and leaves this gap unexplained.
- **The engine gives the corrected law**, as does Depth-μP (`tests/test_depth.py::test_effective_resnet_lr_against_the_multipath_law`). Depth-μP (SGD, $L^{-1/2}$ multiplier, LR $L^0$, effective $a^2\eta=L^{-1}$; `docs/papers/tp6.md:84`) and the engine (SGD on `prenorm_mlp_stack(branch_scale=L^-1/2)`, `tensor_engine/model_zoo/models.py:382`: LR $L^0$; free scale: multiplier $L^{-1}$, LR $L$) give the same effective $L^{-1}$.
- **Plain sequential $-3/2$**: right under its per-coordinate criterion [m:462-469], outside the engine (no plain-stack depth axis, `tests/references.py:164-167`).
- **Transformer $-3/2$** (no branch factor, $\alpha=0$ [m:392-393]): suspected wrong for the same reason, undecided (9a item 2); outside the engine's $\alpha\in[\frac12,1]$.
- **No width comparison.** The paper has one $\eta$ and no per-parameter width factors [m:302-307, 401-409].

Engine comparison (adjudicated 2026-12-24): ResNet law DISAGREES (paper error; the engine gets effective $L^{-1}$); plain-stack and Transformer laws NOT EXPRESSIBLE. Recorded as `MULTIPATH_RESNET` (`tests/references.py`, a known disagreement).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`multipath_transfer/icml2026.tex`:

```tex
\mathrm{Var}\!\left(W^{(\ell)}_{ik}\right)=\frac{c}{K\,n}, % [m:2011]
\eta_\star(K) = \Theta\!\bigl(K^{-3/2}\bigr). % [m:2207]
```
