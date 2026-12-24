# On the Depth Transfer of Neural Optimizers via L-Smoothness
arXiv 2610.14344v1 · Maximilian Wong, Chenyu Xu, Jiajin Li, Yiping Lu · source: references/papers/depth_lsmooth/main.tex (the only TeX document; it `\input`s the macro file `math_commands.tex`)

Anchor convention: `[m:N]` = line N of `references/papers/depth_lsmooth/main.tex`; `[b:N]` = `references.bib`. Dead text: the commented-out paragraphs [m:121], [m:123]. `README.txt` is packaging notes, not paper content.

## 1. Scope and setting

- Networks: abstract residual chains $y_k=y_{k-1}+\alpha f_{W_k}(y_{k-1})$, $k=1..K$, $y_0=x$, loss $l(y_K)$, on normed spaces $(H,\|\cdot\|_H)$ (states) and $(P,\|\cdot\|_P)$ (parameters of one block) [m:147-160]. Branches of any fixed block depth [m:95], [m:259-261]; verified in the appendix for $N$-layer MLP branches [m:831-872] and, by a sketch, normalised-weight attention [m:1093-1103].
- Scaling axis: the number of residual blocks $K$ only, at fixed width and dimensions [m:95], [m:815-816].
- Optimizers: seen as steepest descent under a matrix operator norm $p\to q$: Adam, SignSGD, Lion as $\ell_1\to\ell_\infty$; Muon as $\ell_2\to\ell_2$; row normalisation as $\ell_2\to\ell_\infty$ [m:216-220]. Experiments also use MOGA [m:366] (cited from [b:68-74]; this paper never defines it).
- Proved: depth-independent Lipschitz and smoothness constants of the loss in the max-over-blocks parameter norm (§5). The learning-rate prescription is an argument from those bounds [m:312]; transfer itself is empirical (§7). No infinite width or depth limit, no initialization or layer-correlation assumption [m:95], [m:119].

## 2. Notation and definitions

- $\|W\|_{\rm block}=\max_{1\le k\le K}\|W_k\|_P$, dual $\|G\|_{{\rm block},*}=\sum_k\|G_k\|_{P^*}$ [m:135-143].
- Abstract Residual Network (`def:resnet`): $\alpha=\beta/K$, $\beta=\Theta(1)$ [m:147-160].
- $J_k=I+\alpha\,\partial_yf_{W_k}(y_{k-1})$ [m:327], [m:463]. $s_k^{(j,U_j)}=\nabla_{W_j}y_k[\Delta U_j]$, $h_k^{(j,\ell;U_j,V_\ell)}=\nabla^2_{W_j,W_\ell}y_k[\Delta U_j,\Delta V_\ell]$ [m:540-548].
- $\|A\|_{p\to q}=\sup_{x\ne0}\|Ax\|_q/\|x\|_p$; steepest direction $D^*=\arg\min_{\|D\|_{p\to q}\le1}\langle\nabla f,D\rangle$ [m:216-219].
- Appendix: $H=\mathbb R^d$ with $\|x\|_H=d^{-1/p}\|x\|_p$; parameters in the $(p,{\rm mean})\to(q,{\rm mean})$ norm, $p\le q$, which dominates the $H\to H$ norm [m:799-808].

## 3. Assumptions

- **as1** (`as1`): $\|x\|_H\le C_x$; perturbation directions $\|\Delta U_k\|_P,\|\Delta V_k\|_P\le1$ [m:164-170].
- **as2** (`as2`): constants independent of $K$, for every $k$ [m:171-202]: $f_{W_k}$ $L_f$-Lipschitz in $y$; $\partial_yf_{W_k}$ $M_f$-Lipschitz in $y$; $f_{W_k}(y)$ $C_W$-Lipschitz and $\partial_yf_{W_k}(y)$ $M_{Wf}$-Lipschitz in $W_k$; $\partial_{W_k}f_{W_k}(y)[\Delta U_k]$ $M_{WW}$-Lipschitz in $W_k$; $\|f_{W_k}(y_0)\|_H\le C_f$. $f_k$ twice continuously Fréchet differentiable [m:133]. The $W$ conditions are only needed on $\|y\|_H\le C_y$ (`rem:loc`) [m:820-829].
- **as3** (`as3`): $\|\nabla l(z)\|_{H^*}\le L_J$, $|\nabla^2l(z)[u,v]|\le M_J\|u\|_H\|v\|_H$ [m:206-212].

## 4. Rules

| quantity | rule as stated | anchor |
|---|---|---|
| residual branch multiplier | $\alpha=\beta/K$, $\beta=\Theta(1)$ (figure 1: $\alpha=K_{\rm base}/K$, $K_{\rm base}=2$) | [m:152-155], [m:115] |
| learning rate, any $p\to q$ steepest-descent optimizer (AdamW, Muon, MOGA named) | no depth factor: "a learning-rate scale without an additional depth-dependent curvature correction for updates bounded in the prescribed norm" (the theory "motivate[s]" it) | [m:96-100], [m:312], [m:389] |
| update geometry | one unit-norm direction per block (the unit ball of $\|\cdot\|_{\rm block}$ is a product of per-block balls) | [m:137], [m:250-254] |

Covered parameters are those inside the residual branches (in the MLP case all weights and biases of the branch) [m:836-840]. **Not specified:** Adam $\epsilon$, weight decay, momentum, initialization, embedding / input / output layers, normalisation parameters, width, batch size, duration, heads, experts, vocabulary; plain SGD on the raw gradient; MOGA's $q$.

## 5. Theorems and corollaries (all with proofs unless noted)

- **Theorem 1** (`thm:lipschitz`): under as1-as3 and $\alpha=\beta/K$ there is $L_{\rm Lip}=O(1)$ independent of $K$ with $\sup_{\|\Delta U\|_{\rm block}\le1}|\nabla\mathcal L(W)[\Delta U]|\le L_{\rm Lip}$, hence $\mathcal L$ is $L_{\rm Lip}$-Lipschitz in the block norm [m:288-297]; proof [m:757-767], $L_{\rm Lip}=L_JC_s$.
- **Theorem 2** (`thm:smooth`): likewise $\sup|\nabla^2\mathcal L(W)[\Delta U,\Delta V]|\le L=O(1)$, hence $\|\nabla\mathcal L(W^1)-\nabla\mathcal L(W^2)\|_{{\rm block},*}\le L\|W^1-W^2\|_{\rm block}$ [m:301-310]; proof [m:779-791], $L=M_JC_s^2+L_JC_h$.
- **Cor. forward boundedness:** $\|y_k\|_H\le C_y=e^{\beta L_f}\big(C_x+(L_fC_x+C_f)/L_f\big)$ [m:434-439].
- **Cor. Jacobians:** $\|J_k\|\le1+\alpha L_f$; $\|J_k\cdots J_j\|\le e^{\beta L_f}=C_J$ [m:462-483].
- **Cor. derivative bounds:** as2 bounds $\partial_y,\partial_y^2,\partial_W,\partial_y\partial_W,\partial_W^2$ of $f$ by $L_f,M_f,C_W,M_{Wf},M_{WW}$ [m:496-505].
- **First order:** $\|s_k^{(j)}\|\le C_s/K$, $C_s=C_J\beta C_W$, so $\|\sum_js_K^{(j)}\|\le C_s$ [m:550-557], [m:587-598].
- **Second order:** $\|h_K^{(j,\ell)}\|\le C_{h1}/K^2$ ($j\ne\ell$), $C_{h2}/K$ ($j=\ell$), so $\|\sum_{j,\ell}h_K^{(j,\ell)}\|\le C_{h1}+C_{h2}$ [m:603-615], [m:697-702].
- **Lemmas:** bounded directional first (second) derivatives along a segment give Lipschitz continuity of $f$ (of $\nabla f$ into the dual norm), any matrix norm [m:706-711], [m:724-729].
- **Proposition (MLP)** (`prop:mlp`): $f_{W_k}(y)=\sigma(W^{(N)}\sigma(\cdots\sigma(W^{(1)}y+b^{(1)})\cdots)+b^{(N)})$ satisfies as2 (localised) with $K$-free constants if $\sigma\in C^2$ with $\max\{1,|\sigma(0)|,\sup|\sigma'|\}\le L_\sigma$ and $d^{1/p}\sup|\sigma''|\le M_\sigma$, $N$ fixed, $\|W^{(\ell)}\|\le B_W$, $\|b^{(\ell)}\|_H\le B_b$ [m:831-872]; corollary: Theorems 1-2 hold [m:1043-1049].
- **Proposition (attention)** (`prop:attention`): row- or column-normalised $W_q,W_k,W_v,W_o$ and bounded activations satisfy as2; "proof sketch" by compactness at fixed sequence length and dimensions [m:1093-1103]. Logit scalings quoted from the MOGA paper: $1/d_v$ (row), $d_v^{-\max\{1,2/q\}}$ (column) [m:1076-1085].

## 6. Derivation logic

- Unscaled branches: $\|\delta y_b\|\le(1+C\alpha)^{b-a}\|\delta y_a\|$ grows with $K$; $\alpha=1/K$ gives $e^C$ [m:276-286].
- $K$ sources of size $O(1/K)$; $K$ diagonal second-order terms of size $O(1/K)$, $K^2$ off-diagonal of size $O(1/K^2)$ [m:336-356].
- Learning rate: for $x^+=x+\eta D$ with unit steepest direction, decrease $\eta\|\nabla f\|_*$ against penalty $L\eta^2/2$ gives $\eta^*=\|\nabla f\|_*/L$; a $K$-free $L$ means curvature forces no smaller rate at depth, and **if** the dual gradient norm is also comparable across depth the rates are comparable [m:312].
- Stated limit: the bounds are worst-case and do not explain Depth-μP's $K^{-1/2}$ transfer for single-layer branches [m:424].
- Related work as described: Depth-μP covers block depth 1, CompleteP block depth $\ge2$ [m:231]; Zheng et al. 2026 obtain inverse-depth scaling with depth-free rates from spectral conditions [m:233-236]; modular-norm Props. 4-5 give depth-free bounds [m:243-247].

## 7. Empirical claims

- **Figure 1** [m:112-117]: residual MLPs, two linear layers per branch, CIFAR-10, AdamW / Muon / MOGA: the best rate moves with depth unscaled and aligns with $\alpha=K_{\rm base}/K$. Depths 2-32 (read off the legend). No other setup is given.
- **GPT-2** [m:368-373]: width 256, 4 heads, depths 2-128, OpenWebText, AdamW / Muon / MOGA $p\in\{1.5,2,2.5\}$, batch 256, 1200 steps, warmup then cosine to 10%, peak rate in $\{1,2,4,10,20,40\}\times10^{-3}$. Muon and MOGA pick nearly the same rate at all depths; AdamW's best rate shifts left by a factor 2 at large depth [m:387-389]; validation loss similar [m:1126].
- **ResNet / CIFAR-100** [m:390-395]: BasicBlocks, $K\in\{8,16,32\}$, MOGA $p\in\{1.5,2,2.5\}$, batch 64, 20 epochs, rates $\{0.4,1,2,4,10,20\}\times10^{-3}$. Same best tested rate on training loss [m:412]; on validation loss $K=32$ shifts left and $p=2$ prefers $10^{-3}$ [m:1141-1143].

## 8. Reference code

None linked.

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies

1. **VERIFIED, scope of the theorems: they do not select the exponent 1.** With $\alpha=\beta/K^2$ the same estimates give $\|\sum_js^{(j)}\|\le C_J\beta C_W/K$ and $L_{\rm Lip},L=O(1/K)\subset O(1)$. Both theorems' conclusions therefore hold for any faster decay, and upper bounds on $L$ and $\|\nabla\mathcal L\|_*$ do not fix the depth order of $\eta^*=\|\nabla\mathcal L\|_*/L$ [m:312]. The paper claims sufficiency only [m:95]; "explanation of inverse-depth scaling" [m:98] additionally needs matching lower bounds (non-vanishing per-block effect), which are not proved. For aligned branches ($f_{W_k}(y)=W_k$, scalar, bounded $W$) $\sup|\nabla\mathcal L[\Delta U]|=K\alpha|l'|$, so where $l'$ stays away from 0, $\alpha=O(1/K)$ is also necessary for that bound.
2. **VERIFIED, abstract vs experiments.** The abstract says the GPT-2 and CIFAR-100 ResNet sweeps confirm Muon and MOGA transfer [m:100]; the ResNet experiment runs MOGA only [m:393], [m:401].
3. **VERIFIED, attention logit scale.** The displayed head divides the logits by $\sqrt{d_v}$ [m:1069]; the row-normalised case bounds $q^\top k=O(d_v)$ and needs $1/d_v$ [m:1078-1081] (column: $d_v^{-\max\{1,2/q\}}$ [m:1085]). With $\sqrt{d_v}$ the bound is $O(\sqrt{d_v})$. Immaterial to the depth result (width fixed).
4. **VERIFIED, missing setup.** Figure 1's experiment has no configuration beyond its caption [m:115]; the GPT-2 and ResNet sections never state the residual multiplier used [m:368-412].
5. **SUSPECTED, experiments outside the hypotheses.** as2 needs a twice differentiable branch [m:133] and the MLP proof a $C^2$ activation [m:844]; a standard He et al. BasicBlock ([m:391], [m:393]) has ReLU and batch norm, and its stages change dimensions (no identity skip). Neither is discussed. LayerNorm in GPT-2 is not covered by `prop:mlp` or `prop:attention`, and the paper does not say the GPT-2 runs normalise the attention weights as `prop:attention` requires.

### 9b. Against our files

- **AGREES at $\alpha=1$**: branch $\beta/K=L^{-1}$, and hidden LRs under AdamW and Muon [m:96-100], and sign descent (SignSGD and Lion as the prescribed $\ell_1\to\ell_\infty$ geometry [m:220]), have no depth factor (`tests/test_depth.py::test_depth_free_hidden_lrs_at_the_inverse_depth_branch`).
- **The theorems do not select $\alpha=1$**: they are upper bounds and hold at $\beta/K^2$ too (9a item 1). $\alpha=\frac12$ is not covered (worst case $1/K$ [m:424]); the engine gets $\alpha=1$ from non-laziness plus coherent own updates (`docs/findings.md:542-543`).
- **Not compared.** The paper states no $\epsilon$ or raw-gradient SGD rule; general-$p$ norms have no engine norm kind (`tensor_engine/unit_ball.py:9-10` has entry, line, spectral).

Engine comparison (adjudicated 2026-12-24): AGREES (branch $L^{-1}$, depth-free LRs). Recorded as `DEPTH_LSMOOTH_LR` and `DEPTH_COHERENCE_CLAIMS["DEPTH_LSMOOTH", "multiplier"]` in `tests/references.py`.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`depth_lsmooth/main.tex`:

```tex
\alpha = \frac{\beta}{K}, \qquad \beta = \Theta(1). % [m:154]
inequality, our bounds motivate a learning-rate scale without an additional % [m:96]
depth-dependent curvature correction for updates bounded in the prescribed % [m:97]
norm. This provides a geometric explanation of inverse-depth residual scaling % [m:98]
and its application to the operator-norm geometries associated with AdamW, % [m:99]
Muon, and MOGA. Learning-rate sweeps on GPT-2 (depths 2--128) and CIFAR-100 ResNets (8--32 residual blocks) confirm that \textrm{Muon} and \textrm{MOGA} exhibit stable learning-rate transfer under these prescriptions, with a common optimal rate across a 64-fold increase in depth. % [m:100]
Under \cref{as1,as2,as3} and \(\alpha=\beta/K\), \(\beta=\Theta(1)\), there exists \(L=O(1)\), independent of \(K\), such that % [m:302]
```
