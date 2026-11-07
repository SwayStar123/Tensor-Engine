# Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales
arXiv 2512.05620v2 · Shikai Qiu, Zixi Chen, Hoang Phan, Qi Lei, Andrew Gordon Wilson (NYU) · source: references/papers/precond_transfer/main.tex (single file; the only `.tex`, uses `neurips_2025` [final] style [L:19], no `\input` of content files; `00README.json` and the `.bbl` are `main`'s)

Anchor convention: `[L:N]` = `[tex: main.tex:N]`, relative to `references/papers/precond_transfer/`. Lines starting with `%` in the TeX are commented out and are not part of the paper; they are not transcribed. Paper labels are given as `label`.

## 1. Scope and setting

- Layer-wise analysis for an $L$-layer MLP $x_\ell=\phi(W_\ell x_{\ell-1})$ with scalar input and output [L:327-332], claimed to carry over to "more general architectures consisting of linear layers and element-wise non-linearities, modulo a minor modification for the $1/d_\mathrm{head}$ instead of $1/\sqrt{d_\mathrm{head}}$ scaling for attention logits" [L:332]. Depth: residual blocks $x_\ell=x_{\ell-1}+L^{-\alpha}\phi(h_\ell)$, only $\alpha=1$ (CompleteP) is derived [L:498-505, L:1587].
- Optimizers: SGD, SignSGD/Adam, Shampoo (exponents $e_L,e_R$, with blocking and with Adam grafting), SOAP, Muon, AdaMuon, and grafting $Q_1\#Q_2$ [L:244, Table `tab:mup` L:295-310]. Update rules in Appendix A [L:689-743].
- Scaling axes: width (with $B,t=\Theta(1)$, batch-size-one first-step analysis, momentum and preconditioner accumulation ignored) and depth ($\alpha=1$). Weight decay is treated empirically only. Batch size and training horizon are not given scaling rules; the compute-optimal experiments co-scale model size and steps [L:518-528].
- Derived (heuristic, "a few lines of algebra") vs empirical: the learning-rate and $\epsilon$ rules are derived from one-step $\Theta(\cdot)$ bookkeeping under an alignment assumption (Section 3); the paper states Shampoo is a Tensor Program, so the Master Theorem of Yang et al. 2023 would apply [L:394, L:946-956, L:1460-1583]. The paper does not prove a theorem. Weight-decay scaling ($1/\mathrm{width}$ for the independent weight decay) is purely empirical [L:546-550]. The paper also shows where its $\mu$P rules fail at finite width (stable rank, SOAP) and offers blocking and spectral normalization as fixes [L:442-471].

## 2. Notation and definitions

Macros (main.tex:93-131): `\din`=$d_\mathrm{in}$, `\dout`=$d_\mathrm{out}$, `\dinl`=$d_{\mathrm{in},\ell}$, `\doutl`=$d_{\mathrm{out},\ell}$, `\nin`=$n_\mathrm{in}$, `\nout`=$n_\mathrm{out}$, `\bin`=$b_\mathrm{in}$, `\bout`=$b_\mathrm{out}$, `\order{x}`=$\Theta(x)$, `\rms{v}`=$\|v\|_\mathrm{RMS}$, `\R`=$\mathbb R$, `\N`=$\mathcal N$, `\L`=$\mathcal L$, `\mup`=$\mu$P, `\bm`=bold math. `\norm`, `\qty`, `\abs` come from the `physics` package ($\|\cdot\|$, auto-sized brackets, $|\cdot|$).

- $W\in\mathbb R^{n\times m}$ (Section 2, Appendix A: $W_t\in\mathbb R^{m\times n}$), $G$ its gradient; matrix-preconditioned optimizers have $\Delta W\propto-P_L^{-1}GP_R^{-1}$ with $P_L,P_R$ positive definite, depending on past iterates [L:258]. In Section 3 $W_\ell\in\mathbb R^{d_\mathrm{out,\ell}\times d_\mathrm{in,\ell}}$ [L:357].
- RMS convention [L:324]: for $v\in\mathbb R^d$, $v=\Theta(g(d))$ or $v\sim g(d)$ means $\|v\|_\mathrm{RMS}=\Theta(g(d))$, where $\|v\|_\mathrm{RMS}\equiv\sqrt{\sum_iv_i^2/d}$.
- MLP [L:328-331]: $x_0(\xi)=\xi$, $h_\ell(\xi)=W_\ell x_{\ell-1}(\xi)$, $x_\ell(\xi)=\phi(h_\ell(\xi))$ for $\ell=1,\dots,L-1$, $f(\xi)=h_L(\xi)=w_L^\top x_{L-1}(\xi)$; $W_\ell\sim\mathcal N(0,\sigma_\ell^2)$ entrywise; $\xi\in\mathbb R$, $f(\xi)\in\mathbb R$, $h_\ell(\xi)\in\mathbb R^d$ for $1\le\ell\le L-1$; $d$ is the width [L:332].
- Residual block [L:498-502]: $h_\ell=W_\ell x_{\ell-1}$, $x_\ell=x_{\ell-1}+\phi(h_\ell)$ generalised to $x_\ell=x_{\ell-1}+L^{-\alpha}\phi(h_\ell)$ with $\alpha\in[1/2,1]$; the paper uses $\alpha=1$. "A multiplier $1/L$ is assumed to apply to the output of every residual block" [L:297]; "For parameters outside of the residual blocks (e.g. embedding and last layer), set $L=1$" [L:297].
- Gradient notation [L:357]: $G_\ell(\xi)\equiv\nabla_{W_\ell}\mathcal L(\xi)=\delta_\ell(\xi)x_{\ell-1}(\xi)^\top$, $\delta_\ell(\xi')\equiv\nabla_{h_\ell(\xi')}\mathcal L$. Subscripts dropped: $x=x(\xi)$, $x'=x(\xi')$, $\delta=\delta(\xi)$, $G=G(\xi)$. $\Delta X$ is the change in $X$ after the first gradient step on training point $\xi$, evaluated on a generic $\xi'$ [L:334].
- $Q(G)$ is the update returned by the optimizer, learning rate $\eta$, so the update is $\eta Q(G)$ [L:357-359]. Grafting $Q_1\#Q_2$: "we take the update direction of $Q_2$ but scaled to the Frobenius norm of $Q_1$" [L:324].
- Blocking [L:422-423, L:959-969]: $W\in\mathbb R^{d_\mathrm{out}\times d_\mathrm{in}}$ partitioned into $n_\mathrm{out}\times n_\mathrm{in}$ blocks of size $b_\mathrm{out}\times b_\mathrm{in}$, $n_\mathrm{in}=d_\mathrm{in}/b_\mathrm{in}$, $n_\mathrm{out}=d_\mathrm{out}/b_\mathrm{out}$; $G_{ij}=\delta_ix_j^\top$ with $\delta_i\in\mathbb R^{b_\mathrm{out}}$, $x_j\in\mathbb R^{b_\mathrm{in}}$. Tables use $n_\mathrm{blk}$ ("number of blocks", [L:297, L:750]); the text never defines $n_\mathrm{blk}$ in terms of $n_\mathrm{in},n_\mathrm{out}$. The derivation produces the factor $(n_\mathrm{in}n_\mathrm{out})^{-(e_L+e_R)}$ [L:425, L:1048] which Table `tab:mup` writes as $n_\mathrm{blk}^{e_L+e_R}$ in the denominator [L:303].
- Alignment [L:357]: "$x^\top x'$ behaves as a sum of $d_\mathrm{in}$ i.i.d. correlated random variables ... scaling as $\Theta(d_\mathrm{in})$ ... We will refer to this property as the *alignment* between $x$ and $x'$."
- Bias parameters have $d_\mathrm{in}=1$ [L:323].
- Learning-rate parameterization in experiments [L:434]: $\eta_\ell(D)=\eta_\mathrm{base}(D/D_\mathrm{base})^{-\alpha_\ell}$, $D$ = width (embedding dimension), $D_\mathrm{base}=128$; SP: $\eta_\ell(D)=\eta_\mathrm{base}$.
- Spectral normalization [L:471, L:1755-1758]: rescale the update $A_t$ to $\sqrt{d_\mathrm{out}/d_\mathrm{in}}A_t/\hat\sigma_t$ with $\hat\sigma_t$ an online power-iteration estimate of $\|A_t\|_2$.
- Independent weight decay $\lambda$ [L:549]; "LR-coupled" weight decay is the other kind [L:557, L:1887]. The text does not write the weight-decay update equation.

### Optimizer update rules, Appendix A [L:689-743]

Notation [L:692]: $W_t\in\mathbb R^{m\times n}$, $G_t$ gradient, $w_t,g_t\in\mathbb R^{mn}$ flattened; $\eta$ learning rate, $\beta$ momentum coefficients, $\epsilon$ regularization factors, $e$ inverse exponents, $\odot$ elementwise product, vector division elementwise.

- **Adam** [L:695-703]: $g_t\leftarrow\nabla_w\mathcal L(w_{t-1})$; $m_t\leftarrow\beta_1m_{t-1}+(1-\beta_1)g_t$; $v_t\leftarrow\beta_2v_{t-1}+(1-\beta_2)g_t\odot g_t$; $\hat m_t\leftarrow m_t/(1-\beta_1^t)$; $\hat v_t\leftarrow v_t/(1-\beta_2^t)$; $w_t\leftarrow w_{t-1}-\eta\,\hat m_t/(\sqrt{\hat v_t}+\epsilon)$.
- **Shampoo** [L:705-713]: $M_t\leftarrow\beta_1M_{t-1}+(1-\beta_1)G_t$; $L_t\leftarrow\beta_2L_{t-1}+(1-\beta_2)G_tG_t^\top$; $R_t\leftarrow\beta_2R_{t-1}+(1-\beta_2)G_t^\top G_t$; $\hat L_t\leftarrow L_t/(1-\beta_2^t)$; $\hat R_t\leftarrow R_t/(1-\beta_2^t)$; $W_{t+1}\leftarrow W_t-\eta(\hat L_t+\epsilon I)^{-e_L}M_t(\hat R_t+\epsilon I)^{-e_R}$. Main-text form [L:261-264]: $\Delta W=-\eta(L+\epsilon_LI)^{-e_L}G(R+\epsilon_RI)^{-e_R}$, "$L,R$ are exponential moving averages of $GG^\top$ and $G^\top G$"; original Shampoo $e_L=e_R=1/4$, later works $e_L=e_R=1/2$ [L:279].
- **SOAP** [L:715-726]: $M_t,L_t,R_t$ as in Shampoo (no bias correction shown); $Q_t^L\leftarrow\mathrm{Eigenvectors}(L_t)$; $Q_t^R\leftarrow\mathrm{Eigenvectors}(R_t)$; $G'_t\leftarrow(Q_t^L)^\top G_tQ_t^R$; $M'_t\leftarrow(Q_t^L)^\top M_tQ_t^R$; $V_t\leftarrow\beta_2V_{t-1}+(1-\beta_2)G'_t\odot G'_t$; $W_{t+1}\leftarrow W_t-\eta\,Q_t^L\dfrac{M'_t}{\sqrt{V_t}+\epsilon}(Q_t^R)^\top$.
- **Muon** [L:728-732]: $M_t\leftarrow\beta_1M_{t-1}+(1-\beta_1)G_t$; $W_{t+1}\leftarrow W_t-\eta\,\mathrm{Newton\text{-}Schulz}\big(M_t/(\|M_t\|_F+\epsilon)\big)$.
- **AdaMuon** [L:734]: "simply applies Adam on top of Muon's orthogonalized gradient"; no equation. [L:1805]: the original AdaMuon also performs RMS alignment, $-\eta\cdot0.2\sqrt{d_\mathrm{in}d_\mathrm{out}}\hat O_t/\|\hat O_t\|_F$, with $\hat O_t$ the Adam output on the orthogonalized gradient; the paper does not use it in its runs.
- **Grafting** [L:736-739]: $W_{t+1}\leftarrow W_t-\eta\dfrac{\|Q_1(G)\|_F}{\|Q_2(G)\|_F+\epsilon}Q_2(G)$; $Q_2$ is the original optimizer, $Q_1$ the reference.
- **Blocking** [L:742]: partition the weight matrix into sub-blocks; updates computed independently per block.

## 3. Assumptions

None are labelled. The conditions the rules use:

- One-step, batch-size-one analysis, with width $\to\infty$ and $B,t=\Theta(1)$; momentum and preconditioner accumulation "do not affect width scaling" and are ignored [L:334, L:873, L:1425-1458]. For $B>1$ and $t>1$, "accumulation in the preconditioners and momentum can be viewed as effectively increasing the batch size" [L:1458].
- Stability at initialization (Appendix B.1 [L:780-783]): $h_\ell(\xi')=W_\ell x_{\ell-1}(\xi')=\Theta(1)$ for $\ell=1,\dots,L-1$ and $f(\xi')=O(1)$. Feature learning: $\Delta h_L=\Theta(1)$ [L:337]; and "$\Delta x_{L-1}(\xi')$ is $\Theta(1)$ per step ... the resulting change in the output $\Delta f(\xi')$ is $\Theta(1)$" [L:784].
- Scales at initialization used by every rule [L:363, L:788-795]: $\delta=\Theta(1/d_\mathrm{out})$ (entrywise), $x=\Theta(1)$, $x^\top x'=\Theta(d_\mathrm{in})$, $x^\top x=\Theta(d_\mathrm{in})$, $\delta^\top\delta=\Theta(1/d_\mathrm{out})$. Justification of $\delta=\Theta(1/d_\mathrm{out})$ [L:337]: $\delta_L=d\mathcal L/df=\Theta(1)$ as $f=O(1)$; $\delta_{L-1}=\delta_Lw_L=\Theta(\sigma_L)=\Theta(1/d)$; backpropagation through hidden layers preserves scale since $\sigma_\ell=\Theta(1/\sqrt{d_{\mathrm{in},\ell}})=\Theta(1/\sqrt{d_{\mathrm{out},\ell}})$ for $1<\ell<L$.
- Alignment: $x^\top x'=\Theta(d_\mathrm{in})$ by LLN, because $x,x'$ come from the same weights [L:357]. The same alignment makes $Q(G)$ left-aligned with $\delta$ and right-aligned with $x'$ [L:1423].
- Damping $\epsilon$ is parameterized in units of the quantity it is added to (gradient entry, eigenvalue, Frobenius norm, rotated entry) so that it has a $\Theta(1)$ effect [L:386, L:854, L:912-917, L:1067, L:1109, L:1129, L:1172].
- For grafting: $Q_1(G),Q_2(G)$ both have $\Theta(1)$ rank, so $\|\cdot\|_F\sim\|\cdot\|_2$ for each [L:1127]; main text says "as long as the stable rank of both optimizers have ratio $\Theta(1)$" [L:428].
- Batch size $B=\Theta(1)$ makes $G$ of rank $\Theta(1)$ with $\Theta(1)$ nonzero singular values each of size $\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$ [L:1437, L:1561].
- Residual depth: block output multiplied by $1/L$ with $\Theta(1)$ feature learning within each block [L:1587]; consequence $\delta=\Theta(1/(Ld_\mathrm{out}))$ in a block [L:1589].
- Limit stated by the paper [L:1733-1738, L:442]: the $\Theta(1)$ stable-rank assumption fails in late training with matrix preconditioners (Section 7).

## 4. Rules / parameterization tables

### 4.1 Table `tab:mup` (main text) [L:295-310] — learning rate $\eta$

Caption [L:297]: "Scaling rules for learning rate as a function of the weight matrix size $(d_\mathrm{in},d_\mathrm{out})$, depth $L$, block size $(b_\mathrm{in},b_\mathrm{out})$ and number of blocks $n_\mathrm{blk}$ if using blocking. A multiplier $1/L$ is assumed to apply to the output of every residual block. $e_{L,R}$ are positive exponents for Shampoo, and 0-1 indicators for preconditioning either side for SOAP. For parameters outside of the residual blocks (e.g. embedding and last layer), set $L=1$. $\eta_{Q_1}$ denotes the correctly scaled learning rate for optimizer $Q_1$. We provide scaling of $\epsilon$ parameters in Appendix `app:mup_derivations`."

| Optimizer (column) | $\eta$ |
|---|---|
| Shampoo ($e_L$, $e_R$) [L:301, L:303] | $\dfrac{(d_\mathrm{out}/d_\mathrm{in})^{1-(e_L+e_R)}}{L^{\,2(e_L+e_R)-1}\,n_\mathrm{blk}^{e_L+e_R}}$ |
| SOAP ($e_L$, $e_R$) [L:301, L:304] | $\dfrac{b_\mathrm{out}^{\,e_L/2}\,b_\mathrm{in}^{\,e_R/2}}{d_\mathrm{in}}$ |
| Muon [L:301, L:305] | $\sqrt{d_\mathrm{out}/d_\mathrm{in}}$ |
| AdaMuon [L:301, L:306] | $\dfrac{1}{d_\mathrm{in}}$ |
| Grafting $Q_1\#Q_2$ [L:301, L:307] | $\eta_{Q_1}$ |

### 4.2 Table `tab:mup-eps` (Appendix B) [L:748-774] — learning rate and damping $\epsilon$

Caption [L:750]: same as `tab:mup` with "Scaling rules for the per-layer learning rate $\eta$ and damping parameter(s) $\epsilon$ ..." and the added sentence "The $\epsilon$ for AdaMuon refers to the one used in the denominator when applying Adam on top of the orthogonalized gradient." Columns in the table: Shampoo ($e_L,e_R$) | SOAP ($e_L,e_R$) | Muon | AdaMuon | Grafting $Q_1\#Q_2$ [L:754-758].

| | Shampoo ($e_L$, $e_R$) | SOAP ($e_L$, $e_R$) | Muon | AdaMuon | Grafting $Q_1\#Q_2$ |
|---|---|---|---|---|---|
| $\eta$ [L:760-765] | $\dfrac{(d_\mathrm{out}/d_\mathrm{in})^{1-(e_L+e_R)}}{L^{\,2(e_L+e_R)-1}\,n_\mathrm{blk}^{\,e_L+e_R}}$ | $\dfrac{b_\mathrm{out}^{\,e_L/2}\,b_\mathrm{in}^{\,e_R/2}}{d_\mathrm{in}}$ | $\sqrt{\dfrac{d_\mathrm{out}}{d_\mathrm{in}}}$ | $\dfrac{1}{d_\mathrm{in}}$ | $\eta_{Q_1}$ |
| $\epsilon$ [L:766-771] | $\dfrac{d_\mathrm{in}}{L^{2}\,d_\mathrm{out}\,n_\mathrm{blk}}$ | $\dfrac{b_\mathrm{out}^{\,e_L/2}\,b_\mathrm{in}^{\,e_R/2}}{L\,d_\mathrm{out}}$ | $\dfrac{1}{L}\sqrt{\dfrac{d_\mathrm{in}}{d_\mathrm{out}}}$ | $\sqrt{\dfrac{1}{d_\mathrm{in}d_\mathrm{out}}}$ | $\dfrac{1}{\eta_{Q_2}}\sqrt{\dfrac{d_\mathrm{out}}{d_\mathrm{in}}}$ |

Meaning of each $\epsilon$ (from the derivations): Shampoo $\epsilon_L,\epsilon_R$ added to the preconditioners $L,R$ (eigenvalue units), $\epsilon_{L,R}=\Theta(\lambda)$ [L:386, L:1641-1645]; SOAP: the Adam $\epsilon$ in $\sqrt{V}+\epsilon$ inside the eigenbasis [L:1172, L:1404]; Muon: the $\epsilon$ in $G/(\|G\|_F+\epsilon)$ [L:1062, L:1097, L:1657]; AdaMuon: the Adam-denominator $\epsilon$ on the orthogonalized gradient [L:1109, L:1119]; grafting: the $\epsilon$ in $\|Q_1\|_F/(\|Q_2\|_F+\epsilon)$ [L:1124, L:1129].

### 4.3 Rules derived in the text that are not in the tables

Width only (no depth factor), full-matrix (unblocked):

| Optimizer | $\eta$ | $\epsilon$ | anchor |
|---|---|---|---|
| SGD, $Q(G)=G$ | $\Theta(d_\mathrm{out}/d_\mathrm{in})$ | none | [L:817-832] |
| SignSGD, $Q(G)=(\sqrt{G^{\odot2}}+\epsilon)^{-1}\odot G$ | $\Theta(1/d_\mathrm{in})$ | $\epsilon=\epsilon'/d_\mathrm{out}$, $\epsilon'=\Theta(1)$ | [L:834-868] |
| Adam | $\Theta(1/d_\mathrm{in})$ ("accumulating the first and second moments ... does not introduce new powers") | same as SignSGD, $\epsilon'/d_\mathrm{out}$ | [L:870] |
| Shampoo, unblocked | $\Theta\big((d_\mathrm{out}/d_\mathrm{in})^{1-e_L-e_R}\big)$ | $\epsilon_{L,R}=\Theta(d_\mathrm{in}/d_\mathrm{out})$ ($\epsilon_L=\epsilon'_A\lambda,\ \epsilon_R=\epsilon'_B\lambda$) | [L:386-392, L:912-944] |
| Shampoo, blocked | $\Theta\big((d_\mathrm{out}/d_\mathrm{in})^{1-(e_L+e_R)}(n_\mathrm{in}n_\mathrm{out})^{-(e_L+e_R)}\big)$ | $\epsilon_L=\epsilon'_A\lambda_{ij},\ \epsilon_R=\epsilon'_B\lambda_{ij}$, $\lambda_{ij}=\Theta(b_\mathrm{in}b_\mathrm{out}/d_\mathrm{out}^2)$ | [L:425, L:1006, L:1045-1049] |
| Shampoo with $b_\mathrm{in}=b_\mathrm{out}=1$, $e_L+e_R=1/2$ | $1/d_\mathrm{in}$ (Adam) | – | [L:426, L:1050] |
| Muon | $\Theta(\sqrt{d_\mathrm{out}/d_\mathrm{in}})$ | $\epsilon=\Theta(\|G\|_F)=\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$ | [L:1093-1098] |
| AdaMuon | $\Theta(1/d_\mathrm{in})$ | $\epsilon=\epsilon'/\sqrt{d_\mathrm{in}d_\mathrm{out}}$, $\epsilon'=\Theta(1)$ | [L:1109-1118] |
| Grafting $Q_1\#Q_2$ | $\eta_{Q_1}$ | $\Theta\big(\frac1{\eta_{Q_2}}\sqrt{d_\mathrm{out}/d_\mathrm{in}}\big)$ | [L:1127-1131] |
| SOAP, unblocked, two-sided | $\Theta(\sqrt{d_\mathrm{out}/d_\mathrm{in}})$ | $\epsilon=g\epsilon'=\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$, $g=\|\delta\|\|x\|$ | [L:1155-1205] |

Blocked SOAP, with $e_L,e_R\in\{0,1\}$ indicators of which side is tracked (rotated), width only [L:1274-1419]:

| Case | $e_L,e_R$ | $\epsilon$ | $\eta$ | anchor |
|---|---|---|---|---|
| 1: both sides | 1, 1 | $\Theta(\sqrt{b_\mathrm{out}b_\mathrm{in}}/d_\mathrm{out})$ | $\Theta(\sqrt{b_\mathrm{out}b_\mathrm{in}}/d_\mathrm{in})$ | [L:1274-1318] |
| 2: right only | 0, 1 | $\Theta(\sqrt{b_\mathrm{in}}/d_\mathrm{out})$ | $\Theta(\sqrt{b_\mathrm{in}}/d_\mathrm{in})$ | [L:1320-1355] |
| 3: left only | 1, 0 | $\Theta(\sqrt{b_\mathrm{out}}/d_\mathrm{out})$ | $\Theta(\sqrt{b_\mathrm{out}}/d_\mathrm{in})$ | [L:1357-1391] |
| 4: neither (Adam) | 0, 0 | $\Theta(1/d_\mathrm{out})$ | $\Theta(1/d_\mathrm{in})$ | [L:1393-1397] |

Unified [L:1399-1411], with $T_\mathrm{blk}(e_L,e_R)\equiv b_\mathrm{out}^{e_L/2}b_\mathrm{in}^{e_R/2}$:
$$\eta=\Theta\Big(\frac{T_\mathrm{blk}(e_L,e_R)}{d_\mathrm{in}}\Big)=\Theta\Big(\frac{b_\mathrm{out}^{e_L/2}b_\mathrm{in}^{e_R/2}}{d_\mathrm{in}}\Big),\qquad\epsilon=\Theta\Big(\frac{b_\mathrm{out}^{e_L/2}b_\mathrm{in}^{e_R/2}}{d_\mathrm{out}}\Big).$$
Specializations listed by the paper [L:1415-1418]: Adam $\eta=\Theta(1/d_\mathrm{in})$, $\epsilon=\Theta(1/d_\mathrm{out})$; left-only $\sqrt{b_\mathrm{out}}/d_\mathrm{in}$, $\sqrt{b_\mathrm{out}}/d_\mathrm{out}$; right-only $\sqrt{b_\mathrm{in}}/d_\mathrm{in}$, $\sqrt{b_\mathrm{in}}/d_\mathrm{out}$; two-sided $\sqrt{b_\mathrm{out}b_\mathrm{in}}/d_\mathrm{in}$, $\sqrt{b_\mathrm{out}b_\mathrm{in}}/d_\mathrm{out}$.

### 4.4 Depth rules (Appendix C) [L:1586-1671]

Setting: $\delta=\Theta(1/(Ld_\mathrm{out}))$, $\delta^\top\delta=\Theta(1/(L^2d_\mathrm{out}))$ in a residual block [L:1589-1594].

- Shampoo [L:1595-1645]: $\lambda=(x^\top x)(\delta^\top\delta)=\Theta\big(\frac{d_\mathrm{in}}{L^2d_\mathrm{out}}\big)$; relative to the width-only case "$\lambda\to\lambda/L^2$, $\delta\to\delta/L$" [L:1622-1626]; $Q_\mathrm{Shampoo}(G)x'=\Theta(L^{2(e_L+e_R)-1})\Theta\big((d_\mathrm{in}/d_\mathrm{out})^{1-e_L-e_R}\big)$; so
$$\eta=\Theta\Big(L^{1-2(e_L+e_R)}\Big(\frac{d_\mathrm{out}}{d_\mathrm{in}}\Big)^{1-e_L-e_R}\Big),\qquad\epsilon_{L,R}=\Theta(\lambda)=\Theta\Big(\frac{d_\mathrm{in}}{L^2d_\mathrm{out}}\Big).$$
- For the remaining optimizers, "depth scaling can be read off from how the update behaves under an overall rescaling $G\mapsto cG$ with $c=1/L$"; $\|G\|_F=\Theta\big(\frac1L\sqrt{d_\mathrm{in}/d_\mathrm{out}}\big)$, entry RMS of $G$ is $\Theta(1/(Ld_\mathrm{out}))$ [L:1646-1652].
- Muon [L:1654-1659]: normalization $G/(\|G\|_F+\epsilon)$ is invariant if $\epsilon=\Theta(\|G\|_F)$, so $\eta=\Theta(\sqrt{d_\mathrm{out}/d_\mathrm{in}})$ (no $L$) and $\epsilon=\Theta\big(\frac1L\sqrt{d_\mathrm{in}/d_\mathrm{out}}\big)$.
- SOAP [L:1661-1667]: $t\mapsto t/(|t|+\epsilon)$ invariant under $G\to G/L$ if $\epsilon$ scales the same way; $\eta$ unchanged; $\epsilon=\Theta\big(\frac{b_\mathrm{out}^{e_L/2}b_\mathrm{in}^{e_R/2}}{Ld_\mathrm{out}}\big)$ "pairs with the width scaling $\eta=\Theta\big(\frac{b_\mathrm{out}^{e_L/2}b_\mathrm{in}^{e_R/2}}{d_\mathrm{in}}\big)$".
- AdaMuon [L:1669-1671]: "neither the learning rate nor Adam's denominator $\epsilon$ acquires any additional $L$ dependence": $\eta=\Theta(1/d_\mathrm{in})$, $\epsilon=\Theta(\sqrt{1/(d_\mathrm{in}d_\mathrm{out})})$.
- SGD/Adam depth rules are not stated separately in the text; the tables' Shampoo ($e_L+e_R=1/2$ gives no $L$ in $\eta$) and SOAP ($e_L=e_R=0$ gives $\epsilon\propto1/(Ld_\mathrm{out})$) cells cover the Adam-like cases.

### 4.5 Initialization (optimizer independent) [L:337, L:779-784]

$\sigma_\ell=\Theta(1/\sqrt{d_{\mathrm{in},\ell}})$ for $\ell<L$ and $\sigma_L=\Theta(1/d)$ ($\sigma_L=0$ is also allowed and common, "but requires carrying out the analysis to the 2nd gradient step", footnote [L:784]). The input layer has $d_{\mathrm{in},1}=1$ [L:784].

### 4.6 Per-layer learning-rate exponents used in experiments [L:434, L:1711]

$\eta_\ell(D)=\eta_\mathrm{base}(D/D_\mathrm{base})^{-\alpha_\ell}$. "For example, when using Muon, $\alpha_\ell=0$ for hidden layers, $1/2$ for embedding, and $-1/2$ for readout." (See 9a item 1.) $D_\mathrm{base}=128$ ("the width at which SP matches $\mu$P") [L:434]; depth experiments use base depth 3 where $\alpha=0$ and $\alpha=1$ agree [L:1719].

### 4.7 Weight decay [L:546-550, L:557, L:600, L:644]

$\mu$P prescribes a $\Theta(1)$ independent weight decay $\lambda$ [L:549]. Finding: optimal independent weight decay $\lambda=\Theta(1/D)$ is near-optimal for Muon, Shampoo, SOAP (and AdamW) in compute-optimal training (Section 7). With the compute budget fixed and tokens-per-parameter varied, $\mu$P learning rate and a constant independent weight decay are optimal [L:644]. Base independent weight decay values are in Table `tab:fineweb_tuning` (Section 7). Remark [L:557]: constant LR-coupled weight decay "happens to work well for AdamW, but can be highly suboptimal for other optimizers (e.g., Muon)".

### 4.8 Batch size, duration

None in the source. Batch size, training steps and $\beta$'s are not given scaling rules; the analysis holds $B,t=\Theta(1)$ [L:1425-1458].

## 5. Theorems, lemmas, propositions, corollaries

The source contains no `theorem`, `lemma`, `proposition` or `corollary` environment (the preamble defines none). The following statements play that role:

- **Simplified $\mu$P condition for general optimizers** [L:353-365, restated L:801-811]. Requirement of $\mu$P: each layer's update changes its output by $\Theta(1)$, $\Delta W_\ell x_{\ell-1}(\xi')=\Theta(1)$, $\ell=1,\dots,L$ [L:354-356]. With $G=\delta x^\top$ this reduces to: choose $\eta$ and the other hyperparameters in $Q$ such that
$$\eta Q(G)x'=\Theta(1),\qquad\text{where }G=\delta x^\top,\ \delta=\Theta(1/d_\mathrm{out}),\ x=\Theta(1),\ x^\top x'=\Theta(d_\mathrm{in}).$$
  Proof idea: write down the update on a generic input $x'$ and do $\Theta$-bookkeeping with the init/gradient scales of Section 3 (optimizer independent) and the alignment of $x,x'$.
- **Initialization and gradient scales are optimizer-independent** [L:336-337, L:779-784]. $\sigma_\ell=\Theta(1/\sqrt{d_{\mathrm{in},\ell}})$ ($\ell<L$), $\sigma_L=\Theta(1/d)$ and $\delta_\ell=\Theta(1/d_{\mathrm{out},\ell})$. Proof idea: stability gives $\sigma_\ell$ for $\ell<L$ and $\sigma_L=O(1/\sqrt d)$; $\Delta f=w_L^\top\Delta x_{L-1}$ is a sum of $d$ terms with nonzero mean, because $\Delta x_{L-1}$ is aligned with $w_L$ through backpropagation [L:784, L:1423], so by LLN $w_L=\Theta(1/d)$.
- **Spectral-norm condition remains a valid characterization** [L:378, L:1422-1423]: $\eta\|Q(G)\|_2=\Theta(\sqrt{d_\mathrm{out}/d_\mathrm{in}})$ (Yang, Simon, Bernstein 2023, cited) for these optimizers, because $Q(G)$ is aligned with $\delta$ on the left and with $x'$ on the right. Proof idea: the explicit formulas of Appendix B show $Q(G)$ is a combination of $\delta x^\top$-type outer products.
- **Shampoo is a Tensor Program, hence admits a deterministic infinite-width limit** [L:394, L:946-956, L:1460-1583]. For $B=1$: with $P_\delta=\delta\delta^\top/(\delta^\top\delta)$, $P_x=xx^\top/(x^\top x)$,
$$(L+\epsilon_LI)^{-e_L}=\epsilon_L^{-e_L}(I-P_\delta)+(\lambda+\epsilon_L)^{-e_L}P_\delta,\quad(R+\epsilon_RI)^{-e_R}=\epsilon_R^{-e_R}(I-P_x)+(\lambda+\epsilon_R)^{-e_R}P_x\ [L:949-955].$$
  For batch $B$ [L:1464-1583]: $\Delta=[\delta^{(1)},\dots,\delta^{(B)}]\in\mathbb R^{d_\mathrm{out}\times B}$, $X=[x^{(1)},\dots,x^{(B)}]\in\mathbb R^{d_\mathrm{in}\times B}$, $G=\frac1B\Delta X^\top$, Gram matrices $K_x=X^\top X$, $K_\delta=\Delta^\top\Delta$; $L=\frac1{B^2}\Delta K_x\Delta^\top$, $R=\frac1{B^2}XK_\delta X^\top$; whitened $\tilde\Delta=\Delta K_\delta^{-1/2}$, $\tilde X=XK_x^{-1/2}$ (Moore-Penrose pseudoinverses if singular); $S_L=\frac1{B^2}K_\delta^{1/2}K_xK_\delta^{1/2}$, $S_R=\frac1{B^2}K_x^{1/2}K_\delta K_x^{1/2}$; $(L+\epsilon_LI)^{-e_L}=\epsilon_L^{-e_L}I+\Delta A_L\Delta^\top$, $A_L=K_\delta^{-1/2}\big((S_L+\epsilon_LI)^{-e_L}-\epsilon_L^{-e_L}I\big)K_\delta^{-1/2}$, likewise $A_R$ with $K_x$, $S_R$; $Q_\mathrm{Shampoo}(G)=\frac1B\Delta MX^\top$ for a $B\times B$ matrix $M$ built from $K_x,K_\delta,\epsilon_L,\epsilon_R,e_L,e_R$. Nonzero eigenvalues of $S_L,S_R$ are $\Theta(d_\mathrm{in}/d_\mathrm{out})$, so $\epsilon_{L,R}=\Theta(d_\mathrm{in}/d_\mathrm{out})$ and $Q_\mathrm{Shampoo}(G)x'=\Theta\big((d_\mathrm{in}/d_\mathrm{out})^{1-e_L-e_R}\big)$ unchanged. "Because $K_x/d_\mathrm{in}$ and $d_\mathrm{out}K_\delta$ have deterministic limits for fixed $B$ ... By the Master Theorem (Yang et al. 2023) ... Shampoo training dynamics under $\mu$P scaling admit well-defined deterministic infinite-width limits" [L:1583]. Muon: "a similar Tensor Program construction applies" [L:1461].
- **Batch size and steps** [L:1425-1458]: for $B,t=\Theta(1)$ the $\Theta$-exponents of Shampoo and SOAP are unchanged (rank $\Theta(1)$, nonzero spectrum of $L,R$ still $\Theta(d_\mathrm{in}/d_\mathrm{out})$; SOAP's $G'$ has $\Theta(1)$ nonzero entries each of size $\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$).
- **Muon via Newton-Schulz on a rank-1 gradient** [L:1052-1098]: $Y_{k+1}=\frac12Y_k(3I-Y_k^\top Y_k)$, $Y_0=\tilde G$, reduces to the scalar recursion $s_{k+1}=\frac12s_k(3-s_k^2)$, $s_0=\tilde\sigma=\sigma/(\sigma+\epsilon)$, so for $k=\Theta(1)$, $s_k=\Theta(1)$ "regardless of the coefficients used"; hence $Q_\mathrm{Muon}(G)x'=\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$.

## 6. Derivation logic / heuristics

1. **Procedure** [L:327-365]: track the change in layer output on a generic input $\xi'$ caused by the first gradient step on $\xi$ (batch one, so $G=\delta x^\top$ has rank 1 and momentum can be ignored); set $\eta Q(G)x'=\Theta(1)$.
2. **Init and gradient scales** [L:337]: $\sigma_\ell$ from stability and the feature-learning condition ($\Delta h_L=\Theta(1)$), $\sigma_L=\Theta(1/d)$; then $\delta_\ell=\Theta(1/d_{\mathrm{out},\ell})$ for all layers. These do not depend on the optimizer.
3. **SGD** [L:817-832]: $Gx'=\delta(x^\top x')=\Theta(d_\mathrm{in}/d_\mathrm{out})$, so $\eta=\Theta(d_\mathrm{out}/d_\mathrm{in})$.
4. **SignSGD/Adam** [L:834-870]: $|G_{ij}|=\Theta(1/d_\mathrm{out})$; $\epsilon$ must be of the same order as $|G_{ij}|$ so $G_{ij}/(|G_{ij}|+\epsilon)$ is nontrivial, $\epsilon=\epsilon'/d_\mathrm{out}$; each entry of $Q(G)$ is a $\Theta(1)$ function of $(\delta_i,x_j)$, each row has inner product with $x'$ of order $d_\mathrm{in}$ by an LLN argument, so $\eta=\Theta(1/d_\mathrm{in})$ (the paper cites TP4b `OuterNonlin` for rigor).
5. **Shampoo** [L:877-944]: single-sample $L=(x^\top x)\delta\delta^\top$, $R=(\delta^\top\delta)xx^\top$ share the unique nonzero eigenvalue $\lambda=\lambda_x\lambda_\delta=\Theta(d_\mathrm{in}/d_\mathrm{out})$ with eigenvectors $\delta$, $x$; $Q(G)=(\lambda+\epsilon_L)^{-e_L}(\lambda+\epsilon_R)^{-e_R}\delta x^\top$; damping parameterized in units of $\lambda$; $Q(G)x'=\Theta(\lambda^{-(e_L+e_R)})\delta(x^\top x')=\Theta((d_\mathrm{in}/d_\mathrm{out})^{1-e_L-e_R})$; $\eta=\Theta((d_\mathrm{out}/d_\mathrm{in})^{1-e_L-e_R})$. "If defined relative to $\lambda_{L,R}$, as done in (Anil et al. 2020), $\epsilon_{L,R}$ should be $\Theta(1)$ instead" [L:392]. States this reproduces Ishikawa and Karakida [L:392].
6. **Blocked Shampoo** [L:958-1050]: block eigenvalue $\lambda_{ij}=(x_j^\top x_j)(\delta_i^\top\delta_i)=\Theta(b_\mathrm{in}b_\mathrm{out}/d_\mathrm{out}^2)$ (with $x_j^\top x_j=\Theta(b_\mathrm{in})$, $\delta_i^\top\delta_i=\Theta(b_\mathrm{out}/d_\mathrm{out}^2)$); $\Delta h_i=\eta\,\delta_i\sum_{j=1}^{n_\mathrm{in}}c_{ij}$ with $c_{ij}=\Theta(\lambda_{ij}^{-(e_L+e_R)}b_\mathrm{in})$ i.i.d. with nonzero mean (permutation symmetry in $j$), so the $n_\mathrm{in}$ contributions add coherently; $\Delta h_i=\Theta\big(\eta(\frac{b_\mathrm{in}b_\mathrm{out}}{d_\mathrm{out}^2})^{-(e_L+e_R)}\frac{d_\mathrm{in}}{d_\mathrm{out}}\big)$; solve for $\eta$.
7. **Muon** [L:1052-1098]: "Muon and Shampoo differ only by a scalar nonlinearity applied to the singular values" (with nonzero damping) and Shampoo with $e_L=e_R=1/4$ at zero damping gives the matrix-sign direction [L:1053]; direct rank-1 check with $G=u\sigma v^\top$, $\sigma=\|\delta\|_2\|x\|_2=\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$; $Q(G)x'=\Theta(1)\frac{\delta}{\|\delta\|_2}\frac{x^\top x'}{\|x\|_2}=\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$; $\epsilon$ must be $\Theta(\|G\|_F)$.
8. **AdaMuon** [L:1102-1118]: Muon output $O$ is rank 1 with $|O_{ij}|=\Theta(1/\sqrt{d_\mathrm{in}d_\mathrm{out}})$; Adam-like map $t\mapsto t/(|t|+\epsilon)$ nontrivial iff $\epsilon=\epsilon'/\sqrt{d_\mathrm{in}d_\mathrm{out}}$; then the Adam LLN argument gives $Q(G)x'=\Theta(d_\mathrm{in})$, $\eta=\Theta(1/d_\mathrm{in})$.
9. **Grafting** [L:428, L:1121-1131]: with $\Theta(1)$ rank, $\|\cdot\|_F\sim\|\cdot\|_2$; "with Adam grafting the learning rate should scale as if directly using Adam"; $\eta_{Q_2}\|Q_2(G)\|_2\|x'\|_2\sim\sqrt{d_\mathrm{out}}$ gives $\|Q_2(G)\|_F\sim\frac1{\eta_{Q_2}}\sqrt{d_\mathrm{out}/d_\mathrm{in}}$; $\epsilon$ matches that.
10. **SOAP** [L:1134-1419]: rotate to the eigenbasis $U,V$ whose first columns are $\delta/\|\delta\|$, $x/\|x\|$; $G'=U^\top GV$ has a single nonzero entry $g=\|\delta\|\|x\|=\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$; $\epsilon=g\epsilon'$ keeps $g/(g+\epsilon)$ nontrivial; $Q_\mathrm{SOAP}(G)=\frac1{1+\epsilon'}\frac{\delta x^\top}{\|\delta\|\|x\|}$; $Q_\mathrm{SOAP}(G)x'=\Theta(\sqrt{d_\mathrm{in}/d_\mathrm{out}})$; $\eta=\Theta(\sqrt{d_\mathrm{out}/d_\mathrm{in}})$. Blocked: per-block $L_{ij}=\|x_j\|^2\delta_i\delta_i^\top+\epsilon_BI$, $R_{ij}=\|\delta_i\|^2x_jx_j^\top+\epsilon_AI$ [L:1228-1231]; four cases of which sides are tracked (one-sided: the untracked basis is the identity [L:1246]), with $\|\Delta h_i\|_2=\Theta(\sqrt{b_\mathrm{out}})$ required [L:1267].
11. **Depth** [L:502-505, L:1587-1671]: same derivations with $\delta\to\delta/L$, i.e. $\lambda\to\lambda/L^2$ for Shampoo; scale-invariant optimizers (Muon, SOAP, AdaMuon) keep $\eta$, only $\epsilon$ (where it is in gradient units) rescales.
12. **Finite-width failure mechanism** [L:442, L:1732-1738]: with RMS/Frobenius normalization applied after matrix preconditioning (grafting, AdaMuon), the update has spectral norm $\Theta(\sqrt{d_\mathrm{in}d_\mathrm{out}/\mathrm{srank}(U)})$; stable rank of the update is bounded by $\min(D,tB)$ (momentum gives at most linear scaling in $t$); $\mu$P takes $D\to\infty$ with $tB$ fixed so srank $=\Theta(1)$, but at finite $D$ with large $t,B$, $D$ bottlenecks the stable rank, so $\mu$P "can undershoot the spectral norm of the update by $\sqrt{\mathrm{srank}(U)}\gg1$" late in training.

## 7. Empirical claims

### 7.1 Width scaling, OpenWebText (Fig. `fig:width-scaling` L:395-402, `fig:block-scaling` L:454-466, App. D L:1710-1715)
- Setup [L:1710-1715, L:434]: GPT-2 architecture, no biases, no learnable layernorm parameters; OpenWebText, 100M tokens, linear decay learning-rate schedule, no weight decay; depth 3, head dimension 64, MLP expansion ratio 1, vocabulary 96, batch 512 sequences of length 128; $\beta_1=0.9$, $\beta_2=0.95$ for all optimizers; $\epsilon=10^{-8}$ at the base model except Shampoo variants (relative $\epsilon=10^{-5}$); readout zero-initialised for both $\mu$P and SP, MLP and attention output projections zero-initialised, embedding std 0.1, other layers variance $1/D$; widths $D=128$ to $4096$, $D_\mathrm{base}=128$. Optimizers in the figure: Muon, Muon-Adam (Adam for embedding and readout), AdaMuon, Shampoo, Adam#Shampoo, Adam#Shampoo$^2$, SOAP (Shampoo$^2$ uses $e_L=e_R=1/2$) [L:399, L:233].
- Claims [L:437-448]: $\mu$P gives a more stable loss-vs-$\eta_\mathrm{base}$ landscape than SP for all optimizers; optimal LR not always exactly stable; $\mu$P outperforms SP when zero-shot transferring the base-model optimum (3rd row); step-10 one-step feature-update RMS is width invariant under $\mu$P ("coordinate check") except SOAP; for fixed $\eta_\mathrm{base}$ loss curves are consistent across widths and wider is always better (Fig. `fig:top-fig` bottom left). Optimal LR consistently increases with width under $\mu$P for AdaMuon, Shampoo and Shampoo$^2$ with grafting [L:442] (late-training feature updates decrease). $\mu$P fails the coordinate check for SOAP at initialization [L:448, L:1751].
- Blocking (fixed block size 128) restores LR transfer for SOAP, Shampoo and Shampoo$^2$ with Adam grafting; explicit spectral normalization (no blocking) transfers equally well or better and gives more consistent late-training feature updates [L:469-471, Fig. L:454-466].

### 7.2 Depth scaling (Fig. `fig:depth-scaling` L:485-492, App. D L:1718-1719)
- Same setup as 7.1 with width 128 and depth $3\to192$ layers, base depth 3. $1/L$ residual multiplier ($\alpha=1$) with the LRs of Table `tab:mup`/`tab:mup-eps` gives consistently lower loss and stable early feature updates than SP ($\alpha=0$) when transferring the base-model optimum; "Compared to width scaling, the optimal learning rates shift less for SP" [L:505].

### 7.3 Compute-optimal LR and WD transfer (Fig. `fig:compute-optimal-lr-wd` L:533-544; App. D L:1721-1722)
- FineWeb (GPT-2 tokenizer), 20 tokens per parameter, block size 512, $\beta_2=0.98$, Shampoo with $e_L=e_R=1/2$, base width $D=256$, up to $D=2048$. Shampoo uses Adam-grafting and Adam in embedding and readout; Muon uses Adam in the embedding layer [L:541].
- Claims [L:526-528, L:546-550]: $\mu$P approximately stabilizes the optimal LR (SP optima shift left); transferring from $D=256$ gives near-optimal performance up to $D=2048$; spectral normalization slightly better and less LR-sensitive. Caution that "$\mu$P can considerably overshoot the learning rate" in Everett et al. and that a power-law correction on top of $\mu$P may be needed for width ranges beyond $10\times$ [L:528]. Optimal independent weight decay scales as $1/D$ for all three optimizers (Fig. right); at these sizes parameters and tokens scale close to linearly with $D$, making $\lambda=\Theta(1/D)$ similar to keeping AdamW's EMA timescale constant [L:550].

### 7.4 Scaling-law experiments, 190M to 1.4B (Fig. `fig:scaling-exp` L:603-629; App. H L:1807-1931)
- Llama architecture without bias or learnable RMSNorm parameters (modded-nanogpt style), FineWeb, context 1024, batch 128 sequences (0.12M tokens), 20 TPP, linear LR decay, gradient clipping 1 [L:1809]. Block size 512 for SOAP and Shampoo [L:592].

| Params | Seq Len | Embedding Dim | FFN Dim | # Layers | # Heads |
|---|---|---|---|---|---|
| 190M | 1024 | 512 | 2048 | 32 | 8 |
| 380M | 1024 | 768 | 3072 | 32 | 12 |
| 640M | 1024 | 1024 | 4096 | 32 | 16 |
| 1.4B | 1024 | 1536 | 6144 | 32 | 24 |

(Table `tab:model_specs` [L:1811-1825].) Hyperparameters tuned on the base model (190M); optimizer choices [L:1831-1837]: Muon with Adam for embedding and readout; Shampoo$^2$ with Adam grafting and Adam in embedding and readout, blocking 512; spectrally normalized SOAP, one-sided SOAP on embedding and readout, blocking 512.
- Tuned base hyperparameters, Table `tab:fineweb_tuning` [L:1842-1873] (sequential tuning of subsets of hyperparameters, learning rates retuned at every stage [L:1840]; bold in the TeX = optimum found in that stage; sweeps over powers of two for LR, LR mult, WD, and $\{0.9,0.95,0.98,0.999\}$ for $\beta_{1,2}$ [L:1871]; LR mult applies to Adam-handled embedding/readout layers in hybrid optimizers; warmup is a fraction of tokens; WD is independent weight decay):

| Optimizer | stage rows (LR / LR mult / $\beta_1$ / $\beta_2$ / warmup / WD / best loss) [L] | final tuned |
|---|---|---|
| Adam [L:1848-1849] | 4e-3 / - / 0.9 / 0.98 / 0.2 / 2e-4 / 3.23635; 4e-3 / - / 0.9 / 0.98 / 0.2 / 2e-4 / 3.23635 | LR 4e-3, $\beta_1$ 0.9, $\beta_2$ 0.98, warmup 0.2, WD 2e-4 |
| Muon [L:1852-1855] | 8e-3 / 1.6 / 0.95 / - / 3e-3 / 1.6e-4 / 3.18302; 8e-3 / 1.6 / 0.95 / - / 3e-3 / 3.2e-4 / 3.17795 | LR 8e-3, LR mult 1.6, $\beta_1$ 0.95, warmup 3e-3, WD 3.2e-4 |
| Shampoo [L:1858-1862] | 2e-3 / 32 / 0.9 / 0.98 / 5e-2 / 2e-4 / 3.18254; 2e-3 / 32 / 0.95 / 0.98 / 5e-2 / 2e-4 / 3.17796; 2e-3 / 32 / 0.95 / 0.98 / 5e-2 / 2e-4 / 3.17796 | LR 2e-3, LR mult 32, $\beta_1$ 0.95, $\beta_2$ 0.98, warmup 5e-2, WD 2e-4 |
| SOAP [L:1864-1867] | 3.2e-2 / - / 0.9 / 0.999 / 6.25e-3 / 2e-4 / 3.1751; same | LR 3.2e-2, $\beta_1$ 0.9, $\beta_2$ 0.999, warmup 6.25e-3, WD 2e-4 |

  ("-" means not applicable; the table's wandb links are not reproduced.)
- Claims [L:596-600, L:1884-1931]: with $\mu$P and $1/D$-scaled independent weight decay, Muon, SOAP and Shampoo achieve a roughly constant ~$1.4\times$ compute multiplier over AdamW ($\mu$P + $1/D$ WD) across 190M-1.4B; SP erodes it quickly. Perturbing the scaled LR or WD by factors of 2 never improves beyond a 0.1% noise floor (Fig. `fig:hyper_ablation` L:1889-1913), with "a slowly decreasing trend of optimal learning rates, potentially due to the increasing training horizon ... at even larger scales our learning rate scaling may break down" [L:1887]. For Muon, scaling LR and WD both as $1/\mathrm{width}$ improves over SP but falls short of $\mu$P + $1/D$ WD, speedup below $1.1\times$ at 1.4B [L:600]. Scaling only one of LR or WD diminishes gains for all four optimizers (Fig. `fig:all_optimizer_alternative_scaling` L:1921-1931). Compute multiplier $=C_\mathrm{Adam}/C_\mathrm{opt}$, with $C_\mathrm{Adam}$ from log-log linear interpolation/extrapolation of Adam's loss-compute pairs, FLOPs counted for forward and backward passes (not the optimizer transform, following Liu et al. 2025) with attention FLOPs included [L:596, L:1875-1882].
- Optimal tokens per parameter [L:643-644, L:1981-2029]: Adam 9.6, Muon 7.4 (ratio 1.3, vs 1.4 compute multiplier); with $\mu$P and constant independent WD optimal; optimal widths for compute budgets of the 190M, 380M, 640M models (Table `tab:optimal-tpp` L:2011-2029): Adam widths 576, 896, 1280 with loss 3.226039, 2.996272, 2.849975 and TPP 13.338798, 11.494327, 8.783869; Muon widths 704, 1024, 1344 with loss 3.157175, 2.943154, 2.805800 and TPP 6.607409, 7.071705, 7.325234.
- Spectral normalization at scale [L:2031-2060]: no advantage over $\mu$P for SOAP, Muon (affects only Adam layers) and Shampoo (fixed block size 512); for spectrally normalized Shampoo the optimal LR and WD shift toward smaller values at larger models (hypothesized due to the base model being tuned close to instability).

### 7.5 Other claims
- Alternative Muon LR scalings fail to transfer (Fig. `fig:muon-incorrect` L:1773-1790; App. G L:1795-1805): Muon-Kimi (multiply LR by $\gamma=0.2\sqrt{\max(d_\mathrm{in},d_\mathrm{out})}$, with or without further $\Theta(d_\mathrm{in}^{-1})$ Adam scaling) and "Muon $\Theta(d_\mathrm{in}^{-1})$" (Adam $\mu$P rule, "undershoots the learning rate in all layers"); only $\eta\sim\sqrt{d_\mathrm{out}/d_\mathrm{in}}$ transfers. Adding RMS alignment to AdaMuon does not fix the shifting optima.
- Stable rank [L:1732-1738, Fig. `fig:finite` L:1724-1730]: the update's stable rank is $\Theta(1)$ at the beginning of training and grows with width as training progresses (gamma "close to 1"), unless a constant block size is used; for grafted Shampoo and AdaMuon the spectral norm of the update decreases over time, so no time-independent LR gives $\Theta(1)$ feature learning; Muon and Shampoo without grafting transfer well; Adam transfers well despite RMS-like normalization because its update has low stable rank.
- SOAP finite width [L:1751-1753, Fig. L:1744-1749]: SOAP's update in the eigenbasis is dense even though gradient and moments are concentrated; alternative models of the spectral norm ($\Theta(\sqrt{d_\mathrm{in}}+\sqrt{d_\mathrm{out}})$, $\Theta(\sqrt{d_\mathrm{in}d_\mathrm{out}})$) did not give satisfactory transfer. Spectrally normalized SOAP (no blocking) still has inconsistent readout dynamics, fixed by Adam on the readout [L:1770].

### 7.6 Compute and limitations
- Hardware: TPU-v4 and TPU-v6e [L:2163]. Limitations stated [L:2170]: small scale relative to industry; no study of why these optimizers are more efficient.

## 8. Reference code pointers

- Code and wandb logs: https://github.com/charliezchen/scaling-matrix-preconditioning [L:250].
- modded-nanogpt (https://github.com/KellerJordan/modded-nanogpt) for zero-initialising output projections and the no-bias, no-learnable-RMSNorm Llama setup [L:1713, L:1809].
- FLOP counting following Levanter (`flop_utils.py`) [L:1882].
- Spectral normalization algorithm (online power iteration, following Large et al. 2024) [L:1756]: maintain estimate $v_t$ of the top singular vector of the update $A_t$; $y_t=A_tv_t$; $\hat\sigma_t=\|y_t\|$; $v_{t+1}=\dfrac{A_t^\top y_t}{\|A_t^\top y_t\|+\epsilon}$; skip the $v$ update if it would produce a vector of norm less than $0.5$; $v_0$ random unit vector; rescale $A_t\to\sqrt{d_\mathrm{out}/d_\mathrm{in}}A_t/\hat\sigma_t$ [L:1758]; "only two matrix-vector multiplies are needed per step per layer". For embedding layers: RMS normalization of the full embedding matrix instead (embedding viewed as $d_\mathrm{in}=1$, $d_\mathrm{out}=d_\mathrm{embd}$ vectors) [L:1760].
- The update rules of Appendix A are given in Section 2.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, sign of the Muon embedding/readout exponents.** [L:434] and [L:1711] define $\eta_\ell(D)=\eta_\mathrm{base}(D/D_\mathrm{base})^{-\alpha_\ell}$ and then state "when using Muon, $\alpha_\ell=0$ for hidden layers, $1/2$ for embedding, and $-1/2$ for readout". Table `tab:mup` gives Muon $\eta=\sqrt{d_\mathrm{out}/d_\mathrm{in}}$ [L:305]. For an embedding matrix with fixed input dimension (vocabulary or one-hot, $d_\mathrm{in}=\Theta(1)$) and $d_\mathrm{out}=D$ this is $\eta\propto D^{1/2}$, i.e. $\alpha=-1/2$; for the readout ($d_\mathrm{in}=D$, $d_\mathrm{out}$ fixed) it is $\eta\propto D^{-1/2}$, i.e. $\alpha=+1/2$. The printed values have the opposite signs. The orientation is fixed by the paper: $W\in\mathbb R^{d_\mathrm{out}\times d_\mathrm{in}}$ [L:357], the embedding is viewed as $d_\mathrm{in}=1$, $d_\mathrm{out}=d_\mathrm{embd}$ [L:1760], and only one dimension grows because the vocabulary is fixed at 96 [L:434]. So the printed "$1/2$ for embedding, $-1/2$ for readout" is inverted relative to the $D^{-\alpha}$ definition. The table agrees with `tests/references.py` `MUON_SPECTRAL`.
2. **VERIFIED, undefined symbol in the tables.** $n_\mathrm{blk}$ appears in Tables `tab:mup` [L:303] and `tab:mup-eps` [L:761, L:767] but is never defined; the derivation uses $(n_\mathrm{in}n_\mathrm{out})^{-(e_L+e_R)}$ [L:425, L:1048] and $\lambda_{ij}=\Theta(b_\mathrm{in}b_\mathrm{out}/d_\mathrm{out}^2)=\Theta\big(\frac{d_\mathrm{in}}{d_\mathrm{out}n_\mathrm{in}n_\mathrm{out}}\big)$ [L:1004]; both the $\eta$ cell ($n_\mathrm{blk}^{e_L+e_R}$ [L:303] vs $(n_\mathrm{in}n_\mathrm{out})^{-(e_L+e_R)}$ [L:425, L:1048]) and the $\epsilon$ cell $\frac{d_\mathrm{in}}{L^2d_\mathrm{out}n_\mathrm{blk}}$ [L:767] force $n_\mathrm{blk}=n_\mathrm{in}n_\mathrm{out}$ (recomputed: $\frac{b_\mathrm{in}b_\mathrm{out}}{d_\mathrm{out}^2}=\frac{d_\mathrm{in}d_\mathrm{out}}{n_\mathrm{in}n_\mathrm{out}d_\mathrm{out}^2}$). The identification is consistent but implicit.
3. **VERIFIED, typo/ambiguity.** [L:1050] writes "$\eta=\Theta\big(\frac{d_\mathrm{out}}{d_\mathrm{in}}\big)^{1-e_L-e_R}$" with the exponent outside $\Theta$; [L:943] and [L:1581] write it inside. Cosmetic.
4. **VERIFIED, inconsistent presentation of the update rules.** The Appendix A Shampoo rule has one $\epsilon$ for both sides [L:712] while the main text and derivation use $\epsilon_L,\epsilon_R$ [L:262, L:884]; the SOAP rule in Appendix A has no bias correction on $V_t$ [L:724] while Adam and Shampoo do [L:700-701, L:710-711]. The derivations do not depend on these.

Cross-checks done with no error found: unblocked limits of the blocked SOAP cells ($b_\mathrm{out}=d_\mathrm{out}$, $b_\mathrm{in}=d_\mathrm{in}$ gives $\eta=\sqrt{d_\mathrm{out}/d_\mathrm{in}}$, $\epsilon=\sqrt{d_\mathrm{in}/d_\mathrm{out}}$, equal to [L:1172, L:1203]); the Shampoo depth exponent ($\lambda\propto L^{-2}$, $\delta\propto L^{-1}$ gives $\eta\propto L^{1-2(e_L+e_R)}$, matching [L:1637] and [L:303]); the blocked-SOAP cases 1-3 ([L:1317], [L:1354], [L:1390]) against the unified formula [L:1407-1410]; the Adam limit of blocked Shampoo [L:426, L:1050].

### 9b. Discrepancies between this paper and our files

Compared against `docs/research/preconditioned_transfer.md` (153 lines). `tests/references.py` records this paper's grafting lr (`GRAFTING_LR`) but none of its Shampoo, SOAP, AdaMuon or $\epsilon$ rules; `MUON_SPECTRAL` [`tests/references.py:87-91`, attributed there to Scion's All-Spectral LMO scale, not to this paper] records Muon lr exponents input $n^{1/2}$, hidden $1$, output $n^{-1/2}$ in width $n$. That agrees with Table `tab:mup`'s $\sqrt{d_\mathrm{out}/d_\mathrm{in}}$ [L:305] (input layer $d_\mathrm{in}=\Theta(1)$, output layer $d_\mathrm{out}=\Theta(1)$) and with the sign reading in 9a item 1, not with the printed sentence at [L:434].

1. **Version.** `preconditioned_transfer.md:5` says "arXiv:2512.05620 (v1, 5 Dec 2025)"; the pinned source is v2 (`docs/papers/sources.txt:18`). Dates are not in the TeX; rules below were checked against v2.
2. **AdaMuon depth.** `preconditioned_transfer.md:48-49` says "Depth (SOAP, Muon, AdaMuon): LR has no L factor ... only ε picks up 1/L (or 1/L² for Shampoo ...)". For AdaMuon the paper says neither $\eta$ nor $\epsilon$ acquires any $L$ dependence [L:1670-1671; table cell L:770: $\sqrt{1/(d_\mathrm{in}d_\mathrm{out})}$ with no $L$]. Only Muon ($\frac1L\sqrt{d_\mathrm{in}/d_\mathrm{out}}$ [L:769]) and SOAP ($\frac1{Ld_\mathrm{out}}$ [L:768]) have $\epsilon\propto1/L$, and Shampoo $1/L^2$ [L:767]. (Lines 33-35 of the note's table are correct for AdaMuon.)
3. **Muon embedding/readout exponents.** `preconditioned_transfer.md:46-47` states embedding LR $\propto d^{1/2}$, readout $\propto d^{-1/2}$. This agrees with Table `tab:mup` ($\sqrt{d_\mathrm{out}/d_\mathrm{in}}$ [L:305]) and with `tests/references.py` `MUON_SPECTRAL`, but not with the printed sentence "$\alpha_\ell$ ... $1/2$ for embedding, and $-1/2$ for readout" [L:434, L:1711] when $\eta_\ell\propto(D/D_\mathrm{base})^{-\alpha_\ell}$. See 9a item 1 (VERIFIED).
10. **SGD and Adam vs `TP5_TABLE3`.** The paper's SGD $\eta=d_\mathrm{out}/d_\mathrm{in}$ [L:830] (width exponents input $1$, hidden $0$, output $-1$) and Adam $\eta=1/d_\mathrm{in}$ [L:866] (input $0$, hidden $-1$, output $-1$) match `tests/references.py:23-24` `TP5_TABLE3` (`sgd_lr`, `adam_lr`) with no gauge shift, since the paper has no multipliers.
4. **Speedups.** `preconditioned_transfer.md:137-138` says "Muon 1.4×, Shampoo 1.3× over AdamW". The text only says the three optimizers achieve "near $1.4\times$" [L:189, L:596, L:247]; per-optimizer numbers are in `compute_multiplier.pdf` (not in the TeX), so the 1.3x for Shampoo cannot be confirmed from the source. The 1.3 in the paper is the ratio of Adam's to Muon's optimal TPP [L:1985], (note line 140).
5. **Adam depth $\epsilon$.** `preconditioned_transfer.md:31` gives Adam $\epsilon$ as "$1/d_\mathrm{out}$ (width); $1/(Ld_\mathrm{out})$ with depth" as if from the paper. The paper states Adam $\epsilon=\epsilon'/d_\mathrm{out}$ [L:854] and the $1/L$ only through the SOAP cell with $e_L=e_R=0$ [L:768, L:1415 + L:1662-1667]; it never states a depth rule for Adam itself. The value is consistent with the paper's cells, it is an inference.
6. **Weight-decay gloss.** `preconditioned_transfer.md:91-92` writes "μP prescribes Θ(1) independent weight decay (per-step shrink η·λ constant)". The paper states only "$\mu$P prescribes a $\Theta(1)$ independent weight decay $\lambda$" [L:549] and never writes the update equation; the parenthetical is our gloss and is not in the source.
7. **$n_\mathrm{blk}$ definition.** `preconditioned_transfer.md:21` defines $n_\mathrm{blk}=n_\mathrm{in}n_\mathrm{out}$. Implicit in the paper (9a item 2), consistent.
8. **Everything else checked and matching**: table rows at note lines 30-36 vs [L:760-771] (Shampoo, SOAP, Muon, AdaMuon, grafting $\eta$ and $\epsilon$; SGD $d_\mathrm{out}/d_\mathrm{in}$ [L:830]); SOAP specializations at note line 43-45 vs [L:1415-1418]; init rule at note line 51-53 vs [L:784]; blocked Shampoo at note line 70-72 vs [L:1048]; Muon-as-Shampoo with $e_L+e_R=1/2$ vs [L:1053]; base hyperparameters at note lines 141-142 vs Table `tab:fineweb_tuning` [L:1848-1867] (note omits the Muon WD 3.2e-4 and warmups; values it gives match); optimal TPP 9.6 and 7.4 vs [L:644, L:2004]; Muon-Kimi and Adam-$\mu$P-for-Muon failures vs [L:1797-1801].
9. **Cross-reference to Ishikawa and Karakida (`second_order_mup.md`)**: the note's line 39 says unblocked Shampoo "reproduces Ishikawa & Karakida" (as does the paper [L:392]). Using the rules of that paper (Proposition 4.1, with $e_A=e_B=e$ and $c$ defined by $\eta=\eta'/M^{c}$), Shampoo's input/hidden/output $c=e-1,0,1-e$ give $\eta\propto(d_\mathrm{out}/d_\mathrm{in})^{1-e}$, i.e. the same as the present paper's unblocked Shampoo cell with $e=e_L+e_R$; see `docs/papers/second_order_mup.md` 9b.

## Literal TeX excerpts

Verbatim lines of `main.tex` (runs of spaces collapsed); `% [L:N]` is the source line number, not TeX.

```tex
\textbf{Shampoo ($e_L$, $e_R$)} & \textbf{SOAP ($e_L$, $e_R$)} & \textbf{Muon} & \textbf{AdaMuon} & \textbf{Grafting $Q_1 \# Q_2$} \\ % [L:301]
$\displaystyle \frac{(\dout/\din)^{1-(e_L+e_R)}}{L^{\,2(e_L+e_R)-1}\, n_{\mathrm{blk}}^{e_L+e_R}}$ & % [L:303]
$\displaystyle \frac{b_\mathrm{out}^{\,e_L/2}\,b_\mathrm{in}^{\,e_R/2}}{\din}$ & % [L:304]
$\displaystyle \sqrt{\frac{\dout}{\din}}$ & % [L:305]
$\displaystyle \frac{1}{\din}$ & % [L:306]
$\eta_{Q_1}$ \\ % [L:307]
$\eta$ & % [L:760]
$\displaystyle \frac{(\dout/\din)^{1-(e_L+e_R)}}{L^{\,2(e_L+e_R)-1}\, n_{\mathrm{blk}}^{\,e_L+e_R}}$ & % [L:761]
$\displaystyle \frac{b_\mathrm{out}^{\,e_L/2}\,b_\mathrm{in}^{\,e_R/2}}{\din}$ & % [L:762]
$\displaystyle \sqrt{\frac{\dout}{\din}}$ & % [L:763]
$\displaystyle \frac{1}{\din}$ & % [L:764]
$\eta_{Q_1}$ \\ % [L:765]
$\epsilon$ & % [L:766]
$\displaystyle \frac{\din}{L^{2}\,\dout\, n_{\mathrm{blk}}}$ & % [L:767]
$\displaystyle \frac{b_\mathrm{out}^{\,e_L/2}\,b_\mathrm{in}^{\,e_R/2}}{L\dout}$ & % [L:768]
$\displaystyle \frac{1}{L}\sqrt{\frac{\din}{\dout}}$ & % [L:769]
$\displaystyle \sqrt{\frac{1}{\din\dout}}$ & % [L:770]
$\displaystyle \frac{1}{\eta_{Q_2}}\sqrt{\frac{\dout}{\din}}$ \\ % [L:771]
\eta = \Theta\qty(\tfrac{\dout}{\din}), % [L:830]
\paragraph{Example: Shampoo with Adam Grafting.} While an explicit calculation in the style above suffices, the spectral norm condition \citep{yang2023spectral} provides an easy alternative to reason about grafting, which normalizes the Shampoo update's Frobenius norm by that of Adam's. Since the preconditioner leaves Shampoo's update $\Theta(1)$-rank, its Frobenius norm scales identically with its spectral norm, a relation that holds also for Adam due to Adam update being low \emph{stable} rank \citep{yang2023spectral, yang2023iv}. Consequently, $\norm{Q_\mathrm{Adam\#Shampoo}(G)}_2 \sim \norm{Q_\mathrm{Adam}(G)}_2$, so with Adam grafting the learning rate should scale as if directly using Adam. More generally, $Q_1\#Q_2$ should scale the learning rate as if directly using $Q_1,$ as long as the stable rank of both optimizers have ratio $\Theta(1).$ % [L:428]
Assuming both $Q_1(G)$ and $Q_2(G)$ have $\Theta(1)$ rank, which we have shown for Shampoo but generalization to other optimizers in this work is straightforward, $\norm{Q_1(G)}_F \sim \norm{Q_1(G)}_2$ and $\norm{Q_2(G)}_F \sim \norm{Q_2(G)}_2.$ Let $\eta_{Q_2}$ denote the \mup\ learning rate for $Q_2,$ by construction $\eta_{Q_2}\norm{Q_2(G)}_2 \norm{x'}_2 \sim \sqrt{\dout},$ due to the alignment between $Q_2(G)$ and $x',$ which shows $\norm{Q_2(G)}_F \sim \frac{1}{\eta_{Q_2}}\sqrt{\frac{\dout}{\din}}.$ $\epsilon$ should match the scale of $\norm{Q_2(G)}_F$, so % [L:1127]
after which scaling by $\norm{Q_1(G)}_F$ sets $Q(G)x' \sim Q_1(G) x',$ so learning rate should now follow $\eta_{Q_1}.$ % [L:1131]
\subsection{Stable Rank is Not $\Theta(1)$ in Width in Late Training} \label{app:stable-rank} % [L:1732]
\Cref{fig:finite} shows the stable rank and spectral norm of the per-step parameter update throughout training for a range of widths under a fixed base learning rate in \mup. We show them for the up-projection in the first MLP layer, but other hidden layers behave similarly. Unlike Adam, whose elementwise preconditioner is known to be incapable of increasing the stable rank of the update beyond $\Theta(1)$ \citep{yang2023spectral}, matrix-preconditioned updates have low, $\Theta(1)$ stable rank only at the beginning of training, and achieve high stable ranks that scale with width as training progresses. When using a fixed block size, the preconditioner is less expressive and the stable rank remains nearly width-independent throughout training. % [L:1733]
As a result, for optimizers that always normalize the update RMS to $\Theta(1)$ after matrix-preconditioning (without blocking), the spectral norm of the update decreases over time. Both Shampoo with Adam-grafting and AdaMuon apply such normalization, through grafting and elementwise scaling respectively. For these optimizers, no time-independent learning rate can ensure $\Theta(1)$ feature learning (translating to $\Theta(1)$ spectral norm for hidden layers) throughout training, since early and late training require the learning rate to scale differently with width. As \mup\ sets the learning rate based on the infinite-width limit, which effectively focuses on early training, the learning rate is too small for the bulk of training, explaining the increasing trend of optimal learning rates in \Cref{fig:width-scaling}. % [L:1735]
Naturally, one might think it therefore makes sense to scale the learning rate instead based on the equilibrated stable rank, which appears to scale as $\Theta(\mathrm{width}^\gamma)$ for some $\gamma$ close to 1, but this would necessarily lead to instability in early training. By contrast, spectral normalization produces the right update scale throughout training by making time-dependent adjustments. % [L:1736]
Finally, note that it is the combination of high stable rank with RMS or Frobenius-based normalization that breaks \mup's learning rate transfer. For example, Muon and Shampoo without grafting show near-perfect learning rate transfer under \mup\ (\Cref{fig:width-scaling}). Adam also shows good learning rate transfer despite applying RMS-like normalization \citep{yang2022tensor}, because it does not produce a high stable-rank update due to an inexpressive preconditioner \citep{yang2023spectral}. % [L:1738]
```
