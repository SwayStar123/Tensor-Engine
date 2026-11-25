# Training Deep Learning Models with Norm-Constrained LMOs (Scion)
arXiv 2502.07529v2 · Thomas Pethick, Wanyun Xie, Kimon Antonakopoulos, Zhenyu Zhu, Antonio Silveti-Falls, Volkan Cevher · source: references/papers/scion/ICML2025_Pethick_Spectral_FW.tex. This is the arXiv main file: `00README.json` lists it as `toplevel`, and it `\input`s `preamble`, `Pethick_Spectral_FW_abstract` and `Pethick_Spectral_FW_body`, which `\input` the `Sections/*.tex` files (Introduction, SuppPreliminaries, Setup, SuppMethod, Method, RelatedWork, Analysis, SuppExperiments, Experiments; Method also inputs SuppTransferSetup and SuppTransferProof). The figures are PDFs.

Anchor convention: `[X:N]` = `[tex: Sections/X.tex:N]` relative to `references/papers/scion/`; `[body:N]` = `Pethick_Spectral_FW_body.tex`; `[main:N]` = `ICML2025_Pethick_Spectral_FW.tex`. Paper labels are given as `label`. Lines starting with `%` in the TeX are not part of the paper.

Theorem numbers in the PDF are not in the TeX (auto-numbered); statements are identified by `\label`.

## 1. Scope and setting

- Framework: optimizers built from the **linear minimization oracle** over a norm ball, $\mathrm{lmo}(s)\in\arg\min_{\|x\|\le\rho}\langle s,x\rangle$ [Setup:10-13]. Two algorithms: **uSCG** (unconstrained, $x^{k+1}=x^k+\gamma_k\,\mathrm{lmo}(d^k)$) and **SCG** (constrained, $x^{k+1}=(1-\gamma_k)x^k+\gamma_k\,\mathrm{lmo}(d^k)$), with $d^k$ a gradient average (momentum) [Method:1-53, Setup:36].
- Instantiated per layer with operator norms between activation norms: **Scion** (constrained, SCG) and **Unconstrained Scion** (uSCG) [Method:266-269, SuppMethod:1-18]. Table `tbl:lmo` shows that normalized SGD, signSGD, Signum and Muon are uSCG with different norm choices [Introduction:2-26].
- Architectures in theory: a linear MLP as running example [Method:174-180]; an $L$-layer MLP with elementwise activation (Lipschitz, $\sigma(0)=0$) for the transfer lemma [SuppTransferSetup:5-22]. Experiments: MLP, 3-layer GPT, NanoGPT (124M to 3B), CNN (airbench, CIFAR10), DeiT-base on ImageNet [Experiments, SuppExperiments].
- Scaling axis: width only (learning-rate transfer across width). No depth, batch or duration scaling rules are derived. A batch-size sweep and a depth-36 3B run are empirical only [Experiments:25-56].
- Proved vs empirical: (i) nonconvex stochastic convergence rates for uSCG/SCG (Section 5, Analysis); (ii) a width-invariance lemma for the "maximal update" learning rate, proved under batch size 1, momentum $\alpha_k=1$, and "$\simeq$" steps with a no-cancellation caveat [Method:309-333, SuppTransferProof]; (iii) all other claims are empirical.
- Optimizers compared: AdamW, Muon (practical version with AdamW on first and last layer and Nesterov momentum [Experiments:4]), Scion, Unconstrained Scion.

## 2. Notation and definitions

Macros (preamble.tex:131-133 and 109-116): `\lmo` = $\operatorname{lmo}$, `\sign` = $\operatorname{sign}$, `\RMS` = $\mathrm{RMS}$, `\norm{x}` = $\left\|x\right\|$, `\R` = $\mathbb R$, `\fmin` = $f^\star$, `\diag`, `\argmin`, `\argmax` as usual. `\Scion`, `\uScion` = the names Scion and Unconstrained Scion.

- Problem [Setup:1-8, `eq:min`]: $\min_{x\in\mathcal X}f(x)$; $\mathcal X=\mathbb R^d$ (unconstrained) or $\mathcal X=\mathcal D:=\{x\mid\|x\|\le\rho\}$.
- **LMO** [Setup:10-13, `eq:lmo`]: $\operatorname{lmo}(s)\in\arg\min_{x\in\mathcal D}\langle s,x\rangle$. Properties [Setup:17-18]: scale invariant, $\operatorname{lmo}(a\cdot s)=\operatorname{lmo}(s)$ for $a>0$; $\|\operatorname{lmo}(s)\|\le\rho$ "by construction"; "only the direction of the input $s$ that matters". On a norm ball, $\langle s,\operatorname{lmo}(s)\rangle=-\rho\|s\|_*$ [SuppPreliminaries:25].
- Fenchel conjugate $h^*(s)=\sup_{x}\{\langle s,x\rangle-h(x)\}$, $\partial h^*(s)=\arg\max_x\{\langle s,x\rangle-h(x)\}$ [SuppPreliminaries:3-14]. $\operatorname{lmo}(s)=\partial h^*(-s)$ with $h=\iota_{\mathcal D}$ [SuppPreliminaries:15-26].
- **Sharp operator** [SuppPreliminaries:27-38]: $s^\sharp\in\arg\max_x\{\langle s,x\rangle-\tfrac12\|x\|^2\}=\partial h^*(s)$ with $h=\tfrac12\|x\|^2$; $\langle s,s^\sharp\rangle=\|s^\sharp\|^2=\|s\|_*^2$.
- Relation [SuppPreliminaries:41, `eq:lmo:sharp`], for $\mathcal D=\{\|x\|\le\rho\}$: $$s^\sharp=-\tfrac1\rho\|s\|_*\operatorname{lmo}(s).$$ The lmo is scale invariant; the sharp operator is not ($[a s]^\sharp=a[s]^\sharp$) [SuppPreliminaries:44]. Steepest descent $x^{k+1}=x^k-\gamma[\nabla f(x^k)]^\sharp$ [SuppPreliminaries:46-50]; uSCG is "a normalized variant of steepest descent with momentum" [SuppPreliminaries:52]. Also in Related Work [RelatedWork:13-16, `eq:SSD`]: $x^{k+1}=x^k-\gamma[g^k]^\sharp=x^k+\tfrac\gamma\rho\|g^k\|_*\operatorname{lmo}(g^k)$.
- Conditional gradient [Setup:20-25, `eq:CG`]: $x^{k+1}=(1-\gamma_k)x^k+\gamma_k\operatorname{lmo}(\nabla f(x^k))$, $\gamma_k\in(0,1)$.
- Momentum (averaging) [Setup:36, `eq:mom`]: $d^k=(1-\alpha_k)d^{k-1}+\alpha_k\nabla f(x^k,\xi_k)$, $\alpha_k\in(0,1]$.
- **uSCG** [Method:2-9, `eq:uSCG`, Algorithm `alg:uSCG` at Method:14-27]: $x^{k+1}=x^k+\gamma_k\operatorname{lmo}(d^k)$, $\gamma_k\in(0,1)$, $d^0=0$, $d^k\leftarrow\alpha_k\nabla f(x^k,\xi_k)+(1-\alpha_k)d^{k-1}$; return $\bar x^n$ drawn uniformly from $\{x^1,\dots,x^n\}$. "the update always has the same magnitude regardless of the size of the gradient average $d^k$" [Method:10].
- **SCG** [Method:31-36, `eq:SCG`, Algorithm `alg:SCG` at Method:40-53]: $x^{k+1}=(1-\gamma_k)x^k+\gamma_k\operatorname{lmo}(d^k)$, $x^1\in\mathcal D$.
- **Weight decay link** [Method:59-66]: $x^{k+1}=x^k+\gamma_k\operatorname{lmo}(d^k)-\gamma_k\mu x^k$ with $\mu\in[0,1]$ interpolates between uSCG ($\mu=0$) and SCG ($\mu=1$); for $\mu\in(0,1)$ it is an instance of SCG with radius $\rho'=\rho/\mu$ and stepsize $\gamma_k'=\gamma_k\mu$. Hence all methods of Table `tbl:lmo` with weight decay satisfy a norm bound $\rho/\mu$ [Method:65].
- **Insight `insight:weight-decay`** [Method:69-75]: (i) SCG guarantees $\|x\|\le\rho$; (ii) uSCG guarantees $\|x\|\le\rho\sum_{k=1}^n\gamma_k$.
- **Operator norm** [Method:191-196, `eq:opnorm`]: $\|A\|_{\alpha\to\beta}:=\max_{z\ne0}\|Az\|_\beta/\|z\|_\alpha=\sup_{\|z\|_\alpha=1}\|Az\|_\beta$. $\|z\|_{\mathrm{RMS}}:=\tfrac1{\sqrt d}\|z\|_2$ for $z\in\mathbb R^d$ [Method:188]. $\|\cdot\|_{\mathcal S_\infty}$ = spectral norm.
- Activation bounds required [Method:182-188]: (i) $\tfrac1{d_{out}}\|h_\ell(z)\|_1\le1$ (average entry), (ii) $\|h_\ell(z)\|_{\mathrm{RMS}}\le1$ (typical entry), (iii) $\|h_\ell(z)\|_\infty\le1$ (maximum entry). Assuming each layer's input is bounded in $\|\cdot\|_\alpha$, this places operator-norm constraints on $W_\ell$ and norm constraints on $b_\ell$ [Method:189].
- $\|A\|_{\mathrm{RMS}\to\mathrm{RMS}}=\sqrt{d_{in}/d_{out}}\,\|A\|_{2\to2}=\sqrt{d_{in}/d_{out}}\,\|A\|_{\mathcal S_\infty}$, $A\in\mathbb R^{d_{out}\times d_{in}}$ [Method:221].
- Vector norm bounds [Method:209-212, `eq:vectornorm:bounds`]: $\|z\|_\infty\le\|z\|_2\le\|z\|_1\le\sqrt d\|z\|_2\le d\|z\|_\infty$.
- **Fact** `lem:operator:bound` [Method:201-207]: for some $\rho>0$, (i) $\|z\|_\beta\le\rho\|z\|_c\ \forall z\Rightarrow\|A\|_{\alpha\to\beta}\le\rho\|A\|_{\alpha\to c}$; (ii) $\|z\|_\alpha\ge\tfrac1\rho\|z\|_c\ \forall z\Rightarrow\|A\|_{\alpha\to\beta}\le\rho\|A\|_{c\to\beta}$.
- **Joint norm over layers** [Method:225-228, `eq:norm:NN`]: $$\|x\|:=\max_{\ell\in[L]}\tfrac1{\rho_\ell}\max\{\|W_\ell\|_{\alpha_\ell\to\beta_\ell},\ \|b_\ell\|_{\beta_\ell}\}\le1,$$ $\rho_\ell$ a layerwise scaling factor of the constraint radius. "What is particularly convenient algorithmically for the $\ell_\infty$-norm is that the layerwise lmos can be computed separately" [Method:229].
- **(Unconstrained) Scion**, Algorithm `alg:scion` [SuppMethod:1-18]: input horizon $n$, init $x^1=(W_1^1,\dots,W_L^1)$, $d^0=0$, momentum $\alpha_k\in(0,1]$, stepsize $\gamma\in(0,1)$, radii $\rho_i\in\mathbb R_+$. For $k=1..n-1$: sample $\xi_k$; $d^k\leftarrow\alpha_k\nabla f(x^k,\xi_k)+(1-\alpha_k)d^{k-1}$; for all $\ell\in[L]$ $$x_\ell^{k+1}\leftarrow\begin{cases}x_\ell^k+\gamma\rho_\ell\operatorname{lmo}_{\|\cdot\|_{\alpha_\ell\to\beta_\ell}}(d_\ell^k)&\text{unconstrained}\\(1-\gamma)x_\ell^k+\gamma\rho_\ell\operatorname{lmo}_{\|\cdot\|_{\alpha_\ell\to\beta_\ell}}(d_\ell^k)&\text{else}\end{cases}$$ Return $x^n$. Footnote [SuppMethod:17]: SCG and uSCG with the layerwise norm of `eq:norm:NN`; biases ignored for simplicity.
- Muon, as stated by the paper [RelatedWork:28-44, `eq:Muon`]: $G^k=g^k+\beta G^{k-1}$; $x^{k+1}=x^k+\gamma\operatorname{lmo}(g^k+\beta G^k)$ if Nesterov, $x^k+\gamma\operatorname{lmo}(G^k)$ otherwise; "where the lmo corresponds implicitly to the spectral norm". $d^k=\alpha G^k$ with $\alpha=1-\beta$; since the lmo is scale invariant, Muon (non-Nesterov) is exactly uSCG [RelatedWork:41-44]. Muon "ignores the scaling $\|\cdot\|_*$" of steepest descent (`eq:SSD`), so it uses the lmo over the spectral norm, not the sharp operator [RelatedWork:29].
- ALMOND (Averaged LMO directioNal Descent), Algorithm `alg:ALMOND` [Analysis:539-552]: $d^k\leftarrow\alpha\operatorname{lmo}(\nabla f(x^k,\xi_k))+(1-\alpha)d^{k-1}$, $x^{k+1}\leftarrow x^k+\gamma d^k$, momentum $\alpha\in(0,1)$. Average the lmos instead of the gradients; "relies on large batches" [Analysis:537].
- Analysis notation [Analysis:42-47]: $\lambda^k:=d^k-\nabla f(x^k)$; $D_2:=\max_{x,y\in\mathcal D}\|x-y\|_2$; $\rho_2:=\max_{x\in\mathcal D}\|x\|_2$; $\zeta:=\max_{x\in\mathcal X}\|x\|_*/\|x\|_2$; $L_2$ = Lipschitz constant of $\nabla f$ w.r.t. $\|\cdot\|_2$.

## 3. Assumptions

- `asm:Lip` [Analysis:2-10]: $\nabla f$ is $L$-Lipschitz, $\|\nabla f(x)-\nabla f(x)\|_*\le L\|x-y\|$ for all $x,y\in\mathcal X$ (the TeX has $\nabla f(x)-\nabla f(x)$ on the left; see 9a), $L\in(0,\infty)$; $f$ bounded below by $f^\star$. Remark [Analysis:12]: for uSCG, Lipschitz continuity is only needed locally within radius $\gamma\rho$.
- `asm:stoch` [Analysis:16-30]: (`asm:stoch:unbiased`) $\mathbb E_\xi[\nabla f(x,\xi)]=\nabla f(x)$; (`asm:stoch:var`) $\mathbb E_\xi[\|\nabla f(x,\xi)-\nabla f(x)\|_2^2]\le\sigma^2$ for all $x\in\mathcal X$.
- Momentum conventions [Analysis:34, 49]: constant $\alpha\in(0,1)$ except $\alpha=1$ at the first iteration $k=1$, or vanishing $\alpha_k\searrow0$. Constant stepsize depending on horizon $n$.
- `assumption:input_data` [SuppTransferSetup:27-33]: samples $(z,y)\sim\mathcal P$, $z\in\mathbb R^{d_0}$, $y\in\mathbb R^{d_L}$; $z$ has bounded second moments, $\|z\|_2^2<\infty$.
- `assumption:initialization` [SuppTransferSetup:35-44]: "for the stability of the maximal update learning rate" (Yang et al. 2023): $\|W^{(\ell)}\|_{\mathcal S_\infty}=\Theta\big(\sqrt{d_\ell/d_{\ell-1}}\big)$. Semi-orthogonal init and (w.h.p.) Gaussian init satisfy it.
- `assumption:lmo_choice` [SuppTransferSetup:47-62]: layerwise lmos of Tables `tbl:parameter:lmo`, `tbl:parameter:lmo:1hot`. First layer: $\operatorname{lmo}(\nabla_{W^{(1)}}\mathcal L)=\max\big(1,\sqrt{d_{out}/d_{in}}\big)U^{(1)}V^{(1)\top}$ with $W^{(1)}=U^{(1)}\Lambda^{(1)}V^{(1)\top}$ the reduced SVD; each layer $\ell\in\{2,\dots,L\}$: $\operatorname{lmo}(\nabla_{W^{(\ell)}}\mathcal L)=\sqrt{d_{out}/d_{in}}\,U^{(\ell)}V^{(\ell)\top}$ (no minus sign in the TeX; see 9a). Remark [SuppTransferSetup:63-66]: consistent with Spectral→Spectral→Spectral; results also hold for ColNorm→Spectral→Spectral by the 1-hot equivalence.
- Setting for the transfer lemma [SuppTransferSetup:71-83]: batch size 1; general losses (MSE, logistic, ...); "maximal update" heuristic from Yang et al. 2021: the learning rate $\gamma^*$ for which $\mathbb E[(\Delta f_i^{(\ell)}(z))^2]\simeq1$, expectation over the initialization.
- Lemma `lemma:mu_transfer` conditions [Method:311-320]: widths $d_0,\dots,d_L$ with $d_1\ge d_0$, $d_0$ a fixed constant; activation $\sigma$ with Lipschitz constant $L_\sigma$ and $\sigma(0)=0$.

## 4. Rules / parameterization tables

All rules here are for the lmo-based (sign-like, scale-invariant) update. The paper gives no Adam/SGD parameterization table and no explicit "learning-rate exponent in width" table: the width dependence is carried by the lmo scaling factors below, with $\gamma$ held width-independent.

### 4.1 Table `tbl:lmo`: special cases of uSCG [Introduction:2-26]

Caption [Introduction:3-6]: "Special instantiations of uSCG according to different choices of norm. The reduced SVD is given as $d=U\operatorname{diag}(\sigma)V^\top$. Weight decay is captured by SCG, which provides explicit control on the norm of the parameters." Columns: Method | $\alpha_k$ | Problem | lmo constraint set $\mathcal D$ | lmo | Reference.

| Method | $\alpha_k$ | Problem | $\mathcal D$ | lmo | Reference |
|---|---|---|---|---|---|
| Normalized SGD [Introduction:16] | $1$ | Unconstrained | Euclidean $\|\cdot\|_2$-ball | $-\rho\tfrac{d}{\|d\|_2}$ | Hazan et al. 2015 |
| Momentum Normalized SGD [Introduction:17] | $[0,1]$ | Unconstrained | Euclidean $\|\cdot\|_2$-ball | $-\rho\tfrac{d}{\|d\|_2}$ | Cutkosky & Mehta 2020 |
| SignSGD [Introduction:19] | $1$ | Unconstrained | Max-norm $\|\cdot\|_\infty$-ball | $-\rho\operatorname{sign}(d)$ | Bernstein et al. 2018, Thm. 1, footnote 2 |
| Signum [Introduction:20] | $[0,1]$ | Unconstrained | Max-norm $\|\cdot\|_\infty$-ball | $-\rho\operatorname{sign}(d)$ | Bernstein et al. 2018, Thm. 3, footnote 2 |
| Muon, footnote 1 [Introduction:22] | $[0,1]$ | Unconstrained | Spectral $\|\cdot\|_{\mathcal S_\infty}$-ball | $-\rho UV^\top$ | Jordan et al. 2024 |

Footnotes [Introduction:28-29]: 1 "With non-Nesterov based momentum." 2 "The theoretical guarantee relies on increasing batch size."

### 4.2 Table `tbl:operatornorms`: example operator norms and lmos [Method:85-103]

Caption [Method:87]: "Example operator norms and the associated lmos of a matrix $A\in\mathbb R^{d_{out}\times d_{in}}$. The reduced SVD is given as $A=U\operatorname{diag}(\sigma)V^\top$, sign acts elementwise, $\operatorname{col}_j(A):=A_{\cdot,j}$ and $\operatorname{row}_i(A):=A_{i,\cdot}$. Note that this table is not exhaustive." The lmo is for the unit ball of the norm in the row above it.

| | $1\to\mathrm{RMS}$ (ColNorm) | $1\to\infty$ (Sign) | $\mathrm{RMS}\to\mathrm{RMS}$ (Spectral) | $\mathrm{RMS}\to\infty$ (RowNorm) |
|---|---|---|---|---|
| **Norm** [Method:96] | $\max_j\tfrac1{\sqrt{d_{out}}}\|\operatorname{col}_j(A)\|_2$ | $\max_{i,j}\lvert A_{i,j}\rvert$ | $\sqrt{d_{in}/d_{out}}\,\|A\|_{\mathcal S_\infty}$ | $\max_i\sqrt{d_{in}}\,\|\operatorname{row}_i(A)\|_2$ |
| **LMO** [Method:98] | $\operatorname{col}_j(A)\mapsto-\sqrt{d_{out}}\,\tfrac{\operatorname{col}_j(A)}{\|\operatorname{col}_j(A)\|_2}$ | $A\mapsto-\operatorname{sign}(A)$ | $A\mapsto-\sqrt{d_{out}/d_{in}}\,UV^\top$ | $\operatorname{row}_i(A)\mapsto-\tfrac1{\sqrt{d_{in}}}\tfrac{\operatorname{row}_i(A)}{\|\operatorname{row}_i(A)\|_2}$ |

### 4.3 Table `tbl:parameter:lmo`: lmo per parameter, general inputs [Method:106-140]

Caption [Method:108]: "The choice of lmo can be different between layers and can depend on the assumptions on the input. For simplicity we overload notation and write the reduced SVD as $W_\ell=U\operatorname{diag}(\sigma)V^\top\in\mathbb R^{d_{out}\times d_{in}}$ for all $\ell\in[L]$." Columns: Parameter: $W_1$ (image domain) | $\{W_\ell\}_{\ell\in[2,\dots,L-1]}$ | $W_L$ (three sub-columns) | $b_\ell$.

| | $W_1$ (image domain) | $W_\ell$, $\ell\in[2..L-1]$ | $W_L$ (a) | $W_L$ (b) | $W_L$ (c) | $b_\ell$ |
|---|---|---|---|---|---|---|
| **Norm** [Method:118] | $\mathrm{RMS}\to\mathrm{RMS}$ | $\mathrm{RMS}\to\mathrm{RMS}$ | $\mathrm{RMS}\to\mathrm{RMS}$ | $\mathrm{RMS}\to\infty$ | $1\to\infty$ | $\mathrm{RMS}$ |
| **LMO** [Method:121-127] | $-\max\big(1,\sqrt{d_{out}/d_{in}}\big)UV^\top$ | $-\sqrt{d_{out}/d_{in}}\,UV^\top$ | $-\sqrt{d_{out}/d_{in}}\,UV^\top$ | $\operatorname{row}_i(W_L)\mapsto-\tfrac1{\sqrt{d_{in}}}\tfrac{\operatorname{row}_i(W_L)}{\|\operatorname{row}_i(W_L)\|_2}$ | $-\tfrac1{d_{in}}\operatorname{sign}(W_L)$ | $-\tfrac{b_\ell}{\|b_\ell\|_{\mathrm{RMS}}}$ |
| **Init.** [Method:128-135] | Semi-orthogonal | Semi-orthogonal | Semi-orthogonal | Row-wise normalized Gaussian | Random sign | 0 |

### 4.4 Table `tbl:parameter:lmo:1hot`: first layer with 1-hot inputs [Method:143-170]

Caption [Method:145]: "Example lmo choices for 1-hot encoded inputs." Parameter: $W_1$ (1-hot encoded input).

| | $2\to\mathrm{RMS}$ | $1\to\mathrm{RMS}$ | $1\to\infty$ |
|---|---|---|---|
| **Norm** [Method:154] | $2\to\mathrm{RMS}$ | $1\to\mathrm{RMS}$ | $1\to\infty$ |
| **LMO** [Method:157-160] | $-\sqrt{d_{out}}\,UV^\top$ | $\operatorname{col}_j(W_1)\mapsto-\sqrt{d_{out}}\tfrac{\operatorname{col}_j(W_1)}{\|\operatorname{col}_j(W_1)\|_2}$ | $-\operatorname{sign}(W_1)$ |
| **Init.** [Method:161-165] | Semi-orthogonal | Column-wise normalized Gaussian | Random sign |

### 4.5 Table `tbl:parameter:lmo:same-norm`: the same norm type in every layer [SuppMethod:53-107]

Caption [SuppMethod:55-59]: "It is possible to use the same norm throughout the network if scaled appropriately. By not treating the network as a flattened vector, hyperparameter can transfer across model sizes (cf. Figure `fig:GPT:shakespeare:sign`). We have made use of Lemma `lem:operator:bound` and `eq:vectornorm:bounds` to derive the correct layerwise scaling. We assume that the image input dimension is smaller than the $d_{out}$ of the first layer (otherwise see `app:input-radius`)." Header columns [SuppMethod:67-72]: Weight norm (bias norm) | | $W_1$ (1-hot encoded) | $W_1$ (image domain) | $(W_\ell)_{\ell\in[2..L-1]}$ | $W_L$ | $b_\ell$. The cells for $W_1$ (image domain), $W_\ell$, $W_L$ are merged (`\multicolumn{3}`) in rows Spectral, ColNorm, RowNorm, Sign, so each of the three has one value.

| Row | Norm (bias norm); "lmo" | $W_1$ (1-hot) | $W_1$ (image), $W_\ell$, $W_L$ (merged) | $b_\ell$ |
|---|---|---|---|---|
| Spectral [SuppMethod:75-80] | $\mathrm{RMS}\to\mathrm{RMS}$ ($\mathrm{RMS}$) | $-\sqrt{d_{out}}\,UV^\top$ | $-\sqrt{d_{out}/d_{in}}\,UV^\top$ | $-\tfrac{b_\ell}{\|b_\ell\|_{\mathrm{RMS}}}$ |
| ColNorm [SuppMethod:82-87] | $1\to\mathrm{RMS}$ ($\mathrm{RMS}$) | $\operatorname{col}_j(W_1)\mapsto-\sqrt{d_{out}}\tfrac{\operatorname{col}_j(W_1)}{\|\operatorname{col}_j(W_1)\|_2}$ | $\operatorname{col}_j(W_\ell)\mapsto-\tfrac{\sqrt{d_{out}}}{d_{in}}\tfrac{\operatorname{col}_j(W_\ell)}{\|\operatorname{col}_j(W_\ell)\|_2}$ | $-\tfrac{b_\ell}{\|b_\ell\|_{\mathrm{RMS}}}$ |
| RowNorm [SuppMethod:89-94] | $\mathrm{RMS}\to\infty$ ($\mathrm{RMS}$) | $\operatorname{row}_i(W_1)\mapsto-\tfrac{\operatorname{row}_i(W_1)}{\|\operatorname{row}_i(W_1)\|_2}$ | $\operatorname{row}_i(W_\ell)\mapsto-\tfrac{\operatorname{row}_i(W_\ell)}{\sqrt{d_{in}}\,\|\operatorname{row}_i(W_\ell)\|_2}$ | $-\tfrac{b_\ell}{\|b_\ell\|_{\mathrm{RMS}}}$ |
| Sign [SuppMethod:96-102] | $1\to\infty$ ($\infty$) | $-\operatorname{sign}(W_1)$ | $-\tfrac1{d_{in}}\operatorname{sign}(W_\ell)$ | $-\operatorname{sign}(b_\ell)$ |

### 4.6 Initialization ("boundary initialization") [SuppMethod:109-148]

- Semi-orthogonal (Saxe et al. 2013) [SuppMethod:111-119]: $G_{ij}\sim\mathcal N(0,1)$, $G=QR$, use $Q'=Q\operatorname{sign}(\operatorname{diag}(R))$.
- Column-wise normalized Gaussian [SuppMethod:121-128]: $W_{ij}\sim\mathcal N(0,1)$, $\operatorname{col}_j(W)=\operatorname{col}_j(W)/\|\operatorname{col}_j(W)\|_2$.
- Row-wise normalized Gaussian [SuppMethod:130-136]: same with rows.
- Random sign [SuppMethod:138-146]: $W_{ij}=\pm1$ w.p. $0.5$ each.
- "Each initialization should be scaled by the corresponding scaling of the lmo elementwise." [SuppMethod:148]. Initialization on the boundary is proposed so that SCG iterates are feasible [Method:254-255].

### 4.7 Norm-choice recommendations

- `insight:norm-choice` [Method:258-264]: (i) For 1-hot input, ColNorm and Spectral are equivalent for the first layer; ColNorm is favored since its lmo "can be computed exactly". (ii) Sign can be used for both the first and last layer, "crucial for weight sharing". (iii) To transfer the learning rate from proxy models when the width is smaller than the input dimension, rescale the lmo as $\max(1,\sqrt{d_{out}/d_{in}})$.
- `recomm:instanciation` [Method:266-277]: configurations (first → intermediary → last): (i) image domains: Spectral → Spectral → Sign; (ii) 1-hot input: ColNorm → Spectral → Sign; (iii) weight sharing (parameter sharing between first and last layer): Sign → Spectral → Sign. "Each layer should be scaled appropriately according to Tables `tbl:parameter:lmo`, `tbl:parameter:lmo:1hot`."
- First-layer radius [Method:236]: for images scaled so $z\in[-1,1]$, $\|z\|_{\mathrm{RMS}}\le1$ and the natural norm is $\|W_1\|_{\mathrm{RMS}\to\mathrm{RMS}}=\sqrt{d_{in}/d_{out}}\|W_1\|_{\mathcal S_\infty}$; "In order to deal with the case where $d_{in}>d_{out}$, we choose the radius to be $\max(1,\sqrt{d_{out}/d_{in}})$".
- Input-radius appendix [SuppMethod:20-33]: spectral scaling $\|W_\ell\|_{\mathcal S_\infty}=\sqrt{d_{out}/d_{in}}$ is valid asymptotically with fixed input dimension, but for $d_{in}>d_{out}$ preactivations are not constant (coordinate check `fig:init:coordinate-check`). Random matrix theory: $\|A\|_{\mathcal S_\infty}\approx\sigma(\sqrt{d_{in}}+\sqrt{d_{out}})$ for $A_{ij}\sim\mathcal N(0,\sigma^2)$, so Kaiming init $N(0,1/d_{in})$ gives $\|W_\ell\|_{\mathcal S_\infty}\approx1+\sqrt{d_{out}/d_{in}}$. Alternative: choose $\|W_\ell\|_{\mathcal S_\infty}=\max(1,\sqrt{d_{out}/d_{in}})$. For SCG/uSCG the scaling matters in the update as well as init, since the lmo always lies on the ball boundary [SuppMethod:31-33].
- Other norm choices [Method:281-287, SuppMethod:43-51]: ColNorm via $\|\cdot\|_{\mathrm{RMS}\to\mathrm{RMS}}\le d_{in}\|\cdot\|_{1\to\mathrm{RMS}}$; $\|\cdot\|_{\infty\to\infty}\le\sqrt{d_{in}}\|\cdot\|_{\mathrm{RMS}\to\infty}$ and $\|\cdot\|_{\infty\to\infty}\le d_{in}\|\cdot\|_{1\to\infty}$, giving Table `tbl:parameter:lmo:same-norm`. Output layer [Method:247]: "we can bound $\|A\|_{\mathrm{RMS}\to\infty}\le\tfrac1{d_{in}}\|A\|_{1\to\infty}$, by using `eq:vectornorm:bounds` through Lemma `lem:operator:bound`, which leads to a dimension scaled sign update rule for the last layer."
- Bias norms [Method:118, Method:127]: $\mathrm{RMS}$ norm, lmo $-b_\ell/\|b_\ell\|_{\mathrm{RMS}}$, init 0.
- Non-matrix parameters in experiments: batch norm parameters use the Euclidean $\ell_2$ norm and share $\rho_\ell$ [SuppExperiments:262]; learnable positional embeddings and class tokens in DeiT use $\ell_{\mathrm{RMS}}$-norm constraints and share $\rho_\ell$ [SuppExperiments:292].

### 4.8 Hyperparameters and schedules [SuppExperiments:51-59]

Radii $\rho_1,\rho_\ell,\rho_L$ are tuned first on a small proxy model (with a possibly suboptimal $\gamma$), "similar to the input and output scaling factor in $\mu$P", then $\gamma$ is swept. All experiments report the loss at the last iterate with a linear-decay stepsize schedule ("theoretically motivated by the last iterate guarantee", Zamani & Glineur 2023).

## 5. Theorems, lemmas, propositions, corollaries

Rates are worst-case nonconvex stationarity bounds. "$O$" in the main-text versions hides the constants in the appendix proofs. $\bar x^n$ is uniformly random from $\{x^1..x^n\}$.

- **Lemma `lem:uSCGtemplate1`** (uSCG template inequality) [Analysis:53-60]. Under `asm:Lip`, constant $\gamma>0$, iterates of `alg:uSCG`: $$\mathbb E\|\nabla f(\bar x^n)\|_*\le\frac{\mathbb E[f(x^1)-f^\star]}{\rho\gamma n}+\frac{L\rho\gamma}2+\frac1n\Big(\frac{\rho_2}\rho+\zeta\Big)\sum_{k=1}^n\sqrt{\mathbb E\|\lambda^k\|_2^2}.$$ Proof idea [Analysis:61-112]: descent lemma at $x^k,x^{k+1}$; split $\nabla f(x^k)=d^k-\lambda^k$ and bound $\gamma\langle-\lambda^k,\operatorname{lmo}(d^k)\rangle\le\gamma\rho_2\|\lambda^k\|_2$ (Cauchy-Schwarz); use $\gamma\langle d^k,\operatorname{lmo}(d^k)\rangle=-\gamma\rho\|d^k\|_*$ and the reverse triangle inequality with $\zeta$; sum over $k$; Jensen. Uses `asm:Lip` only.
- **Lemma `lem:uSCGerror`** [Analysis:115-120]. Under `asm:Lip`, `asm:stoch`: $\mathbb E\|\lambda^k\|_2^2\le(1-\tfrac{\alpha_k}2)\mathbb E\|\lambda^{k-1}\|_2^2+\tfrac{2L_2^2\rho_2^2\gamma^2}{\alpha_k}+\alpha_k^2\sigma^2$. Proof idea [Analysis:122-166]: adaptation of Lem. 6 of Mokhtari et al. 2020; expand $\|\lambda^k\|_2^2$, condition on the past (cross terms with the zero-mean noise vanish), Young's inequality with parameter $\alpha_k/2$, $L_2$-Lipschitzness of $\nabla f$ and the step length $\|x^k-x^{k-1}\|_2\le\gamma\rho_2$.
- **Lemma (constant momentum error)** [Analysis:170-179]: with constant $\alpha\in(0,1)$ ($\alpha=1$ at $k=1$): $\sqrt{\mathbb E\|\lambda^k\|_2^2}\le\tfrac{\sqrt2L_2\rho_2\gamma}\alpha+\big(\sqrt\alpha+(\sqrt{1-\alpha/2})^k\big)\sigma$. Proof via `lem:recursive_geometric` with $\beta=\alpha/2$.
- **Theorem `lem:uSCGrate1`** (uSCG, constant $\alpha$) [Analysis:205-211]. Under `asm:Lip`, `asm:stoch`, $\gamma=1/\sqrt n$, constant $\alpha\in(0,1)$: $$\mathbb E\|\nabla f(\bar x^n)\|_*\le O\Big(\frac{L\rho}{\sqrt n}+\sigma\Big).$$ Proof idea: template lemma plus the constant-momentum error bound summed over $k$.
- **Lemma `lem:uSCGerrorbound`** [Analysis:254-293]: with $\tfrac1{2n^{3/4}}<\gamma<\tfrac1{n^{3/4}}$ and $\alpha_k=1/\sqrt k$: $\mathbb E\|\lambda^k\|_2^2\le\tfrac{4\sigma^2+8L_2^2\rho_2^2}{\sqrt k}$ (via `lem:recursivevanishing` with $c=\sigma^2+2L_2^2\rho_2^2$).
- **Theorem `thm:uSCG:vanishing`** (uSCG, vanishing $\alpha_k$) [Analysis:294-299]: $\gamma\in(\tfrac1{2n^{3/4}},\tfrac1{n^{3/4}})$, $\alpha_k=1/\sqrt k$: $$\mathbb E\|\nabla f(\bar x^n)\|_*=O\Big(\frac1{n^{1/4}}+\frac{L\rho}{n^{3/4}}\Big).$$ Proof idea: template lemma + error bound + $\sum_{k\le n}k^{-1/4}\le\tfrac43n^{3/4}$. In the main text the paper says this is the order-optimal $O(n^{-1/4})$ rate [Introduction:91].
- **Lemma `lem:commondescent`** (nonconvex analog of Lem. 2 of Mokhtari et al. 2020) [Analysis:334-340]: under `asm:Lip`, SCG with $\gamma\in(0,1]$, all $u\in\mathcal D$: $\gamma\mathbb E\langle\nabla f(x^k),x^k-u\rangle\le\mathbb E[f(x^k)-f(x^{k+1})]+D_2\gamma\sqrt{\mathbb E\|\lambda^k\|_2^2}+2L\rho^2\gamma^2$.
- **Lemma `lem:SCGconstanterror`** [Analysis:378-383]: SCG, $\gamma=1/\sqrt n$, constant $\alpha\in(0,1)$: $\mathbb E\|\lambda^k\|_2^2\le4L_2^2D_2^2\tfrac{\gamma^2}{\alpha^2}+\big(2\alpha+(1-\tfrac\alpha2)^k\big)\sigma^2$.
- **Theorem `thm:SCG:constant`** (SCG, constant $\alpha$) [Analysis:417-424]: $\gamma=1/\sqrt n$, $\alpha\in(0,1)$; for all $u\in\mathcal D$: $$\mathbb E\langle\nabla f(\bar x^n),\bar x^n-u\rangle=O\Big(\frac{L\rho^2}{\sqrt n}+\sigma\Big).$$ The left side is the Frank-Wolfe gap. Proof: sum `lem:commondescent` over $k$ with `lem:SCGconstanterror`, divide by $n\gamma$.
- **Lemma `lem:SCG_vanishing_error`** [Analysis:465-479]: SCG, $\tfrac1{2n^{3/4}}<\gamma<\tfrac1{n^{3/4}}$, $\alpha_k=1/\sqrt k$: $\mathbb E\|\lambda^k\|_2^2\le\tfrac{4\sigma^2+8L_2^2D_2^2}{\sqrt k}$ (from the recursion of Lemma 1 in Mokhtari et al. 2020).
- **Theorem `lem:frankwolfe_rate`** (SCG, vanishing $\alpha_k$) [Analysis:486-491]: same $\gamma$, $\alpha_k$; all $u\in\mathcal D$: $$\mathbb E\langle\nabla f(\bar x^n),\bar x^n-u\rangle=O\Big(\frac1{n^{1/4}}+\frac{L\rho^2}{n^{3/4}}\Big).$$
- **Lemma (ALMOND)** [Analysis:554-559]: with $\gamma=1/\sqrt n$: $\mathbb E\|\nabla f(\bar x^n)\|_*\le\tfrac{\mathbb E[f(x^1)-f^\star]}{\rho\sqrt n}+\tfrac{L(1-\alpha)\rho}{\alpha\sqrt n}+\tfrac{L\rho}{2\sqrt n}+2\mu\sigma=O(1/\sqrt n)+2\mu\sigma$, where $\mu=\max_{x\in\mathcal X}\|x\|_*/\|x\|_2$ (footnote: alternatively assume bounded variance in $\|\cdot\|_*$).
- Auxiliary: `lem:recursive_geometric` [Analysis:621-626] ($u^k\le(1-\beta)u^{k-1}+\eta$, constant coefficients); `lem:recursivevanishing` [Analysis:647-652] ($u^k\le(1-\tfrac1{2\sqrt k})u^{k-1}+\tfrac ck$).
- `insight:convergence` [Analysis:529-531]: for constant momentum, smaller $\alpha$ removes a constant term proportional to the noise level $\sigma$, but if $\alpha$ is too small it amplifies an $O(1/\sqrt n)$ term and an $O(\sigma/n)$ term; for vanishing $\alpha_k$ the theory suggests a smaller constant stepsize like $\gamma=\tfrac3{4n^{3/4}}$. The uSCG insight [Analysis:407-410]: uSCG "does not require knowledge of the Lipschitz constant $L$", explained through $\operatorname{lmo}(\cdot)=-\tfrac{[\cdot]^\sharp}{\|\cdot\|_*}$.
- Muon rate [Introduction:96]: "as a byproduct we establish the first provable rate for the Muon optimizer with and without weight decay".
- **Lemma `lem:transfer:lmo`** (spectral lmo of the gradient w.r.t. $W^{(\ell)}$) [SuppTransferSetup:90-100]. For the $L$-layer net of `eq:L_layer_net` and $\mathcal D=\{W\mid\|W\|_{\mathcal S_\infty}\le\sqrt{d_\ell/d_{\ell-1}}\}$: $$\operatorname{lmo}(\nabla_{W^{(\ell)}}\mathcal L(z,y))=\sqrt{\frac{d_\ell}{d_{\ell-1}}}\;\frac{\big(\tfrac{d\mathcal L}{d f^{(\ell)}}\big)h^{(\ell-1)\top}}{\big\|\tfrac{d\mathcal L}{df^{(\ell)}}\big\|_2\,\|h^{(\ell-1)}\|_2}$$ (as in the TeX, without a minus sign; see 9a). Proof: $\nabla_{W^{(\ell)}}\mathcal L=\big(\tfrac{d\mathcal L}{df^{(\ell)}}\big)h^{(\ell-1)\top}$ is rank one, so the polar factor is the normalized outer product.
- **Lemma `lemma:mu_transfer`** (width-invariance of the maximal update learning rate) [Method:309-333]. $L$-layer MLP, widths $d_0..d_L$ ($d_1\ge d_0$, $d_0$ fixed), $\sigma$ Lipschitz with constant $L_\sigma$ and $\sigma(0)=0$. Suppose (i) input data as `assumption:input_data`, (ii) init as `assumption:initialization`, (iii) updates by `alg:uSCG` with the spectral lmo of `assumption:lmo_choice`. For various losses (MSE, logistic), define the maximal update condition $\mathbb E[(\Delta f_i^{(\ell)}(z))^2]\simeq1$ for all $\ell\le L$, where $\Delta f_i^{(\ell)}$ is the change of the $i$-th preactivation in layer $\ell$ after one update step. "Unless all activations are simultaneously zero during training (which is highly unlikely in practice), the optimal learning rate $\gamma^*$ (under the setting $\alpha_k=1$ in `alg:uSCG`) satisfying this condition is independent of the hidden-layer widths."
  Proof [SuppTransferProof:3-86]: with $\alpha_k=1$, $\Delta f_i^{(\ell)}=\sum_j\Delta W_{ij}h_j+\sum_jW_{ij}\Delta h_j$. By `lem:transfer:lmo` the first term is $\gamma\sqrt{d_\ell/d_{\ell-1}}\,\tfrac{(d\mathcal L/df^{(\ell)})_i}{\|d\mathcal L/df^{(\ell)}\|_2}\|h^{(\ell-1)}\|_2$. "Unless these terms perfect cancel each other out", $\mathbb E\|\Delta f^{(\ell)}\|_2^2\simeq\gamma^2\tfrac{d_\ell}{d_{\ell-1}}\mathbb E\|h^{(\ell-1)}\|_2^2+\mathbb E\|W^{(\ell)}\Delta h^{(\ell-1)}\|_2^2$. Second term bounded using $\|\Delta h\|\le L_\sigma\|\Delta f\|$ and $\|W\|_{\mathcal S_\infty}=\Theta(\sqrt{d_\ell/d_{\ell-1}})$ [SuppTransferProof:30-39]. For $\ell=1$: $\mathbb E\|\Delta f^{(1)}\|_2^2=\gamma^2d_1\|z\|_2^2/d_0\simeq\gamma^2d_1$ [SuppTransferProof:63]. Using $\mathbb E\|h^{(\ell)}\|_2^2=\Theta(d_\ell)$ (by `assumption:initialization` and Eq. (8) at initialization of Yang et al. 2023) and induction: $\mathbb E\|\Delta f^{(\ell)}\|_2^2\simeq\gamma^2d_\ell$, so by symmetry $\mathbb E(\Delta f_i^{(\ell)})^2\simeq\gamma^2$ for all $i$, "independent with the width for every hidden layer".
  Remarks [Method:337-343]: the maximal update condition "ensures that the network operates in a stable but maximally adaptive regime"; as hidden widths increase, the learning rate required for the maximal update property remains unchanged.
- Insight `insight:convergence`, `insight:weight-decay`, `insight:norm-choice` as above.

## 6. Derivation logic / heuristics

1. **Choose the norm a priori** to match each layer's geometry instead of adapting on the fly [Introduction:43, 65, 78].
2. **Bound hidden states** in one of three norms (average entry, RMS, max entry) [Method:182-188]; this holds if the input to each layer is bounded in $\|\cdot\|_\alpha$ and $\|W_\ell\|_{\alpha\to\beta}$ is bounded. Operator norm definition `eq:opnorm`.
3. **Per-layer operator norms** [Method:214-221]: initial layer $\|W_1\|_{\alpha_1\to\mathrm{RMS}}\le1$; intermediary $\|W_\ell\|_{\mathrm{RMS}\to\mathrm{RMS}}\le1$; last $\|W_L\|_{\mathrm{RMS}\to\beta_L}\le1$. $\mathrm{RMS}\to\mathrm{RMS}$ is a scaled spectral norm.
4. **Compose with a max over layers** (`eq:norm:NN`), so the lmo separates across layers; "A norm choice across layers was made through the $\ell_1$-norm in Flynn 2017 and through the $\ell_\infty$-norm with the modular norm and block-normalization" [Method:230-231].
5. **Input norm:** images rescaled pixelwise so $\|z\|_{\mathrm{RMS}}\le1$ → RMS→RMS with radius $\max(1,\sqrt{d_{out}/d_{in}})$ [Method:236]. Language: 1-hot, $\|z\|_\infty=\|z\|_2=\|z\|_1=1$, so $\|W_1\|_{\infty\to\mathrm{RMS}}=\|W_1\|_{2\to\mathrm{RMS}}=\|W_1\|_{1\to\mathrm{RMS}}$ on this restricted domain; pick the one with the simplest update (ColNorm, exact lmo). $2\to\mathrm{RMS}$ has lmo $-\sqrt{d_{out}}UV^\top$, "a more aggressive scaling factor ... than the $-\sqrt{d_{out}/d_{in}}UV^\top$ used in intermediate layers" [Method:238-243].
6. **Output norm:** not restricted to RMS; can bound the maximal entry via $\ell_\infty$; $\|A\|_{\mathrm{RMS}\to\infty}\le\tfrac1{d_{in}}\|A\|_{1\to\infty}$ leads to the dimension-scaled sign update [Method:245-248]. (See 9a for this inequality.)
7. **Relation to the spectral condition** [Method:292-299]: Yang et al. 2023 require, for $W_\ell\in\mathbb R^{d_{\ell-1}\times d_\ell}$, $\|W_\ell\|_{\mathcal S_\infty}=\Theta(\sqrt{d_\ell/d_{\ell-1}})$ and $\|\Delta W_\ell\|_{\mathcal S_\infty}=\Theta(\sqrt{d_\ell/d_{\ell-1}})$ (matrix shape convention as in the TeX, $d_{\ell-1}\times d_\ell$; elsewhere in the paper $W_\ell\in\mathbb R^{d_\ell\times d_{\ell-1}}$). For uSCG the update is $x^{k+1}-x^k=\gamma\operatorname{lmo}(d^k)$, so "the requirement is automatically satisfied by the spectral norm choice from Table `tbl:parameter:lmo`". Then Lemma `lemma:mu_transfer` formalizes the intuition (Yang et al. 2023 proof technique).
8. **Weight decay as radius** [Method:59-66]: weight decay $\mu$ turns uSCG into SCG with radius $\rho/\mu$.
9. **Other norms** [Method:281-287]: any $1\to\mathrm{RMS}$ or $\infty\to\infty$ based norm is usable if the RMS bound on one layer's output is converted into a bound on the next layer's input norm (Fact `lem:operator:bound`).
10. **Mechanism for large-batch tolerance** (two stated explanations) [Experiments:53-56]: "The treatment of the noise is tied to the Euclidean geometry, in order to exploit the unbiasedness of the stochastic oracle", and for a single sample the gradients of linear layers are rank one so all Schatten norms coincide.

## 7. Empirical claims

- **GPT / NanoGPT** [Experiments:8-22, `fig:GPT` at body:43-50]: modded-nanogpt (rotary embeddings, RMSNorm, linear decay schedule, ReLU$^2$ in baselines, ScaledReLU$^2$ in Scion), Scion/uScion with (Sign → Spectral → Sign), 5100 iterations, batch 512, FineWeb. Claim: optimal stepsize of Scion and uScion transfers across width (64M to 1B parameters), unlike Adam and Muon; neither Muon nor Scion needs warmup. At 124M (a speedrun entry) Scion has slightly lower validation loss than Muon (3 runs). Muon tuned at the largest size: validation loss 2.988 vs uScion 2.984. Removes need for Adam; allows one set of weights and one set of gradients in half-precision [Experiments:21]. Works with weight sharing.
- **3B model** [Experiments:25-41, `tbl:GPT:3B`]: embedding dim 2560, depth 36, using the 124M proxy's optimal configuration. Validation loss: Adam 3.024 | Muon 2.909 | uScion 2.882 (bold) | Scion 2.890.
- **Large batches** [Experiments:44-56, `fig:GPT:bz` at body:53-59]: fixed total tokens for 124M, sweep batch size and rescale steps; $\gamma$ optimized over $\{2^{-17},\dots,2^{-5}\}$ for each batch size and optimizer. (Unconstrained) Scion keeps lower validation loss with increasing batch size than baselines. At batch size 6144, Scion reaches Muon's validation loss with 25% smaller wallclock time (iterations reduced until Scion matches Muon's loss).
- **Images** [Experiments:59-62, `fig:ImageNet` at body:62-69]: DeiT-base on ImageNet and CNN on CIFAR10, Spectral → Spectral → Sign. Explicit norm control "circumvents the need for the Frobenius norm normalization of the weights present in the CIFAR10 implementation of Muon". Figure `fig:ImageNet` caption: Scion leads to 30% fewer epochs for ViT on ImageNet and $>$40% wallclock speedup due to a larger critical batch size. DeiT-base reaches 81.8% test accuracy [SuppExperiments:67]. Scion constrained beats uScion in the multi-epoch settings (CIFAR10, DeiT), "not surprising since norm control is important" [SuppExperiments:143-144, 166].
- **Norm growth** [SuppExperiments:123-126, 154-156]: Scion weights have smaller spectral norms than uScion on NanoGPT; on CIFAR10 the spectral norm "grows empirically as $\sqrt n$ for uScion with a fixed stepsize $\gamma$, whereas the norm (provably) stays bounded for Scion"; the optimal stepsize transfers across width. Long runs (NanoGPT; "20400" appears only in the figure filename `GPT_val_loss_step20400.pdf`): norm control of Scion appears important (cf. Liu et al. 2025, Muon with weight decay). Linear decay starts at iteration 3650 [SuppExperiments:124].
- **MLP** [SuppExperiments:5-8]: 3-layer ReLU MLP, (Spectral → Spectral → X), X in {linear/Spectral, RowNorm, Sign}: optimal learning rate transfers across width for all output layers.
- **Shallow GPT** [SuppExperiments:11-16]: 3-layer GPT, no weight sharing; configurations (X → Spectral → Sign), X sweeping the input-layer lmos of Table `tbl:parameter:lmo:1hot`, plus (Sign → Sign → Sign) uScion; all show stepsize transfer across width (`fig:GPT:shakespeare`, `fig:GPT:shakespeare:sign` for the same-norm Table `tbl:parameter:lmo:same-norm`).
- **Figure `fig:init:coordinate-check`** [SuppMethod:35-40]: preactivations are not constant with spectral scaling $\sqrt{d_{out}/d_{in}}$ when $d_{in}>d_{out}$.
- Scaled activations [SuppExperiments:43-46]: $\operatorname{ScaledReLU}(x):=\sqrt2\operatorname{ReLU}(x)$ (from Large et al. 2024 App. B.2, "to preserve the variance of the input"); $\operatorname{ScaledReLU}^2(x):=\operatorname{ScaledReLU}(x)^2=2\operatorname{ReLU}(x)^2$ "as a heuristic".

Tuned hyperparameters (the paper's tables; radii $\rho_1/\rho_\ell/\rho_L$):

NanoGPT, `tbl:hyperparams:nanoGPT` [SuppExperiments:171-207]:

| Hyperparameter | AdamW | Muon | uScion | Scion |
|---|---|---|---|---|
| Layers | 12 | 12 | 12 | 12 |
| Head dim | 128 | 128 | 128 | 128 |
| Activation | ReLU$^2$ | ReLU$^2$ | ScaledReLU$^2$ | ScaledReLU$^2$ |
| Vocabulary size | 50304 | 50304 | 50304 | 50304 |
| Dataset | FineWeb | FineWeb | FineWeb | FineWeb |
| batch size | 512 | 512 | 512 | 512 |
| block size | 1024 | 1024 | 1024 | 1024 |
| Iterations $n$ | 5100 | 5100 | 5100 | 5100 |
| Warmdown | 28.5% | 28.5% | 28.5% | 28.5% |
| Stepsize schedule | constant then linear decay: $\gamma_k=\gamma$ if $k<n-m$; $\gamma\cdot\tfrac{n-k}m$ if $k\ge n-m$ | same | same | same |
| Warmup | 5% | 0 | 0 | 0 |
| Gradient clipping | Yes | No | No | No |
| Momentum $\beta_1/\beta_2$ | 0.9 / 0.95 | - | - | - |
| Averaging parameter $\alpha$ | - | 0.1 | 0.1 | 0.1 |
| Muon stepsize multiplier (footnote 1) | - | 0.1 | - | - |
| Nesterov | - | Yes | - | - |
| Boundary init. | - | - | No | No |
| Radius $\rho_1/\rho_\ell/\rho_L$ | - | - | - / 50 / 3000 | - / 50 / 3000 |

Footnote 1: "Muon uses Adam for the first and last layer. The stepsize for the intermediary layers is multiplied by a constant." Merged cells in the TeX [SuppExperiments:182-201]: Activation spans (AdamW, Muon) and (uScion, Scion); Warmup (0), Gradient clipping (No), $\beta_1/\beta_2$ ("-") and Averaging ($0.1$) have separate AdamW cells and one cell spanning (Muon, uScion, Scion); Boundary init. and Radius span (AdamW, Muon) as "-" and (uScion, Scion) as the values shown; the Muon multiplier and Nesterov rows have "-" for AdamW, the value for Muon and one "-" spanning (uScion, Scion).

Shallow GPT, `tbl:hyperparams:ShallowGPT` [SuppExperiments:210-235], caption: "We increase the batch size to 32, which is the maximum allowed for a model with an embedding size of 4096 on an A100."

| Hyperparameter | AdamW | uScion | Scion |
|---|---|---|---|
| Layers | 3 | 3 | 3 |
| Head dim | 64 | 64 | 64 |
| Activation | $\sqrt2\cdot$GELU (scaled to preserve variance) | same | same |
| Vocabulary size | 64 | 64 | 64 |
| Dataset | Shakespeare | Shakespeare | Shakespeare |
| batch size | 32 | 32 | 32 |
| block size | 1024 | 1024 | 1024 |
| Iterations $n$ | 122 | 122 | 122 |
| Stepsize schedule | Linear decay $\gamma_k=\gamma(1-k/n)$ | same | same |
| Gradient clipping | Yes | No | No |
| $\beta_1/\beta_2$ | 0.9 / 0.95 | - | - |
| Averaging parameter $\alpha$ | - | 0.1 | 0.1 |
| Boundary init. | - | Yes | Yes |
| Radius $\rho_1/\rho_\ell/\rho_L$ | - | 1 / 3 / 10 | 1 / 3 / 10 |

Shallow MLP, `tbl:hyperparams:MLP` [SuppExperiments:237-257] (Scion column only): Layers 3; activation ReLU; dataset CIFAR10 (50000 training examples); batch size 2048; epochs 20; stepsize schedule linear decay $\gamma_k=\gamma(1-k/n)$; averaging $\alpha=0.1$; boundary init Yes; radius $\rho_1/\rho_\ell/\rho_L=1/1/1024$.

CNN (airbench), `tbl:hyperparams:airbench` [SuppExperiments:260-282], caption: batch norm parameters use the Euclidean $\ell_2$ norm and share $\rho_\ell$ with intermediary layers; "A further optimized configuration can be found in the associated Github repository".

| Hyperparameter | uScion | Scion |
|---|---|---|
| Block size (block 1, 2, 3) | width factor $\times$ (64, 256, 256) | same |
| Activation | GELU | GELU |
| Dataset | CIFAR10 (50000 training examples) | same |
| batch size | 2000 | 2000 |
| Epochs | 8 | 8 |
| Stepsize schedule | Linear decay $\gamma_k=\gamma(1-k/n)$ | same |
| Averaging parameter $\alpha$ | 0.5 | 0.5 |
| Boundary init. | Yes | Yes |
| Radius $\rho_1/\rho_\ell/\rho_L$ | 1 / 1 / 20 | 1 / 1 / 100 |

DeiT-base, `tbl:hyperparams:DeiT` [SuppExperiments:290-323], caption: Scion and uScion use (Spectral → Spectral → Sign) with $\ell_{\mathrm{RMS}}$-norm constraints for learnable positional embeddings and class tokens, sharing $\rho_\ell$.

| Hyperparameter | AdamW | uScion | Scion |
|---|---|---|---|
| Layers | 12 | 12 | 12 |
| Head dim | 64 | 64 | 64 |
| Activation | GELU | $\sqrt2\cdot$GELU | $\sqrt2\cdot$GELU |
| Normalization | LayerNorm | RMSNorm | RMSNorm |
| Sequence length | 197 | 197 | 197 |
| Dataset | ImageNet-1k | ImageNet-1k | ImageNet-1k |
| Stepsize schedule | linear warmup then cosine decay | same | same |
| Max lr | 0.001 | 0.00024 | 0.0004 |
| Warmup epochs | 5 | 0 | 0 |
| Start warmup lr | $10^{-6}$ | - | - |
| End lr | $10^{-5}$ | $10^{-7}$ | $10^{-7}$ |
| Batch size | 1024 | 4096 | 4096 |
| Epochs | 300 | 200 | 200 |
| $\beta_1/\beta_2$ | 0.9 / 0.999 | - | - |
| Averaging parameter $\alpha$ | - | 0.1 | 0.1 |
| Boundary init. | - | No | No |
| Radius $\rho_1/\rho_\ell/\rho_L$ | - | 25 / 25 / 500 | 25 / 25 / 500 |

DeiT text [SuppExperiments:67-73]: AdamW keeps the original optimized hyperparameters; for Scion/uScion LayerNorm is replaced by RMSNorm without learnable parameters (improves Scion, not AdamW), no warmup, larger batch.

## 8. Reference code pointers

- Official code: https://github.com/LIONS-EPFL/scion [abstract:2]. Reference implementation in PyTorch called `ScionLight` [SuppExperiments:40].
- Memory-light implementation [SuppExperiments:19-40, App. `app:impl`]. By scale invariance of the lmo, uSCG is equivalent to $G^k=(1-\alpha)G^{k-1}+\nabla f(x^k,\xi^k)$, $x^{k+1}=x^k+\gamma_k\operatorname{lmo}(G^k)$. Rearranged to maintain only two states: $G\leftarrow G+\nabla f(x,\xi)$ (backpropagation); $x\leftarrow x+\gamma\operatorname{lmo}(G)$; $G\leftarrow(1-\alpha)G$. "it is important not to zero out the gradient at any point during training."
- Lmo of spectral-norm layers uses the Newton-Schulz implementation of Jordan et al. 2024 (from Bernstein & Newhouse 2024) [Experiments:3].
- NanoGPT base: snapshot of modded-nanogpt `records/101724_DistributedMuon/22d24867-eb5a-4fcc-ae2c-263d0277dfd1.txt` [SuppExperiments:63]. DeiT codebase of Touvron et al. 2021 [SuppExperiments:67]; airbench of Jordan 2024 [SuppExperiments:262].
- Muon in experiments "refers to the version used in practice, which uses AdamW for the first layer and last layer and Nesterov type momentum" [Experiments:4]. Moonlight (Liu et al. 2025) uses lmo scaling factor $\sqrt{\max\{d_{in},d_{out}\}}$, "the same scaling factor ... as the Muon baseline we compare against" [RelatedWork:51].

## 9. Notes (ours, not the paper's)

### 9a. Errors / typos / inconsistencies in the paper

1. VERIFIED. `asm:Lip` is written with $\|\nabla f(x)-\nabla f(x)\|_*$ [Analysis:4]; it must be $\nabla f(y)$ (left side is identically 0 as written).
2. VERIFIED (typo). Output-layer bound in the text [Method:247]: "$\|A\|_{\mathrm{RMS}\to\infty}\le\tfrac1{d_{in}}\|A\|_{1\to\infty}$". With the paper's own norms (Table `tbl:operatornorms`), $\|A\|_{\mathrm{RMS}\to\infty}=\max_i\sqrt{d_{in}}\|\operatorname{row}_i\|_2\le\sqrt{d_{in}}\cdot\sqrt{d_{in}}\max_{ij}|A_{ij}|=d_{in}\|A\|_{1\to\infty}$, and the reverse direction fails (for $A=\mathbf 1\mathbf 1^\top$, $\|A\|_{\mathrm{RMS}\to\infty}=d_{in}$ while $\tfrac1{d_{in}}\|A\|_{1\to\infty}=\tfrac1{d_{in}}$). The lmo in the tables, $-\tfrac1{d_{in}}\operatorname{sign}(W_L)$, corresponds to the correct bound with $d_{in}$.
3. AMBIGUITY (not an error: the text's bound is valid, only the text/table constants differ). The $\infty\to\infty$ bound via RowNorm: the text says $\|\cdot\|_{\infty\to\infty}\le\sqrt{d_{in}}\|\cdot\|_{\mathrm{RMS}\to\infty}$ [Method:286, SuppMethod:50] and Table `tbl:parameter:lmo:same-norm` gives the RowNorm lmo $-\operatorname{row}_i/(\sqrt{d_{in}}\|\operatorname{row}_i\|_2)$ for $W_\ell$ [SuppMethod:92]. That table value is the lmo of the unit ball of $\|\cdot\|_{\mathrm{RMS}\to\infty}$ (Table `tbl:operatornorms`, no extra factor). Using the stated $\sqrt{d_{in}}$ factor and the same recipe as for ColNorm ($d_{in}$) and Sign ($d_{in}$) would give an extra $1/\sqrt{d_{in}}$, i.e. $-\operatorname{row}_i/(d_{in}\|\operatorname{row}_i\|_2)$. With the paper's norm definitions the tight constant is 1 ($\|Az\|_\infty\le\max_i\|\operatorname{row}_i\|_2\|z\|_2=\|A\|_{\mathrm{RMS}\to\infty}\|z\|_{\mathrm{RMS}}\le\|A\|_{\mathrm{RMS}\to\infty}\|z\|_\infty$), which matches the table value but not the text. So the text's $\sqrt{d_{in}}$ bound is valid but loose ($\rho=1$ suffices since $\|z\|_\infty\ge\|z\|_{\mathrm{RMS}}$); only the table's constant is tight.
4. VERIFIED (typo). The lmo has no minus sign in `assumption:lmo_choice` [SuppTransferSetup:53, 60] and in `lem:transfer:lmo` [SuppTransferSetup:97, 113], while Tables `tbl:parameter:lmo`, `tbl:parameter:lmo:1hot` and `tbl:operatornorms` include the minus sign ($\operatorname{lmo}(s)=\arg\min\langle s,x\rangle$ has $\langle s,\operatorname{lmo}(s)\rangle=-\rho\|s\|_*<0$). The width-invariance argument uses only squared magnitudes, so the sign does not affect the conclusion.
5. VERIFIED (typo). The network forward pass `eq:L_layer_net` last line reads $\mathbf f^{(L)}=\mathbf W^{(L)}\mathbf h^{(\ell-1)}$ [SuppTransferSetup:15]; it should be $\mathbf h^{(L-1)}$.
6. VERIFIED (notation inconsistency). Lemma `lemma:mu_transfer` and the proof mix $\mathbb E[\|\cdot\|_2^2]$ with a plain $\|z\|_2^2<\infty$ in `assumption:input_data` [SuppTransferSetup:32] (a deterministic bound on a random vector; later text uses $\mathbb E[\|z\|_2^2]<\infty$ [SuppTransferProof:59]); the proof also writes $\mathbb E[\|\Delta f_i^{(\ell)}\|_2^2]$ for a scalar [SuppTransferProof:82].
7. VERIFIED (typo). Matrix shape convention: Method:293-295 writes $W_\ell\in\mathbb R^{d_{\ell-1}\times d_\ell}$ with $\|W_\ell\|_{\mathcal S_\infty}=\Theta(\sqrt{d_\ell/d_{\ell-1}})$, while the rest of the paper (Method:180, SuppTransferSetup:20) uses $W_\ell\in\mathbb R^{d_\ell\times d_{\ell-1}}$ (with $d_{out}=d_\ell$). The spectral norm is transpose-invariant, so $\Theta(\sqrt{d_\ell/d_{\ell-1}})$ is consistent with either shape once $d_\ell$ is fan-out; only the shape label is a slip.
8. VERIFIED (inconsistency inside the proof). Intermediate line [Analysis:218] has $\tfrac{L\rho\gamma}{2n}$ while the template lemma [Analysis:58] and the next display [Analysis:235] have $\tfrac{L\rho\gamma}2$.
9. LIMITATION (stated by the paper). The transfer proof's "$\simeq$" steps hold "unless these terms perfect cancel each other out" [SuppTransferProof:16], the cross term between $\Delta W h$ and $W\Delta h$ is dropped, and the lemma is for batch size 1 and $\alpha_k=1$. The paper states this explicitly, so it is not an error.
10. Not an error. The first-layer RowNorm entry (1-hot) in Table `tbl:parameter:lmo:same-norm` is $-\operatorname{row}_i/\|\operatorname{row}_i\|_2$ [SuppMethod:91]. It is not derived in the paper (RowNorm is not in Table `tbl:parameter:lmo:1hot`), but it is consistent with the 1-hot domain: $\|z\|_{\mathrm{RMS}}=1/\sqrt{d_{in}}$, so $\|W_1z\|_\infty\le\|W_1\|_{\mathrm{RMS}\to\infty}/\sqrt{d_{in}}$, which needs $\|\operatorname{row}_i\|_2\le1$. The base lmo in `tbl:operatornorms` [Method:98] is for an RMS-bounded input, a different domain.

### 9b. Discrepancies with our files

Compared against `docs/research/scion_lmo.md` and `tests/references.py`.

- `docs/research/scion_lmo.md:30` says "$\|\mathrm{lmo}(s)\|=\rho$" in "Properties". The paper states "$\|\operatorname{lmo}(s)\|\le\rho$" by construction [Setup:17]; equality on the sphere of the norm is true for nonzero $s$ but not stated in this form in the paper. Minor.
- `docs/research/scion_lmo.md:104-106` says the text states $\|A\|_{\mathrm{RMS}\to\infty}\le\tfrac1{d_{in}}\|A\|_{1\to\infty}$ and that the correct inequality is with $d_{in}$. This matches the TeX [Method:247] (9a item 2). The note's line 245 repeats it and also matches.
- `docs/research/scion_lmo.md:56-61` Table 1 omits the footnotes of `tbl:lmo` (non-Nesterov for Muon; guarantee for sign methods relies on increasing batch size) [Introduction:28-29]. The "Reference" column is dropped too. Minor omission.
- `docs/research/scion_lmo.md:99-103` (Table 6): matches Table `tbl:parameter:lmo:same-norm` cell by cell, except that the note does not record the text-vs-table constant for RowNorm (9a item 3). The first-layer 1-hot RowNorm cell is not derived in the paper but is consistent with the 1-hot domain (9a item 10).
- `docs/research/scion_lmo.md:132-133` says Lipschitz "w.r.t. $\|\cdot\|_*$ on $X$" and describes the assumption without noting the paper's own typo ($\nabla f(x)-\nabla f(x)$, 9a item 1). Minor.
- `docs/research/scion_lmo.md:134-137` numbers the theorems "5.4 to 5.7" and the lemmas "D.1/D.2/D.8"; the TeX has no numbers (auto-numbered), so those cannot be verified from source. The statements match `Analysis.tex:205-211, 294-299, 417-424, 486-491`.
- `docs/research/scion_lmo.md:173-176` asserts "Scion's rescaled sign $-(1/d_{in})\operatorname{sign}(W)$ for hidden layers reproduces muP's Adam rule per-entry LR $\propto1/$fan_in". This is the note's own interpretation; the paper makes no such claim (it only gives the $1\to\infty$ scaling $\tfrac1{d_{in}}$ derived from the norm bounds, [Method:247], and Table `tbl:parameter:lmo:same-norm`). Likewise lines 183-187 and 188-189 (hypersphere comparison, unit-scaling link) are interpretation.
- `docs/research/scion_lmo.md:234-236`: "Width only. No depth rule." Consistent with the paper (only width; the 3B run raises depth to 36 using the 124M proxy [Experiments:26-27]).
- `tests/references.py:87-91` `MUON_SPECTRAL` ("All-Spectral Scion LMO scale ~ sqrt(fan_out / fan_in)") has exponents input 1/2, hidden 0 (`ONE` = no width dependence), output -1/2. The paper has no learning-rate exponent table; it only gives the lmo scaling factors (Tables `tbl:parameter:lmo`, `tbl:parameter:lmo:1hot`) with $\gamma$ width-independent. Reading those factors as width exponents: Spectral hidden $\sqrt{d_{out}/d_{in}}$ is $n^0$; Spectral last layer $\sqrt{d_{out}/d_{in}}$ with $d_{out}$ fixed is $n^{-1/2}$; image first layer $\max(1,\sqrt{d_{out}/d_{in}})$ with $d_{in}$ fixed is $n^{1/2}$ for large width; 1-hot Spectral first layer $\sqrt{d_{out}}$ is $n^{1/2}$ (for ColNorm, $\sqrt{d_{out}}$ per column too). This matches `MUON_SPECTRAL` only for the Spectral choices. For the paper's recommended Sign last layer the factor is $\tfrac1{d_{in}}$ (width exponent $-1$ with $d_{in}=n$), and for the RowNorm last layer $\tfrac1{\sqrt{d_{in}}}$ (per row; exponent $-1/2$ in the row's entries); and the paper's recommended first layer for 1-hot input is ColNorm ($\sqrt{d_{out}}$ per unit-norm column) or Sign (factor 1, exponent 0). So `MUON_SPECTRAL` records the all-Spectral configuration (Spectral → Spectral → Spectral, `assumption:lmo_choice` [SuppTransferSetup:47-62]), not the recommended Sign-output configuration, and these quantities are lmo scale factors (spectral-norm radius), not "learning rates".

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`scion/Sections/Method.tex`:

```tex
\textbf{LMO} % [Method:121]
& $-\max(1,\sqrt{\nicefrac{d_\mathrm{out}}{d_\mathrm{in}}}) UV^\top$ % [Method:122]
& $-\sqrt{\nicefrac{d_\mathrm{out}}{d_\mathrm{in}}} UV^\top$ % [Method:123]
& $-\sqrt{\nicefrac{d_\mathrm{out}}{d_\mathrm{in}}} UV^\top$ % [Method:124]
& $\operatorname{row}_i(W_L)\mapsto -\tfrac{1}{\sqrt{d_\mathrm{in}}}\tfrac{\operatorname{row}_i(W_L)}{\|\operatorname{row}_i(W_L)\|_2}$ % [Method:125]
& $-\tfrac{1}{d_\mathrm{in}} \sign(W_L)$ % [Method:126]
& $-\tfrac{b_\ell}{\|b_\ell\|_\RMS}$ \\ % [Method:127]
```
