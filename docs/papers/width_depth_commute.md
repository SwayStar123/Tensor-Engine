# Width and Depth Limits Commute in Residual Networks
arXiv 2302.00453v2 · Soufiane Hayou, Greg Yang · source: references/papers/width_depth_commute/main.tex (the only `\documentclass` file in the folder; it contains all sections and appendices inline, the other files are style files, `sample.bib`/`main.bbl` and figures)

Anchor convention: `[tex: main.tex:N]`, relative to `references/papers/width_depth_commute/`. TeX lines starting with `%` are commented out and not transcribed. Paper numbering: `\newtheorem` counters are independent per kind (`thm`, `prop`, `lemma`, `definition`, ...), so "Theorem 1" is the first `thm` etc.; labels are given as `label`.

## 1. Scope and setting

- Architectures: (i) an MLP $Y_l=W_l\phi(Y_{l-1})$ with He init (the non-commuting baseline, Section 4 of the paper) [tex: main.tex:216-224]; (ii) a ResNet with one weight matrix per branch and branch multiplier $1/\sqrt L$ (the main object) [tex: main.tex:282-290]. ReLU activation, no bias, no normalisation, Gaussian weights, width $n$, depth $L$, input dimension $d$.
- Statements are **at initialization only**. Optimizer, learning rate, batch, duration: none. The paper states that its technique "cannot say anything about what happens when the network starts training" and that "different behaviors can occur depending on how the learning rate is chosen as a function of width and depth" [tex: main.tex:438-440].
- Scaling axes: width $n$ and depth $L$ jointly, in the limit $\min(n,L)\to\infty$ ("general limit", any relative rate) versus the sequential limit "$n\to\infty$ then $L\to\infty$".
- Proved vs empirical: Theorems 1-3 are proved in the appendix (rates $C(n^{-1/2}+L^{-1/2})$); Lemma 1 is proved in the main text [tex: main.tex:366-368]; simulations (Figures in Section 6) support them. The Gaussianity / independence-of-neurons claims for $i\ne j$ in Theorem 1 are stated in the main text; see 9a for what the appendix proves.
- Proof technique: take depth to infinity first at fixed width (Euler scheme of an SDE with width-uniform constants), then width (McKean-Vlasov particle convergence) [tex: main.tex:159, 911-915].

## 2. Notation and definitions

Macros (preamble [tex: main.tex:66-82]): `\reals`=$\mathbb R$, `\E`=$\mathbb E$, `\normal`=$\mathcal N$, `\ind`=$\mathbbm 1$, `\iid`=*iid*, `\bigO`=$\mathcal O$, `\Tr`=$\mathrm{Tr}$, `\ito`=Itô. Theorem environments `prop`, `thm`, `lemma`, `definition`, `corollary`, `assumption`, `fact` [tex: main.tex:84-90].

- $n$ width, $L$ depth, $d$ input dimension, $[1:L]=\{1,\dots,L\}$, input $a\in\mathbb R^d$. Pre-activations $Y_l(a)\in\mathbb R^n$, post-activations $\phi(Y_l)$. $\phi$ is ReLU, applied coordinate-wise [tex: main.tex:217-224].
- MLP, eq. `eq:mlp` [tex: main.tex:218-223]: $Y_0(a)=W_{in}a$, $Y_l(a)=W_l\phi(Y_{l-1}(a))$, $l\in[1:L]$; $W_{in}\in\mathbb R^{n\times d}$, $W_l\in\mathbb R^{n\times n}$, $W_l^{ij}\sim\mathcal N(0,\tfrac2n)$, $W_{in}^{ij}\sim\mathcal N(0,\tfrac1d)$ (He init; footnote: "the only choice of the variance that guarantees stability in both the large-width and the large-depth limits" [tex: main.tex:224]).
- ResNet, eq. `eq:resnet` [tex: main.tex:284-290]:
$$Y_0(a)=W_{in}a,\qquad Y_l(a)=Y_{l-1}(a)+\frac1{\sqrt L}\,W_l\,\phi(Y_{l-1}(a)),\quad l\in[1:L],$$
  $W_l^{ij}\sim\mathcal N(0,\tfrac1n)$, $W_{in}^{ij}\sim\mathcal N(0,\tfrac1d)$.
- Layer index: only layers $\lfloor tL\rfloor$, $t\in[0,1]$, are meaningful ("it is only meaningful to study ... layers where the layer index is proportional to the depth $L$") [tex: main.tex:233-237].
- **Definition 1 (Weak convergence)** [tex: main.tex:197-199]: $X_k\to Z$ weakly if the cdf of $X_k$ converges pointwise to that of $Z$.
- **Definition 2 (Wasserstein distance $\mathcal W_1$)** [tex: main.tex:202-209]: $\mathcal W_1(\mu,\nu)=\sup_{f\in\mathrm{Lip}_1}\left|\int f\,(d\mu-d\nu)\right|=\sup_{f\in\mathrm{Lip}_1}|\mathbb E_\mu f-\mathbb E_\nu f|$, $\mathrm{Lip}_1$ = 1-Lipschitz maps $\mathbb R^d\to\mathbb R$.
- **Definition 3 (Strong convergence)** [tex: main.tex:211-213]: $X_k\to Z$ in $L_2$ if $\|X_k-Z\|_{L_2}\to0$, $\|X\|_{L_2}=(\mathbb E\|X\|^2)^{1/2}$.
- Neural covariance / correlation [tex: main.tex:326, 352]: $\hat q_t(a,b)=\langle Y_{\lfloor tL\rfloor}(a),Y_{\lfloor tL\rfloor}(b)\rangle/n$; $\hat c_t(a,b)=\langle Y_{\lfloor tL\rfloor}(a),Y_{\lfloor tL\rfloor}(b)\rangle/(\|Y_{\lfloor tL\rfloor}(a)\|\,\|Y_{\lfloor tL\rfloor}(b)\|)$.
- Limit objects: $q_t(a,b)$ solves the differential flow of Theorem 2; $c_t(a,b)=q_t(a,b)/(\sqrt{q_t(a,a)}\sqrt{q_t(b,b)})$; $f:[-1,1]\to[-1,1]$, $f(z)=\frac1\pi\big(z\arcsin z+\sqrt{1-z^2}\big)+\frac12z$ [tex: main.tex:340-343]; $\xi(z)=\|a\|\|b\|/d$ for $z=(a,b)$ [tex: main.tex:364].
- Limit measures: $\mu^t_{n,L}(a)$ = law of $Y^1_{\lfloor tL\rfloor}(a)$ (first neuron; coordinates are identically distributed but not necessarily independent) [tex: main.tex:301, 309]; $\mu^t_{\infty,\infty}(a)=\mathcal N(0,v(t,a))$.

## 3. Assumptions

- Activation: ReLU in the main theorems. Appendix results require $\phi$ Lipschitz on $\mathbb R$ (constant $\zeta>0$) and $\phi(0)=0$ [tex: main.tex:580, 822, 849].
- Inputs: $a\ne0$ (Theorem 1); $a,b\ne0$ and $a\ne b$ (Theorems 2, 3) [tex: main.tex:303, 326, 348].
- Width/depth: $\min(n,L)\to\infty$ in any manner. Constants $C$ depend only on $\|a\|$, $\|b\|$ (and $d$) [tex: main.tex:309, 330]; they can be taken independent of $\|a\|,\|b\|$ when inputs range over a compact set not containing 0 [tex: main.tex:346].
- Initialization: iid Gaussian weights with the variances above.
- Definition-level assumptions in the proofs: $\phi$ ReLU is used where $\mathbb E\phi(\tilde X)^2=\frac12\mathbb E\tilde X^2$ (symmetric Gaussian) [tex: main.tex:717].

## 4. Rules / parameterization tables

None in the source (no hyperparameter table). The parameterization is only the init and branch scaling stated in Section 2:

| Object | Value | Anchor |
|---|---|---|
| ResNet branch multiplier | $L^{-1/2}$ (all branches) | [tex: main.tex:287] |
| ResNet hidden init | $W_l^{ij}\sim\mathcal N(0,1/n)$ | [tex: main.tex:290] |
| MLP hidden init | $W_l^{ij}\sim\mathcal N(0,2/n)$ | [tex: main.tex:224] |
| Input layer init | $W_{in}^{ij}\sim\mathcal N(0,1/d)$ | [tex: main.tex:224, 290] |
| Learning rate, $\epsilon$, WD, batch, duration | not treated | [tex: main.tex:438-440] |

Statement about other multiplier exponents (a footnote, no derivation) [tex: main.tex:292]: "A scaling of the form $L^{-\alpha}$ where $\alpha<1/2$ yields exploding pre-activations, while a more aggressive scaling where $\alpha>1/2$ yields trivial limiting covariance (identity covariance)". The stabilising role of $1/\sqrt L$ is attributed to \cite{hayou2022on, hayou21stable, marion2022scaling} [tex: main.tex:292].

## 5. Theorems, lemmas, propositions, corollaries

**Proposition 1 (infinite-width-then-depth), `prop:mlp_width_then_depth_gaussian`** [tex: main.tex:241-243]: MLP (eq. `eq:mlp`), $a\ne0$. In the limit "$n\to\infty$, then $L\to\infty$", $Y^1_L(a)$ converges weakly to a Gaussian. (Called a "trivial result from existing literature", cf. \cite{matthews}; no proof here.) Not-Gaussian in the proportional limit $n,L\to\infty$ with $L/n$ fixed is stated as a corollary of \cite{li21loggaussian} without rigorous statement; Figure `fig:non_gaussian_mlp` shows heavy tails for $(n,L)=(500,500)$ [tex: main.tex:245, 253-261].

**Proposition 2 (Correlation, \cite{hayou2019impact, li2022sde}), `prop:covariance_mlp`** [tex: main.tex:267-269]: MLP, $a,b\ne0$. In "$n\to\infty$ then $L\to\infty$" or the joint limit "$n,L\to\infty$, $L/n$ fixed", $\frac{\langle Y_L(a),Y_L(b)\rangle}{\|Y_L(a)\|\|Y_L(b)\|}\to1$ weakly.

**Proposition 3 (Correlation SDE, corollary of Thm 3.2 in \cite{li2022sde}), `prop:covariance_shaped_mlp`** [tex: main.tex:275-277]: MLP with activation $\phi_L(z)=z+\frac1{\sqrt L}\phi(z)$ ("modified ReLU"). In the joint limit $n,L\to\infty$ with $L/n$ fixed, the correlation $\frac{\langle Y_L(a),Y_L(b)\rangle}{\|Y_L(a)\|\|Y_L(b)\|}$ converges weakly to a non-deterministic random variable. (Footnote: the cited paper shows this for post-activation correlations; the pre-activation statement follows since $\phi_L\to$ identity [tex: main.tex:276].) "Taking the width to infinity first, then depth, the result is a deterministic covariance structure" [tex: main.tex:278]. Summary [tex: main.tex:279]: for MLPs the width and depth limits do not commute.

**Theorem 1 (Convergence of the pre-activations), `thm:gaussian_limit`** [tex: main.tex:303-312]: ResNet eq. `eq:resnet`, $a\ne0$, $t\in[0,1]$. $Y_{\lfloor tL\rfloor}(a)$ converges weakly to $\mathcal N(0,v(t,a))$ as $\min(n,L)\to\infty$, with
$$v(t,a)=d^{-1}\|a\|^2\exp(t/2),$$
and
$$\sup_{t\in[0,1]}\mathcal W_1\big(\mu^t_{n,L}(a),\mu^t_{\infty,\infty}(a)\big)\le C\Big(\frac1{\sqrt n}+\frac1{\sqrt L}\Big),$$
$C$ depending only on $\|a\|$ and $d$. Moreover, for $i\ne j\in[n]$ the neurons $Y^i_{\lfloor tL\rfloor}(a)$ and $Y^j_{\lfloor tL\rfloor}(a)$ become independent as $\min(n,L)\to\infty$.
Proof idea [tex: main.tex:900-942]: Part 1: for fixed $n$, $Y_{\lfloor tL\rfloor}$ is an Euler scheme of the SDE $dX_t=\frac1{\sqrt n}\|\phi(X_t)\|dB_t$, $X_0=W_{in}a$ (Gaussian vector lemma gives $W_l\phi(Y_{l-1})\stackrel d=\frac1{\sqrt n}\|\phi(Y_{l-1})\|\zeta$, $\zeta\sim\mathcal N(0,I)$), with a width-uniform $\mathcal W_1$ rate $CL^{-1/2}$ (Prop. `prop:convergence_law_width_uniform`, Thm `thm:width_uniform_euler_single`). Part 2: the coordinates of $X_t$ are particles of a McKean-Vlasov system; Thm `thm:convergence_mckean_new` gives $\sup_i\mathbb E\sup_t|X^i_t-\tilde X^i_t|^2\le C'n^{-1}$ with limit $d\tilde X^i_t=\frac{\|a\|}{\sqrt{2d}}e^{t/4}dB^i_t$, whose marginals are $\mathcal N(0,\frac{\|a\|^2}{d}e^{t/2})$. Combine by the triangle inequality.

**Theorem 2 (Neural covariance), `thm:covariance`** [tex: main.tex:325-344]: ResNet, $a,b\ne0$, $a\ne b$.
$$\sup_{t\in[0,1]}\big\|\hat q_t(a,b)-q_t(a,b)\big\|_{L_2}\le C\Big(\frac1{\sqrt n}+\frac1{\sqrt L}\Big),$$
$C$ depending only on $\|a\|,\|b\|,d$, where $q_t$ solves
$$\frac{dq_t(a,b)}{dt}=\frac12\frac{f(c_t(a,b))}{c_t(a,b)}\,q_t(a,b),\quad c_t(a,b)=\frac{q_t(a,b)}{\sqrt{q_t(a,a)}\sqrt{q_t(b,b)}},\quad q_0(a,b)=\frac{\langle a,b\rangle}d,$$
$f(z)=\frac1\pi(z\arcsin z+\sqrt{1-z^2})+\frac12z$. The paper notes $q_t$ is the kernel of \cite{hayou21stable} obtained in "$n\to\infty$ then $L\to\infty$" [tex: main.tex:346].
Proof idea [tex: main.tex:946-1009]: three-term triangle inequality between $\hat q$ (via the Euler-scheme coupling), the SDE solution $X$, the McKean-Vlasov limit $\tilde X$ and $q_t$: depth term $C_1L^{-1/2}$ (Thm `thm:width_uniform_euler_single`), width term $C_2n^{-1/2}$ (Thm `thm:convergence_mckean_new`), and an iid-average concentration term $C_3n^{-1/2}$ for $\frac1n\sum_i\tilde X^i_t(a)\tilde X^i_t(b)$ whose mean is $q_t$ (Prop `prop:convergence_law_width_uniform_multiple`, which invokes Lemma 5 of \cite{hayou21stable} for $n\to\infty$ then $L\to\infty$).

**Theorem 3 (Neural correlation), `thm:correlation`** [tex: main.tex:347-353]: same conditions, $\sup_{t\in[0,1]}\|\hat c_t(a,b)-c_t(a,b)\|_{L_2}\le C'(n^{-1/2}+L^{-1/2})$. Proof idea [tex: main.tex:1012-1041]: Markov's inequality with Theorem 2 gives $\mathbb P(\hat q_t(a,a)<q_t(a,a)/2)\le C_1\min(n,L)^{-1}$ (same for $b$); on the complement the ratio is Lipschitz in $\hat q$; the bad event contributes $C_2\mathbb P(\cdot)^{1/2}$.

**Lemma 1 (kernel ODE), `lemma:kernel_ode`** [tex: main.tex:359-368]: with $z=(a,b)$, $\xi(z)=\|a\|\|b\|/d$,
$$\frac{dq_t(z)}{dt}=\frac{\exp(t/2)}2\,\xi(z)\,f\big(\xi(z)^{-1}\exp(-t/2)\,q_t(z)\big).$$
Proof [tex: main.tex:366-368]: $f(1)=1$ gives $\frac{dq_t(a,a)}{dt}=\frac12q_t(a,a)$, hence $q_t(a,a)=q_0(a,a)e^{t/2}=d^{-1}\|a\|^2e^{t/2}$.

**Appendix results (technical).**
- Itô diffusion definition `def:ito_process` [tex: main.tex:489-495]; existence/uniqueness of strong SDE solutions under Lipschitz + linear growth, with $\mathbb E\sup_{t\le T}\|X_t\|^2\le C(1+\mathbb E\|X_0\|^2)$ (Thm `thm:existence_and_uniqueness`, cited from \cite{xuerong2008}) [tex: main.tex:499-520]; Itô's lemma `lemma:ito` [tex: main.tex:524-537].
- **Theorem `thm:convergence_euler_xueorong`** (corollary of Thm 7.3 in \cite{xuerong2008}) [tex: main.tex:542-571]: Euler scheme with step $\delta$ satisfies $\mathbb E\sup_{t\in[0,1]}\|X_t-\bar X_{\lfloor t\delta^{-1}\rfloor}\|^2\le C\delta$, $C=80K\bar K\big(1+(1+3\mathbb E\|X_0\|^2)\exp(6K)\big)\exp(20\bar K)$.
- **Theorem `thm:width_uniform_euler_single` (width-uniform convergence)** [tex: main.tex:579-589]: $\phi$ $\zeta$-Lipschitz, $\phi(0)=0$, $a\ne0$; $X$ solves $dX_t=\frac1{\sqrt n}\|\phi(X_t)\|dB_t$, $X_0=W_{in}a$. Then $\sup_{n\ge1}n^{-1}\mathbb E\sup_{t\in[0,1]}\|X_t-\bar X_{\lfloor t\delta^{-1}\rfloor}\|^2\le C'\delta$, $C'=80\zeta^4(1+(1+3d^{-1}\|a\|^2)\exp(6\zeta^2))\exp(20\zeta^2)$. Proof idea: with Frobenius norm $\|\sigma(x)\|=\|\phi(x)\|\le\zeta\|x\|$ the constants $K=\bar K=\zeta^2$ do not depend on $n$, and $\mathbb E\|X_0\|^2=nd^{-1}\|a\|^2$ gives the factor $n$ [tex: main.tex:591-602]. A multi-input version (covariance matrix $\Sigma(\bm X^k_t)$ with blocks $\alpha_{i,j}I_n$, $\alpha_{i,j}=\langle\phi(X^{k,i}_t),\phi(X^{k,j}_t)\rangle$) is stated with the same $C'$, proof omitted "as this result is not necessary for the proofs of the main results" [tex: main.tex:606-629].
- **Theorem `thm:convergence_mckean_new` (Uniform McKean-Vlasov)** [tex: main.tex:669-683]: $dX_t=\sigma(\nu^n_t)dB_t$, $X_0=W_{in}a$, $W_{in}^{ij}\sim\mathcal N(0,1/d)$, $\nu^n_t=\frac1d\sum_{i=1}^d\delta_{X^i_t}$ (as typed, with "$\mathbb R^d$-valued" and "$d$-dimensional Brownian motion"; $n$ is meant, see 9a), $\sigma(\nu)=(\int\phi(y)^2d\nu(y))^{1/2}$, $\phi$ ReLU. Then for all $T$, $\sup_{i\in[n]}\mathbb E(\sup_{t\le T}|X^i_t-\tilde X^i_t|^2)=\mathcal O(n^{-1})$, $d\tilde X^i_t=\sigma(\nu^i_t)dB^i_t=\frac{\|a\|}{\sqrt{2d}}\exp(t/4)dB^i_t$, $\tilde X^i_0=X^i_0$, constant depends on $T$ and $\|a\|$. Proof idea [tex: main.tex:685-738]: as Thm 3 of \cite{jourdain2007} (Doob + Gronwall) plus a concentration argument ($\mathbb P(\sigma(\tilde\nu^n_s)^2\le\|a\|^2/(4d))\le2e^{-nc}$) to control the volatility; $\mathbb E\tilde X^2_t=\frac{\|a\|^2}d e^{t/2}$ from Itô and $\mathbb E\phi(\tilde X)^2=\frac12\mathbb E\tilde X^2$.
- **Lemma `lemma:gaussian_vec`** [tex: main.tex:802-812]: $W\in\mathbb R^{n\times n}$ standard Gaussian entries, $v$ independent of $W$ with $\|v\|_2=1$ $\Rightarrow$ $Wv\sim\mathcal N(0,I)$ (characteristic function).
- **Proposition `prop:convergence_law_width_uniform`** [tex: main.tex:821-831]: $\phi$ Lipschitz, $a\ne0$. As $L\to\infty$, $X^L_t(a)=Y_{\lfloor tL\rfloor}(a)$ converges in distribution to the SDE $dX_t(a)=\frac1{\sqrt n}\|\phi(X_t(a))\|dB_t$, $X_0(a)=W_{in}a$, and $\sup_{n\ge1}\sup_t\mathcal W_1(\mu^t_{n,L},\mu^t_{n,\infty})\le CL^{-1/2}$. (The supremum in the TeX reads $\sup_{1\le t\le1}$.)
- **Proposition `prop:convergence_law_width_uniform_multiple`** [tex: main.tex:848-872]: two inputs $a\ne b$; $(Y_{\lfloor tL\rfloor}(a),Y_{\lfloor tL\rfloor}(b))$ has the law of the joint Euler scheme, and $\lim_{n\to\infty}\mathbb E[\langle X_t(a),X_t(b)\rangle/n]=q_t(a,b)$ with $q_t$ as in Theorem 2.

## 6. Derivation logic / heuristics

1. Why $L^{-1/2}$ [tex: main.tex:292]: it "stabilize[s] the norm of $Y_l$ and the gradient norms in the asymptotic limit of large depth", with the footnote on $L^{-\alpha}$ in Section 4 above (no derivation given here; cites other works).
2. Why only $l\propto L$ matters [tex: main.tex:233-236, footnote]: the $\frac1n$-scaled Gram matrix of $\{Y_l(a)\}$ fluctuates with size $\tilde\Theta(1/\sqrt n)$ around its $n\to\infty$ limit for fixed $l$; fluctuations are asymptotically independent across layers, so the accumulated fluctuation at $l=L^\alpha$ is $\tilde\Theta(L^{\alpha/2}/\sqrt n)$, which is $\tilde\Theta(1)$ iff $\alpha=1$ (here $\alpha$ is the layer-index exponent, not the multiplier exponent).
3. Why the MLP limits do not commute [tex: main.tex:266-279]: the sequential limit gives correlation $\to1$ (degenerate) or, with shaped ReLU, a deterministic covariance; the joint limit with $L/n$ fixed gives a log-normal/non-Gaussian output \cite{li21loggaussian} and a random correlation \cite{li2022sde}.
4. Why ResNet limits commute [tex: main.tex:154-157, 159, 301]: with branch scale $L^{-1/2}$ the branch increments become Brownian-motion-like with width-uniform constants, so the finite-depth Euler error is controlled uniformly in $n$ and the width limit can then be taken via mean-field/McKean-Vlasov arguments; the paper contrasts this with \cite{li2022sde}, whose non-commutation result "requires the branches to be large enough to blow up the network output in the case of standard resnet" [tex: main.tex:155].
5. Finite-depth variance check [tex: main.tex:425]: for $\|a\|^2=d$, infinite-width finite-depth variance of last-layer neurons is $\sigma_L=(1+\frac1{2L})^L$; $\sigma_5\approx1.61$, $\sigma_{50}\approx1.644$, versus $v(1,a)=e^{1/2}\approx1.648$.
6. Why the width error dominates visually [tex: main.tex:424-425]: conjectured that a sharper bound $\frac{C_1}{\sqrt n}+\frac{C_2}{\sqrt L}$ with $C_2\ll C_1$ holds; only the unrefined bound is proved.

## 7. Empirical claims

All at initialization, $d=30$, inputs $a=\sqrt d\,u/\|u\|$ with $u$ coordinates iid $\mathcal U([0,1])$ [tex: main.tex:256, 379, 435].
- Figure `fig:non_gaussian_mlp` [tex: main.tex:253-261]: MLP, $(n,L)\in\{(10000,500),(500,500)\}$, $N=10^4$ simulations, KS test; near Gaussian when $n\gg L$, heavy tails at $n\sim L$.
- Figure `fig:hist_with_ks` [tex: main.tex:376-382, 375]: ResNet, $n,L\in\{5,50,500\}$, histograms of $Y^1_L(a)$ ($t=1$), $N=10^4$; KS statistic decreases with width and depth; small widths have extremely small $p$-values; $(500,500)$ fits better than $(500,50)$.
- Figure `fig:pairplot_500x500` [tex: main.tex:388, 392-398]: pairwise joint distributions of 3 random neurons at $n=L=500$, $N=10^4$; match isotropic 2-d Gaussian (claimed to indicate independence). Appendix pairplots for $(5,5)$, $(100,5)$, $(5,100)$ [tex: main.tex:1043-1065].
- Figure `fig:joyplots` [tex: main.tex:390, 401-416]: first neuron across layers $l\in\{20k\}$, $(n,L)=(500,500)$: ResNet distribution similar across layers (std differs by $e^{1/4}\approx1.28$ between first and last layer), MLP heavy tails in late layers.
- Figure `fig:covariance` [tex: main.tex:420, 432-437]: $\hat q_t(a,b)$ vs $q_t$ for $(n,L)\in\{5,50,500,5000\}$, $N=100$ simulations, $q_t$ via RK45 with $\Delta t=10^{-4}$; width matters more visibly than depth ($L_2$ error smaller at $L=5000$ than $L=5$ for $n=5000$).
- No training experiments, no hyperparameters tuned.

## 8. Reference code pointers

None in the source (no repository named). The paper cites numerical solving of $q_t$ by RK45 \cite{Fehlberg1968ClassicalFS} [tex: main.tex:420].

## 9. Notes (ours, not the paper's)

### 9a. Errors / typos / inconsistencies in the paper

1. **VERIFIED. Variance of the Gaussian limit, appendix restatement.** The main-text Theorem 1 gives $v(t,a)=d^{-1}\|a\|^2\exp(t/2)$ [tex: main.tex:304]. The restatement in Appendix `sec:proof_gaussian_limit` gives $v(t,a)=d^{-1}\|a\|^2\exp(t)$ [tex: main.tex:903]. The proof itself ends with $\mathcal N(0,d^{-1}\|a\|^2\exp(t/2))$ [tex: main.tex:940], and the McKean-Vlasov limit has $\mathbb E\tilde X^2_t=\frac{\|a\|^2}de^{t/2}$ [tex: main.tex:717, 934], as do Lemma 1 and $\sigma_L\to e^{1/2}$ [tex: main.tex:367, 425]. So `exp(t)` at 903 is a typo for `exp(t/2)`.
2. **VERIFIED (typo).** $\sup_{1\le t\le1}$ should be $\sup_{0\le t\le1}$ [tex: main.tex:828, 921].
3. **VERIFIED (typo).** In the Lipschitz check of Thm `thm:width_uniform_euler_single` the difference is written $\big|\frac1{\sqrt n}\|\phi(x)\|-\frac1{\sqrt n}\|\phi(x)\|\big|$ (identical terms); it should involve $x'$ [tex: main.tex:599].
4. **PROOF GAP (audit width_depth_commute-9a-4, arXiv 2302.00453v2).** Theorem 1 asserts asymptotic independence of $Y^i$ and $Y^j$, $i\ne j$ [tex: main.tex:311], but the proof in the appendix [tex: main.tex:910-942] only shows marginal convergence of one coordinate (Part 1 and Part 2 are statements about $X^1$ and $\sup_i$ marginal couplings). Independence is only used implicitly through the independent limit particles $\tilde X^i$ (which come from independent Brownian motions); no separate argument is written. The intended route (coupling each coordinate to an independent $\tilde X^i$) does give a coordinate-wise statement, not a joint one.
5. **AMBIGUITY (wording; plausibly "the identity map's covariance", i.e. the input kernel).** "a more aggressive scaling where $\alpha>1/2$ yields trivial limiting covariance (identity covariance)" [tex: main.tex:292]: for $L^{-\alpha}$, $\alpha>1/2$, $\mathbb E[Y_l^i{}^2]=\frac{\|a\|^2}d(1+\tfrac12 L^{-2\alpha})^l\to\frac{\|a\|^2}d$, so the limiting kernel is the input kernel $q_0(a,b)=\langle a,b\rangle/d$ (as stated for the same regime in the follow-up paper, see `docs/papers/commutative_width_depth.md`), not an identity covariance matrix.
6. **SUSPECTED (typo).** Euler-scheme display with $\bar X^k_n$ index in `thm:convergence_euler_xueorong` [tex: main.tex:564] is not consistent with the stated notation; and the constant is called $K$ in hypothesis 1 but $\bar K$ in the displayed inequality [tex: main.tex:549-555]. Cosmetic.
7. **VERIFIED (typo).** Thm `thm:convergence_mckean_new` writes $\nu^n_t=\frac1d\sum_{i=1}^d\delta_{X^i_t}$, "$\mathbb R^d$-valued" and "$d$-dimensional Brownian motion" [tex: main.tex:670-674], where the width $n$ is meant (the process has $n$ coordinates, $\sup_{i\in[n]}$). Likewise "$1\le i\le L$" for the neurons $(Y^i_{\lfloor tL\rfloor})$ should be $1\le i\le n$ [tex: main.tex:388].
8. **PROOF GAP (milder than first read; audit width_depth_commute-9a-8, arXiv 2302.00453v2).** A two-input result exists (`prop:convergence_law_width_uniform_multiple` [tex: main.tex:848], and the unproved general theorem [tex: main.tex:604-607]); the gap is that the proof of Theorem 2 asserts $\tilde X^i_t(a)\tilde X^i_t(b)$ iid with mean $q_t(a,b)$ [tex: main.tex:1000-1004] without specifying the joint law of $B(a)$ and $B(b)$. Minor: the constant $(d/4)^{1/4}$ at [tex: main.tex:730] vs $\sqrt d/(2\|a\|)$ at [tex: main.tex:731].
9. **NOTE (not an error).** The statement "$\min(n,L)\to\infty$" is a joint limit proved via rates $C(n^{-1/2}+L^{-1/2})$ only for the quantities in Theorems 1-3 (single-neuron law, covariance, correlation) at initialization.

### 9b. Discrepancies with our files

Compared against `CLAUDE.md` (Depth sections, "Known open questions"), `docs/findings.md`, `docs/findings_log.md`, `docs/papers/tp6.md`, `docs/papers/completep.md`, `docs/papers/depthwise.md`, `docs/research/completep.md`, `tests/references.py`. No note in `docs/research/` or `tests/references.py` mentions this paper (grep for the arXiv id, "Hayou", "commut" found none that records its rules).

1. **Consistent: stability at init needs exponent $\ge1/2$.** The paper's footnote [tex: main.tex:292] ($\alpha<1/2$ explodes, $\alpha>1/2$ trivial limiting kernel) matches `docs/research/completep.md:56-59` (D1: $(1+\sigma^2L^{-2\alpha}/2)^L$; $e^{\sigma^2/2}H_0$ at $\alpha=\frac12$, $H_0$ for $\alpha>\frac12$, $\infty$ below) and `docs/papers/tp6.md:146` (Claim 7.1, stable at init iff $\alpha\ge1/2$) and `docs/findings_log.md#2026-10-03--depth-α-on-both-sides-pre-norm-limits-for-α--½-1-and-the-trained-stack-cloud-task-t1`. The paper's $v(1,a)=e^{1/2}\|a\|^2/d$ [tex: main.tex:304, 425] equals the $\alpha=\frac12$, $\sigma_W^2=1$, ReLU case of `docs/research/completep.md:57`.
2. **No bearing on the open depth-$\alpha$ question.** CLAUDE.md's open question (CompleteP $\alpha=1$ vs Complete(d)P $\alpha=\frac12$; whether blocks' own updates and propagated changes add coherently) concerns training. This paper is initialization-only and says so [tex: main.tex:438-440]. At init, its Theorem 1/2 says branch increments add incoherently (variances add, $\sum_l L^{-1}=1$), matching `docs/research/completep.md:125` ("at init they add incoherently"). It provides no evidence for or against `docs/findings.md:54-59` ($\alpha=1$ for any history; $\alpha=\frac12$ needs $\kappa=O(1)$).
3. **Limit statements the engine does not state.** Our files record the init kernel at $\alpha=\frac12$ only through the mean-square increment ($L^{1-2\alpha}$, `docs/findings_log.md#2026-10-03--depth-α-on-both-sides-pre-norm-limits-for-α--½-1-and-the-trained-stack-cloud-task-t1`); the paper proves the full kernel flow $q_t$ (ODE with $f$) and Gaussianity of neurons, and that the sequential and joint limits agree with rate $n^{-1/2}+L^{-1/2}$. Nothing in our files contradicts this; the engine does not currently use these facts.
4. **Assumption flagged by CLAUDE.md:** "input-independent weights contract like $\sqrt{\text{fan\_in}}$ (CLT)" (recipe step 2). The paper's Gaussianity of the pre-activations in the joint limit (Theorem 1) is a statement for iid-Gaussian-weight ReLU ResNets with single-matrix blocks only; it is not a statement about weight-input-correlated (trained) weights.
