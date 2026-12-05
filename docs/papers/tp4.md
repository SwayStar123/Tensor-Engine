# Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks (μP)

arXiv 2011.14522v3 · Greg Yang, Edward J. Hu · source: `references/papers/tp4/TP4.tex` (+ `references/papers/tp4/mainproofs.tex`, pulled in by `\subfile` at TP4.tex:2561)

Anchors are `[tex: <file>:<line>]`, file relative to `references/papers/tp4/`; `TP4` = TP4.tex, `MP` = mainproofs.tex.
Numbers of main-text items (Sections 1-7) were obtained by counting the shared `thm` counter in the TeX (`thm`, `cor`,
`assm`, `lem`, `prop`, `defn`, `rem`, `setup` all share one counter, reset per section), not read from a compiled PDF.
Appendix items are cited by `\label` only.

The paper's title in the TeX (TP4:198) is "Feature Learning in Infinite-Width Neural Networks".

## 1. Scope and setting

- **Architecture:** $L$-hidden-layer MLP, input dim $d$ (fixed), output dim fixed, width $n\to\infty$. Main text takes input dimension
  1 in most derivations (TP4:1025; MP:305). General architectures are only *sketched* (App. C `sec:abcAnyArch`, TP4:1913).
- **Optimizer:** vanilla SGD, batch size 1 in all formal statements (TP4:717 footnote: "it's straightforward to generalize
  to larger batch sizes"). Adam/momentum/weight decay are not treated (weight decay and gradient clipping appear only in the
  experiments, TP4:1997-2003, 2053-2055).
- **Scaling axis:** width only. Depth $L$, training time $t$, batch size are $\Theta(1)$ in $n$ (TP4:436-440: "our results only concern
  training time independent of width").
- **What is proved:**
  - Stability/nontriviality/feature-learning classification of abc-parametrizations (Thms 3.3, 3.4, 3.6, 3.8 / `thm:main`),
    for $\phi\in\{\tanh,\sigma\text{-gelu}\}$.
  - The exact infinite-width limit of any abc-parametrization of an MLP, via the Master Theorem (Section 7, Appendix H).
  - Uniqueness of μP as the stable abc-parametrization in which every weight is updated maximally and the readout is also
    initialized maximally (Thm 5.6).
- **What is heuristic/sketched:** the "intuition" derivations in Sections 3.1, 4, 5, 6 (CLT/LLN size counting); the general-architecture
  μP rule (App. C); proofs of `prop:maximalupdate`, `prop:lastlayermaximal`, `prop:uniformupdate`, `thm:NTPvertex`, `thm:uniformparam` are
  one line each ("follow by dividing into cases ... easy modification", MP:1173-1174); `thm:kerneltrivializes` is a three-line
  outline (MP:1176-1183). Several proofs assume WLOG simplifications (Section 3, A6-A8).
- **Empirical:** Word2Vec and Omniglot first-order MAML with the *exactly computed* infinite-width μP limit of a 1-hidden-layer
  linear MLP; toy verification of the limit with quadratic/linear activations; max-LR scaling plot on a ReLU MLP (CIFAR-10).

## 2. Notation and definitions

### Macros (from `mymacros.sty` and TP4.tex preamble)
`\Gaus`$=\mathcal N$; `\EV`$=\mathbb E$; `\R`$=\mathbb R$; `\ind`$=\mathbb I$ (indicator); `\loss`$=\mathcal L$; `\trsp`$=\top$;
`\defeq` "$\stackrel{\text{def}}{=}$"; `\asto`$\xrightarrow{\text{a.s.}}$; `\distto`$\xrightarrow{\text d}$; `\disteq`$\stackrel{\text d}{=}$;
`\isp`$=\mathcal X$ (input space); `\del`$=\delta$; `\Ee`$=\mathcal E$; `\Zhat`$=\hat Z$; `\Zdot`$=\dot Z$; `\f`$=\frac{}{}$;
`\pd`$=\partial$; `\xrar`$=\xrightarrow{}$. `\netsortplus` $=\textsc{Netsor}\top^+$ (the name of a Tensor Program).
A `Z` with a superscript (e.g. $Z^h$) is a random variable representing the coordinate distribution of vector $h$.
A ring $\mathring\theta$ denotes the deterministic almost-sure limit of scalar $\theta$.

### MLP and abc-parametrization  [tex: TP4:273-286, MP:25-27 `defn:abc`]
$W^1\in\mathbb R^{n\times d}$, $W^2,\ldots,W^L\in\mathbb R^{n\times n}$, $W^{L+1}\in\mathbb R^{1\times n}$ (output dimension 1 in the main text),
nonlinearity $\phi:\mathbb R\to\mathbb R$:
$$h^1(\xi)=W^1\xi,\quad x^l(\xi)=\phi(h^l(\xi)),\quad h^{l+1}(\xi)=W^{l+1}x^l(\xi)\ (l=1,\ldots,L-1),\quad f(\xi)=W^{L+1}x^L(\xi).\qquad(\texttt{eqn:MLP}, \text{TP4:275-277})$$
An **abc-parametrization** is a set of numbers $\{a_l,b_l\}_l\cup\{c\}$ with
(a) $W^l=n^{-a_l}w^l$, $w^l$ the trainable parameter; (b) $w^l_{\alpha\beta}\sim\mathcal N(0,n^{-2b_l})$ (second argument is the **variance**, since
SP has $b_l=\tfrac12\Rightarrow\mathcal N(0,1/n)$, TP4:296, 830-836); (c) SGD learning rate $\eta n^{-c}$, $\eta$ independent of $n$.
Footnote (TP4:283): changing $a_l,b_l$ with $a_l+b_l$ fixed "effectively give[s] layer $l$ its own learning rate".
Footnote (TP4:284): constants such as powers of $d$ may be put in front of $n^{-a_l}, n^{-b_l}$ but are ignored.
A **training routine** (TP4:716-718, MP:26) is: learning rate $\eta n^{-c}$, training sequence $\{(\xi_t,y_t)\}_{t\ge0}$, and a loss $\mathcal L(f(\xi),y)$
continuously differentiable in its first argument.

### Coordinate size / Big-O  [tex: TP4:506-512, MP:20-22 `defn:BigO`]
For a sequence of random vectors $x=\{x^n\in\mathbb R^n\}$, "$x$ has coordinates of size $\Theta(n^{-a})$", written $x=\Theta(n^{-a})$, means the scalar
sequence $\sqrt{\|x^n\|^2/n}$ is $\Theta(n^{-a})$; a scalar sequence $c=\Theta(n^{-a})$ means $\exists A,B$: $An^{-a}\le|c|\le Bn^{-a}$ for large $n$,
**almost surely** (quantifier order: for a.e. realisation of $c^1,c^2,\dots$, for $n$ large). Same for $O$, $\Omega$; subscripts
($\Theta_\xi$, $O_*$) mean the constants may depend on the named objects (training routine, $t$, $\xi$, initial function values $f_0(\mathcal X)$).

### SGD notation  [tex: TP4:514-519, 1026]
$\bullet_t$ is the object after $t$ SGD steps; $\Delta\bullet_t=\bullet_t-\bullet_0$ (lifetime change); $\delta$ denotes one-step change.
$\chi_t=\mathcal L'(f_t,y_t)$. In Section 3.1 $d\bullet(\xi)=\nabla_\bullet f(\xi)$; **from Section 6 on** (TP4:1026) $dx^l_t=n\nabla_{x^l_t}f_t$ and
$dh^l_t=n\nabla_{h^l_t}f_t$ (scaled by $n$). In the formal proofs (MP:355) $dz$ is $\theta_f^{-1}\nabla_zf$ instead.

### Definition (symmetry of SGD), `stmt:SGDsymmetry`  [tex: TP4:658-666]
$$\forall\theta\in\mathbb R:\ f_t(\xi)\text{ stays fixed for all }t,\xi\text{ if we set }a_l\leftarrow a_l+\theta,\ b_l\leftarrow b_l-\theta,\ c\leftarrow c-2\theta.$$
Paper's reasoning: $\nabla_{w^l}f$ is scaled by $n^{-\theta}$; with learning rate $\eta n^{-c}$ the change of $W^l$ is scaled by $\eta n^{-c-2\theta}$.
(See 9a-1 on which layers this applies to.) In the 1-hidden-layer example (TP4:500) it is applied to both layers at once.

### Definition: $r$ (`def:rMain`, `def:r`)  [tex: TP4:678-683, MP:49-53]
$$r\defeq\min(a_{L+1}+b_{L+1},\ 2a_{L+1}+c)+c-1+\min_{l=1}^{L}\big[2a_l+\mathbb I(l=1)\big].$$
Per-layer version (Prop 5.3, TP4:990): $r_l\defeq\min(a_{L+1}+b_{L+1},2a_{L+1}+c)+c-1+2a_l+\mathbb I(l=1)$ for $l\in[L]$; "$r$ is the minimum of $r_l$ over all $l$" (TP4:992).
Intuition (TP4:684): $\Delta x^L_t(\xi)=\Theta(n^{-r})$.

### Definition: Stability (`defn:stability`)  [tex: MP:32-46; informal TP4:668-676]
An abc-parametrization of an $L$-hidden-layer MLP is **stable** if
1. for every nonzero input $\xi\in\mathcal X$: $h^l_0(\xi),x^l_0(\xi)=\Theta_\xi(1)$ for all $l\in[L]$ and $\mathbb E f_0(\xi)^2=O_\xi(1)$ (expectation over initialization);
2. for any training routine, any $t\ge0$, $l\in[L]$, $\xi$: $\Delta h^l_t(\xi),\Delta x^l_t(\xi)=O_*(1)$ and $f_t(\xi)=O_*(1)$, where the hidden constant may depend on the training routine, $t$, $\xi$ and $f_0(\mathcal X)$.
Footnote (TP4:671, MP:31): the coordinates "may depend on training time and $\eta$; in particular, it's possible that they diverge with time".
"Initialization-stable" (MP:280-282) means condition 1, equivalently eq `eq:actlogitinit` below. "Pseudostable" (MP:240-242) means satisfying the three conditions of Thm 3.3.

### Definition: Nontriviality  [tex: MP:80-82; informal TP4:704-708]
Trivial: for every training routine $f_t(\xi)-f_0(\xi)\xrightarrow{\text{a.s.}}0$ for all $t\ge1$, $\xi$ (function does not evolve). Nontrivial: otherwise.
Footnote (TP4:708): "it's possible for the function $f$ to stay fixed with time, but for the features to change."

### Definition 3.5 (`defn:featurelearningMain`) and `defn:featurelearning`  [tex: TP4:720-724; MP:89-103]
Main text: admits **feature learning** (resp. **evolves the feature kernel**) if, as $n\to\infty$, $\Delta x^L_t(\xi)$ has $\Omega(1)$ coordinates (resp.
$\tfrac1n\big(x^L_t(\xi)^\top x^L_t(\zeta)-x^L_0(\xi)^\top x^L_0(\zeta)\big)=\Omega(1)$) for some training routine, time $t\ge1$ and input $\xi$ (resp. $\xi,\zeta$).
Appendix version (MP:89-103): feature learning **in the $l$-th layer** if for some training routine $\Delta x^l_t(\xi)=\Omega_*(1)$ for some $t\ge0,\xi$;
admits feature learning if in any layer. **Fixes the $l$-th layer features** if for all training routines $\|\Delta x^l_t(\xi)\|^2/n\xrightarrow{\text{a.s.}}0$ for all $t,\xi$.
`defn:featurekernelevolve` (MP:114-128): evolves the $l$th layer feature kernel if for some routine $x^l_t(\xi)^\top x^l_t(\zeta)/n-x^l_0(\xi)^\top x^l_0(\zeta)/n=\Omega_*(1)$; fixes it if this $\xrightarrow{\text{a.s.}}0$ for all routines. Each has a "prefeature" twin with $h^l$ replacing $x^l$.
Paper notes the main-text definition is "slightly different" from the appendix one but "ultimately equivalent as a result of our theorems" (TP4:723 footnote).
Remark (MP:105): "no feature learning" does not literally imply "fixes all features" (the $\Omega_*$ is probabilistic), but it does for nontrivial stable parametrizations. Remark (MP:107-111): this is "a rather weak notion", only requires change in *some* scenario.

### Definition 3.7 (Kernel regime, `defn:kernelregimeMain`) and `defn:kernelregime`  [tex: TP4:736-744; MP:133-141]
There exists a PSD kernel $K$ such that, for any training routine, time $t\ge0$ and input $\xi$, in the limit
$$f_{t+1}(\xi)=f_t(\xi)-\eta K(\xi,\xi_t)\,\mathcal L'(f_t(\xi_t),y_t),\quad\forall t\ge0.\qquad(\texttt{eqn:kerneleqn})$$
Appendix: $\{f_t(\xi)\}_{t\le T,\xi}\xrightarrow{\text d}\{\mathring f_t(\xi)\}_{t\le T,\xi}$ for every finite $T$, with $\mathring f_{t+1}(\xi)=\mathring f_t(\xi)-\eta K(\xi,\xi_t)\mathcal L'(\mathring f_t(\xi_t),y_t)$ (`eqn:kernelGD`, MP:139).
Note (TP4:770): "kernel regime is not defined as lack of feature learning".

### Definition: maximal updates  [tex: TP4:983-987 `defn:maximalupdate`; TP4:1001-1003 `defn:lastlayermaximal`]
For $l\in[L]$, $W^l$ **is updated maximally** if $\Delta W^l_tx^{l-1}_t(\xi)$ has $\Theta(1)$ coordinates for some training routine, $t\ge1$, $\xi$.
$W^{L+1}$ **is updated maximally** (resp. **initialized maximally**) if $\Delta W^{L+1}_tx^L_t(\xi)=\Theta(1)$ (resp. $W^{L+1}_0\Delta x^L_t(\xi)=\Theta(1)$) for some routine, $t\ge1$, $\xi$.

### Definition 5.1: Maximal Update Parametrization (`defn:MUP`)  [tex: TP4:956-965]
$$c=0,\quad b_l=\tfrac12\ \forall l,\quad a_l=\begin{cases}-\tfrac12&l=1\\0&2\le l\le L\\ \tfrac12&l=L+1.\end{cases}$$

### Definition (σ-gelu, `defn:gelu`)  [tex: MP:13-15]
$$x\mapsto\tfrac12x\,\mathrm{erf}(\sigma^{-1}x)+\sigma\frac{e^{-\sigma^{-2}x^2}}{2\sqrt\pi}+\tfrac x2,$$
the integral of $\tfrac12(\mathrm{erf}(\sigma^{-1}x)+1)$ that vanishes at $-\infty$; $\to$ relu as $\sigma\to0$.

### Definition (pseudo-Lipschitz, `defn:pseudoLipschitz`)  [tex: TP4:2471-2481]
$f:\mathbb R^k\to\mathbb R$ is pseudo-Lipschitz of degree $d$ if $|f(x)-f(y)|\le C\|x-y\|\big(1+\sum_{i=1}^k|x_i|^d+|y_i|^d\big)$ for some $C$; pseudo-Lipschitz if so for some degree.
Listed properties: norm may be any norm equivalent to $\ell_2$; polynomially bounded; composition of degrees $d_1,d_2$ has degree $d_1+d_2$; Lipschitz on compacts.

### Definition 7.1: Tensor Program (`defn:TensorProgram`)  [tex: TP4:1424-1440]
(Paper: "the same as $\textsc{Netsor}\top^+$ in TP3", TP4:1426 footnote.) A sequence of $\mathbb R^n$-vectors and $\mathbb R$-scalars generated from an initial set $\mathcal C$ of random scalars, $\mathcal V$ of random vectors, and $\mathcal W$ of random $n\times n$ matrices (iid Gaussian in Setup 7.2) by:
- **MatMul** `instr:matmul`: given $W\in\mathbb R^{n\times n}$, $x\in\mathbb R^n$, generate $Wx$ or $W^\top x$.
- **Nonlin** `instr:nonlin+`: given $\phi:\mathbb R^k\times\mathbb R^l\to\mathbb R$, previous scalars $\theta_1..\theta_l$, vectors $x^1..x^k$, generate $\phi(x^1,\ldots,x^k;\theta_1,\ldots,\theta_l)\in\mathbb R^n$, applied coordinatewise to each $\alpha$-slice $(x^1_\alpha..x^k_\alpha)$.
- **Moment** `instr:moment`: generate the scalar $\tfrac1n\sum_{\alpha=1}^n\phi(x^1_\alpha,\ldots,x^k_\alpha;\theta_1,\ldots,\theta_l)$.

### Setup 7.2 (`setup:netsortplus`)  [tex: TP4:1456-1459]
1. For each $W\in\mathcal W$: iid $W_{\alpha\beta}\sim\mathcal N(0,\sigma_W^2/n)$, independent across $W$.
2. For a multivariate Gaussian $Z^{\mathcal V}=\{Z^h:h\in\mathcal V\}$, the initial vectors satisfy $\{h_\alpha:h\in\mathcal V\}\sim Z^{\mathcal V}$ iid over $\alpha\in[n]$.
3. Each initial scalar $\theta\in\mathcal C$ satisfies $\theta\xrightarrow{\text{a.s.}}\mathring\theta$ for deterministic $\mathring\theta$.
(In all MLP examples $\sigma_W=1$, $Z^h$ standard Gaussians independent, and $\{\xi_t,y_t\}$ are the initial scalars, TP4:1449-1462.)

### Definition 7.3: $Z^h$ and $\mathring\theta$ (`defn:netsortplusKeyIntuit`)  [tex: TP4:1473-1508]
Recursively, for each vector $h$ and scalar $\theta$:
- **ZInit** $h\in\mathcal V$: $Z^h$ as in Setup 7.2; $\hat Z^h\defeq Z^h$, $\dot Z^h\defeq0$.
- **ZNonlin$^+$:** $Z^{\phi(x^1..x^k;\theta_1..\theta_l)}\defeq\phi(Z^{x^1},\ldots,Z^{x^k};\mathring\theta_1,\ldots,\mathring\theta_l)$.
- **ZMoment:** for $\theta=\tfrac1n\sum_\alpha\phi(x^1_\alpha..x^k_\alpha;\theta_1..\theta_l)$: $\mathring\theta\defeq\mathbb E\,\phi(Z^{x^1},\ldots,Z^{x^k};\mathring\theta_1,\ldots,\mathring\theta_l)$ (expectation over the $Z^{x^i}$; $\mathring\theta_j$ deterministic).
- **ZMatMul** `Z:MatMul`: $Z^{Wx}\defeq\hat Z^{Wx}+\dot Z^{Wx}$ for every matrix $W$ (entries $\mathcal N(0,\sigma_W^2/n)$) and vector $x$, where
  - **ZHat** `Z:Zhat`: $\hat Z^{Wx}$ is zero-mean Gaussian. With $\mathcal V_W$ the set of program vectors of the form $Wy$: $\{\hat Z^{Wy}:Wy\in\mathcal V_W\}$ is jointly Gaussian, mean zero, with $\mathrm{Cov}(\hat Z^{Wx},\hat Z^{Wy})\defeq\sigma_W^2\,\mathbb E Z^xZ^y$ for $Wx,Wy\in\mathcal V_W$; and it is mutually independent of $\{\hat Z^v:v\in\mathcal V\cup\bigcup_{\bar W\neq W}\mathcal V_{\bar W}\}$, where $\bar W$ ranges over $\mathcal W\cup\{A^\top:A\in\mathcal W\}$.
  - **ZDot** `Z:Zdot`: unwind $Z^x=\Phi(\{\hat Z^{W^\top y^i}\}_{i=1}^k,\{\hat Z^{z^i}\}_{i=1}^j;\{\mathring\theta_i\}_{i=1}^l)$ with $z^i\notin\mathcal V_{W^\top}$ and deterministic $\Phi:\mathbb R^{k+j+l}\to\mathbb R$; define $\partial Z^x/\partial\hat Z^{W^\top y^i}\defeq\partial_i\Phi(\cdots)$. Then
  $$\dot Z^{Wx}\defeq\sigma_W^2\sum_{i=1}^kZ^{y^i}\,\mathbb E\frac{\partial Z^x}{\partial\hat Z^{W^\top y^i}}.\qquad(\texttt{eqn:Zdot})$$
  Nuances in Remarks F.1/F.2 below.

### Remark F.1 `rem:PartialDer`  [tex: TP4:2442-2454]
$Z^x$ is a deterministic function $\varphi(\hat Z^{x^1},\ldots,\hat Z^{x^k})$ of the $\hat Z$ of vectors in $\mathcal V$ or introduced by MatMul; $\partial Z^x/\partial\hat Z^{x^i}\defeq\partial_i\varphi$ and $\partial Z^x/\partial\hat Z^z\defeq0$ for $z\notin\{x^1..x^k\}$. The definition "depends on the precise way the program is written, not just on the underlying mathematics". Example: $A\in\mathcal W$, $v\in\mathcal V$, $y=Av$, $x=A^\top y$ gives $Z^x=\hat Z^x+\hat Z^v$. For $x=\phi(W(y+z))$ vs $x=\phi(Wy+Wz)$ the partials w.r.t. $\hat Z^{Wy},\hat Z^{Wz}$ differ but "in both cases $\dot Z^{W^\top x}=(Z^y+Z^z)\mathbb E\phi'(\hat Z^{W(y+z)})$".
### Remark F.2 `rem:ExpectationPartialDer`  [tex: TP4:2456-2466]
If $Z^x$ is not differentiable, define the expectation via Stein's lemma: with $C_{ij}=\mathbb E Z^{y^i}Z^{y^j}$ and $b_i=\mathbb E\hat Z^{W^\top y^i}Z^x$, $a=C^+b$ (pseudoinverse) and set $\sigma_W^2\mathbb E\,\partial Z^x/\partial\hat Z^{W^\top y^i}=a_i$ (`eq:ExpectationPartialDer`).

## 3. Assumptions

Each entry: statement, where used.

- **A1 `assm:nonlin` (Assumption 3.1)** [TP4:610-616]: "Our main results in this section (and this section only) will assume $\phi$ is either tanh or ... $\sigma$-gelu ... for sufficiently small $\sigma>0$". Needed only for the *classification* (Thms 3.3, 3.4, 3.6, 3.8, Cor 3.9, 3.10). "We believe our results here will hold for generic nonlinearities". MP:187-199 (`rem:nonlinspecificity`): the $\phi$ assumption is only needed to explicitly construct a training routine giving feature learning when $r=0$, and to prove that a limit cannot be both kernel regime and feature learning (false for linear $\phi$, TP4:771-772: a linear 1-hidden-layer net with only the first layer trained is both). The proof uses Properties `prop:geluprop` and `prop:tanhprop` (Section 5.21 below).
- **A2 `assm:phismooth`** [MP:299-301]: "$\phi'$ is pseudo-Lipschitz and not almost everywhere zero." Used for the program construction/Master Theorem for any abc-parametrization. Main text phrases it as "$\phi$ has a polynomially bounded weak 2nd derivative and the loss has a continuous derivative w.r.t. the prediction" (TP4:430). Also the hypothesis "Suppose $\phi'$ is pseudo-Lipschitz" in Thms 6.1, 6.3, 6.4.
- **A3 `assm:MasterTheoremSmoothness`** [TP4:2484-2491]: (1) a function $\phi(;-):\mathbb R^{0+l}\to\mathbb R$ with only parameter arguments used in Moment is continuous in them; (2) any other $\phi(-;-):\mathbb R^{k+l}\to\mathbb R$ ($k>0$) used in Nonlin or Moment is pseudo-Lipschitz in **all** arguments, inputs and parameters. Statement 1 is used to allow any loss with continuous derivative (TP4:2494). Remark (TP4:2496-2497): versions without smoothness exist in TP3 under a "rank stability" condition; "This rank stability should be generically true, but checking it rigorously is subtle".
- **A4 `thm:initstable` hypothesis** [MP:251-252]: $\phi$ not zero almost everywhere.
- **A5 Master theorem input conditions** [TP4:1537-1538; Setup 7.2]: Gaussian iid initial matrices and vectors; initial scalars converge a.s.; every $\theta$ introduced in the SGD program converges to 0 or 1 under pseudostability (MP:345, 515, 586) -- "if $\theta$ blows up to $\infty$ then we can't [apply the Master Theorem]" (MP:345).
- **A6 proof simplification (not a theorem hypothesis)** [MP:292-297]: "For clarity of the proof, we will assume $a_{L+1}+b_{L+1}\le2a_{L+1}+c$ ... The case of $a_{L+1}+b_{L+1}>2a_{L+1}+c$, corresponding to a 1-step 'lag' ..., can be dealt with similarly." Remark MP:788-790 says the NNGP corollary applies anyway if this fails; MP:1111-1114 treats violations case by case in `cor:r=00003D0Unstable`.
- **A7 proof simplification** [MP:384-409]: "we will assume $a_{L+1}+b_{L+1}>1/2$, and remark whenever the case $a_{L+1}+b_{L+1}=1/2$ involves subtleties". For $=1/2$ the proof conditions on $f_0$ (a nontrivial Gaussian) and replaces $\widehat W^{L+1}_0$ by $\widehat W^{L+1}_{\mathcal E}\defeq X^\top(\Sigma^+\tfrac{g}{\sqrt n})+\widetilde W^{L+1}_0-X^\top(\Sigma^+\gamma)$, using rank stability of programs without scalars (MP:399).
- **A8 proof simplification** [MP:305]: input dimension $d=1$, parametrization initialization-stable. [TP4:1025] also $\eta=1$ in Section 6 derivations.
- **A9 batch size 1** [TP4:717 footnote], SGD only.
- **A10 time horizon** [TP4:436-440]: $t$ independent of $n$; "it is possible to prove a quantitative version of the Master Theorem, by which one can straightforwardly allow training time to increase with width" (not done).
- **A11 alignment/LLN heuristic (not formal)** [TP4:975-981, 944]: in a stable parametrization $x$ and $\bar x$ (activations before/after previous layers' updates) are strongly correlated, so $x^\top\bar x/n\to R\neq0$ (LLN); $dh$ "has the same size as the last layer weights" (called "heuristically"); at initialization $W^{L+1}$ and $x^L$ are independent zero-mean so the contraction is CLT-sized.
- **A12 Gaussian initialization** [TP4:403-414, 1460; 2428-2438]: $\mathcal N(0,1/n)$ middle weights (CLT effect); $\mathcal N(0,1/n^2)$ mean-field-style initialization makes the function "stuck at initialization" (TP4:407, 2433-2436).
- **A13 NTP "generic" nonvanishing expectation** [TP4:1909]: "$\phi'(h_0(\xi)_\alpha)\phi'(h_{0\alpha})=\Theta(1)$ and should have a nonzero expectation over random initialization (for example, if $\phi$ is relu then this is obvious)" -- stated as informal justification.

## 4. Rules / parameterization tables

### Table 1 (`tab:summary`)  [tex: TP4:618-656]
Caption: "We summarize the abc values of SP (standard), NTP (Neural Tangent), MFP (Mean Field, for 1-hidden-layer nets), μP (Maximal Update, ours). We show the minimal value of $c$ such that the parametrization is stable (`defn:stability`). We also list the quantities $r,2a_{L+1}+c,a_{L+1}+b_{L+1}+r$ involved in stability, feature learning, and kernel regime properties of the parametrizations. Here we only focus on scaling with $n$ and ignore dependence on input dimension." Header row "(Definition) | SP (w/ LR $\frac1n$) | NTP | MFP ($L=1$) | μP (ours)".

| row | definition | SP (w/ LR $1/n$) | NTP | MFP ($L=1$) | μP (ours) |
|---|---|---|---|---|---|
| $a_l$ | $W^l=n^{-a_l}w^l$ | $0$ | $0$ for $l=1$; $\tfrac12$ for $l\ge2$ | $0$ for $l=1$; $1$ for $l=2$ | $-\tfrac12$ for $l=1$; $0$ for $2\le l\le L$; $\tfrac12$ for $l=L+1$ |
| $b_l$ | $w^l_{\alpha\beta}\sim\mathcal N(0,n^{-2b_l})$ | $0$ for $l=1$; $\tfrac12$ for $l\ge2$ | $0$ | $0$ | $\tfrac12$ |
| $c$ | LR $=\eta n^{-c}$ | $1$ | $0$ | $-1$ | $0$ |
| $r$ | `def:rMain` | $\tfrac12$ | $\tfrac12$ | $0$ | $0$ |
| $2a_{L+1}+c$ | | $1$ | $1$ | $1$ | $1$ |
| $a_{L+1}+b_{L+1}+r$ | | $1$ | $1$ | $1$ | $1$ |
| Nontrivial? | | ✓ | ✓ | ✓ | ✓ |
| Stable? | | ✓ | ✓ | ✓ | ✓ |
| Feature Learning? | | (blank) | (blank) | ✓ | ✓ |
| Kernel Regime? | | ✓ | ✓ | (blank) | (blank) |

Table-embedded definition shown above the table: $h^1=W^1\xi\in\mathbb R^n$, $x^l=\phi(h^l)\in\mathbb R^n$, $h^{l+1}=W^{l+1}x^l\in\mathbb R^n$, $f(\xi)=W^{L+1}x^L$ (TP4:624).
In the "$a_l$" row the SP cell is the single entry 0 (all $l$, including $L+1$); the "$b_l$" cell for SP covers $l\ge2$ including $l=L+1$.

### Examples in the introduction [tex: TP4:288-298]
- NTP: $a_1=0$, $a_l=1/2$ for $l\ge2$; $b_l=0$ for all $l$; $c=0$.
- MFP ($L=1$): $a_1=0$, $a_2=1$; $b_l=0$; $c=-1$.
- SP (PyTorch default, "fanin"/"Lecun" init; Kaiming same up to constants): $a_l=0$ for all $l$; $b_1=0$, $b_l=1/2$ for $l\ge2$; $c=0$. "However, we shall see that $c$ is too small (learning rate too large) in SP." Footnote: TensorFlow default (Glorot, variance $\propto 1/(\mathrm{fanin}+\mathrm{fanout})$) "causes the first layer preactivation to converge to 0 as $n\to\infty$".
- μP: $a_1=-1/2$, $a_{L+1}=1/2$, $a_l=0$ for $2\le l\le L$; $b_l=1/2$ for all $l$; $c=0$ [TP4:334]. "In a 1-hidden-layer MLP, this specializes to MFP, up to symmetry (see `stmt:SGDsymmetry`)".
- Shallow-network 1-hidden examples (TP4:486-487): NTP $a_u=b_v=b_u=0$, $a_v=1/2$, $c=0$. MFP $a_v=1$, $a_u=b_u=b_v=0$, $c=-1$, equivalently (via symmetry with $\theta=-1/2$) $a_u=-1/2$, $a_v=b_u=b_v=1/2$, $c=0$.

### Equivalent μP forms obtained by the SGD symmetry (stated in the paper) [tex: TP4:1035, 1950, 1989-1996]
1-hidden-layer μP: $U=\sqrt n\,u$, $V=\frac1{\sqrt n}v$ with $u_{\alpha\beta},v_{\alpha\beta}\sim\mathcal N(0,1/n)$ (so $U_0$ has iid $\mathcal N(0,1)$ entries). With bias: $B=\alpha\sqrt n\,\beta$, $\beta=0$ at init, $\alpha$ a bias multiplier (TP4:1989).
For a *linear* network "the explicit multipliers cancel" (TP4:2221): can be written $f=vh,\ h=u\xi+b$ with $b=\alpha\beta$ (TP4:1994-1996).

### μP for MLP with biases and general architectures (App. C `sec:abcAnyArch`)  [tex: TP4:1913-1940]
- Each parameter tensor $W$ has its own $a_W,b_W$: $W=n^{-a_W}w$, $w_{\alpha\beta}\sim\mathcal N(0,n^{-2b_W})$; learning rate still $\eta n^{-c}$ (TP4:1917-1918).
- **MLP with biases** (TP4:1923-1927): $h^l(\xi)=W^lx^{l-1}(\xi)+b^l$, $b^l\in\mathbb R^n$, $l\in[L]$: in μP $a_{b^l}=-1/2$, $b_{b^l}=1/2$. Output bias $b^{L+1}$ in $f=W^{L+1}x^L+b^{L+1}$: $a_{b^{L+1}}=b_{b^{L+1}}=0$.
- **General rule** (TP4:1929-1935): for any architecture expressible as a Tensor Program, "the learning rate is always independent of width, i.e. $c=0$. For any parameter tensor $W$, $b_W$ is always $1/2$, and $a_W$ can be defined as follows:"
  - If $W$ is not an output weight matrix: $a_W=-1+\tfrac12p_W$, $p_W=\lim_{n\to\infty}\log_n\#(W)$, which is a) 0 if both sides of $W$ are fixed w.r.t. $n$; b) 1 if $W$ is a vector (e.g. bias) or has one side fixed (e.g. $W^1$); c) 2 if $W$ is a matrix with both sides scaling like $n$.
  - If $W$ is an output weight matrix (output dimension fixed): $a_W=\tfrac12$.
  - If $W$ is an output bias: $a_W=0$.
- Optimality (TP4:1937-1940): "One can formalize ... Then one can show that μP is the unique stable abc-parametrization such that all of its parameter tensors are updated maximally and all of its readout weights are initialized maximally." (stated, not proved).
(See 9a-2: "$b_W$ is always 1/2" vs $b_{b^{L+1}}=0$.)

### Stability / classification conditions (Thm 3.3) -- the "a/b/c inequalities" (see Section 5)
$a_1+b_1=0$; $a_l+b_l=\tfrac12$ for $l\in[2,L]$; $a_{L+1}+b_{L+1}\ge\tfrac12$; $r\ge0$; $2a_{L+1}+c\ge1$; $a_{L+1}+b_{L+1}+r\ge1$.

### Uniform parametrizations UP$_r$ (Thm G.4 `thm:uniformparam`)  [tex: TP4:2532-2537]
For $r\in[0,1/2]$ the unique (modulo `stmt:SGDsymmetry`) stable abc-parametrization with that $r$, MLP body updated uniformly, and $W^{L+1}$ initialized and updated maximally:
$$a_l=-\tfrac12\mathbb I(l=1)+r\ \ \forall l\in[L],\quad a_{L+1}=\tfrac12;\qquad b_l=\tfrac12-r;\qquad c=0.$$
"In particular, UP$_0$ is μP and UP$_{1/2}$ is NTP" (TP4:2550). For $r>1/2$ not stable ("$W_0$ would need to be $\Theta(n^{r-1})$").

### "Scale of quantities" bookkeeping used in the proofs  [tex: MP:309-345]
(Initial scalars of the SGD program; exponents are exact.) For the program MP:306-344:
- $\theta_{W^l}\defeq n^{-(a_{L+1}+b_{L+1}+c-1+2a_l)}$ for $l\ge2$ ("$n$ times the scale of coordinates of $\Delta W^l_t$");
- $\theta_1=\theta_{W^1}\defeq n^{-(a_{L+1}+b_{L+1}+c+2a_1)}$;
- $\theta_{L+1}=\theta_{W^{L+1}}\defeq n^{-2a_{L+1}-c}$; $\theta_f\defeq n^{-(a_{L+1}+b_{L+1})}$;
- $\theta_{h^l}=\theta_{x^l}=\theta_l\defeq\max_{m\le l}\theta_{W^m}=\max(\theta_{W^l},\theta_{l-1})=n^{-(a_{L+1}+b_{L+1}+c-1+\min_{m=1}^l(2a_m+\mathbb I(m=1)))}$ (`eq:thetal`); in particular $\theta_L=n^{-r}$;
- convenience scalars $\theta_{x^{l-1}/h^l}=\theta_{x^{l-1}}/\theta_{h^l}$, $\theta_{W^l/h^l}=\theta_{W^l}/\theta_{h^l}$, $\theta_{W^lx^{l-1}/h^l}=\theta_{W^l}\theta_{x^{l-1}}/\theta_{h^l}$, $\theta_{L+1/f}=\theta_{L+1}/\theta_f$, $\theta'_{L+1}=n\theta_{L+1}=n^{1-2a_{L+1}-c}$, $\theta'_{Lf}=n\theta_L\theta_f=n^{1-(r+a_{L+1}+b_{L+1})}$.
- Weight-change identities (`eq:delWl`, `eq:delW1`, MP:357-361): $W^l_t-W^l_{t-1}=-\eta n^{-c}\chi_{t-1}n^{-2a_l}\theta_f\,dh^l_{t-1}x^{l-1\top}_{t-1}=-\eta\chi_{t-1}\theta_{W^l}\tfrac1n\,h^l_{t-1}x^{l-1\top}_{t-1}$ for $l\in[2,L]$, and for $l=1$: $-\eta n^{-c}\chi_{t-1}n^{-2a_l}\theta_fdh^l_{t-1}\xi^\top_{t-1}=-\eta\chi_{t-1}\theta_{W^l}h^l_{t-1}\xi^\top_{t-1}$ (in both, the last expression is printed with $h^l_{t-1}$ where $dh^l_{t-1}$ is expected; see 9a-9).

## 5. Theorems, lemmas, propositions, corollaries

(Main-text statements first, with the appendix restatements noted. "Proof idea" is mine from reading the TeX.)

### 5.1 Theorem 3.3 (Stability Characterization) `thm:stabilityconditionsMain` / `thm:stabilityconditions`  [TP4:685-702; MP:56-75]
Appendix version adds hypothesis "Suppose $\phi$ is tanh or $\sigma$-gelu for sufficiently small $\sigma$". An abc-parametrization is stable iff
1. ((pre)activations $x^l_0,h^l_0$ at init are $\Theta(1)$ and logits $f_0$ are $O(1)$)
$$a_1+b_1=0;\quad a_l+b_l=1/2\ \ \forall l\in[2,L];\quad a_{L+1}+b_{L+1}\ge1/2.\qquad(\texttt{eq:actlogitinit})$$
2. (features don't blow up, $\Delta x^l_t=O(1)$ for all $l$) $\ r\ge0.$ $\quad$(`eqn:DeltaWNotTooBig`)
3. (logits don't blow up during training, i.e. $\Delta W^{L+1}_tx^L_t,\ W^{L+1}_0\Delta x^L_t=O(1)$)
$$2a_{L+1}+c\ge1;\qquad a_{L+1}+b_{L+1}+r\ge1.\qquad(\texttt{eq:logitblowuptrain})$$
Remark MP:77: $\Delta W^{L+1}_t=\Theta(n^{-(2a_{L+1}+c)})$ correlated with $x^L_t=\Theta(1)$ (LLN); $W^{L+1}_0=\Theta(n^{-(a_{L+1}+b_{L+1})})$ and $\Delta x^L_t=\Theta(n^{-r})$ interact by LLN.
*Proof idea* (MP:246-280, 580-625, 1121-1134 `thm:stablePseudostable`): (i) `thm:initstable`: $h^1=W^1\xi$ is $\mathcal N(0,n^{-(a_1+b_1)}\|\xi\|^2)$; by the Master Theorem and $\phi\not\equiv0$ the hidden layers are $\Theta(1)$ iff $\theta_l\defeq n^{1/2-(a_l+b_l)}=1$ for $2\le l\le L$ (otherwise $h^m=\Theta(n^{1/2-(a_m+b_m)})$ for the first offending $m$); $\mathbb Ef_0^2=(n^{1/2-(a_{L+1}+b_{L+1})})^2\mathbb E\|Z^{x^L}\|^2/n$. (ii) Encode SGD as a Tensor Program (MP:309-509); if the three conditions hold all $\theta$'s tend to 0 or 1 so the limit exists and $\Delta h,\Delta x,f=O_*(1)$ (`prop:pseudostable=00003D>stable`, MP:606-611). (iii) Conversely: $r<0$ gives $\Delta h^\ell_1(\xi_0)=\theta_\ell\,\delta h_1^\ell$ with $\theta_\ell\to\infty$ and $\delta h_1^\ell=\Theta(1)$ for small $\eta$ (`lem:r<0Unstable`); $r\ge0$ but $a_{L+1}+b_{L+1}<1$ or $2a_{L+1}+c<1$ gives $\theta'_{Lf}\to\infty$ or $\theta'_{L+1}\to\infty$ and $|\delta f_1|\to\infty$ (`cor:r>0Unstable` using the kernel formula; `cor:r=00003D0Unstable` using the gelu/tanh function-moves theorems). Uses A1, A2, A6, A7.

### 5.2 Theorem 3.4 (Nontriviality) `thm:nontriviality` / `thm:nontrivial`  [TP4:711-713; MP:84-87]
A stable abc-parametrization is nontrivial iff $a_{L+1}+b_{L+1}+r=1$ or $2a_{L+1}+c=1$. (Appendix version: $\phi$ tanh or $\sigma$-gelu.)
*Proof idea:* trivial if both $>1$ (`lem:trivialPseudostableParam`, MP:598-604: $\theta'_{L+1},\theta'_{Lf}\to0$ so $\delta\mathring f_t=0$ by `eq:delflimit`). $r>0$: nonzero kernel iff $\mathring\theta'_{L+1}$ or $\mathring\theta'_{Lf}$ is 1 (`cor:r>0Nontrivial`, MP:766-772). $r=0$: via `thm:geluFunctionMoves`/`thm:tanhfunctionmoves`: $\partial^3_\eta\mathring f_1\neq0$ (`prop:r=00003D0Nontrivial`, MP:1079-1085, which is stated "iff $a_{L+1}+b_{L+1}=1$ or $2a_{L+1}+c=1$", i.e. with $r=0$).

### 5.3 Theorem 3.6 `thm:featurelearningMain`  [TP4:730-732]
A nontrivial stable abc-parametrization admits feature learning iff it evolves the feature kernel iff $r=0$.

### 5.4 Theorem 3.8 `thm:kernelregimeMain`  [TP4:745-747]
A nontrivial stable abc-parametrization is in kernel regime iff $r>0$. (NTP: $r=1/2$ and $K$ the NTK.)

### 5.5 Corollary 3.9 (Dynamical Dichotomy) `cor:dichotomyMain` / `cor:dichotomy`  [TP4:766-768; MP:183-185]
A nontrivial stable abc-parametrization either admits feature learning or is in kernel regime, but not both. (Appendix: for $\phi$ tanh or $\sigma$-gelu, small $\sigma$.) "In addition, `assm:nonlin` is necessary" (TP4:771).

### 5.6 Corollary 3.10 `cor:FLnoGP`  [TP4:775-777]
Any nontrivial stable *feature learning* abc-parametrization must have $\lim_{n\to\infty}f_0(\xi)=0$ for all $\xi$ (almost sure limit).

### 5.7 Theorem (Classification of abc-parametrizations) `thm:main`  [MP:146-178]
$\phi$ tanh or $\sigma$-gelu (small $\sigma$). For a nontrivial stable parametrization of an $L$-hidden-layer MLP:
1. The following are equivalent to $r=0$: (a) feature learning; (b) feature learning in the $L$th layer; (c) feature kernels evolution; (d) feature kernel evolution in the $L$th layer; (e)-(h) the four prefeature analogues.
2. The following are equivalent to $r>0$: (a) kernel regime; (b) fixes all features; (c) fixes features in the $L$th layer; (d) fixes all feature kernels; (e) fixes feature kernel in the $L$th layer; (f)-(i) the prefeature analogues (all prefeatures; prefeatures in layer $L$; all prefeature kernels; prefeature kernel in layer $L$).
3. If there is feature learning *or* feature kernel evolution *or* prefeature learning *or* prefeature kernel evolution in layer $l$, then there is feature learning *and* feature kernel evolution *and* prefeature learning *and* prefeature kernel evolution in layers $l,\ldots,L$.
4. If $r=0$, then for all $\xi$, $f_0(\xi)\xrightarrow{\text{a.s.}}0$ and $f_t(\xi)\xrightarrow{\text{a.s.}}\mathring f_t(\xi)$ for some deterministic $\mathring f_t(\xi)$. "However, the converse is not true."
5. If $r>0$, $a_{L+1}+b_{L+1}+r>1$ and $2a_{L+1}+c=1$, then we have the Neural Network-Gaussian Process limit.
*Proof idea* (MP:1143-1156): $r=0\Rightarrow$ everything in (1) by `cor:r=0LearnsFeatures`; $r>0\Rightarrow$ everything in (2) by `prop:r>0FixesFeatures` and `thm:kerneldynamics`; hence equivalences. (4): $r=0$ and nontrivial give $a_{L+1}+b_{L+1}\ge1$ so $f_0$ has std $\Theta(n^{1/2-(a_{L+1}+b_{L+1})})\to0$ and the program is unconditional; converse false by (5). (5) is `cor:nngplimit`.
Main text (TP4:779): "feature learning in layer $l$ would imply the same for layers $l,\ldots,L$; ... in any feature learning parametrization, $f_t$ in the large $n$ limit becomes deterministic".

### 5.8 Theorem 4.1 (SP)  [TP4:895-898]
An $L$-hidden-layer MLP in standard parametrization (eq `eq:standardparam`, Table 1) can only allow SGD learning rate of order $O(1/n)$ if we require $\lim_{n\to\infty}\mathbb Ef_t(\xi)^2<\infty$ for all training routine, time $t$, input $\xi$. In this case it is in kernel regime and does not admit feature learning. ("follows trivially from Thm 3.3 and Cor 3.9".) (`eq:standardparam`, TP4:829-831: $a_l=0\ \forall l$, $b_1=0$, $b_l=1/2\ \forall l\ge2$.)

### 5.9 Proposition 5.3 `prop:maximalupdate`  [TP4:988-991]
In a stable abc-parametrization, for $l\in[L]$, $W^l$ is updated maximally iff $r_l\defeq\min(a_{L+1}+b_{L+1},2a_{L+1}+c)+c-1+2a_l+\mathbb I(l=1)=0$.
### 5.10 Proposition 5.5 `prop:lastlayermaximal`  [TP4:1005-1007]
In a stable abc-parametrization, $W^{L+1}$ is 1) updated maximally iff $2a_{L+1}+c=1$, and 2) initialized maximally iff $a_{L+1}+b_{L+1}+r=1$. (Remark TP4:1008: nontrivial iff $W^{L+1}$ maximally updated or initialized.)
### 5.11 Theorem 5.6 `thm:MUPvertex`  [TP4:1010-1013]
In μP, $W^l$ is updated maximally for every $l\in[L+1]$, and $W^{L+1}$ is also initialized maximally. μP is the unique stable abc-parametrization with this property.
*Proof:* "easily conclude" from Prop 5.3, 5.5, Thm 3.3 (TP4:1009); the proofs of Prop 5.3/5.5 are "easy modification of the reasoning in `sec:featurelearning,sec:kernelregime`" (MP:1173-1174), by cases $r>0$ and $r=0$.
Footnotes (TP4:997, 999): maximal updates need not imply nontriviality, e.g. $b_l=1/2\ \forall l,\ a_1=-1/2,\ a_2=100+1/2,\ c=-100$ ($L=2$) performs feature learning in a trivial parametrization; $a_{L+1}=100+1/2,\ b_{L+1}=-100+1/2$ makes $\Delta W^{L+1}$ negligible.
### 5.12 Theorem 6.1 (1-hidden-layer μP limit) `thm:1LPMUPLimit`  [TP4:1077-1090]
1-hidden-layer MLP $f=Vx$, $x=\phi(h)$, $h=U\xi$ in μP ($U=\sqrt nu$, $V=\frac1{\sqrt n}v$, $u_{\alpha\beta},v_{\alpha\beta}\sim\mathcal N(0,1/n)$), any training routine with learning rate 1; suppose $\phi'$ pseudo-Lipschitz. For every $\xi$, $f_t(\xi)\xrightarrow{\text{a.s.}}\mathring f_t(\xi)$:
$$\mathring f_t(\xi)=\mathbb E\,Z^{nV_t}Z^{x_t(\xi)},\quad Z^{x_t(\xi)}=\phi(Z^{h_t(\xi)}),\quad Z^{h_t(\xi)}=\xi Z^{U_t},$$
$$\mathring\chi_t=\mathcal L'(\mathring f_t,y_t),\quad Z^{nV_{t+1}}=Z^{nV_t}-\mathring\chi_tZ^{x_t},\quad Z^{U_{t+1}}=Z^{U_t}-\mathring\chi_t\xi_tZ^{nV_t}\phi'(Z^{h_t}),$$
initial conditions: $Z^{U_0},Z^{nV_0}$ independent standard Gaussians; $\mathring f_t=\mathring f_t(\xi_t)$, $x_t=x_t(\xi_t)$, $h_t=h_t(\xi_t)$ in the updates. (Eqs `eqn:MUP1LPforward`, `eqn:MUP1LPSGD`.) Discrete-time minibatched mean-field limit; footnote: initialization may be any pseudo-Lipschitz image of Gaussians.
### 5.13 Corollary 6.2 `cor:lin1LP` / Theorem D.1 `thm:lin1LPGeneral`  [TP4:1098-1108; 1952-1967]
$\phi=\mathrm{id}$, 1-hidden-layer, learning rate 1: $\mathring f_t(\xi)=(A_tC_t+B_tD_t)\xi$, $\mathring\chi_t=\mathcal L'(\mathring f_t,y_t)$,
$$(A_{t+1},B_{t+1})=(A_t,B_t)-\mathring\chi_t\xi_t(C_t,D_t),\quad(C_{t+1},D_{t+1})=(C_t,D_t)-\mathring\chi_t\xi_t(A_t,B_t),\quad A_0=D_0=1,\ B_0=C_0=0.$$
General $d,d_{\rm o}$, learning rate $\eta$ (Thm D.1):
$$\mathring f_t(\xi)=(A_tC_t+B_tD_t)\xi\in\mathbb R^{d_{\rm o}},\ \ (A_{t+1},B_{t+1})=(A_t,B_t)-\eta\mathring\chi_t\otimes(C_t\xi_t,D_t\xi_t),\ \ (C_{t+1},D_{t+1})=(C_t,D_t)-\eta(A_t^\top\mathring\chi_t,B_t^\top\mathring\chi_t)\otimes\xi_t,$$
$\otimes$ the outer product ($u\otimes v=uv^\top$), $A_0=I_{d_{\rm o}}$, $D_0=I_d$, $B_0=0\in\mathbb R^{d_{\rm o}\times d}$, $C_0=0\in\mathbb R^{d\times d_{\rm o}}$. Main-text remark (TP4:1110): equivalent to a width-$(d+d_{\rm o})$ linear network with "diagonal" instead of random initialization.
### 5.14 Theorem 6.3 (2-hidden-layer, partially decoupled backprop) `thm:decoupledSGD2LP`  [TP4:1228-1264]
Setting (TP4:1116-1151): $f=V\bar x$, $\bar x=\phi(\bar h)$, $\bar h=Wx$, $x=\phi(h)$, $h=U\xi$; $U=\sqrt nu$, $V=\frac1{\sqrt n}v$; $u,W,v\sim\mathcal N(0,1/n)$. Backward pass uses an iid copy $\widetilde W$ of $W^\top$ instead of $W^\top$: $dx_t=(\widetilde W+\Delta W_t^\top)d\bar h_t$ (`eqn:decoupledbackprop`); updates (`eq:WupdateDecoupledsgd`): $V_{t+1}=V_t-\chi_t\bar x_t^\top/n$, $\Delta W_{t+1}=\Delta W_t-\chi_td\bar h_tx_t^\top/n$, $U_{t+1}=U_t-\chi_t\xi_tdh_t^\top$. Statement: with $\phi'$ pseudo-Lipschitz, learning rate 1, $f_t(\xi)\xrightarrow{\text{a.s.}}\mathring f_t(\xi)=\mathbb EZ^{nV_t}Z^{\bar x_t(\xi)}$ where
- forward: $Z^{\bar x_t(\xi)}=\phi(Z^{\bar h_t(\xi)})$, $Z^{x_t(\xi)}=\phi(Z^{h_t(\xi)})$, $Z^{h_t(\xi)}=\xi Z^{U_t}$,
$$Z^{\bar h_t(\xi)}=Z^{Wx_t(\xi)}-\sum_{s=0}^{t-1}\mathring\chi_sZ^{d\bar h_s}\,\mathbb EZ^{x_s}Z^{x_t(\xi)}\ (\texttt{eq:Zh2}),\quad\{Z^{Wx_t(\xi)}\}_{\xi,t}\text{ centered jointly Gaussian},\ \mathrm{Cov}(Z^{Wx_t(\xi)},Z^{Wx_s(\zeta)})=\mathbb EZ^{x_t(\xi)}Z^{x_s(\zeta)};$$
- backward: $\chi_t=\mathcal L'(\mathring f_t,y_t)$, $Z^{d\bar x_t}=Z^{nV_t}$, $Z^{d\bar h_t}=\phi'(Z^{\bar h_t})Z^{d\bar x_t}$, $Z^{dh_t}=\phi'(Z^{h_t})Z^{dx_t}$,
$$Z^{dx_t}=Z^{\widetilde Wd\bar h_t}-\sum_{s=0}^{t-1}\mathring\chi_sZ^{x_s}\,\mathbb EZ^{d\bar h_s}Z^{d\bar h_t}\ (\texttt{eq:Zdx1}),\quad\{Z^{\widetilde Wd\bar h_t}\}_t\text{ centered jointly Gaussian},\ \mathrm{Cov}=\mathbb EZ^{d\bar h_t}Z^{d\bar h_s};$$
- updates: $Z^{nV_{t+1}}=Z^{nV_t}-\mathring\chi_tZ^{\bar x_t}$, $Z^{U_{t+1}}=Z^{U_t}-\mathring\chi_t\xi_tZ^{dh_t}$; $Z^{U_0},Z^{nV_0}$ independent standard Gaussians; $\{Z^{Wx_t(\xi)}\},\{Z^{\widetilde Wd\bar h_t}\},Z^{U_0},Z^{nV_0}$ mutually independent.
### 5.15 Theorem 6.4 (2-hidden-layer, normal SGD) `thm:SGD2LP`  [TP4:1331-1367]
Same as 5.14 except (`eq:Zh2` replaced):
$$Z^{\bar h_t(\xi)}=\hat Z^{Wx_t(\xi)}+\dot Z^{Wx_t(\xi)}-\sum_{s=0}^{t-1}\mathring\chi_sZ^{d\bar h_s}\mathbb EZ^{x_s}Z^{x_t(\xi)},\quad\{\hat Z^{Wx_t(\xi)}\}\text{ centered jointly Gaussian},\ \mathrm{Cov}(\hat Z^{Wx_t(\xi)},\hat Z^{Wx_s(\zeta)})=\mathbb EZ^{x_t(\xi)}Z^{x_s(\zeta)},$$
and (`eq:Zdx1` replaced)
$$Z^{dx_t}=\hat Z^{W^\top d\bar h_t}+\dot Z^{W^\top d\bar h_t}-\sum_{s=0}^{t-1}\mathring\chi_sZ^{x_s}\mathbb EZ^{d\bar h_s}Z^{d\bar h_t},\quad\mathrm{Cov}(\hat Z^{W^\top d\bar h_t},\hat Z^{W^\top d\bar h_s})=\mathbb EZ^{d\bar h_t}Z^{d\bar h_s}.$$
$\dot Z^{Wx_t(\xi)}\defeq\sum_{r=0}^{t-1}\theta_rZ^{d\bar h_r}$ with $\theta_r=\mathbb E\,\partial\Phi(\hat Z^{W^\top d\bar h_0},\ldots,\hat Z^{W^\top d\bar h_{t-1}},Z^{U_0})/\partial\hat Z^{W^\top d\bar h_r}$ where $Z^{x_t(\xi)}=\Phi(\hat Z^{W^\top d\bar h_0},\ldots,\hat Z^{W^\top d\bar h_{t-1}},Z^{U_0})$; likewise $\dot Z^{W^\top d\bar h_t}\defeq\sum_{r=0}^{t-1}\theta_rZ^{x_r}$ with $\theta_r=\mathbb E\,\partial\Psi(\hat Z^{Wx_0},\ldots,\hat Z^{Wx_{t-1}},Z^{V_0})/\partial\hat Z^{Wx_r}$, $Z^{d\bar h_t}=\Psi(\hat Z^{Wx_0},\ldots,\hat Z^{Wx_{t-1}},Z^{V_0})$ ($Z^{V_0}$ as printed; see 9a-10). Worked example (TP4:1369-1372): $Z^{x_1(\xi)}=\Phi(Z^{W^\top d\bar h_0},Z^{U_0})$, $\Phi(z,u)=\phi(\xi u-\mathring\chi_0\xi_0\xi\phi'(\xi_0u)z)$, so $\theta_0=-\mathring\chi_0\xi_0\xi\,\mathbb E\phi'(Z^{h_1(\xi)})\phi'(Z^{h_0})$ and $\dot Z^{Wx_1(\xi)}=-\mathring\chi_0\xi_0\xi\,Z^{d\bar h_0}\mathbb E\phi'(Z^{h_1(\xi)})\phi'(Z^{h_0})$.
### 5.16 Theorem 7.4 (Tensor Program Master Theorem) `thm:PLNetsorT+MasterTheorem`  [TP4:1536-1549]
"c.f. Theorem E.15 of TP3". Fix a Tensor Program initialized per Setup 7.2 and adopt `assm:MasterTheoremSmoothness`. Then (1) for any fixed $k$ and any pseudo-Lipschitz $\psi:\mathbb R^k\to\mathbb R$, as $n\to\infty$
$$\frac1n\sum_{\alpha=1}^n\psi(h^1_\alpha,\ldots,h^k_\alpha)\xrightarrow{\text{a.s.}}\mathbb E\,\psi(Z^{h^1},\ldots,Z^{h^k})\qquad(\texttt{eqn:mastertheorem})$$
for any vectors $h^1..h^k$ in the program, $Z^{h^i}$ as in Def 7.3; (2) any scalar $\theta$ in the program tends to $\mathring\theta$ almost surely.
Proof: not given (cited to TP3). Paper's remark (TP4:1552): a.s. formulation is "strictly" stronger than convergence in distribution.
### 5.17 Algorithm 1 (`alg:infwidthlimit`) [TP4:1561-1569]
(1) Write the computation graph of training and inference as a Tensor Program; (2) compute $Z^h$ for each vector and $\mathring\theta$ for each scalar by Def 7.3; (3) write logits $f_t(\xi)$ as scalars so $\mathring f_t(\xi)$ is computed; for $t$ the inference time this is the output of the infinite-width network after training.
### 5.18 `thm:initstable` [MP:251-253]
Assume $\phi$ not zero a.e. For any parametrization, [`eq:initstable` holds] iff [`eq:actlogitinit` holds].
### 5.26 Remarks (paper claims) [TP4:787-809]
- **Function Space Picture** (TP4:787-797): a kernel-regime limit lives solely in function space (evolution of $f$ determined by $\{\lim f_t(\zeta)\}_\zeta$, $\eta$, $\mathcal L$, $(\xi_t,y_t)$); feature-learning limits do not, so the dichotomy is also a dichotomy over sufficiency of the function-space picture. Two settings with equal function values but different $f_{t+1}$: (1) $t=0$, where $\lim f_0\equiv0$ by Cor 3.10 yet an SGD step changes $f$; (2) relu with inputs and very large LR saturating all neurons in the zero region, so $f\equiv0$ and stays fixed.
- **Not All Dynamics are Infinite-Width Limits** (TP4:799-809): a function-space dynamics with $f_{t+1}-f_t$ nonlinear in $\mathcal L'(f_t(\xi_t),y_t)$ (e.g. higher-order generalizations of `eqn:kerneleqn` from a Taylor expansion at initialization) is not a valid infinite-width limit of any abc-parametrization. Footnote: the Neural Tangent Hierarchy equals NTK for $t=O(1)$, and its functional dynamics depends on $n$.

### 5.19 Program-level results (all in MP, §"The Infinite-Width Limit", 510-625)
- `prop:Zdotdx0` (MP:582-584): $\dot Z^{dx^l_0(\xi)}=0$, $Z^{dx_0^l(\xi)}=\hat Z^{dx_0^l(\xi)}$ for all $\xi$ (from TP2 / "straightforward calculation").
- `lem:trivialPseudostableParam` (MP:598): a pseudostable parametrization is trivial if $2a_{L+1}+c>1$ and $a_{L+1}+b_{L+1}+r>1$.
- `prop:pseudostable=00003D>stable` (MP:606): pseudostable $\Rightarrow$ stable.
- `prop:r>0FixesFeatures` (MP:612-614): pseudostable and $r>0$: fixes all (pre)features and (pre)feature kernels, and $\Delta W^{L+1}_t\Delta x^L_t(\xi)\xrightarrow{\text{a.s.}}0$. *Proof:* $\theta_l\to0$ so $\|\Delta z_t\|^2/n\to0$ by `eq:Zzt`.
- `lem:r<0Unstable` (MP:619-625): initialization-stable with $r<0$ is not stable.
### 5.20 $r>0\Rightarrow$ kernel regime (MP:627-790)
Definitions $\Sigma^{ml}(\xi,\zeta)\defeq\mathbb EZ^{x^m_0(\xi)}Z^{x_0^m(\zeta)}\times\prod_{k=m+1}^{l}\mathbb E\phi'(Z^{h_0^{k}(\xi)})\phi'(Z^{h_0^k(\zeta)})$ for $1\le m\le l$ and $\Sigma^{0l}(\xi,\zeta)\defeq\xi^\top\zeta\times\prod_{k=1}^l\mathbb E\phi'(Z^{h_0^k(\xi)})\phi'(Z^{h_0^k(\zeta)})$ (MP:654-663; the latter is printed with index $m+1$ and $m$ undefined, see 9a-11). $\vartheta_m=\theta_{W^m/h^m}$; $\ell$ the unique layer with $1=\theta_L/\theta_L=\cdots=\theta_\ell/\theta_L>\theta_{\ell-1}/\theta_L$ (MP:639).
- `lemma:ZdelhmodZhat` (MP:675-717): for $l\ge\ell$: $Z^{\delta h^l_t(\xi)}\equiv-\eta\mathring\chi_{t-1}Z^{dh_0^l(\xi_{t-1})}\sum_{m=\ell-1}^{l-1}\mathring\vartheta_{m+1}\Sigma^{m,l-1}(\xi_{t-1},\xi)\pmod{\hat Z^{W^l_0\bullet}}$. *Proof:* induction on $l$ using $\dot Z$ and `prop:Zdotdx0`.
- `lem:delwdelx0` (MP:718-724): pseudostable, $r>0$, $a_{L+1}+b_{L+1}\le2a_{L+1}+c$, $\mathring\theta_{L+1/f}=1\Rightarrow\mathring\theta'_{Lf}=0$.
- **`thm:kerneldynamics`** (MP:725-765): pseudostable: for any $\xi$ and $t$, $\delta\mathring f_t(\xi)=-\eta\mathring\chi_{t-1}\Sigma(\xi_{t-1},\xi)$, with kernel
$$\Sigma(\zeta,\xi)\defeq\mathring\theta'_{L+1}\Sigma^{LL}(\zeta,\xi)+\mathring\theta'_{Lf}\sum_{m=\ell-1}^{L-1}\mathring\vartheta_{m+1}\Sigma^{mL}(\zeta,\xi).$$
In NTP ($\ell=1$, all of $\mathring\theta'_{L+1},\mathring\theta'_{Lf},\mathring\vartheta_{m+1}$ equal 1), $\Sigma=\sum_{m=0}^L\Sigma^{mL}$ is the NTK (for MLP without biases, MP:736).
- `cor:r>0Nontrivial` (MP:766): pseudostable, $r>0$: nontrivial iff $a_{L+1}+b_{L+1}+r=1$ or $2a_{L+1}+c=1$.
- `cor:r>0Unstable` (MP:773): init-stable, $r>0$, and ($a_{L+1}+b_{L+1}+r<1$ or $2a_{L+1}+c<1$) $\Rightarrow$ not stable.
- `cor:nngplimit` (MP:780-787): $a_{L+1}+b_{L+1}+r>1$ and $2a_{L+1}+c=1$: $\mathring f_t(\xi)\xrightarrow{\text{a.s.}}0$ and $\delta\mathring f_t(\xi)=-\eta\mathring\chi_{t-1}\Sigma^{LL}(\xi_{t-1},\xi)$, "i.e. we have the NNGP limit" (printed as "$\mathring f_t(\xi)\asto0$" in the statement; for $a_{L+1}+b_{L+1}>1/2$, $\mathring f_0=0$ but $\mathring f_t\ne0$ for $t\ge1$ in general, see 9a-12).
### 5.21 $r=0\Rightarrow$ feature learning (MP:792-1115) -- the sign/derivative computations
Setup (MP:802-838): $Z^l_t\defeq Z^{h^l_t(\xi_0)}$, $\hat Z^l_t\defeq\hat Z^{W^lx^{l-1}_t(\xi_0)}$, $\tilde Z^l_0\defeq Z^{dx^l_0}$ (centered Gaussian independent of $\hat Z^l_0=Z^l_0$);
$$\gamma^l(\eta)\defeq\mathbb E\phi(Z_0^l)\phi(Z_1^l),\ \gamma^l_{11}\defeq\mathbb E\phi'(Z_0^l)\phi'(Z_1^l),\ \gamma^l_{02}\defeq\mathbb E\phi(Z_0^l)\phi''(Z_1^l),\ \gamma^l_{20}\defeq\mathbb E\phi''(Z_0^l)\phi(Z_1^l),\ \lambda^l(\eta)\defeq\mathbb E\phi(Z^l_1)^2,$$
$(\hat Z^l_1,\hat Z^l_0)$ jointly Gaussian with covariance $\Gamma^l(\eta)=\begin{pmatrix}\lambda^l(\eta)&\gamma^l(\eta)\\\gamma^l(\eta)&\lambda^l(0)\end{pmatrix}$ (`eq:Gammal`). WLOG $\mathring\chi_0=1$, $\xi_0\neq0$; $r=0$ so for some $\ell$: $\theta_L=\cdots=\theta_\ell=1>\theta_{\ell-1}\ge\cdots\ge\theta_1$.
- `lem:Z1decomp` (MP:824-843): $Z^{\ell-1}_0=Z^{\ell-1}_1,\ldots,Z^1_0=Z^1_1$ and $Z^l_1=\hat Z^l_1+\eta\beta^l\tilde Z_0^l\phi'(Z^l_0)$ for $l\in[\ell,L]$, $\beta^l=\beta^l(\eta)\defeq-\gamma^{l-1}(\eta)+\beta^{l-1}(\eta)\gamma^{l-1}_{11}(\eta)$, $\beta^{\ell-1}\defeq0$; $\beta^l(0)<0$ for $l\ge\ell$.
- Constants (MP:848-850): $\kappa^l_1\defeq\mathbb E[(\phi^2)''(Z^l_0)]$, $\kappa^l_2\defeq\mathbb E[(\phi^2)''(Z^l_0)\phi'(Z_0^l)^2]$, $\kappa^l_3\defeq\mathbb E[\phi(Z_0^l)\phi''(Z_0^l)\phi'(Z_0^l)^2]$.
- `lem:dLambdaGammaRec` (MP:852-890): $\partial_\eta\lambda^l(0)=\tfrac12\kappa^l_1\partial_\eta\lambda^{l-1}(0)$; $\partial_\eta\gamma^l(0)=\tfrac12\gamma^l_{02}\partial_\eta\lambda^{l-1}(0)+\gamma^l_{11}\partial_\eta\gamma^{l-1}(0)$.
- `lem:dExpect` (MP:891-905): for twice continuously differentiable $f$ and $Z\sim\mathcal N(0,\Sigma)$ both depending on $\eta$: $\partial_\eta\mathbb Ef(Z)=\mathbb E\partial_\eta f(Z)+\tfrac12\langle\mathbb E\nabla^2f(z),\partial_\eta\Sigma\rangle$.
- `thm:dLambdaGamma0=00003D0` (MP:907-916): $\partial_\eta\gamma^l(0)=\partial_\eta\lambda^l(0)=0$ for all $l\in[L]$.
- `thm:d2LambdaGammaRec` (MP:918-945): $\partial^2_\eta\lambda^l(0)=\partial^2_\eta\gamma^l(0)=0$ for $l<\ell$; for $l\ge\ell$: $\partial^2_\eta\lambda^l(0)=C\kappa^l_2+\tfrac12\kappa^l_1\partial^2_\eta\lambda^{l-1}(0)$, $\partial^2_\eta\gamma^l(0)=C\kappa^l_3+\tfrac12\gamma^l_{02}(0)\partial^2_\eta\lambda^{l-1}(0)+\gamma^l_{11}(0)\partial^2_\eta\gamma^{l-1}(0)$, with $C=2(\beta^l(0))^2\mathbb E(\tilde Z^l_0)^2>0$.
- `thm:d2gamma11` (MP:947-957): with $\dot\kappa^l_3\defeq\mathbb E[\phi'''(Z_0^l)\phi'(Z_0^l)^3]$, $\gamma^l_{13}\defeq\mathbb E\phi'(Z_0^l)\phi'''(Z_0^l)$, $\gamma^l_{22}\defeq\mathbb E\phi''(Z_0^l)^2$: for $l\ge\ell$, $\partial^2_\eta\gamma^l_{11}(0)=C\dot\kappa^l_3+\tfrac12\gamma^l_{13}\partial_\eta^2\lambda^{l-1}(0)+\gamma^l_{22}\partial^2_\eta\gamma^{l-1}(0)$.
- `thm:prefeaturekernelmoves` (MP:963-969): for $l\ge\ell$, $\partial^2_\eta\mathbb E(Z^l_1)^2|_{\eta=0}=2C+\gamma^l_{11}(0)\partial^2_\eta\lambda^{l-1}(0)$.
- **`prop:geluprop`** (MP:978-988): for $\phi=\sigma$-gelu and any centered Gaussian $Z$ with nonzero variance,
$$\mathbb E(\phi^2)''(Z),\ \mathbb E(\phi^2)''(Z)\phi'(Z)^2,\ \mathbb E\phi(Z)\phi''(Z)\phi'(Z)^2,\ \mathbb E\phi(Z)\phi''(Z),\ \mathbb E\phi''(Z)^2>0\ \text{and they converge to }0\text{ as }\sigma\to0;$$
$$\mathbb E\phi'''(Z)\phi'(Z)^3,\ \mathbb E\phi'(Z)\phi'''(Z)<0\ \text{and they converge to }-\infty\text{ as }\sigma\to0.$$
Consequence stated (MP:990): $\kappa_1^l,\kappa_2^l,\kappa_3^l,\gamma^l_{02}(0),\gamma^l_{22}>0$ and $\to0$; $\dot\kappa_3^l,\gamma^l_{13}<0$, $\to-\infty$. (**See 9a-3: three of the "$\to0$" claims are false.**) Paper says "easy to verify" (no proof).
- **`prop:tanhprop`** (MP:1038-1051): for $\phi=\tanh$ and any centered Gaussian with nonzero variance: $\mathbb E(\phi^2)''(Z),\ \mathbb E(\phi^2)''(Z)\phi'(Z)^2,\ \mathbb E\phi''(Z)^2>0$ and $\mathbb E\phi(Z)\phi''(Z)\phi'(Z)^2,\ \mathbb E\phi(Z)\phi''(Z),\ \mathbb E\phi'''(Z)\phi'(Z)^3,\ \mathbb E\phi'(Z)\phi'''(Z)<0$. Consequently $\kappa_1^l,\kappa^l_2,\gamma^l_{22}>0$; $\kappa^l_3,\gamma^l_{02}(0),\dot\kappa^l_3,\gamma_{13}^l<0$.
- `thm:geluD2GammaLambda>0` (MP:992-1002): $r=0$, $\phi=\sigma$-gelu: for $l\ge\ell$, $\partial^2_\eta\gamma^l(0),\partial^2_\eta\lambda^l(0)>0$ "and they converge to 0 as $\sigma\to0$".
- `thm:geluFunctionMoves` (MP:1003-1033): $r=0$ pseudostable, $a_{L+1}+b_{L+1}+r=1$ or $2a_{L+1}+c=1$, $\phi=\sigma$-gelu small $\sigma$: $\partial_\eta^3\mathring f_1(\xi_0)\neq0$. Proof: $\mathring f_1(\xi_0)=\mathring\theta'_{L+1}\mathbb EZ^{\delta W^{L+1}_1}Z^{x_1^L(\xi_0)}+\mathring\theta'_{Lf}\mathbb EZ^{\widehat W^{L+1}_0}Z^{\delta x_1^L(\xi_0)}$, with $\mathbb EZ^{\delta W^{L+1}_1}Z^{x^L_1(\xi_0)}=-\eta\,\mathbb EZ^{x^L_0}Z^{x^L_1(\xi_0)}$ and (Stein) $\mathbb EZ^{\widehat W_0^{L+1}}Z^{x_1^L(\xi_0)}=-\eta\,\mathbb E\phi'(Z^{h_1^L(\xi_0)})\phi'(Z^{h_0^L})\,\mathbb EZ^{x_0^{L-1}}Z^{x_1^{L-1}(\xi_0)}$; hence (as printed)
$$\partial^3_\eta\mathring f_1(\xi_0)=-\Big(\mathring\theta'_{L+1}\partial^2_\eta\gamma^L(0)+\mathring\theta'_{Lf}\partial^2_\eta(\gamma^L_{11}\gamma^{L-1})(0)\Big)$$
(see 9a-4 for a factor 3); gelu: $\partial^2_\eta\gamma^L(0)$ small positive, $\partial^2_\eta(\gamma_{11}^L\gamma^{L-1})(0)$ large negative for small $\sigma$, so never zero.
- `thm:tanhD2GammaLambda` (MP:1053-1062): $r=0$, $\phi=\tanh$: for $l\ge\ell$, $\partial^2_\eta\gamma^l(0)<0$, $\partial^2_\eta\lambda^l(0)>0$. `thm:tanhfunctionmoves` (MP:1063-1076): same conclusion $\partial^3_\eta\mathring f_1(\xi_0)\neq0$ since both $\partial^2_\eta\gamma^L(0)$ and $\partial^2_\eta(\gamma^L_{11}\gamma^{L-1})(0)$ are negative.
- `prop:r=00003D0Nontrivial` (MP:1079): $\phi$ tanh or small-$\sigma$ gelu; pseudostable $r=0$ is nontrivial iff $a_{L+1}+b_{L+1}=1$ or $2a_{L+1}+c=1$.
- **`cor:r=0LearnsFeatures`** (MP:1086-1104): nontrivial pseudostable $r=0$ (tanh or small-$\sigma$ gelu): (1) not in kernel regime; (2)-(9) feature learning, feature learning in layer $L$, feature kernels evolution, ... prefeature kernel evolution in layer $L$; (10) the layer-propagation statement. *Proof:* $\partial^3_\eta\mathring f_1\neq0$ contradicts the linearity in $\eta$ of kernel GD; $\partial^2_\eta\lambda^l(0)>0$ gives feature-kernel evolution in layers $\ell..L$ for some $\eta>0$, hence $Z^{x^L_1}-Z^{x^L_0}\ne0$ (feature learning) and prefeature versions; `thm:prefeaturekernelmoves` gives prefeature kernel evolution.
- `cor:r=00003D0Unstable` (MP:1105-1115): init-stable, $r=0$, and ($a_{L+1}+b_{L+1}<1$ or $2a_{L+1}+c<1$) $\Rightarrow$ not stable (three cases: only $a+b<1$; only $2a+c<1$; both).
### 5.22 Geometry-of-parametrizations results (App. G, TP4:2499-2559)
- `defn` (TP4:2515-2518): body **uniformly updated** if for some routine, $t\ge1$, $\xi$: $\Delta W^l_tx^l_t(\xi)=\Theta(n^{-r})$ for all $l$ simultaneously.
- `prop:uniformupdate` (TP4:2520): in a stable abc-parametrization the body is uniformly updated iff $r_l=r$ for all $l\in[L]$.
- `thm:NTPvertex` (TP4:2524-2530): in NTP the body is uniformly updated and $W^{L+1}$ is both initialized and updated maximally; $f_0$ converges in distribution (finite-dimensional marginals) to a GP with nonzero kernel; NTP is the unique (mod `stmt:SGDsymmetry`) stable abc-parametrization with both properties.
- `thm:uniformparam` (see Section 4).
- Geometry remarks (TP4:2502-2559): stable polyhedron (quotient by `stmt:SGDsymmetry`) is unbounded ($a_l\leftarrow a_l+\theta$, $b_l\leftarrow b_l-\theta$, $\theta\ge0$ keeps stability, decreasing layer $l$'s LR); nontrivial parametrizations lie on two facets (Thm 3.4); NTP and μP are vertices at the intersection of the two facets joined by an edge (UP$_r$); for $L=1$ only 3 degrees of freedom ($a_1,a_2,b_2$ with $c=0,b_1=-a_1$).
### 5.23 `thm:kerneltrivializes` (Kernel Regime Limit Trivializes Transfer Learning) [MP:214-237; proof outline MP:1176-1183]
$f$ an $L$-hidden-layer MLP in a stable kernel-regime parametrization; $A$ (pretraining) and $B$ (finetuning) training routines. Train $f$ on $A$ for $T$ steps, discard $W^{L+1}$, extend the body to an $M$-hidden-layer MLP $g$ ($M\ge L$) with new weights parametrized/initialized by any stable abc-parametrization extending that of $f$; train $g$ on $B$ for $t$ steps to get $g_{T;t}$. Then (1) finetuning the whole network and (2) training only $W^{L+1},\ldots,W^M$: $g_{T;t}(\xi)-g_{0;t}(\xi)\xrightarrow{\text{a.s.}}0$ for every $\xi$, $T,t\ge0$.
*Proof idea:* pretraining changes $f$ only through $\Delta W^l$($l\le L$) interacting with $W_0^{L+1}$ and $x^L$ interacting with $\Delta W^{L+1}$; re-initializing $W^{L+1}$ kills both; the pretrained $\Delta W^l$ perturb $x^M$ by $\Theta(1/\sqrt n)$ coordinatewise but uncorrelated with the new last layer, so subleading. "straightforward calculations".
### 5.24 Proof of Thms 6.1/6.3/6.4 [MP:1160-1171]
Master Theorem on finite $\mathcal X_k\subset\mathbb R^d$ plus a dense chain $\mathcal X_1\subseteq\cdots$; local Lipschitzness of the program in $\xi$ and almost surely bounded operator norms of $W^L$ give continuity of $\mathring f_t$ in $\xi$ and extension to all of $\mathbb R^d$.
### 5.25 Convergence-rate statement in comparison section [TP4:2425-2438]
Not a theorem; recorded: prior deep mean-field works initialize $W_{\alpha\beta}\leftarrow F(u_\alpha,v_\beta)/n$ (LLN only); with $\mathcal N(0,1)/n$ one has $(Wx)_\alpha\to0$ so "preactivations every layer will vanish ... function gets stuck at initialization".

## 6. Derivation logic / heuristics (in the paper's order)

1. **Motivating shallow examples** (TP4:476-603). $f=Vx$, $x=\phi(h)$, $h=U\xi$, $V=n^{-a_v}v$, $U=n^{-a_u}u$. One SGD step: $\Delta h_1(\xi)=-n^{-2a_u}\chi_0\xi_0\xi\,dx_0\odot\phi'(h_0)$ (`eq:Deltah`), $\Delta f_1(\xi)=V_0\Delta x_1(\xi)+\Delta V_1x_1(\xi)=V_0\Delta x_1(\xi)-n^{-2a_v}x_0^\top x_1(\xi)$ (`eq:deltaf`). NTP: $dx_0=V_0=\Theta(n^{-1/2})$, so $\Delta x_1=\Theta(n^{-1/2})$, feature kernel frozen. MFP/μP-form ($a_u=-1/2$): $dx_0=\Theta(1/n)$ and $n^{-2a_u}=n$, $\Delta x_1=\Theta(1)$. Feature kernel $F_t=x_t(\xi)^\top x_t(\zeta)/n$ expanded in $x_0,\Delta x_t$ (TP4:576). Linear transfer learning is trivial iff the feature kernel is fixed.
2. **SP** (TP4:821-898). 2-hidden-layer linear MLP, only $W$ trained, LR $n^{-c}$: $\bar h_1=\bar h-n^{-c}\chi\,V^\top h^\top h$, $f_1=f-n^{-c}\chi\,VV^\top h^\top h=f-\Theta(n^{1-c})$ since $h^\top h=\Theta(n)$, $VV^\top=\Theta(1)$, $\chi=\Theta(1)$. So $c\ge1$. With $c=1$: $r=1/2>0$, kernel regime, $f_1-f\to-\chi\|\xi\|^2$ (linear kernel).
3. **Divide the logits by $\sqrt n$** (TP4:906-944): $f=\tfrac1{\sqrt n}v\bar h$, i.e. $a_{L+1}=1/2,c=0$ on top of SP. Then $f_0$ has variance $\Theta(1/n)$ and $\chi$ stays $\Theta(1)$ if $y\neq0$; $\bar h_1=\bar h-n^{-c-1/2}\chi v^\top h^\top h=\bar h-\Theta(n^{-c+1/2})v^\top$ so with $c=0$, $\bar h$ and $f$ both change by $\Theta(1)$. Kernel-regime check: with tanh, $\bar h_1-\bar h=\Theta(1)$ and linear in $\eta$ is impossible because tanh is bounded, so no kernel limit. Contrast with SP and LR $1/\sqrt n$: in the first step weights receive the same updates up to $\chi$, but "this update makes $x^L_1$ correlated with $W^{L+1}_1$, so that $W_1^{L+1}x_1^L$ scales like $\Theta(n^{1-a_{L+1}-b_{L+1}})$ due to LLN" (TP4:944), whereas at init CLT gives $\Theta(n^{1/2-a_{L+1}-b_{L+1}})$.
4. **First-layer parametrization** (TP4:946-955): training $U$ with $\xi^\top\xi,\chi=\Theta(1)$ changes $h$ by $\Theta(n^{-c})dh$ with $dh=W^\top\frac1{\sqrt n}v^\top$ of size $\Theta(1/n)$, so negligible; hence $a_1=-1/2,b_1=1/2$ (scales $U$'s gradient by $n$).
5. **What μP is maximal in** (TP4:970-1013): $\delta W=-n^{-c}n^{-2a}dh\,x^\top$; next forward pass contributes $\delta W\bar x=-n^{1-c-2a}(x^\top\bar x/n)dh$; $x^\top\bar x/n\to R\neq0$ (LLN); $dh$ has the size of last-layer weights $\Theta(n^{-(a_{L+1}+b_{L+1})}+n^{-(2a_{L+1}+c)})$; thus $\delta W\bar x=\Theta(n^{-r_l})$ with $r_l=(n^{-(a_{L+1}+b_{L+1})}+n^{-(2a_{L+1}+c)})n^{1-c-2a}$ exponent (and $+\mathbb I(l=1)$ for $l=1$ because of the finite input dimension). Prop 5.3/5.5 and Thm 5.6 formalize.
6. **Intuitions for the limit** (TP4:1015-1402): 1-hidden-layer by LLN only ($Z$-recursion, Thm 6.1); 2-hidden-layer decoupled (CLT for $W_0x$, Thm 6.3: Gaussianity of $Z^{Wx_t}$ "depend[s] crucially on the fact that we use $\widetilde W$ instead of $W^\top$"); 2-hidden-layer normal SGD (extra $\dot Z$ from correlation of $W$ with $W^\top$; warm-up $\phi=\mathrm{id}$: $x=h+aW^\top z$, $a=-\chi_0\xi_0\xi_1$, $(WW^\top z)_\alpha=z_\alpha\sum_\beta W_{\alpha\beta}^2+\sum_\beta\sum_{\gamma\ne\alpha}W_{\alpha\beta}W_{\gamma\beta}z_\gamma\to z_\alpha+\mathcal N(0,\lim\|z\|^2/n)$, giving `eq:ZW2x1`: $Z^{Wx}=Z^{Wh}+a(\hat Z^{WW^\top z}+Z^z)$, $\hat Z^{WW^\top z}=\mathcal N(0,\mathbb E(Z^z)^2)$; general $\phi$ by Taylor expansion `eq:ZWx`: $Z^{Wx}=\hat Z^{Wx}+cZ^z$, $c=a\,\mathbb E\phi'(Z^{h_1})\phi'(Z^{h_0})$).
7. **Summary of intuitions** (TP4:1384-1402): LLN (inner products of correlated vectors $\to\mathbb EZ^zZ^{z'}$); CLT (if the program never uses $W^\top$ for an $n\times n$ Gaussian $W$, $Wz$ is iid Gaussian with $Z^{Wz}\stackrel d=\mathcal N(0,\mathbb E(Z^z)^2)$ for $W_{\alpha\beta}\sim\mathcal N(0,1/n)$); $(W,W^\top)$ correlation (extra $\dot Z^{Wz}$, "purely a linear combination of $Z^{z'}$ for previously defined vectors $z'$ such that $z$ depends on $W^\top z'$").
8. **What happens in other feature-learning parametrizations** (TP4:1380-1382): "any $W^l$ that is not maximally updated ... will be effectively fixed (to its initialized value) in the infinite-width limit".
9. **Computational considerations** (Section 8, TP4:1581-1610): no closed form for expectations with general $\phi$ (e.g. $\mathbb E(Z_1+b\phi(Z_2))\phi(Z_3+cZ_1\phi'(Z_2))$); polynomial $\phi$ gives integrand degree $\Omega(2^t)$ and super-exponential Isserlis cost; $n\times n$ matrices cost $\Omega(t^2)$ space/time plus $\dot Z$ terms with $\Omega(t)$ components. Ordering by cost: 1-hidden linear, $L$-hidden linear ($L\ge2$), polynomial nonlinear MLP, non-polynomial nonlinear MLP.
10. **Comparison to deep mean-field** (App. E, TP4:2425-2438): see 5.25.

## 7. Empirical claims

- **Max learning rate vs width** (intro figure, TP4:321-343). ReLU MLP, 2 hidden layers, square loss, CIFAR-10; accuracy vs learning rate per width; "max learning rate for SP scales like $1/\text{width}$ but is constant in μP". No widths/seeds/LR grid in the TeX (image `maxlr_verify.pdf`). (Note: ReLU is outside A1.)
- **Toy verification `fig:toyTP`** (TP4:1618-1634): analytically computed μP limits (depth 1, depth-2 decoupled, depth 2) with quadratic $\phi(x)=x^2$ or linear $\phi(x)=x$; training set random $\xi_t\in\{\pm1\},y_t\in\{\pm1\}$; compared to finite-width μP at widths 1024 and 4096; 100 seeds per width; only a few steps (exponential cost). Claim: limit agrees with finite width; "quadratic network converges slower to the limit with width ... the tail of $Z^{x_t}$ is fatter".
- **Omniglot, first-order MAML** (TP4:1636-1732; App. D.1 TP4:1980-2189). 1-shot 5-way; task batch size 32; adaptation step size $\epsilon=0.4$; gradient clipping at norm $\ge0.5$; meta-test: 20 adaptation steps. Models: μP limit of a 1-hidden-layer *linear* MLP, finite-width versions, GP and NTK limits of the same, and of a 1-hidden-layer relu MLP (kernel MAML Algorithm `alg:kernelMAML`). Sweep per model: $\sigma_u\in\{0.5,1,2,4,8\}$, $\sigma_v\in\{2^{-5},\ldots,2^{-1}\}$, $\eta\in\{0.025,0.05,0.1,0.2,0.4\}$, $\alpha\in\{0.25,0.5,1,2,4\}$; each combination 100 epochs $\times$ 100 batches $\times$ 32 tasks, 3 seeds, validation accuracy averaged over last 10 epochs; test accuracy from a 15-seed rerun (outliers $\ge$1 std from mean excluded). For GP/NTK also $\sigma_b$ tuned; grid $\sigma_u,\sigma_v,\sigma_b\in\{0.25,0.5,1,2,4\}$, $\eta\in\{0.05,0.1,0.2,0.4,0.8\}$, 5 epochs (first epoch almost always best), 3 seeds.
  **Table `tab:omniglottest`** (TP4:1694-1709), meta-test accuracy %: columns relu-GP, relu-NTK, then identity activation with $\log_2$width $=1,3,5,7,9,11,13$, $\mu$P, GP/NTK (identity). Values: 47.60±.02, 47.82±.04; 55.34±1.24, 64.54±0.70, 66.21±.15, 66.31±.16, 66.43±.23, 66.36±.22, 66.41±.18; μP 66.42±.19; GP/NTK(linear) 41.68±.09.
  **Table `tab:MAMLhparam`** (TP4:2146-2168) best HPs. Columns $\log_2$width/limit | $\sigma_u$ | $\sigma_v$ | $\sigma_b$ | $\eta$ | $\alpha$ | Val Acc % | Test Acc %:
  1 | 0.5 | 0.5 | - | 0.05 | 2 | 46.72±4.30 | 55.34±1.24;
  3 | 0.5 | 0.25 | - | 0.1 | 1 | 65.30±.27 | 64.54±.70;
  5 | 1 | 0.125 | - | 0.4 | 0.5 | 68.74±.18 | 66.21±.15;
  7 | 1 | 0.125 | - | 0.1 | 1 | 69.03±.04 | 66.31±.16;
  9 | 1 | 0.03125 | - | 0.1 | 1 | 69.32±.07 | 66.43±.23;
  11 | 1 | 0.03125 | - | 0.1 | 1 | 69.27±.11 | 66.36±.22;
  13 | 1 | 0.03125 | - | 0.1 | 1 | 69.27±.14 | 66.41±.18;
  μP | 1 | 0.03125 | - | 0.1 | 1 | 69.26±.13 | 66.42±.19;
  NTK | 0.25 | 1 | 1 | 0.05 | 1 | 47.47±.13 | 47.82±.04;
  GP | 1 | 0.25 | 1 | 0.05 | 1 | 38.92±.15 | 47.60±.02.
  Claims: μP limit $\gg$ kernel limits; "benefit of feature learning dominates the benefit of having nonlinearities"; finite μP approaches the limit from below with width.
- **Word2Vec** (TP4:1734-1829; App. D.2 TP4:2191-2248, NTK limit 2404-2423). CBOW with negative sampling, sigmoid loss; hidden size $n$, identity activation; $p=1/21\approx4.76\%$; data `text8` (vocab 71,291, min count 5) and `fil9` (142,276, min count 10); analogy evaluation `eqn:wordanalogy`. μP limit trained in coefficient space (diagonal init, hidden size $2|\mathcal V|$), $\sigma_u=\sigma_v=1$, $\eta=0.05$, weight decay $\gamma=0.001$ (not tuned per width). NTK/GP answer uniformly at random: accuracy $1/(|\mathcal V|-3)$. **Table `tab:w2vresult`** (TP4:1814-1829), accuracy %:
  | dataset | $\log_2$width=6 | 8 | 10 | μP | GP/NTK |
  |---|---|---|---|---|---|
  | text8 | 33.35 | 41.58 | 42.56 | **43.31** | 0.0 |
  | fil9 | 44.39 | 54.24 | 55.69 | **56.45** | 0.0 |
  Claim: finite-width μP approaches the μP limit from below.
- No experiment tests the classification theorem across a grid of $(a,b,c)$ other than the SP-vs-μP max-LR figure.

## 8. Reference code pointers

- TP4 repo: `github.com/edwardjhu/TP4` (TP4:215; abstract TP4:227). No code in the TeX other than pseudocode.
- **Algorithm `alg:fin1LP`** (TP4:2029-2058) SGD of finite-width linear μP 1-hidden-layer net; hyperparameters $n,\sigma_u,\sigma_v,\alpha,\eta,g,\gamma$:
  init $u_{\alpha\beta}\sim\mathcal N(0,\sigma_u^2/n)$, $v_{\alpha\beta}\sim\mathcal N(0,\sigma_v^2/n)$, $b\leftarrow0$; per batch $\Xi\in\mathbb R^{B\times d}$, $Y\in\mathbb R^{B\times d_{\rm o}}$: $H\leftarrow\Xi u^\top+b$; $f(\Xi)\leftarrow Hv^\top$; $\chi\leftarrow\mathcal L'(f(\Xi),Y)$; $du\leftarrow-v^\top\chi^\top\Xi$; $dv\leftarrow-\chi^\top H$; $db\leftarrow-\alpha^2\mathbf 1^\top\chi v$; $G\leftarrow\sqrt{\|du\|_F^2+\|dv\|_F^2+\|db/\alpha\|^2}$; $\rho\leftarrow\min(1,g/G)$; scale $du,dv,db$ by $\rho$; $u\mathrel{+}=\eta du-\eta\gamma u$, $v\mathrel{+}=\eta dv-\eta\gamma v$, $b\mathrel{+}=\eta db-\eta\gamma b$. (Signs: $du,dv,db$ are *negative* gradients.)
- **Algorithm `alg:inf1LP`** (TP4:2059-2088): same with $\mathbf u^\top\leftarrow(\sigma_uI,0)$, $\mathbf v\leftarrow(0,\sigma_vI)$, $\mathbf b\leftarrow0$ and hidden size $d+d_{\rm o}$ (`H` $\in\mathbb R^{B\times(d+d_{\rm o})}$); coefficient representation $(u,v^\top)=\frac1{\sqrt n}(\mu,\nu)(\mathbf u,\mathbf v^\top)$ (TP4:2009-2021).
- **Algorithm `alg:kernelMAML`** (TP4:2096-2131): MAML for a kernel model with kernel $K$ using a stack $Q$ of $(\zeta,q)$ pairs, $f_Q(\xi)=\sum_{(\zeta,q_\zeta)\in Q}q_\zeta K(\zeta,\xi)$; includes gradient clipping $G=\sqrt{\sum_{i,j}\hat\chi_i\hat\chi_jK(\hat\xi_i,\hat\xi_j)}$, $\rho=\min(1,g/G)$.
- First-order MAML loop (TP4:1645-1655): sample task $\mathcal T$; sample $\mathcal D$; adapt $\theta'\leftarrow\theta-\epsilon\nabla_\theta\mathcal L_{\mathcal D}(f_\theta)$; sample $\mathcal D'$; update $\theta\leftarrow\theta-\eta\nabla_{\theta'}\mathcal L_{\mathcal D'}(f_{\theta'})$ (gradient at the adapted parameters = first order).
- Word2Vec loss (TP4:1759-1764) and analogy rule (TP4:1774-1777): see 9a-6. Word2Vec update (TP4:2203-2216, `eq:W2Vloss-simplified`, `eq:W2Vbackward`): $\Delta\Phi^j=\frac1{|J|}\Delta\Phi^J=\frac\eta{|J|}\partial\mathcal L/\partial\Phi^J$ giving $\frac\eta{|J|}\Phi^{\hat\tau}(1-\sigma(\Phi^{J\top}\Phi^{\hat\tau}))$ for $\tau=i$ and $-\frac\eta{|J|}\Phi^{\hat\tau}\sigma(\Phi^{J\top}\Phi^{\hat\tau})$ for $\tau\neq i$.
- A `\begin{comment}` block (TP4:2250-2402) contains an older coefficient-space derivation of the Word2Vec limit; it is commented out and not part of the paper.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **AMBIGUITY `stmt:SGDsymmetry` [TP4:658-666]: free index $l$; with a global $c$ the identity holds only for the all-layer shift, which is how the paper uses it (TP4:500); Lean refutes only the literal single-layer reading [TP4:664].** “$f_t(\xi)$ stays fixed for all $t$ and $\xi$ if we set $a_{l}\gets a_{l}+\theta,\ b_{l}\gets b_{l}-\theta,\ c\gets c-2\theta$.” `TP4Class.single_layer_shift_counterexample` uses width 2, one tanh hidden layer, input 1 and loss $\mathcal L(f,y)=f$. Both runs initialize stored entries as $w^l=n^{-b_l}E^l$ from the same iid standard Gaussian draws and update both matrices at shared rate $n^{-c}$ (base rate 1). Shifting only μP's input layer by $\theta=1$ changes the effective readout rate from $1/2$ to $2$ and the one-step logit with positive probability. TP4:500 shifts both layers. `TP4Class.storedWeightStep_shift` proves that shared shift preserves the stored-weight step's logit for every draw.
2. **VERIFIED, internal contradiction [TP4:1927 vs 1932 and 1935].** App. C: output bias gets $a_{b^{L+1}}=b_{b^{L+1}}=0$ (line 1927), but the general rule says "$b_W$ is always $1/2$" (line 1932) while giving $a_W=0$ for an output bias (line 1935). One of "$b_{b^{L+1}}=0$" and "$b_W$ always $1/2$" is wrong as stated.
3. **VERIFIED numerically (audit tp4-9a-3, arXiv 2011.14522v3); the stated limits in `prop:geluprop` are false [MP:978-990].** The paper claims that for $\sigma$-gelu all five of $\mathbb E(\phi^2)''$, $\mathbb E(\phi^2)''\phi'^2$, $\mathbb E\phi\phi''\phi'^2$, $\mathbb E\phi\phi''$, $\mathbb E\phi''^2$ are positive *and converge to 0* as $\sigma\to0$. Computing these Gaussian expectations numerically (sympy + mpmath quadrature; script in session scratchpad, not stored in repo) for $Z\sim\mathcal N(0,v)$:

   | $\sigma$ | $v$ | $\mathbb E(\phi^2)''$ | $\mathbb E(\phi^2)''\phi'^2$ | $\mathbb E\phi\phi''\phi'^2$ | $\mathbb E\phi\phi''$ | $\mathbb E\phi''^2$ | $\mathbb E\phi'''\phi'^3$ | $\mathbb E\phi'\phi'''$ |
   |---|---|---|---|---|---|---|---|---|
   | 0.5 | 1 | 0.9943 | 0.8097 | 0.0427 | 0.0729 | 0.3088 | -0.2486 | -0.2745 |
   | 0.1 | 1 | 0.99995 | 0.9613 | 0.00963 | 0.01586 | 1.590 | -1.442 | -1.582 |
   | 0.02 | 1 | 0.9999996 | 0.9923 | 0.00194 | 0.00318 | 7.957 | -7.258 | -7.956 |
   | 0.02 | 4 | 0.99999995 | 0.9961 | 0.00097 | 0.00159 | 3.979 | -3.630 | -3.979 |

   All signs agree with the paper. But $\mathbb E(\phi^2)''\to1$ and $\mathbb E(\phi^2)''\phi'^2\to1$ (consistent with relu: $(\phi^2)''=2\cdot\mathbb 1_{x>0}$, $\phi'^2=\mathbb 1_{x>0}$), and $\mathbb E\phi''^2\to+\infty$ like $1/\sigma$ (since $\phi''(x)=e^{-x^2/\sigma^2}/(\sigma\sqrt\pi)$). So $\kappa_1^l,\kappa_2^l\not\to0$ and $\gamma_{22}^l\not\to0$, and the claim "$\partial^2_\eta\lambda^l(0)\to0$" in `thm:geluD2GammaLambda>0` (MP:997) does not follow. The *signs* (which are what the $\partial_\eta^3\mathring f_1\neq0$ argument needs) are right, and $\partial^2_\eta\gamma^l(0)\to0$ still follows from $\kappa_3,\gamma_{02}\to0$, so the conclusion of `thm:geluFunctionMoves` does survive: $\partial^2_\eta\lambda^{l-1}(0)$ tends to a positive constant, so $\tfrac12\gamma_{13}\partial^2_\eta\lambda^{l-1}\to-\infty$ (strengthening negativity), and $\gamma_{22}\partial^2_\eta\gamma^{l-1}=O(1)$ since $\partial^2_\eta\gamma^{l-1}=O(\sigma)$. The proof as written, however, uses the false limits (MP:1026, 1032). `prop:tanhprop` was checked the same way ($v\in\{0.1,1,4,25\}$): all seven sign claims hold.
4. **VERIFIED (harmless) [MP:1019, 1073].** $\partial_\eta^3\big[\eta\,g(\eta)\big]_{\eta=0}=3g''(0)$, so $\partial^3_\eta\mathring f_1(\xi_0)=-3(\cdots)$ rather than $-(\cdots)$ (the expectations printed at MP:1013-1015 are $-\eta\gamma^L(\eta)$ and $-\eta\gamma_{11}^L\gamma^{L-1}$). Does not affect nonvanishing.
5. **VERIFIED sign typo [TP4:1196 and 1221].** Printed: $dx_1=\widetilde Wd\bar h_1-\Delta W_1^\top d\bar h_1=\widetilde Wd\bar h_1-\chi_0x_0\frac{d\bar h_0^\top d\bar h_1}{n}$ and $dx_t=\widetilde Wd\bar h_t-\Delta W^\top d\bar h_t=\ldots-\sum_s\chi_sx_s\frac{d\bar h_s^\top d\bar h_t}n$. By TP4:1133 ($dx_t=(\widetilde W+\Delta W_t^\top)d\bar h_t$) and TP4:1210 ($\Delta W_t=-\frac1n\sum\chi_sd\bar h_sx_s^\top$) the first minus after "$\widetilde Wd\bar h$" should be a plus; the final expressions (and `eq:Zdx1`, TP4:1251) have the correct sign.
6. **VERIFIED internal inconsistency [TP4:1759-1764, 2204-2216].** The Word2Vec loss is printed as $\log(1-\sigma(f^\top\xi^\tau))$ for $\tau=i$ and $\log\sigma(f^\top\xi^\tau)$ for $\tau\neq i$, and the update (`eq:W2Vbackward`) is $\Delta\Phi^j=\frac\eta{|J|}\partial\mathcal L/\partial\Phi^J=+\frac\eta{|J|}\Phi^{\hat\tau}(1-\sigma(\cdot))$ for $\tau=i$ and $-\frac\eta{|J|}\Phi^{\hat\tau}\sigma(\cdot)$ for $\tau\ne i$. Since $\frac{d}{dx}\log\sigma(x)=1-\sigma(x)$ and $\frac d{dx}\log(1-\sigma(x))=-\sigma(x)$, the printed update corresponds to $\log\sigma$ for $\tau=i$ and $\log(1-\sigma)$ for $\tau\ne i$, i.e. the two cases of the printed loss are swapped relative to the update (and the update is gradient *ascent* on the printed $\mathcal L$, so $\mathcal L$ is a log-likelihood, not a loss; the Algorithm boxes use $du\leftarrow-v^\top\chi^\top\Xi$, i.e. negative gradients). With $p=1/21$ meaning $\tau=i$ is the rare positive target (TP4:1756-1757), the update is the standard one.
7. **VERIFIED typo [TP4:1659].** "calculate the accuracy of $\theta'$ on the test set $\mathcal D$"; the test set is $\mathcal D'$ (defined TP4:1651, 1657).
8. **VERIFIED typo [MP:723].** In `lem:delwdelx0`: "$\theta'_{Lf}=n^{-r}\cdot n\theta_{L+1}<0$ since $r>0$" -- a product of positive terms cannot be $<0$; intended "$\to0$" (or "$<1$"). Also in the same chain "$n\theta_{L+1}\le1$ by pseudostability" and the statement $\mathring\theta'_{Lf}=0$ are fine.
9. **VERIFIED typo [MP:357, 361].** `eq:delWl` and `eq:delW1` end with $h^l_{t-1}$ where the left side has $dh^l_{t-1}$ (printed `\frac{1}{n}h_{t-1}^{l}x_{t-1}^{l-1\top}` and `h_{t-1}^{l}\xi_{t-1}^\top`), inconsistent with the middle expression $\theta_fdh^l_{t-1}x^{l-1\top}_{t-1}$.
10. **Minor notation [TP4:1361-1365]:** in `thm:SGD2LP` $Z^{d\bar h_t}=\Psi(\hat Z^{Wx_0},\ldots,\hat Z^{Wx_{t-1}},Z^{V_0})$ uses $Z^{V_0}$; elsewhere the initial vector is $Z^{nV_0}$ (TP4:1037, 1262).
11. **Minor [MP:661].** $\Sigma^{0l}$ is printed with factors from index $m+1$ ($m$ undefined); intended $m=0$ i.e. product over $k=1..l$.
12. **VERIFIED [MP:781].** `cor:nngplimit` states "$\mathring f_t(\xi)\xrightarrow{\text{a.s.}}0$ and $\delta\mathring f_t(\xi)=-\eta\mathring\chi_{t-1}\Sigma^{LL}(\xi_{t-1},\xi)$". With $\Sigma^{LL}\neq0$ the second statement gives $\mathring f_t\neq0$ for $t\ge1$ in general, so the first presumably means $\mathring f_0=0$ (the initial GP vanishing) only. The paper's own $\delta\mathring f_t=-\eta\mathring\chi_{t-1}\Sigma^{LL}$ with $\Sigma^{LL}(\xi,\xi)>0$ forces $\mathring f_t\ne0$ for $t\ge1$ unless $\mathring\chi=0$, contradicting "$\mathring f_t\to0$".
13. **VERIFIED typo [MP:884-886].** In `lem:dLambdaGammaRec` the matrix $\partial_\eta\Gamma^{l-1}$ has lower-left entry printed $\partial_\eta\gamma^l(\eta)$; should be $\partial_\eta\gamma^{l-1}(\eta)$.
14. **AMBIGUITY (proof by "similarly"; audit tp4-9a-14) [TP4:685-768 (Thms 3.3-3.8) vs MP:295-296, 305, 408].** The main theorems (stability 3.3, nontriviality 3.4, classification) are proved only under the extra assumptions $a_{L+1}+b_{L+1}\le2a_{L+1}+c$ and $a_{L+1}+b_{L+1}>1/2$ with "can be dealt with similarly" for the other cases, $d=1$, batch size 1, and finitely many inputs; unconditional theorem statements are not accompanied by these hypotheses in the main text (Thm 3.3-3.8 carry only `assm:nonlin`).
15. **DIFFERING CONVENTION, not an error: "SP" $c$.** Intro text TP4:296 gives SP $c=0$ ("we shall see that $c$ is too small"); Table 1 column is "SP (w/ LR $1/n$)" with $c=1$ (the minimal stable $c$, as the caption says). Not an error, but the two SP entries differ.
16. **Ambiguous range in UP$_r$ statement [TP4:2536].** "$b_l=1/2-r$" has no stated range; maximal initialization requires $b_{L+1}=1/2-r$ too (since $a_{L+1}+b_{L+1}+r=1$ with $a_{L+1}=1/2$), so the range must be $l\in[L+1]$. Consistent with $r=1/2$ giving NTP $b_l=0$ for all $l$ including $L+1$.
17. **Omitted “modulo” [TP4:1012, `thm:MUPvertex`].** “$\mu$P is the unique stable abc-parametrization with this property.” In `TP4Class.muP_literal_counterexample`, shifting μP by 1 changes $c$ from $0$ to $-2$. Both tuples satisfy all stability and maximality exponent tests at every positive depth. TP4 attributes identical dynamics to the shared shift [TP4:500,658–666]. `TP4Class.muP_characterization` gives exponent uniqueness modulo that shift, the convention at [TP4:967,2503] stated explicitly for NTP and UP [TP4:2524–2537].
18. **SP Table 1 at $L=1$ [TP4:646,649].** The SP column prints “$\nicefrac 1 2$” for $r$ and “1” for $a_{L+1}+b_{L+1}+r$. `TP4Class.standard_one_layer_table` uses the table's $a=(0,0)$, $b=(0,1/2)$, $c=1$ and the input-layer indicator in `def:rMain` to give $3/2$ and $2$, respectively. The stability inequalities and readout update equality still hold.
19. **Facet count [TP4:2510].** “the nontrivial parametrizations reside in two facets of the stable polyhedron.” At the exponent level there are $L+1$ facets in this union, one update facet and $L$ distinct initialization facets (`TP4Class.update_facet_span`, `TP4Class.init_facet_span`, `TP4Class.nontrivial_facets`). `TP4Class.two_layer_init_boundary_counterexample` exhibits three tight pseudostable points at $L=2$ via `TP4Class.quotient_chart`. Their pairwise midpoints are interior, so no proper face can contain two. The tightness test is the paper's nontriviality criterion for stable tanh MLPs [MP:84–87]. Two facets suffice at $L=1$ or on the uniform-body slice (`TP4Class.uniform_slice`).
20. **OMISSION, Setup 7.2 [TP4:1456-1459]: initial vectors independent of the matrices.** “For each initial $W\in\mathcal{W}$, we sample iid $W_{\alpha\beta}\sim\mathcal N(0,\sigma_{W}^{2}/n)$ ..., independent of other $W' \in \mathcal {W}$; 2) ... we sample the initial set of vectors $\mathcal{V}$ like $\{h_{\alpha}:h\in\mathcal{V}\}\sim Z^{\mathcal{V}}$ iid for each $\alpha\in[n]$.” Nothing makes $\mathcal V$ independent of $\mathcal W$, which ZHat's independence from $\{\hat Z^v:v\in\mathcal V\}$ [TP4:1497] presumes. `Programs.NoRank.Initial.master_initial_dependent_witness`: $v=W\mathbf 1/\sqrt n$ has iid $\mathcal N(0,1)$ rows, yet $\frac1n\sum_\beta(W^\top v/\sqrt n)_\beta=\frac1n\sum_\alpha v_\alpha^2\to1$ in probability while Def 7.3 gives 0. Lean draws the vectors independently of the matrices.

### 9b. Discrepancies between this paper and our files

Compared against `docs/research/mup_tp4.md` (no `tests/references.py` entry records TP4's rules; `references.py` only records TP5's Table 3, Complete(d)P, u-μP, Muon).

1. **Per-layer shift of $c$ [mup_tp4.md:41-42].** Our note: "(a_l, b_l) → (a_l + θ, b_l − θ) together with a per-layer LR exponent c_l → c_l − 2θ". The paper has a single global $c$ (TP4:664) -- see 9a-1; our per-layer form is the correct one and is a *correction* to, not a transcription of, the paper.
2. **Theorem numbers [mup_tp4.md:47-58, 55].** "Thm 3.3 / 3.4 / 3.6 / 3.8, Cor 3.10, Prop 5.3, 5.5, Thm 5.6, Assumption 3.1, Thm D.1" all match my count of the TeX counter (Sections 5.1-5.11 above).
3. **Nontriviality qualifier [mup_tp4.md:54].** "Feature learning ⇔ feature-kernel evolution ⇔ r = 0 (Thm 3.6). Kernel regime ⇔ r > 0 (Thm 3.8)" omits the hypothesis "nontrivial stable" (TP4:731, 746) and the hypothesis `assm:nonlin` (tanh / small-$\sigma$ gelu). For trivial stable parametrizations with $r>0$ the "kernel regime" has kernel $\Sigma\equiv0$ (technically a kernel regime) and with $r=0$ feature learning can happen while the function is fixed (TP4:708 footnote).
4. **ReLU/assumption scope [mup_tp4.md:99-100, 140].** Note says "classification theorems need tanh or smooth-ReLU (σ-gelu) (Assumption 3.1)... Limit derivation only needs pseudo-Lipschitz φ with polynomially bounded weak 2nd derivative." Paper: for the limit, `assm:phismooth` is "$\phi'$ pseudo-Lipschitz and **not a.e. zero**" (MP:299-301) -- the "not a.e. zero" part is omitted in the note; "weak 2nd derivative polynomially bounded" is the main-text paraphrase (TP4:430).
5. **Output bias exponents [mup_tp4.md:79 vs 84, 88].** Note line 79: "output bias: init Θ(1), LR Θ(1) (a = b = 0)". Note line 84: "b_W = 1/2 always". Both are copied from TP4:1927 and 1932 which themselves conflict (9a-2).
6. **Readout in μP [mup_tp4.md:55-56].** Note glosses Cor 3.10 as "why μP zero-init of the readout is harmless / common". The paper says only $\lim f_0(\xi)=0$ almost surely (readout variance $\Theta(n^{-2})$ in the multiplier-free form, so $f_0=\Theta(n^{-1/2})$), not literal zero-initialization; zero initialization is a TP5 recommendation (see tp5.md).
7. **Multiplier-free μP table [mup_tp4.md:72-81].** Derived by us from Table 1 via `stmt:SGDsymmetry` (per layer), not printed in TP4. I re-derived: $W^1$: $\theta=+\frac12$ gives $a_1=0,b_1=0,c_1=-1$ (std 1, LR $\eta n$); hidden unchanged; $W^{L+1}$: $\theta=-\frac12$ gives $a=0,b=1,c=+1$ (var $n^{-2}$, LR $\eta/n$). All match the note and TP5 Table 3 (`tests/references.py:20-25`).
8. **"Batch size generalized straightforwardly (footnote 16)" [mup_tp4.md:96].** Paper states this in a footnote attached to the "training routine" paragraph (TP4:717); the number 16 could not be checked against the compiled PDF.
9. **"SP LR Θ(1) ⇒ logits grow like Θ(n); LR 1/√n ⇒ Θ(√n)" [mup_tp4.md:126].** Matches $f_1=f-\Theta(n^{1-c})$ (TP4:868) for $c=0$ and $c=1/2$ -- but the paper's computation updates only the middle matrix $W$ with $a_1=a_2=a_3=0$; the general claim is Theorem 4.1.
10. **"dh has the size of the last-layer weights" [mup_tp4.md:69].** Paper marks this as heuristic ("One can heuristically see", TP4:979); note states it as a fact.
11. **Max-LR experiment widths [mup_tp4.md:126].** The note says "widths 512..8192" for the CIFAR-10 max-LR experiment; the TP4 TeX gives no widths (the figure `maxlr_verify.pdf` is an image; text at TP4:338).
12. **Starred constants in Lean [MP:20–22, 32–46, 384–409].** `StarUpper`/`StarLower` take the constant as a nondecreasing (resp. positive nonincreasing) function of the width-n initial logits summed over a finite panel, i.e. locally bounded in $f_0(\mathcal X)$. In TP4's `defn:stability` 𝒳 is the whole input space, so the starred constant may depend on the whole initial function; an envelope such as $\sup_{\|\xi\|\le1}|f_0^{(n)}(\xi)|$ is not dominated by a panel sum. Necessity (`stable_iff`) is proved only for finite-panel, locally bounded envelopes. Widths are drawn independently, a coupling the paper leaves implicit.
13. **Movement and fixing [MP:80–103, 114–141].** Thm 3.6 and Cor 3.9 use the starred `Moves`; the per-layer equivalences of `thm:main` use `UniformMoves`, a width-uniform lower bound along each width history. Almost-sure fixing and the almost-sure triviality converse at $a_{L+1}+b_{L+1}=1/2$ remain open; Lean proves the in-probability versions.
