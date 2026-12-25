# On fast hyperparameter transfer across width and training horizon
arXiv 2612.01449v1 · Garrett G. Wen, Alberto Bietti, Nikhil Ghosh, Theodor Misiakiewicz, Denny Wu · source: references/papers/fast_transfer/main_arxiv.tex (+ the `\input` files; TeX gitignored)

Anchor convention: line numbers in `references/papers/fast_transfer/`: `[main:N]` main_arxiv.tex, `[intro:N]` intro.tex, `[bg:N]` background.tex, `[tp:N]` second_order_tensor_program_clt.tex, `[slr:N]` sketched_lr_main.tex, `[app:N]` appendix_additional_details.tex, `[prf:N]` TPproof.tex, `[sgd:N]` 03_A6_replace_SGD_subsection.tex.

## 1. Scope and setting

- Two separate settings. (A) Fixed horizon $T$, width $n\to\infty$: a CLT for Tensor Programs, applied to $\mu$P MLPs with polynomial activation and loss under full-batch GD [tp:123-141]. (B) $n,T$ diverging: width-$n$ sketched linear regression (frozen Gaussian sketch, only $\theta\in\mathbb R^n$ trained) under population GD or online SGD [slr:19-52].
- No statement covers networks at a diverging horizon [tp:188], nor Adam, Adam $\epsilon$, Muon, weight-decay or momentum scaling, or depth, heads, experts.
- "Fast transfer" is a compute comparison: grid search at width $n$ plus one run at width $m$ beats every direct grid search with probability $\to1$ [bg:27-38]; "with rate separation" also needs a polynomially faster excess-loss rate [bg:38-44]. A width-$k$ run costs $kT$ [bg:21], $kBT$ for SGD [slr:398].

## 2. Notation and definitions

- $a_n=|\phi_n^\star-\phi_\infty^\star|$ (loss gap), $b_n=|\eta_n^\star-\eta_\infty^\star|$ (HP gap) [bg:14].
- MLP: $F_n=n^{-1}VH_{L-1}$, $H_1=\sigma(d^{-1/2}W_1X)$, $H_i=\sigma(n^{-1/2}W_iH_{i-1})$; $d,m,L,T$ fixed [tp:126-134]; $q$ outputs in the appendix [app:44].
- $\NETSOR^{\top+}$ program: MatMul, Nonlin$^+$, Moment [tp:20-26]. *Split* program: all MatMuls precede all scalars [tp:58-62].
- Linear model: $\lambda_j=j^{-\alpha}$, $b_j^2=j^{-\beta}$, $\alpha,\beta>1$, $\rho=(\beta-1)/\alpha$, $s=1-1/\alpha$ [slr:33]; $c(v)=\Gamma(v)/(\alpha2^v)$ [slr:79].

## 3. Assumptions

- CLT: nonlinearities $C^{3K}$ ($K$ = number of G-vars) with polynomially growing derivatives; initial scalars independent of the initialization with $\sqrt n(c_n-\mathring c)\Rightarrow\mathcal N(0,\Sigma_c)$ [tp:72-73]; program is split [tp:82].
- MLP theorem: polynomial $\sigma$ and loss, full-batch GD, constant $\eta$, one width $n$ for all hidden layers [tp:123-134, prf:1816-1830]. Positive variance needs (i) $\lim n^{-1}H^{0\top}_{L-1}H^0_{L-1}\succ0$, (ii) $\sigma_V^2>0$, (iii) $\nabla_F\ell(0,y)\ne0$ [tp:143].
- MLP rates: unique interior minimizer, $\mathcal L_\infty''>0$, $s(\eta_\infty^\star)>0$ [tp:156].
- Tanh or GeLU under training: only sketched, "not in full" [prf:2001, tp:118].

## 4. Rules / parameterization tables

### 4a. $\mu$P MLP, GD (stated as a reformulation of Yang-Hu / Yang-Littwin [prf:1890-1892])

| Role | Init variance | Forward multiplier | LR ($\theta\leftarrow\theta-\text{lr}\,\nabla\ell$) | Source |
|---|---|---|---|---|
| input $W_1$ ($d$ fixed) | $\sigma_{W_1}^2$, $n^0$ | $d^{-1/2}$ | $\eta n$ | cited [tp:133, prf:1839, prf:1845, prf:1876-1877] |
| hidden $W_i$ | $\sigma_{W_i}^2$, $n^0$ | $n^{-1/2}$ | $\eta n$ | cited [tp:133, prf:1846, prf:1877] |
| output $V$ | $\sigma_V^2$, $n^0$ | $n^{-1}$ | $\eta n$ | cited [tp:128, prf:1840, prf:1848, prf:1876] |

- Base $\eta$ is width-independent, the same for every tensor and step [app:52, prf:1880]. No rule in $T$: $T$ is held fixed.
- Momentum, weight decay: no scaling rule; only the claim that the same fluctuation rates hold for HPs entering polynomially [tp:164].

### 4b. Sketched linear regression

Sketch $(W_n)_{ij}\sim\mathcal N(0,1/n)$, frozen; $\theta_0=0$; $f=\langle W_nx,\theta\rangle$ [slr:21]. The learning rate carries **no width factor** in any row; SGD averages the gradient over $B$ [slr:50]. All rows are derived (proved) for this model only.

| Regime | Optimal LR / schedule | Exponents (LR) | Conditions | Anchor |
|---|---|---|---|---|
| population GD | $\eta_{\infty,T}=2-\frac{(\rho+1)\log T+O(1)}{2T}$ | $n^0$; edge distance $\log T/T$ | infinite width, $T\to\infty$; the width-$n$ optimum over $[1,2]$ is covered for $T^2=o(n)$; for $T=\lfloor n^\gamma\rfloor$, $\gamma>1/2$, it sits at $2$ with probability bounded below | [slr:98, slr:112, slr:153] |
| SGD, $\sigma=0$, constant $\eta$ | $\eta\to$ minimizer of $G_{a,r}$ | $n^0T^0B^0$ at fixed $(a,r)$ | $\rho>1$, $BT^{1+s-\rho}\to a$, $BT/n\to r$, $n,T,B\to\infty$ (window $1\ll B\lesssim\min\{T^{\rho-1-s},n/T\}$) | [slr:240-241, slr:264-268, slr:273] |
| SGD, $\sigma=0$, compute-optimal | $\eta_\star$: $\eta\mathcal V'(\eta)=(2\alpha-1)\mathcal V(\eta)$ | independent of budget and $B$; $n\asymp BT\asymp\mathcal F^{1/2}$ | $\beta>2\alpha$, $B=o(\mathcal F^{(\beta-2\alpha)/(2(\beta-\alpha))})$ | [slr:278-283] |
| SGD, label noise, constant $\eta$ | $\eta=xB^{1/(\rho+1)}T^{-\rho/(\rho+1)}$ | $B^{1/(\rho+1)}$, $T^{-\rho/(\rho+1)}$ | $B=o(T^\rho)$ and width window [slr:295]; single-run loss stays random, no fast transfer | [slr:295, slr:303, slr:311, slr:319] |
| SGD, label noise, $B\gg T^\rho$ | $\Theta(1)$ constant | $n^0T^0B^0$ | behaves as population GD | [slr:305] |
| SGD, label noise, decay, easy $\beta>\alpha$ | $\eta_t=2\alpha xB^{\alpha/\beta}T^{\alpha/\beta-1}(1-t/T)^{2\alpha-1}$, $x_0$ limit | peak $B^{\alpha/\beta}T^{\alpha/\beta-1}$ ($\propto B$ at fixed $BT$); schedule shape $2\alpha-1$ | fixed $B$ (growing $B=o(T^{\rho-s})$, $\rho>s$, in the appendix); width window $\eta_{0:T}^{\max(1/\alpha,\rho-s)}=o(n)$ (log at $\rho=1$) | [slr:295, slr:349-357, slr:375, slr:379] |
| SGD, label noise, decay, hard $\beta<\alpha$ | cap $\eta_{\max}$, final decay over $xw_1$ steps | peak $n^0T^0B^0$; $w_1=(T^{\rho+1}/B)^{1/(1+s)}$ | fixed $B$, $\eta_{\max}\mathrm{tr}\,\Sigma\le1/6$, $T=o(n^\alpha)$; minimizer of the expected loss only; tuning $x$ out of scope | [sgd:211, slr:393] |

Compute-optimal horizon for population GD at cost $nT$: $T\asymp n^\alpha$ ($\rho<1$), $T\asymp n^{\alpha/(\beta-\alpha)}$ ($\rho>1$) [slr:203].

### 4c. Rates of the optima

| Setting | Loss gap $a_n$ | HP gap $b_n$ | $\mu b_n^2$ | Systematic (mean) shift | Anchor |
|---|---|---|---|---|---|
| $\mu$P MLP, fixed $T$ | $\asymp_{\mathbb P}n^{-1/2}$, centered Gaussian limit | $O_{\mathbb P}(n^{-1/2})$, limit $-\mathbb G'/\mu$ | $O_{\mathbb P}(n^{-1})$ | no theorem; loss shift "consistent with $n^{-1}$" in a tanh experiment | [tp:158-162, tp:175] |
| same, minimum of even order $p$ | $\asymp r_n=O_{\mathbb P}(n^{-1/2})$ | $O_{\mathbb P}(n^{-1/[2(p-1)]})$ | excess $O_{\mathbb P}(n^{-p/[2(p-1)]})$ | none stated | [app:72-81] |
| linear, fixed $T$ | $\Theta_{\mathbb P}(n^{-1/2})$ | $\Theta_{\mathbb P}(n^{-1/2})$ | $\Theta_{\mathbb P}(n^{-1})$ | centered limit | [app:118-130] |
| linear, $T\to\infty$, $T^2=o(n)$ | $\sigma_{n,T}+n^{-1}B_T$ | only its loss effect, $o_{\mathbb P}(\varepsilon_{n,T})$ | — | loss bias $B_T/n\sim T^{-s}/n$ ($\rho>1$) | [slr:114-130] |

## 5. Theorems, lemmas, propositions, corollaries

- **First-order master theorem** (cited, Yang): averages and scalars converge a.s. [tp:40-46].
- **`thm:scalar-clt`, second-order master theorem** [tp:81-87]: for a split program under `ass:tp-main`, a fixed finite list of scalars obeys $\sqrt n(Y_n-\mathring y)\Rightarrow\mathcal N(0,\Sigma_Y)$; $\Sigma_Y$ may be degenerate [tp:90]. Recursion over the G-vars $\Sigma^{(\kappa)}=A_\kappa\Sigma^{(\kappa-1)}A_\kappa^\top+B_\kappa\Lambda_\kappa B_\kappa^\top$ [prf:1698-1703].
- **`cor:smooth-functional`**: delta method for $C^1$ functions of the state [prf:1804-1810].
- **`prop:eta-poly`**: the whole GD trajectory is a polynomial in $\eta$ with coefficients from an $\eta$-free split program [prf:1925-1946].
- **`thm:polynomial-mlp-clt-main`** [tp:136-144]: $\sqrt n(\mathcal L_n-\mathcal L_\infty)\Rightarrow\mathbb G(\eta)$, uniformly with derivatives on compacts; under (i)-(iii) $\mathrm{Var}\,\mathbb G(\eta)>0$ except at $\le2D$ points.
- **`cor:mlp-rates`** [tp:155-163]: row 1 of 4c; and for independent widths $n\le n'$, $\mathbb P\{\mathcal L_{n'}^\star<\mathcal L_n^\star\}\to1/2$. **`thm:polynomial-mlp-rates-main`**: row 2 [app:71-82].
- **`thm:fixed-horizon-transfer`** (linear; $b$ on $\ge2$ eigenspaces): row 3 [app:115-131].
- **`thm:slr-population-edge`** [slr:95-101]: also $L_{\infty,T}\asymp T^{-\rho}$, curvature $\asymp T^{1-\rho}$.
- **`thm:growing-fast-transfer-main`** [slr:111-131]: row 4; $\sigma_{n,T}\asymp n^{-1/2}\{T^{-\rho},\,T^{-1}\sqrt{\log T},\,T^{-(\rho+1)/2}\}$ for $\rho<1,=1,>1$. One-sided bias dominates when $T^{\rho+1-2s}\gg n$ [slr:149]. For $T=\lfloor n^\gamma\rfloor$, $\gamma>1/2$, $\eta_{n,T}=2$ with probability bounded below [slr:153].
- **`prop:prescribed-informal`** ($0<\gamma<1/2$) [slr:163-169]: joint scaling $T_k\asymp k^\gamma$ is rate-separated fast iff $\rho_-(\gamma)<\rho<1/\gamma+s$ (formulas [app:175-186]); common horizon if $\max\{1/\gamma-2+3s,\,4+s-1/\gamma\}<\rho<1/\gamma+s$ (sufficient only).
- **`thm:compute-main`** [slr:205-211]: at compute optimality, fast iff $\beta\ge3\alpha$.
- **`thm:sgd-three-errors`** ($\sigma=0$, $\rho>1$, $T=o(n^\alpha)$, $B\to\infty$): $L=\frac12\{c(\rho)(\eta T)^{-\rho}+c(s)\|w^\star\|^2(\eta T)^{-s}/n+c(1+s)\mathcal V(\eta)(\eta T)^{-(1+s)}/B\}\{1+o_{\mathbb P}(1)\}$, $\mathcal V=\sum_j\frac{b_j^2}{\lambda_j}\frac{\eta}{2-\eta\lambda_j}$ [slr:241-248]; bounded $B$ leaves $\Theta(1)$ relative randomness [slr:273].
- **`cor:sgd-interior`** (noiseless curve collapse) [slr:263-269]; **`cor:sgd-compute-optimal`** [slr:282-285].
- **`thm:sgd-constant-curve`** / **`thm:sgd-obstruction-main`** [slr:307-320].
- **`thm:sgd-easy`** [slr:353-359]: $(BT)^{(\beta-1)/\beta}L\to\Psi(x)=\frac12c(\rho)x^{-\rho}+\sigma^2\alpha(\alpha-1)c(s)x^{1/\alpha}$, $x_0=\{\rho c(\rho)/(2\sigma^2(\alpha-1)c(s))\}^{\alpha/\beta}$; schedule optimal (with constant) among bounded deterministic ones.
- **`thm:sgd-proportional-main`** [slr:400-406]: normalized peak transfers fast under joint scaling; under common horizon need not ($\alpha=2,\beta=3$ counterexample).

## 6. Derivation logic / heuristics

- CLT: reveal G-vars in order; Gaussian conditioning; the finite-rank projection, invisible at first order, contributes at $n^{-1/2}$; induction on a finite closed set of averages [tp:96-113].
- Split restriction: the $o(1)$ replacement of scalars inside MatMul inputs by limits is invalid at order $n^{-1/2}$ [tp:118]; polynomials let scalars factor out [tp:93].
- Rates: an $\epsilon$ random perturbation of a nondegenerate minimum moves minimizer and value by $O(\epsilon)$ [tp:182].
- Schedule: equalize each step's label-noise contribution under gradient flow [slr:337-345].

## 7. Empirical claims

- 3-layer tanh $\mu$P MLP, $T=4$, widths 64-8192, 128 seeds, validation loss: $a_n,b_n$ decay as $n^{-1/2}$; $\mathbb P$(width 8192 beats 128) $=0.55$ [tp:175, app:372].
- Chinchilla: data exponent $\approx1/3$ and $\alpha\approx1$ would give $\eta_{\rm peak}\propto T^{-1/3}$; the paper calls this heuristic [slr:388].
- All other figures are simulations of the linear model [app:374-376].

## 8. Reference code pointers

None given in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

- SUSPECTED (overclaim): the abstract's "sharp $n^{-1/2}$ fluctuation of the loss and optimal HPs" [main:116] and "$\mu b_n^2\asymp n^{-1}$" [tp:182, tp:184] exceed `cor:mlp-rates`, which gives only $b_n=O_{\mathbb P}(n^{-1/2})$ [tp:162]; a matching lower bound needs $\mathrm{Var}\,\mathbb G'(\eta_\infty^\star)>0$, neither assumed nor proved for the MLP.
- VERIFIED (arithmetic): [tp:191] says that for $\rho>1$ the bias dominates and the wider model has lower loss, omitting $T^{\rho+1-2s}\gg n$ [slr:149]; bias/fluctuation is $T^{(\rho+1-2s)/2}n^{-1/2}$, so inside the proved window $T^2=o(n)$ it needs $\rho>1+2s$.
- SUSPECTED (asserted, not proved): [intro:48] states an uncentered $n^{-1}$ term as fact. No theorem in the TeX gives an $O(n^{-1})$ shift of $\mathbb E\,\eta_n^\star$ or $\mathbb E\,\mathcal L_n^\star$ for the MLP; the support is citations and one tanh experiment on the loss [tp:175, tp:184].
- Typos: [intro:85] "behaviors that differs"; [slr:345] "which mirror".

### 9b. Discrepancies between this paper and our files

- None. `docs/papers/shallow_horizons.md:82` quotes Sakai-Imaizumi calling fixed-$T$ rates "conjectured by Wen et al. 2026" for their shallow-network model (built on an earlier version [intro:109]); [app:115-131] is the sketched-regression theorem.
- Engine comparison (`FAST_TRANSFER`, `tests/test_mlp_width.py::test_fast_transfer_mup_mlp`): rendered at the paper's multipliers ($n^{-1/2}$ hidden, $n^{-1}$ output), the engine's GD rules are unit init and lr $\propto n$ on every layer [prf:1839-1877]: agreement. The engine derives exponents only: the $n^{-1/2}$ gap of the optimum is outside it, and it has no linear-sketch horizon rule to compare with [slr:303, slr:98].

## Literal TeX excerpts

Each line below is one line of the TeX, verbatim up to runs of whitespace collapsed to one space; the trailing `% [..]` is its anchor. Checkable against `references/papers/fast_transfer/` when present.

### main_arxiv.tex

```tex
We first prove a second-order Tensor Program master theorem for general neural computations at a fixed training horizon $T$. For fully connected polynomial networks trained by gradient descent in the Maximal Update Parameterization ($\mu$P), this yields a sharp $n^{-1/2}$ fluctuation of the loss and optimal HPs. % [main:116]
```

### intro.tex

```tex
\paragraph{Fixed horizons cannot explain the benefit of $\mu$-transfer.} It is tempting to conclude that learning-rate transfer is fast, but we argue that the fixed-$T$ asymptotic regime is the wrong one for this question. First, the rates above are generic: they hold whenever a nondegenerate infinite-width limit exists, and therefore cannot distinguish HPs that transfer well from those that do not. Second, and more importantly, the $n^{-1/2}$ correction to the tuned loss is \emph{centered}, so of two independently initialized networks, the smaller one has lower tuned loss with probability tending to $1/2$ (Figure~\ref{fig:teaser}(a)). This contradicts the monotone improvement with scale that makes transfer worthwhile (assumed in \cite{ghosh2025understanding}) and exhibited by neural scaling laws \cite{kaplan2020scaling,hoffmann2022training}. Averaging over many seeds does reveal a monotone gain, but it stems from an uncentered term of order $n^{-1}$ (cf.~the perturbative expansions in \cite{dyer2020asymptotics,roberts2022principles}), much faster than empirical scaling exponents, and the number of seeds must be chosen in an $n$-dependent way which complicates the compute budget. Moreover, in practice the number of training tokens is at least comparable to the width of the largest models. This fluctuation-dominated regime is therefore rarely observed, as it is far from compute-optimal recipes which grow the amount of training data with model size~\cite{hoffmann2022training,bjorck2024scaling}. % [intro:48]
```

### background.tex

```tex
a_n:=|\phi_n^\star-\phi_\infty^\star|,\qquad b_n:=|\eta_n^\star-\eta_\infty^\star| . % [bg:14]
```

### second_order_tensor_program_clt.tex

```tex
\item Every nonlinearity of $\Pi_n$, in \emph{Nonlin}, \emph{Nonlin$^+$}, or \emph{Moment} commands, is $C^{3K}$ in all of its arguments, and all its derivatives of order at most $3K$ have polynomial growth. % [tp:72]
\item The vector $c_n$ of initial scalars is independent of the initial matrices and vectors and satisfies a joint central limit theorem, $\sqrt n\,(c_n-\mathring c)\Rightarrow\cN(0,\Sigma_c)$. % [tp:73]
Let $\Pi_n$ be a split $\NETSOR^{\top+}$ program that satisfies Assumption~\ref{ass:tp-main}, and let $Y_n$ be a fixed finite list of its scalars, with first-order limits $\mathring y$. Then % [tp:82]
\sqrt n\,(Y_n-\mathring y)\Rightarrow\cN(0,\Sigma_Y), % [tp:84]
Now we consider the special case of an MLP with $L-1$ hidden layers of width $n$ and polynomial activation $\sigma$, % [tp:123]
H_1^t=\sigma(d^{-1/2}W_1^tX),\qquad % [tp:126]
H_i^t=\sigma(n^{-1/2}W_i^tH_{i-1}^t),\qquad % [tp:127]
F_n^t=n^{-1}V^t H_{L-1}^t, % [tp:128]
where $2\le i\le L-1$ and $\sigma$ acts entrywise. Thus $H_i^t\in\R^{n\times m}$ contains the outputs of layer $i$ on the $m$ training inputs, and $F_n^t\in\R^{1\times m}$ contains their predictions. The weights are initialized independently with centered Gaussian entries of fixed variances $\sigma_{W_i}^2$ and $\sigma_V^2$. % [tp:130]
$\theta^{t+1}=\theta^t-\eta n\nabla_\theta\ell(F_n^t,y)$ % [tp:133]
for each weight matrix $\theta$ (Appendix~\ref{app:mlp}). We define $\cL_n(\eta):=\ell(F_n^T(\eta),y)$ as the training loss after $T$ steps with learning rate $\eta$, and write $\cL_\infty(\eta)$ for its infinite-width limit. Thus $\phi_n=\cL_n$ in Section~\ref{sec:background}. Below, $d,m,L,T$ remain fixed as $n\to\infty$. % [tp:134]
\cL_n(\eta)=\sum_{k=0}^D\eta^k\cL_n^{(k)}, \qquad \sqrt n(\cL_n-\cL_\infty) \Rightarrow \mathbb G(\eta)=\sum_{k\le D}\eta^k\mathbb G_k, % [tp:139]
Suppose $\cL_\infty$ has a unique minimizer $\eta_\infty^\star\in\operatorname{int}\mathcal E$ with $\mu=\cL_\infty''(\eta_\infty^\star)>0$ and $s(\eta_\infty^\star)>0$. Then % [tp:156]
\sqrt n\,(\cL_n^\star-\cL_\infty^\star)\Rightarrow\cN\bigl(0,s^2(\eta_\infty^\star)\bigr), % [tp:158]
\qquad % [tp:159]
\sqrt n\,(\eta_n^\star-\eta_\infty^\star)\Rightarrow-\frac{\mathbb G'(\eta_\infty^\star)}{\mu}. % [tp:160]
In particular $a_n\asymp_{\mathbb P}n^{-1/2}$ and $b_n=O_{\mathbb P}(n^{-1/2})$, so $\mu b_n^2=O_{\mathbb P}(n^{-1})=o_{\mathbb P}(a_n)$. Moreover, if $\cL_n^\star$ and $\cL_{n'}^\star$ come from independent initializations at widths $n\le n'$, then $\mathbb P\{\cL_{n'}^\star<\cL_n^\star\}\to\frac12$ as $n\to\infty$. % [tp:162]
The proof of Corollary~\ref{cor:mlp-rates} uses only that the loss is a polynomial in the HP with coefficients that satisfy a joint CLT. Under the same assumptions on the limiting loss curve, the rates therefore extend to other HPs that enter the training dynamics polynomially, such as momentum or weight decay. Under a local tightness condition, Appendix~\ref{app:mlp} extends Corollary~\ref{cor:mlp-rates} to degenerate minima of any finite order (Theorem~\ref{thm:polynomial-mlp-rates-main}). While the corollary requires polynomial nonlinearities, Figure~\ref{fig:tp} illustrates that the rate predictions remain accurate on a three-layer µP network with tanh activation. % [tp:164]
\caption{\small Fixed-horizon fluctuations of a 3-layer $\mu$P MLP (tanh, $T=4$ GD steps, validation loss; widths $64$ to $8192$). \textbf{(a)} Mean $\pm2$ s.d.\ over $128$ initializations, and five single runs at $n=256$; the dotted line marks $\eta_\infty^\star$. \textbf{(b)} The rescaled optimal loss matches the standard normal density (dashed) at every width. A width-$8192$ network has lower optimal loss than an independent width-$128$ network with probability $0.55$. \textbf{(c)} The loss gap $a_n$ and the HP gap $b_n$ decay as $n^{-1/2}$ (fitted exponents in parentheses). The systematic (one-sided) part $\E\cL_n^\star-\cL_\infty^\star$ ($\pm2$ s.e.)\ is consistent with $n^{-1}$ and lies well below $a_n$.} % [tp:175]
More importantly, the premise stated in the introduction that larger models perform better breaks down in the fixed-$T$ asymptotics. In this regime, the leading finite-width correction is a centered Gaussian fluctuation of order $n^{-1/2}$: increasing width reduces variance, but does not systematically improve performance. In Figure~\ref{fig:tp}, for instance, a network of width $8192$ outperforms an independent one of width $128$ with probability only $0.55$, close to the limit $1/2$ given by Corollary~\ref{cor:mlp-rates}. This violates the loss monotonicity in scale assumed by \cite{ghosh2025understanding} and observed in the scaling-law literature \cite{kaplan2020scaling,hoffmann2022training}. A systematic (one-sided) improvement appears only at the next order, approximately $n^{-1}$ in Figure~\ref{fig:tp}(c), consistent with the variance-limited $1/n$ correction to the initialization-averaged loss in \cite{bahri2024explaining}; this decay is much faster than the power laws in model size observed empirically. Averaging over initializations suppresses the leading fluctuation and exposes systematic finite-width corrections, but resolving the $n^{-1}$ effect requires a number of seeds that grows at least linearly with $n$, which multiplies the cost of every run in the compute accounting of Section~\ref{sec:background}. Furthermore, the resulting gain is of the same order as the ``transfer cost'' $\mu b_n^2\asymp n^{-1}$. Hence the condition $\mu b_n^2=o(a_n)$ is satisfied only because $a_n$ is dominated by the zero-mean fluctuation, rather than by a genuine systematic benefit from scale. % [tp:184]
```

### TPproof.tex

```tex
(W_i^0)_{jk}\sim\cN(0,\sigma_{W_i}^2),\qquad % [prf:1839]
(V^0)_{\alpha j}\sim\cN(0,\sigma_V^2), % [prf:1840]
G_1^t&=d^{-1/2}W_1^tX, &H_1^t&=\sigma(G_1^t),\label{eq:forward1}\\ % [prf:1845]
G_i^t&=n^{-1/2}W_i^tH_{i-1}^t, % [prf:1846]
F_n^t&=n^{-1}V^tH_{L-1}^t\in\R^{q\times m}.\label{eq:output} % [prf:1848]
\eta_{V,n}=\eta n,\qquad % [prf:1876]
\eta_{W_i,n}=\eta n, % [prf:1877]
where the constant $\eta$ does not depend on the width. Therefore the gradient descent iterates are exactly % [prf:1880]
V^{t+1}&=V^t-\eta U^t(H_{L-1}^t)^\T,\label{eq:updateV}\\ % [prf:1882]
W_1^{t+1}&=W_1^t-\frac{\eta}{\sqrt d}B_1^tX^\T,\label{eq:updateW1}\\ % [prf:1883]
W_i^{t+1}&=W_i^t-\frac{\eta}{\sqrt n} % [prf:1884]
B_i^t(H_{i-1}^t)^\T, % [prf:1885]
\qquad 2\le i\le L-1.\label{eq:updateW} % [prf:1886]
```

### appendix_additional_details.tex

```tex
The weights are initialized independently with centered Gaussian entries of fixed variances $\sigma_{W_i}^2$ and $\sigma_V^2$. GD uses the $\mu$P updates with the same learning rate $\eta$ at every step, % [app:52]
\theta^{t+1}=\theta^t-\eta n\,\nabla_\theta\ell(F_n^t,y),\qquad\theta\in\{V,W_1,\ldots,W_{L-1}\}. % [app:54]
Since Theorem~\ref{thm:polynomial-mlp-clt-main} gives $r_n=O_{\mathbb P}(n^{-1/2})$, the HP gap $b_n$ is $O_{\mathbb P}(n^{-1/[2(p-1)]})$ and both differences in~\eqref{eq:main-population-excess-rate} are $O_{\mathbb P}(n^{-p/[2(p-1)]})$. For a nondegenerate quadratic minimum ($p=2$), these % [app:81]
|L_{n,T}(\eta_{n,T})-L_{\infty,T}(\eta_{\infty,T})|=\Theta_{\mathbb P}(n^{-1/2}),\qquad|\eta_{n,T}-\eta_{\infty,T}|=\Theta_{\mathbb P}(n^{-1/2}), % [app:125]
```

### sketched_lr_main.tex

```tex
f_n(x;\theta)=\langle W_nx,\theta\rangle,\qquad\theta\in\R^n,\qquad(W_n)_{ij}\stackrel{\mathrm{i.i.d.}}{\sim}\cN(0,1/n), % [slr:21]
In an eigenbasis of $\Sigma$, the eigenvalues and the coordinates $b_j=\sqrt{\lambda_j}\,w_j^\star$ satisfy $\lambda_j=j^{-\alpha}$ and $b_j^2=j^{-\beta}$, with $\alpha,\beta>1$. We set $\rho:=\frac{\beta-1}{\alpha}$ and $s:=1-\frac1\alpha\in(0,1)$. % [slr:33]
\theta_{t+1}=\theta_t-\frac{\eta_t}{B}\sum_{i=1}^B\bigl(f_n(x_{t,i};\theta_t)-y_{t,i}\bigr)\,W_nx_{t,i},\qquad\theta_0=0, % [slr:50]
\eta_{\infty,T}=2-\frac{(\rho+1)\log T+O(1)}{2T},\qquad % [slr:98]
Let Assumption~\ref{assump:source-capacity} hold, $T=T_n\to\infty$, and $T^2/n\to0$. Then $\mathbb P\{\eta_{n,T}\in(1,2)\}\to1$, $Z_{n,T}/\sigma_{n,T}\Rightarrow\cN(0,1)$, and % [slr:112]
\begin{cases} % [slr:115]
T^{-\rho},&0<\rho<1,\\ % [slr:116]
T^{-1}\sqrt{\log T},&\rho=1,\\ % [slr:117]
T^{-(\rho+1)/2},&\rho>1, % [slr:118]
\label{eq:quadratic-correction-asymptotic-main} % [slr:121]
The cross term is linear in $A_n-\Sigma$ to leading order and contributes the fluctuation $Z_{n,T}$, and the leading expectation of the quadratic term contributes the bias $n^{-1}B_T(\eta_{\infty,T})$. As training proceeds, GD reduces the infinite-width residual $(I-\eta\Sigma)^Tb$, and hence the cross term. Sketching errors along directions with small eigenvalues decay more slowly, so the quadratic term eventually dominates. For $\rho>1$, by~\eqref{eq:growing-loss-scale-main} and~\eqref{eq:quadratic-correction-asymptotic-main}, this transition occurs when $T^{\rho+1-2s}\gg n$. In this regime, the larger model achieves a lower loss with probability tending to one: unlike at a fixed horizon, \textit{joint growth of width and horizon yields a monotone gain from scale}. The optimally tuned loss then follows $L_{n,T}(\eta_{n,T})\approx c_0T^{-\rho}+c_1n^{-1}T^{-s}$, consistent with the scaling law of~\cite{paquette2024phases}, and the fluctuation across sketches enters only at lower order. % [slr:149]
\item Under joint width--horizon scaling, transfer is fast with rate separation (Definition~\ref{def:fast-transfer}) if and only if $\rho$ lies in the nonempty range $\rho_-(\gamma)<\rho<1/\gamma+s$, where $\rho_-(\gamma)$ is defined in Proposition~\ref{prop:native-horizon-transfer-main}. % [slr:166]
\item Under common horizon scaling, transfer is fast with rate separation whenever $\rho$ lies in the nonempty range $\max\{1/\gamma-2+3s,\,4+s-1/\gamma\}<\rho<1/\gamma+s$ (Theorem~\ref{thm:fast-transfer-common}). % [slr:167]
\item If $\beta\ge3\alpha$, transfer is fast: with the learning rate selected at a width $n=o(m)$, the width-$m$ loss attains $\mathcal L_1(\mathcal F)$ to leading order under joint width--horizon or common horizon scaling. % [slr:208]
L^{\rm SGD}_{n,T}(\eta)=\frac12\Bigl\{\underbrace{c(\rho)(\eta T)^{-\rho}}_{\text{infinite-width loss}}+\underbrace{\frac{c(s)\|w^\star\|^2}n(\eta T)^{-s}}_{\text{finite-width bias}}+\underbrace{\frac{c(1+s)\mathcal V(\eta)}B(\eta T)^{-(1+s)}}_{\text{minibatch sampling}}\Bigr\}\{1+o_{\mathbb P}(1)\}, % [slr:243]
Let Assumption~\ref{assump:source-capacity} hold with $\sigma=0$, and let $n,T,B\to\infty$ with $BT^{1+s-\rho}\to a\in[0,\infty)$ and $BT/n\to r\in[0,\infty)$, under which the minibatch term in~\eqref{eq:sgd-three-terms} remains of leading order. Then SGD does not reduce to population GD, and in probability, % [slr:264]
2BT^{1+s}L^{\rm SGD}_{n,T}(\eta)\to G_{a,r}(\eta):=ac(\rho)\eta^{-\rho}+rc(s)\|w^\star\|^2\eta^{-s}+c(1+s)\mathcal V(\eta)\eta^{-(1+s)}, % [slr:266]
\mathcal F,B\to\infty,\qquad B=o\bigl(\mathcal F^{(\beta-2\alpha)/\{2(\beta-\alpha)\}}\bigr), % [slr:278]
\begin{corollary}[Compute-optimal scaling]\label{cor:sgd-compute-optimal} % [slr:282]
Let Assumption~\ref{assump:source-capacity} hold with $\sigma=0$ and $\beta>2\alpha$, let $B$ satisfy~\eqref{eq:sgd-batch-range}, and let $\mathcal E$ contain the unique solution $\eta_\star\in(0,2)$ of $\eta\mathcal V'(\eta)=(2\alpha-1)\mathcal V(\eta)$. For compute-optimal $(n,T)$, every minimizer of the single-run loss over $\mathcal E$ converges to $\eta_\star$ in probability. % [slr:283]
\textstyle\eta_{0:T} = \sum_{t=0}^{T-1}\eta_t\to\infty,\qquad \eta_{0:T}^{\max(1/\alpha,\,\rho-s)}\,(\log \eta_{0:T})^{\mathbf 1\{\rho=1\}}=o(n). % [slr:295]
\bar L^{\rm SGD}_{n,T}(\eta)=\frac{c(\rho)}{2}(\eta T)^{-\rho}+\frac{\sigma^2\tr\Sigma}{4B}\,\eta+o_{\mathbb P}\Bigl((\eta T)^{-\rho}+\frac\eta B\Bigr). % [slr:299]
\eta_t(x):=xB^{1/(\rho+1)}T^{-\rho/(\rho+1)},\qquad0\le t<T. % [slr:303]
(BT)^{\rho/(\rho+1)}L^{\rm SGD}_{n,T}(\eta(x))&\Rightarrow\tfrac12c(\rho)x^{-\rho}+\tfrac12\sigma^2\|Y_x\|^2,\label{eq:sgd-constant-limit} % [slr:311]
\eta_t(x):=2\alpha xB^{\alpha/\beta}T^{\alpha/\beta-1}\Bigl(1-\frac tT\Bigr)^{2\alpha-1},\qquad0\le t<T, % [slr:349]
so $\eta_{0:T}(x)=x(BT)^{\alpha/\beta}[1+O(T^{-1})]$. For this schedule, the gradient-flow approximation~\eqref{eq:sgd-response} has the same leading order as the discrete updates, and the minibatch noise enters only at lower order. % [slr:351]
(BT)^{(\beta-1)/\beta}L^{\rm SGD}_{n,T}(\eta(x))\to\Psi(x):=\tfrac12c(\rho)x^{-\rho}+\sigma^2\alpha(\alpha-1)c(s)\,x^{1/\alpha}. % [slr:356]
Unlike a constant learning rate, the decaying schedule makes the rescaled loss of a single run concentrate even at finite batch size (Figure~\ref{fig:sgd-noise}(b,c)). Heuristically, since every step contributes equally, the surviving label noise is spread over directions with $\lambda_j\gtrsim1/\eta_{0:T}$ rather than concentrated on leading modes; as the number $\asymp\eta_{0:T}^{1/\alpha}$ of these directions grows, the fluctuations average out. The schedule also improves the loss exponent from $\rho/(\rho+1)$ (Theorem~\ref{thm:sgd-constant-curve}) to $(\beta-1)/\beta$, the classical minimax rate for $BT$ noisy samples~\cite{caponnetto2007optimal}. Furthermore, the optimal peak $B^{\alpha/\beta}T^{\alpha/\beta-1}$ is proportional to $B$ at a fixed sample budget $BT$, recovering the \textit{linear scaling rule}~\cite{goyal2017accurate}. % [slr:379]
\eta_{\mathrm{peak}}\asymp T^{-(\beta-\alpha)/\beta},\qquad L^\star(D)\asymp D^{-(\beta-1)/\beta}. % [slr:386]
```

### 03_A6_replace_SGD_subsection.tex

```tex
\eta_t(x):=\eta_{\max}\,g\Bigl(\frac{T-t}{xw_1}\Bigr),\qquad w_1:=\Bigl(\frac{T^{\rho+1}}B\Bigr)^{1/(1+s)}. % [sgd:211]
```
