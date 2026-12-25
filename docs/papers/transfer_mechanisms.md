# Understanding the Mechanisms of Fast Hyperparameter Transfer
arXiv 2512.22768v1 · Nikhil Ghosh, Denny Wu, Alberto Bietti · source: references/papers/transfer_mechanisms/main.tex (+ abstract, intro, useful_transfer, experiment, conclusion, appendix `.tex` via `\input`; TeX gitignored)

Anchor convention: line numbers in `references/papers/transfer_mechanisms/`: `[intro:N]` intro.tex, `[use:N]` useful_transfer.tex, `[exp:N]` experiment.tex, `[app:N]` appendix.tex. `[fig:name]` is text read from a figure file, not TeX.

## 1. Scope and setting

- A framework for HP transfer along one scaling dimension $n$ [intro:57]; all experiments scale width only [intro:63]. Training procedure (architecture, optimizer, data) held fixed; only $n$, HPs and scaling exponents vary [intro:65].
- The paper covers the "optimization hyperparameters" of abcd-parameterizations [intro:62] but recalls only abc (SGD) [app:43-48] and never prints a $\mu$P table: experiments say init and lr are "set according to $\mu$P" [use:155, app:656].
- No rule or experiment for depth, batch, duration, heads, weight decay or Adam $\epsilon$.
- Proved: transfer definitions, $b_n$ vs $a_n$, compute-optimal grid search, one random-features ridge model (HP = ridge penalty, not an optimizer HP). Network results are qualitative experiments [exp:84].

## 2. Notation and definitions

- Scaled HPs $\mathcal H_n=(\nu_1 n^{-\gamma_1},\dots,\nu_h n^{-\gamma_h})$; $\nu$ are $n$-independent constants, $\gamma$ exponents [intro:59-61].
- $\nu^\star(n)=\arg\min_{\nu\in\mathcal X}\phi_n(\nu)$ over a box $\mathcal X$; $\phi_n^\star$ the value [intro:68].
- Loss gap $a_n=|\phi_n^\star-\phi_\infty^\star|$ [use:18]; HP gap $b_n=\|\nu^\star(n)-\nu^\star(\infty)\|$ [use:19]; transfer suboptimality $c_n=|\phi_\infty(\nu^\star(n))-\phi_\infty^\star|$ [use:21].
- **Fast transfer**: $c_n=o(a_n)$, iff $b_n=o(a_n^{1/2})$ [use:59]; with $a_n\sim n^{-\alpha}$, $b_n\sim n^{-\beta}$, iff $\beta>\alpha/2$ [use:62].
- **Useful transfer**: tuning on a smaller width then training the large one beats grid search at a single width for the same flops [use:64-66]; one run costs $n^r$, $r=2$ for standard cases [use:65].
- **HP transfer (weak)**: almost surely $\phi_n\in C^2$, convex, unique minimizer; $\phi_n\to\phi_\infty$ deterministic, locally strongly convex, minimizer interior; $\{\phi_n''\}$ uniformly bounded and equicontinuous [app:148-155]. "LSC" is quadratic growth at every minimizer [app:138-141].
- Top-$k$: eigenvalues $\lambda_i$ (by $|\cdot|$) of $\tfrac12(G^\top\delta W+\delta W^\top G)$, $\delta\phi^k=\sum_{i\le k}\lambda_i$, on the EMA trajectory [exp:20, exp:31-36].

## 3. Assumptions

- "Uniform loss gap locally tight": $c\bar a_n\le\phi_n-\phi_\infty\le C\bar a_n$ near $\nu^\star(\infty)$, $\bar a_n=\|\phi_n-\phi_\infty\|_{\sup}$, giving $a_n=\Theta(\bar a_n)$ [use:53, app:194-228].
- Grid proximity: $\min_{\nu\in\mathcal G}\|\nu-\nu^\star(n)\|\sim\rho$ (grid resolution) [app:253-258].
- RF model: $y=\sigma_*(\langle x,\beta_*\rangle)+\varepsilon$, $f=\langle a_\lambda,\sigma(Wx)\rangle$, $W_{ij}\sim\mathcal N(0,1/d)$, ridge objective $\sum_i(y_i-\langle a,\sigma(Wx_i)\rangle)^2+\lambda\|a\|^2$ [app:301-305]; $N/d\to\psi_1$, $n/d\to\psi_2$; $\sigma,\sigma_*$ centred, unit Gaussian norm, $\sigma$ nonlinear odd with 3 bounded derivatives, $\sigma_*$ Lipschitz [app:310-311]; $\lambda^\star(\infty)>0$ [app:357].

## 4. Rules / parameterization tables

Width rules stated by the paper (all cited, none derived here):

| Role | Quantity | Rule | Optimizer | Convention | Anchor |
|---|---|---|---|---|---|
| layer $\ell$ | forward multiplier | $\alpha_\ell n^{-a_\ell}$ | SGD (abc) | exponents left open | [app:45] |
| layer $\ell$ | init | $\mathcal N(0,\sigma_\ell^2n^{-2b_\ell})$, std $\sigma_\ell n^{-b_\ell}$ | SGD (abc) | exponents left open | [app:46] |
| layer $\ell$ | lr | $\eta_\ell n^{-c_\ell}$ | SGD | exponents left open | [app:47] |
| matrix $W\in\mathbb R^{m\times n}$ (not embedding, output, vectors, scalars) | lr | $\eta\sqrt{m/n}$ (times $\mathrm{msgn}$ of momentum) | Muon | "ensures $\mu$P scaling"; transformer embedding, output, vector and scalar parameters use Adam | [app:86, app:96-98] |
| matrix $W\in\mathbb R^{m\times n}$ | lr | $\eta\sqrt{m/n}$ (times $P_tQ_{t+1}^\top$) | Dion | "ensures $\mu$P scaling"; configs add an Adam LR [app:902] | [app:130-132] |
| matrix | Dion rank | $r=\min(128,n/2)$ or $n/2$ | Dion | experimental choice, not derived | [app:884] |

The Muon/Dion sections do not say which of $m,n$ is the fan-in. $\eta$ is swept on one grid for all widths [exp:90, app:873, app:915], so no width factor beyond $\sqrt{m/n}$ is stated; whether $m/n$ is taken relative to the base width is not said.

Compute/transfer exponents (derived, $h$ = number of tuned HPs, flops $\mathcal F$):

| Quantity | Value | Anchor |
|---|---|---|
| direct tuning: excess, best width | $\mathcal F^{-2\alpha/(h\alpha+2r)}$ at $n^\star\sim\mathcal F^{2/(h\alpha+2r)}$ | [use:71] |
| transfer: excess, widths | $\mathcal F^{-\alpha/r}+\mathcal F^{-2\beta/(h\beta+r)}$; proxy $n^\star\sim\mathcal F^{1/(h\beta+r)}$, final $M^\star\sim\mathcal F^{1/r}$ | [use:72] |
| RF ridge $\lambda$ | $a_n=\Theta(\psi_2^{-1})$, $b_n=O(\psi_2^{-1})$, $c_n=O(\psi_2^{-2})$ | [use:93-95] |

Held fixed across widths (experimental settings, peak lr swept per width under $\mu$P [exp:90]; no scaling rule claimed):

All transformer runs: 4 layers, 8 heads, FFN $4\times$ embedding, $\mu$P base dimension 128 [app:695-705, app:998-1008].

| Setup | Fixed | lr grid; widths | Anchor |
|---|---|---|---|
| Llama 4 layers / WikiText-103, Adam | $\beta=(0.9,0.999)$, batch 128, context 128, 1 epoch, WSD 4% warmup 20% cooldown | $\{1..8\}\times10^{-3}$; 128-2048 | [app:730-756] |
| same, Muon / Dion | momentum 0.95; Adam-group lr 0.004; batch 128 | $\{0.1..1.9\}\times10^{-2}$; 128-2048 | [app:860-877, app:902-919] |
| GPT-2 4 layers / FineWeb 1B, Adam | $\beta=(0.9,0.95)$, batch 256, context 1024 | $\{0.3..3.4\}\times10^{-2}$; 128-2048 | [app:1030-1057] |
| same, Muon | Adam-group lr 0.01, $\beta=(0.9,0.95)$, batch 256 | $\{0.3..12\}\times10^{-2}$; 128-2048 | [app:1133-1156] |
| 2-layer ReLU MLP no bias / CIFAR-10, momentum SGD | $\beta=0.9$, batch 512, 100 epochs | stated $\{1..8\}\times10^{-3}$ (see 9a); 128-8192 | [app:1202-1228] |
| two-layer ReLU / ball indicator, Adam, BCE | $d=2^6$, $T=2^{14}$, batch $2^8$ | setup $n=2^{14}$ | [use:148-155] |
| two-layer ReLU / $k=15$ multi-index, Adam, squared loss | $d=64$, $T=2^{14}$, batch 256; second-layer lr optionally $/50$ (empirical fix for bimodality) | $n$ up to $2^{15}$ | [app:655-656, app:674] |

## 5. Theorems, lemmas, propositions, corollaries

- **Proposition `prop:basic_rate`** [use:54-56]: under HP transfer and local tightness, $b_n=O(a_n^{1/2})$, $c_n=\Theta(b_n^2)=O(a_n)$.
- **Theorem `thm:grid_and_transfer_rate`** [use:68-75]: with $a_n\sim n^{-\alpha}$, $b_n\sim n^{-\beta}$ the rates of section 4; useful iff $\beta>\alpha/2$.
- **Theorem `thm:RF-rate`** [use:90-97]: the three RF rates; proof gives $\lambda^\star(\psi_2)=\lambda^\star(\infty)+C_\lambda\psi_1/\psi_2+o$ [app:446-452] and loss gap $C_\eta\psi_1/\psi_2$ [app:438-439, app:461], with $\lambda^\star(\infty)=\mu_1^2(\sigma_\varepsilon^2+\mu_2^{*2})/\mu_1^{*2}-\mu_2^2$ [app:355].
- **Proposition `prop:hp_transfer_properties`** [app:158-165]: $\phi_n,\phi_n',\phi_n''$ converge uniformly and $\nu^\star(n)\to\nu^\star(\infty)$.
- **Theorem `thm:transfer_optimality`** [app:176-181]: two scalings that both transfer on $[0,u]$ and all larger boxes have equal $\min\phi_\infty$.
- **Proposition `prop:fast_transfer`** [app:489-491]: under global strong convexity, $b_n\le t_n=\min_k\,2\sqrt{\epsilon_{\rm inv}(n,k)}+\epsilon_{\rm flat}(n,k)$ (top-$k$ invariance over curvature; residual Lipschitz over curvature).

## 6. Derivation logic / heuristics

- $b_n$ from $a_n$: strong convexity of $\phi_\infty$ plus $\sup|\phi_n-\phi_\infty|$ [app:198-214]. Grid search: excess $\sim\rho^2+n^{-\alpha}$ with $\mathcal F\sim n^r\rho^{-h}$; transfer $\sim\rho^2+n^{-2\beta}+M^{-\alpha}$ [app:265-291].
- RF: implicit function theorem on the coupled Stieltjes equations in $\eta=\psi_1/\psi_2$ [app:371-462].
- Networks: conjecture (not proved) that the top-$k$ loss is width-stable and fixes $\nu^\star$, the residual improves with width but is flat [intro:36-39, exp:80-82]. The truncation $k$ is selected using the minimizers of the total loss [app:598-599].

## 7. Empirical claims

All exponents are fits $L=L_\infty+Cn^{-p}$ of the EMA loss; the TeX states no fit method or error bars. Values from the figure legends.

| Setup (widths) | $p$ at $\nu^\star(n)$ | $p$ at $\nu^\star(128)$ | Verdict in text | Anchor |
|---|---|---|---|---|
| Llama Adam (128-2048) | 0.52 | 0.52 | "essentially optimal" | [exp:139], [fig:overlay_ema_adam] |
| Llama Muon | 0.50 ($L_\infty$ 3.004) | 0.60 ($L_\infty$ 3.139) | imperfect | [exp:204], [fig:overlay_ema_muon] |
| Llama Dion bounded rank | 0.64 | 0.64 | nearly perfect | [app:884], [fig:overlay_ema_dion_bounded_rank] |
| Llama Dion rank $n/2$ | 0.51 | 0.56 | imperfect | [app:884], [fig:overlay_ema_dion_high_rank] |
| GPT-2 Adam | 0.46 | 0.46 | near-perfect | [app:1083], [fig:overlay_ema_gpt_adam] |
| GPT-2 Muon | 0.38 | 0.36 | lr shifts, loss flat | [app:1160], [fig:overlay_ema_gpt_muon] |
| CIFAR MLP SGD (128-8192) | 0.74 | 0.77 | stable, imperfect | [exp:233-234], [fig:overlay_ema_sgd] |
| CIFAR easy 25% / hard 5% | 0.86 / 0.73 | 0.87 / 0.91 | easy transfers, hard lr shifts left | [exp:364-372], [fig:*_scaling_law] |

- HP exponent fitted only once (two-layer ReLU, ball indicator, about $n=181$ to $16384$): $\phi_n^\star=6.37n^{-0.742}+0.108$, $\log_2\eta_n^\star=-7.80n^{-0.388}-6.78$ [fig:two_layer_ReLU_rate]; read as $b_n\sim\sqrt{a_n}$, slow transfer [use:157]. The RF figure uses tanh/ReLU, $\psi_1=4$, $\sigma_\varepsilon=1/4$ [use:100].
- Multi-index regression: optimal Adam lr jumps at $n=8192$ with one lr for both layers [intro:82, app:656].
- Adam $\beta_1,\beta_2$ sweeps at lr 0.004: large $\beta_2$ near-optimal, transfer nearly perfect [app:764-767, app:786].
- Decomposition: top-$k$ invariance to $k\approx60$ (Adam, Llama) vs $k_0\approx10$ (Muon) [exp:216-217]; $\hat k(n)$ sublinear in $n$ [exp:175].

## 8. Reference code pointers

None in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. VERIFIED. The RF sensitivity is wrong. The system $E$ [app:373-377] has first row $\mathcal T_2$, which holds only at $\eta=0$: substituting [app:327] ($\mathcal T_1=-\eta\mathcal T_3$) into [app:326] gives $\mu_1^2m_1m_2[\mathcal T_2+\eta(\lambda m_1-1)u]=0$, $u=\mu_2^2m_1+\mu_1^2m_2$. So the right-hand side of the linearisation [app:380-385] is $-((\lambda m_1-1)u,\ T)=(u^2,-T)$, not $-(0,T)$, and $\partial_\eta m$, $C_\eta$ [app:439] and $C_\lambda$ [app:452] are wrong. At the paper's setting (tanh, ReLU, $\psi_1=4$, $\sigma_\varepsilon=1/4$): $d\lambda^\star/d\eta=+0.208$ (paper $-0.033$), $\partial_\eta\mathcal R=+0.0287$ (paper $0.069$), from a ridge deterministic equivalent over Marchenko-Pastur features that does not use [app:326-327] and reproduces their risk; the corrected system reproduces the numerical $\partial_\eta m$. The rates survive at this point (both constants nonzero); the proof of $C_\eta>0$, hence of $\Theta$, does not.
2. VERIFIED. The RF setup's normalisation contradicts its equations. With unnormalised $\sigma(Wx)$ [app:305], writing $b=\sqrt n\,a$ gives penalty $(\lambda/n)\|b\|^2$ on features $\sigma(Wx)/\sqrt n$, so $\lambda^\star\propto n$ has no finite limit. [app:326-327] are the equations for features $\sigma(Wx)/\sqrt n$ with penalty $\lambda$. Also $W\in\mathbb R^{d\times n}$ [app:303] should be $n\times d$.
3. VERIFIED. CIFAR lr grid stated as $\{1..8\}\times10^{-3}$ [app:1224], the same as the Llama grid [app:752], yet the text uses lr 0.016 [exp:317]; the sweep figure's points run from about $0.004$ to $0.045$ [fig:ema_sgd_lr_step_9695].
4. VERIFIED. GPT-2 Muon profiles are shown at lr 0.001 [app:1162], below the stated grid minimum 0.003 [app:1151-1152].
5. VERIFIED. CIFAR loss converges "at approximately $n^{-0.77}$" [exp:234] is the transferred-HP fit; $a_n$ is defined at the optimal HP, fitted 0.74 [fig:overlay_ema_sgd].
6. SUSPECTED (read from figures). The $b_n$ panel of RF_rate is about $1/\psi_1$ of the true gap (at $\psi_2=4$: plotted about $8\times10^{-3}$, computed $0.032$, matching the stars in RFF_loss_new); its $a_n$ and $c_n$ panels match, and $c_n\approx\tfrac12\mathcal R_\infty''b_n^2$ needs the computed $b_n$.
7. SUSPECTED. "$b_n\sim\sqrt{a_n}$" [use:157] is not resolved by the figure: $\beta=0.388$ vs $\alpha/2=0.371$, on $\log_2\eta$, no error bars.
8. SUSPECTED. "Clearly exhibits fast transfer" [exp:139] for Llama Adam rests on no fitted $\beta$; fast transfer is defined by $\beta>\alpha/2$ [use:62].
9. Typos: width grids end "2048ß" [app:756]; Muon forms $M_{t+1}$ but updates with $M_t$ [app:92-96]; the optimality proof minimises over $\mathcal X$ where $\mathcal X'$ is meant [app:185]; "five" vs "four" MCI examples [exp:317, exp:328]; the Dion config lists Newton-Schulz iterations [app:904] though Dion uses none [app:101]; "AdamW" [exp:225] where the configs say Adam (no weight decay is given anywhere).

### 9b. Discrepancies between this paper and our files

- Muon lr $\sqrt{m/n}$ agrees with `MUON_MUP` (`tests/references.py:731`, `docs/papers/muon_mup.md:128`) on hidden matrices; its input/output Muon entries have no counterpart here (Adam). The abc roles leave their exponents open.
- `docs/papers/shallow_horizons.md:28` takes $a,b,c$ and $c=o_p(a)$ from this paper (signs: it drops the absolute value on $c$). `docs/papers/fast_transfer.md` (2612.01449, overlapping authors) is the sequel topic. No contradiction found.
- Engine comparison (`TRANSFER_MECHANISMS`, `tests/test_mlp_width.py`): Muon's $\eta\sqrt{m/n}$ on hidden matrices [app:96-98] is the engine's width-free hidden Muon lr. Dion has no engine transform; the rates $a_n,b_n,c_n$ and the fitted loss exponents are not coefficients of a parameterization.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`transfer_mechanisms/intro.tex`:

```tex
\scaledhps_n(\bhp, \bhpexp) = (\hp_1 n^{-\hpexp_1}, \ldots, \hp_{\numhps} n^{-\hpexp_{\numhps}}), % [intro:59]
where we refer to $\bhp = (\hp_1, \ldots, \hp_{\numhps})$ as the HPs and to $\bhpexp = (\hpexp_1, \ldots, \hpexp_{\numhps})$ as the scaling exponents. Conceptually, $\bhp$ are a set of $n$-independent constants which are tuned for a specific problem and $\bhpexp$ are a set of exponents which specify how to scale the HPs with $n$ so that training can be performed at any scale $n$ using $\scaledhps_n(\bhp, \bhpexp)$. % [intro:61]
In this paper, we focus on the ``optimization hyperparameters'' of the abcd-parameterizations of \citet{yang2023tensor} (see Appendix \ref{app:background}) -- this encompasses the width scaling of HPs needed for training standard neural network architectures using common optimizers such as SGD and Adam. % [intro:62]
Our empirical investigation considers settings where width is the only scaling dimension; thus we will often simply refer to the scale $n$ as the width; however our framework can be used more broadly for reasoning about scale-aware HPs. % [intro:63]
```

`transfer_mechanisms/useful_transfer.tex`:

```tex
\item \textbf{Loss gap:} $a_n = |\phi_n^\star - \phi_\infty^\star|$. The quantity measures the discrepancy between the optimal value of the metric $\phi$ at the finite-width model (over all HPs) and that of the infinite-width model. % [use:18]
\item \textbf{Hyperparameter gap:} $b_n = \norm{\bhp^\star(n) - \bhp^\star(\infty)}$. The quantity measures the discrepancy between the optimal HPs at width $n$ and the infinite-width counterpart. % [use:19]
\item \textbf{Transfer suboptimality gap:} $c_n = |\phi_\infty(\bhp^\star(n)) - \phi_\infty^\star|$. The quantity measures the performance gap between two infinite-width models: one with the optimal HP tuned at infinite-width, and the other with the optimal HP at a smaller width. % [use:21]
$b_n = O\big(a_n^{1 / 2}\big)$ and $c_n = \Theta(b_n^2) = O(a_n)$. % [use:55]
We say that HP transfer is fast if $c_n = o(a_n)$ which occurs iff $b_n = o\big(a_n^{1/2}\big)$. % [use:59]
For instance, if $a_n \sim n^{-\alpha}$ and $b_n \sim n^{-\beta}$, then fast transfer occurs if and only if $ \beta > \alpha / 2$. % [use:62]
Suppose we have a compute budget of $\flops$ flops, and the amount of flops needed for a single training run scales with $n^{\compexp}$ for models of width $n$, where $\compexp = 2$ for standard optimization algorithms on standard architectures. % [use:65]
Suppose $a_n \sim n^{-\alpha}$ and $b_n \sim n^{-\beta}$, we are given a compute budget of $\flops$ flops, and a single training run at width $n$ costs $n^{\compexp}$ flops. % [use:69]
\item \textbf{Direct tuning.} If we directly conduct grid search on a width-$n$ model, the compute-optimal performance scales as $\flops^{\frac{-2\alpha}{\numhps \alpha + 2 \compexp}}$ and is obtained at width $n^\star \sim \flops^{\frac{2}{\numhps \alpha + 2 \compexp}}$. % [use:71]
\item \textbf{Transfer.} If we conduct a grid search on a width-$n$ model and then transfer to a large width-$M$ model, the compute-optimal performance scales as $\flops^{\frac{-\alpha}{\compexp}} + \flops^{\frac{-2\beta}{\numhps \beta + \compexp}}$, obtained at widths $n^\star \sim \flops^{\frac{1}{\numhps \beta + \compexp}}$ and $M^\star \sim \flops^{1/\compexp}$. % [use:72]
Hence transfer is useful if and only if $\beta > \alpha / 2$, i.e., $b_n = o(\sqrt{a_n})$. % [use:74]
\item \textbf{Loss gap:} $\abs{\cR_{\psi_2}(\lambda^*(\psi_2)) - \cR_{\infty}(\lambda^*(\infty))} = \Theta(\psi_2^{-1})$. % [use:93]
\item \textbf{Hyperparameter gap:} $\abs{\lambda^*(\psi_2) - \lambda^*(\infty)} = O(\psi_2^{-1})$. % [use:94]
\item \textbf{Suboptimality gap:} $\abs{\cR_\infty(\lambda^*(\psi_2)) - \cR_\infty(\lambda^*(\infty))} = O(\psi_2^{-2})$. % [use:95]
Figure~\ref{fig:RFF-scaling} confirms the scaling of $a_n, b_n, c_n$ in Theorem~\ref{thm:RF-rate}. % [use:101]
We set $d=2^6, n=2^{14}$, and run the Adam optimizer \citep{kingma2014adam} for $T=2^{14}$ steps with batch size $2^8$ to minimize the binary cross-entropy loss. The initialization and learning rate are set according to $\mu$P \citep{yang2021tensor}. % [use:155]
In Figure~\ref{fig:two-layer-ReLU-loss} we observe that under $\mu$P, while the optimal learning rate admits a well-defined limit, there is still a visible drift towards the right. Moreover, Figure~\ref{fig:two-layer-ReLU-scaling} illustrates that under a power-law fit, the optimal $\eta$ converges slower than the validation loss, and the estimated scaling $b_n\sim \sqrt{a_n}$ suggests that the HP convergence rate does not beat the agnostic rate from strong convexity. We speculate that the absence of fast transfer in this example is due to the approximation hardness of the target function: achieving low test loss requires exponentially many neurons, and thus polynomial-width dynamics may not accurately track the infinite-width limit and fail to predict the optimal HPs. % [use:157]
```

`transfer_mechanisms/experiment.tex`:

```tex
then it follows that $\bhp^\star(n) \approx \bhp^\star(\infty)$, that is, the optimal HP remains stable across widths $n$ (see Appendix \ref{app:fast_transfer} for details). This is precisely the mechanism posited in Hypothesis~\ref{box:fast-transfer}: the top-$\hptrunc_n$ loss optimizer stabilizes quickly as width grows and the residual loss is too flat to significantly shift the optimum of the full loss. Due to the prohibitive computational cost to accurately estimate the scaling of the above quantities in realistic settings, in this work we present \textit{qualitative} evidence that the above conditions hold empirically (hence the notation ``$\approx$''). We leave a more quantitative investigation to future work. % [exp:84]
We empirically evaluate the explanation of fast transfer developed in Section~\ref{sec:fast-transfer}. Across all settings, we vary the width $n$ as the scaling dimension and for each width we sweep the peak learning rate using $\mu$P. In Section~\ref{sec:llama_adam} we train Llama-style transformers on WikiText-103 using Adam. We find near-perfect learning-rate transfer, along with top-$k$ invariance and residual flatness as posited in our fast transfer conjecture. In Section~\ref{sec:llama_muon} we repeat the same setup but with Muon and observe that transfer is less stable and top-$k$ invariance is weaker. In Section~\ref{sec:mlp_sgd} we train two-layer MLPs on CIFAR-10 with momentum SGD, and interpret what the top and tail components are capturing by introducing a sample-wise version of the top-$k$ decomposition; we use this refined decomposition to connect the quality of transfer to the ``hardness'' of the samples. % [exp:90]
\paragraph{Fast Transfer and Linearization Faithfulness.} As we can see from Figures \ref{fig:ema_llama_step_7185} and \ref{fig:ema_iterate_lin}, the EMA loss and the linearized loss $\phi$ are nearly indistinguishable, indicating that the EMA trajectory is sufficiently smooth. From Figure \ref{fig:ema_iterate_lin} we see that smoothing does not degrade the final loss. Our setting also clearly exhibits fast transfer since the optimal learning rate is converging rapidly with the width $n$ (see Fig.\ \ref{fig:ema_adam_lr_step_7185}) while the reducible loss improves more slowly, converging at a rate of $n^{-0.52}$ (see Fig.\ \ref{fig:ema_adam_step_7185_scaling_law}). Using the optimal learning rate obtained at width $n = 128$ for larger widths is essentially optimal, as indicated by the overlapping curves in Figure \ref{fig:ema_adam_step_7185_scaling_law}. We now further probe the optimization and scaling dynamics in this fast transfer setting through the lens of our decomposition. % [exp:139]
We speculate that this can happen when the dynamics of the layers trained with AdamW (e.g., the input and output layers, see Appendix~\ref{app:muon}) tend to dominate at certain learning rates, but we leave careful verification of this to future work. In any case, this example highlights that the correct notion of invariance for Muon is subtle and can be hyperparameter dependent. % [exp:225]
We also observe that the benefit of width is less pronounced compared to the language setting and that loss convergence occurs at a faster rate of approximately $n^{-0.77}$. This aligns with the intuition that CIFAR-10 is a ``simpler'' task; in Appendix \ref{app:mlp_sgd} we further support this intuition through the top-$k$ decomposition (Fig.~\ref{fig:sgd_kvec}). % [exp:234]
\caption{\small The five examples in CIFAR-10 validation set with lowest (left) and highest (right) MCI for a two-layer MLP of width $n = 128$ trained with SGD using LR = 0.016. % [exp:317]
```

`transfer_mechanisms/appendix.tex`:

```tex
\item The weights $\bW^{\ell}$ receive a multiplier $\alpha_\ell n^{-a_\ell}$, % [app:45]
\item We initialize each $W_{\alpha \beta}^\ell \sim \cN(0, \sigma^2_\ell n^{-2b_\ell})$, and % [app:46]
\item The SGD learning rate in layer $\ell$ is $\eta_\ell n^{-c_\ell}$. % [app:47]
Here we recall the Muon optimizer introduced by \citet{jordan2024muon}. For transformers typically the embedding and output layers, as well as vector and scalar parameters are trained using Adam. For the remaining matrix parameters, the update is built around the \emph{matrix sign function} $\mathrm{msgn}(\cdot)$, which for a full-rank matrix $\bX$ with SVD $\bX = \bU \bSigma \bV^\top$ is defined as % [app:86]
\bW_{t+1} = \bW_t - \eta \sqrt{\frac{m}{n}}\, p(\bM_{t}) \approx \bW_t - \eta \sqrt{\frac{m}{n}}\, \mathrm{msgn}(\bM_{t}), % [app:96]
where $\eta$ is the learning rate, the factor $\sqrt{m/n}$ ensures $\mu$P scaling, and $p$ is a composition of low-degree matrix polynomial chosen to approximate the function $\mathrm{msgn}$. This approximation comes from an iterative Newton-Schulz method where the number of iterations gives the number of polynomial compositions in $p$. % [app:98]
Dion \citep{ahn2025dion} is an orthonormalization-based optimizer designed to retain the benefits of Muon-style matrix updates while remaining compatible with sharded weight layouts in large-scale LLM training. Instead of applying a Newton--Schulz iteration on each weight matrix, Dion operates on a momentum buffer and uses an amortized power iteration to obtain an orthonormal low-rank update, controlled by a rank hyperparameter and stabilized by error feedback. % [app:101]
- \eta \sqrt{\frac{m}{n}}\, \bP_t \bQ_{t+1}^\top, % [app:130]
where the learning rate is $\eta$ and the factor $\sqrt{m/n}$ ensures $\mu$P scaling. % [app:132]
&y = \sigma_*(\langle\bx,\bbeta_*\rangle) + \varepsilon, \quad \text{where~ } \bx\sim\mathcal{N}(0,\bI_d), ~ \norm{\bbeta_*}=1, ~\mathrm{Var}(\varepsilon) = \sigma_\varepsilon^2. \\ % [app:301]
&f(\bx) = \langle\ba_\lambda, \sigma(\bW\bx)\rangle, % [app:302]
\quad \text{where~ } \bW\in\R^{d\times n}, ~ % [app:303]
[\bW]_{i,j}\sim \mathcal{N}(0,1/d), \\ % [app:304]
&\textstyle\ba_\lambda := \mathrm{argmin}_{\ba\in\R^n} \sum_{i=1}^N (y_i - \langle\ba, \sigma(\bW\bx_i)\rangle)^2 + \lambda\norm{\ba}_2^2. % [app:305]
\frac{1}{\psi_1}(m_1(z)-m_2(z))(\mu_2^2m_1(z)+\mu_1^2m_2(z))+\mu_1^2m_1(z)m_2(z)\left(zm_1(z)-1\right)=& ~0, \label{eq:stieltjes1}\\ % [app:326]
\frac{\psi_2}{\psi_1}\left(\mu_1^2m_1(z)m_2(z)+\frac{1}{\psi_1}(m_2(z)-m_1(z))\right)+\mu_1^2m_1(z)m_2(z)\left(zm_1(z)-1\right)=& ~0, \label{eq:stieltjes2} % [app:327]
\lambda^*(\infty) = \frac{\mu_1^2(\sigma_{\varepsilon}^2+\mu_2^{*2})}{\mu_1^{*2}} - \mu_2^2. \label{eq:optimal-lambda} % [app:355]
E(m_1,m_2,\lambda,\eta) := \begin{bmatrix} % [app:374]
\sT_2(m_1,m_2,\lambda) \\ \sT_1(m_1,m_2) + \eta \sT_3(m_1,m_2,\lambda) % [app:375]
\end{bmatrix}, % [app:376]
where $\sT_3 = \mu_1^2m_1m_2(\lambda m_1-1)$. Differentiate $E=0$ with respect to $\eta$ and evaluate at $\eta=0$, % [app:378]
= - \begin{bmatrix} % [app:383]
0 \\ T % [app:384]
\partial_{\eta=0} \cR_{\infty}(\lambda_*(\infty)) = \frac{2(\mu_2^{*2} + \sigma_\varepsilon^2) (\mu_1^2+\mu_2^2t_*)(t_*-1)^3}{\mu_1^2S(t_*)(\psi_1 t_*-t_*+1)} =: C_\eta > 0. % [app:439]
C_\lambda = \frac{(3\psi_1-4\mu_1^2\psi_1+1)t_*^2 + 2(2\mu_1^2\psi_1-1)t_* +1}{2\psi_1 t_*^2}. % [app:452]
\cR_{\infty}(\lambda^*(\infty)) + C_\eta\cdot \frac{\psi_1}{\psi_2} + o(\psi_2^{-1}), % [app:461]
We set $k=15$, and $d=64, n=2^{15}$. % [app:655]
We run the Adam optimizer for $T=2^{14}$ steps with batch size $256$ to minimize the squared loss. The initialization and learning rate are set according to $\mu$P. As shown in Figure~\ref{fig:counter-example}, the optimal learning rate steadily approaches $\sim 10^{-1}$ before an abrupt jump at width $n=8192$. % [app:656]
\caption{\small Learning Gaussian $k$-index model with two-layer ReLU network under $\mu$P. The HP of interest is the Adam learning rate. \textbf{Left:} default $\mu$P implementation with the same learning rate for the first- and second-layer parameters. \textbf{Right:} layer-wise learning rate where the second-layer learning rate is divided by $50$. Observe that the original $\mu$P yields a ``bimodal'' HP curve, whereas layer-wise HP leads to more stable transfer.} % [app:674]
\textbf{$\mu$P Base Dimension} & 128 \\ % [app:695]
\textbf{Hidden Layers} & 4 \\ % [app:699]
\textbf{Attention Heads} & 8 \\ % [app:701]
\textbf{Feedforward Dimension} & 4$\times$ Embedding Dimension\\ % [app:705]
\textbf{Optimizer} & Adam ($\beta_1=0.9,\ \beta_2=0.999$) \\ % [app:734]
\textbf{Batch Size} & 128 \\ % [app:737]
\item \(\displaystyle \mathrm{LR} \in \{1.0,\,1.4,\,2.0,\,2.8,\,4.0,\,4.8,\,5.7,\,6.7,\,8.0\}\times10^{-3}\) % [app:752]
\item \(n \in \{128,\,256,\,512,\,1024,\,2048ß\}\) % [app:756]
\textbf{Optimizer.} & Muon ($\beta=0.95$, Adam LR$=0.004$, $\beta_1 = 0.9$, $\beta_2 = 0.999$) \\ % [app:860]
\textbf{Batch Size} & 128 \\ % [app:864]
\item \(\displaystyle \mathrm{LR} \in \{0.1,\,0.2,\,0.4,\,0.57,\,0.8,1.1,1.6,1.9\}\times10^{-2}\) % [app:873]
As in Appendix \ref{app:llama_muon}, we train a Llama-style transformer with a warmup stable (WSD) learning rate schedule on WikiText-103, but using the Dion~\citep{ahn2025dion} optimizer (see Appendix \ref{app:dion}). The training configuration is shown below. We consider two different configurations of the Dion rank hyperparameter $r$. In the \textbf{bounded rank} setting we set $r = \min(128, n / 2)$ and in the \textbf{proportional rank} setting we take $r = n / 2$. The learning rate sweeps for the bounded rank setting is shown in Figure \ref{fig:ema_llama_step_7185_dion_bounded_rank}. As we can see, the transfer is nearly perfect. On the other hand, in the proportional rank setting shown in Figure \ref{fig:ema_llama_step_7185_dion_high_rank}, we see the same imperfect transfer that we saw for Muon, but also that the performance at large width benefits from larger $r$. From Figure \ref{fig:ema_dion_bounded_rank_lr_topk_profile}, we see that in the bounded rank setting, the $\phi_n^k$ curves look more closer to the Adam profile in Figure \ref{fig:adam_topk_profile}. In particular, for $n \in \{1024, 2048\}$ the curves are nearly overlapping. However, there is still not the strong top-$k$ invariance that we saw with Adam which holds across all widths, suggesting that there may be a different notion of invariance for Dion. In contrast, in Figure \ref{fig:ema_dion_high_rank_lr_topk_profile}, we see that the $\phi_n^k$ curves strongly resemble those of Muon in Figure \ref{fig:muon_topk_profile}. It is an interesting future work to pin down a more appropriate notion of invariance and to understand what causes the imperfect transfer for Muon and proportional rank Dion. % [app:884]
\textbf{Optimizer} & Dion ($\mu=0.95$, Adam LR$=0.004$, $\beta_1 = 0.9$, $\beta_2 = 0.999$) \\ % [app:902]
\textbf{Batch Size} & 128 \\ % [app:906]
\item \(\displaystyle \mathrm{LR} \in \{0.1,\,0.2,\,0.4,\,0.57,\,0.8,1.1,1.6,1.9\}\times10^{-2}\) % [app:915]
\textbf{Optimizer} & Adam ($\beta_1=0.9,\ \beta_2=0.95$) \\ % [app:1034]
\textbf{Batch Size} & 256 \\ % [app:1037]
\item \(\displaystyle \mathrm{LR} \in \{0.3,\, 0.6,\, 0.8,\, 1.2,\, 1.7,\, 2.4,\, 3.4 % [app:1052]
\}\times10^{-2}\) % [app:1053]
\caption{\small Training a 4-layer GPT-2 transformer on FineWeb1B with Adam. \textbf{Left:} EMA and linearized losses nearly coincide. \textbf{Right:} EMA loss across widths under the width-dependent optimal learning rate $\hp^\star(n)$ [blue dots] and the fixed width-128 choice $\hp^\star(128)$ [orange triangles] shows near-perfect transfer across widths.} % [app:1083]
\textbf{Optimizer} & Muon (Adam LR = $0.01, \beta_1=0.9, \beta_2=0.95$) \\ % [app:1133]
\textbf{Batch Size} & 256 \\ % [app:1137]
\item \(\displaystyle \mathrm{LR} \in \{0.3,\, 0.6,\, 1.2,\, 2.0,\, 4.0,\, 6.0,\,12.0 % [app:1151]
\}\times10^{-2}\) % [app:1152]
In Figure \ref{fig:ema_muon_lr_multiple_topk_profile}, we plot the top-$k$ loss profiles $\phi_n^k$ for $\mathrm{LR} \in \{0.001,\, 0.012\}$. We see that for the smaller learning rate the profile looks very similar to Figure \ref{fig:muon_topk_profile}. Interestingly however, for the larger learning rate, which is closer to the optimal learning rate, we see that the profile looks a lot closer to that observed when using the Adam optimizer. One potential explanation is that the dynamics might be more heavily dominated by the layers which use the Adam optimizer for larger learning rates. It is possible that this is linked with the stable Muon transfer observed in this setting as opposed to worse transfer performance observed in Figure \ref{fig:ema_muon_lr_step_7185}. More careful investigation is required to disentangle these effects, potentially by only training the layers which undergo the orthogonalized updates and ablating the number of Newton-Schulz iterations. % [app:1162]
\textbf{Optimizer} & Momentum SGD ($\beta=0.9$)\\ % [app:1208]
\textbf{Batch Size} & 512 \\ % [app:1211]
\item \(\displaystyle \mathrm{LR} \in \{1.0,\,1.4,\,2.0,\,2.8,\,4.0,\,4.8,\,5.7,\,6.7,\,8.0\}\times10^{-3}\) % [app:1224]
\item \(n \in \{128,\,256,\,512,\,1024,\,2048,\,4096,\,8192\}\) % [app:1228]
```
