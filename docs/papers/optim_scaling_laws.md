# Deriving Hyperparameter Scaling Laws via Modern Optimization Theory
arXiv 2603.15958v1 · Egor Shulgin, Dimitri von Rütte, Tianyue H. Zhang, Niccolò Ajroldi, Bernhard Schölkopf, Antonio Orvieto · source: references/papers/optim_scaling_laws/arxiv.tex (the only `\documentclass` file; its one `\input`, `math_commands.tex`, is notation)

Anchor convention: `[arxiv:N]` = `arxiv.tex:N`. Theorems 1, 2, 3 = `thm:fixed-alpha`, `thm:fixed_batch_mom`, `thm:tuned-token`. Notation: $\alpha$ weight on the new gradient, $\beta=1-\alpha$ momentum (in §5.5 $\beta$ is a batch exponent), $b$ batch, $K$ steps, $T=bK$ tokens.

Fitted vs derived, at a glance:

| item | status |
|---|---|
| nonconvex bound `eq:lmo-nonconvex-bound` | cited (Kovalev 2025, Thm 2), not proved here; upper bound on $\min_k\mathbb E\|\nabla f(x^k)\|_*$ |
| Theorems 1-3, corollaries | derived: asymptotic minimisers of that upper bound (a proxy), not optima of training |
| Theorem 3 exponents | $b^\star\propto T^{1/6}$ is selected by lower-order terms (burn-in) [arxiv:312, 1454] |
| SGD laws | derived from a cited classical bound [arxiv:1293-1300] |
| empirical exponents (`tab:empirical`) | other papers' fits, quoted |
| 160M LM run | grid search, qualitative [arxiv:363] |
| model size, weight decay, schedules, warmup | not treated [arxiv:462, 465] |

## 1. Scope and setting

- Optimizer: momentum LMO method (unconstrained stochastic conditional gradient), constant $\eta$, $\alpha$, $b$ [arxiv:122-126]. $\ell_2$: normalised SGD; $\ell_\infty$: signSGD; spectral: Muon [arxiv:127-130]. SignSGD is linked to Adam by citation only [arxiv:132].
- Axes: token budget $T$ or step count $K$, batch $b$; model size fixed [arxiv:101, 164].
- Method: take the right-hand side of the bound as "performance" and minimise it over $(\eta,\alpha,b)$ under each restriction [arxiv:84, 174-197].
- Unbiased oracle for the population objective; no statistical generalisation [arxiv:113].

## 2. Notation and definitions

- $m^{k+1}=(1-\alpha)m^k+\alpha g_b^k$, $x^{k+1}=x^k+\eta\arg\min_{\|d\|\le1}\langle m^{k+1},d\rangle$ [arxiv:123-126]. No weight decay, $\epsilon$ or second moment.
- $\Delta_0=f(x^0)-f^{\inf}$ [arxiv:135]; $\rho\ge1$ with $\|v\|_*\le\rho\|v\|_2$ [arxiv:148]; $C_1=\Delta_0$, $C_2=2\rho\sigma$, $C_3=4L$ [arxiv:165].
- Proxy [arxiv:181-196]: $\mathrm{perf}_K=\frac{C_1}{\eta K}+\frac{C_2}{\sqrt b}\frac{1+\alpha^{3/2}K}{\alpha K}+C_3\eta(1+\frac1\alpha)$; $\mathrm{perf}_T$ is the same at $K=T/b$: $C_1\frac{b}{\eta T}+\frac{C_2}{\sqrt b}\frac{b+\alpha^{3/2}T}{\alpha T}+C_3\eta(1+\frac1\alpha)$.

## 3. Assumptions

- (1) $\mathbb E\|g_b-\nabla f\|_2^2\le\sigma^2/b$; (2) $\nabla f$ is $L$-Lipschitz w.r.t. $\|\cdot\|$; (3) $f\ge f^{\inf}$ [arxiv:135].
- Matched initialisation $m^0=g_b^0$, same $b$ as training (appendix) [arxiv:1360-1369]; otherwise the burn-in term and the $b(T)$ law can change [arxiv:1374].
- Constant learning rate; no weight decay [arxiv:462]; model size fixed [arxiv:465].
- Star-convexity is mentioned to connect the gradient norm to the loss; no rate in the loss is derived [arxiv:151].

## 4. Rules

All are exponents of minimisers of the proxy, large $T$ (or $K$); constants $C_i$ unknown.

### 4.1 By tuning regime

| restriction | $\eta^\star$ | $\alpha^\star$ | $b^\star$ | perf | anchor |
|---|---|---|---|---|---|
| fixed $\alpha$, fixed $K$ | $K^{-1/2}$ (no $b$ dependence) | fixed | $\to\infty$ if tuned | $K^{-1/2}+b^{-1/2}$ | [arxiv:231-238, 636-649] |
| fixed $\alpha$, fixed $b$, budget $T$ | $b^{1/2}T^{-1/2}$ | fixed | given | $2\sqrt{C_1\tilde C_3 b/T}+\tilde C_2/\sqrt b$ (floor) | [arxiv:240, 659-663] |
| fixed $\alpha$, $b$ tuned | $T^{-1/4}$ | fixed | $T^{1/2}$ | $T^{-1/4}$ | [arxiv:241-248] |
| fixed $b$, $\alpha$ tuned | $b\,T^{-3/4}$ (before $\alpha$: $b^{1/2}\alpha^{1/2}T^{-1/2}$) | $b\,T^{-1/2}$ | given | $T^{-1/4}$ | [arxiv:274-281] |
| $(\eta,\alpha,b)$ tuned | $T^{-7/12}$ | $T^{-1/3}$ | $T^{1/6}$ | $T^{-1/4}$ | [arxiv:298-308] |

$\tilde C_2=C_2\sqrt\alpha$, $\tilde C_3=C_3(1+1/\alpha)$ [arxiv:223]. In $K$ at fixed $b$: $\alpha^\star\propto\sqrt{b/K}$, $\eta^\star\propto b^{1/4}K^{-3/4}$ [arxiv:727-750]. Fixed-$\alpha$ rows require $\alpha^{3/2}K\gg1$ [arxiv:202].

### 4.2 Transfer rules (ratios to a run tuned at $(T_0,b_0)$)

Table `tab:budget-transfer` [arxiv:524-548]:

| regime | tuned at $T_0$ | $b_1/b_0$ | $\alpha_1/\alpha_0$ | $\eta_1/\eta_0$ |
|---|---|---|---|---|
| (A) fixed $b$, fixed $\alpha$ | $\eta$ | $1$ | $1$ | $(T_0/T_1)^{1/2}$ |
| (B) fixed $b$, tuned $\alpha$ | $\eta,\alpha$ | $1$ | $(T_0/T_1)^{1/2}$ | $(T_0/T_1)^{3/4}$ |
| (C) tuned $b$, fixed $\alpha$ | $\eta,b$ | $(T_1/T_0)^{1/2}$ | $1$ | $(T_0/T_1)^{1/4}$ |
| (D) tuned $b$, tuned $\alpha$ | $\eta,\alpha,b$ | $(T_1/T_0)^{1/6}$ | $(T_0/T_1)^{1/3}$ | $(T_0/T_1)^{7/12}$ |

Table `tab:budget-transfer-batch-change` (long run at a chosen $b_1$) [arxiv:582-609]:

| setting | $\alpha_1$ | $\eta_1$ |
|---|---|---|
| LMO fixed $\alpha$ | $\alpha_0$ | $\eta_0\sqrt{b_1/b_0}\sqrt{T_0/T_1}$ |
| LMO tuned $\alpha$ | $\alpha_0\frac{b_1}{b_0}\sqrt{T_0/T_1}$ | $\eta_0\frac{b_1}{b_0}(T_0/T_1)^{3/4}$ |
| SGD | n/a | $\eta_0\frac{b_1}{b_0}\sqrt{T_0/T_1}$ |

### 4.3 SGD (no momentum, cited bound $\frac{\Delta_0}{\eta K}+\frac{L\eta\sigma^2}{b}$ on the mean squared gradient norm)

Fixed $K$: $\eta^\star\propto\sqrt{b/K}$ [arxiv:1302-1307]. Fixed $T$: $\eta^\star\propto bT^{-1/2}$ and the optimised value $\sqrt{\Delta_0L\sigma^2/T}$ is independent of $b$: no token-optimal batch [arxiv:1311-1328]. The bound needs $\eta\le1/L$ [arxiv:1293].

## 5. Theorems and corollaries

5.1 **Theorem 1** (fixed $\alpha\in(0,1]$) [arxiv:226-251]; proof [arxiv:624-682]: with $\eta$-optimal $\eta^\star=\sqrt{C_1b/(\tilde C_3T)}$, $b^\star_T=\frac{\tilde C_2}{2\sqrt{C_1\tilde C_3}}\sqrt T$, $\eta_T^\star=\frac{C_1^{1/4}\tilde C_2^{1/2}}{\sqrt2\tilde C_3^{3/4}}T^{-1/4}$, perf $2\sqrt2(C_1\tilde C_3)^{1/4}\tilde C_2^{1/2}T^{-1/4}$ (burn-in dropped).

5.2 **Theorem 2** (fixed $b$) [arxiv:274-283]; proof [arxiv:684-760]: minimises $\frac{C_1}{\eta K}+C_2\sqrt{\alpha/b}+C_3\eta/\alpha$; the dropped terms are $O(1/(b\sqrt K))$ and $O(b^{1/4}K^{-3/4})$. Remark: any path $b(T)\lesssim\sqrt T$ keeps $T^{-1/4}$ [arxiv:761-764].

5.3 **Theorem 3** [arxiv:296-310]; proof [arxiv:767-1011]: on the full bound, $\eta$ and $b$ in closed form, $\alpha^\star$ the unique positive root of $(\frac72)^2\Delta_0LT\alpha^3-\frac72(\rho\sigma)^2\alpha-2(\rho\sigma)^2=0$ [arxiv:906-912], $\alpha^\star\approx\frac{2}{7^{2/3}}\frac{(\rho\sigma)^{2/3}}{(\Delta_0L)^{1/3}}T^{-1/3}$ [arxiv:964-978]; rate $O((\Delta_0L)^{1/4}\sqrt{\rho\sigma}\,T^{-1/4})$ [arxiv:1006-1011].

5.4 **Corollary** `cor:mom_tuning` [arxiv:318-326]: with $b,\eta$ tuned, perf$^\star(\alpha)\propto(1+\alpha)^{1/4}T^{-1/4}$, so retuning $\alpha$ gains at most $2^{1/4}$; with $b\le b_{\max}$ and fixed $\alpha$ a floor $\propto\sqrt{\alpha/b_{\max}}$ remains, removed by $\alpha$ decreasing with $T$.

5.5 **Corollary** `cor:near-optimal` [arxiv:332-335]; proof [arxiv:1117-1280]: for $b=T^\phi$, $\phi\le1/2$: $\alpha\propto bT^{-1/2}$, $\eta\propto bT^{-3/4}$ give $T^{-1/4}$; $\phi\in(1/2,1)$: the best is $\sqrt{b/T}$, at $\eta\propto T^{-(1-\phi)/2}$, $\alpha=\Theta(1)$ [arxiv:1223-1263].

5.6 **Noise sensitivity** (assumption $\mathbb E\|g_b-\nabla f\|_*\lesssim\sigma_q/b^q$) [arxiv:1388-1440]: $\alpha^\star\propto b^q/\sqrt K$, $\eta^\star\propto b^{q/2}K^{-3/4}$, perf $\propto T^{-1/4}b^{1/4-q/2}$. Heavy tails with a $\mathfrak p$-th moment: $q=1-1/\mathfrak p$ (stylised) [arxiv:1457-1463].

5.7 **Path-dependence of fitted exponents** [arxiv:1490-1532]: if $\eta^\star\propto b^\kappa K^{-\lambda}$ and $b\propto T^p$, then $\eta^\star\propto T^{\kappa p-\lambda(1-p)}$; for the Theorem 2 schedule $p-3/4$, until $\alpha$ saturates ($p>1/2$).

## 6. Derivation logic

One-variable minimisations of $A/x+Bx$ (in $\eta$, then $\sqrt b$) and, for $\alpha$, a two-term balance or the cubic; exponents are read off the leading terms. The optimum in $b$ at leading order is flat once $\alpha$ and $\eta$ are retuned (perf $\propto T^{-1/4}b^0$ for $q=1/2$) [arxiv:1442-1451]. Contour shape: $\frac{C_{\rm det}}{\sqrt K}+\frac{C_{\rm burn}}{K\sqrt b}+\frac{C_{\rm floor}}{\sqrt b}$, a shifted hyperbola in $(K,b)$ [arxiv:1644-1673].

## 7. Empirical claims

- Numerics: the proxy itself on log grids with $C_i=1$ [arxiv:341]: a check of the minimisation, not of training.
- 160M transformer (PlainLM), SlimPajama up to 5B tokens, 8% warmup then constant lr, Adam betas $(0.9,0.95)$, grid over $\eta$; seeds not stated [arxiv:363]: optimal $\eta$ at $b=32$ falls $0.003\to0.001$ after 2.5B; at 5B it is $0.001,0.003,0.01$ for $b=32,128,512$. (Ours: ratios 3, 3.3 per $4\times b$, against $\sqrt4=2$; coarse grid.)
- Quoted fits (`tab:empirical`) [arxiv:405-422]: $b^\star\propto T^{0.33}$ (DeepSeek, $\eta\propto T^{-0.125}$), $T^{0.571}$ (StepLaw, $\eta\propto N^{-0.713}T^{0.307}$), $T^{0.82}$ (von Rütte, $\eta\propto T^{0.28}$), $T^{0.45\pm0.07}$ (Filatov, Scion, $\eta\propto T^{-0.28\pm0.07}$). The paper says the positive $\eta$ exponents clash with its theory [arxiv:425] and that its mechanism does not explain StepLaw's [arxiv:1536].

## 8. Reference code pointers

None: the TeX gives no code URL.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, the $2^{1/4}$ cap on momentum retuning holds in the proxy but not for the cited bound's constants.** With the bound's own $\eta$ terms, $\tilde C_3=L(\frac72+\frac2\alpha)$, $\tilde C_2=2\rho\sigma\sqrt\alpha$, Theorem 1's formula gives $4\sqrt{\rho\sigma}(\Delta_0L)^{1/4}(2+3.5\alpha)^{1/4}T^{-1/4}$: from $\alpha=1$ to $\alpha\to0$ the gain is $2.75^{1/4}\approx1.29>1.19$. The 1.19 [arxiv:321, 330, 1067] comes from replacing $\frac72+\frac2\alpha$ by $4(1+\frac1\alpha)$ [arxiv:165-172].
2. **VERIFIED, main text and appendix disagree on which theorem allows $\eta^\star$ to rise with $T$.** [arxiv:426] says a positive exponent "can arise without contradicting" Theorem 1; the appendix says that under the fixed-momentum proxy $\eta^\star(T)$ "cannot increase" [arxiv:1515] and obtains $p-3/4>0$ only from the Theorem 2 schedule [arxiv:1517-1528].
3. **VERIFIED, no power-law batch path gives an asymptotically increasing $\eta^\star$ in the proxy.** $\eta^\star=\sqrt{b\Delta_0/(TL(\frac72+\frac2\alpha))}$ [arxiv:815] with $b\le T$, $\alpha\le1$ gives $\eta^\star\le\sqrt{\Delta_0/(5.5L)}$, and $\to0$ for any $b=T^p$, $p<1$ (at $p=1$, $\alpha=1$ and $\eta^\star$ is constant). So "specific batch size scaling rules indeed lead to an increasing optimal learning rate as the token budget grows" [arxiv:109] holds at most over a finite range; the $p>3/4$ path of [arxiv:1528] has $\alpha\propto T^{p-1/2}$ saturating [arxiv:1531].
4. **SUSPECTED, wrong theorem number.** "with tuned $\alpha$ ... $b^\star(T)$ is pinned only by lower-order terms (Theorem~2)" [arxiv:1342]: Theorem 2 has $b$ fixed; the pinned $b^\star$ is Theorem 3's (`thm:tuned-token`). The citation could instead mean Theorem 2's leading-order flatness in $b$.
5. **VERIFIED, omission.** The main text lists three assumptions [arxiv:135] for a bound that also needs $m^0=g_b^0$ [arxiv:1360-1369]; matched initialisation is named only in the appendix and conclusion [arxiv:462].
6. **SUSPECTED, scope.** Regime (D)'s "$T\lesssim b_{\max}^6$" advantage [arxiv:1104-1114] compares caps on the token-optimal $b$; by [arxiv:322] a tuned $\alpha$ keeps $T^{-1/4}$ at any fixed $b$, so no saturation occurs at all.

Checked and correct: the three theorems' minimisations (Theorem 1's $b^\star,\eta^\star$ and constants; Theorem 2's $\alpha_K^\star,\eta_K^\star$ and dropped-term orders; Theorem 3's $\eta^\star$, $b^\star(\alpha)$, $\Psi_T$, the cubic, $u_0$, $u_1$, $T^{1/6}$ and $T^{-7/12}$); both transfer tables; both corollaries' exponents and the aggressive-batch ceiling; the SGD laws; the $q$-noise exponents; $q_{\rm eff}$ and its threshold.

### 9b. Discrepancies between this paper and our files

Engine values: an independent referee ran the engine with the compiled core. At the matched horizon, fixed sign and exact polar give lr $B^{1/2}D^{-1/2}$ with $1-\beta_1=1$; `Identity(memory_class="fixed")` gives lr $BD^{-1/2}$; a declared clock $h$ gives lr $\sqrt{hB/D}$ ($h=(B/D)^{1/2}$: $B^{3/4}D^{-3/4}$); default `MUON` lr is undetermined (fixed-beta stationary response underived). Cited docs carry the remaining readings.

**Agreements (checked)**

1. Fixed $\alpha$, fixed $b$: $\eta\propto b^{1/2}T^{-1/2}$ [arxiv:240] = engine sign / Adam at the matched horizon $\gamma_D=-\frac12$: `B^(1/2) D^(-1/2)` (`docs/research/scg_batch.md:47, 49, 52`, Lion and sign under stated certificates), and `COMPLETE_D_P_SCHEDULE` lr (`tests/references.py:313`, a paper's claim). Adam's $\sqrt B$ while $B<B_{\rm simple}$: `docs/findings.md:14`. The engine does not derive $\gamma_D$: it is asserted by the user, else undetermined (`tensor_engine/sde.py:276-281`); the paper's $-\frac12$ is one minimiser of a worst-case bound, and its tuned-momentum regime gives $-\frac34$ at fixed batch, also in the $[-1,0]$ of `sde.py:280`.
2. SGD, no momentum: $\eta\propto bT^{-1/2}$ [arxiv:1320] = the engine's fixed-memory SGD `B D^(-1/2)` (`docs/research/scg_batch.md:54`) and, in its batch power only, the $d=1$ cell of `P11_ONE_STEP_LR` (`tests/references.py:630`, unverified).
3. Theorem 2's intermediate $\eta\propto(\alpha b/T)^{1/2}$ [arxiv:274] has the form of `P16_LR`, $\sqrt{hB/D}$ (`tests/references.py:613-618`, unverified external claim), at $h=\alpha$, and the engine computes $\sqrt{hB/D}$ for declared clocks; substituting $\alpha=bT^{-1/2}$ gives the paper's $bT^{-3/4}$. The $T$ power also matches the EMA-gap rule $(B/D)^{(1+a)/2}$ at $a=\frac12$ (`docs/findings.md:89`).

**Mismatches**

4. Momentum clock. Paper: $\alpha$ fixed (Theorem 1), $bT^{-1/2}=\sqrt{b/K}$ (Theorem 2), $T^{-1/3}$ (Theorem 3). Engine: by default $1-\beta_1$ is $O(1)$ (fixed class) or $B/D$ (slow, Adam's default), other clocks being declared (`tensor_engine/calculus.py:426, 1408`); `CLAUDE.md` recipe item 7. Theorem 2's clock is neither default. Differing assumption (bound minimiser vs declared trajectory family), as for SCG (`tests/references.py:654-657`), whose clock at other batch exponents, $bT^{-2/3}$ by a reader's derivation (`docs/research/scg_batch.md:32`), differs from this one.
5. Batch power at tuned $\alpha$: $\eta\propto b^{1}$ [arxiv:278] vs the engine's $B^{1/2}$ (item 1). It follows from the clock in item 4. It cannot be declared as `MemoryClocks`: $bT^{-1/2}=B^{1/2}K^{-1/2}$ has a positive $B$ power against the contract $b,s\le0$ (`tensor_engine/calculus.py:413`): the engine refuses it, "clock B D^(-1/2): a gap must not grow along the run's path (batch and steps >= 1)". The tokens-only clock $D^{-1/2}$ at slow memory leaves lr undetermined ("orders D^(-1/2) and B D^-1 cross at batch K^1").
6. Batch and duration as outputs. The paper prescribes $b^\star\propto T^{1/2}$ or $T^{1/6}$; the engine takes the batch as input (`tests/references.py:703-705`). No conflict with B_simple (`docs/findings.md:14`) is established: the paper has no noise-dominance premise.
7. Muon. The paper treats Muon, signSGD and normalised SGD identically up to $\rho,L,\sigma$; the engine's default quintic Muon fixed-memory batch rule is undetermined (`docs/findings.md:95`; `docs/todo.md:837`). The paper supplies no response law for Newton-Schulz: its LMO is exact.
8. Out of scope on the paper's side: width, depth, $\epsilon$, $\beta_2$, weight decay (recipe item 6), sphere manifolds.
9. `docs/papers/token_horizons.md` fits $LR^*\propto D^{-0.32}$ at $\ge760$M ($-0.65$ to $-0.70$ at 50m/125m; Adam, fixed batch, cosine decay) against the paper's $T^{-1/2}$ (fixed $\alpha$, constant $\eta$): an empirical reference, not a target.

Resolution (independent derivation, 2026-12-24): lr agrees wherever both apply (fixed $\alpha$: sign / exact polar $B^{1/2}D^{-1/2}$, fixed SGD $BD^{-1/2}$; Theorem 2's $\eta\sim\sqrt{\alpha b/T}$ is the engine's $\sqrt{hB/D}$ at every declared clock). Items 4-5: differing criterion (bound minimisation over free $\alpha$ vs trajectory matching at a declared clock) plus a scope gap (the cone $B\lesssim K$ cannot be declared; the tuned clock is valid only for $b\lesssim\sqrt T$); the bound does not converge at the slow clock (burn-in looseness); quintic Muon stays undetermined; batch outputs are out of scope.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`arxiv.tex`:

```tex
m^{k+1} = (1-\alpha)m^k + \alpha\, g_b^k, \qquad % [arxiv:124]
x^{k+1} = x^k + \eta\, \arg\min_{\|d\|\le 1}\ \langle m^{k+1}, d\rangle. % [arxiv:125]
\frac{\Delta_0}{\eta K} % [arxiv:142]
\;+\;\frac{2\rho\sigma}{\alpha \sqrt{b} K} % [arxiv:143]
\;+\;2\rho\sigma\sqrt{\frac{\alpha}{b}} % [arxiv:144]
\;+\;\frac{7L\eta}{2} % [arxiv:145]
\;+\;\frac{2L\eta}{\alpha}, % [arxiv:146]
\item (Token-budget scaling.) For fixed large $T$, at a fixed batch size $b$, the optimal learning rate scales as \colorbox{orange!10}{$\eta_T^\star(b) \propto b^{1/2} T^{-1/2}$}. Moreover, the joint minimizer $(\eta_T^\star, b_T^\star)$ satisfies % [arxiv:240]
\colorbox{orange!10}{$\displaystyle b_T^\star \propto T^{1/2}, % [arxiv:242]
\qquad % [arxiv:243]
\eta_T^\star(b_T^\star) \propto (b_T^\star)^{1/2} T^{-1/2} \propto T^{-1/4} , % [arxiv:244]
\qquad % [arxiv:245]
\perf_T^\star \propto T^{-1/4}.$} % [arxiv:246]
\begin{theorem}[Fixed batch size, large horizon proxy] At a fixed batch size $b$ and momentum $\beta=1-\alpha$, the optimal learning rate scales with $T$ as \colorbox{orange!10}{$\eta_T^\star(b,\alpha) \propto b^{1/2} \alpha^{1/2} T^{-1/2}$}. A subsequent minimization w.r.t. $\alpha$~(at a fixed $T$ and $b$) then leads to % [arxiv:274]
\colorbox{orange!10}{$\displaystyle \alpha_T^\star(b)\ \propto\ b \cdot T^{-1/2}, % [arxiv:277]
\qquad \eta_T^\star(b) \ = \ \eta_T^\star(b,\alpha_T^\star(b))\ \propto\ b \cdot T^{-3/4}, % [arxiv:278]
\qquad % [arxiv:279]
\perf_T^\star\ \propto\ T^{-1/4}.$} % [arxiv:280]
b_T^\star \propto T^{1/6}, % [arxiv:301]
\qquad % [arxiv:302]
\eta_T^\star \propto T^{-7/12}, % [arxiv:303]
\qquad % [arxiv:304]
\alpha_T^\star \propto T^{-1/3}, % [arxiv:305]
\qquad % [arxiv:306]
\perf_T^\star \propto T^{-1/4}. % [arxiv:307]
$\alpha_1=\alpha_0\left(\frac{T_0}{T_1}\right)^{1/2}$, \;\qquad % [arxiv:533]
$\eta_1=\eta_0\left(\frac{T_0}{T_1}\right)^{3/4}$ % [arxiv:534]
$b_1=b_0\left(\frac{T_1}{T_0}\right)^{1/2}$, \;\qquad % [arxiv:540]
$\eta_1=\eta_0\left(\frac{T_0}{T_1}\right)^{1/4}$ % [arxiv:541]
& $b_1=b_0\left(\frac{T_1}{T_0}\right)^{1/6}$, \; % [arxiv:546]
$\alpha_1=\alpha_0\left(\frac{T_0}{T_1}\right)^{1/3}$, \; % [arxiv:547]
$\eta_1=\eta_0\left(\frac{T_0}{T_1}\right)^{7/12}$ % [arxiv:548]
$\eta_1 = c_\eta\tfrac{b_1}{\sqrt{T_1}} % [arxiv:607]
\;=\; % [arxiv:608]
\eta_0 \tfrac{b_1}{b_0}\sqrt{\tfrac{T_0}{T_1}}$ % [arxiv:609]
\sqrt{\frac{b\Delta_0}{T\,L\big(\frac{7}{2}+\frac{2}{\alpha}\big)}} \propto \sqrt{b/T}, % [arxiv:815]
Optimizing over $\eta$ ($\eta^\star \propto b T^{-1/2}$) yields an optimized value % [arxiv:1320]
```
