# DoG is SGD's Best Friend: A Parameter-Free Dynamic Step Size Schedule
arXiv 2302.12022v3 · Maor Ivgi, Oliver Hinder, Yair Carmon · source: references/papers/dog/dog-main-071723.tex (the only `\documentclass` file; `\def\arXiv{1}` at line 3 selects the arXiv branch, so `\arxiv{...}` text is compiled and `\notarxiv{...}` text (ICML-only) is not)

Anchor convention: `[N]` = `[tex: dog-main-071723.tex:N]`, the line where the item starts. Paper labels are given as `label`. Lines starting with `%` are not part of the paper. Text inside `\notarxiv{...}` is ICML-only and is transcribed only where marked "(ICML-only)". Data tables of the experiments live in `tables/data/*.txt` (`\primitiveinput`, [3362], [3383], [3649], [3669]); they are not transcribed cell by cell (see section 7).

## 1. Scope and setting

- Problem: minimize a convex $f:\mathcal X\to\mathbb R$ ($\mathcal X\subseteq\mathbb R^m$ closed convex, possibly unbounded) with a stochastic (sub)gradient oracle [676-684]. Optimizer: (projected) SGD with a data-dependent step size sequence, no momentum, no per-coordinate preconditioning [708-712].
- The algorithm DoG has no learning-rate parameter. Its only parameter is the initial movement $r_\epsilon$ ("insensitive when small") [585, 724].
- Variants: **DoG** [582]; **T-DoG** ("theoretical"/"tamed" DoG, bigger denominator, used for the iterate-stability proof; the experiments use DoG and L-DoG, and [1296] implies T-DoG would not work well in practice) [983]; **L-DoG** (DoG applied separately to every PyTorch parameter tensor; no guarantees) [1099-1104]. A "base learning rate" variant $\eta_t=c\cdot(\cdots)$ is used only in one ablation [1295].
- Scaling axes: none (no width, depth, batch or duration scaling). The paper studies step-size adaptation only.
- Proved: high-probability optimality-gap bounds for any DoG-like schedule given bounded iterates (Prop `prop:error-bound`, Cor `coro:error-bound`); iterate stability for T-DoG (Prop `prop:distance-bound`); final rate for T-DoG (Thm `thm:final-bound`); unweighted-average version (Prop `prop:error-bound-unweighted`). A pathological convex instance on which DoG's iterates diverge is given [2754]. Everything is for convex (or star-convex) functions; the paper states the ICML version used a global gradient bound and the arXiv version only locally bounded gradients [539 footnote].
- Empirical: fine-tuning of pretrained models (80 model/task pairs), linear probes, one CLIP-ImageNet fine-tune, one CIFAR-10-from-scratch run; comparison to tuned SGD/Adam, SPS, D-Adaptation, COCOB (section 7).

## 2. Notation and definitions

Macros expanded (preamble [352-430]): `\numSteps`$=T$; `\reps`$=r_\epsilon$; `\d[t]`$=d_t$, `\r[t]`$=r_t$ (macros `\d`,`\r` default argument 0); `\rbar[t]`$=\bar r_t$; `\G[t]`$=G_t$; `\Lbar[t]`$=\bar\ell_t$; `\Lfunc`$=\ell$; `\LL`$=L$; `\LLstar`$=L_\star$; `\dbar[t]`$=\bar d_t$; `\xbar[t]`$=\bar x_t$; `\xopt`$=x_\star$; `\fopt`$=f_\star$; `\TimeUniformLog[t,\delta]`$=\theta_{t,\delta}$; `\gradientOracle{x}`$=\mathcal G(x)$ (`\gradientOracle{}`$=\mathcal G$); `\Proj{S}{v}`$=\mathrm{Proj}_S(v)$ (Euclidean projection); `\D`$=3d_0$; `\etaTilde`$=\tilde\eta$; `\filt`$=\mathcal F$; `\Bset`$=\mathcal B$ [603]; `\stoptime`$=\mathcal T_{\mathrm{out}}$ [2804]; `\DoG`,`\TDoG`,`\LDoG` are the names DoG, T-DoG, L-DoG. $\log_+(\cdot):=1+\log(\cdot)$ with natural log [748]. $a\vee b=\max\{a,b\}$ [715].

- **DoG step size** (eq. `eq:dog`) [582-584]: for $x_{t+1}=x_t-\eta_tg_t$, for all $t\ge1$
$$\eta_t=\frac{\max_{i\le t}\|x_i-x_0\|}{\sqrt{\sum_{i\le t}\|g_i\|^2}}.$$
  First step [585]: $\eta_0=r_\epsilon/\|g_0\|$, "a normalized gradient step of size $r_\epsilon$".
- **Base-learning-rate family** [587]: $\eta_t=c\cdot\frac{\max_{i\le t}\|x_i-x_0\|}{\sqrt{\sum_{i\le t}\|g_i\|^2}}$; "$c=1$ is a universally good setting".
- **Algorithm statement** [708-712]: $x_{t+1}=\mathrm{Proj}_{\mathcal X}(x_t-\eta_tg_t)$, $x_0$ given, $g_k:=\mathcal G(x_k)$.
- **Quantities** [713-717]: $r_t:=\|x_t-x_0\|$; $\bar r_t=\max_{k\le t}r_k\vee r_\epsilon$; $G_t:=\sum_{k=0}^t\|g_t\|^2$ (as printed; see 9a-1). $d_t:=\|x_t-x_\star\|$, $\bar d_t:=\max_{k\le t}d_k$, $\bar\ell_t:=\max_{k\le t}\ell(x_k)$ [738-740]. $\theta_{t,\delta}:=\log\big(\frac{60\log(6t)}{\delta}\big)$ [743]. $\Delta_k:=g_k-\nabla f(x_k)$ [784].
- **Definition `property:DoG-style-step-sizes` (DoG-like)** [726-732]: a step size schedule is DoG-like if $\eta_t=\frac{\bar r_t}{\sqrt{G_t'}}$ for a positive nondecreasing sequence $G_t'$ that depends only on $x_0,g_0,\dots,g_t$ and satisfies $G_t'\ge G_t$. DoG is $G_t'=G_t$ [733].
- **Weighted average iterate** (eq. `eq:aveged-iterate`) [734-736]: $\bar x_t:=\frac{1}{\sum_{k=0}^{t-1}\bar r_k}\sum_{k=0}^{t-1}\bar r_kx_k$.
- **T-DoG** (eq. `eq:T-DoG`) [984-986]: $\eta_t=\bar r_t/\sqrt{G_t'}$ with
$$G_t'=8^4\,\theta_{T,\delta}^2\,\log_+^2\!\Big(1+\frac{t\,\bar\ell_t^2}{\bar\ell_0^2}\Big)\big(G_{t-1}+16\,\bar\ell_t^2\big),\qquad G_{-1}:=0 .$$
  [988]: depends weakly on the budget $T$ and failure probability $\delta$ via $\theta$; "in the non-stochastic setting we may simply replace $\theta_{T,\delta}$ with 1"; the $16\bar\ell_t$ term "typically grows slowly" and becomes negligible; needs no global gradient bound.
- **$L_\star$** (eq. `eq:LLstar-def`) [1030-1032]: $L_\star=\max_{x\in\mathcal X:\|x-x_0\|\le3\|x_0-x_\star\|}\ell(x)$.
- **L-DoG** [1102]: for layer $l$ (weights $x^l_t$; each element of PyTorch `.parameters()` is a layer [1102 footnote]):
$$\eta^l_t=\frac{\max_{i\le t}\|x^l_i-x^l_0\|}{\sqrt{\sum_{i\le t}\|g^l_i\|^2+\epsilon}},\quad\epsilon=10^{-8}.$$
- **Relative error difference (RED)** [1172]: $\mathrm{RED}(\mathrm{err}_x,\mathrm{err}_{\mathrm{DoG}}):=\frac{\mathrm{err}_{\mathrm{DoG}}-\mathrm{err}_x}{\mathrm{err}_{\mathrm{DoG}}}$; positive means optimizer $x$ beats DoG [1174].
- **Polynomial decay averaging** (eq. `eq:constant8`) [3216-3219]: $\bar x^\gamma_t=\big(1-\frac{1+\gamma}{t+\gamma}\big)\bar x^\gamma_{t-1}+\frac{1+\gamma}{t+\gamma}x_t$; "roughly an average of the last $t/\gamma$ iterates"; $\gamma=8$ everywhere, untuned [3221].
- **Truncated T-DoG step sizes** (eq. `eq:trunc-T-DoG`) [2811-2814]: $\tilde\eta_k=\eta_k$ for $k<\mathcal T_{\mathrm{out}}$, $0$ otherwise, with stopping time $\mathcal T_{\mathrm{out}}=\min\{t:\bar r_t>3d_0\}$ [2808].

## 3. Assumptions

- **`ass:convex` (Convexity)** [678]: $f$ convex, domain $\mathcal X$ closed convex, minimum attained at some $x_\star\in\mathcal X$: $f_\star:=\inf f=f(x_\star)$. Oracle: $\mathbb E[\mathcal G(x)\mid x]\in\partial f(x)$; $\nabla f(x):=\mathbb E[\mathcal G(x)\mid x]$ [684].
- **`ass:bounded` (Pointwise bounded stochastic gradients)** [686-689]: there is a continuous $\ell:\mathcal X\to\mathbb R$ with $\|\mathcal G(x)\|\le\ell(x)$ almost surely. Weaker than a uniform bound $L$; satisfied by least squares with bounded $a,b$ [691-692].
- **Relaxations (appendix A)** [2353-2402]: results extend to star-convex ($f(x)-f_\star\le\langle\nabla f(x),x-x_\star\rangle$ [2357]) and, with changed constants, quasar-convex functions ($\le c\langle\cdot\rangle$, $c<\infty$ [2359]); and to **`assume:trajectory-convexity`** [2361-2367]: there exist $x_\star\in\arg\min f$ and $c<\infty$ with $f(x_k)-f_\star\le c\langle\nabla f(x_k),x_k-x_\star\rangle$ for all $k$ almost surely (Zhou et al. 2019). Under it Thm `thm:final-bound` gives, w.p. $\ge1-\delta$, $\sum_{k=0}^{\tau-1}\omega_k(f(x_k)-f_\star)\le O\big(c_{\delta,r_\epsilon,T}\frac{d_0\sqrt{G_\tau+L^2}}{T}\big)$ with $\omega_k=\frac{\bar r_k}{\sum_{i=0}^{t-1}\bar r_i}$ [2376-2380]; a point is then obtained by sampling $K\sim\omega$ (Markov, $e^{-1}$ [2384]) and $l=\lceil\log\frac1\delta\rceil$ draws plus a held-out selection [2387-2399].
- Condition for the iterate bound: $r_\epsilon\le3d_0$ (Prop `prop:distance-bound`, Thm `thm:final-bound`) [995, 1037].
- ICML-only appendix B [2404-2430]: relaxes `ass:bounded` to a pointwise bound $\ell$ with $L_\star$ as above and mentions that the arXiv T-DoG formula "$G_t'=8^4\theta_{T,\delta}^2\log_+^2\big(\frac{t\bar\ell_t^2}{\bar\ell_0^2}\big)(G_{t-1}+16\bar\ell_t^2)$" needs no a-priori bound on $L_\star$ [2419-2423]. This is the formula as printed in the ICML text; the compiled arXiv formula is [985] (with $1+\cdot$ inside the log); see 9a-6.

## 4. Rules / parameterization tables

No parameterization tables (no init, multiplier, weight-decay, $\epsilon$ or batch/duration rules except those listed). The rules are the step-size formulas of section 2 and these settings:

| Item | Value | Anchor |
|---|---|---|
| DoG step | $\eta_t=\bar r_t/\sqrt{\sum_{i\le t}\|g_i\|^2}$, $\bar r_t=\max_{i\le t}\|x_i-x_0\|\vee r_\epsilon$ | [582, 715] |
| First step | $\eta_0=r_\epsilon/\|g_0\|$ | [585] |
| $r_\epsilon$, vision | $\alpha(1+\|x_0\|)$, $\alpha=10^{-4}$ | [1177] |
| $r_\epsilon$, language, DoG | $\alpha(1+\|x_0\|)$, $\alpha=10^{-6}$ (decreased from $10^{-4}$ because DoG diverged in some cases) | [1177, 3213] |
| $r_\epsilon$, language, L-DoG | $\alpha=10^{-8}$ ("the additive $10^{-6}$ term was too large in some layers") | [1177] |
| Suggested defaults | $10^{-6}$ (DoG), $10^{-8}$ (L-DoG); "networks with batch normalization or different initialization schemes could require a larger value" | [1178] |
| $r_\epsilon$, ImageNet CLIP fine-tune | $10^{-6}(1+\|x_0\|)$, untried alternatives | [3233] |
| $r_\epsilon$, CIFAR-10 from scratch | $10^{-4}(1+\|x_0\|)$, untried alternatives | [3239] |
| L-DoG $\epsilon$ in denominator | $10^{-8}$ | [1102] |
| Weight decay, DoG/L-DoG | none in the testbed; $0$ for ImageNet; (scratch run: weight decay 0.0005 for all, see 7) | [1122, 3233, 3238] |
| Warmup/annealing for DoG/L-DoG | none ("both DoG and L-DoG used neither warmup nor annealing") | [3146] |
| Iterate averaging | polynomial decay averaging, $\gamma=8$; best of (averaged, not averaged) checkpoint is selected | [1120, 3216-3223] |
| Diagnostic for too-large $r_\epsilon$ | "$\eta_t$ exceeds 1000 within the first 100 steps" (T5) | [3213] |
| Cure applied | decrease $\alpha$ by a factor of 100 | [3213] |

Baseline settings (SGD, Adam) [3207-3209]: cosine annealing; sweep of peak LR per model/task; no momentum for SGD; Adam $\beta_1=0.9$, $\beta_2=0.999$ (language) or $0.99$ (vision); language only: 10% warmup and gradient clipping at global norm 1; vision: neither. Task table (caption [3142-3146]; rows [3164-3173]; "For all language tasks, we used the batch size as in Liu et al. 2019, and at least 150% the number of steps used there"):

| Task | Batch size | Steps | Metric | LR warmup | LR annealing | Grad. clipping |
|---|---|---|---|---|---|---|
| VTAB datasets | 128 | 20K | Accuracy | None | Cosine | None |
| SQuAD | 48 | 5475 | $F_1$ | 10% | Cosine | 1 |
| SST-2 | 32 | 31407 | Accuracy | 10% | Cosine | 1 |
| CoLA | 32 | 10000 | Matthews correlation | 10% | Cosine | 1 |
| MRPC | 32 | 1734 | $F_1$ | 10% | Cosine | 1 |
| STSB | 32 | 3281 | Pearson correlation | 10% | Cosine | 1 |
| QNLI | 32 | 49218 | Accuracy | 10% | Cosine | 1 |
| RTE | 32 | 10000 | Accuracy | 10% | Cosine | 1 |
| QQP | 32 | 160625 | $F_1$ | 10% | Cosine | 1 |
| MNLI | 32 | 184218 | Accuracy | 10% | Cosine | 1 |

Other fixed settings: evaluation every 500 steps (200 on Caltech101, DTD, Flowers102, Pets) [3185]; 5 seeds in most cases, 1-3 for QQP/MNLI [3199]; PyTorch 1.12.0, transformers 4.21.0, timm 0.7.0dev0 [3114-3118].

## 5. Theorems, lemmas, propositions, corollaries

**Lemma `lem:bound-empirical-error` (weighted regret bound)** [787-790]. If $\mathcal X$ is closed convex, any DoG-like scheme satisfies, for all $t\ge1$,
$$\sum_{k=0}^{t-1}\bar r_k\langle g_k,x_k-x_\star\rangle\le\bar r_t\,(2\bar d_t+\bar r_t)\sqrt{G'_{t-1}}.$$
Proof idea [803-837]: from the projection inequality $\langle g_k,x_k-x_\star\rangle\le\frac{d_k^2-d_{k+1}^2}{2\eta_k}+\frac{\eta_k\|g_k\|^2}{2}$ [808], split into $(A)=\sum\sqrt{G'_k}(d_k^2-d_{k+1}^2)$ and $(B)=\sum\bar r_k\eta_k\|g_k\|^2$. Abel summation with $G'_k$ nondecreasing gives $(A)\le\sqrt{G'_{t-1}}(\bar d_t^2-d_t^2)\le4\bar r_t\bar d_t\sqrt{G'_{t-1}}$ (keeping the $-d_t^2$ term, as in Carmon-Hinder). $(B)\le2\bar r_t^2\sqrt{G_{t-1}}$ using $G'\ge G$ and Lemma `lem:adagrad-algebra`.

**Lemma `lem:bound-generalization-error` (noise bound)** [855-874]. Under `ass:bounded`, for all $\delta\in(0,1)$, $T\in\mathbb N$, $L>0$,
$$\mathbb P\Big(\exists t\le T:\Big|\sum_{k=0}^{t-1}\bar r_k\langle\Delta_k,x_k-x_\star\rangle\Big|\ge8\bar r_{t-1}\bar d_{t-1}\sqrt{\theta_{t,\delta}G_{t-1}+\theta_{t,\delta}^2L^2}\Big)\le\delta+\mathbb P(\bar\ell_T>L).$$
(ICML-only text [859-864] writes the threshold as $b_t$ with the same expression.) Proof idea [2593-2742]: time-uniform Bernstein-type bound (Howard et al., via Carmon-Hinder Cor. 1, `cor:kickass-mg-concentration` [2596]) made to hold for a random bound $C_t\in\mathcal F_{t-1}$ (`cor:kickass-mg-concentration-2` [2617]); combined with Lemma `lem:many-sequences-nondecreasing` to multiply by a nondecreasing sequence (`cor:product-mg-concentration` [2697]); applied with $Y_k=\bar r_k\bar d_k$, $X_k=\langle\Delta_k,(x_k-x_\star)/\bar d_k\rangle$, $\hat X_k=-\langle\nabla f(x_k),(x_k-x_\star)/\bar d_k\rangle$ [2720-2742].

**Proposition `prop:error-bound`** [897-903]. For all $\delta\in(0,1)$, $L>0$, under `ass:convex`, `ass:bounded`, and DoG-like steps, with probability $\ge1-\delta-\mathbb P(\bar\ell_T>L)$, for all $t\le T$ the gap $f(\bar x_t)-f_\star$ is
$$O\Big(\frac{(d_0+\bar r_t)\sqrt{G'_{t-1}+G_{t-1}\theta_{t,\delta}+L^2\theta_{t,\delta}^2}}{\sum_{i<t}\bar r_i/\bar r_t}\Big).$$
Proof [906]: from Jensen (eq `eq:convexity-to-true-regret` [772]: $f(\bar x_t)-f_\star\le\frac{1}{\sum_{k<t}\bar r_k}\sum_{k<t}\bar r_k\langle\nabla f(x_k),x_k-x_\star\rangle$), the regret/noise split (`eq:error-bound-strategy` [781]), the two lemmas, and $\bar d_t\le d_0+\bar r_t$.

**Lemma `lem:bound-a-ratios`** [926-931]. For a positive nondecreasing sequence $s_0,\dots,s_T$: $\max_{t\le T}\sum_{i<t}\frac{s_i}{s_t}\ge\frac1e\Big(\frac{T}{\log_+(s_T/s_0)}-1\Big)$. Proof idea [2436-2452]: $K=\lceil\log(s_T/s_0)\rceil$, $n=\lfloor T/K\rfloor$; some block $[nk,n(k+1)]$ has $s_{n(k+1)}/s_{nk}\le e$; then $\sum_{i<t}s_i/s_t\ge n\,s_{t-n}/s_t\ge n/e$.

**Corollary `coro:error-bound`** [947-962]. Under `ass:convex`, `ass:bounded`, for any $D\ge d_0$, let $L_D:=\max_{x\in\mathcal X:\|x-x_0\|\le D}\ell(x)$. For all $\delta\in(0,1)$ and $\tau\in\arg\max_{t\le T}\sum_{i<\tau}\bar r_i/\bar r_t$ (as printed), with probability $\ge1-\delta-\mathbb P(\bar r_T>D)$, the DoG iterates satisfy
$$f(\bar x_\tau)-f_\star=O\Big(\frac{D\sqrt{G_{\tau-1}\theta_{\tau,\delta}+L_D^2\theta_{\tau,\delta}^2}}{T}\log_+\frac{D}{r_\epsilon}\Big)=O\Big(\frac{DL_D}{\sqrt T}\theta_{\tau,\delta}\log_+\frac{D}{r_\epsilon}\Big).$$
Proof [2748-2753]: if $T>2\log_+(\bar r_T/r_\epsilon)$ combine Prop `prop:error-bound` and Lemma `lem:bound-a-ratios` with $s_t=\bar r_t$ ($\bar r_T\le D\Rightarrow\bar\ell_T\le L_D$); corner case $T\le2\log_+(\bar r_T/r_\epsilon)$ uses $f(\bar x_\tau)-f_\star\le O(L\bar d_\tau)\le O(L(\bar r_\tau+d_0))$.
Paper's remarks [966-969]: if $\bar r_T\le3d_0$ then $\bar\ell_T\le L_\star$ and $G'_t=G_t\le L_\star^2T$, giving $O\big(\frac{d_0L_\star}{\sqrt T}\theta_{T,\delta}\log\frac{\bar r_T}{r_\epsilon}\big)$, "minimax optimal up to a term double-logarithmic in $T$ and logarithmic in $1/r_\epsilon$" [967]. In practice $\bar r_t$ "increases rapidly for $t_0<1000$ steps and then plateaus" (Fig. `fig:rbar`), so $\bar r_i/\bar r_t\ge1/10$ for most of the run and $\sum_{i<t}\bar r_i/\bar r_t\ge t/10-t_0$, giving $O\big(\frac{d_0L_\star}{\sqrt{T-t_0}}\theta_{T,\delta}\big)$ [969] (the text says "substituting back into Prop `prop:distance-bound`"; see 9a-2).

**DoG can run wild** [974-977, 2754-2796]. Variant of Nemirovski's function on $\mathbb R^m$: $f(x)=\max_{i\le m}\max\{[x]_i,-\frac1{\sqrt m}[x]_i\}$ with $[x_0]_i=10r_\epsilon/\sqrt m$ for all $i$ (so $d_0=10r_\epsilon>r_\epsilon$) [2757-2760]. The paper states DoG gives $\bar r_T/d_0=\sqrt T/10$ for all $T\le m$ [2761], with iterates `eq:xk` [2778-2783]: $[x_k]_j=10r_\epsilon/\sqrt m-r_\epsilon$ for $j<k$, $10r_\epsilon/\sqrt m$ for $j\ge k$; subgradient $\nabla f(x)=e_{i(x)}$ if $x_{i(x)}>0$ and $-\frac1{\sqrt m}e_{i(x)}$ otherwise, $i(x)=\min\arg\max_i\{[x]_i,-[x]_i/\sqrt m\}$ [2766-2775]. Proof by induction [2785-2796]: $\nabla f(x_k)=e_k$, "therefore $G_n=n$ so that $\eta_n=r_\epsilon\sqrt n/\sqrt n=r_\epsilon$" (see 9a-5).

**Proposition `prop:distance-bound` (iterate stability of T-DoG)** [993-996]. Suppose `ass:convex`, `ass:bounded` hold and $r_\epsilon\le3d_0$. For any $\delta\in(0,1)$, $T\in\mathbb N$, the iterations of T-DoG satisfy $\mathbb P(\bar r_T>3d_0)\le\delta$.
- Noiseless proof [1007-1026]: $\langle g_k,x_k-x_\star\rangle\ge f(x_k)-f_\star\ge0$ gives $d_{k+1}^2-d_k^2\le\eta_k^2\|g_k\|^2$; assuming by induction $\bar r_t\le3d_0$, $d_{t+1}^2-d_0^2\le\bar r_t^2\sum_{k\le t}\|g_k\|^2/G'_k\le\frac{\bar r_t^2}{8^4}\sum_k\frac{G_k-G_{k-1}}{(G_k+\bar\ell_k^2)\log_+^2\frac{G_k+\bar\ell_k^2}{\bar\ell_0^2}}\le\frac{\bar r_t^2}{8^4}\le\frac{9d_0^2}{8^4}$ (using Lemma `lem:bound-a-k-infinite-sum` with $a_k=G_k+\bar\ell_k^2$), so $d_{t+1}\le2d_0$ and $r_{t+1}\le d_{t+1}+d_0\le3d_0$. "This proof ignored the $\theta$ term... not necessary in the noiseless case" [1025].
- Stochastic proof [2802-2923]: define the stopping time $\mathcal T_{\mathrm{out}}$ and truncated steps $\tilde\eta_k$ [2808-2814]. Lemma `lem:properties-of-T-DoG` [2817-2835]: (i) $\tilde\eta_t\in\sigma(g_0,\dots,g_{t-1})$; (ii) $|\tilde\eta_t\langle\gamma,x_t-x_\star\rangle|\le\frac{6d_0^2}{8^2\theta_{T,\delta}}$ for $\gamma\in\{g_t,\nabla f(x_t),\Delta_t\}$; (iii) $\sum_{k\le t}\tilde\eta_k^2\|g_k\|^2\le\frac{9d_0^2}{8^4\theta_{T,\delta}}$; (iv) $\sum_{k\le t}(\tilde\eta_k\langle g_k,x_k-x_\star\rangle)^2\le\frac{12^2d_0^4}{8^4\theta_{T,\delta}}$. Lemma `lem:distance-concentration` [2874-2881]: $\mathbb P(\exists t\le T:\sum_{k<t}\tilde\eta_k\langle\Delta_k,x_\star-x_k\rangle>d_0^2)\le\delta$ (martingale concentration, Cor `cor:kickass-mg-concentration-2`). Lemma `lem:distance-bound-conclusion` [2904-2906]: if $\sum_{k<t}\tilde\eta_k\langle\Delta_k,x_\star-x_k\rangle\le d_0^2$ for all $t\le T$, then $\mathcal T_{\mathrm{out}}>T$ (induction using $d_{k+1}^2-d_k^2\le\eta_k^2\|g_k\|^2+2\eta_k\langle\Delta_k,x_\star-x_k\rangle$ [2911] and (iii), concluding $d_t^2\le4d_0^2$, $r_t\le3d_0$ [2920]). Proposition follows [2923].

**Theorem `thm:final-bound` (T-DoG rate)** [1035-1045]. Under `ass:convex`, `ass:bounded`, for $\delta\in(0,\frac12)$, $T\in\mathbb N$, $T$ iterations of T-DoG with $r_\epsilon\le3d_0$: for $\tau\in\arg\max_{t\le T}\sum_{i<\tau}\bar r_i/\bar r_t$ (as printed), w.p. $\ge1-2\delta$,
$$f(\bar x_\tau)-f_\star=O\Big(c_{\delta,r_\epsilon,T}\frac{d_0\sqrt{G_{\tau-1}+L_\star^2}}{T}\Big)=O\Big(c_{\delta,r_\epsilon,T}\frac{d_0L_\star}{\sqrt T}\Big),$$
$$c_{\delta,r_\epsilon,T}=\log_+\!\Big(T\frac{d_0L_\star}{f(x_0)-f_\star}\Big)\log_+\!\Big(\frac{d_0}{r_\epsilon}\Big)\log\Big(\frac{\log_+(T)}{\delta}\Big).$$
Proof [1047-1049]: Cor `coro:error-bound` + Prop `prop:distance-bound` + the T-DoG definition; $\bar\ell_0\ge\|\nabla f(x_0)\|\ge(f(x_0)-f_\star)/d_0$ and $\bar r_T\le3d_0\Rightarrow\bar\ell_T\le L_\star$, so $\log_+(1+T\bar\ell_T^2/\bar\ell_0^2)=O(\log_+(Td_0L_\star/(f(x_0)-f_\star)))$. The paper's comment [1051]: "optimal... up to logarithmic factors"; first parameter-free method "that does not require the stochastic gradients to be uniformly bounded", and the T-DoG formula "does not require advance knowledge of $L_\star$".

**Proposition `prop:error-bound-unweighted`** [3020-3032] (unweighted average $\hat x_t:=\frac1t\sum_{i=0}^{t-1}x_i$ [3016]). For $\delta\in(0,1)$, $L>0$, under `ass:convex`, `ass:bounded`, with probability $\ge1-\delta-\mathbb P(\bar\ell_T>L)$, after $T$ iterations of any DoG-like algorithm
$$f(\hat x_T)-f(x_\star)=O\Big(\frac{(d_0\log_+\frac{\bar r_T}{r_\epsilon}+\bar r_t)\sqrt{G'_{T-1}+G_{T-1}\theta_{T,\delta}+L^2\theta_{T,\delta}^2}}{T}\Big)$$
(eq `eq:unweighted-error-bound`; "$\bar r_t$" as printed, see 9a-8). Noiseless (probability 1) [3027-3031]: $f(\hat x_T)-f(x_\star)\le\frac1T\sum_{t<T}f(x_t)-f(x_\star)=O\big(\frac{(d_0\log_+\frac{\bar r_T}{r_\epsilon}+\bar r_T)\sqrt{G'_{T-1}}}{T}\big)$. Proof idea [3035-3087]: times $\tau_i=\min\{\min\{i\mid\bar r_i\ge2\bar r_{\tau_{i-1}}\},T\}$ (doubling epochs of $\bar r$), $K\le1+\log_2\frac{\bar r_T}{r_\epsilon}$; apply the Lemma `lem:bound-empirical-error` argument and Lemma `lem:bound-generalization-error` on each epoch; use $\bar r_{t+1}\le\bar r_t(1+\|g_t\|/\sqrt{G_t'})\le2\bar r_t$ [3073-3075]; $\sum_k\bar r_{\tau_k}=O(\bar r_T)$. Consequence [3091-3106]: if $\nabla f$ is $S$-Lipschitz and noiseless ($g_i=\nabla f(x_i)$), $G_{T-1}\le2S\sum_t[f(x_t)-f(x_\star)]$ gives a $1/T$ rate: $f(\hat x_T)-f(x_\star)\le O\big(\frac{S(d_0\log_+\frac{\bar r_T}{r_\epsilon}+\bar r_T)^2}{T}\big)$.

**Auxiliary lemmas** (appendix C "Useful Algebraic Facts" [2432], all proofs short):
- `lem:adagrad-algebra` [2456]: nonnegative nondecreasing $a_0,\dots,a_t$: $\sum_{k=1}^t\frac{a_k-a_{k-1}}{\sqrt{a_k}}\le2(\sqrt{a_t}-\sqrt{a_0})$.
- `lem:many-sequences-nondecreasing` [2472]: $a_1,\dots,a_T$ nonnegative nondecreasing, $b_i\in\mathbb R$: $|\sum_{i=1}^ta_ib_i|\le2a_t\max_{i\le t}|\sum_{j=1}^ib_j|$.
- `lem:bound-a-k-infinite-sum` [2535]: $a_{-1},a_0,\dots,a_t$ nondecreasing nonnegative: $\sum_{k=0}^t\frac{a_k-a_{k-1}}{a_k\log_+^2(a_k/a_{-1})}\le1$ (via $\int_1^\infty\frac{d\alpha}{\alpha\log_+^2\alpha}=1$).
- Least-squares illustration [2972-3008]: for $\mathcal G(x)=(\langle a,x\rangle-b)a$, $\|a\|\le A$, $|b|\le B$, $x_0=0$: $\ell(x)=A\|x\|+B$ [2981]; T-DoG guarantee $\tilde O\big(\frac{A\|x_\star\|^2+B\|x_\star\|}{\sqrt T}\big)$ (eq `eq:ls-tdog-optgap-bound` [2987]) versus $\tilde O\big(\frac{AD\|x_\star\|+B\|x_\star\|}{\sqrt T}\big)$ for earlier parameter-free methods on a ball of radius $D\ge\|x_\star\|$ (eq `eq:ls-prev-optgap-bound` [3003]).

## 6. Derivation logic / heuristics

1. [644-652] Start from Carmon-Hinder (2022): for $T$ fixed-step SGD iterations with $\eta=c\cdot\frac{\max_{k\le T}\|x_k-x_0\|}{\sqrt{\sum_{k\le T}\|g_k\|^2}}$ (eq `eq:making-sgd-parameter-free` [645-649]), $c\in(0,1)$, the averaged iterate's excess loss is within a factor $\frac1{c(1-c^2)}$ of the worst-case optimal bound of perfectly tuned SGD (non-stochastic case, [Prop 1]; "qualitatively similar" w.h.p. in the stochastic case, [Prop 3], footnote [650]).
2. The condition is implicit (checkable only after the run). Making it explicit at every step gives $\eta_t$ for $c=1$ = DoG [652]. Reason for $c=1$: "the threshold under which a solution to the implicit equation yields an optimal rate"; so $1$ is expected to be close to the highest stable $c$, hence best performance; verified empirically in Section 7 [652-654].
3. The weighted average (weights $\bar r_k$) "factors out the increasing portion of the step size", bypassing the usual difficulty of analysing increasing adaptive step sizes; the bound is proportional to $\bar r_t\bar d_t$ instead of $\bar d_t^2$ so that $\bar r_t$ "cancels" when dividing by $\sum_{k<t}\bar r_k$ [838].
4. T-DoG makes the step smaller by polylogarithmic factors so that stability holds [977, 982].
5. L-DoG: "Neural models... often benefit from using a per-parameter or per-layer step sizes", hence apply the formula per layer [1100-1102]; no guarantee.
6. $r_\epsilon$ choice: "particular choice... does not matter as long as it is sufficiently small relative to the distance between the weight initialization $x_0$ and the optimum"; hence $r_\epsilon=\alpha(1+\|x_0\|)$ [1177].
7. Related-work remark [1508]: LARS, LAMB, Adafactor, Fromage "use the norm of neural network weights to scale the step size"; DoG uses the distance from initialization instead, "crucial in making DoG parameter-free".
8. D-Adaptation comparison [1503-1505, 3625-3629]: PFDA (Algorithm 1 of D-Adaptation) has iterates $x_t=x_0-\frac1{\sqrt{G_t}}\sum_{i\le t}q_ig_i$ ($G_t=\sum_{i\le t}\|g_i\|^2$, $q_i$ a lower bound on distance); DoG's iterates are $x_t=x_0-\sum_{i\le t}\frac{\bar r_i}{\sqrt{G_i}}g_i$. Both $d_t$ (PFDA) and $\bar r_t$ lower-bound (a constant times) the distance to optimality, but only DoG approximates $\eta_\star=\frac{\|x_0-x_\star\|}{\sqrt{G_t}}$; PFDA approximates the optimal step for dual averaging. "The dual averaging prescription of putting the factor $1/\sqrt{G_t}$ outside the summation... likely hurts performance in practice"; the practical D-adapt SGD/Adam "have no theoretical guarantees".

## 7. Empirical claims

Setup [1108-1123]: fine-tuning testbed; 80 model/task pairs (8 NLU tasks + SQuAD for RoBERTa-base and T5-base; 12 VTAB tasks for VGG11, ResNet50, DenseNet121, ViT-B/32 (ImageNet-21K), ConvNeXt-T) [1128-1158]; 23 tasks and 8 models total per the intro [623]; cosine annealing (+warmup for language) and a sweep over the peak LR for SGD/Adam; polynomial averaging $\gamma=8$ for all; best checkpoint (averaged or not) selected; 5 seeds; no weight decay [1119-1123].

- **Fig. `fig:1`** [562]: CIFAR-100, logistic regression on last-layer features of pretrained ViT-B/32 (convex) and end-to-end fine-tuning. $\eta_t$ increases rapidly (log-scale $x$-axis) and stabilizes near the optimal SGD step with little dependence on $r_\epsilon$; test error on par with carefully tuned SGD over orders of magnitude of $r_\epsilon$ [593-595].
- **Main comparison** [1207-1228]: DoG performs similarly to well-tuned SGD in 79 of 80 model/task combinations; the exception is T5-base on CoLA ("behaves erratically", smaller $r_\epsilon$ alleviates) [1220-1222]. No good default LR for SGD or Adam across models [1210]. DoG close to instance-tuned SGD (5-7x more compute) [1224]; Adam better for ResNet50 and ConvNeXt-T; hypothesis: Adam's per-parameter steps and momentum [1226]. L-DoG "has positive median RED for all models, and narrows the gap" to Adam [1226].
- **Equalized compute** [3419-3430]: Adam/SGD run at ~20% of the step budget (28% of the budget for language including warmup, footnote [3422]); DoG then outperforms model-tuned SGD almost always and often instance-tuned SGD; L-DoG closes most of the gap to Adam (Fig. `fig:bisection` [3443]).
- **Sensitivity to $r_\epsilon$** [1284-1288, 3463-3478]: for 7 of 8 model/task combinations DoG is robust to $r_\epsilon$ as long as it is small enough; ResNet50 on CIFAR-100 is the exception (smaller $r_\epsilon$ lowers accuracy); hypothesis: scale invariance from batch normalization makes many step sizes "look" like solutions to the implicit equation; evidence [3475-3478]: fine-tuning ResNet50 with BN disabled (eval mode) removes the sensitivity (Fig. `fig:no-bn`), at a slight cost in generalization. Complementary diagnostic: $\eta_t$ vs $\eta_0=r_\epsilon/\|g_0\|$ for $t\in\{2,10,100,1000\}$; $\eta_t$ converges within 1000 steps to a value near the optimal SGD LR, mostly independent of $\eta_0$ if small; exceptions dSprites-Ori, CIFAR-100, SVHN with ResNet50 (Fig. `fig:eta-sensitivity` [3398], [3471-3475]). "Improving DoG to be more robust in the presence of normalization layers in general and batch normalization in particular is an important direction" [3478, 1515].
- **Sensitivity to base LR $c$** [1294-1297]: expected optimum near $c=1$, unstable for $c>1$, slower for $c<1$; values near 1 perform well for all models; smaller $c$ is worse in some models (mainly ResNet50, RoBERTa-b), "indicating T-DoG would not work well in practice"; larger $c$ diverges in 6 of 8 cases; "useful range for $c$ is very narrow (about [0.5, 1.5])".
- **CoLA/T5** [3452-3457, Fig. `fig:cola` [3567]]: DoG with $r_\epsilon=10^{-6}(1+\|x_0\|)$ failed on T5-b/CoLA; lower $r_\epsilon$ helps but some seeds still fail; L-DoG consistent across a large range of $r_\epsilon$ (3 seeds).
- **Convex (linear probes)** [1350-1356]: model-tuned SGD on par or worse than DoG; instance-tuned SGD gains RED well under 1%.
- **ImageNet fine-tune** (CLIP ViT-B/32, 25K steps, batch 512, no warmup or clipping, random head) [1398-1399, 3228-3235]. Table `table:imagenet` [1367-1397] (top-1 val acc, w/o averaging / with averaging):

| Algorithm | LR | w/o avg | with avg |
|---|---|---|---|
| SGD | 1e-03 | 60.70% | 60.49% |
| SGD | 3e-03 | 73.62% | 73.54% |
| SGD | 1e-02 | 76.82% | 76.80% |
| SGD | 3e-02 | 77.51% | 77.54% |
| SGD | 1e-01 | 75.73% | 75.71% |
| DoG | - | 74.78% | 77.22% |
| AdamW | 1e-05 | 78.23% | 78.25% |
| AdamW | 3e-05 | 79.04% | 79.01% |
| AdamW | 1e-04 | 75.02% | 74.97% |
| L-DoG | - | 78.20% | **80.12%** |

  AdamW: weight decay 0.1, cosine; SGD and DoG/L-DoG weight decay 0 [3231-3235].
- **CIFAR-10 from scratch** (Wide ResNet 28-10, 200 epochs, batch 128, weight decay 0.0005, random crop+flip, SGD with cosine and (when applicable) Nesterov momentum) [1460-1461, 3238-3240]. Table `table:from-scratch` [1407-1457] ($\dagger$ = standard configuration, Cubuk et al. 2019):

| Algorithm | LR | w/o avg | with avg |
|---|---|---|---|
| SGD | 0.1 | 94.9% | 94.9% |
| SGD | 0.3 | 95.8% | 95.6% |
| SGD | 1 | **96.4%** | 84.4% |
| SGD | 3 | 95.9% | 21.7% |
| SGD | 10 | 10.0% | 10.0% |
| SGD w/ mom. 0.9 | 0.01 | 95.0% | 95.1% |
| SGD w/ mom. 0.9 | 0.03 | 95.8% | 95.7% |
| SGD w/ mom. 0.9 | 0.1 ($\dagger$) | 96.3% (underlined) | 88.5% |
| SGD w/ mom. 0.9 | 0.3 | 95.8% | 27.5% |
| SGD w/ mom. 0.9 | 1 | 42.0% | 63.4% |
| DoG | - | 85.2% | **96.4%** |
| Adam | 3e-05 | 91.1% | 91.1% |
| Adam | 1e-04 | 94.0% | 94.0% |
| Adam | 3e-04 | 93.5% | 93.8% |
| Adam | 1e-03 | 91.4% | 91.6% |
| L-DoG | - | 83.2% | 93.5% |

  Text: DoG "on par with the canonical prescription" of SGD momentum 0.9 / LR 0.1; Adam poorer; L-DoG 0.5 point worse than tuned Adam, "perhaps due to not reaching convergence" [1461]. For DoG and L-DoG without averaging the final-iterate accuracy is 85.2% and 83.2%; the averaged iterate is what reaches 96.4% / 93.5%.
- **Comparison to other tuning-free methods** [1474-1476, 3598-3632]: "DoG and L-DoG provide better performance on most tasks and on average". SPS (Loizou et al., $c=0.2$, $\tau=2$, initial step 1.0 for vision, 0.01 for language since 1.0 diverged): DoG outperforms SPS in 22 of 34 task/model pairs, by 2.3 points on average; L-DoG 24 of 34, 5.3 points [3609]. D-adapt SGD (code of Defazio-Mishchenko): DoG better in 24 of 34, 1.9 points on average; L-DoG 30 of 34, 4.9 points; D-adapt Adam "less stable": DoG better in 26 of 34 (10.8 points), L-DoG 27 (13.8 points) [3618-3621]. COCOB (default $\alpha=100$ failed on transformers, $\alpha$ set to 10% of the steps): DoG mostly better; COCOB with default parameters slightly better than DoG on ResNet50 [3632]. Bisection (Carmon-Hinder) would need 4-5 SGD runs, hence at best like instance-tuned SGD [3603-3605]. Averages per model and optimizer (tables `table:language-comp-results`, `table:vision-comp-results` [3635-3674], data in `tables/data/language_comp_results.txt`, `vision_comp_results.txt`; the "Avg." column, mean over tasks; per-task entries are in those files):

| Model | D-Adapt (Adam) | D-Adapt (SGD) | SPS | COCOB | DoG | L-DoG |
|---|---|---|---|---|---|---|
| RoBERTa-b (6 tasks) | 47.28 | 83.32 | 77.70 | 53.25 | 85.28 | 85.72 |
| T5-b (6 tasks) | 68.92 | 72.88 | 81.82 | 84.60 | 76.60 | 85.63 |
| ResNet50 (12 tasks) | 83.58 | 84.97 | 84.89 | 84.33 | 85.02 | 86.29 |
| ViT-B/32 (12 tasks) | 78.92 | 82.82 | 80.01 | 79.94 | 85.22 | 87.82 |

  (Language task columns CoLA, MRPC, QNLI, RTE, SQuAD, SST-2; vision: Caltech101, CIFAR-100, Clevr-Dist, DMLab, dSprites-Ori, DTD, Flowers102, Pets, Resisc45, Retinopathy, Sun397, SVHN.) Caption notes [3635, 3655]: SPS RTE on RoBERTa-b diverged in 3 of 5 runs; DoG $r_\epsilon=10^{-6}(1+\|x_0\|)$, L-DoG $10^{-8}(1+\|x_0\|)$ for language, $10^{-4}(1+\|x_0\|)$ for vision.
- Main tuned-baseline tables `table:language-results`, `table:vision-results` [3348, 3369] (data in `tables/data/language_results.txt`, `vision_results.txt`) hold the Adam and SGD LR grids per model and per-task mean (std); not transcribed.
- **$\bar r_t$ growth** [3575-3576, Fig. `fig:rbar` [3584]]: $\bar r_t$ "grows very rapidly and then approximately plateaus", so $\sum_{i\le t}\bar r_i/\bar r_t$ grows roughly linearly in $t$.

Limitations the paper states [1514-1516]: combining DoG with momentum, per-parameter steps and annealing is open ("both theoretical and practical"); sensitivity to $r_\epsilon$ in some settings (batch normalization); training from scratch is mostly unexplored.

## 8. Reference code pointers

- Official PyTorch implementation of DoG, L-DoG and polynomial averaging, a subclass of `torch.optim.Optimizer`: https://github.com/formll/dog [540, 3123]. Not in `references/papers/`; the paper contains no code or pseudocode.
- Baselines' code: SPS https://github.com/IssamLaradji/sps [3609]; D-adaptation https://github.com/facebookresearch/dadaptation [3618]; COCOB https://github.com/bremen79/parameterfree [3632]; vision training scripts from `timm` (Wightman) [3118], language from `transformers` [3116].
- Fig. 1 setup [3226]: SGD with cosine annealing, no warmup, both algorithms use polynomial averaging, test performance reported on the best checkpoint selected on a validation set.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. VERIFIED (typo). $G_t:=\sum_{k=0}^t\|g_t\|^2$ [717] has the summand indexed by $t$, not $k$. Elsewhere $G_k=\sum_{i\le k}\|g_i\|^2$ [836] and $\|g_k\|^2=G_k-G_{k-1}$ [1016].
2. VERIFIED (wrong reference). "Substituting back into Prop `prop:distance-bound`, we get that $\bar x_T$ is $O(\cdot)$ suboptimal" [969]: `prop:distance-bound` is the iterate-stability proposition [993]; the optimality-gap statement is `prop:error-bound` [897].
3. VERIFIED (duplicated line). The sentence "Assuming by induction that $\bar r_t\le3d_0$ and telescoping yields $d_{k+1}^2-d_k^2\le\eta_k^2\|g_k\|^2$" appears twice [1010-1011].
4. VERIFIED (inconsistent exponent of $\theta$ inside T-DoG proofs). The definition [985] has $8^4\theta_{T,\delta}^2$, and [2840] uses $G_t'\ge4^28^4\ell^2(x_t)\theta_{T,\delta}^2$, but the inequalities after (i) in [2851-2857] use $G_k'\ge8^4\theta_{T,\delta}(\cdots)$ with $\theta$ to the first power, yielding $\frac{9d_0^2}{8^4\theta}$. Since $\theta_{T,\delta}\ge\log60>1$ the stated inequality still holds with the squared $\theta$, so the conclusion is unaffected. Also [2857] writes $\log_+^2\big(\frac{\sum_{i\le t}\bar\ell_t^2}{\bar\ell_0^2}\big)$ where the definition has $\log_+^2(1+\frac{t\bar\ell_t^2}{\bar\ell_0^2})$ [985], and [2920] writes $\frac{9^2}{8^4\theta}d_0^2\le d_0^2$ where [2831] has $\frac{9d_0^2}{8^4\theta}$.
5. VERIFIED (off-by-one in the divergence example). With the paper's own definitions, $G_n=\sum_{k=0}^n\|g_k\|^2=n+1$ when $\nabla f(x_k)=e_k$ for $k\le n$, not "$G_n=n$" [2789]; the claimed $\eta_n=\bar r_n/\sqrt{G_n}=r_\epsilon$ and $\bar r_k=\sqrt k\,r_\epsilon$ [2784] therefore do not hold exactly. Recomputed under the paper's definitions: $\eta_0=r_\epsilon$ (so $r_1=r_\epsilon$) and $\eta_n=\bar r_n/\sqrt{n+1}$ with $\bar r_n=r_n$ for $n\ge1$, so $r_{n+1}^2=r_n^2(1+\frac1{n+1})$, i.e. $r_n=r_\epsilon\sqrt{(n+1)/2}$ for $n\ge1$ (my computation; assumes $m$ large enough that the subgradient choice $e_k$ stays valid). Equivalently $\eta_0=r_\epsilon$ and $\eta_n=r_\epsilon/\sqrt2$ for $n\ge1$. The qualitative claim $\bar r_T/d_0\to\infty$ (growth $\propto\sqrt T$) survives with a different constant ($\sqrt{T+1}/(10\sqrt2)$ instead of $\sqrt T/10$); the displayed iterates `eq:xk` [2778-2783] (all earlier coordinates moved by exactly $r_\epsilon$) are not exact either.
6. SUSPECTED (formula differs between the compiled and ICML-only text). T-DoG as compiled has $\log_+^2(1+\frac{t\bar\ell_t^2}{\bar\ell_0^2})$ [985]; the ICML-only appendix describes "the arXiv version" with $\log_+^2(\frac{t\bar\ell_t^2}{\bar\ell_0^2})$ (no "1+") [2421]. Since $\log_+(z)=1+\log z$ would be $\le0$ for tiny $z$, the "1+" version is the sensible one; the not-compiled text is the odd one.
7. VERIFIED (typos in the algebraic lemma). Lemma `lem:bound-a-k-infinite-sum`: "Recall that $\log_+(z):=1+\log(t)$" [2533] should read $1+\log(z)$; the integral limits $a_{k-1}/a_0$ [2546] should be $a_{k-1}/a_{-1}$ (as in the next equality $\int_1^{a_t/a_{-1}}$).
8. VERIFIED (typos in unweighted-average proposition). Eq `eq:unweighted-error-bound` has $\bar r_t$ [3024] where the bound is for $T$ ($\bar r_T$ in the noiseless version [3030]); the label `eq:unweighted-error-bound-noiseless` is used twice [3027, 3036]; the epoch sum is written $\sum[f(x_k)-f(x_\star)]$ with index $k$ for $t$ [3058, 3080].
9. VERIFIED (inconsistent constant). In Lemma `lem:distance-concentration` [2884] "$c=\frac{24d_0^2}{8^4\theta_{T,\delta}}$" is used as the almost-sure bound on $|X_t|$, but eq `eq:eta-prob1-bound` [2828] gives $\frac{6d_0^2}{8^2\theta_{T,\delta}}$ (equal to $\frac{384d_0^2}{8^4\theta_{T,\delta}}$) and the next display [2897] uses $\frac{6\theta_{t,\delta}d_0^2}{8^2\theta_{T,\delta}}$. The final bound $\le d_0^2$ checks out with $6/8^2$ ($4d_0^2\sqrt{(144+36)/8^4}\approx0.84d_0^2$, my computation), not with $24/8^4$ as the bound on $|X_t|$.
10. SUSPECTED (omitted caveat). Lemma `lem:bound-a-ratios`'s proof [2436-2452] divides by $K=\lceil\log(s_T/s_0)\rceil$, which is $0$ when $s_T=s_0$; the corner case is not treated (the statement is trivial there since $\log_+=1$ and $\sum_{i<t}s_i/s_t=t$).
11. VERIFIED (notation). [987] redefines $\theta_{t,\delta}:=\log\big(\frac{\log(6t)}{\delta}\big)$, dropping the factor 60 of [743]; [986] writes $\max_{i\le t}\ell(x)$ without the index $i$ on $x$.
12. SUSPECTED (counts). The intro says 23 tasks and 8 architectures [623], Section 4 says "over 20 tasks and 7 model architecture" [1095], and the results say "79 out of the 80 model/task combinations" [1220]. The lists in the paper give 8 GLUE tasks + SQuAD = 9 language tasks × 2 models (RoBERTa-b, T5-b) = 18 pairs and 12 VTAB tasks × 5 models = 60 pairs, i.e. 78 pairs and 21 tasks [1128-1158]. (CLIP-ImageNet and CIFAR-10-from-scratch would bring the task count to 23.)

### 9b. Discrepancies between this paper and our files

Compared files: `docs/research/prodigy.md` (the only note naming DoG with content), `docs/research/param_free_reliability.md`, the engine (`tensor_engine/torch_optim.py`, `tensor_engine/walk.py`), `docs/todo.md`, `docs/findings.md`. `tests/references.py` records no DoG rules (grep: no match).

1. Engine step-size rule vs DoG's. `torch_optim.py:78-90` (docstring) and `torch_optim.py:362`: $\eta_t=r_{\max}/\mathrm{walk}(t+1)$ with $r_{\max}$ the largest RMS angle moved from init and $\mathrm{walk}(t)$ the derived pure-noise walk, in angle units, one global angle, sphere parameters only. The paper's rule is [582]: $\bar r_t/\sqrt{\sum_{i\le t}\|g_i\|^2}$ (Euclidean distance, empirical gradient energy in the denominator) [also first step $r_\epsilon/\|g_0\|$ [585]]. These are different algorithms sharing the numerator idea (max distance from init). `CLAUDE.md` ("angle-space DoG") and `todo.md:510-518` compare levels "above DoG's" without saying that the denominator is the derived noise walk rather than the paper's gradient-norm sum. A precision point, not an error.
2. $r_\epsilon$ insensitivity. `torch_optim.py:84` says the starting angle $r_\epsilon$ is "insensitive over ~10x" (default `r_eps=1e-2` rad, `torch_optim.py:134`); `todo.md:575` says the earlier "insensitive over 10x" refers to final loss and that DoG's onset time depends on it (t0 70 to 320 for 10x to 0.1x). The paper claims final-performance insensitivity across several orders of magnitude for 7 of 8 model/task pairs [1288] and recommends $r_\epsilon=\alpha(1+\|x_0\|)$ with $\alpha\in\{10^{-4},10^{-6},10^{-8}\}$ [1177]; its explicit exception is scale-invariant (batch-normalized) networks [1288, 3475], which is the situation of the engine's sphere weights. The paper offers no analysis of onset time.
3. Averaging. `torch_optim.py:380` uses weight $c=(r+1)/(t+r)$ with default `average_power=8.0` (`torch_optim.py:134`); the paper's polynomial decay averaging [3218] is $\frac{1+\gamma}{t+\gamma}$ with $\gamma=8$, untuned [3221]. Consistent (same formula, $\gamma=r$). The engine additionally re-projects the average to the sphere (`_retract_like`), which the paper does not have.
4. Global vs per-layer. Paper: L-DoG applies the formula per parameter tensor and "has no guarantees" [1102-1104]; it beat DoG in most comparisons (e.g. ViT-B/32 average 87.82 vs 85.22 on the compared tasks, [3669-3673]). `CLAUDE.md` ("Planned architecture", `parameter_free`) and `torch_optim.py:78-82` use one global angle for all sphere matrices plus fixed engine ratios. `docs/research/prodigy.md:198` says "The authors compare to L-DoG (layer-wise DoG) and find no consistent winner" — that is the Prodigy paper's statement [Prodigy 337], not this paper's; this paper finds L-DoG better in median RED for every model [1226].
5. $c>1$. `findings.md:123` and `todo.md:509-510` report best post-switch levels 1.4-2x above DoG's. The paper's $c$-ablation says $c>1$ diverges in 6 of 8 cases and the useful range is about [0.5, 1.5] [1296-1297]; these concern different quantities (engine's anytime level after the confinement switch vs the fixed multiplier on DoG's SGD step), so no direct conflict, but the paper's reason for $c=1$ [652] (threshold of the implicit equation) is specific to unannealed SGD.
6. `docs/research/prodigy.md:181-182` says "D-Adaptation, DoG, Prodigy are exponentially bounded". The Prodigy paper proves this for DoG with a modified step $\bar r_k/\sqrt{G^2+\sum\|g_i\|^2}$ [Prodigy 1040], not the DoG formula [582]; the property still holds for DoG since $\bar r_{t+1}\le2\bar r_t$ [3073-3075].
7. `docs/research/param_free_reliability.md`: statements about DoG there (reliability 0.49, gap 9.9, `param_free_reliability.md:123`) are results of a different paper (Pang et al.) and cannot be checked against this one; the note's description "DoG-like $\bar r/\sqrt v$" (`:97-98`) matches [582].
