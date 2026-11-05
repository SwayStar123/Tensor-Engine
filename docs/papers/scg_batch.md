# On the Role of Batch Size in Stochastic Conditional Gradient Methods
arXiv 2603.21191v2 · Rustem Islamov, Roman Machacek, Aurelien Lucchi, Antonio Silveti-Falls, Eduard Gorbunov, Volkan Cevher (ICML 2026) · source: references/papers/scg_batch/main_arxiv.tex (the only `\documentclass` file; it `\input`s `macros.tex` [main:3], notation and proof macros only)

Anchor convention: `[main:N]` = `main_arxiv.tex:N`. Statements are identified by `\label` (theorem numbers are not in the TeX). Notation clash: the paper's $D$ is **model size** [main:379] (tokens are $T$), $\rho$ is the norm-equivalence constant, $\eta$ the radius, $\beta$ the Frank–Wolfe stepsize, $\alpha$ the momentum weight, $\mu$ the KL constant. `docs/research/scion_lmo.md` uses $\gamma$ (step), $\rho$ (radius), $\mu$ (decay); the engine's $D$ is tokens.

Fitted vs derived, at a glance:

| item | status |
|---|---|
| Theorem `thm:str_decay_mu_kl_expectation_no_restarts`, Corollary `cor:best_eps` | derived (proof; in expectation; sufficient parameter choice, upper bound) |
| $BS\sim T^{2/3}$ (`eq:critical_batch_size`) | derived crossover of the Corollary's terms; picking the crossover over the rest of the flat regime is a stated preference (GPU utilisation) [main:335-348] |
| $\beta\sim1/K$, $\alpha=\text{Const}$ (`eq:BST`) | derived from the theorem's choices ($\beta=c/K$; $\alpha$ by algebra at the crossover) |
| square-root rule $BS\propto T^{1/2}$ (`eq:how_to_schedule_batch_size_LT`) | heuristic (match optimisation error to a $1/\sqrt T$ excess-risk rate) [main:1295-1302] |
| nonconvex $BS\propto\sqrt{D_1/D_0\cdots}$ (`eq:how_to_scale_batch_size_nonconvex`) | derived from a cited bound (Kovalev 2025, Cor. 2), not proved here [main:1648-1668] |
| $L,\mu,\rho$ and their laws (`eq:fitted_laws`) | measured proxies, then fitted shifted power laws [main:739-776, 1143-1286] |
| $\sigma^2=\sigma_\star^2/(BS)$ | assumed (A4); power-law fit $\lambda\approx0.9$ ($B$), $1.1$ ($S$) [main:242, 319] |
| $B_0,S_0,\beta_0$; $\alpha=0.1$; radii $50/3000$ | tuned by sweep; $\alpha$ default; radii inherited from Scion [main:516, 734-735, 1045, 1110] |

## 1. Scope and setting

- Optimizer: momentum stochastic conditional gradient (SCG, Frank–Wolfe with an LMO over a norm ball), e.g. Scion [main:57, 79]; analysis "in a general normed geometry", bounds "hold *in expectation*" [main:104-105].
- Axes: batch size $B$, sequence length $S$, token budget $T$; $K=T/(BS)$ updates [main:66-69]; model size enters only through measured constants $L,\mu,\rho$ [main:379].
- Claimed regimes at fixed $T$ [main:85-88]: (i) noise-dominated, larger $BS$ helps; (ii) error essentially independent of $BS$; (iii) large-batch, error grows with $BS$.
- Experiments: modded NanoGPT on FineWeb, Scion (Sign → Spectral → Sign), 124M and 1B [main:557, 1061-1126].
- No manifold (sphere / Stiefel / hypersphere) variant and no separate weight-decay coefficient anywhere in the TeX (see 9b.1).

## 2. Notation and definitions

- Problem $\min_{x\in\mathcal X}f(x)$; $\mathcal X$ carries the Euclidean $\|\cdot\|_2$ and a second norm $\|\cdot\|$; dual $\|x\|_*=\sup_{\|x'\|\le1}\langle x,x'\rangle$ [main:181-184].
- **Algorithm SCG** (`alg:spectral_gd_decay_fw`) [main:162-174]. Input $x_0,m_0\in\mathcal X$, $\alpha,\beta\in(0,1)$, $\eta>0$. For $k=0,\dots,K-1$: sample $\xi_k$; $m_{k+1}=(1-\alpha)m_k+\alpha g(x_k;\xi_k)$; $d_{k+1}=\arg\min_{d}\langle m_{k+1},d\rangle$ s.t. $\|d\|\le1$; $x_{k+1}=(1-\beta)x_k+\beta\eta d_{k+1}$.
- Roles as named in the paper: $\alpha$ "momentum parameter" [main:355, 379]; $\beta$ "Frank–Wolfe stepsize" [main:349]; $\eta$ "radii" [main:516, 557]. ($1-\alpha$ is the EMA coefficient, i.e. Adam's $\beta_1$: our reading.)
- **Algorithm uSCG** (`alg:spectral_gd_decay_fw_unconstrained`) [main:1630-1642]: same $m,d$; $x_{k+1}=x_k+\eta d_{k+1}$ (here $\eta$ is a step, not a radius); used only in the nonconvex remark [main:1645-1646].
- Scion norms [main:574-578]: $\|x\|=\max_\ell\|x_\ell\|_\ell$, $\|x\|_*=\sum_\ell\|x_\ell\|_{*,\ell}$, per-layer norms from Table 2 of Pethick et al.
- What the paper says about weight decay / learning rate (verbatim content, nothing more): "a Frank–Wolfe stepsize of this form is used in practice when employing decoupled weight decay" [main:353]; prior work "propose[s] to rescale the weight decay (equivalent of our Frank--Wolfe stepsize) following the square-root rule" [main:1307]; wang2024set "study hyperparameter transfer specifically for AdamW by identifying an EMA timescale induced by decoupled weight decay" [main:146]; Kovalev's trust-region method "with momentum and weight decay ... is equivalent to" SCG [main:288 footnote]; the transfer table's column is "FW Stepsize / LR" [main:405]; $\beta_1\approx\beta_0^\star$ is "also recommended by the $\mu$P literature, which advocates keeping the learning rate fixed" [main:494]. The paper never writes lr or weight decay as functions of $(\beta,\eta)$ (ours: 9b.2).
- TPP = tokens per parameter; fixed TPP means $T_1/T_0=D_1/D_0$ [main:379].

## 3. Assumptions

- **A1** (`asmp:smoothness`) [main:186-193]: $\|\nabla f(x)-\nabla f(x')\|_*\le L\|x-x'\|$ for all $x,x'\in\mathcal X$.
- **A2** (`asmp:norm_equiv`) [main:195-202]: $\|x\|_*\le\rho\|x\|_2$ for all $x$; "always exists by norm equivalence" in finite dimension.
- **A3** (`asmp:mu_kl`) [main:206-211]: $\|\nabla f(x)\|_*\ge\mu(f(x)-f^\star)$ **for all $x\in\mathcal X$**, $f^\star=\min_{\mathcal X}f$. Contrasted with PL $\|\nabla f\|_2^2\ge\mu(f-f^\star)$ (exponent differs) [main:215].
- **A4** (`asmp:bounded_variance`) [main:238-243]: unbiased $g(\cdot;\xi)$, $\mathbb E\|g(x;\xi)-\nabla f(x)\|_2^2\le\sigma^2$ for all $x$ (variance in $\ell_2$, converted by $\rho$); "Additionally, let $\sigma^2=\sigma_\star^2/(BS)$". $\sigma_\star^2$ assumed independent of model size [main:382-384].
- Where A3 is actually used or supported:
  - Lemma `lem:bound_x_mu_kl_no_restarts` [main:1350-1382]: with $2\|x_0\|\le\eta$, $\beta=c/K$, $K\ge2c$, every iterate has $\|x_k\|\le\eta-\frac\eta2e^{-3c/2}$; A3 enters the proof only at iterates [main:1496]. Remark [main:1475]: iterates are bounded by $\eta$; no assumption on $\arg\min f$ (existence or norm).
  - Bounded domain: "When $\mathcal X$ is bounded with diameter $R$ ..., $\zeta$-QC implies the $\mu$-KL condition with $\mu=\zeta/R$" [main:227-229].
  - Empirical check: linear fit "especially when the loss is below 5" [main:223, 231, 582]; slope by Huber regression [main:583].
- Schedule caveat (`rem:schedule`) [main:386-388]: the theory has constant $\beta=c/K$; experiments use constant-then-linear rampdown over the last 28%, $\beta$ = its max; constants and empirical optima are "tied to this schedule".

## 4. Rules

### 4.1 Theorem parameter choices (main text) [main:268-282]

$\beta=\mathcal O(1/K)$, $\eta=\tilde{\mathcal O}(1/\mu)$, $\alpha=\min\{1,\mathcal O((\varepsilon\mu)^2/(\rho\sigma)^2)\}$, $2\|x_0\|\le\eta$, $K=\max[\tilde{\mathcal O}(1),\tilde{\mathcal O}(\max\{\frac{L}{\varepsilon\mu^2},\frac{\rho\sigma}{\varepsilon\mu},\frac{L(\rho\sigma)^2}{\mu(\varepsilon\mu)^3},\frac{(\rho\sigma)^3}{(\varepsilon\mu)^3}\})]$. In tokens, $T=K\,BS$ [main:293-299]: $T=\tilde{\mathcal O}(\max\{\frac{LBS}{\varepsilon\mu^2},\frac{\rho\sigma BS}{\varepsilon\mu},\frac{L(\rho\sigma)^2BS}{\mu(\varepsilon\mu)^3},\frac{(\rho\sigma)^3BS}{(\varepsilon\mu)^3}\})$.

### 4.2 BST rule [main:326-367]

- Regimes of `eq:best_eps` [main:328-332]: small batch, third term dominates and $\varepsilon$ improves with $BS$; "When the batch size exceeds $(\mu\rho\sigma_\star/L)^2$" the second term dominates, error independent of $B,S$, $\sim T^{-1/3}$; beyond, the first term dominates and error grows linearly.
- Choice at the crossover of regimes 2 and 3, "balancing final performance and hardware efficiency" (`eq:critical_batch_size`) [main:339-348]: $\frac{L}{\mu^2}\frac{BS}{T}=\big(\frac{L\rho^2\sigma_\star^2}{\mu^4T}\big)^{1/3}\Leftrightarrow BS=\big(\frac{T\mu\rho\sigma_\star}{L}\big)^{2/3}$.
- `eq:critical_stepsize` [main:350-352]: $\beta_\star\sim1/K$.
- Momentum [main:355-359]: $\alpha\sim\frac{\mu^2BS}{\rho^2\sigma_\star^2}\big(\frac{L\rho^2\sigma_\star^2}{\mu^4T}\big)^{2/3}=\big(\frac{L}{\mu\rho\sigma_\star T}\big)^{2/3}\big(\frac{T\mu\rho\sigma_\star}{L}\big)^{2/3}=\text{Const}$; "if we find an optimal momentum parameter $\alpha$ for a small model, under the BST scaling rule, it transfers".
- **`eq:BST`** [main:364-366]: $BS\sim T^{2/3}$, $\beta\sim1/K$, $\alpha=\text{Const}$. No rule is stated for $\alpha$ at other batch exponents (ours: 9b.3).

### 4.3 Strategies for hyperparameter choice (`sec:strategies`) [main:376-550]

Transfer from a tuned $(\beta_0^\star,\alpha,B_0^\star,S_0^\star)$ at size $D_0$, budget $T_0$, assumed to satisfy `eq:critical_batch_size` [main:379, 444-445].

Table `tab:practicioners_guidance` [main:390-439] (all derived from `eq:how_to_scale_batch_size`, `eq:how_to_scale_stepsize`):

| Regime | tuned at $T_0$ | FW stepsize / LR at $T_1$ | batch at $T_1$ | momentum | $\chi_{0\to1}$ |
|---|---|---|---|---|---|
| Increasing token budget | $\beta_0^\star,B_0^\star S_0^\star,\alpha$ | $\beta_0^\star(T_1/T_0)^{-1/3}\chi^{2/3}$ | $B_0^\star S_0^\star(T_1/T_0)^{2/3}\chi^{2/3}$ | $\alpha$ | $\rho_1/\rho_0$ |
| Increasing token budget and model size | same | same | same | $\alpha$ | $\frac{\mu_1\rho_1L_0}{\mu_0\rho_0L_1}$ |

- `eq:how_to_scale_batch_size` [main:447-450]: $B_1S_1=B_0^\star S_0^\star\big(\frac{(T_1/T_0)(\mu_1/\mu_0)(\rho_1/\rho_0)}{L_1/L_0}\big)^{2/3}$; $T_1/T_0\to D_1/D_0$ under fixed TPP [main:452].
- `eq:how_to_scale_stepsize` [main:458-462]: $\beta_1=\beta_0^\star\frac{B_1S_1}{B_0^\star S_0^\star}\frac{T_0}{T_1}$ (from $\beta\sim1/K$); combined [main:464-467]: $\beta_1=\beta_0^\star\big(\frac{\sqrt{T_0/T_1}\,(\mu_1/\mu_0)(\rho_1/\rho_0)}{L_1/L_0}\big)^{2/3}$.
- Staged data (`sec:batch_size_scheduling_theory`) [main:469-503]: first stage on $T_{(1)}=T_0$ tokens: $B_1S_1=B_0^\star S_0^\star\chi^{2/3}\approx B_0^\star S_0^\star$, $\beta_1=\beta_0^\star\chi^{2/3}\approx\beta_0^\star$ (`eq:batch_size_first_stage`, `eq:stepsize_first_stage`); second stage switches to the rules above with the full $T_1$ ("hyperparameter restart"); repeatable for more stages.
- Guidelines [main:510-549]: model scaling: tune $B_0,S_0,\beta_0$ on the small model with $\alpha$, $\eta$ at defaults; estimate $L,\mu,\rho$ from `eq:fitted_laws`; apply the two rules; keep "radii $\eta$ and momentum $\alpha$ unchanged". Token scaling at fixed model: $L,\mu$ fixed, $\rho$ changes with batch; $B_1S_1=B_0^\star S_0^\star(\frac{T_1}{T_0}\frac{\rho_1}{\rho_0})^{2/3}$, $\beta_1=\beta_0^\star(\sqrt{T_0/T_1}\,\rho_1/\rho_0)^{2/3}$.

### 4.4 Square-root alternatives

- `eq:how_to_schedule_batch_size_LT` [main:1295-1302] (heuristic baseline): excess risk "should decay as $\sim1/\sqrt T$ under standard convexity", so keep $\frac{LB_0S_0}{\mu^2T_0}\sim\frac{\varepsilon_0}{\sqrt{T_0}}$, giving $B_1S_1=B_0S_0\sqrt{T_1/T_0}$; `eq:how_to_schedule_stepsize_LT` [main:1304-1306]: "$\beta_1=\beta_0\frac{B_1S_1}{B_0S_0}\frac{T_0}{T_1}=\frac{\sqrt{T_0}}{\sqrt{T_1}}$". For the 1B run: $BS\times\sqrt8$, $\beta\times1/\sqrt8$: $B=736$, $S=1024$, $\beta=1.27\cdot10^{-4}$ [main:1307].
- Nonconvex (uSCG, metric $\min_k\mathbb E\|\nabla f(x_k)\|_*$) [main:1645-1668], from Kovalev's Corollary 2 with $\Delta=f(x_0)-f^\star$, $T\ge BS$ (`eq:varepsilon_nonconvex`): $\varepsilon=\mathcal O(\max\{\sqrt{L\Delta BS/T},(L\Delta)^{1/4}\sqrt{\rho\sigma_\star}/T^{1/4},\rho\sigma_\star/(T^{1/3}(BS)^{1/6})\})$; equating the first two: `eq:how_to_scale_batch_size_nonconvex` $B_1S_1=B_0S_0\sqrt{\frac{D_1}{D_0}\frac{\rho_1^2}{\rho_0^2}\frac{L_0}{L_1}}$ ("similar to" the square-root rule), assuming $\Delta,\sigma_\star$ size-independent.

### 4.5 Fitted constants

- `eq:fitted_laws` [main:772-776]: $\mu=5.2(\texttt{n\_layer}+1.7)^{-0.2}$; $L=0.4(\texttt{n\_layer}+0.7)^{0.2}(\texttt{n\_embd}+126)^{0.35}$; $\rho=4.1(\texttt{n\_layer}-2.7)^{0.25}(\texttt{n\_embd}-250.8)^{0.3}(\texttt{batch\_size}-9.4)^{0.1}$. Fit: log-space least squares, `soft_l1` loss [main:1151, 1224, 1283]; appendix parameters [main:1153, 1226, 1285].
- Table `tab:estimated_constants` [main:781-805]: 124M $L=7.2,\mu=3.1,\rho=62.7$; 1B $L=10.6,\mu=2.9,\rho=111.9$; for 1B change $\beta$ by $0.5\times$ (powers of two) / $0.54\times$, $BS$ by $4\times$ / $4.37\times$.
- Estimators [main:745-767]: $L\approx\|g(x_k;\xi_k)-g(x_{k-1};\xi_{k-1})\|_*/\|x_k-x_{k-1}\|$, averaged over the last 100 iterations; $\mu$ = Huber slope of $\|\nabla\|_*$ vs loss; $\rho\approx\|g-G\|_*/\|g-G\|_2$ with $G$ a size-8192 minibatch gradient (batch 512) [main:1212-1216].

## 5. Theorems, lemmas, corollaries

**Theorem `thm:str_decay_mu_kl_expectation_no_restarts`** [main:264-283]: under A1-A4, $m_0=g(x_0;\xi_0)$, parameters of 4.1: $\mathbb E[f(x_K)-f^\star]\le\varepsilon$.

**Full statement `thm:..._full_statement`** [main:1454-1473]: $c>0$; $\beta=c/K$, $\eta=\frac{2e^{3c/2}}{\mu c}\log\frac{2(f(x_0)-f^\star)}{\varepsilon}$, $2\|x_0\|\le\eta$, $\alpha=\min\{1,\frac{(\varepsilon\mu)^2}{(32\rho\sigma)^2e^{3c}}\}$,
$K=\max\big[2c,\max\{\tfrac12,\tfrac{128Le^{3c}}{\varepsilon\mu^2},\tfrac{32\rho\sigma e^{3c/2}}{\varepsilon\mu},\tfrac{128Le^{6c}(32\rho\sigma)^2}{\mu(\varepsilon\mu)^3},\tfrac{(32\rho\sigma e^{3c/2})^3}{(\varepsilon\mu)^3}\}\log\tfrac{2(f(x_0)-f^\star)}{\varepsilon}\big]$. Then $\mathbb E[f(x_K)-f^\star]\le\varepsilon$.
Proof [main:1479-1596]: descent step with the LMO gives $f(x_{k+1})\le f(x_k)-\frac{\beta\eta\mu}2e^{-3c/2}(f(x_k)-f^\star)+2\beta\eta\|m_{k+1}-\nabla f(x_k)\|_*+2L\beta^2\eta^2$ [main:1497]; unrolled [main:1510-1514]: $\mathbb E[f(x_K)-f^\star]\le(1-\frac{\mu\beta\eta}{2e^{3c/2}})^K\Delta+\frac{2\beta\eta\rho\sigma}\alpha+\frac{4\rho\sigma\sqrt\alpha}\mu e^{3c/2}+\frac{4L\beta\eta}\mu e^{3c/2}+\frac{8L\beta\eta}{\alpha\mu}e^{3c/2}$; each of the last four $\le\varepsilon/8$, the first $\le\varepsilon/2$.

**Lemma `lem:bound_x_mu_kl_no_restarts`** [main:1350-1357]: hypotheses A1, A3, $2\|x_0\|\le\eta$, $\beta=c/K$, $K\ge2c$: $\eta-\|x_k\|\ge(1-\beta)^k\eta/2$, $\|x_{k+1}-x_k\|\le2\beta\eta$; also $(1-\beta)^K\ge e^{-3c/2}$ [main:1376-1378].

**Lemma `lem:momentum_decay_inexp_fw_no_restarts`** [main:1395-1401]: under A1, A2, A4, $m_0=g(x_0;\xi_0)$: $\mathbb E\|m_{k+1}-\nabla f(x_k)\|_*\le(1-\alpha)^k\rho\sigma+\frac{2L\beta\eta}\alpha+\rho\sigma\sqrt\alpha$.

**Corollary `cor:best_eps`** [main:302-311]: running $T/(BS)$ iterations with the theorem's parameters, $\varepsilon=\tilde{\mathcal O}(\max\{\frac{LBS}{\mu^2T},(\frac{L\rho^2\sigma_\star^2}{\mu^4T})^{1/3},\frac{\rho\sigma_\star}{\mu(T^2BS)^{1/6}}\})$. Framed as: "\Cref{cor:best_eps} lower bounds the achievable error" [main:300].

**Full statement `cor:best_eps_appendix`** [main:1598-1606]: if $T\ge\max\{2cBS,\frac{BS}2\log\frac{2(f(x_0)-f^\star)}\varepsilon\}$, then $\varepsilon=\max\{\frac{128LBSe^{3c}}{\mu^2T},(\frac{128Le^{6c}(32\rho\sigma_\star)^2}{\mu^4T})^{1/3},\frac{32e^{3c/2}\rho\sigma_\star}{\mu(T^2BS)^{1/6}}\}$. Proof [main:1608-1627]: multiply $K$ by $BS$, substitute $\sigma^2=\sigma_\star^2/(BS)$; the term $\frac{32e^{3c/2}\rho\sigma_\star\sqrt{BS}}{T\mu}$ is dropped since it exceeds the fourth iff $BS\ge T$.

## 6. Derivation logic

1. Per-step descent from smoothness + LMO optimality; $\eta-\|x_k\|$ bounded below by the convex-combination update (Lemma 1), so A3 turns $\|\nabla f\|_*(\eta-\|x_k\|)$ into contraction of $f-f^\star$ [main:1480-1497].
2. Momentum error = bias from drift ($2L\beta\eta/\alpha$) + averaged noise ($\rho\sigma\sqrt\alpha$) (Lemma 2).
3. Choose $\alpha$ to kill the noise term, $\beta=c/K$ to kill the drift terms, $\eta\propto\log(1/\varepsilon)/\mu$ for the contraction [main:1516-1591].
4. Convert $K$ to tokens with $T=KBS$ and $\sigma^2\propto1/(BS)$; read off the three regimes; pick the 2/3 crossover; propagate $\beta\sim1/K$ and $\alpha$ [main:293-367].
5. Transfer by ratios, with $L,\mu,\rho$ ratios from measured fits [main:376-549].

## 7. Empirical claims

- Setup (`sec:experimental_setup`, `tab:training_details`) [main:1045, 1061-1126]: Scaled ReLU$^2$, rotary, RMSNorm without learnable parameters, linear decay; radius $\eta=50$ matrix layers, $3000$ `lm_head`/`embd`; Newton–Schulz 5 iterations; 124M (12 layers, 6 heads, 768), 775M (36, 20, 1280), 1B (18, 16, 2048); weight tying; vocab 50304; rampdown 28%; no gradient clipping; $\alpha=0.1$; bf16; device batch 32 (1B: 16). 1B trained with checkpointing, some nondeterminism [main:1047].
- A4 check [main:563-567, 1059]: 124M, $K=5100$, $m$ minibatches with $mB=32768$; variance stabilises after ~1k iterations; "$\sigma^2\sim1/(BS)$ as a reasonable working approximation in the regime $BS\ll T$". Fit $\lambda\approx0.9$, $B_{\rm shift}\approx90$; $\lambda\approx1.1$, $S_{\rm shift}\approx35$ ($T=2.7$B) [main:319].
- Ablations at $T=1.3$B (TPP 10.8, ≈0.5× Chinchilla), 5 runs each (`tab:batch_size_abl_124M`, `tab:seq_len_abl_124M`) [main:585-736]: best $B=256$, $S=1024$, $\beta\in\{2.4,3.6\}\cdot10^{-4}$ (3.3706 / 3.3717); optimal $\beta$ "stabilizes at $3.6\cdot10^{-4}$" for large enough $B$ or $S$; $S=256$ unstable.
- Constants [main:741-811]: $\beta=3.6\cdot10^{-4}$, $B=512$, $S=1024$, 5100 iterations, varying layers/width (`n_head`=6) (tables [main:1157-1278]); $\rho$ vs batch at 6 layers/768: 48.9, 52.6, 55.0, 56.4, 57.9 for $B=256\ldots4096$ [main:1230-1249]. "$\mu$ decreases with `n_layer`", $L,\rho$ increase with both [main:808].
- 1B, $T_1=10.8$B [main:817-904]: restarted Scion ($256\to512\times2048$ or $1024\times1024$, $\beta_1=1.8\cdot10^{-4}$ after 1.3B tokens) vs fixed tuned batch ($\mu$P) vs fixed large batch with $\beta_0$ or $\beta_1$. Findings 1-5 [main:863-904]: $\mu$P config worst; restarts better mid-run, matched at the end; $4\times B$ beats $2\times B,2\times S$ by ≈0.01; $B=1024$ beats 2048 (+0.005-0.01) and 4096 (+0.03-0.04).
- Transfer [main:964-981]: 124M at 2.7/5.3/8.0B with $B=416/672/896$, $\alpha=0.1$; predicted $\beta$ 3.0/2.4/2.1$\cdot10^{-4}$, observed near-optimal; optimal $\alpha\approx0.09$ at all budgets (3 seeds). 1B at 10.8B with $B=1120$: predicted $\beta\approx1.95\cdot10^{-4}$, $\alpha\approx0.09$; optimal $\alpha$ shifts to 0.06-0.08 [main:998].
- Square-root baselines [main:1309-1317]: competitive; BST slightly better.
- Device batch 2/8/32 [main:1323-1336]: within one std near the optimal $\alpha$.

## 8. Reference code pointers

- No code URL in the TeX. Built on modded-nanogpt (Jordan 2024) following Pethick et al.'s Scion setup [main:557]; fits with `scipy.optimize` [main:1151].

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, global A1 + A3 admit only constant $f$.** $\mathcal X$ is a finite-dimensional vector space [main:184, 199]. A1 with an LMO step $t=\|\nabla f\|_*/L$ gives $f-f^\star\ge\|\nabla f\|_*^2/(2L)$; with A3, $f-f^\star\le\|\nabla f\|_*/\mu\le\sqrt{2L(f-f^\star)}/\mu$, so $f-f^\star\le2L/\mu^2$ everywhere. Along the Euclidean ascent flow $\dot x=\nabla f/\|\nabla f\|_2$ from any $h_0=f-f^\star>0$, $\dot h=\|\nabla f\|_2\ge\|\nabla f\|_*/\rho\ge\mu h/\rho$ (A2, A3), so $h$ exceeds $2L/\mu^2$ in finite time: contradiction. Hence globally A1 + A3 hold only for constant $f$, so the theorem as stated ("for all $x\in\mathcal X$" [main:189, 208]) covers only trivial $f$; the assumption is not vacuous, the theorem is. The proof needs A1/A3 only on the ball $\|x\|\le\eta$ that holds the iterates [main:1380-1381, 1496], consistent with the bounded-domain $\zeta$-QC link [main:229] and the "loss below 5" check [main:231].
2. **VERIFIED, "$\alpha=\text{Const}$" is $\alpha=1$ (no momentum) at the BST point.** Let $\varepsilon_1,\varepsilon_2$ be the first two terms of `eq:best_eps_full_statement` (no log factors). Then $\alpha=\frac{(\varepsilon\mu)^2BS}{(32\sigma_\star\rho)^2e^{3c}}=\varepsilon_1\varepsilon^2/\varepsilon_2^3$ (also with the correct log powers, 9a.12; with [main:1621]'s common $\ell$ the uncapped value at the crossover is $\ell^2$). So $\alpha=\varepsilon_1/\varepsilon_2$ in regime 2 ($\varepsilon=\varepsilon_2$), $(\varepsilon_1/\varepsilon_2)^3$ in regime 3, and exactly $1$ at $\varepsilon_1=\varepsilon_2$. At the paper's constant-free $BS=(T\mu\rho\sigma_\star/L)^{2/3}$ (`eq:critical_batch_size`) the full constants give $\varepsilon_1/\varepsilon_2=128e^{3c}/((2^{17})^{1/3}e^{2c})=4^{2/3}e^c\approx2.52e^c>1$ (regime 3), uncapped $\alpha=16e^{3c}>1$, capped to 1. Either way the theory's transferred constant is the cap $\alpha=1$, while Algorithm 1 requires $\alpha\in(0,1)$ [main:166] and the experiments use $\alpha=0.1$ with optimum ≈0.09 [main:976, 1110]. The empirical $\alpha$ transfer is not the theory's constant.
3. **VERIFIED, contraction condition.** $\frac{\mu\beta\eta}{2e^{3c/2}}=\frac{\ell}{K}$ with $\ell=\log\frac{2(f(x_0)-f^\star)}\varepsilon$, so (for $\ell>0$, i.e. $\varepsilon<2\Delta$) the factor lies in $(0,1)$ iff $K>\ell$, not "$K\ge\frac12\ell$" [main:1466, 1508] (and $T\ge\frac{BS}2\ell$ [main:1599]). The conclusion survives: if the factor is $\le0$, one step already gives $\mathbb E[f(x_K)-f^\star]$ below the residual, which is $\le\varepsilon$ when $\ell/K\le2$.
4. **VERIFIED, full Corollary.** [main:1616] first term "$128Le^{3c}LBS$" has $L$ twice (should be $128e^{3c}LBS$, as in [main:1619]); `eq:best_eps_full_statement` [main:1600-1605] drops the factor $\log\frac{2(f(x_0)-f^\star)}\varepsilon$ the proof carries [main:1621] (and $\varepsilon$ appears inside it, so the statement is implicit).
5. **VERIFIED, `eq:how_to_schedule_stepsize_LT`** [main:1305]: "$=\sqrt{T_0}/\sqrt{T_1}$" drops $\beta_0$.
6. **VERIFIED, $\mu$ exponent sign.** `eq:fitted_laws` has $-0.2$ [main:773]; the appendix fit lists $\nu=0.2$ [main:1285]. The tables and [main:808] ($\mu$ decreases with depth) support $-0.2$.
7. **VERIFIED, printed $\rho$ law reproduces neither its data nor `tab:estimated_constants`.** At batch 512 it gives 86.9 for 12 layers/768 (table 67.1 [main:1199]), 67.1 for 6/768 (table 52.6), 113.8 for 30/768 (table 89.2): 19-43% high across the checked cells (batch 4096 at 6/768: 82.7 vs 57.9; table/law 0.70-0.84). For 124M it gives 80.9 ($B=256$) where the table lists 62.7; for 1B 133-155 ($B=256$-1120) vs 111.9. The $L$ and $\mu$ laws do reproduce the table ($L$ 7.17/10.58, $\mu$ 3.08/2.86); only $\rho$ is off. The table's values (not the law) reproduce the 1B rule: $\chi=1.134$, $(8.06\chi)^{2/3}=4.37$, $4.37/8.06=0.54$ with $T_1/T_0=D_1/D_0=1000/124$, hence $B=1120$, $\beta=1.95\cdot10^{-4}$ [main:793, 981].
8. **SUSPECTED, 124M token-transfer numbers not jointly reproducible.** From the used $B=416/672/896$ [main:972], `eq:how_to_scale_stepsize` gives $\beta=2.82/2.32/2.05\cdot10^{-4}$, not the predicted 3.0/2.4/2.1 [main:974]. With $\rho$ fixed: $B=417/653/860$, $\beta=2.82/2.25/1.96$; with $\rho(\texttt{batch\_size})$ from `eq:fitted_laws` solved self-consistently: $B=432/700/939$, $\beta=2.92/2.41/2.15$. The predicted $\beta$ 3.0/2.4/2.1 matches this self-consistent column, not the $B$ used. Only $B=416$ matches, and only without the $\rho$ factor the table prescribes for this regime [main:421].
9. **SUSPECTED, weight-decay equivalence** [main:1307]. $\beta$ is the per-step shrink factor of $(1-\beta)x_k$; in Complete(d)P's AdamW iteration the per-step shrink is $\eta\lambda$ (`docs/papers/complete_d_p.md:26`), scaled by $\sqrt{m_B/m_D}\cdot\sqrt{m_B/m_D}=m_B/m_D\propto1/K$ (`complete_d_p.md:62, 81`): the same $1/K$ as `eq:critical_stepsize`, not a square-root rule. The square root holds for $\lambda$ alone.
10. **SUSPECTED, wording.** [main:353] "the model depth scales proportionally with the token budget" (fixed TPP: model *size*). [main:300] "lower bounds the achievable error": the Corollary is an upper bound reachable with the theorem's parameters, minimised over $BS$; it bounds nothing below.
11. NITs: [main:330] "batch size exceeds $(\mu\rho\sigma_\star/L)^2$" is a condition on $BS$ (recomputed; T-independent; regime 2 is non-empty iff $T\ge(\mu\rho\sigma_\star/L)^2$). TPP is 10.8 [main:586, 730, 967] and 10.6 [main:889, 956]; $1.3\text{B}/124\text{M}=10.5$. [main:1307]: $256\sqrt{10.8/1.3}=737.9$ (printed $B=736$, ≈) but $\beta=1.27\cdot10^{-4}=3.6\cdot10^{-4}/\sqrt8$. Lemma 1 lists A1, A3 but its proof uses neither [main:1350, 1359-1391]. Lemma 2 assumes only A1, A2, A4 but its proof invokes Lemma 1 [main:1429], which needs $2\|x_0\|\le\eta$, $\beta=c/K$, $K\ge2c$ (VERIFIED). [main:1485] "$=$" for "$\le$". [main:1664] cites `eq:how_to_scale_batch_size_nonconvex` for its own derivation (meant `eq:varepsilon_nonconvex`).
12. **VERIFIED, log powers and the dropped term.** Solving $T=K\cdot BS$ for $\varepsilon$ puts $\ell=\log\frac{2(f(x_0)-f^\star)}\varepsilon$ on the first two terms but $\ell^{1/3}$ on the two cube-root terms; [main:1621] multiplies all four by $\ell$. With the correct powers term 2 $\le$ term 4 iff $\ell^{2/3}BS^{2/3}\le T^{2/3}$, i.e. $T\ge BS\,\ell$, not $BS\le T$; the hypothesis $T\ge BS\,\ell/2$ [main:1599] does not ensure it. Dropping term 2 [main:1625-1627] is justified only without log factors.

Checked and consistent: the four-term $T$ expression [main:294-299] and the three Corollary terms (term by term from $K\cdot BS$, $\sigma^2=\sigma_\star^2/BS$); the dropped second term iff $BS\ge T$ without log factors [main:1625] (9a.12); the crossover `eq:critical_batch_size`; the middle expression of [main:357]; the table row formulas vs [main:464-467]; Lemma 2's sums; the unrolled bound [main:1510-1514] and the four $K$ conditions [main:1517-1579]; equating the first two terms of `eq:varepsilon_nonconvex` gives `eq:how_to_scale_batch_size_nonconvex`.

### 9b. Discrepancies between this paper and our files

1. **No manifold variant, no weight-decay exponent.** No hit for "manifold", "sphere", "Stiefel" or "hypersphere" in `main_arxiv.tex` or `macros.tex` (v2; the lead's grep of v1 also found none), and reading confirms it: the only constraint is the $\eta$-norm ball the SCG iterates stay in (Lemma 1, [main:1380-1381]), a ball, not a sphere. There is no weight-decay coefficient apart from $\beta$ and no decay-vs-duration exponent other than $\beta=c/K$ [main:1457]. Nothing for a "manifold-constrained" claim can be recorded from this paper (`docs/cloud_leads/73.md:25` assumed one).
2. **lr and decay vs `tensor_engine/sde.py` (ours).** Reading SCG as decoupled decay, $x_{k+1}=x_k-\beta x_k+\beta\eta d_{k+1}$ [main:171]: lr (the step length) $=\beta\eta$, lr·wd $=\beta$, so wd $=1/\eta$ (consistent with `docs/research/scion_lmo.md:41`). With $\beta=c/K=c\,BS/T$ [main:1457], lr·wd $\propto B/D$ and, at fixed $\eta$, lr $\propto B/D$. The engine has decoupled decay $\propto$ horizon $B/D$ (`sde.py:639`) and lr = horizon − response (`sde.py:619` fixed memory; `sde.py:628` slow/hybrid): agreement on decay, and on lr when the response is $O(1)$. The theorem's $\eta=\frac{2e^{3c/2}}{\mu c}\log\frac{2(f(x_0)-f^\star)}\varepsilon$ [main:1458] grows like $\log T$ in regime 2 ($\varepsilon\propto T^{-1/3}$), so wd $=1/\eta$ is constant up to that log. The engine's `ISO_HORIZON` (`sde.py:90-94`) leaves $B$ free at fixed $D$; the paper's $BS\propto T^{2/3}$ minimises an upper bound. The two are separate claims, not a conflict.
3. **Momentum clock vs memory classes (ours; the paper states only $b=2/3$).** Engine: slow memory $1-\beta_1\propto B/D$, fixed $O(1)$ (`sde.py:474-475`); the shipped LMO directions default to fixed: `Orthogonal` (`calculus.py:1301`), undamped `Elementwise` sign (`calculus.py:909-911`). Paper: $\alpha=\min\{1,\frac{(\varepsilon\mu)^2}{(32\rho\sigma)^2e^{3c}}\}$ [main:1463] with $\sigma^2=\sigma_\star^2/(BS)$, so $\alpha\propto\varepsilon^2BS$. For $BS\propto T^b$ ($\alpha\propto\varepsilon^2BS$): for $0<b<2/3$, regime 2 for large $T$ (once $BS$ exceeds the $T$-independent threshold $\sim(\mu\rho\sigma_\star/L)^2$), $\varepsilon\propto T^{-1/3}$ and $\alpha\propto T^{b-2/3}=(B/D)\,T^{1/3}$ up to logs; at $b=2/3$, $BS=kT^{2/3}$ gives $\alpha=\min\{1,k/k_c\}$, constant, $=1$ at the paper's prefactor (9a.2); $b>2/3$ gives $\alpha=1$; at $b=0$ both small-batch regimes give $T^{-2/3}$ (regime 1 at fixed $BS$: $\varepsilon\propto T^{-1/3}(BS)^{-1/6}$). So at $b=2/3$ the paper is fixed-class ($\alpha$ constant), agreeing with the LMO defaults; for $0<b<2/3$ its $\alpha$ is neither fixed nor slow ($B/D$). This is a differing assumption: the paper's $\alpha$ is a sufficient choice in an upper bound, the engine's clocks are trajectory-matching statements.
4. **`docs/research/scion_lmo.md:234`** ("Duration/batch scaling of gamma not derived"): this paper supplies one for SCG under A1/A3 on the iterate ball (9a.1), A2, A4: $\beta=c/K$, $BS\propto T^{2/3}$ (sufficient-choice, constants measured). Notation (`scion_lmo.md:17, 41`): its SCG $(\gamma,\rho)\leftrightarrow(\beta,\eta)$; its uSCG plus decay $(\gamma,\rho,\mu)$ gives $\beta=\gamma\mu$, $\eta=\rho/\mu$; $\mu\leftrightarrow1/\eta$ only at $\rho=1$.
5. **`tests/references.py`.** No record cites this paper. `COMPLETE_D_P_SCHEDULE` (`references.py:227-234`) has lr and wd $\propto\sqrt{B/D}$, so per-step decay lr·wd $\propto B/D$, the same $1/K$ as $\beta$ here (9a.9); its $1-\beta_1\propto B/D$ (`references.py:230`) contrasts with $\alpha\propto T^{b-2/3}$ above. Complete(d)P prescribes no batch choice; this paper prescribes $BS\propto T^{2/3}$ [main:346] and tests $T^{1/2}$ as a baseline [main:1301].

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`main_arxiv.tex`:

```tex
\beta_\star \sim \frac{1}{K}. % [main:351]
\alpha \sim \frac{\mu^2BS}{\rho^2\sigma_\star^2}\cdot \left(\frac{L\rho^2\sigma_\star^2}{\mu^4T}\right)^{2/3} = \left(\frac{L}{\mu\rho\sigma_\star T}\right)^{2/3} \left(\frac{T \mu \rho \sigma_\star}{L}\right)^{2/3}=\text{Const}. % [main:357]
BS \sim T^{2/3}, \quad \beta \sim \frac{1}{K}, \quad \alpha = \text{Const}. % [main:365]
\frac{B_0S_0/T_0}{B_1S_1/T_1} = \frac{1/\sqrt{T_0}}{1/\sqrt{T_1}} \Rightarrow B_1S_1 = B_0S_0 \frac{\sqrt{T_1}}{\sqrt{T_0}}. % [main:1301]
```
