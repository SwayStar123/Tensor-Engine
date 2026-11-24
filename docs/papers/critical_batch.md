# How Does Critical Batch Size Scale in Pre-training?
arXiv 2410.21676v4 · Hanlin Zhang, Depen Morwani, Nikhil Vyas, Jingfeng Wu, Difan Zou, Udaya Ghai, Dean Foster, Sham Kakade · source: references/papers/critical_batch/arxiv.tex (the only `\documentclass` file; it `\input`s `sections/0-abstract`, `1-introduction`, `4-experiments`, `3-methods`, `5-theory`, `2-related`, `6-conclusion` at arxiv.tex:60-66 and `sections/appendix` at arxiv.tex:77; `sections/scheduler`, `ablation`, `ctx_len`, `optimizer` and the `plots/*.tex` tables are `\input` from those files)

Anchor convention: `[X:N]` = `references/papers/critical_batch/sections/X.tex:N` (e.g. `[3-methods:25]`); `[plots/X:N]` = `plots/X.tex:N`. Paper numbering: the paper's theorem/corollary counters are global (`Theorem 1` = `thm:informal`, ...), see section 5.

Fitted vs derived, at a glance (details in sections 4 and 5):

| item | status |
|---|---|
| CBS definition ($20\%$ step overhead over linear scaling) | definition |
| $Y(B)=a+b/B$ (steps to target loss vs batch size) | fitted per model size (constants in 4.2) |
| $B^*=\frac{b}{5a}+1.2B_\text{opt}$ | derived (algebra from the fitted $a,b$ and the definition) |
| $B^*=93.20\,N^{0.47}$ (Chinchilla ray), $B^*=621.341\,N^{0.087}$ (fixed $D$), $B^*=22.91\,D^{0.47}$ and the $10\%/50\%$ variants | fitted (the $N$ laws to the per-model $B^*$ values; the $D$ laws are stated without a described fitting method) |
| "CBS independent of width beyond a point" (Theorem 2) | derived (limit argument from Tensor Programs IV master theorem) |
| $B^*\eqsim D^{1-a/\min\{b,2a+1\}}$ (Corollary 2) | derived (least-squares mini-batch SGD, power-law source/capacity) |
| hyper-parameters (lr $3.16\times10^{-3}$, $\beta_1=0.95$, warmup $0.25$, per-batch $\beta_2$, $\tau$) | tuned empirically (sweeps), tables in 4.3 |

## 1. Scope and setting

- Architecture: autoregressive transformer LMs, context length $512$ (ablated to $2^{10},2^{11},2^{12}$), sizes $85\text{M},151\text{M},302\text{M},604\text{M},1.2\text{B}$ (Table `tab:model_arch`, section 4.4), tokenizer EleutherAI gpt-neox-20b (vocab $50280$), data C4, built on the OLMo training suite [4-experiments:10, appendix:233].
- Optimizer: Adam (default; SGD without momentum "significantly worse" so not used) [appendix:120]; weight decay disabled, $\epsilon=10^{-8}$, gradient clipping norm $1.0$ [appendix:121-122, plots/sweep_setting:20]. No $\mu$P (standard parameterization in the experiments; $\mu$P enters only the theory).
- Scaling axes studied: model size $N$, data size/duration $D$ (used interchangeably, [1-introduction:29]), batch size $B$ ($2^6\sim2^{14}$ sequences [plots/sweep_setting:12]). Width vs depth ablation at $151\text{M}\to604\text{M}$ [ablation:3-15].
- Learning-rate schedule: constant LR plus exponential weight averaging (EWA) for evaluation, to avoid committing to a training length; compared with cosine, WSD and one more scheduler (not summarised here) [scheduler:1-17].
- Empirical vs proved: CBS laws are empirical fits. Two theoretical statements: Theorem 2 (width limit, trivial limit argument) and Theorem 3/Corollary 2 (least-squares mini-batch SGD, proved with the machinery of Zou et al. 2023) [5-theory:11, 41, 59].
- No learning-rate-vs-batch-size rule is given: the main experiments use a single LR $3.16\times10^{-3}$ for all batch sizes [appendix:76, plots/optimal_hyperparam:3], with $\beta_2$ and the EWA decay $\tau$ tuned per model size and batch size (tables in 4.3) [appendix:156].

## 2. Notation and definitions

- $N$ model size (parameters; in the fits "in million" [3-methods:29]); $D$ data size in tokens; $B$ batch size (in sequences; $\text{ctx\_len}=512$ tokens each [4-experiments:16]); $n=D/B$ number of steps in the theory [5-theory:35].
- $\mathcal R(N,D,B)$: "the best loss achievable for a model of size $N$ using a single pass on $D$ tokens with a batch size $B$", obtained by optimally tuning all other optimizer parameters [3-methods:8].
- **Definition 1 (critical batch size)** [3-methods:10-16]: $\mathcal R_\text{opt}(N,D)=\min_B\mathcal R(N,D,B)$, $B_\text{opt}(N,D)=\arg\min_B\mathcal R(N,D,B)$. $f_{N,D}(B)$ = number of steps to reach $\mathcal R_\text{opt}(N,D)$ as a function of $B$; $f_{N,D}(B_\text{opt})=D/B_\text{opt}$. Linear-scaling curve $f^*_{N,D}(B)=D/B$ (matches $f$ at $B_\text{opt}$). $B^*(N,D)$ is the maximum batch size $B'>B_\text{opt}(N,D)$ such that $f_{N,D}(B')\le1.2\,f^*_{N,D}(B')$. "20% can be replaced by any other suitable measure" [3-methods:17].
- In the experiments the target loss is the validation loss of the $B_\text{opt}=256$ run at the Chinchilla step $t_\text{Chin}=C_\text{Chin}\,N/(\text{ctx\_len}\cdot B)$ with $B=256$, $\text{ctx\_len}=512$ [4-experiments:16]; $C_\text{Chin}\approx20.34$ [appendix:128]. (The text writes "for each model size $N$ and batch size $B$", the set of Chinchilla steps actually used is Table `tab:target_steps`, 4.4.)
- EWA: $\xi_{t+1}=\tau\,\xi_t+(1-\tau)\,\theta_t$, $\xi$ used for evaluation, $\theta_t$ the model parameters [scheduler:8].
- Least-squares setup (Theorem 3): population risk $\mathcal R(w)=\mathbb E(x^\top w-y)^2$, $x\sim\mathcal N(0,H)$, $y|x\sim\mathcal N(x^\top w^*,\sigma^2)$ [5-theory:26-28]. Mini-batch SGD $w_0=0$, $w_{t+1}=w_t-\gamma\frac1B\sum_{j=tB}^{(t+1)B-1}(x_j^\top w_t-y_j)x_j$, $t=0,\dots,n-1$, constant LR $\gamma$, $n=D/B$, output the iterate average $\bar w=\frac1n\sum_{t=0}^{n-1}w_t$ [5-theory:31-35]. $f\lesssim g$: exists $c>0$ with $f(D)\le c\,g(D)$ for all $D\ge1$; $f\eqsim g$: $f\lesssim g\lesssim f$ [5-theory:38]. $(\lambda_i)$ eigenvalues of $H$ in nonincreasing order; $k^*:=\max\{k:\lambda_k\ge B/(D\gamma)\}$ [5-theory:42, 49]. Macros expanded (arxiv.tex:15-18, macro.tex): `\wB`$=\mathbf w$, `\HB`$=\mathbf H$, `\xB`$=\mathbf x$, `\Rcal`$=\mathcal R$, `\Ebb`$=\mathbb E$, `\Ncal`$=\mathcal N$, `\tr`$=\mathrm{tr}$; $\|w\|_M^2=w^\top Mw$ and $H_{0:k}$, $H_{k:\infty}$ are the parts of $H$ on its top-$k$ and remaining eigen-directions (notation not defined in the text; standard reading from Zou et al.).

## 3. Assumptions

- Theorem 2: "any network and initialization satisfying Master Theorem (Theorem G.4) in Yang & Hu 2021" (Tensor Programs IV), a fixed learning-rate schedule and data ordering, batch size $B$ fixed (or $B\to\infty$ for GD) [5-theory:12]. The text adds that fixing the LR schedule across width is "strong" but $\mu$P gives LR transfer across width [5-theory:19].
- Theorem 3: Gaussian well-specified data; $\|w_0-w^*\|_H^2\lesssim\sigma^2$; stepsize $\gamma\lesssim\min\{B/\mathrm{tr}(H),\,1/\|H\|_2\}$ [5-theory:43-44].
- Corollary 2: additionally $\sigma^2\eqsim1$ and, for $a,b>1$ [5-theory:61-66]: capacity $\lambda_i\eqsim i^{-a}$; source $\mathbb E\,\lambda_i\langle v_i,w^*_i\rangle^2\eqsim i^{-b}$ and $\mathbb E\,\lambda_i\langle v_i,w^*_i\rangle\langle v_j,w^*_j\rangle=0$ for $i\ne j$ (expectation over a prior on $w^*$; $(\lambda_i,v_i)$ eigenpairs of $H$).
- Experimental protocol assumptions: "fully synchronized distributed data parallelism"; wall-clock abstracted to number of optimization steps [4-experiments:10]. Linear scaling at small batch is confirmed empirically so that $B_\text{opt}=2^8$ lies in the linear regime [appendix:113].

## 4. Rules / scaling-law tables

### 4.1 Fitting procedure for $B^*$ [3-methods:25-31]

1. For each model size, fit $\log Y=\log\!\big(a+b/B^\alpha\big)$ to the absolute number of steps $Y$ to reach the target loss as a function of batch size $B$ [3-methods:25]. "We adopt the fixed $\alpha=1$ solution, as both strategies yield nearly identical forecasting results" [3-methods:27].
2. With $\alpha=1$: $B^*=\dfrac{b}{5a}+1.2\,B_\text{opt}$ [3-methods:25], "implied by a transition point where the total amount of data under this batch size would incur 20% overhead": $D_\text{total}=(a+b/B_\text{opt}^\alpha)\cdot1.2B_\text{opt}=(a+b/B^\alpha)\cdot B$, with $B_\text{opt}=256$ [3-methods:25-26].
3. Fit $\log B^*=\log(c+d/N^\beta)$ against $N$ in millions; "The constant term $c$ is set to be $0$ by default (as $B^*$ should be $0$ at $N=0$)", giving $B^*=93.20\,N^{0.47}$ [3-methods:29-30].
4. Solved "via `scipy.optimize.fsolve` using default hyper-parameters" [appendix:174].

### 4.2 Fitted constants (exact)

Table `tab:scaling_cbs` [plots/scaling_laws:1-39]. Caption [plots/scaling_laws:3]: "Fitted scaling law parameters for Chinchilla settings when fixing $\alpha=1$: $\log(Y)=\log(a+\frac b{B^\alpha})$, where $Y$ is the number of steps to reach Chinchilla target loss, $B$ the batch size, and the critical batch size is solved as $B^*=\big(\frac{b+5a\times1.2\times B_\text{opt}}{5a}\big)^{1/\alpha}$, $B_\text{opt}=256$."

(a) Fixed $\alpha=1$ (default) [plots/scaling_laws:8-21]:

| Model size | $a$ | $b$ | $\alpha$ | $\log_2(B^*)$ |
|---|---|---|---|---|
| 85M | 1293.83 | 2834258.08 | 1 | 9.54 |
| 151M | 1752.42 | 5677478.78 | 1 | 9.90 |
| 302M | 2095.35 | 11383269.89 | 1 | 10.44 |
| 604M | 2459.93 | 19449688.59 | 1 | 10.88 |
| 1.2B | 3897.31 | 43381130.22 | 1 | 11.31 |

(b) Fitted $\alpha$ [plots/scaling_laws:23-38]:

| Model size | $a$ | $b$ | $\alpha$ | $\log_2(B^*)$ |
|---|---|---|---|---|
| 85M | 1348.31 | 3386537.23 | 1.03 | 9.34 |
| 151M | 1943.53 | 8259867.95 | 1.07 | 9.51 |
| 302M | 2281.48 | 13977184.09 | 1.04 | 10.20 |
| 604M | 2733.81 | 23738850.26 | 1.04 | 10.62 |
| 1.2B | 3388.53 | 36748556.71 | 0.97 | 11.62 |

Fitted scaling laws for the critical batch size (all fitted):

- Chinchilla ($D=C_\text{Chin}N$ jointly scaled), $N$ in millions: $B^*=93.20\,N^{0.47}$ [3-methods:30, 35; appendix:183].
- Fixed data size (302M, 604M, 1.2B retrained to reach the 151M model's Chinchilla-token target, $3.072\text{B}$ tokens): $B^*=621.341\,N^{0.087}$, "weakly dependent on model size" [3-methods:44-46].
- In terms of data: $B^*=22.91\,D^{0.47}$ "where model size $N$ is in millions and data size $D$ is in billions" [appendix:183]. The paper states this law without describing how it was fitted [appendix:183, 228]. Other overheads [appendix:228]: $10\%$: $B^*=20.67\,D^{0.48}$; $20\%$: $B^*=22.91\,D^{0.47}$; $50\%$: $B^*=30.50\,D^{0.44}$.
- Fixed-model "over/under-training" experiment: 302M models with target losses at $0.28\times,0.5\times,2\times,4\times$ the Chinchilla step of the $B=256$ run; no exponent is stated for this fit (only the plotted curves, `fig:teaser` middle) [3-methods:48-49].
- Interpretation [appendix:223-226]: "our definition of CBS and its scaling law have a similar interpretation with the one in McCandlish et al., Kaplan et al. as $E_\min/S_\min$"; $b$ plays a role analogous to $E_\min$ and $a$ to $S_\min$ "depending on the specific overhead chosen". Example fitted value: $B^*=2^{11.87}$ in the illustration figure [plots/cbs_intro:6].
- Takeaway box [3-methods:58]: increase of CBS in Chinchilla-optimal training is "more strongly attributed to extended data size or training durations rather than the increase of model size". Practical statement: CBS around $2^9$ to $2^{11}$ for models below 1B on Chinchilla-optimal tokens [3-methods:36].

Forecast tables (Table `tab:more_forecast`) [appendix:181-221]; caption: "Recall that we fit $B^*=93.20\times N^{0.47}$, $B^*=22.91\times D^{0.47}$ where model size $N$ is in millions and data size $D$ is in billions."

| Model size | Forecasted CBS | $\log_2(B^*)$ | | Token size | Forecasted CBS | $\log_2(B^*)$ |
|---|---|---|---|---|---|---|
| 1.5B | 2862.17 | 11.48 | | 30B | 2833.31 | 11.47 |
| 2B | 3274.93 | 11.68 | | 40B | 3240.99 | 11.66 |
| 2.5B | 3635.65 | 11.83 | | 50B | 3597.20 | 11.81 |
| 3B | 3959.69 | 11.95 | | 60B | 3917.12 | 11.94 |
| 3.5B | 4256.09 | 12.06 | | 70B | 4209.70 | 12.04 |
| 4B | 4530.72 | 12.15 | | 80B | 4480.76 | 12.13 |
| 4.5B | 4787.63 | 12.23 | | 90B | 4734.29 | 12.21 |
| 5B | 5029.77 | 12.30 | | 100B | 4973.22 | 12.28 |
| 5.5B | 5259.34 | 12.36 | | 110B | 5199.73 | 12.34 |
| 6B | 5478.06 | 12.42 | | 120B | 5415.52 | 12.40 |

(The two sub-tables are separate `tabular`s in one `table*` [appendix:184, 202].)

### 4.3 Hyper-parameters (empirical, tuned)

Table `tab:sweep_setting` [plots/sweep_setting:4-24]; bold = defaults after search, parentheses = not used in every sweep. Caption: "for the 151M models, we tested learning rates of 3.16e-4 and 1e-2, but found that with EWA, these performed worse than 3.16e-3. The EWA decay rate of 0.99995 is only used for long 1.2B runs."

| Hyper-parameter | Values |
|---|---|
| Model size | 85M, 151M, 302M, 604M, 1.2B |
| Batch size | $2^6\sim2^{14}$ |
| Learning rate | (3.16e-4), 1e-3, **3.16e-3**, (1e-2) |
| Learning rate scheduler | **constant+EWA**, cosine, WSD (one more not summarised) |
| Warmup fraction | 0.15, **0.25**, 0.35 |
| Momentum $\beta_1$ | 0, 0.8, 0.9, **0.95**, 0.975 |
| Adam $\beta_2$ | 0.95, 0.99, 0.995, 0.999, 0.9995 |
| EWA decay rate $\tau$ | 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, (0.99995) |
| Context length | **512**, 1024, 2048, 4096 |
| Grad clipping norm | 1.0 |

Table `tab:optimal_hyerparam` [plots/optimal_hyperparam:1-107]: optimal $(\beta_2,\tau)$ per model size and batch size (steps to target loss). Caption [plots/optimal_hyperparam:3]: all optimal runs use $\beta_1=0.95$ and LR $3.16\text{e-}3$.

| Batch | 85M $\beta_2$ | 85M $\tau$ | 151M $\beta_2$ | 151M $\tau$ | 302M $\beta_2$ | 302M $\tau$ | 604M $\beta_2$ | 604M $\tau$ | 1.2B $\beta_2$ | 1.2B $\tau$ |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.999 | 0.9995 | 0.99 | 0.998 | 0.999 | 0.9995 | 0.9995 | 0.9995 | 0.999 | 0.9995 |
| 128 | 0.999 | 0.9995 | 0.99 | 0.998 | 0.999 | 0.9995 | 0.9995 | 0.9995 | 0.999 | 0.9995 |
| 256 | 0.999 | 0.9995 | 0.99 | 0.998 | 0.995 | 0.9995 | 0.9995 | 0.9995 | 0.995 | 0.9995 |
| 512 | 0.999 | 0.998 | 0.99 | 0.998 | 0.99 | 0.9995 | 0.9995 | 0.9995 | 0.99 | 0.9995 |
| 1024 | 0.95 | 0.99 | 0.95 | 0.95 | 0.99 | 0.999 | 0.999 | 0.999 | 0.99 | 0.999 |
| 2048 | 0.95 | 0.99 | 0.99 | 0.99 | 0.95 | 0.998 | 0.998 | 0.998 | 0.95 | 0.998 |
| 4096 | 0.95 | 0.99 | 0.99 | 0.99 | 0.95 | 0.995 | 0.995 | 0.995 | 0.95 | 0.995 |
| 8192 | 0.95 | 0.98 | 0.95 | 0.95 | 0.95 | 0.99 | 0.99 | 0.99 | 0.95 | 0.99 |
| 16384 | 0.95 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.995 | 0.95 | 0.99 |

Qualitative rule stated [appendix:156]: "for large batch sizes ($>$1024), a smaller $\beta_2$ and larger $\tau$ tend to be more effective, while the opposite holds true for smaller batch sizes". Warmup [appendix:6-8]: fraction $0.25$ of $t_\text{Chin}$ (0.25 vs 0.1 for 85M; $\{0.15,0.25,0.35\}$ for 151M), used proportionally for all sizes; for the over/under-training runs warmup ratio increased/reduced [3-methods:48]; in the LR/$\tau$ heat-map, warmup $0.25$ of total steps for (a) and $0.05$ for (b),(c) [appendix:81]. Weight decay swept in $\{0.01,0.0316,0.1\}$ (LR $0.01$) and $\{0.0316,0.1,0.316\}$ (LR $0.00316$): "little effect on the critical batch size", disabled [appendix:96-98].

### 4.4 Architecture and step tables

Table `tab:model_arch` [plots/model_arch:6-18]:

| Model | $n_\text{heads}$ | $n_\text{layers}$ | $d_\text{model}$ | MLP hidden |
|---|---|---|---|---|
| 85M | 12 | 12 | 768 | 3072 |
| 151M | 16 | 12 | 1024 | 4096 |
| 302M | 16 | 24 | 1024 | 4096 |
| 604M | 16 | 12 | 2048 | 8192 |
| 1.2B | 32 | 24 | 2048 | 8192 |

Table `tab:target_steps` (Chinchilla steps at $B=256$) [appendix:130-146]: 85M 13193; 151M 23438; 302M 46875; 604M 93750; 1.2B 187500.

Table `tab:width-depth-config` [plots/width_depth_tab:3-36] (bold = used): depth scaling at $n_\text{heads}=16$, $d_\text{model}=1024$, MLP $4096$: **151M** ($12$ layers), 302.09M ($24$), **604.18M** ($48$), 1.208B ($96$). Width scaling at $12$ layers: **151M** ($16$ heads, $1024$, $4096$), 339.81M ($24$, $1536$, $6144$), **604.08M** ($32$, $2048$, $8192$), 943.84M ($40$, $2560$, $10240$).

## 5. Theorems, lemmas, propositions, corollaries

Paper numbering (global counters in arxiv.tex:11-14): informal Theorem 1 = `thm:informal` [1-introduction:44]; informal Corollary 1 = `cor:informal` [1-introduction:49]; Theorem 2 = `thm:mup` [5-theory:11]; Theorem 3 = `thm:mini-batch` [5-theory:41]; Corollary 2 = `thm:cbs-linear-regression` [5-theory:59].

**Theorem 2 (`thm:mup`)** [5-theory:11-13]. For SGD with a given batch size $B$ (or GD, $B\to\infty$), training iterations $t$, tolerance $\epsilon>0$, fixed learning-rate schedule and data ordering, for any network and initialization satisfying the Master Theorem (Theorem G.4) of Yang & Hu 2021, there exists a width $w$ such that for any two networks $M_1,M_2$ with widths $w_1,w_2>w$, $|\mathcal R(M_1,t)-\mathcal R(M_2,t)|\le\epsilon$, where $\mathcal R(M,t)$ is the loss of network $M$ at time $t$.
Proof idea [5-theory:15-17]: the network trajectory approaches a limit as width $\to\infty$, so by definition of limit a width $w$ exists. Consequence stated [5-theory:21]: "for fixed training tokens, we would expect that the critical batch size won't scale with model width beyond a point", also for infinite-depth limits (cited).

**Theorem 3 (`thm:mini-batch`)** [5-theory:41-50]. Let $(\lambda_i)_{i>0}$ be the eigenvalues of $H$ in nonincreasing order; assume $\|w_0-w^*\|_H^2\lesssim\sigma^2$. Then for every $\gamma\lesssim\min\{B/\mathrm{tr}(H),1/\|H\|_2\}$,
$$\mathbb E\mathcal R(\bar w)-\sigma^2\eqsim\Big(\frac{B}{D\gamma}\Big)^2\|w_0-w^*\|^2_{H^{-1}_{0:k^*}}+\|w_0-w^*\|^2_{H_{k^*:\infty}}+\sigma^2\,\frac{k^*+(D\gamma/B)^2\sum_{i>k^*}\lambda_i^2}{D},$$
$k^*:=\max\{k:\lambda_k\ge B/(D\gamma)\}$, expectation over the randomness of $\bar w$. Remark [5-theory:54]: for fixed $D$ the excess risk depends on $B,\gamma$ only through $\gamma/B$; large $\gamma/B$ decreases bias, increases variance.
Proof idea [appendix:238-346]: generalises Zou et al. 2023 (batch size 1) by reduction. Define PSD-operator $\mathcal M^B=\mathbb E[G\otimes G]$ with $G=\frac1B\sum_{i\in\mathcal I}x_ix_i^\top$, $\widetilde{\mathcal M}=H\otimes H$; for Gaussian $x$, $(\mathcal M^B-\widetilde{\mathcal M})\circ A=\frac2B\mathrm{tr}(HA)H$ [appendix:260]. Bias and variance covariance iterates $B_t^B,C_t^B$ satisfy the batch-1 recursions with Assumption-2.2 constant $\alpha\to2/B$, noise $\sigma^2\to\sigma^2/B$ and $n=D/B$ [appendix:315, 321, 323]; apply Zou et al. Theorems 2.1/2.2 (matching upper and lower bounds). Using $\|w_0-w^*\|_H^2\lesssim\sigma^2$ the middle cross term is absorbed, then $n=D/B$ [appendix:336-345]. The stepsize condition $\gamma\lesssim\min\{1/(\alpha\mathrm{tr}H),1/\|H\|_2\}$ with $\alpha=2/B$ gives $\min\{B/\mathrm{tr}H,1/\|H\|_2\}$ [appendix:334].

**Corollary 2 (`thm:cbs-linear-regression`)** [5-theory:59-77]. Under Theorem 3, with $\sigma^2\eqsim1$ and for $a,b>1$: $\lambda_i\eqsim i^{-a}$, $\mathbb E\lambda_i\langle v_i,w_i^*\rangle^2\eqsim i^{-b}$, cross terms zero. Then:
1. If $b\le a$: optimal hyper-parameters (minimising expected excess risk up to constants) are $\gamma^*\eqsim1$ and $B^*=1$.
2. If $b>a$: optimal $\gamma^*,B^*$ satisfy $0<\gamma^*\lesssim1$, $1\le B^*\le D$, $\gamma^*/B^*\eqsim D^{\frac a{\min\{b,2a+1\}}-1}$. "Therefore, the CBS is $B^*\eqsim D^{1-a/\min\{b,2a+1\}}$, which (along with $\gamma^*\eqsim1$) allows mini-batch SGD output $\bar w$ to attain the optimal rate of the expected excess risk (as data size $D$ grows) with the smallest number of steps $n$."
Informal version [1-introduction:49-52]: $B^*(D)=\Theta(D^c)$, $c\ge0$ set by the source/capacity exponents; "In the regime where the variance error tends to be dominant, we have $0<c<1/2$".
Proof idea [appendix:348-394]: $\lambda_i\eqsim i^{-a}$ gives $k^*\eqsim(D\gamma/B)^{1/a}$. Plugging source/capacity into Theorem 3 [appendix:354-361]:
$$\mathbb E\mathcal R(\bar w)-\sigma^2\eqsim\max\Big\{\Big(\frac{D\gamma}B\Big)^{(1-b)/a},\Big(\frac{D\gamma}B\Big)^{-2}\Big\}+\frac1D\Big(\frac{D\gamma}B\Big)^{1/a}.$$
Case $b\le a$: first term dominates, and since $\gamma/B\lesssim1$ the risk is $\eqsim(D\gamma/B)^{(1-b)/a}$, minimised at largest $D\gamma/B$ (i.e. $\gamma\eqsim1,B=1$) [appendix:364-368]. Case $a<b<2a+1$: $\gamma^*/B^*\eqsim D^{a/b-1}$ [appendix:370-380]. Case $b>2a+1$: $\gamma^*/B^*\eqsim D^{a/(2a+1)-1}$ [appendix:381-391]. Last two combine to the $\min\{b,2a+1\}$ form.
Discussion [5-theory:79-86]: $b\le a$ means bias dominates and CBS is $1$; $b>a$ variance dominates, optimal batch/LR balance the two errors; "While one can use $B^*=1$ and a small $\gamma^*$ to achieve the best excess risk rate, this leads to a suboptimal sequential runtime ($n=D/B$)".

Takeaway box [5-theory:89-94]: (i) with $\mu$P, CBS does not scale with model width beyond a point at fixed data; (ii) at fixed model size CBS increases with training duration; in high-dimensional linear regression where variance dominates, a large batch (a function of $D$) allows reduced sequential runtime without compromising the excess-risk rate.

## 6. Derivation logic / heuristics

1. Motivation: CBS is where doubling $B$ stops halving the number of steps [3-methods:6]; define it operationally as $20\%$ overhead over linear scaling from $B_\text{opt}$ (Definition 1) [3-methods:6-17].
2. Measure steps $Y(B)$ to a fixed target loss (the $B=256$ Chinchilla-step loss), per model size; fit $Y=a+b/B$: $a$ is the batch-independent (serial) step floor, $b/B$ the linearly-scaling part; the $20\%$ overhead point is $B^*=b/(5a)+1.2B_\text{opt}$ [3-methods:25].
3. Fit $B^*(N)$ along the Chinchilla ray as a power law; then separate $N$ from $D$ by controlled experiments: same $D$ across sizes ($N^{0.087}$), same $N$ across $D$ (CBS increases, similar to Chinchilla ray) [3-methods:43-54].
4. Training protocol designed to make steps-to-target well defined for any batch size: constant LR + EWA (no preset duration; matches cosine/WSD "especially for large batch sizes" [scheduler:10]), $\beta_2$ and $\tau$ tuned per batch size [4-experiments:23-24].
5. Theory: width limit ($\mu$P) argues model width does not raise CBS at fixed duration (Theorem 2); least-squares SGD gives an explicit mechanism for CBS growing with $D$ when variance dominates (Corollary 2) [5-theory:5, 91-92].

## 7. Empirical claims

- Fig. `fig:teaser` [plots/teaser:3-9]: relative number of steps to target loss vs batch size. Left: Chinchilla setting, CBS increases with scale. Middle: 302M, only $D$ varied, CBS increases. Right: fixed data, $N$ varied, CBS nearly invariant. Text takeaways [1-introduction:29-31].
- Fig. `fig:contrl4time` [plots/under_over:3-12]: 302M models on varying tokens vs other model sizes at the same token count (3.072B tokens target measured per size); same-colour pairs overlap [3-methods:52-54].
- Scheduler comparison (151M, several batch sizes) [scheduler:8-9, appendix:19-25]: WSD decay steps $\{0.1,0.2,0.3\}\times$ the EWA-run step counts; cosine $\{0.9,1.0,1.1\}\times$. Constant+EWA matches cosine and beats WSD for large batches [appendix:25]. Takeaway box [scheduler:15-17].
- Longer training needs higher EWA decay $\tau$ [appendix:75-84]: 151M models, (a) $B=256$, $0.5\times$ Chinchilla tokens; (b) $B=256$, $20\times$; (c) $B=2048$, $20\times$; LR $\in\{0.00316,0.00158,0.01264,0.00632,0.00075\}$, $\tau\in\{0.99,0.9968,0.999,0.99968,0.9999\}$. LR $0.00316$ best in all three groups; best $\tau$ grows with duration.
- Momentum $\beta_1$ sweep $[0,0.8,0.9,0.95,0.975]$: $0.95$ slightly better ($<0.02$ eval loss) than $0.9$; no momentum hurts, more so at large $B$ [optimizer:5-8, 20]. $\beta_2\in[0.95,0.99,0.999]$ ablated at $B\in[64,128,256,512]$; for $B\in[1024,\dots,8192]$ $\beta_2=0.9$ tried on 151M and worse than $0.95$ [optimizer:13-15]. Takeaway [optimizer:20-21]: $\beta_2=0.95$ helps large-batch short-duration training; $0.99,0.999,0.9995$ help long durations and small batch ($<262\text{k}$ tokens).
- Context length $2^9\sim2^{12}$: similar scaling w.r.t. batch size [ctx_len:3-6]. Width vs depth ($151\text{M}\to604\text{M}$): similar CBS under Chinchilla scaling and in the controlled comparison [ablation:10-15].
- Small batch sizes (appendix `app:all_bs`) [appendix:106-113]: linear scaling from $2^6$ to $2^{10}$ for all sizes, to about $2^{11}$ for the largest three; $B_\text{opt}=2^8$ is in the linear regime.
- Final-phase observation [appendix:12-15]: by step $10{,}000$ most runs have loss $<3.2$, by $30{,}000$ $<2.8$; to reach target $2.736$ the best run needs over $5{,}000$ fewer steps than the second best.
- Evaluation protocol [appendix:149-152]: variance across token counts $2.17\text{e-}4$ ($327{,}680$ tokens), $4.53\text{e-}5$ ($1{,}638{,}400$), $7.65\text{e-}6$ ($3{,}276{,}800$) on 151M; default 100 eval batches; evaluated at steps $2^i$, every 1000 steps, and at $0.7n,0.75n,\dots,n$ over the last $30\%$.
- Seeds / error bars: none stated. Hardware: nodes of 8 A100-80GB [appendix:232]; reproduction of Fig. 1 of Wortsman et al. 2023 across 2.4M-302M [appendix:231].
- Hyper-parameter search order: learning rate, momentum $\beta_1$, warmup steps, scheduler, context length on 151M proxies; $\beta_2,\tau$ per model size and batch size [appendix:155-156].

## 8. Reference code pointers

- Code: `https://github.com/hlzhang109/critical-batch-size` [0-abstract:4].
- Training framework: OLMo (Groeneveld et al. 2024) [appendix:233]. Root-finding: `scipy.optimize.fsolve` [appendix:174].
- Pseudocode: none.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, units of $D$ in $B^*=22.91\,D^{0.47}$.** [appendix:183] says $D$ is in billions. With $D=30$ the law gives $22.91\cdot30^{0.47}=113$, but Table `tab:more_forecast` lists $2833.31$ for "30B" [appendix:207]. The tabulated values are reproduced only if $D$ is in millions: $22.91\cdot(3\times10^4)^{0.4683}=2861$ (within $1\%$ of 2833.31; at $120$B, $5476$ vs $5415.52$). Equivalently $93.20\,N^{0.47}$ with $N=D/20$ (units of millions of tokens). So the stated units are wrong (or the table is wrong); the coefficient $22.91$ is for $D$ in millions of tokens. (audit critical_batch-9a-1, arXiv 2410.21676v4)
2. **AMBIGUITY (rounding), rounded exponent.** The model-size forecasts in `tab:more_forecast` are produced with an unrounded exponent: $93.20\cdot1500^{0.47}=2898.5$ vs the table's $2862.17$; the table matches $93.197\cdot N^{0.46828}$ ($=2862.2$ at $N=1500$, $5478.2$ at $N=6000$ vs 5478.06). A log-log least-squares fit to the five $B^*$ of Table (a) computed from $B^*=b/(5a)+1.2\cdot256$ gives exactly exponent $0.46828$, coefficient $93.197$. So "$0.47$" in the text is a rounding of $0.4683$ and the forecast table must not be reproduced from $0.47$.
3. **VERIFIED, informal Corollary 1 contradicts Corollary 2.** [1-introduction:50] says in the variance-dominant regime $0<c<1/2$ for $B^*=\Theta(D^c)$. Corollary 2 gives $c=1-a/\min\{b,2a+1\}$ [5-theory:75]. For $b\ge2a+1$, $c=(a+1)/(2a+1)>1/2$ for every $a>1$ (e.g. $a=2$, $b=10$: $c=0.6$). $c<1/2\iff\min\{b,2a+1\}<2a\iff b<2a$, so the stated range holds only for $a<b<2a$ (general range $0<c\le(a+1)/(2a+1)<2/3$). (audit critical_batch-9a-3, arXiv 2410.21676v4)
4. **VERIFIED, Table (b) nearly reproduced only by the caption's closed form.** The caption's $B^*=\big((b+5a\cdot1.2B_\text{opt})/(5a)\big)^{1/\alpha}$ [plots/scaling_laws:3] gives $\log_2B^*=9.38,9.51,10.17,10.57,11.62$ for $85\text{M}\ldots1.2\text{B}$ from the printed $a,b,\alpha$: rows 2 and 5 match the printed $9.34,9.51,10.20,10.62,11.62$ exactly and the others are within $0.05$ (plausibly from rounding $\alpha$ to 2 decimals). The defining equation $(a+b/B_\text{opt}^{\alpha})\cdot1.2B_\text{opt}=(a+b/B^\alpha)B$ ($B_\text{opt}=256$, [3-methods:25]) solved numerically does not reproduce the table: $9.65,10.20,10.68,11.16,11.00$. So for $\alpha\ne1$ the table follows the caption's closed form, which is not the root of the stated equation. The default Table (a) is reproduced exactly (all five $\log_2B^*$). (audit critical_batch-9a-4, arXiv 2410.21676v4)
5. **AMBIGUITY, "$20\%$ overhead when the batch size is doubled"** [appendix:225]. Definition 1 defines the $20\%$ overhead relative to the linear curve from $B_\text{opt}$ at $B'$, not per doubling; the sentence conflates the two.
6. **VERIFIED, undefined symbol.** [appendix:324] "the number of steps with $n:=T/B$": $T$ is undefined; elsewhere $n=D/B$ [appendix:323, 345].
7. **AMBIGUITY, ambiguous target-step formula.** [4-experiments:16] writes "for each model size $N$ and batch size $B$" at $t_\text{Chin}=C_\text{Chin}N/(\text{ctx\_len}\times B)$, but the target is defined by the $B_\text{opt}=256$ run [4-experiments:16, appendix:126-128]; with $B=256$ the formula reproduces Table `tab:target_steps` (151M: $20.34\cdot151\text{M}/(512\cdot256)\approx23{,}432$ vs $23{,}438$, the latter being $3.072\text{B}/(512\cdot256)$).
8. NIT: Theorem 3 is stated for the excess over $\sigma^2$ [5-theory:46] while the proof states it over $\min\mathcal R(\cdot)$ [appendix:327, 342]; equal here since the model is well specified. [appendix:225] "while \citep{mccandlish2018empirical}." is a dangling sentence. [appendix:4] "hyper-paragrams".
9. Scope caveat (not an error): $B^*$ is defined per target loss reached by a $B=256$ run; the fits use a single seed per configuration (none reported) and the five $(N,B^*)$ points have no uncertainty.

### 9b. Discrepancies between this paper and our files

No file in `docs/research/`, `docs/findings.md`, `tests/references.py` or `tensor_engine/` cites this paper (grep for `2410.21676`, "critical batch", "Zhang" returns only passing mentions of "critical batch size" at `docs/research/complete_d_p.md:125` and `docs/research/hyperp.md:86`). Relevant comparisons:

1. **`tensor_engine/claims/schedules.py:154-184` (`GRADIENT_NOISE_SCALE`, regime split) vs the paper's definition of CBS.** The engine uses McCandlish et al.'s noise scale: noise regime when $B<B_\text{noise}$ ($\epsilon^*\sim B$), signal regime when $B\ge B_\text{noise}$ (`claims/schedules.py:180-184`); $B_\text{noise}$ is a measured input (`probes.gradient_noise_scale`, `probes.py:179`). The paper's $B^*$ is a different, operational quantity: the $20\%$-overhead point of $Y=a+b/B$ with $B^*=b/(5a)+1.2B_\text{opt}$ [3-methods:25]; the paper relates it to $E_\min/S_\min$ (McCandlish's $B_\text{crit}=b/a$ in this parameterization) only by analogy [appendix:223-226]. Numerically $B^*$ is $b/(5a)$ plus a constant, so the paper's $B^*$ is about one fifth of $b/a$ for large $b/a$; do not equate the engine's `batch >= noise_scale` boundary with the paper's CBS without this factor.
2. **Duration dependence of the regime boundary.** `claims/schedules.py` treats the regime as an input, "B_noise varies during real training (it grows as the loss falls)" (`claims/schedules.py:178-180`). The paper's fits give an empirical size of this effect for AdamW: $B^*\propto D^{0.47}$ along the Chinchilla ray and $\propto N^{0.087}$ at fixed $D$ [3-methods:30, 46]; both are fitted, not derived, and the corresponding theory exponent is $1-a/\min\{b,2a+1\}$ for linear least squares [5-theory:75] with no counterpart claim in `tensor_engine/claims/`.
3. **Batch and LR protocol.** `sde.py` derives $\eta\propto\sqrt B$ (noise regime, normalising optimizers) at fixed tokens; the paper does not fit an LR-vs-batch rule: the best LR was a single value $3.16\times10^{-3}$ for all batch sizes $2^6\sim2^{14}$ with $\beta_2$/$\tau$ re-tuned per batch size [plots/sweep_setting:13, plots/optimal_hyperparam:3]. LR sweeps $\{0.00316,\dots,0.00075,0.01264\}$ at $B=256$ and $2048$ showed $0.00316$ best at both [appendix:80-82]. So this paper is not evidence for or against the $\sqrt B$ LR rule; it tunes $\beta_2$ and the EWA $\tau$ per batch instead. In its tables $1-\beta_2$ and $1-\tau$ tend to grow with batch size ("for large batch sizes ($>$1024), a smaller $\beta_2$" [appendix:156]); `sde.py:329-330` has $1-\beta\propto B/D$, also increasing with $B$ at fixed $D$, so the direction agrees; the paper gives no exponent to compare.
4. **EWA vs the engine's horizon rules.** The paper's constant-LR + EWA has a fixed $\tau$ per run, with larger $\tau$ for longer durations ($0.5\times\to20\times$ Chinchilla [appendix:83]); it tunes $\tau$ per run, gives no rate, and reports its constant LR as best across horizons ($0.00316$ at both $0.5\times$ and $20\times$ Chinchilla), i.e. no LR decay with horizon when EWA is used, which differs from the horizon rules of `docs/research/complete_d_p.md:104-111` (LR $\propto D^{-1/2}$ at fixed batch, for non-averaged cosine runs). Both statements are measured; they cover different protocols.
