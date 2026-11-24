# Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training
arXiv 2505.13738v2 · Shane Bergsma, Nolan Dey, Gurpreet Gosal, Gavia Gray, Daria Soboleva, Joel Hestness (Cerebras Systems) · source: references/papers/power_lines/batches.tex (the main file: `00README.json` marks it `toplevel`; it `\input`s preamble, abstract, figures/fig_hook, intro, lambda_section, cbs_section, balance_section, conclusion, and appendix; the appendix `\input`s impact, limitations, tables/*, related, figures/*, algs/*)

Anchor convention: `[lam:168]` = `[tex: lambda_section.tex:168]`; short names: `lam`=lambda_section, `cbs`=cbs_section, `bal`=balance_section, `app`=appendix, `rel`=related, `lim`=limitations, `intro`, `abs`=abstract, `pre`=preamble; figures and tables as `figures/fig_hook:12`, `tables/tab_wd_bopt:16`, `algs/alg_cbs_fitting:30`. Paths are relative to `references/papers/power_lines/`. Paper labels are given as `label`. Lines starting with `%` in the TeX are commented out and are not part of the paper; they are not transcribed. Unused figure/table files: `figures/fig_more_tepoch_scaling` (its `\input` is commented out [app:75]).

"Findings" and "Key takeaways" are the paper's highlighted boxes (`\finding`, `\takeaway` [pre:225-242]); they are numbered by a LaTeX counter in the order of appearance, which is how they are numbered below.

## 1. Scope and setting

- Optimizer and parameterization: AdamW ($\beta_1=0.9$, $\beta_2=0.95$, $\epsilon=10^{-8}$ [app:30]) with $\mu$P, base hyperparameters tuned on a 39M proxy model [lam:158, app:57-68]. Learning rate $\eta$ is the $\mu$P-adjusted per-width value; the paper tunes $\lambda$ and $B$, not $\eta$, as $D$ and $B$ scale [lam:141, lam:212].
- Models: GPT-2-like with ALiBi and SwiGLU, 111M, 266M, 610M, 1.7B, 3.3B parameters; SlimPajama; context length 2048; validation on a held-out 1.1B tokens; linear warm-up over 10% of steps then linear decay to zero [lam:150-160, app:21-41]. About 400 models in total [app:19].
- Scaling axes: model size $N$, dataset size $D$ (so tokens-per-parameter $\text{TPP}=D/N$, 1 epoch of data), batch size $B$. Studied TPP from 20 to 1280 [intro:46]. $B$ is reported in sequences (of 2048 tokens) in the figures and fitted $B$ laws [cbs:153, app:126-128].
- Content: (i) a fitted power law for the optimal AdamW timescale $\tau_{\text{opt}}$ vs TPP and the implied $\lambda_{\text{opt}}$ for any $N,D,B$ (Section 4); (ii) fitted power laws for the optimal batch size $B_{\text{opt}}$ and the critical batch size $B_{\text{crit}}$ in $D$ (not $N$, $C$ or loss); (iii) how $\lambda$ tuning changes $B$ laws; (iv) Pareto analysis of $N,D,B$ for time vs compute [abs:1-28, intro:92-100].
- Proved vs empirical: no theorems; every law is a fit to experiments ("fitted", with $R^2$ and bootstrap percentiles). Derivations in the appendix are algebraic consequences of the fitted forms (Section 5). The paper states the EMA view is a conceptual model ("it fails to account for $x_t$ depending on earlier $y_t$") [lim:5-12].

## 2. Notation and definitions

Macros (preamble.tex): `\cbs`=`\bcrit`=$B_{\text{crit}}$ [pre:122-123]; `\bopt`=$B_{\text{opt}}$ [pre:144]; `\titer`=$\tau_{\text{iter}}$ [pre:125]; `\tepochwang`=$\tau_{\text{epoch}}$ (Wang & Aitchison's quantity) [pre:126]; `\tepoch`=`\tema`=$\tau$ (this paper's timescale, note: bare $\tau$) [pre:128-129]; `\tepochopt`=`\temaopt`=$\tau_{\text{opt}}$ [pre:147-148]; `\lambdaopt`=$\lambda_{\text{opt}}$; `\etaopt`=$\eta_{\text{opt}}$; `\hatetaopt`=$\tilde\eta_{\text{opt}}$ (base $\mu$P learning rate); `\hateta`=$\tilde\eta$ [pre:121]; `\dmin`=$D_{\min}$, `\smin`=$S_{\min}$; `\dconst`=$D_{\text{const}}$, `\nconst`=$N_{\text{const}}$; `\irr`=$E_N$; `\dinfer`=$D_B$; `\tpp`=$\mathrm{TPP}$; `\lhat`=$\hat L$; `\hatf`=$\hat C$; `\ctepoch`=$c_\tau$, `\mtepoch`=$m_\tau$; `\ccbs`=$c_{B_{\text{crit}}}$, `\mcbs`=$m_{B_{\text{crit}}}$; `\cbopt`=$c_{B_{\text{opt}}}$, `\mbopt`=$m_{B_{\text{opt}}}$; `\cetad`=$c_{\eta_D}$, `\metad`=$m_{\eta_D}$; `\bdeepseek`=$B_{\text{deepseek}}$; `\cbszhang`=$B_{\text{zhang}}$; `\boptcond`=$B_{\text{opt}|\lambda}$; `\maxlr`=$1.6\text{e-}02$, `\maxlrdetail`=$1.62\text{e-}02$ [pre:113-114]; `\Rtwo`=$R^2$; `\flops`=FLOPs. [pre:110-202]

- $N$ parameters, $D$ tokens, $B$ batch size (sequences in reported laws; tokens inside the $\tau$ computation [app:126-128]), $S$ optimization steps, $C$ FLOPs, $C\approx6ND$ [cbs:213].
- **AdamW** `eq:adamw` [lam:61-63]: $\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\dfrac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$, with $\eta$ the $\mu$P-adjusted LR.
- **EMA view** [lam:59-79] (credited to Wang & Aitchison): AdamW matches the EMA $y_t=(1-\alpha)y_{t-1}+\alpha x_t$ with $y_t=\theta_t$, $\alpha=\eta\lambda$, $x_t=-\frac1\lambda\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$; $1/\alpha=1/(\eta\lambda)=\tau_{\text{iter}}$ measures the number of steps averaged; $\tau_{\text{epoch}}=\tau_{\text{iter}}/M$ with $M$ iterations per epoch [lam:81-85].
- **Timescale for LLM pre-training** `eq:tepoch` [lam:103-117]: since there is one epoch, normalize by the total step count $S=D/B$:
$$\tau=\tau_{\text{iter}}/S=\frac{B}{\eta\lambda D}.$$
  Footnote [lam:105-110]: because $\tau$ depends on $\eta$ it varies during LR decay; $\tau$ is computed at peak LR; "if two training runs share the same LR schedule (shape) and $\tau$ (at peak LR), their final AdamW timescale ... will match, even if $B$ differs".
- **$\mu$P LR** [lam:27-32, app:266-272]: with proxy width $d_p$ (written $P$ in the appendix) and target width $d_t$ ($W$): $\eta_{\text{opt}}=(d_p/d_t)\tilde\eta_{\text{opt}}=\rho\tilde\eta_{\text{opt}}$, $\rho=P/W$.
- **Trade-off curve** `eq:tradeoff` [cbs:53-55] (from McCandlish et al.): $S/S_{\min}-1=(D/D_{\min}-1)^{-1}$, with $D_{\min}$ the asymptotically minimal tokens to reach loss $\hat L$ (achieved with $B_{\text{opt}}$) and $S_{\min}$ the asymptotically minimal steps ($B\to\infty$) [cbs:56-60].
- **Definition `def:cbs`** [cbs:68-72]: the critical batch size at $\hat L$, from the fit of `eq:tradeoff`, is $B_{\text{crit}}=D_{\min}/S_{\min}$.
- **Extra data** `eq:s_extra` [cbs:79-81]: $D=D_{\min}(1+B/B_{\text{crit}})$ for a given $B$; at $B=B_{\text{crit}}$, $2\times D_{\min}$ tokens and $2\times S_{\min}$ steps. "Eq. `eq:s_extra`, `eq:tradeoff` also imply $B_{\text{opt}}$ is theoretically equal to 1" [cbs:97].
- **$B_{\text{crit}}$ of Zhang et al.** [cbs:113]: the $B$ where $D=1.2\times D_{\min}$; converted by $B_{\text{crit}}=5B_{\text{zhang}}$ [rel:152-167].
- **Chinchilla loss** `eq:chinchilla` [bal:7-9]: $L(N,D)=E+N_{\text{const}}N^{-\alpha}+D_{\text{const}}D^{-\beta}$.
- **Batch-specific loss law** [cbs:192]: $L_B(D)=E_N+D_{\text{const}}D^{-\beta}$ (fitted per $B$ and $N$); inverse $D_B=L_B^{-1}(\hat L)=\big(D_{\text{const}}/(\hat L-E_N)\big)^{1/\beta}$ [cbs:195].
- **Time model** [bal:49-56]: $\text{Training Time}\propto\text{Total FLOPs}/B$, i.e. $6ND/B=6N\cdot S$ for $\text{FLOPs}\approx6ND$.
- **Extended EMA with time-varying smoothing** (Appendix `sec:ema_lr`, following Bergsma et al. 2025 "straight to zero") [app:329-359]: $y_t=\sum_{i=1}^t\big(\prod_{j=i+1}^t(1-\alpha_j)\big)\alpha_ix_i$ with $\alpha_1=1$, coefficient $c_{t,i}=\big(\prod_{j=i+1}^t(1-\alpha_j)\big)\alpha_i$, $y_t=\sum_ic_{t,i}x_i$; for AdamW $\alpha_t=\eta_t\lambda$.
- $\lambda$ conditional batch optimum $B_{\text{opt}|\lambda}$ [app:571-575]: the loss-minimizing $B$ when $\lambda$ is fixed rather than tuned ("conditional optimum").

## 3. Assumptions

- $\mu$P is used for all runs, so $\eta$ is set by the $\mu$P rule and not re-tuned; the paper says that whether a full $\eta\times\lambda$ sweep would give better models is not feasible to check [lim:34-42, app:246-257].
- The $\tau_{\text{opt}}$ and $\lambda_{\text{opt}}\propto B$ results hold for $B$ below $B_{\text{crit}}$: $\tau_{\text{opt}}$ is roughly constant in $B$ "but only up to a certain point, after which $\tau_{\text{opt}}$ begins to drift. The drift point corresponds to the critical batch size" [lam:171-177]. Footnote [lam:178-189]: training with $B>B_{\text{crit}}$ is like less effective data, lowering effective TPP, which by the power law raises $\tau_{\text{opt}}$ and lowers $\lambda_{\text{opt}}$. The practical regime is $B_{\text{opt}}\le B\le B_{\text{crit}}$ [lam:206-210, lim:95-100]. The algorithm for the $\tau$ law takes a "small batch size $B$" as input [algs/alg_tepoch_fitting:7].
- Single-epoch LLM pretraining only; differences from multi-epoch regimes (Wang & Aitchison) are noted and left open [lim:44-49]. Single dataset, vocabulary and context length [lim:51-58]. Precision not studied [lim:60-66].
- EMA caveat [lim:5-12]: treats $y_t$ as a function of independent updates $x_t$ although $x_t$ depends on earlier $y$; "a useful conceptual model".
- $B_{\text{crit}}$ estimation: only interpolated points are reliable; each $L_B(D)$ power law needs at least 3 points; $B$ sampled logarithmically and `eq:tradeoff` fitted in log space [app:458-473]. Fits are worse at very small $B$: "smaller batches are not monotonically more efficient"; `eq:tradeoff` predicts $D\to D_{\min}$ as $B$ decreases but loss degrades below some $B$ [cbs:97-110, cbs:240-242, lim:70-76].
- Chinchilla assumption used for the "$B_{\text{crit}}$ is a power law in loss at fixed TPP" derivation: $\alpha\approx\beta$ [app:548-549].
- Time model $\propto\text{FLOPs}/B$ assumes full data parallelism (no model parallelism); an alternative model with time $\propto$ steps gives a different frontier [bal:211-234].
- Setting of $\lambda$ in largest runs: for $B$ where $\lambda$ was not tuned, it is set from the $\tau_{\text{opt}}$ law [cbs:148-151, tables/tab_train_steps:7-9].

## 4. Rules and fitted laws

All of these are **fitted** to measurements (not derived). $R^2$ and percentile intervals are as reported.

| Quantity | Form | Fitted values and fit quality as stated | Anchor |
|---|---|---|---|
| AdamW timescale | $\tau=B/(\eta\lambda D)$ | definition | `eq:tepoch` [lam:115-117] |
| Optimal timescale vs TPP | $\tau_{\text{opt}}(\text{TPP})=c_\tau\cdot\text{TPP}^{m_\tau}$ | $c_\tau=1.084$, $m_\tau=-0.527$ ("our fit values" [app:203-204]); $R^2=0.975$; 10th/90th percentile of fitted $m_\tau$ over bootstraps (re-fit on 80% of points, 1000 times): $(-0.529,-0.507)$; "around 1.0 at 1 TPP, decreasing to 0.01 at 1000 TPP" [lam:256-262]; also written $\propto(D/N)^{-0.5}$ in Key takeaway 1 [lam:312]; the text of the comparison with Power Scheduler uses $m_\tau=-0.520$ [app:185] | `eq:tepoch_scaling` [lam:129-132] |
| Optimal weight decay | $\lambda_{\text{opt}}=\dfrac{B}{\eta\,D\,\tau_{\text{opt}}(\text{TPP})}=\dfrac{B\cdot\text{TPP}^{-m_\tau}}{c_\tau\,\eta\,D}$ | follows from the two rows above, $\eta$ the $\mu$P-adjusted LR | `eq:lambdaopt` [lam:143-146] |
| $\lambda_{\text{opt}}$ vs $B$ | $\lambda_{\text{opt}}\propto B$ at fixed $N,D$ ($\tau_{\text{opt}}$ constant in $B$) up to $B_{\text{crit}}$ | e.g. 610M, 20 TPP: $\tau_{\text{opt}}$ "stable around 0.21 for $B\in[63,2016]$"; the lower boundary over $\eta$ sweeps is a bowl with minimum 0.21 | Finding 1 [lam:168-169]; `figures/fig_tepochs:12-19` |
| Optimal LR from the $\tau$ law (at fixed $\lambda,B,N$) | $\eta_{\text{opt}}=B\cdot c_{\eta_D}\cdot D^{m_{\eta_D}}$ with $c_{\eta_D}=\dfrac{N^{m_\tau}}{\lambda\,c_\tau}$, $m_{\eta_D}=-(m_\tau+1)$ | with $m_\tau=-0.520$: $m_{\eta_D}=-0.48$; Power Scheduler (shen2024power) $m_{\eta_D}=-0.51$, $c_{\eta_D}=4.6$ (per sequence length 4096; /4096 = 0.0011); with $N=28\text{M}$, $\lambda=0.1$, $c_\tau=1.084$, $m_\tau=-0.527$: $c_{\eta_D}=0.0011$ | [lam:293-307, app:138-197] |
| Optimal batch size | $B_{\text{opt}}=c_{B_{\text{opt}}}D^{m_{B_{\text{opt}}}}$ (sequences) | tuned-$\lambda$ fit $B_{\text{opt}}=0.0306\,D^{0.383}$, $R^2=0.984$ [tables/tab_wd_bopt:16]; bootstrap 10th/90th percentile of $m_{B_{\text{opt}}}$: $(0.367,0.391)$ [cbs:257-258]; summarized as $B_{\text{opt}}\propto D^{0.4}$ [cbs:330] | Finding 5 [cbs:251-262]; `figures/fig_hook` (middle) |
| Critical batch size | $B_{\text{crit}}(D_{\min})=c_{B_{\text{crit}}}\cdot D_{\min}^{m_{B_{\text{crit}}}}$ | bootstrap 10th/90th percentile of $m_{B_{\text{crit}}}$: $(0.491,0.526)$; $R^2=0.940$ [cbs:254-259]; $B_{\text{crit}}\propto D^{0.5}$ [cbs:330]; the converted comparison with Zhang et al. gives "our own" coefficient $0.0471$ and exponent $0.462$ [rel:171-177] (units: $B$ in sequences, $D$ in tokens) | `eq:cbs_scaling` [cbs:220-224] |
| Zhang et al. fit (for comparison) | $B_{\text{zhang}}=22.91\,D^{0.47}$ ($B$ in tokens) | converted ($\times5$, $\div2048$): $B_{\text{zhang}}=0.0559D^{0.47}$ ($B_{\text{crit}}=5B_{\text{zhang}}$); "0.47 vs. 0.462"; by the paper's own $B_{\text{crit}}=5B_{\text{zhang}}$ this is a $B_{\text{crit}}$-scale law, not a $B_{\text{opt}}$ one | [cbs:113-121, rel:132-179] |
| DeepSeek fit (for comparison) | $B_{\text{opt}}=0.292\,C^{0.3271}$ (in tokens) | from bi2024deepseek | [cbs:23] |
| Extra data / FLOPs at $B>B_{\text{opt}}$ | $D=D_{\min}(1+B/B_{\text{crit}})$; $C_+(N,D_{\min},B)=C(N,D_{\min})\,(1+B/B_{\text{crit}}(D_{\min}))$ | derived | `eq:s_extra` [cbs:79-81], `eq:flops_extra` [bal:82-84] |
| Time-minimizing batch under budget $\hat C$ | $B(N,D_{\min})=\big(\hat C/C(N,D_{\min})-1\big)B_{\text{crit}}(D_{\min})$ | derived | `eq:b_equation` [bal:99-101] |
| Chinchilla fit used for Pareto | $\alpha=0.313\approx\beta=0.282$, optimal TPP $\approx20.6$ at $\hat L=2.6$ | fitted on the paper's $B_{\text{opt}}$ runs | [bal:149-154] |

Fixed-$\lambda$ fits of $B_{\text{opt}}$ (`tab:wd_bopt`, caption, paraphrased: different fixed $\lambda$ settings systematically change the fitted $B_{\text{opt}}$ power law and give poorer fit quality (lower $R^2$); fitted parameters change with $\lambda$ and so do the projected $B_{\text{opt}}$ values, in sequences, for different token budgets $D$) [tables/tab_wd_bopt:3-18]:

| Weight decay | Scaling law | $R^2$ | $D=10^{10}$ | $D=10^{11}$ | $D=10^{12}$ |
|---|---|---|---|---|---|
| 0.4 | $B_{\text{opt}}=0.0006\,D^{0.607}$ | 0.706 | 587 | 2377 | 9615 |
| 0.2 | $B_{\text{opt}}=0.0012\,D^{0.543}$ | 0.926 | 323 | 1128 | 3937 |
| 0.1 | $B_{\text{opt}}=0.0123\,D^{0.429}$ | 0.972 | 240 | 644 | 1729 |
| 0.05 | $B_{\text{opt}}=0.384\,D^{0.270}$ | 0.689 | 192 | 358 | 667 |
| 0.025 | $B_{\text{opt}}=10.3\,D^{0.120}$ | 0.161 | 163 | 215 | 284 |
| Tuned | $B_{\text{opt}}=0.0306\,D^{0.383}$ | 0.984 | 207 | 500 | 1207 |

Tuning $\lambda$ vs $\eta$ (`tab:lr_v_wd`, 610M, 20 TPP, validation loss; bold = best in column) [tables/tab_lr_v_wd.horizontal:3-11]:

| $\tilde\eta$ | $\lambda$ | $B$=63 | 126 | 252 | 504 | 1008 | 2016 | 4032 | 8064 |
|---|---|---|---|---|---|---|---|---|---|
| $1.6\text{e-}02$ | 0.1 | 2.595 | 2.570 | **2.563** | 2.573 | 2.599 | 2.649 | 2.755 | 2.923 |
| Tuned | 0.1 | 2.583 | 2.570 | **2.563** | 2.571 | 2.597 | **2.625** | 2.754 | 2.923 |
| $1.6\text{e-}02$ | Tuned | **2.579** | **2.565** | **2.563** | **2.570** | **2.592** | 2.637 | **2.733** | **2.891** |

Text on it [lam:226-231, lam:241-245]: tuning $\lambda$ (with $\mu$P-proxy-tuned $\eta$) was "strictly superior in 6 of 8 cases"; for a 111M 200TPP model default HPs give loss 2.810, tuning $\eta$ gives 2.808, tuning $\lambda$ gives 2.805; "optimizing $\lambda$ alone is viable and effective". Default $\lambda=0.1$ is "only optimal at specific $B$, and this $B$ changes with TPP" [app:100-102].

Findings and takeaways (verbatim substance of the boxed claims):
- Finding 1 [lam:168]: "The optimal $\tau$ remains stable as $B$ scales; $\lambda_{\text{opt}}$ scales linearly with $B$ (`fig:tepochs`)." Also: if $\eta$ is tuned instead, "$\eta_{\text{opt}}$ fails to scale with $B$ up to $B_{\text{crit}}$": there is a maximum $\eta$ above which loss spikes occur from which training does not recover; "training stability is more fundamental than timescale" [lam:191-196].
- Finding 2 [lam:212]: "With AdamW, we should adjust $\lambda$, not $\eta$, as $B$ changes."
- Finding 3 [lam:247]: "$\tau_{\text{opt}}$ decreases as a power law in TPP; the law holds at scale (`fig:hook`, left)." Four points not used in fitting (e.g. 3.3B at 30 TPP) generalize "across at least 3 orders of magnitude in compute" [lam:268-278].
- Key takeaway 1 [lam:309-315]: find $\tau_{\text{opt}}$ for small $N,D$ by tuning $\lambda$; $\tau_{\text{opt}}\propto(D/N)^{-0.5}$; at larger $N,D$ set $\lambda_{\text{opt}}$ via `eq:lambdaopt`.
- Finding 4 [cbs:232]: `eq:tradeoff` provides a decent fit to the trade-off between training time and compute (examples in `fig:cbs_panels`, `fig:quad_cbs_fits`).
- Finding 5 [cbs:251]: $B_{\text{opt}}$ and $B_{\text{crit}}$ obey power laws in $D$ and $D_{\min}$, not in $C$ or $L$.
- Finding 6 [cbs:300]: weight decay affects the accuracy of fitted batch-size scaling laws: with fixed $\lambda$, increasing $\lambda$ raises estimated $B_{\text{opt}}$ "because the fundamental scaling variable is the AdamW timescale $\tau=B/(\eta\lambda D)$: when $\lambda$ increases, the batch size that minimizes loss must increase proportionally to preserve the optimal $\tau$" [cbs:310-315]; similar distortions for $B_{\text{crit}}$ [cbs:325-326].
- Key takeaway 2 [cbs:328-333]: $B_{\text{opt}}\propto D^{0.4}$, $B_{\text{crit}}\propto D^{0.5}$; trade-offs from `eq:s_extra` (FLOPs $\propto D$, time $\propto S=D/B$).
- Finding 7 [bal:156]: overtrained, but not undertrained, models are on the FLOPs vs time Pareto frontier. Finding 8 [bal:180]: when $B\gg B_{\text{opt}}$ it is Pareto-inefficient to train to 20 TPP ("always suboptimal to train a model with a large $B$ to 20 actual TPP"). Finding 9 [bal:208]: the Pareto-optimal settings depend on the time/parallelism model. Finding 10 [bal:236]: inaccurate $B_{\text{crit}}$ scaling leads to inaccurate Pareto-optimal configurations. Key takeaway 3 [bal:263-268].

Experimental details table (`tab:model_info`) [tables/tab_model_info:6-11]:

| Model | $d_{\text{model}}$ | $n_{\text{layers}}$ | $d_{\text{head}}$ |
|---|---|---|---|
| 111M | 768 | 10 | 64 |
| 266M | 768 | 32 | 64 |
| 610M | 2048 | 10 | 64 |
| 1.7B | 2048 | 32 | 64 |
| 3.3B | 2048 | 64 | 64 |

Training set sizes (`tab:train_steps`) [tables/tab_train_steps:15-34]: columns Model, TPP, $D$, number of $B$ tried, number of $B$ with $\lambda$ tuned: 111M: 20 / 2.19B / 8 / 8; 80 / 8.76B / 8 / 8; 200 / 21.9B / 7 / 7; 320 / 35.0B / 8 / 8; 1280 / 140.1B / 6 / 1. 266M: 20 / 5.31B / 7 / 7; 80 / 21.2B / 7 / 7; 320 / 85.0B / 6 / 6; 1280 / 339.8B / 1 / 0. 610M: 20 / 12.1B / 8 / 8; 80 / 48.5B / 7 / 7; 200 / 121.3B / 6 / 6; 320 / 194.1B / 2 / 1. 1.7B: 20 / 34.3B / 7 / 7; 80 / 137.2B / 7 / 1; 320 / 548.6B / 1 / 0. 3.3B: 20 / 66.5B / 1 / 0; 23 / 76.5B / 1 / 0; 30 / 99.8B / 2 / 1. (Additional $\eta$ sweeps at each $B$ at 610M 20 TPP.)

$\mu$P proxy-tuned base HPs (`tab:mup_hps`) [tables/tab_mup_hps:6-9]: $\sigma_{W,\text{base}}=8.67\text{e-}02$; $\tilde\eta=1.62\text{e-}02$ (macro `\maxlrdetail`); $\alpha_{\text{input}}=9.17$; $\alpha_{\text{output}}=1.095$. Proxy: width 256, 24 layers, head size 64, 800M tokens, batch 256 sequences, context 2048, 350 random configurations over base LR, base init std, embedding and output-logit scaling factors, top-performing values used [app:61-68].

## 5. Derivations, theorems, propositions

None are formal theorems. Definitions are in Section 2. Derived relations (the paper's own algebra, all with the stated inputs):

- **Derivation of `eq:s_extra`** (Appendix `sec:cbs_derivations`) [app:432-451]: `eq:tradeoff` $\iff(D-D_{\min})(S-S_{\min})=D_{\min}S_{\min}\iff DS-DS_{\min}-SD_{\min}=0$; with $S=D/B$: $D^2/B-DS_{\min}-DD_{\min}/B=0\Rightarrow D=D_{\min}+BS_{\min}=D_{\min}(1+B/B_{\text{crit}})$ using $S_{\min}=D_{\min}/B_{\text{crit}}$. Uses `def:cbs`.
- **$B_{\text{crit}}$ from two runs (3.3B)** [app:500-528]: runs at 23 TPP with $B=2016$ (loss 2.1688) and 30 TPP with $B=4032$ (loss 2.1695), assumed to share $B_{\text{crit}}$ and $D_{\min}$: with $r=D_2/D_1=30/23$, $B_{\text{crit}}=(B_2-rB_1)/(r-1)$ gives $B_{\text{crit}}=4610$ as printed (recomputation gives 4608), $D_{\min}\approx16$ TPP.
- **$\eta_{\text{opt}}$ from the $\tau$ law** [app:146-171]: from `eq:tepoch` and `eq:tepoch_scaling`, with $\lambda,B,N$ fixed, $\frac{B}{\eta_{\text{opt}}\lambda D}=c_\tau(D/N)^{m_\tau}\Rightarrow\eta_{\text{opt}}=B\big(N^{m_\tau}/(\lambda c_\tau)\big)D^{-(m_\tau+1)}$. Matches the form of Power Scheduler Eq. (1) [lam:299-301]; with the $\mu$P LR $\eta=\rho\tilde\eta$ the coefficient becomes $c_{\eta_D}=\dfrac{N^{m_\tau}}{\lambda\rho c_\tau}$ and with $N\propto LW^2$, $\rho\propto1/W$, $m_\tau\approx-0.5$: $c_{\eta_D}\propto L^{-0.5}$, independent of width $W$, depending on depth [app:207-231].
- **$\mu$P and $N$** [app:286-304]: with fixed aspect ratio $N\propto W^3$, $\mu$P gives $\eta_{\text{opt}}\propto W^{-1}\propto N^{-1/3}$, matching porian2024resolving's fit $\eta_{\text{opt}}\propto N^{-1/3}$ at 20 TPP.
- **$B$ that preserves $\tau_{\text{opt}}$** [app:582-587]: from $\tau=B/(\eta\lambda D)$ and $\tau_{\text{opt}}\propto(D/N)^m$, at constant $\eta,\lambda,N$: $B\propto D^{m+1}$, with $m+1\approx0.47$ "for our data". The fixed-$\lambda$ exponents in `tab:wd_bopt` deviate from this, which the paper attributes to optimal $B$ near or above $B_{\text{crit}}$ for small $D$ and large $\lambda$ [app:587-597].
- **$B_{\text{crit}}$ vs loss at fixed TPP** [app:530-560]: with $\hat r=D/N$ fixed and $\alpha\approx\beta$, $L(D)=E+K_{\text{const}}D^{-\alpha}$, $K_{\text{const}}=N_{\text{const}}\hat r^\alpha+D_{\text{const}}$; a power law of $B_{\text{crit}}$ in $D$ then gives a power law in $L$ at fixed TPP (explains the apparent loss-law trend in `fig:related`).
- **$\tau$ is independent of step count** [app:402-409, `figures/fig_emas_tepoch`]: for three step counts (557, 5568, 55680 steps, linear warm-up 10% then linear decay to zero, 111M $\mu$P peak LR) with $\lambda$ adjusted to the same $\tau$ ("decreasing $\lambda$ proportional to the increase in $S$"), the extended-EMA coefficients $c_{t,i}$ have the same shape over normalized time; non-initial coefficients shrink $10\times$ per $10\times$ steps and the initial-weight coefficient $c_{t,0}$ is equal across scales [app:394-400]. The equivalence "breaks down when $B>B_{\text{crit}}$" [app:407-409].
- **Gradient-noise-scale comparison** [rel:50-70]: stated as context (McCandlish et al. GNS vs measured $B_{\text{crit}}$; Merrill et al. find GNS underestimates $B_{\text{crit}}$).
- **LAMB/BERT check** [rel:3-30]: applying the paper's fitted $B_{\text{crit}}$ law at $D=85.2$B tokens "we obtain an estimated $B_{\text{crit}}$ of about 12M tokens"; BERT's 65K-token batch and LAMB's 4M tokens are below it; LAMB reports no speedup from 65536 to 131072 sequences (16.8M tokens), "exactly where $B$ exceeds our predicted $B_{\text{crit}}$".

## 6. Derivation logic / heuristics

1. Start from Wang & Aitchison: AdamW weights as an EMA with timescale $1/(\eta\lambda)$; they found optimal $\tau_{\text{epoch}}$ stable in $N,D$ on image tasks [lam:52-85].
2. For one-epoch LLM training normalize by total steps: $\tau=B/(\eta\lambda D)$ [lam:103-117].
3. Hypothesis: when moving from compute-efficient to overtrained LLMs "updates can be integrated over a smaller fraction of the data", so $\tau_{\text{opt}}$ decreases as a power law in TPP [lam:125-132]; fit it from the optimal $\tau$ at each $(N,D)$ over $(\lambda,B)$ pairs [lam:251-252, app:110-134].
4. Use the $\mu$P-adjusted $\eta$ and set $\lambda_{\text{opt}}$ from $\tau_{\text{opt}}$ (`eq:lambdaopt`) rather than adjusting $\eta$ with $D$ or $B$ [lam:141-146, app:246-257]. Justification offered: empirically $\lambda$ follows a predictable linear relation with $B$ (Finding 1) while $\eta$ is capped by stability; tuning $\lambda$ was better in 6 of 8 cases (`tab:lr_v_wd`) [lam:212-245].
5. $B_{\text{opt}},B_{\text{crit}}$: with well-tuned $\lambda$ (via the $\tau$ law at large scale), fit $L_B(D)$ per $B$, invert to get $D_B$ at a loss target, fit `eq:tradeoff`, take $B_{\text{crit}}=D_{\min}/S_{\min}$, then fit $B_{\text{crit}}$ vs $D_{\min}$ (Algorithm `alg:cbs_fitting`) [cbs:155-224]. The LR-schedule/optimizer-agnostic method avoids needing the step count to reach $\hat L$ a priori.
6. Fixed-$\lambda$ practice distorts $B$ laws because the optimal batch compensates for a wrong $\tau$ (`finding:wd_bopt`) [cbs:300-326, app:562-617].
7. Pareto analysis: `eq:flops_extra` and `eq:b_equation` give the time-compute trade-off from $B_{\text{crit}}(D_{\min})$ and iso-loss contours of `eq:chinchilla` [bal:46-145].
8. Related-work remarks by the authors (not tested): fixed-$\lambda$ studies bias $B$ laws; $\eta_{\text{opt}}$ surge/decrease above $B_{\text{crit}}$ (li2024surge, filatov2024time) has an analogue for $\lambda_{\text{opt}}$ in AdamW [lam:183-189]; the only prior work recommending scaling weight decay with $B$ is Loshchilov & Hutter, who suggest $\lambda\propto\sqrt B$ with the independent (decoupled) form of weight decay, "not evaluated systematically", and in dependent implementations any $\eta\propto B$ or $\sqrt B$ already increases the effective decay [rel:211-221]. Optimal LR vs $B$ in prior work: linear and square-root rules [rel:190-194]. Effective LR view: $\tau$ and the batch-normalized effective LR $\eta\lambda/B$ are equivalent at fixed $D$ [rel:257-259].

## 7. Empirical claims

- **Optimal $\tau$ vs $B$ at 610M, 20 TPP** [`figures/fig_tepochs:12-19`]: for each $B$ sweep $\lambda$ and find $\tau_{\text{opt}}$; stable around 0.21 for $B\in[63,2016]$, so $\lambda_{\text{opt}}$ scales linearly with $B$ over this range; when sweeping $\eta$ instead, smallest $B$ have $\tau_{\text{opt}}$ within $2\times$ of 0.21 but it drifts higher as $B$ increases. Same for other scales [`figures/fig_more_wd_scaling:29-33`]: "optimal weight decay increases linearly over small batch sizes until $B>B_{\text{crit}}$" for 111M, 266M, 610M, 1.7B [app:92-98].
- **$\tau_{\text{opt}}$ vs TPP** (`fig:hook`, left) [`figures/fig_hook:12-19`]: power law with $R^2=0.975$; faded markers (not used in fitting) include a 3.3B 30 TPP run, "training a 3.3B-30TPP model requires $1000\times$ the FLOPs compared to the 111M-20TPP model" [lam:268-278].
- **$B_{\text{opt}}$ and $B_{\text{crit}}$ vs $D$** (`fig:hook`, middle and right) [cbs:253-262]: $R^2=0.984$ and $0.940$; fitted $B_{\text{crit}}$ exponent "very close" to Zhang et al.'s [cbs:264-269]; plots of $B_{\text{opt}}$ vs $C$ and $B_{\text{crit}}$ vs loss show parallel lines at fixed $N$ or TPP rather than a single power law (`fig:related`) [cbs:275-288]; DeepSeek's recommended $B$ generally falls between the paper's $B_{\text{opt}}$ and $B_{\text{crit}}$ [cbs:290-296].
- **$\lambda$ affects $B_{\text{opt}}$ and $B_{\text{crit}}$ fits** [tables/tab_wd_bopt; app:599-617]: e.g. 111M, loss target 3.03: tuned-$\lambda$ $B_{\text{crit}}=867$ vs 707 with fixed $\lambda=0.1$.
- **Pareto** (`fig:paretos`) [bal:147-206, `figures/fig_paretos:12-19`]: loss target $\hat L=2.6$; model sizes 150M, 210M, 550M, 1.1B, 2.1B giving iso-loss contour points from 150M 600 TPP to 2.1B 2 TPP; overtrained models are on the frontier when time $\propto\text{FLOPs}/B$; observed runs: 266M 80 TPP dominate 610M 20 TPP at large $B$ (not iso-loss); with time = steps a different frontier (larger undertrained models) emerges.
- **Seed variance** [app:50-55]: 111M 20 TPP repeated 4 additional times at 6 HP settings; standard deviation of validation loss below 0.003.
- **Comparison with Zhang et al.** [rel:72-127]: different setup (constant LR, weight averaging, no weight decay, context 512, C4, HP sweep only at 151M).

## 8. Reference code pointers

- No code repository is named in the TeX. Algorithms given as pseudocode: Algorithm `alg:tepoch_fitting` [algs/alg_tepoch_fitting:2-23] (for each $N$, each $D\in\{10N,20N,80N,320N,\dots\}$, each $\lambda$ in a range: train, $\tau=B/(\eta\lambda D)$, record validation loss; $\tau_{\text{opt}}=\arg\min$; fit $c_\tau,m_\tau$ on the points $\langle\text{TPP}=D/N,\tau_{\text{opt}}\rangle$; input: small $B$ and optimal per-$N$ learning rates) and Algorithm `alg:cbs_fitting` [algs/alg_cbs_fitting:2-32] (for each $N$ and $B$: train over $D\in\{10N,20N,80N,320N,\dots\}$, fit $L_B(D)=E_N+D_{\text{const}}D^{-\beta}$; for each loss target and $B$: $D_B=L_B^{-1}(\hat L)$, $S=D_B/B$; fit $D_{\min},S_{\min}$ for `eq:tradeoff`; $B_{\text{crit}}=D_{\min}/S_{\min}$; fit $c,m$ in $B_{\text{crit}}=cD_{\min}^m$). The $\tau_{\text{opt}}$ is taken as the analytic minimum of a parabola fitted in log space to $\langle L,\tau\rangle$ points, keeping only the lowest-loss point per $\tau$ [app:117-124].
- Hardware: Cerebras CS-3; 610M, 20 TPP models take about 6 hours each [app:46-48].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. VERIFIED. $m_\tau$ is given as $-0.520$ [app:185] and as $-0.527$ two paragraphs later as "our fit values" [app:203-204] (and $m+1\approx0.47$ in [app:586] matches $-0.527$). The derived $m_{\eta_D}=-(m_\tau+1)$ is $-0.48$ with $-0.520$ [app:185] but $-0.473$ with $-0.527$.
2. AMBIGUITY (likely read off the plot). [lam:256-257] states "optimal $\tau$ around 1.0 at 1 TPP, decreasing to 0.01 at 1000 TPP". With the fitted $c_\tau=1.084$, $m_\tau=-0.527$ [app:203-204], $\tau_{\text{opt}}(1000)=1.084\times1000^{-0.527}\approx0.0284$, not 0.01 (the 20-TPP value $1.084\cdot20^{-0.527}=0.224$ is within about 6% of the "about 0.21" of `fig:tepochs`). The "0.01" may be read off the plot, but it is a factor of about 3 off the quoted fit.
3. SUSPECTED. `tab:wd_bopt` row $\lambda=0.4$: $B_{\text{opt}}=0.0006\,D^{0.607}$ gives $0.0006\times10^{10\times0.607}\approx705$ at $D=10^{10}$ and $\approx2850$ at $10^{11}$, but the table lists 587 and 2377 [tables/tab_wd_bopt:11]. The three listed projections (587, 2377, 9615) all fit coefficient $0.000500$ with exponent $0.607$ exactly, so the printed coefficient 0.0006 is the error. The other five rows are consistent with their stated laws (e.g. tuned: $0.0306\times10^{3.83}=207$).
4. AMBIGUITY. $B_{\text{crit}}$ exponent bookkeeping: [cbs:264-265] reads "Our fitted ... exponent is very close to that from Zhang: 0.47 vs. 0.462", [cbs:118] and [rel:142, 171] give Zhang's exponent as 0.47, and [rel:177] "0.47 vs. 0.462" with ours as the second; so ours is 0.462 and Zhang's 0.47 (the order in [cbs:265] is ambiguous). But the paper's own bootstrap 10th/90th percentile for $m_{B_{\text{crit}}}$ is $(0.491,0.526)$ [cbs:258-259], which excludes 0.462; the paper says $m_{B_{\text{crit}}}$ is "higher when fitted over all points (as opposed to only small-scale runs)" [cbs:259-262], so 0.462 is apparently from a different (small-scale) fit than the bootstrap, but this is not stated at [rel:171-177]. Key takeaway 2 uses $D^{0.5}$ [cbs:330].
5. DIFFERING ASSUMPTION (cosmetic). $\alpha=0.313$ vs $\beta=0.282$ [bal:152-153] are described as "$\approx$"; the appendix argument for $B_{\text{crit}}$ as a power law in loss at fixed TPP assumes $\alpha\approx\beta$ [app:548-549].
6. Checked and correct: $B_{\text{crit}}$ for 3.3B: $r=30/23$, $(4032-r\cdot2016)/(r-1)\approx4608$ (paper prints 4610) [app:524-528]; Zhang coefficient conversion $22.91\times5/2048=0.0559$ and $0.0559/0.0471\approx1.19$ [rel:169-175]; $c_{\eta_D}=N^{m_\tau}/(\lambda c_\tau)$ at $N=28$M gives 0.0011 [app:202-205]; $D=D_{\min}(1+B/B_{\text{crit}})$ derivation [app:432-451]; $\tau_{\text{opt}}(20)=1.084\cdot20^{-0.527}=0.224$ (about 6% above the figure's 0.21); "6 of 8" in `tab:lr_v_wd` (tie at $B=252$, $\eta$-tuning better at $B=2016$).
7. Unrefereed (audit): Power Lines converts Zhang et al.'s law reading D and $B^*$ in tokens [rel:142, 158-171], which matches neither Zhang's stated units nor its forecast table (3758 vs 2833 sequences at 30B); with D in millions of tokens and $B^*$ in 512-token sequences the converted coefficient is about 0.043-0.044, ~8% below 0.0471, not 19% above.

### 9b. Discrepancies with our files

Compared: `CLAUDE.md`, `tensor_engine/sde.py`, `tensor_engine/claims/schedules.py`, `tests/test_batch_duration.py`, `docs/research/complete_d_p.md`, `docs/research/completep.md`, `docs/research/gqa_mup.md`, `docs/research/preconditioned_transfer.md`.

Agreements (checked): the product $\eta\lambda\propto B/D$ (constant $\tau$) from `CLAUDE.md:27-28` ($\eta,\lambda\propto\sqrt{B/D}$) equals the paper's $\tau=B/(\eta\lambda D)$ held constant, and the claim "$\lambda_{\text{opt}}\propto B$ at fixed $\eta$, $D$" has the same $\eta\lambda$ dependence as the engine's $\eta\lambda\propto B$ at fixed $D$ (our computation). `docs/research/complete_d_p.md:101-102` says Complete(d)P's rule is "Same WD rule as Compagnoni et al. / Bergsma et al.".

Mismatches:
1. Split of $\eta$ and $\lambda$ under batch scaling. `CLAUDE.md:27` and `sde.py:431-436` set the Adam learning rate $\propto\sqrt B$ (noise regime) and coupled weight decay $\propto\sqrt B$. The paper keeps $\eta$ at the $\mu$P value and scales $\lambda\propto B$ ("we should adjust $\lambda$, not $\eta$, as $B$ changes", Finding 2 [lam:212]), reporting that $\eta_{\text{opt}}$ "fails to scale with $B$ up to $B_{\text{crit}}$" because of an instability ceiling on $\eta$ [lam:191-196]. Same $\tau$, different $\eta$: an empirical test of the engine's lr $\propto\sqrt B$ prediction (the engine's noise regime is for $B<B_{\text{noise}}$; the paper's regime is $B<B_{\text{crit}}$).
2. Duration at fixed $N$ (TPP axis). The engine (via `complete_d_p.md:175`, `sde.py:431-444`) holds $\tau=B/(\eta\lambda D)$ constant when $D$ and $B$ change; the paper finds the optimum is not constant but $\tau_{\text{opt}}\propto\text{TPP}^{-0.527}$ ($R^2=0.975$, bootstrap interval $(-0.529,-0.507)$) in one-epoch LLM pretraining [lam:247-266]. At fixed $N$, $B$, $\eta$ this gives $\lambda_{\text{opt}}\propto D^{-1}D^{0.527}=D^{-0.473}$ rather than $D^{-1}$ (using `eq:lambdaopt`). The engine's rule holds only where TPP is held fixed. The same conflict appears along $N$: at fixed $D$, $\tau_{\text{opt}}\propto N^{+0.527}$, while the engine's width rule ($\eta\propto1/N$, $\lambda\propto N$, `adamw_wd.md` `eq:improved_mup`) keeps $\tau$ constant in $N$.
3. `docs/research/gqa_mup.md:105`: "Batch size rule used: $B\propto\sqrt{\text{tokens}}$ ($B=0.000733\sqrt{n_{\text{tokens}}}$, following Bergsma et al.)". GQA-μP's own source (`references/papers/gqa_mup/appen/06_extended_experimental.tex:11`) cites this paper (bergsma2026power) for exponent 0.46, rounded to 0.5, and calls the coefficient 0.000733 "specific to our setup". The 0.46/0.5 is the $B_{\text{crit}}$ law [rel:177: 0.462; cbs:330: $D^{0.5}$]; $B_{\text{opt}}$ is $D^{0.383}$ [tables/tab_wd_bopt:16]. So `gqa_mup.md:105` applies the rounded $B_{\text{crit}}$ exponent as an "optimal batch size" with GQA-μP's own coefficient (B in sequences of 8192 tokens); the coefficient 0.000733 is not in this paper.
4. `docs/research/preconditioned_transfer.md:96` "IsoFLOP ... *constant* independent WD is optimal (consistent with Bergsma et al.)". From `eq:lambdaopt`, $\eta\lambda_{\text{opt}}=B/(c_\tau D\,\text{TPP}^{m_\tau})=BN^{m_\tau}D^{-(1+m_\tau)}/c_\tau$; at fixed $C=6ND$ and fixed $B$ this is $\propto N^{1+2m_\tau}=N^{-0.054}$, i.e. nearly constant, so the note's statement is consistent with this paper only at fixed $B$ (our computation). If $B$ scales with $D$ (as in the paper's own $B_{\text{opt}}\propto D^{0.38}$) it is not constant.
5. Not a mismatch: `docs/research/completep.md:84-85` has $\tau_{\text{EMA}}=1/(\eta_{\text{base}}\lambda_{\text{base}}n_{\text{steps}})$ "following Wang & Aitchison"; for one epoch this is Wang & Aitchison's $\tau_{\text{epoch}}$ and equals this paper's $\tau$ (`eq:tepoch`) [lam:103-117].
6. Engine regime variable. the claim `gradient_noise_scale` (`claims/schedules.py:154-184`) defines the noise/signal boundary at $B_{\text{noise}}$ from McCandlish's quadratic model; the paper measures $B_{\text{crit}}$ directly and notes that GNS "accurately predicts the largest usable batch size (at the order of magnitude level)" and underestimates $B_{\text{crit}}$ (Merrill et al.) [rel:50-70]. Our regime boundary is a measured input, so no conflict, but the paper's $B_{\text{crit}}\propto D^{0.5}$ is a different (fitted, loss-schedule-agnostic) estimate of the usable-batch limit.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`power_lines/lambda_section.tex`:

```tex
specifically, that $\tepochopt$ decreases as a power law in $\tpp := % [lam:127]
\nicefrac{D}{N}$: % [lam:128]
\begin{equation}\label{eq:tepoch_scaling} % [lam:129]
\tepochopt(\tpp) = \ctepoch \cdot \tpp^{\mtepoch} % [lam:130]
\begin{equation}\label{eq:lambdaopt} % [lam:143]
\lambdaopt = \frac{B}{\eta \cdot D \cdot \tepochopt(\tpp)} % [lam:144]
= \frac{B \cdot \tpp^{-\mtepoch}}{\ctepoch \cdot \eta \cdot D} % [lam:145]
```

`power_lines/appendix.tex`:

```tex
$\lambda$=0.1 (and using our fit values of $\ctepoch=1.084$ and % [app:203]
$\mtepoch=-0.527$), then, by $\cetad = \frac{N^{\mtepoch}}{\lambda % [app:204]
```
