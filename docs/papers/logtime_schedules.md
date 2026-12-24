# Logarithmic-time Schedules for Scaling Language Models with Momentum
arXiv 2602.05298v2 · Damien Ferbach, Courtney Paquette, Gauthier Gidel, Katie Everett, Elliot Paquette · source: references/papers/logtime_schedules/arxiv_paper.tex (`main`) and `sections_arxiv/*.tex`

Anchors: `[p:N]` is line N of file p: `main` = arxiv_paper.tex; in `sections_arxiv/`: `intro`, `contrib` (contributions), `exp` (experimental_setting), `build` (building_adana_new), `kappa` (sparsity_kappa_sensitivity_new), `wd` (weight_decay), `rel` (related_work), `setup`, each with suffix `_arxiv.tex`; `alg` (algorithms), `base` (baselining_procedure), `scal` (scaling_laws), `qwen`, `batch`, `adem` (ademamix), `extwd` (extended_weight_decay), `sg` (sparse_gradients), `hil` (hilberg), `nest` (Nesterov_formulations), `syn` (synthetic), `proofs` = `appendix_<name>_arxiv.tex`. `\cut{...}` blocks are not compiled and not transcribed. The paper's $D$ is the parameter count and $N$ the tokens [exp:50]; below, ours: $D$ tokens, $B$ batch, $T=D/B$ steps.

| Item | Status |
|---|---|
| $\beta_1,\beta_2,\lambda$ log-time forms | heuristic (language power laws) |
| damping $\alpha(t)\propto(1+t)^{1-\kappa}$ | form from a linear-regression toy model (prior work); $\kappa$ tuned |
| divergence under sparse gradients | theorems (sparse oracle) |
| learning-rate laws, $\omega$, $\delta$, $\kappa$ | fitted / chosen |

## 1. Scope and setting

- AdamW-like optimizer (ADana) for LLM pretraining, 45M to 2.6B parameters [main:325]; compared with AdamW, Muon, AdEMAMix. Claimed gain up to 40% compute efficiency over tuned AdamW [main:327].
- Schedules in the step $t$; no width, depth or batch scaling rule is derived.

## 2. Notation and definitions

- ADana [intro:49-57] (also [build:23]): $m,v$ EMAs of $g,g^2$ with weight $1-\beta(t)$, no bias correction (none needed: $\beta(0)=0$);
  $$\theta_{t+1}=\theta_t-\gamma(t)\Big(\gamma^*\frac{g_{t+1}+\alpha(t)\,m_{t+1}}{\sqrt{v_{t+1}}+\epsilon}+\lambda(t)\,\theta_t\Big).$$
  $\gamma^*$ is the peak lr, $\gamma(t)$ the warmup/cosine multiplier, $\epsilon$ outside the root.
- Weight decay is **independent** ($\gamma(t)\lambda\theta$, no $\gamma^*$): $\lambda_{\text{ind}}=\gamma^*\lambda_{\text{cwd}}$ [alg:30].
- AdamW baseline: constant $\beta_1,\beta_2$, constant $\lambda$ [alg:8-26].
- AdEMAMix correspondence: its long-momentum beta, here $\beta_1$, is the AdEMAMix paper's $\beta_3$ [alg:143-190].

## 3. Assumptions

- $\alpha(t)$: PLRF($\rho$) toy problem, $\rho>1/2$, data covariance $j^{-2\rho}$ [build:155].
- Divergence theorems: a sparse gradient oracle (a coordinate is nonzero with probability $p\to0$) [sg:277].
- Hilberg hypothesis (language entropy, $\beta_H\approx0.88$) is offered as speculative motivation [hil:17-49].

## 4. Rules

| quantity | law | axis | anchor | kind |
|---|---|---|---|---|
| $1-\beta_1=1-\beta_2$ | $\delta/(\delta+t)$, $\delta=8$ | step | [intro:49], [contrib:122] | heuristic |
| $\lambda$ (independent) | $\omega/t$; as run $\omega/(T/10+t)$; $\omega=4$ | step, horizon | [intro:50], [base:50], [alg:47], [wd:22] | heuristic, $\omega$ swept |
| $\lambda$, constant baseline | $\omega/T$ | horizon | [base:50], [wd:75] | prior work |
| $\alpha$ | $\tilde\alpha(1+t)^{1-\kappa}$; $\tilde\alpha\approx1$ at $B=32$; $\kappa\approx0.85$ | step | [build:153], [contrib:126], [build:216] | toy model; fitted $\kappa$ |
| $\alpha$, horizon variant | $\tilde\alpha=T^{-\kappa}$, $\kappa\approx0.83$, for $\alpha=\tilde\alpha(1+t)$ | horizon, size | [build:240] | fitted |
| $\tilde\alpha$ vs batch | $\propto B^{\eta}$, $\eta\approx0.33$ (32 to 512 needs $2.5\times$) | batch | [batch:67] | fitted |
| peak lr $\gamma^*$ | $a(b+P)^{-d}$, $P$ non-embedding parameters; $d=0.515$ AdamW, $0.708$ DanaMK4, $0.503$ AdEMAMix, $0.417$ Muon, $0.618$ ADana ($\kappa=0.85$) | scaling ladder | [base:142-145], [base:193] | fitted |

- The ladder is compute-optimal, tokens $=20\times$ total parameters [exp:50], so $d$ mixes width, depth and duration. $T$ = tokens / 65536 [base:46]. The fits use 6 to 24 heads, 7M to 510M non-embedding parameters [base:139].
- Only averaging (momentum, decay) is meant to run in log time; the factor $\gamma^*/(\delta+t)$ on the gradient step is dropped [sg:473].

## 5. Theorems

- **thm:long_adam_divergence** [sg:277-282]: $\beta_1=1-\delta/(t+1)$, $\delta>1$, any monotone $\beta_2$: $\limsup_{p\to0}\sup_{j,\epsilon>0}\mathbb E\|Z_j\|=\infty$ for the sparse oracle. Corollary (Log-Adam) for Lipschitz losses: $\|\theta_{T_2}\|\to\infty$ along some $p\to0$ [sg:286-290]. Proofs in the proofs appendix (asymptotic).
- **Constant betas** with $\beta_1^2<\beta_2$: $\mathbb E|Z|$ bounded uniformly in $p$ [sg:315-320]. The ratio stays bounded only if $\beta_1^2/\beta_2<1$ [build:318].
- **thm:sparsity_main**: $\beta_1=\beta_2=1-\delta/t$, $\delta>2$: $\mathbb E|Z_\ell|\le C/\sqrt p$ [sg:363-365] (upper bound, not uniform in $p$; "may still diverge" [sg:370]).

## 6. Derivation logic

- A fixed memory forgets on a fixed timescale while language has long-range power laws [intro:64-66]; let memory grow with $t$.
- $\alpha\approx t$ is Nesterov, unstable under noise; $\alpha=0$ is SGD; so $\alpha\lesssim t$ [build:148]. PLRF regimes: $\kappa<1/(2\rho)$ diverges, $[1/(2\rho),1)$ accelerates with the optimum at $1/(2\rho)$, $\kappa\ge1$ is SGD [build:158-160].
- "Log time": constant AdamW hyperparameters in $\tau=\log(\delta+t)$ [sg:429-473].
- AdEMAMix with long beta $1-\delta/T$, mixing $T^{1-\kappa}$ and warmups of length $T$ approximates ADana with $\alpha=T^{-\kappa}t$ [adem:34]; its warmup gives $1-\beta(t)\approx\delta/t$ [adem:44-64].

## 7. Empirical claims

- FineWeb, Enoki ladder (heads 14-40, 10-30 layers, 64 per head) [exp:1-42]; sequences 2048, batch 32, warmup 2%, cosine to 0.1, clip 0.5, independent decay not on embeddings, norms or biases [exp:55-79]; all runs share one seed [setup:32].
- $\kappa\in[0.75,0.9]$ beat AdamW, best about 0.85 [build:216]; $\omega$ optimum roughly constant across scales [wd:22].
- Log-time decay alone: about 10% compute gain for AdamW and AdEMAMix [wd:49-51].
- Batch: larger $B$ favours larger $\tilde\alpha$ or smaller $\kappa$; lr is re-fitted at batch 512 and no lr-vs-batch rule is stated [build:260-262], [batch:83].
- Qwen3 ladder: AdamW lr exponent $-0.873$ against ADana $-0.553$ [qwen:149-152].

## 8. Reference code

https://github.com/mlexpos/adana/ [main:329].

## 9. Notes (ours, not the paper's)

### 9a. Errors

1. **VERIFIED, $\beta$ printed as $1-\beta$.** [build:81-83], [sg:193] and [alg:424-425] give $\beta=\delta/(\delta+t)$; the algorithm is $\beta=1-\delta/(\delta+t)$ [intro:49], [alg:392].
2. **VERIFIED, sign.** The Independent-WD equation is $\theta-\gamma(\gamma^*g-\lambda\theta)$ [wd:35], which grows the weights; ADana subtracts $\lambda\theta$ [intro:57]. Same slip at [alg:179], [alg:186], [sg:449], [sg:459].
3. **VERIFIED, log-time derivation.** [sg:453-461] multiplies both sides by the same $\Delta t/(\delta+t)$, which cancels, so [sg:466-470] does not follow. The valid step is $d\tau=dt/(\delta+t)$ on the right side only.
4. **SUSPECTED, $\kappa$ direction.** [syn:81-82] (MoE-PLRF) says small $\kappa$ converges like Adam and large $\kappa$ is unstable; [build:158-160] (PLRF) says the reverse (small diverges, $\ge1$ is SGD), and $\alpha=(1+t)^{1-\kappa}$ shrinks as $\kappa$ grows.
5. **VERIFIED, scaling-law exponent.** [scal:130] gives $c$ 0.110–0.123 with DanaStar smallest; both tables give AdamW the smallest, over 0.211–0.218 ($6N$) [scal:83-87] and 0.125–0.133 ($6P$) [scal:102-106]. [scal:296] ($c\approx0.115$) matches neither AdamW value.
6. **VERIFIED, Qwen vs Enoki.** "Qwen3 exhibits larger $c$ and smaller $f$" [qwen:195]; [qwen:139] and Table [qwen:116-120] give smaller $c$ (0.151–0.199) and $f$ 0.030–0.032 against 0.029–0.030.
7. **VERIFIED, Nesterov approximation inverted.** $m\approx(1-\mu)p$ [nest:95], [nest:173] against $p\approx(1-\mu)m$ [nest:90]; the latter is right (it gives the coefficient $\mu_t/(1-\mu_{t-1})$ on $p$).
8. **VERIFIED, typo.** [rel:59] writes $T=\sqrt{m_D/m_B}$; its conclusion $\lambda\asymp1/(\gamma^*T)$ needs $T=m_D/m_B$.
9. **SUSPECTED, ADana divergence unproved.** "The same holds for ADana" [kappa:64]; the proofs treat Adam only, and [sg:370] says only that ADana "may still diverge".
10. **SUSPECTED, constant decay printed as $\omega/t$** [extwd:157]; elsewhere $\omega/T$ [base:50].
11. **SUSPECTED, Hilberg tension.** The speculative hypothesis predicts $\kappa\ge0.88$ for stability [hil:47-49]; the reported optimum is about 0.85 [build:216].

Checked and correct: [adem:53] ($1-\beta=\delta/t\,(1+o(1))$ from [adem:49]); $\eta\approx\ln2.5/\ln16=0.33$ [batch:67]; $\sum_{t/2}^{t}\omega/r\approx\omega\ln2$ [extwd:140].

### 9b. Against our files

**Agreements (checked)**

- **Memory class.** At step $t=sT$, $1-\beta=\delta/(\delta+t)\approx(\delta/s)\,B/D$. In exponents this is the **slow** class: both clocks on the horizon $H=B/D$ (`calculus.py:330`, `:418-426`; `sde.py:325-327`, $1-\beta_i=c_iB/D$). It is neither fixed nor hybrid (`calculus.MemoryClass`, `calculus.py:375-379`). Confirmed by an engine run (compiled core): the Adam slow schedule has $1-\beta_1=1-\beta_2=BD^{-1}$, decoupled wd $BD^{-1}$, lr $B^{1/2}D^{-1/2}$.
- **AdEMAMix.** The correspondence puts the long beta at $1-\delta/T$ [adem:34], the engine's slow-class clock for the AdEMAMix paper's $\beta_3$ (`filter_transforms.py:24-28`); the recorded disagreement with that paper's constant 0.9999 (`tests/references.py:583-588`) has the same direction.
- **Weight decay along duration.** Independent $\lambda=\omega/T$ is a per-step decay $\propto B/D$, as `COMPLETE_D_P_SCHEDULE`'s coupled lr $\times$ wd (`tests/references.py:312-314`) and the engine's `weight_decay_decoupled`, the exponent of $\eta\lambda$ (`:356`). $\omega/t$ at $t=sT$ has the same exponent.
- **$\beta_1^2<\beta_2$.** The engine refuses a degree-0 step where the Cauchy-Schwarz constant is infinite, Adam at $b_1^2\ge b_2$ (`docs/findings.md:319`); same boundary as [build:318] at constant betas.

**Mismatches / open**

- **Within-run profile.** The slow-memory statement takes constant $c_i$ and a bias-corrected state from zero init (`sde.py:325-327`); ADana has $c_i(s)=\delta/s$, singular at $s=0$, and its state starts at $g_1$. $\delta/s$ is polynomial (Polyak-type) averaging; a bias-corrected slow EMA has entrance rate $1/\tau$ (the $\delta=1$ case) only at entrance. The profile is covered by assumption only (constant $c_i$, `sde.py:325-327`; `ISO_HORIZON` admits clocks fixed in normalised time, `sde.py:176`): differing assumption / scope.
- **Ablations with constant $\beta_2=0.999$ and log-time $\beta_1$** [alg:392], [alg:426-427]: clocks $(H,1)$, the reverse of hybrid's $(1,H)$ (`calculus.py:426`). The engine refuses the declared pair ("clock contradicts memory class"; $b_1^2\ge b_2$ is unbounded).
- **Damping.** The engine holds the slow EMA's mixing $\alpha$ at O(1) (`filter_transforms.py:24-27`); the paper's is $T^{1-\kappa}$ [adem:34] with $\kappa$ a data-spectrum or tuned number, and $\tilde\alpha\propto B^{0.33}$ [batch:67]. Differing assumption against `ADEMAMIX_CLOCK`'s O(1) $\alpha$ (`filter_transforms.py:24-28`). A growing $\alpha$ is drift-dominated and a drift match would move lr by $T^{\kappa-1}$ (unrefereed); $\kappa$ is data-spectral, out of scope.
- **Sparse rows under moving betas.** [sg:277] makes a diagonal log-time schedule ($\beta_1^2<\beta_2$ pointwise) unbounded as $p\to0$. That is a data-sparsity statement, not a width or duration exponent; no engine premise is breached by the paper's divergence; `ROW_MEMORY` (`assumptions.py:2753-2760`) is violated at entrance only, and if profiles are admitted it must read the shortest memory.
- **Duration exponent of Adafactor.** `docs/findings.md:700` (no class expresses $t^{-0.8}$) is stale: `MemoryClocks(ONE, H^{4/5})` is accepted under hybrid with the stated "joint limit on nonstandard clocks" (`sde.py:725-729`); its within-run profile is uncovered. It is not this paper's case: $t^{-1}$ read at $t=T$ is slow $B/D$ plus a profile.
- **lr.** The fitted $\gamma^*(P)$ [base:142-145] runs size and tokens together along one ladder; not comparable with a width or duration cell, and no record should take $d$ as one. Whether the engine's composed width, depth and duration factors give $d$ is to be checked by derivation.

Resolution (independent derivation, 2026-12-24): exponents agree (slow $(H,H)$ at $t=sT$; decoupled decay $\omega/T$ per step; the as-run $\omega/(T/10+t)$ is a bounded profile with total decay $\omega\ln11$); the within-run profile $\delta/s$ is not covered (differing assumption / scope; the paper argues against constant $\beta$, not against classes); damping $\alpha\sim T^{1-\kappa}$ differs from `ADEMAMIX_CLOCK`; the $(H,1)$ ablation is refused (agrees); no premise is breached by the sparse divergence; Adafactor's clock is declarable, so `docs/findings.md:700` is stale.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX.

`sections_arxiv/intro_arxiv.tex`:

```tex
\STATE \quad \textcolor{myteal}{$\beta_1(t) = \beta_2(t) = 1 - \nicefrac{\delta}{(\delta + t)}$} \COMMENT{Logarithmic time} % [intro:49]
\STATE \quad \textcolor{myorange}{$\lambda(t) = \nicefrac{\omega}{t}$} \COMMENT{Decaying weight-decay} % [intro:50]
\STATE \quad \textcolor{myroyalblue}{$\alpha(t) = \tilde{\alpha} \cdot (1+t)^{1-\kappa}$} \COMMENT{Damped Nesterov sched.} % [intro:51]
\STATE $\theta_{t+1} = \theta_t - \gamma(t) \left ( \gamma^* \cdot \frac{g_{t+1} + \textcolor{myroyalblue}{\alpha(t)} \cdot m_{t+1}}{\sqrt{v_{t+1}} + \epsilon} + \textcolor{myorange}{\lambda(t)} \cdot \theta_t \right )$ %\COMMENT{Parameter update} % [intro:57]
```

`sections_arxiv/building_adana_new_arxiv.tex`:

```tex
\alpha(t) = \tilde{\alpha} \cdot (1+t)^{1-\kappa}, \quad \text{where $\kappa >0$.}  % [build:153]
```

`sections_arxiv/appendix_baselining_procedure_arxiv.tex`:

```tex
\paragraph{Weight-Decay.} All algorithms use independent weight decay \citep{loshchilov2017decoupled}, and we do not apply weight decay to embeddings and layer-norm parameters. We use and compare two different types of weight-decay, either constant $\lambda(t) = \omega / T $ or log-time decaying $\lambda(t) = \omega / (T/10 + t)$ where $\omega$ is a hyperparameter. See Section~\ref{sec:weight_decay} for more details. % [base:50]
\text{\AdamW:} \quad & \gamma^* = 1.28 \times 10^1 \cdot (1.67 \times 10^4 + P)^{-0.515}, \label{eq:adamw_enoki_lr}\\ % [base:142]
\text{\DanaMKfour:} \quad & \gamma^* = 5.60 \times 10^1 \cdot (5.71 \times 10^3 + P)^{-0.708}, \label{eq:danamk4_enoki_lr}\\ % [base:143]
\text{\Ademamix:} \quad & \gamma^* = 4.51 \cdot (6.71 \times 10^3 + P)^{-0.503}, \label{eq:ademamix_enoki_lr}\\ % [base:144]
\text{\Muon:} \quad & \gamma^* = 2.19 \cdot (5.64 \times 10^4 + P)^{-0.417}. \label{eq:dmuon_enoki_lr} % [base:145]
\kappa = 0.85: \quad & \gamma^* = 2.25 \times 10^1 \cdot (1.22 \times 10^5 + P)^{-0.618}, \label{eq:adana_kappa085_lr}\\ % [base:193]
```

`sections_arxiv/appendix_ademamix_arxiv.tex` and `appendix_batch_arxiv.tex`:

```tex
\textbf{Correspondence between \Ademamix and \ADana:} Let a training horizon $T$, constant $\delta$ (typically $\delta=8$) and $\kappa\in (0,1)$. Set \Ademamix hyperparameters as $\beta_1 = 1 - \nicefrac{\delta}{T}$ (logarithmic-time long momentum), $\beta_3 \in (0,1)$ any constant (typically $\beta_3=0.9$ in practice, but $\beta_3=0.0$ for the correspondence), mixing coefficient $\alpha = T^{1-\kappa}$ and warmup schedules $T_{\alpha} = T_{\beta_1} = T$. Then \Ademamix is approximately equivalent to \ADana with \Danaconstant-type schedule $\alpha(t) = T^{-\kappa} \times t$. % [adem:34]
The empirical relationship shown in \Cref{fig:alpha_scaling_batch} suggests that the optimal $\gamma_3 = \tilde{\alpha} \cdot T^{1-\kappa}$ scales as a power law in batch size, i.e., $\tilde{\alpha} \propto B^{\eta}$ for some exponent $\eta > 0$. Based on our fits, increasing batch size from 32 to 512 (a factor of 16) requires approximately a 2.5$\times$ increase in $\tilde{\alpha}$ to maintain optimal performance and implies an exponent of $\eta \approx 0.33$. % [batch:67]
```

`sections_arxiv/appendix_sparse_gradients_arxiv.tex`:

```tex
\begin{theorem} \label{thm:long_adam_divergence} Suppose $\beta_1(t) = 1-\delta/(t+1)$ for some $\delta > 1$ and let $\beta_2(t) \in (0,1)$ be \textbf{any} monotone sequence. Let the gradients $g_{t} \sim \mathcal{O}_p$ be generated by our sparse gradient oracle and define $Z_j$ as in \eqref{eq:Z_updates}. Then the family of random variables $\{Z_j \, : \, j \ge 1, p \in (0,1), \epsilon> 0\}$ is unbounded, i.e., % [sg:277]
```
