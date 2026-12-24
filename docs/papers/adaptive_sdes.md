# Adaptive Methods through the Lens of SDEs: Theoretical Insights on the Role of Noise
arXiv 2411.15958v2 · Enea Monzio Compagnoni, Tianlin Liu, Rustem Islamov, Frank Norbert Proske, Antonio Orvieto, Aurelien Lucchi (no venue stated) · source: references/papers/adaptive_sdes/main.tex (the only `\documentclass` file; `\input`s `math_commands.tex` [main:3] and `defs.tex` [main:96], macros only)

Anchor convention: `[main:N]` = `main.tex:N`. Statements are identified by `\label` (theorem numbers are not in the TeX). A different paper from `docs/papers/adaptive_sde.md` (Malladi et al. 2205.10287). Notation: $\theta$ is the decoupled weight decay, $\delta$ the batch multiplier ($\tilde B=\delta B$), $\kappa$ the learning-rate multiplier, $\rho_i=(1-\beta_i)/\eta$.

Fitted vs derived, at a glance:

| item | status |
|---|---|
| SignSGD, RMSprop(W), Adam(W) SDEs | derived (order-1 weak approximation; 9a.1 for Adam(W)) |
| $\tilde\eta=\sqrt\delta\,\eta$, $\tilde\theta=\sqrt\delta\,\theta$ | derived: preserves a stationary loss upper bound near a minimum, $\Sigma=\sigma^2I$, $\epsilon=0$ |
| $1-\tilde\beta_i=\sqrt\delta(1-\beta_i)$ | argument about "relative speed", not a theorem; contradicts the paper's own rescaled SDE (9a.2) |
| $\epsilon$, step count, width, depth, duration | no rule |
| stationary laws, SignSGD phases | derived (approximations: linearised $\erf$, $(\nabla f)^2=\mathcal O(\eta)$, quadratic $f$; 9a.4) |
| Pythia-160M comparison | empirical; base $\eta=0.004$, $\theta=0.1$ |

## 1. Scope and setting

- Optimizers: SignSGD, RMSprop(W), Adam(W), with decoupled weight decay [main:419-424]. $\min_x f(x)=\frac1N\sum_if_i(x)$ [main:146].
- Scaling axis: batch size only. Rules aim to preserve chosen performance metrics (loss bound, speed), explicitly not the dynamics [main:468].
- Order of approximation: a process is an order-$\alpha$ weak approximation if $\max_{k\le\lfloor T/\eta\rfloor}|\mathbb Eg(x_k)-\mathbb Eg(X_{k\eta})|\le C\eta^\alpha$ for $g$ of polynomial growth [main:201-202]. So one step is SDE time $\eta$.

## 2. Notation and definitions

- Stochastic gradient $\nabla f_\gamma=\nabla f+Z$, $\mathbb EZ=0$, $\mathrm{Cov}\,Z=\Sigma(x)$, batch $\gamma$ of size $B$; $\theta>0$ "(decoupled) $L^2$-regularization"; $\epsilon>0$ numerical stability [main:197].
- SignSGD: $x_{k+1}=x_k-\eta\,\mathrm{sign}(\nabla f_{\gamma_k}(x_k))$ [main:214].
- AdamW [main:420-424]: $v_{k+1}=\beta_2v_k+(1-\beta_2)(\nabla f_{\gamma_k})^2$, $m_{k+1}=\beta_1m_k+(1-\beta_1)\nabla f_{\gamma_k}$, $x_{k+1}=x_k-\eta\frac{\hat m_{k+1}}{\sqrt{\hat v_{k+1}}+\epsilon}-\eta\theta x_k$, $\hat m_k=m_k/(1-\beta_1^k)$, $\hat v_k=v_k/(1-\beta_2^k)$. So weight decay is decoupled and multiplied by $\eta$ (per-step shrink $\eta\theta$); $\epsilon$ is outside the square root.
- RMSprop(W): the same without $m$ [main:1703-1708, 1854-1859].

## 3. Assumptions

- `ass:regularity_f` [main:747-762]: $f,f_i\in\mathcal C_b^8$, Lipschitz and linearly growing gradients, derivatives up to order 7 of polynomial growth.
- SignSGD noise: smooth positive density with integrable derivatives up to order 8 (Gaussian and Student-t) [main:768-773].
- Adam/RMSprop: $\sqrt\Sigma$ bounded, Lipschitz, affine growth; $(\nabla f)^2$ Lipschitz and affine (bounded gradients) [main:777-781].
- Scaling and stationary results add: $\Sigma=\sigma^2I_d$, $\mu$-strong convexity (and $L$-smoothness for the W variants), $\mathrm{Tr}\nabla^2f\le\mathcal L_\tau$, $(\nabla f)^2=\mathcal O(\eta)$ (near a minimum), $X_*=0$ for the W variants [main:475, 1765-1767, 2192].

## 4. Rules

### 4.1 Batch scaling rules ($\tilde B=\delta B$)

| optimizer | lr | weight decay $\theta$ | $1-\beta$ | $\epsilon$ | steps | anchor |
|---|---|---|---|---|---|---|
| RMSprop | $\sqrt\delta\,\eta$ | n/a | $\sqrt\delta(1-\beta)$ | none | none | `lemma:HPSR_RMSprop` [main:1789, 1793] |
| Adam | $\sqrt\delta\,\eta$ | n/a | $\sqrt\delta(1-\beta_i)$ | none | none | `lemma:HPSR_Adam` [main:2055-2056] |
| RMSpropW | $\sqrt\delta\,\eta$ | $\sqrt\delta\,\theta$ | $\sqrt\delta(1-\beta)$ | none | none | `lemma:HPSR_RMSpropW` [main:1891-1895] |
| AdamW | $\sqrt\delta\,\eta$ | $\sqrt\delta\,\theta$ | $\sqrt\delta(1-\beta_i)$ | none | none | `lemma:HPSR_AdamW_Insights` [main:475-486], [main:2192-2196] |

- $\kappa=\sqrt\delta$ is the "classic" square-root rule; weight decay uses $\xi=\kappa$ [main:485]. The $\beta$ rule is $\tilde\beta_i=1-\kappa(1-\beta_i)$ [main:486]. Malladi's $1-\kappa^2(1-\beta_i)$ "can be recovered by preserving other quantities" [main:493].
- SGD: $\kappa=\delta$ preserves the asymptotic loss [main:1813-1821, 2347].
- The paper's summary of the difference from Malladi: scale $\beta$'s "less", and scale $\theta$ by $\sqrt\delta$ [main:2495-2499].

## 5. Theorems and lemmas

- **SignSGD SDE** (`thm:SignSGD_SDE`; order 1, proof in appendix) [main:233-239, 1043-1053]: $dX_t=-(1-2\mathbb P(\nabla f_\gamma(X_t)<0))dt+\sqrt\eta\sqrt{\bar\Sigma(X_t)}dW_t$, $\bar\Sigma$ the covariance of $\mathrm{sign}(\nabla f_\gamma)$. Gaussian $x$-independent diagonal $\Sigma$: drift $-\erf(\Sigma^{-1/2}\nabla f/\sqrt2)$, diffusion $\sqrt\eta\sqrt{I-\diag(\erf)^2}$ [main:254-266]. Student-t: $\erf$ replaced by $2\Xi$ [main:397-403].
- **Phases** (`lemma:three_phases`; approximations of $\erf$) [main:274-297]: with $Y=\Sigma^{-1/2}\nabla f/\sqrt2$, $|Y|>3/2$: $dX=-\mathrm{sign}(\nabla f)dt$; $1<|Y|<3/2$: drift bounded by secant lines; $|Y|<1$: $dX=-\sqrt{2/\pi}\,\Sigma^{-1/2}\nabla f\,dt+\sqrt\eta\sqrt{I-\frac2\pi\diag(\Sigma^{-1/2}\nabla f)^2}dW$. Loss bounds per phase under strong convexity [main:312-328]; noise slows SignSGD's rate, not SGD's [main:338]; stationary covariance $\frac\eta2(\sqrt{2/\pi}I+\frac\eta\pi H\Sigma^{-1/2})^{-1}H^{-1}\Sigma^{1/2}$ [main:345-359].
- **AdamW SDE** (`thm:AdamW_SDE`; order 1; $\rho_1=\mathcal O(\eta^{-\zeta})$, $\zeta\in(0,1)$, $\rho_2=\mathcal O(1)$, $t>t_0$) [main:451-459, 2162-2170]:
$dX=-\frac{\sqrt{\iota_2}}{\iota_1}P_t^{-1}(M+\eta\rho_1(\nabla f-M))dt-\theta X\,dt$, $dM=\rho_1(\nabla f-M)dt+\sqrt\eta\,\rho_1\sqrt\Sigma\,dW$, $dV=\rho_2((\nabla f)^2+\diag\Sigma-V)dt$, $\beta_i=1-\eta\rho_i$, $\iota_i=1-e^{-\rho_it}$, $P_t=\diag\sqrt V+\epsilon\sqrt{\iota_2}I$. Adam: $\theta=0$ (`thm:Adam_SDE`) [main:1976-1986].
- **RMSprop(W) SDE** (`thm:RMSprop_SDE`, `thm:RMSpropW_SDE`; order 1, $\rho=\mathcal O(1)$) [main:1713-1722, 1862-1870]: $dX=-P^{-1}(\nabla f\,dt+\sqrt{\eta\Sigma}\,dW)-\theta X\,dt$ with $P=\diag\sqrt V+\epsilon I$ ($\theta=0$ for RMSprop), $dV=\rho((\nabla f)^2+\diag\Sigma-V)dt$. Malladi's SDEs follow when $\nabla f=\mathcal O(\sqrt\eta)$ (and $\rho_1=\mathcal O(1)$ for Adam) [main:1961, 1769-1770].
- **AdamW stationary loss** (upper bound) [main:475-481]: $\mathbb E[f-f_*]\le\frac{\eta\mathcal L_\tau\sigma L}2\frac\kappa{2\mu\sqrt{B\delta}L+\sigma\xi\theta(L+\mu)}$, bounded as $\sigma\to\infty$; Adam on the $L^2$-regularised loss instead grows linearly in $\sigma$ [main:509-513]. The bound does not depend on $\beta_i$ [main:493].
- **Stationary law** (quadratic): AdamW $(0,\frac\eta2(H\Sigma^{-1/2}+\theta I)^{-1})$ [main:519-523, 2202-2203]; Adam/RMSprop $(0,\frac\eta2\Sigma^{1/2}H^{-1})$ [main:1825-1826, 2128-2129].

## 6. Derivation logic

1. Weak order 1 by matching first two increment moments of the SDE and the algorithm to $\mathcal O(\eta^2)$ [main:247, 911-944].
2. Scaling rules: at convergence set $V=\sigma^2/(B\delta)$ (and $M\approx\nabla f$), apply Itô to $f$, and choose $\kappa,\xi$ so the stationary bound is unchanged [main:1796-1811, 1898-1913]; then choose $\tilde\rho_i=\kappa\rho_i$ to "match the speed" of $M,V$ to $X$ [main:2059].
3. The paper argues an unchanged SDE does not by itself preserve path properties, and criticises Malladi's proof for changing the initial condition [main:2350-2363].

## 7. Empirical claims

- SDE fidelity: Euler-Maruyama against the optimizers on an MLP, CNN, ResNet, Transformer; its Adam/RMSprop SDEs track better than Malladi's [main:162, 556, 1688-1689, 1961].
- Quadratic checks of the AdamW/RMSpropW rule with $\kappa=2$; leaving $\theta$ unscaled changes the loss level [main:502, 2458-2462].
- Pythia-like 160M on SlimPajama, sequence 2048, $\delta=4$ at the same number of steps (2.5B to 10B tokens) [main:2501]. RMSprop, $\theta=0$: best lr moves $10^{-3}\to2\cdot10^{-3}$; best base $\beta_2=0.95$; the paper's $0.9$ "slightly" better than Malladi's $0.8$ [main:2490]. AdamW, 9 $(\beta_1,\beta_2)$ settings: test perplexity with $\theta=0.2$ and $\sqrt\delta$ betas beats Malladi's betas in all 9 rows [main:2520-2557]. Seeds not stated. Remark: in "non-pathological settings" it may help not to scale $\beta_1$ and to keep the lr [main:2507].

## 8. Reference code pointers

No URL to the paper's code in the TeX (Python, NumPy, scikit-learn, JAX) [main:2367].

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, Adam(W) SDE is not order 1 for $\zeta>1/2$** (`thm:Adam_SDE` [main:1979-1985], `thm:AdamW_SDE` [main:452]). Counterexample: $f\equiv0$, unit-variance zero-mean noise (e.g. $f_{1,2}=\pm x$), $\rho_1=\eta^{-\zeta}$, so $a:=1-\beta_1=\eta^{1-\zeta}$, test function $g=m^2$, $m_0=0$. At step $k=\lfloor T/\eta\rfloor$ the algorithm has $\mathbb Em_k^2=a(1-\beta_1^{2k})/(2-a)$ and the SDE ($dM=-\rho_1M\,dt+\sqrt\eta\,\rho_1dW$) has $\mathbb EM_{k\eta}^2=a(1-e^{-2\rho_1k\eta})/2$. As $\eta\to0$ both transients vanish and the gap is $a^2/(2(2-a))\approx\eta^{2-2\zeta}/4$, which exceeds $C\eta$. The proof records moment errors $\mathcal O(\eta^2\rho_1\rho_2)$ [main:2031], which is not $\mathcal O(\eta^2)$.
2. **VERIFIED, the $\beta$ rule does not match speeds** [main:486, 1793, 1895, 2056]. In the paper's limit $V=\sigma^2/(B\delta)$ with $\kappa=\sqrt\delta$, the drift of $X$ is $-\kappa\frac{\sqrt{B\delta}}\sigma\nabla f=-\delta\frac{\sqrt B}\sigma\nabla f$, the noise $\sqrt{\delta\eta}\,dW$ and the decay $\kappa\xi\theta=\delta\theta$ [main:1803, 1905]: the base SDE under $t\to\delta t$. So $X$ moves $\delta$ times faster per step, not $\kappa$, while $\tilde\rho_i=\kappa\rho_i$ speeds $M,V$ up only $\sqrt\delta$ times. The same time change for $M,V$ needs $1-\tilde\beta_i=\delta(1-\beta_i)$ (Malladi): then $dM$ matches exactly and $V/\delta$ follows the base $V$ up to the neglected $(\nabla f)^2$. The loss bound does not depend on $\beta_i$, so no result of the paper selects $\sqrt\delta$. So there are two slips: the speed of $X$ omits $P^{-1}$'s $\sqrt\delta$, and $\tilde\rho=\kappa\rho$ [main:1793] with $\beta=1-\eta\rho$ [main:1686] and $\tilde\eta=\kappa\eta$ gives $1-\tilde\beta=\kappa^2(1-\beta)$, a factor $\delta$, not the stated $\kappa$.
3. **VERIFIED, $\epsilon$ is dropped.** The rescaled limits use $V^{-1/2}$ [main:1780, 1803, 1884] although $P_t=\diag\sqrt V+\epsilon\sqrt{\iota_2}I$. Counterexample: $f=hx^2/2$, $\theta=0$, $\epsilon>0$, $s:=\sigma/\sqrt B$, $\kappa=\sqrt\delta$: the stationary variance of the SDE is $\eta s^2/(2h(s+\epsilon\sqrt\delta))$, against $\eta s^2/(2h(s+\epsilon))$ before scaling. The bounds stay upper bounds, but the level the rule is meant to keep moves. The time change of 9a.2 needs $\tilde\epsilon=\epsilon/\sqrt\delta$.
4. **VERIFIED, AdamW/RMSprop stationary covariance for general $\Sigma$, $H$** [main:519-523, 2202-2203]. With $H=\begin{pmatrix}2&1\\1&2\end{pmatrix}$, $\Sigma=\mathrm{diag}(1,4)$, $\theta=0$, $\frac\eta2(H\Sigma^{-1/2}+\theta I)^{-1}$ is not symmetric, so it is not a covariance. The proof is one-dimensional and needs commuting (diagonal) $H,\Sigma$ [main:2129].
5. **VERIFIED, typos.** [main:1236] "$mY+q^-\le\frac{d\mathbb E X}{dt}\le mY+q^+$" drops the minus sign of [main:284] (cf. [main:1286]). [main:1908] the differential inequality drops the minus sign. [main:2055] bound "$\eta\sigma\mathcal L_\tau/(4\sqrt B)$" drops $\mu$ (cf. [main:2085]). [main:511] the Adam-$L^2$ bound drops $\sqrt B$: the denominator is $\sqrt B\,(2\mu L+\theta(L+\mu))$ under the preconditioner $\sqrt B/\sigma$. [main:2134] drift "$-\Sigma^{-1/2}X$" drops $H$. [main:2490] writes $1-\beta_2=0.5$ for $0.05$ and Malladi's factor as $\sqrt\delta$ for $\delta$ (cf. [main:2495]).

Checked and correct: the $\erf$ drift and diffusion from the Gaussian noise; the $\nu=2$ Student-t linearisation $2\Xi(x)\approx x/\sqrt2$; the 1-D SignSGD Phase-3 and AdamW stationary variances; the AdamW stationary bound and the solution $\kappa=\xi=\sqrt\delta$; the RMSprop and Adam bounds' $\kappa/\sqrt\delta$ dependence; SGD's $\kappa/\delta$; the base and scaled $\beta$ values in the table [main:2520-2555].

### 9b. Discrepancies between this paper and our files

**Relation to Malladi (`docs/papers/adaptive_sde.md:60-61`, [sqrt_scaling:5-10] there).** Same lr $\sqrt\delta$. Paper's $1-\beta$ is $\sqrt\delta$ where Malladi has $\delta$. Malladi also gives $\epsilon/\sqrt\delta$ and steps $\times1/\delta$; this paper gives neither, and adds $\theta\sqrt\delta$, which Malladi does not state (`adaptive_sde.md:66`).

**Agreements (checked)**

- lr $\sqrt\delta$ and $\theta\sqrt\delta$ along batch [main:485] equal `tests/references.py:313-314` (`lr`, `weight_decay` batch $1/2$, Complete(d)P) and `docs/research/complete_d_p.md:96-102` (which already names Compagnoni for the decay rule). Both decays are lr-multiplied, so per-step shrink $\propto\delta$.
- Malladi-type $\delta$ clocks, not this paper's, match `references.py:315-316` and the engine's slow class for Adam (`tensor_engine/calculus.py:423-426, 1408`).

**Mismatches**

1. $1-\beta_i$: paper $\delta^{1/2}$ [main:486]; `references.py:315-316` $B/D$ (exponent 1 in batch). CLAUDE.md item 7 ties beta clocks to a memory class (`calculus.py:375-379, 423-426`: slow $H$ or fixed $O(1)$), neither of which gives $\delta^{1/2}$. Cause on the paper's side: 9a.2.
2. $\epsilon$: paper none (9a.3); `references.py:317` batch $-1/2$, and `docs/findings.md:605-607` (engine $B^{-1/2}$). Omission, not a competing rule.
3. Duration/steps: paper has no horizon; its Pythia experiment grows $B$ and tokens together at fixed steps [main:2501] and scales lr, $\theta$ by $\sqrt\delta$, where `references.py:313-318` gives no change ($(B/D)^{1/2}=1$). Differing assumption (its criterion is a $t\to\infty$ loss level); its lr shift $10^{-3}\to2\cdot10^{-3}$ is an empirical claim against the matched-horizon reading, on one model. The engine's lr duration power is itself unasserted by default (`tensor_engine/sde.py:272-281`).
4. Adam regime: paper takes $1-\beta_1=\eta^{1-\zeta}$, $1-\beta_2=\mathcal O(\eta)$ [main:452]; the engine's hybrid limit takes a fixed first filter and a $B/D$ second (`sde.py:341-347`). An intermediate first-moment clock would be a declared `MemoryClocks` (`calculus.py:412-419`); whether the engine's response then agrees is to be checked by derivation.

Resolution (independent derivation, 2026-12-24): the rule $1-\beta\sim\sqrt\delta$ is a paper error (9a.2; trajectory invariance in $s=\delta t$ needs factor $\delta$, the engine's slow class and Malladi's; the bound has no $\beta$ [main:493]); lr and weight decay agree; $\epsilon$ agrees in the $\epsilon\to0$ limit (fixed $\epsilon$ is dropped; keeping it needs $\epsilon\sim B^{-1/2}$); the fixed-steps Pythia path is a differing criterion (stationary level vs iso-horizon trajectory, where the engine predicts no change).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [main:N]` is the source line number, not TeX.

`main.tex`:

```tex
\begin{definition}[Weak Approximation]\label{def:weak_approximation} % [main:201]
& x_{k+1} = x_{k} - \eta \frac{\hat{m}_{k+1}}{\sqrt{\hat{v}_{k+1}}+\epsilon} - \eta \theta x_{k} , \quad \hat{m}_{k} = \frac{m_{k}}{1 - \beta_1^k}, \quad \hat{v}_{k} = \frac{v_{k}}{1 - \beta_2^k}, % [main:423]
If $f$ is $\mu$-strongly convex and $L$-smooth, $\tr(\nabla^2 f(x)) \leq \mathcal{L}_{\tau}$, $X_*=0$, $\Sigma(x)=\sigma^2 I_d$, and $(\nabla f(x) )^2 = \mathcal{O}(\eta)$, $\Tilde{\eta} = \kappa \eta$, $\Tilde{B}= B \delta$, and $\Tilde{\rho_i} = \alpha_i \rho_i$, and $\Tilde{\theta} = \xi \theta$, AdamW satisfies % [main:475]
\E[f(X_t) - f(X_*)] \overset{t \rightarrow \infty}{\leq} \frac{\eta \mathcal{L}_\tau \sigma L}{2} \frac{\kappa}{2 \mu \sqrt{B \delta} L + \sigma \xi \theta (L + \mu)}. % [main:480]
We derive the novel scaling rule by 1) Preserving the upper bound, which requires that $\kappa = \sqrt{\delta}$ and $\xi = \kappa$; % [main:485]
2) Preserving the relative speed of $M_t$, $V_t$ and $X_t$, which requires that $\Tilde{\beta_i} = 1 - \kappa(1 - \beta_i)$. % [main:486]
The top-left of Figure \ref{fig:AdamW_RMSpropW_ScalingMoments} shows the empirical verification of the predicted loss value and scaling rule on a convex quadratic function. Consistently with Lemma \ref{lemma:HPSR_AdamW_Insights}, such a value is bounded w.r.t. $\sigma$, meaning that the loss of AdamW does not diverge to infinity even if there is an infinite level of gradient noise: See the bottom-right of Figure \ref{fig:InfiniteSigma} for an experimental validation. Interestingly, the asymptotic loss value is not influenced by the choice of $\beta_i$: We argue that $\beta_i$ do not impact the asymptotic level of the loss, but rather drive the selection of the basin and speed at which AdamW converges to it --- The bottom-left of Figure \ref{fig:AdamW_RMSpropW_ScalingMoments} exemplifies this on a simple non-convex landscape. Finally, we observe that the scaling rule informally derived in \cite{Malladi2022AdamSDE} prescribes $\Tilde{\beta_i} = 1 - \kappa^2(1 - \beta_i)$: This can be recovered by preserving other quantities. While there is no reason to prefer one over the other a priori, our analysis on LLMs in Appendix~\ref{sec:wd_batch} shows that our rescaling might be preferable in practice. % [main:493]
\E[f(X_t) - f(X_*)] \overset{t \rightarrow \infty}{\leq} \frac{\eta \mathcal{L}_\tau \sigma }{2} \frac{L}{2 \mu L + \theta (L + \mu)}, % [main:511]
Under the assumptions of Corollary \ref{coroll:RMSpropRescaled}, $f$ is $\mu$-strongly convex, $\tr(\nabla^2 f(x)) \leq \mathcal{L}_{\tau}$, and $(\nabla f(x) )^2 = \mathcal{O}(\eta)$, the asymptotic dynamics of the iterates of RMSprop satisfies the classic scaling rule $\kappa = \sqrt{\delta}$ because % [main:1789]
By enforcing that the speed of $V_t$ matches that of $X_t$, one needs $\Tilde{\rho} = \kappa \rho$, which implies $\Tilde{\beta} = 1 - \kappa(1 - \beta)$. % [main:1793]
dX_t =- \frac{\sqrt{B \delta}\kappa}{\sigma} \nabla f(X_t) dt + \kappa \sqrt{\eta}I_d d W_t, % [main:1803]
By enforcing that the speed of $V_t$ matches that of $X_t$, one needs $\Tilde{\rho} = \kappa\rho$, which implies $\Tilde{\beta} = 1 - \kappa(1 - \beta)$. % [main:1895]
Then, under Assumption~\ref{ass:regularity_f} $\rho_1 = \mathcal{O}(\eta^{-\zeta})$ s.t. $\zeta \in (0,1)$, while $\rho_2 = \mathcal{O}(1)$, there exists a constant $ C>0 $ independent of $ \eta $ such that for all $ k=0,1, \ldots, N $, we have % [main:1979]
To enforce that the speed of $M_t$ and $V_t$ match that of $X_t$, one needs $\Tilde{\rho}_i = \kappa \rho_i$, which implies $\Tilde{\beta}_i = 1 - \kappa(1 - \beta_i)$. % [main:2056]
\E[f(X_t) - f(X_*)] \overset{t \rightarrow \infty}{\leq} \frac{\eta \mathcal{L}_\tau \sigma L}{2} \frac{\kappa}{2 \mu \sqrt{B \delta} L + \sigma \xi \theta (L + \mu)} % [main:2194]
By enforcing that the speed of $M_t$ and $V_t$ match that of $X_t$, one needs $\Tilde{\rho_i} = \kappa \rho_i$, which implies $\Tilde{\beta}_i = 1 - \kappa(1 - \beta_i)$. % [main:2196]
The analysis of \cite{Malladi2022AdamSDE} suggests that, when scaling batch size $B$ by a factor $\delta$, one also has to scale up $(\uparrow)$ the learning rate $\eta$ by a factor $\sqrt\delta$ and scale down $(\downarrow)$ $\beta_1$ to the value $1-\delta(1-\beta_1)$ and $\beta_2$ to the value $1-\delta(1-\beta_2)$. Our SDE analysis confirms similar rules~(Lemma~\ref{lemma:HPSR_AdamW_Insights}) but % [main:2495]
\item Additionally suggests scaling up the decoupled weight decay parameter $\theta$ by a factor $\sqrt{\delta}$. % [main:2498]
\end{enumerate} % [main:2499]
We test this in the language modeling setting utilizing a Pythia-like 160M parameter transformer architecture~\citep{pythia} trained on 2.5B and 10B tokens from the SlimPajama dataset. We scale up the batch size by a factor of $\delta=4$ and keep the same number of iterations -- i.e., we have 10B tokens of training in the scaled-up runs. The sequence length in all of our experiments is 2048 tokens. We perform two experiments, and report results in Figure \ref{fig:pythia_rms} and Table \ref{tab:beta_values_reduced}: % [main:2501]
```
