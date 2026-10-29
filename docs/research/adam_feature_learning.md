# Adam feature learning beyond the first step

External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15a:staged/results/q4_adam_multistep.txt`).

**Setting.** One example $x=1$; $f=n^{-1}\sum_i A_i\phi(Z_i)$ with $(A_i^0,Z_i^0)$ iid $N(0,I_2)$ and
$\phi\in\{$ReLU, GELU, SiLU$\}$; both layers trained by bias-corrected Adam with $\epsilon$ outside the root, raw
$\epsilon_A/n,\epsilon_Z/n>0$, learning rates $\eta_A,\eta_Z>0$, $0<\beta_1,\beta_2<1$ (the same $\beta_1$ in both layers for
the every-step result). $g_s=\ell'(f_{s-1})$ is the executed loss derivative, $g_1\neq0$. Hidden gradient history
$H_s=g_sA_{s-1}\phi'(Z_{s-1})$. Expectations are over the initial law of one neuron (the width limit).
Movement statistics: incremental $M_t=\mathbb E[(\phi(Z_t)-\phi(Z_{t-1}))^2]$, cumulative
$C_t=\mathbb E[(\phi(Z_t)-\phi(Z_0))^2]$; signed $S_t=\mathbb E[A_{t-1}\phi'(Z_{t-1})\,\mathrm{Adam}_t(H_{1:t})]$.

- **Signed bound refuted.** Some quadratic loss gives $S_1>0$, $S_2=0$ with $g_2\neq0$; no positive lower bound on
  $S_t$ relative to $S_1$ holds.
- **Two steps.** For every $g_2$: $M_2\ge c_*M_1$ and $C_2\ge c_*M_1$, with an explicit
  $c_*(\beta_1,\beta_2,\epsilon_Z/|g_1|,\epsilon_A/|g_1|,\eta_Z,\eta_A)>0$, proved on two positive-probability events of the
  initial law (small $g_2$: the old momentum moves; large $g_2$: the trained readout gives a new hidden gradient).
- **Every finite $t$** (Lean, $B=1$, any $d$: positivity iffs `adam_moving_event_iff` for $M_t$ and
  `adam_cumulative_moving_event_iff` for $C_t$; the constant below is `tail_sum_ge`, which they do not need. The
  source's route fails for $C_t$: at large $Z^0$ the large-$|v_0|$ term $\sum$tailA can vanish, so the proof takes $v_0$
  near the $v|v|$ kink of the limit `zLim` instead. Bounded activations (tanh, sigmoid): both iffs hold; the hidden
  step is $\epsilon$-dominated on far rows, and $C_t$ needs readouts $v_0=\kappa/\phi'(R)$ and a second-order identity
  in $\kappa$, which uses $\phi'$'s exponential tail). Source: $M_t>0$ for every finite gradient history with
  $g_1\neq0$, via a positive-probability
  event at large $Z^0$: readout learning adds $\eta_A\sum_{r<t}\beta_1^{t-r}\lambda_rp_r^2/d_r\ge\eta_A\beta_1^{t-1}|g_1|$ to
  the hidden momentum ($p_r=\sum_{j\le r}\beta_1^{r-j}g_j$, $\lambda_r=(1-\beta_1)/(1-\beta_1^r)$,
  $d_r^2=\sum_{j\le r}\nu_{rj}g_j^2$ with $\nu_{rj}=(1-\beta_2)\beta_2^{r-j}/(1-\beta_2^r)$). The certified probability can be
  tiny: nondegeneracy, not a practical constant.
- **General criterion.** Write the feature change as $\Delta\Psi_t=\sum_s\alpha_{t,s}v_{t,s}$ with $\alpha_{t,s}$ the Adam
  momentum weights and $v_{t,s}$ the feature response (secant Jacobian times the Adam preconditioner) to historical
  gradient $s$; with $K_t(s,r)=\mathbb E\langle v_{t,s},v_{t,r}\rangle$, $\mathbb E\|\Delta\Psi_t\|^2=\alpha_t^\top K_t\alpha_t$, nonzero iff
  $\alpha_t\notin\ker K_t$. For minibatches and deeper layers the coordinate sum is taken before squaring; uniform
  constants are not implied by Gaussian init.

## Transformer coefficients and the every-step floor (external, gpt-pro 2026-10-15, unverified)
External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15e:staged/results/qB_transformer_coefficients.txt`).

**Proved (source's statements).**
- **Smooth readout bracket.** $f=F'$ with $F$ = SiLU or exact GELU: $f(-x)=1-f(x)$, global $-\tfrac16\le f\le\tfrac76$. For any
  conditionally symmetric $Y_s$, $H(s)=\mathbb E[f(s+Y_s)\mid s]$ lies in $[\tfrac5{12},\tfrac76]$ for $s>0$. Pairing $s$ with $-s$
  gives $\mathbb E[f(S)f(S+Y_S)]\ge\tfrac1{16}$ for SGD ($Y=-cf(s)U$) and Adam ($Y=-cf(s)U/(|f(s)U|+\epsilon)$) at every
  $c>0$, $\epsilon\ge0$ (SGD alone $\ge\tfrac1{12}$); both tend to $\tfrac14$ as $c\to\infty$. Hypotheses: $S$ symmetric,
  $Y_S$ conditionally symmetric given $S$ (the todo's "all base lr" target; not checked here).
- **Zero-action and cancellation examples (so universal certification is false).** One-key attention rows and
  constant-contrast rows have zero attention gradient ($\ker C(p)=\mathrm{span}\,\mathbf1$). A branch-cancellation example
  has branch derivatives $-2\mathrm{sech}^21,\mathrm{sech}^21,\mathrm{sech}^21$ summing to 0. Aggregate damped-Adam pairing can vanish; RMS-norm
  radial Jacobian is $\epsilon_N/r^3$ (zero at $\epsilon_N=0$).
- **Two-step zeros.** Adam, $\ell=\theta^2/2$, $\theta_0=a$, $\eta=(1+\beta_1)(a+\epsilon)$: $\theta_1=-\beta_1a$, $\hat m_2=0$.
  SGD mean-field two-layer ReLU at $\eta=1/y$, $y=\tfrac34+\tfrac1{2\pi}$: $f_1=y$ exactly and second-step gradients vanish,
  $E_2=0$ with $E_1>0$.
- **No uniform temporal floor under Adam.** A Gaussian two-layer example (any $0<\beta_1,\beta_2<1$, $\eta,\epsilon>0$; a
  hinge-type loss $(r_*-f)_+^2/(2r_*)$ that goes flat after step 1) has $E_t>0$ at every $t$ but
  $E_t/E_1\le C\beta_1^{2(t-1)}\to0$, $E_t$ the mean-square feature movement. This refines the every-finite-$t$ positivity
  above: the certified constant decays with $t$.

**Conditional (sufficient conditions, not shown for a transformer).**
- Restoring a floor: $K_t\succeq k_*E_1I$ gives $E_t\ge k_*\tfrac{1-\beta_1}{1+\beta_1}E_1$; persistent innovation
  $\mathrm{dist}^2(R_{tt},\mathrm{span}\,R_{t,<t})\ge\nu_*E_1$ gives $E_t\ge(1-\beta_1)^2\nu_*E_1$.
- **Tested-use coefficients** of attention (hypothesis: the empirical input-coordinate law converges to $N(0,S)$ given
  limiting globals $H$, with $b$ $H$-measurable): SGD action $\chi_k=(Sb)_k$, Adam action $\chi_k/\sqrt\omega\cdot m(\epsilon/\sqrt\omega)$,
  $\omega=b^\top Sb$, $m(r)=\mathbb EZ^2/(|Z|+r)\ge 2\varphi(2)/(2+r)$. The squared coefficient is positive iff
  $P(\omega>0,\chi_k\ne0)>0$; event bounds follow. Without that Gaussian hypothesis (fixed-head attention keeps non-Gaussian
  globals) the conditional laws and margins are open for an arbitrary transformer.
- Softmax contrast: $|z|\le H$ gives $\|C(p)a\|\ge e^{-2H}v_*/K$. For $S=I$, $\epsilon=0$ the value-gradient coefficient is
  $\tfrac2\pi p_k^2P_{\rm eff}$, $P_{\rm eff}=1/\sum p^2\in[\max(1,Ke^{-2H}),K]$.
- Depth rows: with $\kappa\sim L^\zeta$ two-sided, the binding block lr exponent is $b=\alpha-(1+\zeta)/2$; the executed
  transformer prefix estimate and joint lower margin are unproved.

## Attention init: tested-use coefficients via $\sigma_K$, $\tau_K$ (external, gpt-pro 2026-10-16, unverified)
External, unverified (gpt-pro 2026-10-16; raw text `external/2026-10-16b:staged/results/qI_attention_init_coefficients.txt`; the source's
`attention_init_certificate.py` is not in the repo). Targets the 7 open attention rows of todo P0.3. Hypotheses: last query only,
$K$ attended keys, fixed $H$ (globals) with head dimension $d\to\infty$ and $(Z,A)$ jointly Gaussian ($\mathrm{Cov}Z=\delta\delta\delta$,
$\mathrm{Cov}A=I$, $A$ independent of $Z$), RMS normalisation without additive $\epsilon$, optimizer $\epsilon=0$.

**Proved (the source's statements; $p=\mathrm{softmax}(Z)$, $C=\mathrm{diag}p-pp^\top$).**
- The signed expected action is exactly 0 for all six groups ($u\to-u$); the positive result is for the mean-square tested-use action.
- Coefficients are limits of: matrix SGD $\lambda^{-2}\mathbb E\|GX\|_n^2$, matrix sign $n^{-2}\mathbb E\|\mathrm{sign}(G)X\|_n^2$, gain SGD
  $n^2\lambda^{-2}\mathbb E\|G\odot t\|^2$, gain sign $\mathbb E\|\mathrm{sign}(G)\odot t\|^2$ (matrices and gains have different SGD
  normalisations with the $1/n$ readout).
- With $\sigma_K=\mathbb E\sum p_j^2$ and $\tau_K=\mathbb E\,\mathrm{tr}C^2$, the SGD coefficients are $W_v$: $\sigma_K/K$, $W_q$: $\tau_K$,
  $W_k$: $\tau_K/K$, $g_q$: $3\tau_K$, $g_k$: $(1+2/K)\tau_K$, shared gain $g$: $(1+2/K)\sigma_K+(4+2/K)\tau_K$; sign constants
  $2/(\pi K)$, $2/\pi$, $2/(\pi K)$, 1, 1, 1 (same order $W_v,W_q,W_k,g_q,g_k,g$).
- Certified bounds (the source says certified; $C\succeq\tfrac{e^{-2}}{K}I$ on $\mathbf1^\perp$ when all scores lie in $[-1,1]^K$): $\sigma_K\ge1/K$; $\tau_K\ge\tfrac{K-1}{K^2}e^{-4}(2\Phi(1)-1)^K>\tfrac{K-1}{55K^2}(17/25)^K$. For $K=2$: $\sigma_2\in[0.6364249,0.6372514]$,
  $\tau_2\in[0.1478998,0.1483131]$ (interval enclosures, not kernel-checked here), giving SGD lower bounds $W_v$ 0.3182, $W_q$ 0.1479,
  $W_k$ 0.0739, $g_q$ 0.4437, $g_k$ 0.2958, $g$ 2.0123.
- Scalar per-head gains: coefficient $J_K=\mathbb E\|C(z)z\|^2>0$, $J_2\in[0.0542980,0.0548879]$.

**Variants (source statements; different regime or observable).**
- Fixed $d$ as $H\to\infty$ (q/k RMS norm, $d\ge3$): scores are non-Gaussian with density $\propto(1-z^2/d)^{(d-3)/2}$ and the coefficients
  change (formulas in the source); the $K=2$, $d=3$ lower bounds are $W_v$ 0.25, $W_q$ $4.9\times10^{-4}$, $W_k$ $2.4\times10^{-4}$. Edge cases: $d=1$
  (sign normalisation: $W_q$, $W_k$ coefficients 0 and gain sign $1-2^{1-K}$) and $d=2$ ($W_q$, $W_k$ SGD second moments infinite, $\mathbb ER^{-2}=\infty$).
  Without q/k norm the source gives positive raw coefficients for every $d\ge1$ (its bounds (29)).
- Gains shared across heads: $g_q$: $(H+2)\tau_K$, $g_k$: $(H+2/K)\tau_K$ at fixed $H$.

**Not claimed.** No positive deterministic bound for every realized init (fixed-head randomness); local tested-use only, no claim
about cancellation at the final attention output.
