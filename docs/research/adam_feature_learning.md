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
- **Every finite $t$.** $M_t>0$ and $C_t>0$ for every finite gradient history with $g_1\neq0$, via a positive-probability
  event at large $Z^0$: readout learning adds $\eta_A\sum_{r<t}\beta_1^{t-r}\lambda_rp_r^2/d_r\ge\eta_A\beta_1^{t-1}|g_1|$ to
  the hidden momentum ($p_r=\sum_{j\le r}\beta_1^{r-j}g_j$, $\lambda_r=(1-\beta_1)/(1-\beta_1^r)$,
  $d_r^2=\sum_{j\le r}\nu_{rj}g_j^2$ with $\nu_{rj}=(1-\beta_2)\beta_2^{r-j}/(1-\beta_2^r)$). The certified probability can be
  tiny: nondegeneracy, not a practical constant.
- **General criterion.** Write the feature change as $\Delta\Psi_t=\sum_s\alpha_{t,s}v_{t,s}$ with $\alpha_{t,s}$ the Adam
  momentum weights and $v_{t,s}$ the feature response (secant Jacobian times the Adam preconditioner) to historical
  gradient $s$; with $K_t(s,r)=\mathbb E\langle v_{t,s},v_{t,r}\rangle$, $\mathbb E\|\Delta\Psi_t\|^2=\alpha_t^\top K_t\alpha_t$, nonzero iff
  $\alpha_t\notin\ker K_t$. For minibatches and deeper layers the coordinate sum is taken before squaring; uniform
  constants are not implied by Gaussian init.
