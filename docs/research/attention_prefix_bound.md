# The α = ½ prefix bound: what is false and a sufficient certificate

External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15c:staged/results/q3_attention_prefix_bound.txt`).
The bound in question is $\mathbb E\|\sum_{j<m}Q_j\|^2\le(K/L)\sum_{j<m}\mathbb ED_j^2$ ($Q_j$ the initial map's
input-propagated channel, $D_j$ the input movement), the prefix hypothesis of `prenorm_transformer_alpha_half_trained`.

- **No depth-independent all-prefix bound at finite width.** At $n=T=1$ with iid Gaussian init and one actual Adam
  step (positive ε, or sign Adam at boundary rates): for every finite $K$,
  $\lim_{L\to\infty}P(\max_{1\le m\le L}L|\sum_{j<m}Q_j|^2/\sum_{j<m}D_j^2>K)=1$ (a zero denominator counts as ratio 0). A finite-$L$ bound with $K$ growing in $L$ is not
  excluded (the Gaussian repair below). The limiting prefix ratio is
  $(\sum\beta_jH_j)^2/(8\sum H_j^2)$ with $\beta_j$ centred and $H_j$ predictable: a martingale whose LIL fluctuations are
  unbounded. This is sequential fluctuation, not $\Theta(L)$ alignment, and it is invisible at $L\le128$. Not refuted:
  the fixed-prefix expectation, its maximal version, and width-first statements. Zero-initialised $W_O$ /
  $W_{\rm down}$ make $Q_j\equiv0$.
- **Certificate (rank-free).** Suppose $Q_j=\xi_j+\rho_j$, with $\xi_j$ a martingale difference,
  $\mathbb E\|\xi_j\|^2\le(a/L)\mathbb ED_j^2$, and $\|\rho_j\|_{L^2}\le(b/L)\|D_j\|_{L^2}$ ($\rho$ need not be adapted). Then
  $K=(\sqrt a+b)^2$, and the maximal version has constant $(2\sqrt a+b)^2$. It avoids the normalised Gram, whose
  $\lambda_{\max}=O(1/L)$ certificate cannot hold once $L\gg nT$.
- **Obtaining it.** If the moved feature $\psi_j(h^t)-\psi_j(h^0)$ is measurable before the terminal $B_j$
  ($W_{\rm down}$ / $W_O$) is revealed, and $B_j$ is still a fresh Gaussian, then $Q_j=cB_ja_j$ is a martingale
  difference. For an MLP, $a\le L_\phi^2G^2/\epsilon_N$ with no width factor. Freshness means no value dependence at
  all. End-to-end backprop violates it ($B_j^\top\to$ earlier gradients $\to$ earlier updates $\to h_j^t$), and
  stop_gradient does not help. The open gap is a causal-proxy estimate: removing block $j$'s anticipative influence
  must change its unscaled old-map response by $O(L^{-1/2}D_j)$.
- **High-probability repair.** Gaussian innovations $\xi_j\mid\mathcal F_j\sim N(0,v_jI_n)$ with prefix variances
  $V_m\in[V_{\min},V_{\max}]$, $V_{\min}>0$, over the checked prefixes $1\le m\le L$, $J=\lceil\log_2(V_{\max}/V_{\min})\rceil$ dyadic bins, and a pathwise remainder bound give,
  with probability $\ge1-\delta$ for all prefixes, $K_\delta=(4\sqrt{a[\log5+\log((J+1)/\delta)/n]}+b)^2$. A variance
  range polynomial in $L$ gives $J=O(\log L)$, so this is depth-uniform when $n\gtrsim\log(1/\delta)+\log\log L$.
- **Stability needs less.** The expectation bound plus a direct-source bound $A$ gives
  $\sup\mathbb ED_m^2\le2A^2e^{2K}$ (Grönwall). Incoherence is not necessary: $e_{j+1}=(1-c)e_j+1/L$ is stable while
  failing the bound by $\Theta(L)$. The exact robust condition is a bounded propagator gain
  $\sup_m\sup_v[\|U(m,0)^*v\|+L^{-1}\sum_k\|U(m,k+1)^*v\|]$.
- **For the engine.** Certify α = ½ through a declared mechanism (filtration plus fresh-Gaussian or proxy witness with
  $a_t,b_t$, and a source budget), recording the channel identity and the probability scope. Independent Gaussian init
  is not enough. A one-pass runtime diagnostic, $\max_mL\|\sum_{j<m}Q_j\|^2/\sum_{j<m}D_j^2$ over prefixes with a positive denominator, certifies only the
  evaluated history.
