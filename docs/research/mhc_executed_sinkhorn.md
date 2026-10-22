# The executed positive-ε Sinkhorn map (mHC)

External analysis (gpt-pro 2026-10-15; raw text `external/2026-10-15c:staged/results/q2_mhc_executed_sinkhorn.txt`).
The entry floor, defect band, and final-sum Lipschitz bound are now Lean-verified; the full logit-Jacobian remains
unverified. This covers the map that `torch_ops.sinkhorn` executes ($A=\mathrm{softmax}_{\rm row}(Z)+\epsilon\mathbf1\mathbf1^\top$, a
column step, $K-1$ row / column pairs, every division by sum + ε), not the ideal doubly stochastic constraint.
$Z$ is $r\times r$ with $|Z_{ij}|\le H$ (within-row entry ratios of $A$ at most $R=e^{2H}$), $a_0=1+r\epsilon$ is $A$'s row
sum, $N=2K-1$ normalisations, and $0<\epsilon<1$ unless stated. Constants: $s=1-\epsilon$, $\sigma=1/(1+(r-1)R^2)$,
$m=s\sigma/R$, $a_*=s/(s+\epsilon R)$, $g=a_*^2(1-\tanh H)\in(0,1]$, $\rho=1-g<1$, $\eta_-=\epsilon/(a_0R+\epsilon)$.

- **Representation.** With $S=\mathrm{DS}(A)$ the exact doubly stochastic scaling, every iterate equals
  $t_j\,\mathrm{diag}(e^{u_j})\,S\,\mathrm{diag}(e^{-v_j})$. In a gauge with $\min_jb_j=1$
  ($S=\mathrm{diag}(a)A\,\mathrm{diag}(b)$) the potentials stay in $[0,2H]$, and
  $t_{j+1}=t_j/(t_j+\epsilon)$ gives $t_j^{-1}=\epsilon^j/a_0+(1-\epsilon^j)/(1-\epsilon)$. The potential
  oscillation contracts by $\rho$ per pair (Birkhoff / Dobrushin) and
  $0\le t_N-(1-\epsilon)\le(r+1)\epsilon^{2K}$. So $M_K\to(1-\epsilon)S$: the unequal defects decay geometrically in $K$,
  the common leakage $\epsilon$ persists, and there is no $\epsilon K$ mass loss.
- **Bounds, uniform in $K$ for $\epsilon<1$.** $M_{ij}\ge m$. Column defects $\eta_k$ (column sums $1-\eta_k$) are
  $\Theta(\epsilon)$ ($\ge\eta_-$), with $\mathrm{osc}(\eta)\le2\epsilon\sinh(2H\rho^{(K-2)_+})$. Row sums lie in $t_Ne^{\pm d_K}$ ($d_K=2H\rho^{K-1}$) and can
  exceed 1. At $\epsilon\ge1$, $M_K\to0$.
- **Stream.** Write $X=\mathbf1\mu^\top+D$. Exactly, $D_{l+1}=QM_l^\top D_l-(Q\eta_l)\mu_l^\top+c(Qu_l)b_l^\top$, where $Q$
  centres the copies, $c$ is the residual multiplier and $(u_l,b_l)$ the branch write. Deviations contract by
  $q=1-\eta_--rm<1$ (the exact quotient norm is cheap to compute). The mean is retained as
  $\prod_l(1-\bar\eta_l)=e^{-\Theta(\epsilon L)}$, so fixed $\epsilon$ destroys infinite-depth memory even as $K\to\infty$,
  and $\epsilon_L\sim L^\zeta$ needs $\zeta\le-1$. $\epsilon L=O(1)$ with $D_0=O(c)$ gives $D=O(c)$ for any $K\ge1$ (a
  bounded mean at $\alpha=\tfrac12$ is not proved). The row imbalance is harmless if $L^{1-\alpha}\rho^{K-1}=O(1)$. One
  block with $r=2$, $K=1$, both logit rows $(H,-H)$, $H>0$, any $0<\epsilon<1$, no branch and $X_0=\mathbf1\mu^\top$,
  $\mu\neq0$, gives $\eta_{1,2}=\epsilon/(2p+3\epsilon),\ \epsilon/(2(1-p)+3\epsilon)$ with $p=1/(1+e^{-2H})$, hence an
  $L$-independent $d(D_1)=|\eta_1-\eta_2|\,\|\mu\|>0$.
- **Jacobians.** An exact JVP recursion exists for $h=d\log B$. $|d\log M|\le2(1+4/g)\|dZ\|_\infty$ and
  $\|d\eta\|_\infty=O(\epsilon)\|dZ\|_\infty$, uniformly in $K$. The marginal Jacobians decay like $K\rho^K$.
- **Cotangents.** Exact column sums annihilate constant-input sensitivity ($J_M^*[\mathbf1v^\top]=-J_\eta^*[v]$). A
  copy-constant output cotangent instead needs the row-sum derivative to cancel, and at finite $K$ it does not. With $G=\mathbf1\nu^\top+E$:
  $\nabla_Z=J_M^*[DE^\top]+J_{\rm row}^*[D\nu]-J_\eta^*[G\mu]$. This is $O(c+\epsilon\|\mu\|)$ generically, and $O(c^2)$
  only with both marginal cancellations and $E=O(c)$ (a separate backward hypothesis). These are upper bounds.
- **For the engine.** Do not tag the map doubly stochastic or spectral-norm ≤ 1. Its unconditional stability norm is the
  copy-max norm. Carry three certificates separately: unequal attenuation (creates copy differences), common
  attenuation (memory, $\epsilon L$) and marginal-derivative cancellation (cotangents). Gradient powers, width exponents
  and lr exponents stay conditional on the surrounding graph and on nondegeneracy.

The primitive records logarithmic iteration growth separately from its base iteration count. If the residual contracts
by $2^{-q}$ per iteration and the iteration count grows by $k_a$ for each doubling of axis $a$, its declared residual
scale is $\prod_a a^{-qk_a}$. Copy-aware backward bounds compare this residual with epsilon rather than assuming a
near-unit row sum. These are declared theoretical constants, not fitted rates.
