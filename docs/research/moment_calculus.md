# The moment calculus cannot close; a relational-state replacement

External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15e:staged/results/qD_moment_calculus.txt`). Relevant to todo P0.10.1 (moment
propagation through primitives) and P0.7.3 (reuse and coherence).

**Counterexamples to a fixed state of mean, bulk variance and finitely many linear spikes (as stated by the source).**
- **The law matters beyond two moments.** $A=\pm1$ and $B\in\{-\sqrt2,0,\sqrt2\}$ (probabilities $\tfrac14,\tfrac12,\tfrac14$) both have
  mean 0, variance 1. For $F_n(x)=\tfrac1n\sum_i(\mathrm{ReLU}(x_i)-\tfrac12)$: $\mathbb EF_n(A)^2=\tfrac1{4n}$, $\mathbb EF_n(B)^2=(\tfrac{\sqrt2}4-\tfrac12)^2+\tfrac3{8n}$,
  so the RMS exponents are $-\tfrac12$ against 0.
- **Dependence must be kept.** $(X,X)$ and $(X,-X)$ have equal marginals; a residual add separates them (needs
  cross-tensor provenance / shared source).
- **A fixed map reads the covariance, not the spectrum.** Two covariances $P+\varepsilon Q$ and $Q+\varepsilon P$ with equal
  spectrum give different outputs under the map $W=P$ (needs $\mathrm{tr}(WCW^\top)$). The transcription does not define
  $P,Q$ or the normalisation, so its values ($\tfrac12$ against $\varepsilon/2$) are not reproduced here.
- **Sign-Adam produces unbounded structure from rank two.** $G_{ij}=i/n-(j+\tfrac12)/n$ has rank $\le2$, yet $\mathrm{sign}(G)$ has $k$
  leading singular values of order $n$ for any fixed $k$ (the kernel $\mathrm{sign}(a_i-b_j)$ is the compact description).
  A fixed spike count cannot close under one Adam step.

**Proposed replacement (design, not proved).** State = axis / storage information, shared-source provenance, raw use Grams
and cross-use queries, nonlinear coordinate-response functions, query-specific bounds and zero certificates;
mean / bulk / spikes remain as a certified fast path. Sound compression $C=\mu\mu^\top+s^2I+S\Lambda S^\top+E$ gives
$H_U=\|U\mu\|^2+s^2\|U\|_F^2+\mathrm{tr}(US\Lambda S^\top U^\top)+\mathrm{tr}(UEU^\top)$ only if $E$ is controlled by a relative
Loewner bound (small residual trace is not enough). Closure is claimed only for init chains with fresh Gaussian mixing,
finitely many inputs and retained nonlinear compositions. Conditional centering at init (a fresh centered output
projection makes a martingale depth energy) is lost after training.

**Primitive facts stated by the source (hypotheses in brackets).**
- Fresh Gaussian $W$ independent of $X$: $(Y_{1i},\dots,Y_{Pi})\mid X\sim N(0,ns^2K)$ with raw $K=X^\top X/n$ including means, so a
  nonzero input mean does not change the fan-in rule. Fixed $W$: $\mu_Y=W\mu$, $C_Y=WCW^\top$. Dependent $W$ needs mixed statistics.
- Consecutive norms compose exactly: $R_{\epsilon_2}(R_{\epsilon_1}(x))=x/\sqrt{(1+\epsilon_2)q+\epsilon_1\epsilon_2}$. Residual
  add: $K_Z=K_X+c^2K_Y+c(K_{XY}+K_{YX})$ (the maximum is an upper bound only without noncancellation). Attention:
  $K_Y=\mathbb E[AK_VA^\top]$, row-constant scores vanish, head-width exponents differ from model width, saturating
  softmax leaves the power-law domain. Tied embedding / head accumulate all uses before Adam. Max pool and top-k routing
  need the joint extremal law or a support-preservation margin.
- **One step.** First Adam step $U=\psi(G)$, $\psi(g)=g/(|g|+\epsilon)$ ($\beta$'s cancel); exact response
  $(Uz)_i=nF_z(a_i)$, no independence needed. Single use, $\epsilon=0$: $Ux=\mathrm{sign}(\delta)\|x\|_1$, so dense and sparse
  inputs of equal $\ell_2$ norm differ by $\sqrt n$ in Adam's lr exponent. Gaussian sign response:
  $\mathbb E[z\,\mathrm{sign}(g)]=\mu_z(2\Phi(\mu_g/\sigma_g)-1)+\tfrac{2c_{zg}}{\sigma_g}\phi(\mu_g/\sigma_g)$. Zero leading response needs a
  fluctuation certificate; later Adam steps need growing history kernels.
- **Reuse.** $G=\sum_s\alpha_s\delta_sx_s^\top$: $\|G\|_F^2=\alpha^\top(X\odot D)\alpha$; $\kappa_G=\|\sum G_s\|^2/\sum\|G_s\|^2\in[0,P]$.
  Adam needs the response function of the summed gradient. Tied readout with $h=E_{\rm token}$: the self-token inner product is
  order $n$ against $\sqrt n$ for independent rows, so an $n^{-1}$ multiplier controls the self channel and $n^{-1/2}$ does not.

**Measurement.** The probe measures means, raw moments, use / cross-use contractions, norm denominators, per-use gradient
energy $D_G=\sum\|\delta_s\|^2\|x_s\|^2$ with $\kappa_G=\|\mathrm{param.grad}\|^2/D_G$ (no $P\times P$ Gram), and executed
update action $H_U$. The source says measurements falsify guards and estimate slopes; they do not prove asymptotics.

## When the iid exponent calculus is exact at init (external, gpt-pro 2026-10-16, unverified)
External, unverified (gpt-pro 2026-10-16; raw text `external/2026-10-16b:staged/results/qH_iid_calculus_validity.txt`). Relevant to
todo P0.10.1 (moment propagation and nondegeneracy). Ensemble sense: $c\le n^{-2a}\mathbb EQ(X)\le C$ with $Q=\|X\|_F^2/N$; the
realized $Q^{1/2}=\Theta_P(n^a)$ is a different statement.

**Proved (the source's theorem).** Hypotheses: a graph whose every step satisfies C0–C7, at init with fresh Gaussian weights.
- C1 genuine freshness (independent of all inputs and of operands its output is combined with); C2 an activation on a fresh Gaussian preactivation with $0<c_\phi\le\mathbb E\phi(\sqrt qZ)^2\le C$;
  C3 noncancelling merges (unique largest exponent, a fresh centred summand, or a cross-use Gram bound $\mathbf1^\top G\mathbf1\ge c\sum G_{jj}$);
  C4 certified contractions (singular-value sandwich on a certified subspace; pooling $u^\top Ku\sim n^{2a}\|u\|^2$, a common fresh projection
  does not substitute); C5 nonzero normalisation input, $\epsilon$ not dominating, LayerNorm on centred energy;
  C6 shape/index/alias-correct ops; C7 embeddings at fixed indices with collision Gram, attention with values fresh given Q/K
  (participation $\Theta(1/P)$ if a $P^{-1/2}$ factor is used); C0 regular roots, pure-power aggregation, uniform integrability.
- Conclusion: $cn^{2a}\le\mathbb EQ(X_v)\le Cn^{2a}$ for every accepted nonzero tensor (realized version for LLN-covered wide tensors).
  Basis: $Y_{i,:}\mid F\sim N(0,s^2K_X)$ iid, so $\mathbb E[Q(Y)\mid F]=s^2Q(X)$ and a fresh innovation cannot cancel.

**Asserted without proof in the source.** The result is a sound certifier (proof-carrying sufficient conditions), not a universal
finite-moment calculus. Verifying a certificate (provenance bitsets, aliases, shapes, patterns, witnesses) is polynomial in graph plus
certificate size; discovery is not claimed. For arbitrary computable width-dependent fixed tables the question is undecidable (halting).
Proposed contract: `CERTIFIED_EXACT` / `CERTIFIED_DIFFERENT` / `UNKNOWN`.

**Refuted: the naive iid exponent calculus is not universal (counterexamples listed by the source; C0–C7 are what they violate).** Centring before pooling
($n^{-1}\sum(g)_+\to1/\sqrt{2\pi}$); a projection shared across positions (average exponent 0); a fixed map $11^\top/n$ on a fresh
tensor (exponent 0); a non-Gaussian law with equal mean and variance but a different ReLU mean (mean and covariance do not close
under nonlinearities); a tied readout $e^\top e/n\to1$; cancellation $g+(-g+h/n)$; a permutation alias $g-\Pi g$ ($\mathbb EQ=4/n$);
$\mathrm{ReLU}(-1)=0$; $\epsilon$ at scale $g/n$; LayerNorm's centred energy; size-weighted concat; a fixed embedding row $n\mathbf1$;
dependent scores/values; one-hot attention; causal averaging with RMS $\sim\sqrt{\log n/n}$. Closure: no universal fixed-dimensional
state (moment-matching laws); the exact semantics is the pushforward of the joint law of live tensors and aliases.

**Conditional (repair rules, asserted by the source; hypotheses in brackets).** Fixed maps $\mu_Y=T\mu$, $C_Y=TCT^\top$ [$T$ fixed, not
fresh]; residual $M_{X+Z}=M_X+M_Z+M_{XZ}+M_{ZX}$ [cross-moments known]; norms as exact realized-Gram transforms with exponent $a-\max(a,e)$
[realized Gram known]; concat exponent $\tfrac12[\max(b_j+2a_j)-\max b_j]$ [size-weighted]; tied readout $\mathbb Ef^2=r^2+s^2/n$ [immediately
after a separating fresh Gaussian map]; attention $\mathbb EQ=s^2\mathrm{tr}(AKA^\top)/I$ [values fresh given $F$; dependent values need conditional mean and covariance].
Reuse of one Gaussian matrix (transcript $WU=Y$, $W^\top V=Z$): $W\mid$ transcript $=W^*+(I-P_V)\tilde W(I-P_U)$. A vanishing leading
cross-Gram is unresolved (needs the subleading term).
