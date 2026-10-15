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
