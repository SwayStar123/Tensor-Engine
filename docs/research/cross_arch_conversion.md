# Converting per-group base constants across architectures (internal analysis, 2026-10-22)

Follows `cross_arch_constants.md` (same model (Q), notation, role matching $\pi$). Target: write each group's optimal
constant as $c^*_{B,h}=F_h(\mathrm{arch}_A,\mathrm{arch}_B,\theta_{\rm data})$ with $\theta_{\rm data}$ a few data
statistics measured once, so that B needs no sweep. Proved statements are in (Q); numbers come from
`experiments/cross_arch_toys.py` (`tests/test_cross_arch_toys.py`).

## 1. Separation theorem (exact in (Q), power-law regime)

Write a matched group's risk in effective-rate units $\rho$ (the output-space step per optimizer step):
$r_g(\rho)=a_g\rho^{-\alpha_g}+b_g\rho/B_g$ with $a_g=M_g\Gamma(\alpha_g+1)(2T)^{-\alpha_g}$ from
$\mu_g([0,x])\sim M_gx^{\alpha_g}$, and $\rho=\kappa_gc$ where $\kappa_g$ is the group's output step per unit base
constant ($\kappa$ absorbs the Jacobian scale of the group's output path; for Adam's weak-force rate
$\kappa\propto\sqrt{B_g}$ as well). Then $\rho^*_g=(\alpha_gM_g\Gamma(\alpha_g+1)(2T)^{-\alpha_g}B_g/b_g)^{1/(\alpha_g+1)}$.

**Theorem S.** Suppose the change A → B acts on role $h=\pi(g)$ only through (i) a scalar Jacobian factor
$\kappa_h/\kappa_g=s_h$ on its output path, (ii) an exposure change $e_h=B_h/B_g$, (iii) a residual-share change
$\rho_h=M_h/M_g$, with the spectral exponent $\alpha_g$, the per-sample noise $b_g$ and the horizon unchanged. Then
$$c^*_{B,h}=c^*_{A,g}\;s_h^{-1}\;e_h^{\frac1{\alpha_g+1}-\frac12}\;\rho_h^{\frac1{\alpha_g+1}}\qquad(\text{Adam weak-force rate};\ s_h^{-(1+d)}\text{ for a degree-}d\text{ transform}).$$
Architecture part: $s_h$ and $e_h$ (and, for additive sharing, $\rho_h$: section 2). Data part: $\alpha_g$ only, one
number per role, identifiable on A from a two-horizon sweep ($c^*_T\propto T^{-\alpha/(\alpha+1)}$) or a batch sweep
($\propto B^{1/(\alpha+1)}$), or from the spectral probe of section 3. Proof: substitute into $\rho^*$ and divide.
Outside the power-law regime (a few curvature atoms, $cT\not\gg1$) no finite statistic replaces $\mu_g$
(`per_group_constants.md`): the conversion then needs the measurement of section 3 or Theorem 2's exact rescale
($c^*/s$ when the whole functional is rescaled, no $\alpha$ needed).

What (Q) says about the common transformations (the engine's graph tells which apply to which role):
- **Jacobian rescale** (gate or routing weight at init, a multiplier, stream attenuation, depth-coherence change):
  exact, $c/s_h$, no data statistic. A common $s$ is one global scalar.
- **Exposure** (routed expert $k/N$, token frequency for lookup rows): exact with $\alpha_g$; the engine's $\sqrt B$
  rule is the $\alpha=1$ case.
- **Additive mode sharing** (C1 / C2): the extra group takes residual share from the matched group on the shared
  mode; the sum of output rates on the mode is conserved and the split is a flat direction. Architecture only.
- **Multiplicative gate on a multi-coordinate output** (mHC write gate, router weight): the gate reaches only the
  radial direction of the branch output; the share it takes is the residual's projection on that direction, a data
  statistic (measurable at init, section 3) and not first-order additive (section 4).
- **Spectral-shape change** (a role reading a different tensor: the mHC read mix of four streams, latent attention):
  no finite-statistic conversion; measurement or sweep.
- **Regime crossing** ($\chi_h=e_h\chi_g$ moves a group to another row of `adam_clock_rule.md`): the exponents
  themselves change; the engine reports the row, the SNR is data.

## 2. The spectral-norm lineage as a conversion map

- **Modula** (`docs/papers/modular_norm.md`): each atom's normalised update has own-norm size $\eta/s_k$ with $s_k$
  built by the composition / concatenation rules (`:24,27`, `def:composition`), and
  Proposition `prop:character` bounds atom $k$'s output-space change by $\eta\,m_k/M$ (`:117`). So a mass vector is a
  budget of output-space rates $\rho_k=\eta m_k/M$, and composition supplies the architecture part ($s_h$: the
  sensitivities and the residual $1/L$ factors divide out). That is Theorem S's factorisation with $\rho_k$ as the
  transferred quantity and $s_h$ derived from the module tree: a structural conversion map for the Jacobian-rescale
  part. Its limits: the bounds are tight only for aligned updates at init (well-normedness "not enforced throughout
  training", `:14`); masses are tuned per task and architecture ($m\sim5$ GPT, $0.5$ ResMLP, $20$ ResNet; transfer
  TinyStories → OpenWebText "reasonably well", less from Shakespeare, `:146,151`), consistent with masses being data
  statistics (residual shares); batch and duration are not scaled (`:11`), so exposure is outside it.
- **Role-matched masses, exactness in (Q).** Matching $\rho_h=\rho_g$ is exact iff the change on role $h$ is a pure
  Jacobian rescale (Theorem S with $e_h=\rho_h=1$). Exposure needs $\rho_h=\rho_ge_h^{1/(\alpha+1)}$, a mass
  rescale Modula does not perform. New atoms: Modula normalises by the total mass, so giving a new gate mass $m_\gamma$
  dilutes every matched share to $m_k/(M+m_\gamma)$. In C2 that is wrong on both modes (mode 1 over-stepped, mode 2
  under-stepped); exactness needs the new atom's mass taken from the compound it shares an output with
  (`tare` the gated branch to A's mass, `:32`, Definition `def:tare`), which conserves each mode's rate; the
  inner split is C1's flat direction for additive sharing and a data statistic for multiplicative gates.
- **Spectral condition / Scion** (`docs/papers/spectral.md:60,113`; `docs/papers/scion.md:37,154`): per-layer
  spectral-norm steps $\eta\sqrt{n_\ell/n_{\ell-1}}$ with layerwise radii $\rho_\ell$; the same output-space budget
  idea with the radii as the transferred per-role constants. Scion's transfer lemma is width only, batch 1, MLP.
- **FLeRM** (`docs/research/function_space_lr.md:63,96-98`): measures each layer's realised output-space step
  $\|\Delta_\ell f\|$ in a base model and enforces it, $\eta^\ell\leftarrow\eta_0\|\Delta_\ell f\|^{\rm base}/\|\Delta_\ell f\|$
  (Eq. 19), set once after warm-up. As a measurement it gives $\kappa_h$ on B from a few steps, no sweep, and
  $\rho^*_g=\kappa_gc^*_{A,g}$ on A: the Jacobian-rescale part of Theorem S without computing $s_h$ (gauge-invariant,
  `:92`). It does not close the information gap for new components: it records the realised step, not the
  residual-weighted spectrum that sets the optimal one (uniform masses "still transfer but lose some loss", `:98`); a
  zero-initialised component has no step to match (its LoRA warm-up, `:84`).

## 3. The impossibility direction and the minimal measurement

**Theorem I (exact in (Q)).** Let $S_A$ be the span of A's output-space Jacobian directions and let B have two
unmatched groups $u_1,u_2$ whose blocks are orthogonal to $S_A$ and to each other, with curvatures
$\lambda_1\ne\lambda_2$. For data laws $y=f+a\,u_1+b\,u_2+\xi$ with $(a,b)\in\{(a_0,b_0),(b_0,a_0)\}$ and the same
$f$ and noise, A's loss differs by the constant $(a^2+b^2)/2$ only, so A's entire risk surface $R_A(\cdot)$, its
argmin, its sweep curvature and its horizon exponents coincide across the two laws; yet
$\mu_{u_i}=\tfrac12\lambda_ia_i^2\delta_{\lambda_i}$ differ and so do the $c^*_{u_i}$. No function of A's tuning
determines them; any fixed choice has regret at least half the two laws' gap on one of them. Hence components that
fit structure outside A's function class need a measurement on B or on the data.

**Minimal measurement (proposition, (Q)).** The optimal constant of a block is a functional of its residual-weighted
spectrum $\mu_u=\tfrac12\sum_i\lambda_ie_i^2\delta_{\lambda_i}$ and its noise. The initial gradient has spectral
measure $\omega(d\lambda)=\sum_i(v_i\cdot g_0)^2\delta_{\lambda_i}=2\lambda\,\mu_u(d\lambda)$, so $k$ Lanczos steps
from $g_0$ give the $k$-node Gauss quadrature of $\omega$ with $k$ Hessian-vector products, no sweep; two
independent gradient probes remove the same-probe bias (`adam_clock_rule.md`, the 0.36 discriminator). In the
power-law regime two numbers $(M_u,\alpha_u)$ and the minibatch gradient variance give $c^*_u$ in closed form. Caveat:
a network's Gauss–Newton spectrum at init is a proxy for the trajectory's $\mu$, and the window
$\lambda\in[1/(cT),1/c]$ must be resolved. Not checked numerically here.

## 4. Toy validation (`experiments/cross_arch_toys.py`; numbers regression-tested)

- **Exposure, exact risk:** $\hat\alpha$ from the dense group's optimum at $T$ and $2T$ is 0.483 / 0.994 / 2.042 for
  $\alpha=\tfrac12,1,2$; the converted expert constant leaves 0.5% / 0.4% ($\alpha=\tfrac12$) and 0.14% / 0.07%
  ($\alpha=2$) of the zero-shot regret at $k/N=\tfrac18,\tfrac1{32}$. Closes the gap.
- **Exposure, Adam toy** (group 2 sees $f_2B$ samples; $f_2=\tfrac14$): the two-horizon $\hat\alpha$ is large
  ($p=0.96$, $\hat\alpha\approx27$; unstable as $p\to1$) and the conversion $c_Af_2^{1/(\hat\alpha+1)-1/2}=0.135$
  against group 2's own optimum $0.102$ removes 73% of the zero-shot regret (85% at $f_2=\tfrac18$). The optimum
  ratios $1.44$, $1.80$ follow $f_2^{-0.27}$, not the $f_2^{-0.46}$ the duration exponent implies: (Q)'s single
  $\alpha$ linking duration and exposure is not exact for this Adam toy (momentum, coherent-drift start).
- **Multiplicative gate, Adam toy:** the additive sum rule $c_1=c_A-c_g$ (both groups move an output coordinate by
  $0.8$ per unit constant) is wrong: at $c_g=0.03$ it removes 34% of the zero-shot regret; at $c_g\ge0.1$ it clips
  to the floor and the frozen matrix leaves the gate nothing to scale (loss 0.64 at $c_g=0.3$). The gated group's
  optimum follows $c_1^*c_g\approx2.0\cdot10^{-4}$ over a decade ($c_g=0.03,0.1,0.3$: $1.86,2.05,2.04\cdot10^{-4}$),
  an empirical law of this toy with no derivation: the gate learns the scale and the matrix only the direction.
  Multiplicative gates are in the residual set (measurement or a 1-D sweep of the split).

## 5. Llama → V4.1 conversion rule and what the engine can compute

| Step | Rule | Engine today | Needed |
|---|---|---|---|
| Role matching $\pi$ | equal `ParamGeometry`, transform, `Rule` exponents, stream position | all in `Derivation` / `parameterize` | a `role_key(name)` export of that tuple incl. branch membership |
| Exposure $e_h$ | $k/N$ per routed member, 1 for the shared expert; lookup rows by token frequency | $k/N$ inside `route` (ROUTE_BACKWARD_VALUES), not exported | `Rule.exposure` (Mono + constant) |
| Jacobian factor $s_h$ | product of init scalars A lacks on $h$'s output path: read gate $\sigma(0)+10^{-6}=\tfrac12$ on the branch input (before RMSNorm: a norm removes it), write gate $2\sigma(0)=1$, routing weight $1.5/k$, `wo_a`/`wo_b` low-rank chain, stream mix $\approx1/n$ | exponents only; the unit gauge's forward constants exist for primitives | numeric O(1) forward scale of each matched output path at init, or FLeRM's $\kappa_h$ measured on B |
| Shared-mode taring | branch total output rate $=$ A's; additive: flat split; multiplicative: measured share | nothing | a `shares(h)` listing of the groups writing each output mode; the split needs measurement |
| Common factor | pre-norm coherence vs Sinkhorn contraction $q$ | $q$ bounds from the executed-Sinkhorn certificates | one scalar (arm (d1)) or measurement |
| Residual set | router, `hc.fn`, gate / base vectors, collapse, indexer, compressor; multiplicative splits | none | Lanczos $\mu$ probe (section 3) or 1-D sweeps |

## 6. JUPITER arm (d): recipe and pre-registered prediction

Recipe (from arm (a)'s Llama sweep): (1) per matched role, $c^*_{A,g}$; (2) $\hat\alpha$ from the Llama two-horizon
sweep (one global value if per-role is noisy; report the schedule, since the exponent depends on it); (3) on the
DeepSeek proxy, FLeRM-style $\kappa_h$ and on Llama $\kappa_g$ at matched early steps (after warm-up, two measurements
per group, no sweep); (4) $c_{B,h}=c^*_{A,g}(\kappa_g/\kappa_h)\,e_h^{1/(\hat\alpha+1)-1/2}$ for matched groups,
$e_h=k/N$ for routed experts; (5) unmatched groups at the gauge default (d0) and, as (d1), one global scalar re-tuned;
(6) gates: default constant, no taring (the split is unresolved, section 4).

Prediction. Arm (a)'s per-group 1-D sweeps give a regret attribution $\mathrm{reg}_h(b)=R(c_b\text{ on }h,\ c^*
\text{ elsewhere})-R(c^*)$. Under the stated assumptions (Theorem S's factorisation on the matched roles, one
$\hat\alpha$ valid for them, unmatched blocks decoupled), $(d_0-a)\approx\sum_{h\ \mathrm{unmatched}}\mathrm{reg}_h(b)+
\sum_{h\ \mathrm{gated}}\mathrm{reg}_h(b)$: the conversion removes the matched, non-gated part of $(b-a)$. Pass
criterion: $(d_0-a)$ within noise of that sum, and $(d_0-a)\le\tfrac12(b-a)$ when the matched non-gated part is at
least half of $(b-a)$ in the attribution. Failure modes with distinct signatures: a matched group whose converted
constant is off by more than the $\hat\alpha$ error implies a spectral-shape change (section 1); routed experts off
from the shared expert by other than $e_h^{1/(\hat\alpha+1)-1/2}$ implies the single-$\alpha$ link fails as in the
Adam toy. Gauge: unchanged from `cross_arch_constants.md` (identical on the entrywise degree-0 path).

Open: the multiplicative-gate split (second order), the Lanczos probe on a real network, and the engine outputs in
the table.
