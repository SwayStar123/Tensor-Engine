# Converting per-group base constants across architectures (internal analysis, 2026-10-22)

Follows `cross_arch_constants.md` (same model (Q), notation, role matching $\pi$). Target: write each group's optimal
constant as $c^*_{B,h}=F_h(\mathrm{arch}_A,\mathrm{arch}_B,\theta_{\rm data})$ with $\theta_{\rm data}$ a few data
statistics measured once, so that B needs no sweep. Proved statements are in (Q); numbers come from
`experiments/cross_arch_toys.py` and are pinned in `tests/test_cross_arch_toys.py`.

## 1. Separation theorem (exact in (Q), power-law regime)

Per group, in output-space rate units $\rho$ (output step per optimizer step), $r(\rho)=a\rho^{-\alpha}+b\rho/B_g$ with
$a=M\Gamma(\alpha+1)(2T)^{-\alpha}$ from $\mu([0,x])\sim Mx^{\alpha}$, $B_g$ the exposure and $b$ the per-sample noise
level, so $\rho^*=(\alpha aB_g/b)^{1/(\alpha+1)}\propto(MB_g)^{1/(\alpha+1)}$. The base constant enters through
$\rho=\kappa c$ with $\kappa=J\sqrt{B_g}$ for Adam's weak-force rate ($J$ the output step per unit constant from the
group's Jacobian scale; the $\sqrt{B_g}$ is the denominator's; a degree-$d$ transform has $\kappa=J^{1+d}\sqrt{B_g}$).

**Theorem S.** Suppose A → B acts on role $h=\pi(g)$ only through a Jacobian-only factor $s_h=J_h/J_g$, an exposure
change $e_h=B_h/B_g$ and a residual-share change $\rho_h=M_h/M_g$, with $\alpha$, $b$ and $T$ unchanged. Then
$$c^*_{B,h}=\frac{\rho^*_h}{\kappa_h}=c^*_{A,g}\;s_h^{-(1+d)}\;e_h^{\frac1{\alpha+1}-\frac12}\;\rho_h^{\frac1{\alpha+1}},
\qquad\text{equivalently}\quad c^*_{B,h}=c^*_{A,g}\,\frac{\kappa_g}{\kappa_h}\,e_h^{\frac1{\alpha+1}}\,\rho_h^{\frac1{\alpha+1}},$$
the second form when the measured $\kappa$ (which already carries $\sqrt{B_g}$) is used. Architecture part: $s_h$
and $e_h$. Data part: $\alpha$, one number per role, from a two-horizon ($c^*_T\propto T^{-\alpha/(\alpha+1)}$) or
batch ($\propto B^{1/(\alpha+1)}$) sweep on A, and $\rho_h$, a ratio of residual-weighted spectral masses (a target
statistic; only a separately stated structural premise, such as C1's conserved mode, makes a particular share known
from the graph). Proof: divide the two $\rho^*$ and the two $\kappa$. Outside the power-law regime no finite statistic replaces $\mu$;
Theorem 2's exact rescale ($c^*/s$, no $\alpha$) is the other exact case.

Classification of transformations (the graph tells which applies to which role):
- **Jacobian rescale** (gate or routing weight at init, multiplier, stream attenuation, depth-coherence change):
  exact, $c/s_h^{1+d}$, no data statistic; a common $s$ is one global scalar.
- **Exposure** (routed expert $k/N$, token frequency for lookup rows): exact with $\alpha$; the engine's $\sqrt B$ rule
  is the $\alpha=1$ case.
- **Additive mode sharing** (C1 / C2): the mode's total rate is conserved, the split is flat. Architecture only.
- **Multiplicative gate on a multi-coordinate output**: the gate reaches the branch output's radial direction only;
  its share is a data statistic and the conversion is not first-order additive (section 4).
- **Spectral-shape change** (a role reading a different tensor: the mHC read mix, latent attention): no
  finite-statistic conversion; measurement or sweep.
- **Regime crossing** ($\chi_h=e_h\chi_g$ moves a group to another row of `adam_clock_rule.md`): the exponents change.

## 2. The spectral-norm lineage as a conversion map

**What κ is.** Along group $h$'s step $u_h$ per unit constant, $L(c)\approx L_0-ca+\tfrac12c^2b$ with
$a=\langle-\nabla_fL,\Delta f\rangle$ and $b=\Delta f^\top H_f\Delta f+\langle\nabla_fL,\partial^2f[u_h,u_h]\rangle$
($H_f$ the loss's Hessian on the outputs). So $c^*\propto a/b$, and the conversion needs $\kappa_h:=b/a$.

- *In (Q).* With preconditioner $P$, step $-Pg$ and Hessian $H$: $a=g^\top Pg$, $b=g^\top PHPg$, so with
  $y=P^{1/2}g$, $b/a=y^\top My/y^\top y$, $M=P^{1/2}HP^{1/2}$: the mean eigenvalue of $M$ weighted by the
  gradient's energy $y_i^2$ per mode, the scale of the rates $c\lambda$.
- *Jacobian-only change* $J\to sJ$: $b/a$, the aligned part $A=a/\|\nabla_fL\|$ and $\|\Delta f\|$ all scale by
  $s^{1+d}$, so under Theorem S's premise any of them gives $\kappa_g/\kappa_h$.
- *Off it* (approximation): keep the Gauss-Newton term only (the dropped term has either sign; its size at init is
  unproven) and take $\Delta f$ isotropic over the classes and independent of $p$. With the cross-entropy Hessian
  $(\mathrm{diag}\,p-pp^\top)/K$ per use, $b=(1-\mathbb E|p|^2)\|\Delta f\|^2/(KV)$, so
  $b/a=\frac{1-\mathbb E|p|^2}{KV\|\nabla_fL\|}\cdot\frac{A}{\cos^2}$ with $\cos=A/\|\Delta f\|$, both factors at the
  same (init) logits; $1-\mathbb E|p|^2=1-1/V$ at vanishing logits. A step with a component orthogonal to
  $-\nabla_fL$ has a larger $b$ at the same $a$: ratios of aligned steps or of $\|\Delta f\|$ are $\kappa_g/\kappa_h$
  only at equal cosines and loss factors.
- *What the engine gives.* $A$ is exact to first order; $\|\Delta f\|$ comes from the rms closure, which omits use
  correlations, so within the model above $\kappa=$ curvature / gain is a lower bound and equal cosines are never
  derived; a group reaching the loss through several paths has them read as independent. `architecture_part` gives
  $\kappa_g/\kappa_h$ only where structure certifies Theorem S's premise: the two models are one function at init up
  to fixed scalar multipliers on tensors exactly zero there (behind a zero-initialised parameter), and each group's
  whole Jacobian to the loss, every path, is one $c$ times its source's (paths through another zero-initialised op
  vanish at init; slots of one symmetric op add), so the ratio is $|c|^{-(1+d)}$ (or 1) in closed form, not the
  kappas' quotient, as exact as the transform's degree $d$ and the engine's $\epsilon$ handling ($\epsilon$ not
  binding). Everywhere else it is undetermined: exact $\|\Delta f\|$ is open (`KAPPA_AT_INIT`). The reported cosine
  can exceed 1 (its rms is a lower bound).

- **Modula** (`docs/papers/modular_norm.md`): the normalised update gives atom $k$ own-norm size $\eta/s_k$ with $s_k$
  from the composition / concatenation rules (`:24,27`), and Proposition `prop:character` *bounds* atom $k$'s
  output-space change by $\eta\,m_k/M$ (`:117`). So a mass vector is a budget of output-space rates and the module
  tree supplies the architecture factor (sensitivities, residual $1/L$): Theorem S's factorisation with the budget as
  the transferred quantity. Turning the bound into the rate $\rho_k=\eta m_k/M$ needs tightness (aligned updates,
  well-normedness at init only, "not enforced throughout training", `:14`): an extra (Q) assumption, not the paper's
  claim. Masses are tuned per task and architecture ($m\sim5$ GPT, $0.5$ ResMLP, $20$ ResNet; TinyStories →
  OpenWebText "reasonably well", less from Shakespeare, `:146,151`), consistent with budgets being data statistics;
  batch and duration are not scaled (`:11`), so exposure is outside it.
- **Role-matched masses in (Q).** Under tightness, matching budgets is exact iff the change on role $h$ is a pure
  Jacobian rescale (Theorem S with $e_h=\rho_h=1$); exposure needs the budget rescaled by $e_h^{1/(\alpha+1)}$. A new
  atom with mass $m_\gamma$ dilutes every share to $m_k/(M+m_\gamma)$: in C2 wrong on both modes (mode 1 over-,
  mode 2 under-stepped). Conserving the shared mode's rate needs the new atom's mass taken from the compound it
  shares an output with (`tare`, `:32`) *and* the identification of that mode: additive sharing makes the inner split
  flat; a multiplicative gate makes it a data statistic.
- **Spectral condition / Scion** (`docs/papers/spectral.md:60,113`; `docs/papers/scion.md:37,154`): an analogy
  only. Scion's $\rho_\ell$ are feasible-set radii beside a global step, and its lemma is a width-only maximal-update
  statement; no derivation here maps $(\rho_\ell,\gamma)$ to Theorem S's constants.
- **FLeRM** (`docs/research/function_space_lr.md:63,92,98,84`): records each layer's realised output step
  $\|\Delta_\ell f\|$ and enforces the base values, $\eta^\ell\leftarrow\eta_0\|\Delta_\ell f\|^{\rm base}/\|\Delta_\ell f\|$
  (Eq. 19), set once after warm-up; gauge-invariant. Its $\|\Delta f\|$ stands for $\kappa_h$ only at equal cosines
  (above). At a checkpoint $\kappa_h=b/a$ exactly, from the loss along the optimizer's unit-constant update direction
  $u_h$ at the state $\theta$ on a fixed probe batch (losses in float64):
  $a(\varepsilon)=(L(\theta-\varepsilon u_h)-L(\theta+\varepsilon u_h))/2\varepsilon$,
  $b(\varepsilon)=(L(\theta+\varepsilon u_h)-2L(\theta)+L(\theta-\varepsilon u_h))/\varepsilon^2$,
  $D(\varepsilon)=b(\varepsilon)/a(\varepsilon)$. $\varepsilon_0=10^{-3}\|\theta_h\|/\|u_h\|$ (the step moves the
  group by $10^{-3}$ of its norm); for $i=0,\dots,6$ with $\varepsilon_i=\varepsilon_0/2^i$, accept at the first $i$
  with $|D(\varepsilon_{i+1})/D(\varepsilon_i)-1|\le0.05$ and return $(4D(\varepsilon_{i+1})-D(\varepsilon_i))/3$
  (central differences: removes the $\varepsilon^2$ error term). $\kappa_h$ is *undefined* for the group when no
  $i\le6$ is accepted, when $\|\theta_h\|$ or $\|u_h\|$ is zero or non-finite (zero-init or zero-step groups), or when
  any evaluated $a(\varepsilon_i)$ or $b(\varepsilon_i)$ is non-positive or non-finite; so every group's status is
  deterministic. Not a finite lr-1 step. Assumptions: the quadratic model at the measured state (Adam's $\epsilon$
  negligible), corresponding checkpoints generated separately on each model by one matching
  protocol (same data order, warm-up steps, schedule, $\beta$ and step index), and the state held fixed (no
  re-matching). It does not close the information gap for new components: it records the realised step, not the
  residual-weighted spectrum (uniform masses "still transfer but lose some loss", `:98`), and a zero-initialised
  component has no step to match (`:84`).

## 3. The impossibility direction; the measurement question

**Theorem I (exact in (Q)).** Let $S_A$ be the span of A's output-space Jacobian directions and let B have two
unmatched blocks $u_1,u_2$, orthogonal to $S_A$ and to each other, each power-law with the same $\alpha$, noise
$b>0$, horizon $T$ in the regime of Theorem 3 of `cross_arch_constants.md` and the same constant-to-output-rate
factor $\kappa$, with residual masses $(M_1,M_2)$, $M_1\ne M_2$. Compare the two data laws that swap $(M_1,M_2)$
and keep everything in $S_A$ and the noise. A's loss differs by the constant $(M_1+M_2)$-term only, so A's entire
risk surface $R_A(\cdot)$ (argmin, sweep curvature, horizon exponents) is the same under both laws; B's
base-constant optima are $c^*_{u_i}\propto M_i^{1/(\alpha+1)}$, unique and distinct, with
$|\log(c^*_{u_1}/c^*_{u_2})|=|\delta|$, $\delta:=\log(M_1/M_2)/(\alpha+1)$. For any constant $c_{u_1}$ chosen
from A's tuning, the triangle inequality gives $|\log(c_{u_1}/c^*_{u_1})|\ge|\delta|/2$ under one of the two laws,
so by Theorem 3 its regret on that block is at least
$\min_i r_{u_i}(c^*_{u_i})\cdot[\min(\varphi_\alpha(|\delta|/2),\varphi_\alpha(-|\delta|/2))-1]>0$ ($\varphi_\alpha$
increases away from 0 on both sides). Components that fit structure outside A's function class need information
from B or from the data.

**Candidate measurement (refuted in its gradient-spectral form).** In (Q) the initial gradient $g_0=He$ has spectral
measure $\omega(d\lambda)=2\lambda\,\mu(d\lambda)$, so $k$ Lanczos steps from $g_0$ (Hessian-vector products, no
sweep) give a Gauss quadrature of $\omega$, and with minibatch gradients $\tilde g_j=g_0+\xi_j$, $\xi\sim(0,\Sigma/B)$,
the exact two-sample difference $\mathbb E[(v\cdot\tilde g_1)^2]-\tfrac12\mathbb E[(v\cdot(\tilde g_1-\tilde g_2))^2]
=(v\cdot g_0)^2$ is unbiased per eigendirection (its quadrature is not: nodes depend on the vector). Checked
(`spectral_probe`, the configuration the test pins: $d=300$, four decades of curvature, $\alpha=\tfrac12$, the
risk's noiseless term at the same $cT$ as the exact risk, isotropic noise of spectral mass one tenth of $g_0$'s, 64
draws, seed 0): 40 nodes from the exact $g_0$ give $-51.2\%$ (20 nodes $-99.0\%$); the single-probe estimate is off
by $1011\times$ and the difference estimator by $-36.7\times$ with a standard deviation $230\times$ the target. Cause: the horizon-relevant window $\lambda\lesssim1/(cT)$ carries
weight $2\lambda\mu$ in $\omega$, so the gradient's spectral measure under-weights it by $\lambda$ and any noise there
dominates. The measurement that closes the gap is open; what the result excludes is a few-HVP initial-gradient probe.
(A displacement-based statistic after a short run would weight $\mu$ directly but is a training measurement.)

## 4. Toy validation (numbers pinned in the test)

- **Exposure, exact risk:** $\hat\alpha$ from the dense optimum at $T$ and $2T$: 0.483 / 0.994 / 2.042 for
  $\alpha=\tfrac12,1,2$; the converted expert constant leaves 0.50% / 0.37% ($\alpha=\tfrac12$) and 0.084% /
  0.068% ($\alpha=2$) of the zero-shot regret at $k/N=\tfrac18,\tfrac1{32}$, i.e. the rate grid's resolution.
- **Exposure, Adam toy** (group 2 sees $f_2B$ samples, realised exposure $\mathrm{round}(f_2B)/B$): the two-horizon
  $\hat\alpha\approx27$ ($p=0.96$; unstable as $p\to1$); the conversion $c_Af_2^{1/(\hat\alpha+1)-1/2}$ gives 0.135
  (own optimum 0.102) at $f_2=\tfrac14$ and 0.186 (0.127) at $\tfrac18$, leaving 27% and 15% of the zero-shot
  regret. The optimum ratios 1.44, 1.80 follow $f_2^{-0.27}$, not the $f_2^{-0.46}$ the duration exponent implies:
  (Q)'s single $\alpha$ for duration and exposure is not exact for this Adam toy.
- **Multiplicative gate, Adam toy:** the additive sum rule $c_1=c_A-c_g$ ($0.8$ output units per unit constant for
  both) fails: at $c_g=0.03$ it gives $c_1=0.041$ (own optimum 0.0062), loss 0.0137 vs 0.0083, 66% of the zero-shot
  regret left; at $c_g=0.1$ and $0.3$ it clips to $10^{-4}$ and the near-frozen matrix leaves the gate nothing to
  scale (losses 0.644 and 0.243 against optima 0.0082 and 0.0081). The gated optimum follows
  $c_1^*c_g\approx2.0\cdot10^{-4}$ over a decade ($1.86,2.05,2.04\cdot10^{-4}$), an empirical law of this toy with no
  derivation. Multiplicative gates are in the residual set.

## 5. Llama → V4.1 conversion rule: what the engine has

| Quantity | Available today | Missing |
|---|---|---|
| Role matching $\pi$ | `cross_arch.architecture_part` matches structural roles and factor chains under `FACTORISED_RATE_SPLIT`; see the [module docstring](../../tensor_engine/cross_arch.py). | deep models with non-identical layers lose per-layer matching: layers alike by structure pair only when each side's layers are equivalent in everything, first steps included, which depth breaks (even between identical models); unreachable today: a gated MLP vs an ungated one and an attention block that gains an output gate (the structure feeding the output map differs, `mul[0]` vs the activation or `attend[0]`, is in every path's destination: no group of the block has a candidate); heads vs experts are told apart only by axis name, so only where both models scale the axis; a latent read by several maps (V4.1's shared KV latent for Llama's K and V) is no factorisation: left unmatched, not split; a symmetric product cannot tell value from gate, so an embedded path through one may match a gate (reported as a difference; arm (d) puts every gated group in $U$, unconverted) |
| Exposure $e_h$ | `Rule.exposure` (Mono + exact constant), from the routed support used by the clocks; the ratio $e_h/e_g$ per match | — |
| Jacobian factor $s_h$ or $\kappa_h$ | κ = b / a per group at init (an approximation, section 2) and its cosine (a diagnostic); the ratio $\kappa_g/\kappa_h$ only where structure certifies a Jacobian-only rescale, else undetermined with why; undetermined with the refusal where the first-step rules refuse | the ratio off a Jacobian-only rescale (exact $\|\Delta f\|$); κ at a trained checkpoint (section 2) |
| Shared-mode taring | `roles.shares(h)`: the groups writing an output mode additively (a stream is one mode; gates excluded) | the split needs measurement |
| Common factor | executed-Sinkhorn $q$ bounds | one scalar, or measurement |
| Residual set (router, `hc.fn`, gate / base vectors, collapse, indexer, compressor, multiplicative splits) | trainable multiplicative factor-group identities | constants: measurement (open, section 3) or 1-D sweeps |

The architecture inventory (which init scalars sit on which output path) belongs in the JUPITER configuration, checked
against the actual model.

## 6. JUPITER arm (d): recipe and pre-registered prediction

Recipe. From arm (a)'s Llama sweep: (1) $c^*_{A,g}$ per matched role; (2) $\hat\alpha$ from the Llama two-horizon
sweep (one global value if per-role is noisy; report the schedule). On both models: (3) $\kappa_g$, $\kappa_h$ as
section 2's checkpoint κ (the halving protocol, corresponding checkpoints by one matching protocol,
no sweep); a matched group whose $\kappa$ is undefined stays at its zero-shot constant and joins the unconverted
set $U$ below. Then (4) $c_{B,h}=c^*_{A,g}(\kappa_g/\kappa_h)\,e_h^{1/(\hat\alpha+1)}$
for matched groups ($e_h=k/N$ for routed experts; Theorem S's second form, the $\sqrt{B_g}$ inside $\kappa$); (5)
unmatched groups at the gauge default (d0) and, as (d1), one global scalar re-tuned; (6) gates at the default, no
taring (section 4).

Prediction, computable from arms (a) and (b) before arm (d) runs. Arm (a)'s per-group 1-D sweeps give the
replacement regrets $\mathrm{reg}_h(b)=R(c_b\text{ on }h,\ c^*\text{ elsewhere})-R(c^*)$ and the interaction
residual $I_b=(b-a)-\sum_h\mathrm{reg}_h(b)$. Premise: the additive risk of (Q) across all groups, under which
every interaction residual is zero; $I_b$ checks it. Prediction under the premise and Theorem S's factorisation on
the matched roles with one $\hat\alpha$: let $U$ be the set of unconverted groups, the union of the unmatched
groups, the gated groups and the matched groups whose $\kappa$ is undefined, each group counted once; then
$S:=\sum_{h\in U}\mathrm{reg}_h(b)$ equals the observable $D:=d_0-a$ (the conversion removes exactly the matched non-gated
replacement regrets). Rule, fixed now, three seeds per arm, SE the pooled standard error of $D-S$ from the seed
scatter: (i) premise check: if $|I_b|>2\,\mathrm{SE}_b$ (its own pooled SE) the premise fails and the test is
*void*; (ii) otherwise *pass* if $|D-S|\le2\,\mathrm{SE}$, *fail* if $|D-S|>2\,\mathrm{SE}$. Secondary, exhaustive,
with $H:=\tfrac12(b-a)$ and $\mathrm{SE}_H$ the pooled SE of $D-H$: *substantial* if $D-H<-2\,\mathrm{SE}_H$,
*inconclusive* if $|D-H|\le2\,\mathrm{SE}_H$, *insufficient* if $D-H>2\,\mathrm{SE}_H$; the prediction is
*substantial* when the matched non-gated replacement regrets exceed $H$. Signatures: a matched group whose converted constant is off by more than the $\hat\alpha$ error indicates a
spectral-shape change; a routed-vs-shared expert ratio off from $e_h^{1/(\hat\alpha+1)-1/2}$ indicates the
single-$\alpha$ link failing as in the Adam toy.

Open: the measurement for new components, the multiplicative-gate split, and the engine outputs in the table.
