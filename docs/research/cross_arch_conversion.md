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
- *At init (definition).* $L_h(c)$: mean cross-entropy on a probe batch ($B$ sequences × $P$ positions of the data
  law) after group $h$ alone takes its first step $c\,u_h$ from init; $a_h=-L_h'(0)$, $b_h=L_h''(0)$,
  $\kappa_h:=\mathbb Eb_h/\mathbb Ea_h$ (not $\mathbb E[b/a]$): $c^*=\mathbb Ea/\mathbb Eb$ exactly in the quadratic
  model of $\mathbb EL_h$. $u_h$ is free of $c$: SGD $-\eta_hG$; Adam's first step $-\eta_h\psi(G)$ entrywise,
  $\psi(g)=g/(|g|+\epsilon)$ (sign at $\epsilon\to0$); Muon the executed Newton–Schulz polynomial of $G$. With
  $\dot f=Ju_h$, $\ddot f=\partial^2f[u_h,u_h]$: $a_h=\langle-\nabla_f\ell,\dot f\rangle$,
  $b_h=\dot f^\top H_f\dot f+\langle\nabla_f\ell,\ddot f\rangle$, $H_f=\oplus(\mathrm{diag}\,p-pp^\top)/BP$ over uses.
- *The limit is a Tensor Program.* In forward mode a MatMul $y=Wx$ gives $\dot y=W\dot x+\Delta Wx$,
  $\ddot y=W\ddot x+2\Delta W\dot x$ ($\Delta W$ the step if $W\in h$, else 0), $\Delta Wx$ already a program term
  (finite rank for SGD / Muon; TP IVb's OuterNonlin $n^{-1}\sum_j\psi(G_{ij})x_j$ for Adam, `docs/papers/tp4b.md:109-110`);
  a Nonlin $y=\phi(x)$ gives $\dot y=\partial\phi\,\dot x$, $\ddot y=\partial^2\phi[\dot x,\dot x]+\partial\phi\,\ddot x$;
  Avg is linear. So $(y,\dot y,\ddot y)$ is one NE⊗OR⊤ program in $\phi,\partial\phi,\partial^2\phi$ with scalars
  $a_h,b_h$, and its Master Theorem (`tp4b.md:299`) gives deterministic a.s. limits at fixed $B,P$, depth, vocab when
  all of them are pseudo-Lipschitz (Setup 2.6.3, `tp4b.md:113`; TP IVb's any-architecture premise stops at
  $\partial\phi$, `:143`; $b$ needs $\partial^2\phi$). Limit and $d/dc$ commute, so central differences of
  $\mathring L_h(c)$ converge to $\mathring a,\mathring b$, when $\partial_c,\partial^2_c$ of each OuterNonlin integrand
  are dominated by a polynomially bounded function on $|c|\le h$ (differentiation under its $\mathbb E$, `:118`).
  $\mathbb Ea_n\to\mathring a$ at finite width ($L^p$) is proved under Setup 2.6.4, which Gaussian entries satisfy,
  for $C^\infty$ nonlinearities with polynomially bounded derivatives (`:114,299`; `nongaussian_tp.md:23-27`; TP III
  only for bounded or linearly bounded tests, `tp3.md:125-126`); elsewhere (Adam's $|g|$, clamps) it is a stated
  uniform integrability. In the limit $\mathbb E$ over init is the particle average (heads are particles of a
  variable-dimension program, `tp3.md:182`); $\mathbb E$ over batches and kept fluctuations remains. A clamp, kink or
  sign is Lipschitz but its $\partial\phi$ is not: its kink set must be null under a nondegenerate limit law (proved
  without scalars only, `tp2.md:130`, `tp3.md:99`; false at a degenerate limit, `tp3.md:183`), stated; the tangent's
  a.e. derivative misses the kink's surface term, which differences see (a kink hit with probability $O(h)$ adds
  variance $O(1/h)$ despite common random numbers).
- *Per primitive (dense Llama, GDN, KDA).* **Holds:** embedding (selected initial rows, fixed vocab), residual
  stream, RoPE, short convolution (bilinear), SiLU / sigmoid / SwiGLU, the delta scan per head (a polynomial in
  $q,k,v,\beta,\alpha$ over $P$ steps on a fixed $d_k\times d_v$ state), causal softmax attention with $H\propto n$ at
  fixed $d_{\rm head}$ (a smooth bounded-derivative map of the head particle; the physics-level $\mathcal H\to\infty$
  result is SGD only, `multihead_limits.md:9,12,110-112`), RMSNorm over a growing dim with $\mathring m>0$
  ($x/\sqrt{m+\epsilon}$ parameter-controlled there for any $\epsilon\ge0$, `tp3.md:64-66,180`), SGD, Muon's quintic
  (after division by $\|G\|_F>0$). **Holds, stated:** Adam with $\epsilon>0$ (covered, `tp4b.md:142`), sign
  ($\{G_{ij}=0\}$ null; expected, unproved, `:152`); the exact polar factor (a full-rank limit Gram); `bounded_decay`
  $\min(e^{-5\sigma(x)},1-2^{-24})$ (kink at $x\approx-18.2$, the init law's tail); `F.normalize` over a fixed $d_k$
  ($\max(|x|,10^{-12})$; silu(conv($Wx$)) has a bounded density near 0 in $\mathbb R^{d_k}$, so it binds with
  probability $O(10^{-12d_k})$ and $k=d_k$ below); the μP head: $f_0\to0$ (`tp4b.md:154`), so the limit sits at
  uniform $p$, and the readout's GP fluctuation $r^{-1/2}G$ (`tp1.md:88`), odd in the readout's sign, moves
  $\mathbb Ea,\mathbb Eb$ by $O(r^{-1})$ once averaged (never one draw); at $a+b=\tfrac12$ $a,b$ are expectations over
  the GP $f_0$. **Refuse:** a normaliser over a growing dim whose input is exactly zero at init ($\mathring m=0$, e.g.
  RMSNorm after a zero-initialised projection; not parameter-controlled at 0, `tp3.md:183`): there
  $N(c\Delta)=c\Delta/\sqrt{c^2m_\Delta+\epsilon}$ is deterministic in the limit, $a\sim\epsilon^{-1/2}$,
  $b\sim\epsilon^{-1}$, genuinely $\epsilon$-dominated.
- *A normaliser over a fixed axis.* $N(o)=o/\sqrt{|o|^2/d+\epsilon}$ ($\epsilon$ the executed one: $10^{-6}$, or the
  dtype's machine $\epsilon$ when unset): $|\partial^jN|\lesssim(|o|^2/d+\epsilon)^{-j/2}$. Let $k$ be its input's
  vanishing order at init, $P(|o|\le\rho)\asymp\rho^k$, for a group whose tangent $\dot o$ is not $O(|o|)$ as $o\to0$.
  Per sample, $b$ reads $\partial N$ twice (through the head sum's MatMul, the Hat variance $\langle x|x\rangle$,
  `tp4b.md:119`, and through $\partial^2N$): $\mathbb E|b|$ is $\epsilon$-free iff $k>2$, $\mathrm{Var}\,b$ iff $k>4$.
  $\mathbb Eb$ itself is finite and $\epsilon$-free for every $k$ when $o$'s law has a $C^2$ density along $\dot o$:
  $\mathbb EL_h(c)=\int p(s)F(s+c\dot s)\,ds$ smooths a bounded $F$, so $\mathbb Eb=\dot s^2\int p''F\,ds$; the
  Gauss–Newton and $\ddot f$ parts carry opposite $\epsilon^{-1/2}$ pieces that cancel. The delta mixer's output norm
  over $d_v$: $o_t=\sum_{s\le t}\beta_s(q_t\cdot\Phi(t,s)k_s)v_s$, $k_t=t+1$ for $t+1<\min(d_k,d_v)$;
  $o_0=s\,v_0$ ($s=\beta_0q_0\cdot k_0$, $m=|v_0|^2/d_v$) moves along $v_0$, inside its support, and its GN and
  $\ddot f$ parts are each $\propto\pm(m\epsilon)^{-1/2}$ (quadrature at $\epsilon=10^{-2,-4,-6}$: GN
  3.89 / 38.9 / 389.1, $\ddot f$ −4.07 / −39.13 / −389.30, $\mathbb Eb$ −0.183 / −0.224 / −0.228): per-sample $|b|$ is
  $\epsilon^{-1/2}$, $\mathbb Eb^2\sim\epsilon^{-3/2}$, an estimator problem, not $\epsilon$-domination. Moving $v$
  alone is $O(|o|)$. $\mathbb Eb$ truly diverges only when $\dot o$ is transverse to the support of $o$'s law at 0
  (e.g. $o=s\,v$ plus a zero-initialised branch adding $c\,u$, $u\perp v$): $\sim\epsilon^{-1/2}$.
- *Estimator and refusals (κ undetermined, with the reason).* Per-sample tangents (or differences at
  $h\lesssim\sqrt\epsilon/|\dot s|$) have variance $\sim\epsilon^{-3/2}/H$ at $k=1$. Central differences of the
  replica-averaged loss with common random numbers at $h\gg\sqrt\epsilon/|\dot s|$ do not: per-sample $L$ is bounded,
  $\mathbb EL$ is smooth (as smooth as $p$), the bias is $O(h^2)$ and the variance $\sim h^{k-4}$ (a sample within $h$ of the zero set,
  probability $h^k$, adds $O(h^{-2})$), but the $O(h^2)$ constant reads $p''$ near the zero set, which the graph
  does not give, so no step factor $F$ with $h/2\ge F\sqrt\epsilon/|\dot s|$ is derived and that regime is not used.
  What the code checks instead is per-sample analyticity: along $o_0+cu$ a row's $s(c)+\epsilon$ ($s$ its statistic:
  centred or plain mean square, l2 sum) is a quadratic in $c$ with complex zeros at $|c|=\sqrt{(s(o_0)+\epsilon)/s(u)}$,
  so the normalisation is analytic on the stencil iff the distance ratio $\rho=|c|/R=\sqrt{s(o(c)-o_0)/(s(o_0)+\epsilon)}<1$
  at $c=\pm h,\pm h/2$ for every row (a clamp: $\rho=|o(c)-o_0|/(|o_0|-\epsilon)$; $o(c)-o_0$ the realised change:
  the radius is exact for an input affine in $c$, to first order otherwise). A kink on entries the limit does not
  average (no growing axis, or constant along it at the order deciding $\rho$) has its singularity on the real line:
  $\rho=|\Delta g|/|g_0|$, $g$ the input minus the kink (`LimitModel.crossing_reach`, from the activation's
  breakpoints); an entry exactly on a kink at init that the step moves is $\rho=\infty$, on growing axes too (an atom,
  which averaging does not smooth). A top-k selection the step moves reads a stepped weight's untracked noise and is
  refused (`select.UNTRACKED`). Not checked: averaged
  kink coordinates read at the logits' $r^0$ order by a zero-mean contraction (a standard-parameterisation readout) make
  each replica's $L$ only $C^1$, $b$'s variance $\sim1/h$; μP readouts put that term at $r^{-1/2}$. Refuse: R1/R2, a step moving the input of a normaliser whose statistic is zero (exactly zero
  input, or a cancellation such as LayerNorm of equal entries) or $\epsilon$-dominated at init (at the base shape;
  of order above $r^0$ every group refuses, the limit dropping the $\epsilon$ that sets the base value; a zero or
  cancelled statistic, at most $10^{-24}$ of its input's mean square, refuses only a step moving its degenerate
  rows), movement read as $\rho>0$ on those rows once each entry of the change the
  statistic squares is zeroed within $10^{-12}$ of its row's largest $|o_0|$ (`tp.MOVED_TOL`, float64 rounding
  with margin; a smaller genuine change is read as rounding; a kink's change within it of the largest
  gap likewise)
  (`LimitModel.degenerate_at_init`, recorded by the normaliser's own limit rule); R3, a row on a singularity at init
  ($\rho=\infty$ at every $h$: an entry on a kink the limit does not average, `LimitModel.smooth_reach`); a finite
  $\rho>\sqrt{3/11}$ at the piloted $h$ is not refused: $\rho$ is linear in $c$, so that replica halves its $h$ until
  under it (down to $\sqrt{\epsilon_{64}/10^{-12}}$ of the piloted $h$, below which second differences are rounding: refused;
  each replica's extrapolation and step bound are in its own $h$); a fixed-axis
  normaliser whose $\epsilon$ vanishes in the limit and whose input vanishes with order $k\le4$ refuses the gradient
  through it (below); R4, $\kappa$ within its error bound of 0, or $\bar a,\bar b\le0$
  at $h$ or $h/2$;
  R5, a step not moving the logits at leading order. The transverse case with a nonzero, non-degenerate input is not
  detected beyond R3.
- *Error.* $R$ replicas (fresh particles, $V$ each, and batches; common random numbers across $c$, across $V$, $2V$, and across models: each random source draws from its own stream keyed by its name at the replica's seed, `LimitModel.stream`). The held-out loss integrates its target exactly (`validate.expected_loss`; the data law draws targets independently of the inputs). Replicas are adjusted by controls of mean exactly 0 under the data law (the step batch's target skew, the two batches' token overlap and dispersions), each replica's coefficients fitted on the others (leave one out, so the adjusted mean stays unbiased); every estimate is a smooth function of the adjusted means, its influence and $O(1/R)$ bias from the delta method (`tp.kappa._delta`).
  Per stencil $\kappa_h=\bar b_h/\bar a_h$ with its delta-method influence $\psi_h$; reported at $2V$,
  $\kappa=(4\kappa_{h/2}-\kappa_h)/3$, $\psi=(4\psi_{h/2}-\psi_h)/3$ (`FirstStep.a`, `b`: the extrapolated means).
  Its SE bounds only the replica scatter at fixed $V$. The bound is the sum of: $t_{R-1}$-quantile SE
  at two-sided $0.27\%$ per term (the ratio's coverage approximate, by the delta method), the $2V$ value's particle
  bias from $V/2,V,2V$ on the same replicas: with $d_0,d_1$ the two changes, $c_1/V+c_2/V^2$ solved gives
  $d_1-(d_0-2d_1)/3$, plus $|d_0-2d_1|/6$ for the next order (at most the $c_2$ term at $2V$, stated:
  `KAPPA_PARTICLE_BIAS`), each with its paired $t$-quantile SE. The readout is integrated in its width limit (P115:
  reduced class space, $b$ from two particle halves), so no readout Gram is a particle average and no $K/N$ bias
  arises; the ratio's $O(1/R)$ delta-method bias $|(4\beta_{h/2}-\beta_h)/3|$,
  $\beta_h=(\kappa_h\widehat{\mathrm{Var}}\,a-\widehat{\mathrm{Cov}}(a,b))/(\bar a^2R)$ estimated from the replicas
  (its own noise uncovered), and
  for $\bar a$ and $\bar b$ each the replicas' mean $|T_r|$, $T_r=\tfrac13(x_r(h/2)-x_r(h))$ the $h^2$ term a
  replica's extrapolation removed at its own $h$, with its $t$-quantile SE, times
  $3/(3-4q)$, $q=\rho^2/(1-\rho^2)$ with $\rho$ the stencil's largest: if $|k_jh^{2j}|\le\rho^{2j-2}|k_1h^2|$ in
  each replica's $x_h=x+\sum_jk_jh^{2j}$ (no singularity nearer than the recorded ones: `KAPPA_STEP_EXPANSION`),
  $|T|\ge|k_1h^2|(\tfrac14-\tfrac q3)$
  and Richardson leaves at most $|k_1h^2|\,q/3$; every stencil keeps $\rho^2\le3/11$ (the remainder at most $|T|$, the
  factor at most 2). No Chebyshev step: coverage is per term,
  not joint. Not bounded: what no replica sampled. The limit's $r^{-1/2}$ gap to finite width is not an MC error.
  The paired ratio $\kappa_g/\kappa_h$ replaces its $t$-term and delta-method bias by a finite-sample interval at $2V$
  (`tp.kappa.fieller`): Fieller on kernels $B_{g,r}A_{h,s}-\rho B_{h,r}A_{g,s}$ of disjoint replica pairs, valid under
  kernel kurtosis $\le9$ (`KAPPA_SAMPLING_KURTOSIS`), finite only from $R=288$; its particle and step terms stay as above.
  The readout's rows outside the step residuals' span add $b_\perp=\frac{K-1-D}{2K}v\,\partial_c^2\|z\|^2$ ($z$ the
  readout's input, $v$ its entry variance, $D$ the step's distinct targets) at the model's own $n$, $K$ and init
  ($v$ from the model's base stds), to first order in the init logits' variance $v\|z\|^2$ (the remainder, of that
  relative order, is in no bound): exactly 0, to every order, behind an ε-free norm of uniform fixed gain; otherwise read from the
  stencil's second difference of $\|z\|^2$, extrapolated and bounded with $b$ (exact for $z$ affine in $c$:
  $(K-1-D)vn\eta^2/K$ for that norm's gain under sign, where it dominates κ at $K\gtrsim n$) (`KAPPA_LIMIT_READOUT`,
  `_perp`).
- *Theorem S's premise.* $\kappa_g/\kappa_h$ at init gives $c^*_{B,h}/c^*_{A,g}$ (with $e_h,\rho_h$) only under (Q)'s
  additive block risk (Proposition 1), a matched pair whose risks differ by a rate rescale alone (same $\mu,\nu$
  shapes, $\alpha$, $b$, $T$), and that rescale persisting: each group keeps its init alignment and preconditioner
  ratios, $\kappa_h(t)/\kappa_g(t)$ constant. Not claimed: $c^*=1/\kappa$ (one step is not $T$), $\alpha$, $\rho_h$,
  unmatched roles. Persistence is a premise, not derived (μP features move $\Theta(1)$, possibly unequally).
- *Against closures.* $b$ is a quadratic functional of the tangent over the joint law (cross-use correlations, the
  $\ddot f$ term, $\mathbb E[1/m]$ beside factors sharing $m$'s draw). The rms closure composes per-op second moments
  (GN only, uses independent: a lower bound); the delta rule's region draw (`cl-134b-delta-redesign`) reads each op's
  inputs as draws at their stated laws, independent of the factors around them ($\mathbb E[1/m]$ read apart from its
  factors was off by up to $\sim10^4$, findings 2026-11-12). Neither carries the GN / $\ddot f$ cancellation above.
  The tangent program's limit is exact at fixed $B,P$, depth, up to the MC errors; closures stay right for exponents.
- *What the engine gives.* `architecture_part` reads κ from the TP limit (`tensor_engine/tp/kappa.py`). $L_h$ is the
  held-out loss: the step from one probe batch, the loss on an independent one, run as one joint forward (the step
  weighs the held-out rows 0). The target is the population risk along the step; the held-out loss estimates it
  without bias, while the in-sample loss adds a finite-batch self-fit term (the batch fitting its own labels). A μP
  init under uniform targets has held-out $\mathbb Ea\to0$, so κ needs a declared `DataLaw` with skewed targets. The
  bound and refusals are the two bullets above. A fixed-axis normaliser reads its input's vanishing order $k$, derived
  along the producers over the queried entries (`Primitive.vanishing_order`, `norm.Orders`: a Gaussian matrix's image
  $\min(n,k_{\rm fan\,in})$, the delta rule's output $k_t\ge\min(t+1,d_k,d_v)$ at position $t$,
  `DELTA_RULE_ROWS`); at width order 0 the limit keeps the executed $\epsilon$, every moment is finite, and an order
  $k\le4$ is read under `FIXED_EPS_PARTICLES` (P151 option B: stated of a group whose step moves the normaliser's
  input, its particle error screened by `kappa._doubling`). Where $\epsilon$ vanishes in the limit (a width order above
  0), at $k\le4$ ($\le8$ under a step linear in the gradient, whose $b$ reads that gradient twice) or underived, the
  gradient pulled back through it is refused (`Tape.refuse_gradient`: its gradient reads
  $\mathbb E\|o\|^{-2}$, $\epsilon$-dominated and unsampled) except along its producer's inputs radial on the
  degenerate positions (`Primitive.radial_inputs`: a change moving $o$ by $O(|o|)$, so $J(o)$ times it is bounded;
  the gradient through the others is refused), and so is every group whose step reads a refused gradient:
  refusals are tracked per dependency (`Node.refused`), and a group is refused where its stepped logits read one. For the delta rule
  $o_t=V_tw$, $w_s=\beta_sq_t\cdot P(t,s)k_s$: on positions $t+1\le4<\min(d_k,d_v)$ $V_t$ is injective, so $v$ and
  a per-head decay are radial; an erasing $\beta$ and a per-channel decay only at position 0; $q$, $k$ never.
  Upstream of $q$, $k$, and every group of the block when it repeats, is refused there: the stream's gradient
  through $W_q^\top$ reads $\mathbb E\|J^\top g\|^2\sim\epsilon^{-1/2}$ at $k=1$. A sampled row below $\epsilon$ whose
  law (median over the particles) is not is a tail draw, not refused. Validated on token embedding → delta rule →
  norm → readout: $W_v$'s limit κ 13.1 ± 5.9 against executed 11.8 ± 0.9 / 12.1 ± 0.6 (width 1 / 4), unmoved by the
  norm's $\epsilon$ from $10^{-12}$ to $10^{-3}$; $W_q$'s executed κ 1250 ± 1180 at $10^{-12}$, 13 ± 52 at
  $10^{-3}$ (refused). The rest keep κ. Ratios are paired over the shared replicas (`tp.kappa.ratio`) and bounded as κ
  is, on $R$ itself: its se, its own $|R_V-R_{2V}|$ with paired se, its $O(1/R)$ bias, the $h^2$ term of $R_h$ with
  its remainder; a side whose κ its own particle bias refuses (`Unbounded`, its estimate kept) still pairs when its
  Monte Carlo and step terms alone bound it away from 0 (else $R$'s delta method fails and $R_h$ gains a pole); `tp.kappa.executed` runs the
  estimator on the executed model (`experiments/demos/kappa_check.py`).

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
| Jacobian factor $s_h$ or $\kappa_h$ | κ = b / a per group at init (an approximation, section 2); the ratio $\kappa_g/\kappa_h$ only where structure certifies a Jacobian-only rescale, else undetermined with why; undetermined with the refusal where the first-step rules refuse | the ratio off a Jacobian-only rescale (exact $\|\Delta f\|$); κ at a trained checkpoint (section 2) |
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
