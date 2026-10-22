# Cross-architecture transfer of the per-group base constants (internal analysis, 2026-10-22)

Question: constants tuned on a Llama-style transformer (pre-RMSNorm, SwiGLU, RoPE, GQA), same data, moved to the
DeepSeek-V4.1 replica (`experiments/models/deepseek.py`: mHC streams with Sinkhorn mixing and sigmoid read / write
gates, sqrt-softplus router over routed plus shared experts, latent attention with one shared KV head). The engine
fixes every exponent; are the O(1) constants architecture constants? Model class as in `per_group_constants.md`: the
fixed-preconditioner additive-noise quadratic (Q) with the exact risk
$r(c)=\int(1-c\lambda)^{2T}d\mu+\frac{c}{B}\int\frac{1-(1-c\lambda)^{2T}}{2-c\lambda}d\nu$, plus a bilinear Adam toy.
Proofs in (Q) are complete; the toy and the Adam statements are numerically checked (CPU, 3 seeds; script not kept).

## 1. Statement

Fixed data law, horizon $T$, batch $B$. Architecture $X$ has trainable groups $G_X$ and, after the engine's exponents,
a base-constant vector $c\in\mathbb R_{>0}^{G_X}$ (lr constants; the $\epsilon$ / decay constants are the same story
with their own functionals). $R_X(c)$ is the init-averaged expected terminal loss, $c^*_X=\arg\min R_X$.

**Role matching $\pi$** is a partial injection $G_A\to G_B$ defined from structure only: equal `ParamGeometry`
(fan growth, input norm, lookup-only, vector), equal assigned transform and manifold, equal derived exponents
(`Rule`), and the same stream position (reads a graph input, written to the loss, or inside a residual branch).
For Llama → V4.1 this matches embedding, head and final gain, K / V ↔ the shared KV latent (both fixed fan-out when
the GQA KV heads are held fixed), W_o ↔ `wo_b`, the FFN gate / up / down ↔ the shared expert, and the FFN ↔ each
routed expert up to the exposure $k/N$ of its gradient (`claims.ROUTE_BACKWARD_VALUES`). Unmatched in B: router, `hc.fn`, the six mHC gate / base vectors, the collapse gate, indexer and
compressor; W_q has no single counterpart (a low-rank pair). Transfer maps: zero-shot $Z(c^*_A)_h=c^*_{A,\pi^{-1}h}$
on matched groups and the gauge default $c^0_h=1$ elsewhere; one-scalar $sZ(c^*_A)$. Regrets
$\mathrm{Reg}_0=R_B(Z c^*_A)-R_B(c^*_B)$ and $\mathrm{Reg}_1=\min_sR_B(sZc^*_A)-R_B(c^*_B)$. The strong hypothesis is
$\mathrm{Reg}_0\le$ noise, the weak one $\mathrm{Reg}_1\le$ noise.

## 2. What holds, with conditions

**Proposition 1 (decomposition; exact in (Q)).** With the preconditioned Hessian block-diagonal over groups and the
engine's exponents making each block's rate $c_g\times$ a fixed scale, $R_X(c)=\sum_gr_g(c_g;\mu_g,\nu_g,B_g)$ with
$B_g$ the group's exposure ($B$ dense, $Bk/N$ for a routed expert: `claims.ROUTE_BACKWARD_VALUES`). Hence
$\mathrm{Reg}_0=\sum_{h\ \mathrm{matched}}[r_h(c^*_{\pi^{-1}h})-r_h(c^*_h)]+\sum_{h\ \mathrm{unmatched}}[r_h(1)-r_h(c^*_h)]$,
every term $\ge0$: zero-shot transfer holds iff every matched pair has the same argmin functional
$\Phi_T(\mu,\nu,B_g)$ and every unmatched default is optimal. The engine's graph determines none of $\mu_h$
(the residual-weighted spectrum needs the data's residual per curvature mode); shared data fixes only the exposure
laws (token frequencies for lookup groups, $k/N$ for experts), which enter as clocks, not as spectral shapes.

**Theorem 2 (common scale ⇒ one scalar; exact in (Q)).** If there is one $s>0$ with
$r^B_h(c)=\kappa_hr^A_{\pi^{-1}h}(sc)+\text{const}_h$ for every matched $h$ (same spectral shape, curvature rescaled
by the *same* $s$ in every role, any group-specific vertical scale), then $c^*_h=c^*_{\pi^{-1}h}/s$ and
$\mathrm{Reg}_1=\sum_{\mathrm{unmatched}}[r_h(1/s)-r_h(c^*_h)]$: the scalar repairs the matched groups exactly.
Mechanisms that produce a common $s$: a loss rescale; a change of the stream's coherent block count that multiplies
every branch group's output Jacobian alike (pre-norm sums $L$ writes with coherence $\kappa\in[1,L]$, the executed
Sinkhorn stream contracts copy deviations by $q<1$ per block, `mhc_executed_sinkhorn.md`). Mechanisms that break it
are group-specific: a trainable factor on one role's output (section 3, C1–C2), exposure (C3), a regime crossing of
one group ($\chi_e=(k/N)\chi_{\rm dense}$ can move an expert to a different row of `adam_clock_rule.md`'s table,
where the exponents themselves differ). Not checkable from the graph: (C-scale) is a statement about task ×
architecture; the engine can report which groups carry a new multiplicative factor or a new exposure, nothing more.

**Theorem 3 (regret of a constant error; the flat-optimum bound (d)).** In the power-law regime
$\mu_g([0,x])\sim Mx^{\alpha_g}$, $c T\gg1$, noise in its $c$-linear regime, $r_g(c)=a_gc^{-\alpha_g}+b_gc$ and
$$\frac{r_g(c^*_ge^{\delta})}{r_g(c^*_g)}=\varphi_{\alpha_g}(\delta):=\frac{e^{-\alpha_g\delta}+\alpha_ge^{\delta}}{1+\alpha_g}=1+\tfrac{\alpha_g}{2}\delta^2+O(\delta^3),$$
so $\mathrm{Reg}_0=\sum_hr_h(c^*_h)\,[\varphi_{\alpha_h}(\log(c^*_{\pi^{-1}h}/c^*_h))-1]$. A factor-2 error (either
direction) costs 11–14% of that group's excess loss at $\alpha=\tfrac12$, 25% at $\alpha=1$, 42–67% at $\alpha=2$;
a factor 4 costs 42–67%, 112%, 169–450%. Checked against the exact risk on a 7-decade spectrum, $T=2\cdot10^4$: within 1% for
$\alpha\in\{\tfrac12,1,2\}$, $\delta\in\pm\{\tfrac12,1\}$. The tolerance is a task statistic ($\alpha_h$ and the
excess-loss share of each group), not an architecture constant, and holds only inside the stability region.

**Proposition 4 (gauge invariance; exact, engine-tied: condition (a) is void).** For a transform positively
homogeneous of degree $d$ in the gradient ($\Psi(tg)=t^d\Psi(g)$: Adam with co-scaled $\epsilon$, sign, Lion, Muon
have $d=0$, SGD $d=1$), the engine's stored lr exponent $(\mu-\alpha)-\mathrm{entry}(\alpha+\mathrm{grad})$
(`calculus.Optimizer.lr`, with $\epsilon$ from the stored gradient, `Optimizer.eps`) makes the effective trajectory
$V_t=\alpha W_t$ identical under `UnitInit` and `MultiplierFree` for every base-constant vector: $V'=V-\eta\Psi(G)$
in both gauges (one line of algebra per step; `Optimizer.weight_decay` keeps the per-step decay lr × wd fixed). Hence
$c^*_X$, $\mathrm{Reg}_0$ and $\mathrm{Reg}_1$ are gauge-independent; the gauge cannot make constants transfer.
What unit scaling does change is which constants exist: the init-scale constants $\sigma_g$ become theory-fixed
forward factors, and u-μP's "optimal non-LR HPs ≈ constant across width and close to 1" is about those
multipliers on Llama only, with the lr still swept (`docs/papers/u_mup.md:226,216` and the disclaimer at `:8`).

**Proposition 5 (shared adaptive schedule, (c)).** A curvature-normalised schedule $\eta_{g,t}=1/(\hat\lambda_{g,t}(t+1))$
with a consistent $\hat\lambda$ is minimax in every group at once in the Gaussian-location model
(`per_group_constants.md`), so the base constants enter only through the warm start and the regret is $o(1)$ in $T$.
This is the lr-free hypothesis, not a property of the engine's constants; stated, not used below.

## 3. Counterexamples (exact in (Q); plain GD, $T\ge1$)

- **C1, a gate absorbs the matched group's mode (zero-shot fails, one scalar fixes).** A: $\tfrac12(\theta-y)^2$,
  $c^*=1$. B: $\tfrac12(\theta+\gamma-y)^2$ with a new gate $\gamma$ at default rate $d$. Zero-shot the shared mode
  moves at rate $1+d$: with $d=1$ the error is $(-1)^t$-periodic and the regret is $\tfrac12y^2$ at every $T$.
  $s=1/(1+d)$ gives zero regret. Only the sum of the rates on a shared output mode is identified (the note's
  degenerate case); the split is a flat direction to first order.
- **C2, two matched groups, one gated (no scalar fixes).** A: $\tfrac12(\theta_1-y_1)^2+\tfrac12(\theta_2-y_2)^2$,
  $c^*=(1,1)$. B adds $\gamma$ to mode 1 only. The per-group optimum $(1-d,1)$ has zero regret; the best scalar
  leaves $\min_s\tfrac12[y_1^2(1-s(1+d))^{2T}+y_2^2(1-s)^{2T}]>0$ for every finite $T$, at $T=1$ exactly
  $\tfrac12y_1^2y_2^2d^2/(y_1^2(1+d)^2+y_2^2)$. The feature responsible is a trainable multiplicative factor on one
  role's branch output that the other architecture lacks: the mHC write gate $2\sigma(\cdot)$ (every sublayer),
  the normalised router weight $\times1.5$ (routed experts only), the Sinkhorn mix. Since the factors differ by
  role, no common $s$ exists.
- **C2', Adam, bilinear (numerical).** $y_1=\mathrm{diag}(g)W_1x$, $y_2=W_2x$, $d=32$, $B=16$, $T=400$, label noise
  0.5, Adam $(0.9,0.99)$, matrix lr $c/d$, gate lr $c_g$, 3 seeds, 12-point log grid. A (no gate): $c^*=0.09$ for
  both. B, gate at $c_g=0.1$: per-group optimum $(\le0.005,0.09)$ with A's loss (the gate takes the mode);
  zero-shot regret $+113\%$ of the optimal loss; the best scalar ($s=0.62$) removes 4% of it. $c_g=0.3$: $+117\%$,
  the scalar leaves $+93\%$. Direction: the gated group's constant falls.
- **C3, exposure: $c^*_e/c^*_{\rm dense}=(k/N)^{1/(\alpha+1)-1/2}$ (exact in (Q), weak-force Adam).** Adam's lr is
  exposure-free in the engine (scale invariance; `route.py`: exposure enters the gradient RMS, so $\epsilon$ and SGD's
  lr, "with no rule of its own"), and the weak-force denominator supplies $\sqrt{B_g}$: a routed expert's effective
  rate is $\rho=c\sqrt{B_g}/\sigma$. With $r=a(\rho T)^{-\alpha}+b\rho/B_g$, $\rho^*\propto B_g^{1/(\alpha+1)}T^{-\alpha/(\alpha+1)}$,
  so $c^*\propto B_g^{1/(\alpha+1)-1/2}$. Checked to three digits ($k/N\in\{\tfrac12,\tfrac18,\tfrac1{32}\}$,
  $\alpha\in\{\tfrac12,1,2\}$: 0.894 / 0.712 / 0.565, 1.001 ×3, 1.123 / 1.414 / 1.784). The engine's $\sqrt B$
  rule is the optimum only at $\alpha=1$; the same data dependence as the horizon exponent. If the measured
  constant-lr duration exponent 0.36 means $\alpha=9/16$ (`adam_clock_rule.md`), a routed expert at $k/N=1/8$
  wants $0.71\times$ the dense FFN's constant, at $1/32$ $0.56\times$ (the replica's $k/N=\tfrac12$: $0.89\times$).
- **C4, depth coherence (a common factor; conjecture).** The stream's effective coherent block count multiplies
  every branch group's output Jacobian alike (Theorem 2's common $s$): attenuated early writes under contraction
  mean smaller curvature and larger constants, $s>1$, while the gate shares push matched constants down. Opposite
  signs can leave the best global scalar near 1 with a wider per-role spread than Llama's.

Related: `per_group_constants.md` already has one scalar arbitrarily worse than per-group constants within one
architecture (two groups, ratio $\Theta(\varepsilon^{-1/2})$); C2 is the cross-architecture form with the gap
produced by an extra group.

## 4. Unmatched groups

- **Routed experts:** fixed by theory relative to the dense / shared expert given $\alpha$ (C3); $\alpha$ is a task
  statistic estimable on the Llama proxy (duration-exponent discriminator in `adam_clock_rule.md`). No extra tuning.
- **Gates sharing an output mode** (mHC write $C$ and read $A$, Sinkhorn mix $B$, router weights): to first order
  only the sum $c_{\rm gate}+c_{\rm matched}$ on the shared mode is identified (C1), so the minimal extra tuning is one
  split scalar per gate family (two: mHC gates, router); the split is set at second order by the multiplicative
  nonlinearity (the gate's growth rescales the matched block's curvature by $C^2$). Conjecture: the loss is nearly
  flat along the split (the toy's per-group optimum sat at the grid floor with A's loss).
- **Groups with no shared mode** (indexer, compressor keys, `hc.fn` logits): decoupled only under block-diagonality;
  otherwise they move the matched conditional optima (tracking). No theory fixes their constant; 1 is a guess.

## 5. Predictions for the JUPITER arms (DeepSeek proxy: own optimum (a), Llama zero-shot (b), one scalar (c))

1. Gauge: by Proposition 4 μP-style and unit gauges give identical trajectories for the same effective constants;
   a systematic difference between gauge arms is a bug or a default-convention effect, not transfer.
2. (b) fails beyond noise, and the shift is role-specific: matched groups whose branch output carries a new trainable
   factor (expert `w_down`, `shared_down`, `wo_b`, and the branch's upstream matrices) have B-optima *below* A's
   constants; routed experts additionally by $(k/N)^{1/(\alpha+1)-1/2}$ (below for $\alpha<1$); embedding and head
   shift least.
3. (c) repairs the common part only (C4): $\mathrm{Reg}_0>\mathrm{Reg}_1>0$, with $\mathrm{Reg}_1/\mathrm{Reg}_0$
   well above 0 if the gate share is material (toy: 0.96; with a real common component expect 0.3–0.9). If
   $\mathrm{Reg}_1$ is within noise, the gate directions are flat at the sweep's resolution and Theorem 2's
   common-scale condition holds for this pair: informative either way.
4. Pre-registrable number: in (a), shared-expert vs routed-expert optimum ratio $(k/N)^{1/(\alpha+1)-1/2}$ with
   $\alpha$ from the Llama proxy; at the replica's $k/N=\tfrac12$ this is within a typical $2^{1/2}$ grid step, so
   the test needs a finer-routed proxy ($k/N\le1/8$).
5. (a) has a wider per-role dispersion of optima than Llama's sweep; the sign of the best scalar in (c) is the net
   of C4's two opposite effects and is not predicted.

## 6. Lean target (not built)

Gauge invariance, tied to `parameterize` / `calculus.Optimizer.lr`: for $\alpha>0$, $d\ge0$, $\eta>0$ and $\Psi$
with $\Psi(t\,g)=t^d\,\Psi(g)$ for all $t>0$: $\alpha\,(W-\eta\alpha^{-1-d}\,\Psi(\alpha G))=\alpha W-\eta\,\Psi(G)$,
plus the exponent statement that the rendered stored lr exponent $(\mu-\alpha)-\mathrm{entry}(\alpha+\mathrm{grad})$ equals
$\mu-(1+d)\alpha-\mathrm{entry}(\mathrm{grad})$ when `entry` is affine in its gradient exponent with slope $d$. This
verifies that `UnitInit` and `MultiplierFree` are one engine computation. The regret law $\varphi_\alpha$ is real
analysis about a model the engine does not compute (constants); not a formalisation target.
