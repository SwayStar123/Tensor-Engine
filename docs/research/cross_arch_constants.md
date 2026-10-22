# Cross-architecture transfer of the per-group base constants (internal analysis, 2026-10-22)

Question: constants tuned on a Llama-style transformer (pre-RMSNorm, SwiGLU, RoPE, GQA), same data, moved to the
DeepSeek-V4.1 replica (`experiments/models/deepseek.py`: mHC streams with Sinkhorn mixing and sigmoid read / write
gates, sqrt-softplus router over routed plus shared experts, latent attention with one shared KV head). The engine
fixes every exponent; are the O(1) constants architecture constants? Model class as in `per_group_constants.md`: the
fixed-preconditioner additive-noise quadratic (Q) with exact risk
$r(c)=\int(1-c\lambda)^{2T}d\mu+\frac{c}{B}\int\frac{1-(1-c\lambda)^{2T}}{2-c\lambda}d\nu$. Statements in (Q) are
proved; the numbers come from `experiments/cross_arch_toys.py` (CPU, deterministic; `tests/test_cross_arch_toys.py`
checks them).

## 1. Statement

Fixed data law, horizon $T$, batch $B$. Architecture $X$ has trainable groups $G_X$ and, after the engine's exponents,
a base-constant vector $c\in\mathbb R_{>0}^{G_X}$ (lr constants; the $\epsilon$ / decay constants have their own
functionals). $R_X(c)$ is the init-averaged expected terminal loss; $c^*_X$ a minimiser.

**Role matching $\pi$** is a partial injection $G_A\to G_B$ defined from structure only: equal `ParamGeometry`
(fan growth, input norm, lookup-only, vector), equal assigned transform and manifold, equal derived exponents
(`Rule`), and the same stream position (reads a graph input, written to the loss, inside a residual branch).
For Llama → V4.1 this matches embedding, head and final gain, K / V ↔ the shared KV latent (both fixed fan-out when
the GQA KV heads are held fixed), W_o ↔ `wo_b`, the FFN gate / up / down ↔ the shared expert, and the FFN ↔ each
routed expert up to the exposure $k/N$ of its gradient (`claims.ROUTE_BACKWARD_VALUES`). Unmatched in B: router,
`hc.fn`, the six mHC gate / base vectors, the collapse gate, indexer and compressor; W_q has no single counterpart.
Transfer maps: zero-shot $Z(c^*_A)_h=c^*_{A,\pi^{-1}h}$ on matched groups and the gauge default 1 elsewhere;
one-scalar $sZ(c^*_A)$ (the scalar multiplies every group of B). Regrets $\mathrm{Reg}_0=R_B(Zc^*_A)-R_B(c^*_B)$,
$\mathrm{Reg}_1=\min_sR_B(sZc^*_A)-R_B(c^*_B)$. Strong hypothesis: $\mathrm{Reg}_0\le$ noise; weak: $\mathrm{Reg}_1\le$ noise.

## 2. Results

**Proposition 1 (decomposition; exact in (Q)).** With the preconditioned Hessian block-diagonal over groups and the
engine's exponents making each block's rate $c_g\times$ a fixed scale, $R_X(c)=\sum_gr_g(c_g;\mu_g,\nu_g,B_g)$ with
$B_g$ the group's exposure ($B$ dense, $Bk/N$ for a routed expert). Hence
$\mathrm{Reg}_0=\sum_{h\ \mathrm{matched}}[r_h(c^*_{A,\pi^{-1}h})-\min r_h]+\sum_{h\ \mathrm{unmatched}}[r_h(1)-\min r_h]$,
every term $\ge0$: $\mathrm{Reg}_0=0$ iff $c^*_{A,\pi^{-1}h}\in\arg\min r^B_h$ for every matched $h$ and
$1\in\arg\min r^B_h$ for every unmatched $h$. The engine's graph determines none of the $\mu_h$ (the residual per
curvature mode is the data's); shared data fixes only exposure laws (token frequencies for lookup groups, $k/N$ for
experts), which enter as clocks, not as spectral shapes.

**Theorem 2 (common rescale ⇒ one scalar; exact in (Q)).** If one $s>0$ satisfies
$r^B_h(c)=\kappa_hr^A_{\pi^{-1}h}(sc)+\text{const}_h$ ($\kappa_h>0$) for every matched $h$, then $c^*_{A,\pi^{-1}h}/s$
minimises $r^B_h$ and $\mathrm{Reg}_1\le\sum_{\mathrm{unmatched}}[r_h(1/s)-\min r_h]$. The premise is a horizontal
rescale of each matched group's whole risk functional (spectral measure, noise measure and exposure together) by the
same $s$ in every role: a task × architecture statement, not checkable from the graph. Conjectured sufficient
mechanisms, each needing both measures verified: a loss rescale; a change of the stream's coherent block count that
multiplies every branch group's output Jacobian alike (pre-norm sums $L$ writes with coherence $\kappa\in[1,L]$, the
executed Sinkhorn stream contracts copy deviations by $q<1$ per block, `mhc_executed_sinkhorn.md`; attenuation by
block position is not uniform across writes, so this is a conjecture). Group-specific breakers: a trainable factor on
one role's output (section 3), exposure (C3), a regime crossing of one group ($\chi_e=(k/N)\chi_{\rm dense}$ can
move an expert to a different row of `adam_clock_rule.md`'s table, where the exponents themselves differ).

**Theorem 3 (regret of a constant error; the flat-optimum bound (d)).** In the power-law regime
$\mu_g([0,x])\sim Mx^{\alpha_g}$, $cT\gg1$, noise in its $c$-linear regime, $r_g(c)=a_gc^{-\alpha_g}+b_gc$ and
$$\frac{r_g(c^*_ge^{\delta})}{r_g(c^*_g)}=\varphi_{\alpha_g}(\delta):=\frac{e^{-\alpha_g\delta}+\alpha_ge^{\delta}}{1+\alpha_g}=1+\tfrac{\alpha_g}{2}\delta^2+O(\delta^3),$$
so $\mathrm{Reg}_0=\sum_hr_h(c^*_h)\,[\varphi_{\alpha_h}(\log(c^*_{A,\pi^{-1}h}/c^*_h))-1]$. A factor-2 error (either
direction) costs 11–14% of that group's excess loss at $\alpha=\tfrac12$, 25% at $\alpha=1$, 42–67% at $\alpha=2$;
a factor 4 costs 42–67%, 112%, 169–450%. The exact risk on a 7-decade spectrum at $T=2\cdot10^4$ agrees with
$\varphi_\alpha$ within 1% for $\alpha\in\{\tfrac12,1,2\}$, $\delta\in\pm\{\tfrac12,1\}$. The tolerance is a task
statistic ($\alpha_h$ and each group's excess-loss share) and holds only inside the stability region.

**Proposition 4 (gauge invariance on the shipped entrywise path; condition (a) is void there).** For a parameter on
the unconstrained `Chain` path (no manifold) whose transform is entrywise and degree 0 jointly in gradient and damping,
$\Psi_{t\epsilon}(tg)=\Psi_\epsilon(g)$ (Adam, sign, Lion), the engine renders the stored lr at exponent $\mu-\alpha$,
$\epsilon$ at the stored gradient's exponent $\alpha+\mathrm{grad}$ (`calculus.Chain.lr` / `.eps`) and the decay
exponent from the lr so that lr × wd is fixed (`Optimizer.weight_decay`). With the same base constants (lr, eps,
wd) in both gauges, $\alpha(W-\eta_s\lambda_sW-\eta_s\Psi_{\epsilon_s}(\alpha G))=V-\eta\lambda V-\eta\Psi_\epsilon(G)$
step by step, so the effective trajectory $V_t=\alpha W_t$, $c^*_X$ and both regrets coincide under `UnitInit` and
`MultiplierFree`. Not covered: manifold paths (`Chain.lr` with a manifold, retraction state), positive-degree
transforms (`grad_peak`) and composite transforms; there the statement is a conjecture. What unit scaling changes is
which constants exist: the init scales become theory-fixed forward factors. u-μP's empirical claim that the optimal
non-LR HPs (its operation HPs $\alpha_{\rm attn},\alpha_{\rm res},\dots$, distinct from weight multipliers,
`docs/papers/u_mup.md:59-68,209-216`) are ≈ constant across width and close to 1 while the lr is still swept
(`:226,216`) is for Llama-style models only: "may not be applicable or effective on other models" (`:8`).

**Proposition 5 (shared adaptive schedule, (c); hypothesis).** In `per_group_constants.md`'s Gaussian-location model
with *known* per-group curvature $\lambda_g$, $\theta\leftarrow\theta-\hat g/(\lambda_g(t+1))$ is the running mean in
every group at once and the base constants drop out. With an estimated $\hat\lambda_{g,t}$ no rate or minimax
statement is established here; that the regret becomes small in $T$ is the lr-free hypothesis, not a result.

## 3. Counterexamples (exact in (Q); plain GD, $T\ge1$; all B groups tunable, unmatched default 1)

- **C1, a gate absorbs the matched group's mode (zero-shot fails, one scalar fixes).** A: $\tfrac12(\theta-y)^2$,
  $c^*=1$. B: $\tfrac12(\theta+\gamma-y)^2$ with a new gate $\gamma$. Zero-shot $(c_\theta,c_\gamma)=(1,1)$ moves
  the shared mode at rate 2: the error is $(-1)^ty$, regret $\tfrac12y^2$ at every $T$. The scalar $s=\tfrac12$
  gives zero regret. The optimum set is $\{c_\theta+c_\gamma=1\}$: only the sum of the rates on a shared output mode
  is identified; the split is a flat direction (the note's degenerate case).
- **C2, two matched groups, one gated (no scalar fixes).** A: $\tfrac12(\theta_1-y_1)^2+\tfrac12(\theta_2-y_2)^2$,
  $c^*=(1,1)$. B adds $\gamma$ to mode 1 only. The optimum set $\{c_{\theta_1}+c_\gamma=1,\ c_{\theta_2}=1\}$ has
  zero regret; zero-shot $(1,1,1)$ oscillates on mode 1; the scalar family $s(1,1,1)$ leaves
  $\min_s\tfrac12[y_1^2(1-2s)^{2T}+y_2^2(1-s)^{2T}]>0$ for every finite $T$, at $T=1$ exactly
  $\tfrac12y_1^2y_2^2/(4y_1^2+y_2^2)$. The mechanism is an extra parameter sharing one role's output mode
  additively, with shares that differ by role, so no common $s$ exists. Hypothesis only (not a consequence of C2):
  DeepSeek's multiplicative factors on a branch output, the mHC write gate $2\sigma(\cdot)$ (every sublayer), the
  normalised router weight $\times1.5$ (routed experts only) and the Sinkhorn mix, act like such extra groups.
- **C2', Adam, bilinear (numerical, `gate_toy`).** $y_1=\mathrm{diag}(g)W_1x$, $y_2=W_2x$, $d=32$, $B=16$, $T=400$,
  label noise 0.5, Adam $(0.9,0.99)$, matrix lr $c/d$, gate lr $c_g$, seeds 0–2; every optimum from a two-stage
  log search (12 points per decade, then 9 points over one step) and bracketed at both stages (refining from 6
  points per decade moved losses by $<3\cdot10^{-5}$). The groups are independent, so B's per-group optimum is the
  gated group's own search at $c_2=c_A$. A (no gate): $c_A=0.0707$, loss 0.00918. B, gate at $c_g=0.1$: per-group
  optimum $c_1=0.0021$ (the gate takes the mode), loss 0.00816; zero-shot regret $+0.0127$ (156% of the optimal
  loss); the best global scalar $s=0.88$ leaves $+0.0122$ (removes 4%). $c_g=0.3$: $c_1=0.0007$, loss 0.00813;
  zero-shot $+0.0187$; the best scalar $s=0.83$ leaves $+0.0170$ (removes 9%). In this toy the gated group's
  constant falls and one scalar repairs little; it is not shipped-path evidence.
- **C3, exposure: $c^*_e/c^*_{\rm dense}=(k/N)^{1/(\alpha+1)-1/2}$ (exact in (Q) with the weak-force Adam rate).**
  Adam's lr is exposure-free in the engine (scale invariance; `route.py`: exposure enters the gradient RMS, so
  $\epsilon$ and SGD's lr, "with no rule of its own"), and the weak-force denominator supplies $\sqrt{B_g}$: a routed
  expert's effective rate is $\rho=c\sqrt{B_g}/\sigma$. With $r=a(\rho T)^{-\alpha}+b\rho/B_g$,
  $\rho^*\propto B_g^{1/(\alpha+1)}T^{-\alpha/(\alpha+1)}$, so $c^*\propto B_g^{1/(\alpha+1)-1/2}$. The exact risk
  agrees within 1.5% for $k/N\in\{\tfrac12,\tfrac18,\tfrac1{32}\}$, $\alpha\in\{\tfrac12,\tfrac9{16},1,2\}$ (law:
  0.891 / 0.707 / 0.561; 0.908 / 0.747 / 0.616; 1 / 1 / 1; 1.122 / 1.414 / 1.782). The engine's $\sqrt B$ rule is the
  optimum only at $\alpha=1$: the same data dependence as the horizon exponent. If the measured constant-lr duration
  exponent 0.36 means $\alpha=9/16$ (`adam_clock_rule.md`), a routed expert at $k/N=1/8$ wants $0.75\times$ the
  dense FFN's constant, at $1/32$ $0.62\times$ (the replica's $k/N=\tfrac12$: $0.91\times$).

`per_group_constants.md` already has one scalar arbitrarily worse than per-group constants within one architecture
(two groups, ratio $\Theta(\varepsilon^{-1/2})$); C2 is the cross-architecture form, the gap made by an extra group.

## 4. Unmatched groups

Routed experts: fixed relative to the shared expert given $\alpha$ (C3), a task statistic estimable on the Llama
proxy (`adam_clock_rule.md`'s duration-exponent discriminator). Gates sharing an output mode (mHC write and read,
Sinkhorn mix, router weights): to first order only the sum with the matched group is identified (C1), so the minimal
extra tuning is one split scalar per gate family (mHC gates, router), the split set at second order by the
multiplicative nonlinearity (conjecture: nearly flat, as in C2'). Groups with no shared mode (indexer, compressor,
`hc.fn` logits): no theory fixes their constant; 1 is a guess.

## 5. Predictions for the JUPITER arms (DeepSeek proxy: own optimum (a), Llama zero-shot (b), one scalar (c))

1. Gauge: for the entrywise degree-0 groups, μP-style and unit gauges give the same trajectories for the same base
   constants (Proposition 4); a systematic gap there is a bug or a convention. Manifold groups are not covered.
2. (b) fails beyond noise, role-specifically. Hypothesis to test (C2 and C2' cover an additive and a diagonal gate
   only): matched groups whose branch output carries a new trainable factor (expert `w_down`, `shared_down`, `wo_b`,
   and the branch's upstream matrices) have B-optima below A's constants. Derived in (Q): routed experts shift by
   $(k/N)^{1/(\alpha+1)-1/2}$ (below for $\alpha<1$). Embedding and head are expected to shift least.
3. (c) repairs at most a common rescale (Theorem 2); always $\mathrm{Reg}_0\ge\mathrm{Reg}_1\ge0$, and
   $\mathrm{Reg}_1>0$ beyond noise is the hypothesis for this pair. A null result is consistent with a common
   rescale or with flat optima at the sweep's resolution; it establishes neither.
4. Pre-registrable number: in (a), shared-expert over routed-expert optimum $(k/N)^{1/(\alpha+1)-1/2}$ with $\alpha$
   from the Llama proxy; at the replica's $k/N=\tfrac12$ this is inside a $2^{1/2}$ grid step, so the test needs a
   finer-routed proxy ($k/N\le1/8$).
5. (a) has a wider per-role dispersion of optima than Llama's sweep; the sign of the best scalar in (c) is not
   predicted (gate shares push matched constants down, a stream-coherence rescale may push them up).

Open: the gauge statement for manifold and positive-degree paths; whether any structural mechanism produces a common
rescale in a real network; the second-order split of gate / matched sums.
