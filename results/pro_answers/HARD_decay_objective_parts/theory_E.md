# Objective E (equilibrium radius) and the sphere / manifold case

Theory only; nothing run. Notation is the brief's: `W <- a W - eta u`, `a = 1 - d`, `d = lr*wd`, `U` the per-step
norm of `u`, `s` the init entry scale, `K = D/B` steps. I add `q := (eta U / s)^2` (squared relative step,
entrywise / Frobenius) and `kappa` := the share of the update's energy in a direction that persists over the decay
memory. UNVERIFIED marks what I could not check by reading.

## 0. Verdict

1. E is not one rule. Holding the Frobenius radius at `s` gives `d ~ max(q, sqrt(kappa q))`: exponent of `d` anywhere
   between `q` (incoherent) and `q^(1/2)` (coherent), set by the exponent of `kappa`, which the theory leaves open.
   The engine's "init" reading is the `kappa <~ q` end.
2. At a fixed number of steps E's decay vanishes from the limit for every group with `q -> 0` (`dK = c q K -> 0`), and
   equals T for every group with `q` of exponent 0. So on width/depth E never differs from T by a non-trivial decay:
   it differs by switching decay off.
3. E is T under the extra coupling `K ~ 1/q`. No single `K` satisfies that for all groups (`1/q` is 1, n, nL, L^2 in
   the table). Along batch/duration the engine's rule makes `q ~ 1/K` for every group at once, so there E = T.
4. The lead's coherent counterexample is right in its formula and wrong in its blame: the blow-up needs `K >~ 1/d`
   coherent steps, where the muP lr with no decay already blows up. E's fault under coherence is that it does not act.
5. The radius of a scale-invariant weight is not a pure gauge under Adam or SGD: it sets the effective lr. "Hold the
   radius" means "hold the effective lr at its design value", a function-space statement. But at fixed K both T and E
   keep it size-independent, and in equilibrium the rotation depends on `d` only.
6. A Frobenius sphere at the init radius with the engine's lr realises E exactly (memory `~1/q` steps), not T.
7. The post-norm slopes fit the incoherent balance at wd L^-1 and L^0; at the shipped wd L every branch of every
   objective predicts -1, so -1.57 is not explained by the balance with depth-independent `U sqrt(K_a)`.

## 1. Statement of E

**Balance (exact, Lean-backed).** Claim `weight_decay_equilibrium` (d) (`tensor_engine/claims/schedules.py:392-470`):
for `|a| < 1`, `<W_0,u_j> = 0`, `<u_i,u_j> = U^2 rho_|i-j|`,

    |W_t|^2 = a^(2t)|W_0|^2 + eta^2 U^2 sum_(p,q<t) a^(p+q) rho_|p-q|  ->  R^2 = eta^2 U^2 K_a / (1 - a^2),
    K_a = 1 + 2 sum_(k>=1) a^k rho_k.

It is a statement in an inner-product space: "the radius" is the Frobenius norm (entry scale times sqrt(count)).
`decay_coherence_certificate` (`claims/decay.py`): `(1-a)/(1+a) <= K_a <= (1+a)/(1-a)`, both attained (alternating,
frozen). `decay_radius_branches`: with radial share `c`, `R = r_perp (sqrt(1+z^2) - z)`.

**Relaxation time.** Corrections to the brief: `|W|^2` relaxes as `a^(2t)` (claim (a)), so 1/(2d) steps for the
squared norm in the incoherent branch; the coherent branch relaxes as `a^t` (1/d). Exponents are the same.

**Two-component form (my derivation, checkable from the K_a formula).** Let `rho_k = kappa` for all `k >= 1` (a frozen
part of energy share kappa plus white noise). Then `K_a = 1 + 2 kappa a/(1-a)` and, for small d,

    R^2 = (eta U)^2 [ (1 - kappa)/(2d) + kappa/d^2 ].

- Incoherent branch (`kappa <~ d`, `K_a = Theta(1)`): `R ~ eta U / sqrt(2d)`.
- Coherent branch (`kappa = Theta(1)`, `K_a = Theta(1/d)`): `R ~ eta U / d`. This is N's fixed point `d W* = -eta u`.
- With a finite correlation time `tau_c` (`rho_k = kappa r^k`, claim's `K_a = 1 + 2 kappa a r/(1 - a r)`): the branch
  is chosen by `kappa * min(tau_c, 1/d)`: `Theta(1)` or below is incoherent. `K_a` depends on `d` itself.

**E as an exponent rule.** `R = s` iff `kappa/d^2 + (1-kappa)/(2d) = 1/q`, so

    d ~ max(q, sqrt(kappa q)),   wd = d / eta.

Incoherent: `d ~ q = (eta U/s)^2`, `wd ~ eta U^2/s^2` (the engine's "init": `ratio = mu - sigma`, `calculus.py:276`).
Coherent: `d ~ q^(1/2) = eta U/s`, `wd ~ U/s` (no lr in it; equals P_par and N at radius `s`).

## 2. Exponents

Adam, muP gauge, `U` entries Theta(1); `s`, `eta` from the brief's table.

| class | s | eta | q | d incoh. | wd incoh. | d coh. | wd coh. | shipped d / wd |
|---|---|---|---|---|---|---|---|---|
| embedding | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 / 1 |
| hidden, alpha=1 | n^-1/2 | n^-1 | n^-1 | n^-1 | 1 | n^-1/2 | n^1/2 | 1 / n |
| hidden, alpha=1/2 | n^-1/2 | L^-1/2 n^-1 | L^-1 n^-1 | L^-1 n^-1 | L^-1/2 | L^-1/2 n^-1/2 | n^1/2 | 1 / L^1/2 n |
| readout | n^-1 | n^-1 | 1 | 1 | n | 1 | n | 1 / n |
| bias (zero init) | none | 1 | undefined | undefined | | undefined | | 1 / 1 |
| pre-norm gain, alpha=1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 / 1 |
| pre-norm gain, alpha=1/2 | 1 | L^-1/2 | L^-1 | L^-1 | L^-1/2 | L^-1/2 | 1 | 1 / L^1/2 |
| q/k gain, alpha=1/2 | L^-1/4 | L^-1/4 | 1 | 1 | L^1/4 | 1 | L^1/4 | 1 / L^1/4 |
| final gain | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 / 1 |
| post-norm in-stream gain | 1 | L^-1 | L^-2 | L^-2 | L^-1 | L^-1 | 1 | 1 / L |
| post-norm in-stream bias (zero) | none | L^-1 | undefined | undefined | | undefined | | 1 / L |

The incoherent column reproduces the brief's "init" column. The coherent column gives the post-norm gain wd L^0, the
blind solver's value, and hidden matrices wd n^1/2 (neither shipped reading).

**Zero init.** E has no radius to hold. The only theory-determined radius is the scale the weight grows to in a fixed
number of steps, `eta U`, giving `q = 1`, `d` of exponent 0 in both branches: the engine's fallback. Consequence: the
"init" reading mixes two radii (init for some groups, fixed-K travel for others); a post-norm gain gets `d ~ L^-2`
next to its own bias at `d ~ 1`.

**Batch / duration (Adam).** `eta ~ (B/D)^(1/2)`, `U`, `s` of exponent 0, so `q ~ B/D` for every non-zero-init class:
incoherent `d ~ B/D`, `wd ~ (B/D)^(1/2)` (the shipped rule); coherent `d ~ (B/D)^(1/2)`, `wd ~ 1` (not shipped).
Zero init: shipped `d ~ B/D` (`sde_decay_displacement`, `claims/schedules.py:159`). With the beta clocks scaled,
the claim reads `U sqrt(K_a)` as the injected noise; I did not re-derive that.

**SGD.** The balance is optimizer-agnostic in `eta U`, with `U = |g|`.
- Not scale-invariant (`|g|` independent of `R`): `d ~ max(q, sqrt(kappa q))`, `q = (eta |g|/s)^2`. MLP, with the
  update's entry scale `eta|g|` read off maximal update (UNVERIFIED against a derivation run; it reproduces the
  brief's SGD line):

| class | s | eta | eta|g| | q | d incoh. | wd incoh. | d coh. | wd coh. |
|---|---|---|---|---|---|---|---|---|
| W_in | 1 | n | 1 | 1 | 1 | n^-1 | 1 | n^-1 |
| hidden | n^-1/2 | 1 | n^-1 | n^-1 | n^-1 | n^-1 | n^-1/2 | n^-1/2 |
| readout | n^-1 | n^-1 | n^-1 | 1 | 1 | n | 1 | n |

- Scale-invariant (`g = g~/R`, `g ⟂ W`): `R^2 = a^2 R^2 + eta^2 |g~|^2/R^2`, so `R^4 = eta^2|g~|^2/(2d)`, the paper's
  fourth root at zero momentum ("$\widehat{\|\omega\|}=\sqrt[4]{\eta\,\mathbb E\|\tilde g\|^2/(2\lambda(1-\alpha))}$",
  `docs/papers/rotational_equilibrium.md`, Table 1 [main:219-238], exact form [main:857]). Holding `R = s` gives
  `d = (eta |g(s)|/s)^2 / 2`: the same exponent rule, with `q` evaluated at the init radius. What changes:
  (i) `R^2` relaxes at rate `4d`, not `2d` (linearise `-2dR^2 + eta^2|g~|^2/R^2`);
  (ii) the coherent branch does not exist: `<W_t,g_t> = 0` exactly, so claim (a) gives `K_a = 1` for plain SGD, and
  `decay_tangent_momentum` gives `1 <= K <= (1+beta)/(1-beta)` with momentum. For these weights `K_a = Theta(1)` is a
  theorem whatever the temporal coherence of the gradients (a coherent gradient rotates the weight).
- Adam on a scale-invariant weight has no such protection (`decay_adam_tangent_orbit`: a frozen coordinate with
  `K = (1+a)/(1-a)`).

**Which norm.** The balance is Frobenius. For a hidden matrix (alpha = 1): spectral init Theta(1); a maximal update
is rank O(1) with Theta(1) entries, spectral step `eta n = Theta(1)`, Frobenius step/weight `n^-1/2`.

| update | Frobenius: R = s at | spectral: norm = init's at |
|---|---|---|
| incoherent, full-rank sign noise (entries `eta sqrt(K)`; spectral `~ eta sqrt(K n)`) | d ~ n^-1 | d ~ n^-1 |
| incoherent rank-one steps (spectral of the sum `~ (1 + sqrt(K/n))^2`, not `sqrt(K)`) | d ~ n^-1 | d ~ n^-1 |
| frozen low-rank direction (spectral `K eta n`) | d ~ n^-1/2 | d ~ 1 |

So the norm changes the exponent only in the coherent branch, and only for hidden matrices: "E, coherent, spectral"
is `d` of exponent 0, i.e. T / P_fn / the shipped default. Embedding, readout and gains have `q` the same in both
norms. Along depth there is no canonical analogue of the spectral norm (the L in-stream gains act jointly); open.

## 3. Does the base decay constant transfer under E?

### (a) Fixed K versus coupled K

Premises: P1 the recursion `W <- a W - eta u`; P2 `|u_t| <= U` in the norm used; P3 the training map is continuous
under a vanishing relative perturbation of the weights (the Tensor Programs limit is stable); P4 `K` fixed.

**Proposition 1 (E's decay drops out at fixed K).** `W_K = a^K W_0 - eta sum_j a^(K-1-j) u_j`. For the same `u`,
`|W_K^(d) - W_K^(0)| <= dK |W_0| + eta U d K^2/2`. The decay perturbation is a scalar multiple of the weight, so its
relative size is `O(dK)` in every norm. With `d = c q` and `q -> 0`, `dK -> 0`: by P3 the limit is the no-decay
limit, for every `c`.

**Proposition 2 (exponent 0 is the only non-trivial one at fixed K).** `W_t` is a linear combination of `W_0` and
`u_0..u_(t-1)` with coefficients `a^t`, `eta a^(t-1-j)`. These are size-independent iff `d` has exponent 0; then the
decayed run is a Tensor Program with different O(1) scalars and its limit exists whenever the undecayed one does.
`d -> 0`: Prop. 1. `d` growing: the init is erased in one step (`d = 1`) or the recursion is unstable (`d > 2`).
UNVERIFIED that `tensor_engine/tp/` executes decay this way; the algebra is immediate.

Consequences at fixed K, per group:
- `q` of exponent 0 (embedding, readout, alpha=1 gains, q/k gains, final gain): E = T = shipped.
- `q -> 0` (hidden matrices `n^-1`; alpha=1/2 groups an extra `L^-1`; post-norm gain `L^-2`): E's `c` has effect
  `x = c q K -> 0`. A constant tuned on the proxy at `x_0 = c q(n_0) K` is applied at `x_0 q(n)/q(n_0)`. E does not
  transfer the tuned effect; it turns decay off. This is refutation by Prop. 1, not a matter of coherence.

**Proposition 3 (where E is the invariant).** Assume `K = kappa_0/q` and W-independent centred updates with
`K_a = Theta(1)`. Then `|W_K|^2/|W_0|^2 = e^(-2c kappa_0) + (K_a/(2c))(1 - e^(-2c kappa_0))` up to `1 + o(1)`:
a function of `(c, kappa_0)` only. So E preserves the Frobenius radius process under `K ~ 1/q`. Not shown, and not
implied: that the function is preserved (the bulk is then a Theta(1) full-rank perturbation of the init), nor that the
lr rule is right there (below).

Three objections to using Prop. 3 on width/depth:
1. `1/q` differs by group (1, n, nL, L^2), so no scaling of `K` puts every group in the coupled regime. T has one `d`.
2. The muP lr is derived for Theta(1) function change per step. Over `K ~ n` steps any coherent share `kappa` of
   the update moves the function by `~ sqrt(kappa) K`, so the coupled regime needs `kappa <~ 1/K^2`-level
   coherence or a different lr rule. The engine has that rule on duration (`lr ~ K^-1/2`), not on width.
3. E equals "T as a fixed fraction of the run" given `K ~ 1/q`. The E-versus-T dispute is therefore the question of how
   `K` scales with size, which the engine fixes by convention (fixed K on width/depth).

**Batch / duration.** The engine's noise regime has `K q = O(1)` and imposes `d/q = O(1)`
(`docs/findings_log.md`, 2026-10-10, "Proven coefficient invariant"), so `d K = O(1)` and `d ~ q` hold together for
every group: E (incoherent) and T (fraction of run) coincide there. Two caveats. The shipped claim's own reason is T
("decay moves the weight by Delta over the run", `sde_decay_displacement`), not the balance. And the same entry
records that this horizon is not shown to be loss-optimal (drift `K eta g/s` can grow as `sqrt(D)`; `sde.py:122`).
E-coherent (`d ~ (B/D)^(1/2)`) does not coincide. SGD on these axes: UNVERIFIED, not read.

### (b) Coherence

`DECAY_EQUILIBRIUM` (`assumptions.py:1287`) states `K_a = Theta(1)` and lists what does not imply it.

**Are maximal updates coherent by design?** At fixed lag, generically yes: `u_t ~ delta_t x_t^T`, so
`<u_t,u_s> ~ <delta_t,delta_s><x_t,x_s>`, Theta(1) cosines whenever features are not centred and the error signal has
a mean; this is the same law-of-large-numbers alignment the lr rule uses. So `rho_k = Theta(1)` at O(1) lags
(UNVERIFIED as an engine computation; standard TP reasoning). What decides the branch is `rho_k` at lags up to
`1/d`: under E, up to `~1/q` steps, outside the fixed-K theory. At fixed K coherence only changes constants:
`|W_K - a^K W_0|` is between `eta U sqrt(K)` and `eta U K`.

**Counterexample to E (coherent).** Hidden `n x n`, `W_0` i.i.d. `N(0,1/n)`, `u_t = u = sign(p r^T)` frozen
(`|u|_2 = |u|_F = n`), `eta = eta_0/n`, E's `d = c eta_0^2/n`. By `decay_coherence_certificate` (c),
`W_t -> -(eta/d) u = -u/(c eta_0)`: entries Theta(1) `= s * (s/(eta U))`, spectral norm `n/(c eta_0)`, output on an
aligned input `n/(c eta_0)`, after `~ n/(c eta_0^2)` steps. With `d = c`: `W_inf = -(eta_0/(c n)) u`, spectral
`eta_0/c`, size-independent. Correction to the sketch: for `t << n` E's run is the undecayed `W_0 - eta t u`, and the
undecayed muP run has spectral norm `eta_0 t`, already `n` at `t = n`. The size dependence comes from running a
coherent direction for `~n` steps at the muP lr; E fails to prevent it, T caps it. For an exactly scale-invariant
weight the same radius growth is harmless to the function and instead cuts the effective lr by `n^-1/2` (c).

**Counterexample to T (incoherent).** Same layer, `u_t` i.i.d. sign entries, `K = kappa_0 n` steps. T with `d = c`:
the init is erased and entries settle at `eta/sqrt(2c) ~ n^-1`, a factor `n^-1/2` below `s`: the layer's scale
collapses with size. E (`d = c/n`): entries `s sqrt(e^(-2c kappa_0) + (1 - e^(-2c kappa_0))/(2c))`, size-independent.
But T as a fraction of the run (`d = c'/K`) equals E here; only "memory = fixed number of steps" fails, and only
because `K` was scaled with `n`.

**A finite-size limit of T that the lead's sketch omits.** Under T at fixed K the init share `e^(-cK) s` must
dominate the update EMA `~ eta U`: `cK < (1/2) ln(1/q)` (hidden: `(1/2) ln n`). Beyond that the weight is a pure
EMA of `~1/c` updates (rank `<~ 1/c`, init-free), a different regime from the TP limit. T's transfer is not uniform
in `cK`.

### (c) Exactly scale-invariant weights

Quoted (`docs/papers/rotational_equilibrium.md`): AdamW equilibrium
"$\widehat{\eta_r}=\sqrt{2\eta\lambda\frac{1-\beta_1}{1+\beta_1}}$", "$\widehat{\|\omega\|}=\sqrt{\eta C/(2\lambda)}$"
(Table 1 [main:219-238]; exact `sqrt(eta C/(2 lambda - eta lambda^2))` [main:310-312]); rotational diffusion rate
"$\widehat{\tau_r}=\sqrt{2\eta\lambda}$" (Table 2 [main:1677-1698]); SGDM "$\sqrt{2\eta\lambda/(1+\alpha)}$" (Table 1).
In the brief's notation: per-step angle `sqrt(2d/K_a)` (with `K_a = (1+beta)/(1-beta)`, matching the engine's
`decay_tangent_momentum` as `d -> 0`), long-run angle `sqrt(2d)`. Setting [main:195-203]: noise-dominated random
walk, scale-invariant weights; the paper says it "is not meant to be a formal theoretical analysis" [main:196]. No
scaling axes. Transient: below-equilibrium norm rotates faster [main:538-541]; "the weight decay value affects the
convergence rate towards equilibrium" [main:471].

Analysis.
1. The function depends on `W/|W|`, but Adam's step is absolute, so the functional step is `eta u/R`: the radius is a
   gauge only jointly with lr. Gauge-invariant data: `eta_eff = eta U/R` (Adam), `eta/R^2` (SGD), and `d`. The sketch
   "the radius is irrelevant" is wrong off equilibrium: `R_t` is the effective-lr schedule.
2. Fixed K. E: `R_t = s(1 + o(1))`, `eta_eff` stays the muP design value. T: `R_t = e^(-ct) s (1 + o(1))`,
   `eta_eff(t) = e^(ct) eta_eff(0)`, the same factor at every size. Both keep the functional rotation rate
   size-independent. T adds an implicit exponential lr warm-up on these groups; E adds nothing.
3. Equilibrium (`t >> 1/d`). The per-step Frobenius angle is `sqrt(2d/K_a)` whatever `eta`: lr drops out for these
   groups and only `d` transfers anything. T: angle Theta(1), size-independent; `W/eta` is an EMA of directions and
   `W/|W|` does not contain `eta` or `n` except through the updates' own statistics. E: angle `sqrt(2q) ~ n^-1/2`,
   equal to the muP init rate `eta U/s`; an aligned (low-rank) update at radius `s` then moves the function by
   Theta(1) per step and noise by `n^-1/2`, which is muP's own separation. So E preserves the muP functional rate in
   equilibrium; T replaces it with a different size-independent one. Neither is refuted on function-space grounds;
   they differ in which process they hold fixed, and E's equilibrium needs `K >> 1/q`.
4. Outside lr, the radius acts through LayerNorm eps, Adam eps relative to `|g| ~ 1/R`, and float range. Under T
   past `cK ~ (1/2) ln n` the radius falls by `n^-1/2`; the eps relations then shift with size.
5. Which table rows are exactly scale-invariant is decided by `rescaling.scale_invariant` per graph; pre-norm hidden
   matrices and gains are not, in general. UNVERIFIED per class.

### (d) Sphere / manifold groups

Engine. `Constraint.fixed_radius = True` (`calculus.py:3294`); `Assignment.weight_decay` returns None on a
fixed-radius manifold (`calculus.py:3618-3622`); a spectral ball is not a radius and keeps the optimizer's decay.
`EngineOptimizer` raises on a non-zero decay for a sphere group (`torch_optim.py:173-174`) and fixes the radius at the
init's norm at the first step (`_step_matrix`, `state["radius"]`). Claim (c) is exact:
`retract(W - eta(u + lambda W)) = retract(W - eta/(1 - eta lambda) u)`.

Papers. nGPT: "The normalization renders weight decay unnecessary" [tex:65]; "Remove weight decay and learning rate
warmup." [tex:298]; Adam with weight decay 0 [tex:293, tex:555] (`docs/papers/ngpt.md`). HyperP: `cor:wd_noop`, "If
$\Delta=-\eta G-\eta\lambda W$ then $W^+-W=-\eta\Pi_T(G)+O(\eta^2)$" [tex:242], first order only; the
`(eta, lambda)` search reduces to `eta` [tex:212, tex:258]; MuonH uses `lambda = 0` [tex:507, tex:384]
(`docs/papers/hyperp.md`). The engine's claim (c) is the exact version. Kosson et al.'s rotational variants keep the
norm fixed but keep `lambda` because it sets the rotation relative to bias/gain updates [main:526-527].

What replaces decay, per objective.
- P / N / E: the radius is fixed by construction. N's fixed point becomes `Pi_T E[u] = 0`. P has nothing to choose:
  the retraction's radial displacement is `theta^2/2` of the radius against a tangent step `theta = eta|u_T|/r`.
- T: there is no retention factor `a^t`, but there is a memory. Incoherent tangent steps give
  `<W_t,W_0>/r^2 ~ exp(-theta^2 t/2)`: memory `2/theta^2` steps. Coherent steps rotate by `t theta`: memory
  `1/theta`. Matching the decayed weight's equilibrium rotation, `theta^2 = 2 d_eff` (long-run angle): a sphere with
  angle `theta` is a decayed weight at equilibrium with `d_eff = theta^2/2`.
- So the sphere has one knob where the decayed weight has two. With the engine's lr at the init radius,
  `theta^2 = q`: `d_eff = q/2`, which is E's incoherent value. A fixed-radius sphere therefore realises E (memory
  `~1/q`, hidden matrices `~n` steps), and cannot realise T's fixed-step memory without changing lr. At fixed K the
  retraction's shrink of the init is `1 - O(K^2 q)` (coherent) and drops out, exactly as E's decay does (Prop. 1).
- Consequence for the engine: "no wd on a sphere" is consistent with E and with the "init" reading, and inconsistent
  with treating sphere and decayed groups as the same T rule: a decayed group under the default has memory O(1)
  steps, the same weight on a sphere has memory `1/q`. Whether that asymmetry matters is the fixed-K question again.

### (e) The post-norm measurement

Facts: lr `L^-1`, radius Theta(1); slopes of the gains' radius against depth +0.02 (wd L^-1), -0.64 (wd L^0), -1.57
(wd L, shipped); gains alone, 3 seeds, 800 steps, 4-16 blocks. The script, the base `lr*wd` and the definition of
"radius" are not on `origin/cl-fix-postnorm` (only the findings bullet); everything below is conditional on
"radius = RMS of the gain vector". UNVERIFIED.

Prediction with depth-independent `U sqrt(K_a)`: `R^2 = a^(2K) R_0^2 + R_eq^2 (1 - a^(2K))`.

| wd | d | incoherent eq. slope (lr - d/2) | coherent eq. slope (lr - d) | measured |
|---|---|---|---|---|
| L^-1 | L^-2 | 0 | +1 | +0.02 |
| L^0 | L^-1 | -1/2 | 0 | -0.64 |
| L (shipped) | L^0 | -1 | -1 | -1.57 |

- wd L^-1: fits E's incoherent prediction, but also fits "decay inactive" (init retained, `d_0 K/L^2` small).
  It refutes the coherent equilibrium only if the run equilibrated. Not discriminating without `d_0`.
- wd L^0: close to the incoherent -1/2 and far from the coherent 0. This is evidence for `K_a = Theta(1)` on these
  gains in this run (gains alone, at these constants), against the N / coherent reading (`R ~ eta/d ~ L^0`).
- wd L: `d` does not depend on depth, so every branch and every objective predicts the lr slope, -1. The lead's
  "coherent equilibrium radius `eta/d ~ L^-1`" and the incoherent `eta/sqrt(2d) ~ L^-1` cannot be told apart here,
  and neither gives -1.57. An init remnant would make the slope shallower, not steeper.
- The excess (-0.02, -0.14, -0.57) grows with decay strength. One hypothesis fits all three: the equilibrium part
  carries `U sqrt(K_a) ~ L^-1/2`, diluted by the init remnant at weaker decay. Candidate causes, none derived:
  1. a mean-drift (N-type) fixed point `R = eta |E u|/d` with Adam's mean direction unsaturated, `|E u| ~` per-gain
     signal-to-noise falling like `L^-1/2`;
  2. a coherence crossover with depth (`K_a` can move within `[d/2, 2/d]` at fixed `d`; a factor 2.2 in
     `sqrt(K_a)` over 4x in depth is enough);
  3. the collapsed stream (`R ~ eta_0/(d_0 L)`) falling to the LayerNorm eps scale or below the branch's own output,
     so the stream map's stated `NORM_EPS_DOMINANCE` fails at depth and `U` is no longer depth-independent;
  4. three depths over a factor 4: curvature.
  Discriminating quantities (for the lead to measure, not inputs to the theory): `K_a = (1-a^2) R^2/(eta U_step)^2`
  per depth, the mean versus fluctuating part of `u`, the stream variance against the norm's eps.

## 4. Open

- The exponent of `kappa` (persistent share of the update over `1/d` steps) under training. It selects E's branch;
  `DECAY_EQUILIBRIUM` states it. Proved only for linear momentum on exactly scale-invariant weights.
- How `K` scales with size. E = T given `K ~ 1/q`; the theory has no principle fixing it on width/depth.
- Whether preserving the Frobenius radius process (Prop. 3) preserves the function. Not shown.
- Whether a fixed decay horizon is loss-optimal along duration (findings 2026-10-10; recorded disagreement).
- A depth analogue of the spectral norm for in-stream gains (the "radius" of L jointly acting gains).
- P3 (limit stability) and the TP form of the decayed run (Prop. 2) are not formalised.
- SGD on batch/duration, and normalise-after-momentum steps with scaled beta (findings 2026-10-06, open).
- The cause of the -1.57 slope.
