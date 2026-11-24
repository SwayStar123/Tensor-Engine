# Objective T (timescale / EMA): statement, exponents, theory

Worker report. Theory only; nothing was run. Status tags: **PROVED** (elementary, proof given here, not formalised),
**CITED** (source anchor), **CONDITIONAL** (premises listed), **HEURISTIC** (scaling count, no proof), **OPEN**,
**UNVERIFIED** (could not check).

Notation: a = 1 - d, d = lr*wd, eta = lr, s = init entry scale, U = bound on |u| entries (Adam: `adam_step_bound`,
`tensor_engine/claims/calculus.py:528`), X = the scaling axis (n or L), K = D/B steps.
Two dimensionless numbers per group carry the whole report:

- r = eta*U/s, one step's relative entry step (the brief's lazy exponent: r ~ X^-rho);
- **Pi = r/d = U/(wd*s)**: Adam's box 1/wd over the init scale.

## 1. Statement of T

Unrolled recursion (constant eta, d): W_t = a^t W_0 - eta * sum_{s=1..t} a^(t-s) u_s. Two objects:

- init retention iota(t) = a^t;
- memory kernel of the learned part k(j) = eta * a^j (weight on the update j steps back); total mass eta(1-a^t)/d.

**T_steps (width, depth; K fixed):** iota and k/eta are the same functions of the step index at every size:
d_g has exponent 0 on n and L for every group g. The lr prefactor eta_g is the update's own scale and carries all
size dependence.

**T_run (batch, duration):** iota and k/eta are the same functions of the run fraction tau = t/K:
d_g*K = c_g fixed, iota(tau K) -> e^(-c tau), kernel c e^(-c(tau-sigma)) d sigma times eta/d.
With a schedule and PyTorch-style decay (shrink eta_t*wd) the invariant is c = wd * sum_t eta_t.

T is a statement about the linear filter only. It says nothing about the size of what is filtered (u_s depends on
W), so it is not a statement about radius, equilibrium or balance. Wang and Aitchison call the EMA reading "an
approximation" because the q_t are correlated with the weights (`docs/papers/adamw_wd.md`, [L:431]); their
identification is `eq:ema_quantities` [L:407-413], tau_iter = 1/(eta*lambda), and per-epoch
`eq:tauepoch` [L:666-670].

## 2. Exponents under T

d: n^0 L^0 B^1 D^-1 for every non-sphere group, Adam and SGD. wd = d/lr. On width and depth this is the shipped
"update" column for every row, including the disputed post-norm gain.

Adam (muP gauge; lr from the brief):

| class | lr | d (n, L) | wd (n, L) | d (B, D) | wd (B, D) |
|---|---|---|---|---|---|
| embedding | 1 | 1 | 1 | B/D | (B/D)^1/2 |
| hidden, alpha=1 | n^-1 | 1 | n | B/D | (B/D)^1/2 |
| hidden, alpha=1/2 | L^-1/2 n^-1 | 1 | L^1/2 n | B/D | (B/D)^1/2 |
| readout | n^-1 | 1 | n | B/D | (B/D)^1/2 |
| bias (zero init) | 1 | 1 | 1 | B/D | (B/D)^1/2 |
| pre-norm gain, alpha=1 | 1 | 1 | 1 | B/D | (B/D)^1/2 |
| pre-norm gain, alpha=1/2 | L^-1/2 | 1 | L^1/2 | B/D | (B/D)^1/2 |
| q/k gain, alpha=1/2 | L^-1/4 | 1 | L^1/4 | B/D | (B/D)^1/2 |
| final gain | 1 | 1 | 1 | B/D | (B/D)^1/2 |
| post-norm in-stream gain | L^-1 | 1 | L | B/D | (B/D)^1/2 |
| post-norm in-stream bias | L^-1 | 1 | L | B/D | (B/D)^1/2 |
| sphere | - | none | none | none | none |

The (B, D) wd column uses the brief's "Adam lr ~ (B/D)^1/2 for every group" (MoE experts' data exposure not
treated here). Sphere: decay only rescales lr by 1/(1-d) (`weight_decay_equilibrium` (c), Lean-backed), and under
T that factor is a size-independent constant, so T agrees with "no wd".

SGD (brief's MLP): d = n^0; W_in wd n^-1, hidden wd 1, readout wd n. Depth and (B, D): d = L^0, B/D and
wd = d/lr; the SGD lr exponents on L, B, D are not in the brief: UNVERIFIED cells.

Which groups are lazy (needed below). "Functional" = at the weight's output node after summing the copies that add
into the same node:

| class | entrywise r | functional rho | kind |
|---|---|---|---|
| embedding, readout, bias, pre-norm gain alpha=1, q/k gain, final gain | 1 | 0 | not lazy |
| hidden (width) | n^-1/2 | 0 | not lazy (op norm of the box n*eta*U/d = Theta(1/d)) |
| hidden alpha=1/2, last matrix of the branch (writes the stream) | L^-1/2 | 0 at group level | see (c): the lead's per-copy 1/2 over-counts |
| hidden alpha=1/2, interior matrix | L^-1/2 | 1/2 | lazy, chain |
| pre-norm gain alpha=1/2 | L^-1/2 | 1/2 | lazy, chain |
| post-norm in-stream gain | L^-1 | 1 | lazy, radius a gauge up to non-homogeneity |
| post-norm in-stream bias | zero init | 0 at group level | not lazy |

## 3. Does the base constant transfer?

### (a) Fixed-horizon limit: CONDITIONAL, with three corrections

What is proved in the literature (CITED, `docs/papers/tp4b.md`):
- TP4b Section 2.10 writes the update with decoupled decay, `eq:update_eqn_weight_decay` [tex: TP4b.tex:2339],
  "It's obvious that lambda should be invariant to the width n" [tex: TP4b.tex:2336-2344], and gives the mu-limit
  with decay as the same equations with (1-lambda) on the previous ket (`eqn:muP_in_update_wd` etc.,
  [tex: TP4b.tex:2346-2403]); with the Adam bars this "is the AdamW mu-limit". The only numbered theorem there is
  the NT one (Thm 2.10.3). The general-architecture theorems carry the extension "with analogous modifications"
  [tex: TP4b.tex:2403, 2537]: a statement, not a written proof.
- Scope: width only; depth, t, batch fixed [tex: TP4b.tex:200, 661]; Q pseudo-Lipschitz (Adam needs eps > 0), relu
  not covered (Assumption 2.3.2, [tex: TP4b.tex:678-691]). TP4 does not treat decay at all (`docs/papers/tp4.md`,
  TP4:1997-2003 experiments only).
- The engine's own TP calculator has no decay term (no occurrence in `tensor_engine/tp/` or
  `claims/adam_limit.py`), so the shipped limit claims cover undecayed dynamics only.

Expressibility: a^t W_0 is the init matrix times a deterministic scalar; the learned part is the same accumulated
update with deterministic weights a^(t-s). Both are allowed program operations, so the lead's claim holds on width.
For d_g(n) -> c_g instead of d_g = c_g one needs continuity of the limit in the scalar coefficients: standard for
the Master Theorem, UNVERIFIED as written in TP4b.

Corrections to the sketch:
1. **"d -> infinity erases the weight" is wrong.** d = lr*wd lives in [0, 2) (`DECAY_STEP_STATIONARITY` asks
   0 < lr*wd < 1). A positive exponent is infeasible at large size, not an erasure. The boundary case d -> 1 has
   the limit W_t = -eta u_t, which is nontrivial but has no constant left. So: exponent > 0 infeasible, exponent < 0
   trivial, exponent 0 the only one with a constant in the limit. That part stands.
2. **"depends on c_g unless the scale is an exact gauge" is wrong in the direction of too little dependence.**
   For an exact scale gauge the limit still depends on c_g: retract((1-c)W - eta u) = retract(W - eta/(1-c) u), so
   decay is an effective-lr multiplier a^-t on that group (Wang and Aitchison's Theorem `thm` [L:443-485]: the
   trajectory depends on tau_iter and eta_0/sigma). The dependence on c is trivial only for a group whose update
   has no functional effect.
3. **"an optimum in it cannot transfer" (for d -> 0) overstates.** The fixed-step limit is then independent of the
   constant, so that limit does not determine an optimum. It may still transfer through a different limit with
   t*d fixed (t growing like X^rho). Inside the engine's family (K an independent axis, fixed along n and L) the
   lead's conclusion holds.

Premises for "optimum transfers under T_steps": (i) the undecayed limit exists at the engine's rules (width: TP4b
scope above; depth: no theorem, the engine's stated depth premises); (ii) the WD extension as cited; (iii)
convergence of the loss uniform in c on a compact set and a unique minimiser of the limit loss (argmin continuity;
not established anywhere); (iv) the horizon is a fixed number of steps. (iii) fails for lazy groups at large c,
see (c), (d).

### (b) Function-space size of one step's decay vs one step's update

**alpha=1/2 hidden blocks: the sketch holds at group level (HEURISTIC count), and the per-copy count gives a
different answer.** Stream branch part S = sum_l L^-1/2 f_l.
- Decay: every block's init contribution shrinks by the same factor; the change is -p*d*S (p = number of decayed
  factors in series in the branch), norm Theta(d), not suppressed by depth, and generically not orthogonal to the
  loss gradient.
- Update: L coherent terms of L^-1: Theta(1).
- Group level: decay/update = Theta(d), so d ~ 1 = T.
- Per copy: decay moves the stream by d*L^-1/2, the update by L^-1, so d ~ L^-1/2. This is CompleteP's product
  (lr L^(alpha-1)/N, "lambda = Theta_{N,L}(N)", "no additional depth correction" `docs/papers/completep.md`
  [app:181-184]; a heuristic SignGD-with-decay argument there). So "P_fn" is ambiguous between T and CompleteP
  exactly by copy-level vs group-level counting.

**Post-norm in-stream gains: the sketch needs sharpening.** x_l = g_l * LN(x_{l-1} + f(x_{l-1})) + b_l.
- Because T gives gain and bias the same d, one step's decay is exactly x_l -> (1-d) x_l.
- If f is degree-1 homogeneous and the norm eps is 0, the next LN removes it exactly: the first-order function
  change is **zero**, for any d. What survives exactly: only the last block's gain where no norm follows (Theta(d)
  on the logits).
- Otherwise the residue per block is d*kappa*|f|/|x|, kappa the non-homogeneity of the branch: un-normalised q.k
  logits (degree 2: temperature factor (1-d)^2, kappa = Theta(1)), branch biases, gelu/tanh, eps/sigma^2. With the
  branch at init scale L^-1 (PR #421's policy) this is d*kappa*L^-1 per block, and at most Theta(d*kappa) summed
  coherently, d*kappa*L^-1/2 if incoherent.
- So per step at the init radius: decay <= Theta(d*kappa), update Theta(1). Function space gives the upper bound
  d <~ 1 (T is its boundary), and no constraint at all in the homogeneous case.

Conclusion for (b): "decay the size of the update in function space, at group level" equals T for the alpha=1/2
blocks. For the in-stream gains it is degenerate at first order: the decay's effect is second order, through the
radius it sets (effective lr eta/|g|, the relative weight of the non-homogeneous terms 1/|g|, eps/sigma^2 ~
|g|^-2). That is a statement about time, (c), not about one step. The per-step function-space comparison cannot
decide the dispute for this group.

### (c) Lazy groups and uniformity in time

**Lemma 1 (PROVED).** If |u_s| <= U entrywise then |W_t - a^t W_0| <= eta*U*(1 - a^t)/d entrywise, so
|W_t| <= s*(a^t + Pi) at every entry scale. (Geometric sum.) Operator norm of the learned part of an n x n matrix
<= n*eta*U/d.

**Proposition 2 (PROVED given Lemma 1).** The radius can stay Theta(s) for all t only if Pi does not vanish. Under
T, Pi = Pi_0 * (X/X_0)^-rho. The init remnant falls to the box at

  t*d ~ ln(1/Pi) = rho*ln(X/X_0) - ln(Pi_0),

after which radius <= 2*Pi*s ~ X^-rho. The lead's "about rho*log X" is right up to the constant ln(Pi_0), which
is not small: Pi_0 = U/(wd_0*s_0) is typically > 1 at the base model (box not binding), so the first collapse is at
X/X_0 ~ Pi_0^(1/rho). The three candidate rules are three statements about Pi: T lets Pi fall as X^-rho, P_par
and N hold Pi fixed, E holds Pi^2/d fixed.

**Correction: the lead's definition of lazy (per copy) over-counts.** A matrix that writes directly into the
stream at alpha=1/2 has per-copy rho = 1/2, but its node is the depth sum: learned part L * L^-1/2 * L^-1/2/d =
Theta(1/d), the same order as the init's sqrt(L) * L^-1/2. A one-matrix branch has no scale obstruction under T.
The obstruction is at interior nodes carried by a single copy.

**Explicit dynamics 1, un-normalised chain (PROVED upper bound).** Branch L^-1/2 * W_o phi(W_up (g * LN x)), phi
1-Lipschitz with phi(0) = 0, Adam, T. For t*d >> ln(1/Pi): ||W_o||, ||W_up||, |g| <= C*L^-1/2/d, so each branch
is <= C*L^-1/2*(L^-1/2/d)^p with p trained factors in series, and the sum over L blocks is

  <= C * L^((1-p)/2) * d^-p.

p = 1: Theta(1), no collapse. p = 2: L^-1/2. p = 3 (with the pre-norm gain): L^-1. The residual branches vanish
and the network tends to readout(final norm(embedding)). The inner preactivation W_up x falls from Theta(1) to
L^-1/2, so the nonlinearity is linearised. SGD (HEURISTIC): the gradient of each factor is proportional to the
other factors, so the origin of the chain attracts at rate d and nothing restores it.

**Explicit dynamics 2, gauge radius (PROVED in the idealisation).** L weights g_l in R^2, F = sum_l angle(g_l),
loss (F - y)^2/2, normalised tangent step: g <- a*g - eta*sgn(F - y)*tangent, eta = eta_0/L, |g_0| = 1. By
`weight_decay_equilibrium` (a) (Lean-backed) R_t^2 - R*^2 = a^(2t)(1 - R*^2), R*^2 = eta^2/(1 - a^2). The step of
F is L*arctan(eta/(a*R_t)).
- Fixed t, L -> infinity: F_{t+1} = F_t - eta_0*a^-(t+1)*sgn(F_t - y). The limit exists at every t, depends on c,
  and its step grows like e^(t*d): the limit itself has no stationary regime.
- Fixed L, t -> infinity: R -> eta_0/(L*sqrt(2d)), per-copy angle step arctan(sqrt(1-a^2)/a) = Theta(sqrt(d)),
  step of F = Theta(L*sqrt(d)).
- So sup over t of the step of F diverges with L, and the fixed-t limit is good only for
  t*d < ln L + ln(sqrt(2d)/eta_0). Convergence is not uniform in t. This is the transport premise of
  `stream_map.TRANSPORT` (per-entry step over a fixed number of steps) failing in time.
- Same model at other rules: d = eta_0/L (P_par) gives R* ~ L^-1/2 and step of F ~ L^1/2 (still non-uniform,
  because tangent steps do not sustain a radius coherently); d = eta_0^2/(2L^2) (E) holds R = 1 for all t.
  Predicted radius slopes in depth: -1 (T), -1/2 (P_par), 0 (E). The lead's validation reports -1.57, -0.64, +0.02.
  The order and the zero match; the excess steepness at T is not explained by this model (U falling with depth is
  one candidate): OPEN.

**What radius ~ L^-1 does to a post-norm stack (HEURISTIC).** Stream entering each branch at scale L^-1:
(i) un-normalised q.k logits scale L^-2: attention goes uniform; (ii) branch biases weigh L times more; (iii) the
norm's statistic is L^-2 against its eps: `NORM_EPS_DOMINANCE` fails for L^-2 < eps and the stream then contracts
geometrically through depth; (iv) logits scale with the last gain where no norm follows; (v) each gain's relative
step is Theta(d) to Theta(sqrt(d)) instead of L^-1, so the coherent sum over L gains is L times its budget.

**Non-lazy groups: the lead's uniformity claim is not proved, only unobstructed.** Pi = Theta(1) in operator
terms, so the EMA of updates can carry the weight at its functional scale after the init is erased (in width the
Gaussian part goes, covariance (1-lambda)^(2s), TP4b Defn 2.10.1). No theorem gives a uniform-in-time limit with
decay: `docs/research/uniform_in_time.md` is SGD without decay, a two-hidden-layer tanh MLP, one input, small
eta, and only its Section 3 and part of Section 8 are formalised. OPEN.

### (d) Composition with batch and duration

With d = c/K, t*d <= c. Lemma 1 at the end of the run: radius <= s*(e^-c + Pi).

- Fixed c, X -> infinity: Pi -> 0, radius/s -> e^(-c*tau). The limit exists, depends on c at leading order, and
  there is no collapse. So yes: inside the scaling family (c = O(1) in X) the collapse of (c) is outside the run.
- But what the limit is, for a lazy group, is a deterministic multiplier schedule e^(-c*tau) on its init: a
  branch attenuation e^(-p*c*tau) for a chain, an effective-lr growth e^(c*tau) for a gauge radius. Decay never
  balances an update there. The constant is "relevant" only in that sense.
- Convergence to that limit is not uniform in c. The base model is in the limit's regime only if its own learned
  part is negligible against the remnant, Pi_0 << e^-c; the target reaches it when
  rho*ln(X/X_0) >> c + ln(Pi_0). For Pi_0 >= 1 (box not binding at the base) the base holds its radius by learning
  and the target holds max(e^-c, Pi_0*(X_0/X)^rho)*s: size-dependent, so the tuned c does not transfer over that
  range. At c = 10, e^-c = 4.5e-5; at rho = 1/2 the asymptotic regime needs X/X_0 >> e^20.

Practice, from notes only:
- Power Lines defines tau = B/(eta*lambda*D) = 1/c (`docs/papers/power_lines.md`, `eq:tepoch` [lam:115-117]) and
  fits tau_opt = 1.084*TPP^-0.527 (`docs/findings_log.md` 2026-10-10, citing `eq:tepoch_scaling` [lam:129-132]),
  TPP from 20 to 1280 [intro:46]. My arithmetic: c_opt = 4.5 to 40, and not constant in D.
- Wang and Aitchison: lambda = 0.1 "close to optimal" as the fixed baseline [L:1657] with eta = 1e-3, batch 100,
  100 epochs, 80 to 1280 samples per class [L:684-694, L:1816]. My arithmetic, at the initial lr and assuming
  1000 classes (UNVERIFIED): c = 8 to 128.

So the cited practice sits at c ~ 5 to 100, where e^-c is negligible and T's limit for a lazy group is "init
erased". The fixed-c asymptotics of T are then not the operating regime; the operating regime is Lemma 1's
radius ~ max(e^-c, Pi), which depends on size through Pi.

Along duration itself T is not N: wd ~ K^-1/2, so the box 1/wd grows like K^1/2 while the noise-regime
displacement eta*sqrt(K) stays Theta(1). Whether drift accumulates is the open point of the 2026-10-10 entry.

### (e) Decay toward the init (remark)

W <- W - d*(W - W_0): Delta_t = W_t - W_0 obeys Delta_t = a*Delta_{t-1} - eta*u_t.
- Radius: |Delta| <= Pi*s for all t (Lemma 1), so a lazy group keeps W = W_0*(1 + O(Pi)) uniformly in time.
  PROVED. The gauge-radius blow-up and the chain collapse of (c) cannot occur.
- Nontrivial: yes at group level. The group's learned part has Theta(1) functional effect (coherent over copies)
  and d = Theta(1) truncates its memory to 1/d steps. Expressible in a Tensor Program the same way (scalar
  combination of W_0 and the accumulated update), so (a) applies with the same premises.
- Time-uniform limit: the scale obstruction is removed; a uniform-in-time limit is still unproved (OPEN), as for
  every group.
- Costs: W_0 must be stored or regenerated (free for gains, init 1, and biases, init 0). For non-lazy groups it
  is a different regulariser at Theta(1): the random init is never forgotten and the norm is not controlled
  toward zero.
- It is a different optimizer, not a coefficient.

## 4. What the theory leaves open

1. No depth limit theorem with or without decay; (a) on depth rests on the engine's stated premises.
2. TP4b's decay extension to general architectures and to Adam's mu-limit is stated, not written out; relu and
   eps = 0 are outside its assumptions.
3. Uniform-in-time limits with decay: none, for any group. Non-lazy is necessary for T to be time-uniform, not
   shown sufficient.
4. Argmin transfer needs uniform convergence in c and a unique limit minimiser: not established; (d) shows it
   fails for lazy groups at c >> 1.
5. Whether the learned part reaches the box (coherence over 1/d steps) is the K_a question of
   `DECAY_EQUILIBRIUM`; Lemma 1 is an upper bound only. Between d ~ r^2 and d ~ r the radius is held or not
   depending on it (dynamics 2: tangent steps do not hold it at P_par).
6. kappa, the non-homogeneity that decides how much of a gain's decay survives the next norm, is
   architecture-dependent; coherent vs incoherent summation over blocks is not derived.
7. The measured -1.57 radius slope at the shipped rule exceeds the -1 of dynamics 2.
8. SGD cells along L, B, D in section 2; SGD collapse statements are heuristic (no box).
9. T fixes the filter, not the optimum: Power Lines' fitted tau_opt moves with TPP, which no objective here
   explains.

## Verdict on T

T is the only rule whose constant survives in a fixed-step limit, and for non-lazy groups nothing obstructs it.
For lazy groups its limit is a forced shrink of the init that updates cannot answer, valid only while
t*d < ln(1/Pi); the per-step function-space argument supports T for alpha=1/2 blocks at group level and is
silent (degenerate) for the post-norm gains. The quantity that separates the candidates is Pi = U/(wd*s).
