# Q as an engine axis? (worker QX)

Labels: QUOTED (read in the repo), PROVED (exact in the stated model), SKETCH (computation, not written out as a proof),
CONJECTURE. Nothing was run. Paper claims were not used; everything here is the repo's own text or first-principles
algebra in the model of section 2.

## 0. Verdict

1. **No joint (n, Q) exponent is needed for the hidden-matrix rules in the population-plus-noise model** (SKETCH): the
   per-entry population gradient and the per-entry per-token noise carry the same width exponent (both n^-1 in muP), so
   Adam's per-entry SNR is sqrt(Q) * s/sigma with s/sigma n-free, and the SGD / Adam action on a fresh input is n^0 for
   every Q. Q enters only as a saturating O(1) function of Q at fixed n-exponent: a constant, not an axis.
2. **What the engine already has is the right tool for the one place Q meets n**: an *in-batch* (tested-on-a-training-
   token) sign update has coherent part n/sqrt(P_eff) against fluctuation sqrt(n), P_eff = Q-ish, so it crosses over at
   n ~ pi*Q/2 (`effective_positions.py:3-8`). With n <= 2048 << Q = 262144 the release sits on the CLT side. This is
   already a declared count (`Graph.positions`, `finite_width.declare`), reported as a crossover with "no scale,
   exponent or rule changes" (`finite_width.py:435-443`); the engine *refuses* to let it grow with B
   (`parameterization.py:402-404`).
3. **Recommended design: outcome (A).** One new Stated premise (section 5) that the per-entry mean/noise exponents of a
   stepped parameter agree along width, attached where the engine already states the sibling premise for batch (the
   "two-moment dominance" text, `sde.py:511-520`: "P_noise / B is fixed along the scaled axes (not derived along width
   and depth)"), plus a decided check for the cases where graph structure falsifies it (section 5). Q stays a declared
   count / transfer-invariant (Q fixed along the transfer; both runs at the same Q), not an axis.
4. If the check fails or the user declares unequal exponents, the machinery for (B) already exists in the monomial
   algebra (mixed Monos, `Envelope` max, corner-decided dominance); (B) is then a small change in `TrainingScale`
   (section 6), not a new axis in the exponent algebra.

## 1. What sde.py does (task 1)

**B is a count of independent noise units per step, written "tokens per step" and also "examples"; T is not an axis.**
- `SDE_STEPS`: "K = D / B ... for D training tokens at B tokens per step" (`claims/schedules.py:21-27`). `PER_TOKEN_POSITIONS`:
  "the tokens per step B" (`assumptions.py:1883-1887`). But `BATCH_COUPLED_STATISTICS`: "batch and duration rules read the
  step as a mean of B per-example gradients" (`assumptions.py:2238-2243`); the frontend measures `Graph.step_batch =
  batch / traced batch` in examples (`frontend.py:1668`); "Batch and sequence positions are fixed-size and implicit"
  (`graph.py:7`). So the engine does not separate sequences from positions: B x D units are consistent among themselves,
  and the per-unit noise sigma (`TrainingScale.token_noise`) absorbs positions per example and their correlations (T_eff).
- Positions enter only as P_eff = `Graph.positions`, a declared Mono for the sign step; `parameterization.py:402-404` refuses
  it growing with batch/tokens ("they must be per token") and `PER_TOKEN_POSITIONS` states why: grown with B "the lr
  counts B^1/2 twice". So Q = B*T is not an engine quantity today; B is.

**Batch exponent = signal vs noise of a per-coordinate gradient** (`schedule`, `TrainingScale`):
- Model (`adam_eps_duration.md` Setting): g_k = A(theta) + sigma(theta) xi_k / sqrt(B). `TrainingScale.mean_gradient` = A,
  `token_noise` = sigma, both Monos; the step's noise is `SDE_MOMENT_CANDIDATE`: sigma - batch/2 (`sde.py:497-498`,
  `claims/schedules.py:61-68`). `moments` -> `_dominant` decides which of A and sigma/sqrt(B) is larger (a, b).
- lr = horizon - response + displacement (`SDE_HORIZON_RESPONSE`), eps = the smallest damped quantity's scale
  (`_shared_damping`, `eps_premise` CO_SCALED: "eps scales as the quantities it is added to"), 1 - beta_i = clocks of B/D
  (`MemoryClocks`), data exposure `batch = B + exposure.scale` (`sde.py:1116-1121`; MoE experts: B*a/N).

**Width and batch are not combined inside `sde.py`.** `schedule` takes Monos in `batch`, `tokens` and the exposure's axes
only (clocks and displacement are checked to `{batch, tokens}`, `sde.py:1106-1115`); the width rule (`optimizer.lr`) is
computed separately and the schedule is a multiplicative `ScheduleExponents` correction (`parameterization.py:491-495`,
`extra = schedules.get(name)`). Mixed monomials do occur, but only through the exposure (B + N-axis for experts) and
through `axis_ranges` (below). The separation is therefore a *premise* (the width exponent of A/sigma is 0 and the
width factor does not move the noise normalisation), stated in `sde.py:516-518` ("not derived along width and depth")
and in `BATCH_COUPLED_STATISTICS` ("Width and depth rules read a fixed batch").

**Regime switches that resemble crossovers:**
- `_dominant` (`sde.py:471-493`): A vs sigma/sqrt(B) compared at the corners of user-stated `axis_ranges` with
  `certified.sign_of_log`; a crossing inside the ranges is refused ("A and noise cross inside the stated axis ranges").
  The range axes are arbitrary names: **a width axis would already work as a compared axis** (ratio = A - noise is any Mono).
- `MemoryClass` {SLOW, HYBRID, FIXED} and `GapOrder` (clock order against 1/steps, BEYOND the run), `_averaging`
  (`max(1-beta, 1/steps)`), `_shared_damping` ("the smallest on every ray ... undetermined where scales cross").
- `SkewBatchRegime` {ABOVE, CRITICAL, BELOW} sqrt(D) and `EpsilonResponse` {CO_SCALED, FIXED_DOMINANT}: user-declared
  regimes, not derived; `Decided` guards (`MOVING_BETA_STEP_BOUND`) with a base-beta condition.
- The monomial algebra holds max: `Mono.max`, `Envelope`, "at most other on every ray" (`exponents.py:381-396`); finite-size
  crossovers are `crossover.Crossover` records ("the derived exponent holds above the crossover", `crossover.py:1-12`).

## 2. Population + noise model of one hidden matrix (task 2)

Setup (muP, hidden W in R^{n x n}, mean loss over Q independent units per step; "independent units" = Q_eff, section 2.6):
- x_q in R^n coordinates Theta(1); backward cotangent delta_q coordinates Theta(1/n) (output multiplier 1/n; a derived
  engine gradient exponent, not assumed). Per-token gradient entry delta_qi x_qj = Theta(1/n).
- g = (1/Q) sum_q delta_q x_q^T = G_pop + N. G_pop = E[delta x^T]; N has entry variance sigma^2/(n^2 Q) and is a sum of Q
  rank-one terms (not iid across entries).

### 2.1 Per-entry population signal: a = 1 (SKETCH, one explicit assumption)

At init delta_i = (1/n) v_i chi_q (v the readout, chi_q the loss derivative at token q), so
G_pop,ij = (1/n) v_i c_j, c_j = E_q[chi_q x_qj]. **Assumption H1:** the target energy captured by the width-independent
data kernel is Theta(1), so c_j = sum_k phi_jk a_k lambda_k has E c_j^2 = Theta(1) (coordinates phi_jk iid across j,
data-mode count and spectrum n-free). Then |G_pop,ij| = Theta(1/n): a = 1, with rank r = number of target modes (the
ALIGNED structure, `Structure.ALIGNED`). Delocalised targets (r large) do not change a: the entry std is
(1/n)||a||_2, fixed by the energy. After one step the same holds: delta^(l) = (W0 + dW)^T delta^(l+1), W0^T delta' is
CLT Theta(1/n) and dW^T delta' coherent Theta(1/n) (muP's defining property: every coordinate Theta(1)/Theta(1/n)).

### 2.2 Per-entry noise: b = 1 (PROVED for iid tokens given the entries' second moments)

Var_q(delta_qi x_qj) = E[chi^2 v_i^2 x_j^2]/n^2 - (G_pop,ij)^2 = Theta(1/n^2); averaging Q iid units: sigma_ij =
Theta(1/(n sqrt(Q))). Correlated tokens replace Q by Q_eff <= Q (the engine's P_noise / positions, sections 1 and 2.6).

**So a - b = 0: per-entry SNR s_ij sqrt(Q)/sigma = Theta(sqrt(Q)), n-free.** The Q at which the regime flips is the
per-entry critical batch Q_c = sigma^2/s^2 = Theta(1), independent of n (it is the engine's B_simple = Sigma/G^2 per
entry, `sde.py:519-520`, here n-free).

### 2.3 SGD: dW = -eta g, eta = Theta(1)

- Fresh input x: dW x = -eta (G_pop x + N x). G_pop x = (1/n) v (c . x) = (1/n) v n kappa = Theta(1) (LLN; kappa = the
  fresh input's overlap with the target modes, n-free). N x = (1/Q) sum_q delta_q (x_q . x), and x_q . x = n k(q, x) with
  the width-limit kernel k, so N x = Theta(Q^-1/2) **in n^0**, not the entrywise-CLT n^-1/2 Q^-1/2: the noise lives in the
  data directions x_q, so the function-space noise is n-free. Its CLT part (kernel fluctuation, size n^-1/2 per pair)
  adds n^-1/2 Q^-1/2 and matters only where the typical off-diagonal k(q, q') of the data is itself <~ n^-1/2.
- In-batch input x_q: add the self term delta_q ||x_q||^2/Q = Theta(1/Q) (n-free).
- So SGD's width exponents are exactly the fixed-Q ones; Q appears as the relative noise Q^-1/2 (the engine's B^-1/2).

### 2.4 Adam, eps -> 0 (sign step; first step, m/sqrt(v) = sign)

dW_ij = -eta0/n * sign(s_ij + zeta_ij/sqrt(Q)) (g_ij = (1/n)(s_ij + zeta_ij/sqrt(Q)), s_ij = Theta(1), zeta Theta(1)).
- Fresh x. E_zeta sign = S(s sqrt(Q)/sigma) =: s-hat (an odd saturating function, ~ sqrt(2/pi) s sqrt(Q)/sigma for
  s sqrt(Q) << sigma, -> sign(s) for s sqrt(Q) >> sigma). sum_j s-hat_ij x_j = n mu(Q) + O(sqrt(n)) with mu(Q) = E[s-hat x]
  = Theta(1) in n; the zero-mean remainder is independent of x_fresh: sqrt(n(1-E s-hat^2)). With eta0/n: dW x =
  eta0 (mu(Q) + O(n^-1/2)). **Exponent n^0 at every Q; Q only through mu(Q) in (0, sqrt(2/pi) sqrt(Q) E[sx]/sigma] and
  its saturation.** muP's Adam lr ~ 1/n is Q-robust; lr's Q-dependence is the constant 1/mu(Q) (n-free), the engine's
  batch factor.
- Tested on a training token q (the engine's `tested use`, `update_gains`): own term (1/(nQ)) chi v_i x_qj against the rest
  with std (1/n) sigma/sqrt(Q): c^2/(c^2+v) = 1/Q, i.e. **P_eff = Q** (`SIGN_UPDATE_COHERENCE`: gain exponent max(f - p/2,
  f/2), "c^2/(c^2+v) = 1/P_eff (the definition of P_eff)"). Coherent n/sqrt(Q), fluctuation sqrt(n): crossover n* ~ Q.
  Q << n (the TP limit n -> inf at fixed Q): in-batch own-token action eta0 Q^-1/2 = Theta(1) (n^0). Q >> n (release):
  the own-token part is eta0 n^-1/2, **below** the population part eta0 mu(Q) = Theta(1) of 2.4, which is present in
  the same dW x_q. So dW x_q = Theta(1) in both regimes whenever s != 0; only a pure-noise gradient (s = 0, or the
  parameter's mean is an exact structural zero, `BroadcastMean(None)`) exposes the crossover: dW x_q = eta0 (nQ^-1/2 +
  sqrt(n))/n -> n^-1/2 once Q > n (a "lazy" update, never an instability).
- First-order loss change on the batch = eta ||g||_1 = (eta0/n) n^2 (1/n) E|s + zeta/sqrt(Q)| = eta0 E|s + zeta/sqrt(Q)|:
  n^0 for every Q (the Q-dependence is the saturation of E|.| from sigma sqrt(2/(pi Q)) to E|s|).

### 2.5 Adam with eps > 0 (eps tracks the gradient it is added to)

Step = g/(sqrt(v) + eps); sqrt(v) = (1/n) sqrt(s^2 + sigma^2/Q) (path average, `eps_premise`: "filter averages of the
gradient statistics over the path"). With eps = eps0/n (the engine's width exponent, `references.py:35`: hidden
adam_eps = n^-1) the ratio rho = eps/sqrt(v) = eps0/sqrt(s^2+sigma^2/Q) is **n-free**; Q enters through sqrt(s^2 +
sigma^2/Q) between sigma/sqrt(Q) (noise dominated, eps ~ B^-1/2: the engine's rule) and s (mean dominated, eps B^0).
That is exactly `_dominant`'s two sides; no joint exponent. So the width exponent of eps and the batch exponent factor
(PROVED within the model: sqrt(v) is the product n^-1 times a function of Q alone).

**Complete(d)P disagreement.** The recorded disagreement (`references.py`, `adam_eps_duration.md`: engine eps ~ B^-1/2 D^0
vs paper eps ~ sqrt(D/B)) is a *batch/duration* exponent difference of a separable factor; it is not a (n, Q) effect and a
joint-axis reading would not resolve it. It does inherit the same premise: both rules take sigma's and A's width
exponents to agree (their eps rules differ only in the (B, D) factor).

### 2.6 When the exponents would depend on Q (the only ways)

With s_ij ~ n^-a, noise ~ n^-b Q^-1/2: sqrt(v) = max(n^-a, n^-b Q^-1/2), Adam's regime flips at **Q* = n^{2(a-b)}**.
- a = b (shown above under H1): Q* = Theta(1), no n-Q crossover. a - b = 1/2: Q* = n, n = 256..2048 gives 16..45;
  a - b = 1: Q* = n^2 = 6.6e4..4.2e6, **straddling the release's Q = 2.6e5** (n ~ 512). So a violation of H1 by one full
  power of n would put the release at a crossover; a violation by 1/2 would not matter (Q >> Q*).
- Where could a - b > 0 occur? (i) a signal that is delocalised against a localised noise: sparse targets read by many
  coordinates (e.g. entries whose population mean is an exact structural zero, loss invariances: `provenance.
  broadcast_parameter_means`, `BroadcastMean.exponent=None`: a = inf, noise-only; the engine already knows this per use
  and `GradientScale.INIT` "sees noise alone"); (ii) late training where s falls with the loss (time-dependent, absorbed by the
  schedule's `regime_change`/`noise_dominated` stated families, n-free); (iii) data whose kernel eigen-spectrum has
  effective dimension growing with n (H1 fails: target energy captured per coordinate shrinks). H1 for real LM data and
  n <= 2048 is an assumption about the corpus; I did not find a derivation of it from graph structure (CONJECTURE for
  language data; the adversary worker ADV is the one that should attack it).
- Rank: for orthogonalising updates (Muon) the gradient's rank enters, min(Q, n): `update_gains` FLAT reads `r =
  min(rank, fi, fo)` with default rank None "R >= every fan" (`rules.py:352-364`). **The engine's default is already the
  Q >> n side for Muon**; the exceptional (declared) case is Q << n.
- Positions inside a sequence are correlated: Q_eff = B*T_eff and the engine's P_noise/B fixed premise says T_eff is
  n-free. T_eff could depend on n only through a model that reads longer context as width grows (not in this model).

## 3. Representation: monomial or regime? (task 3)

- A joint exponent with a *single* regime is a monomial n^a B^b (mixed Mono): fully representable today, as the exposure's
  `B + exposure.scale` is (`sde.py:1116`).
- A crossover (Adam's sqrt(v), the in-batch sign gain max(n/sqrt(Q), sqrt(n))) is a **max of monomials**: `Envelope`
  ("their max on every ray", `Mono.max`), compared with `le` on every ray. The engine evaluates exponents along rays
  (width rate r1, batch rate r2; `solve` `rates`, `Mono.at`): the release's "Q fixed" is the ray (width 1, batch 0), on
  which the answer is the Q-free monomial branch; the finite-size statement "at n = 2048, Q = 2.6e5 which branch holds"
  is a `Crossover` at the base build, not an exponent (`crossover.py`; "the derived exponent holds above it").
- Regime declarations in the repo: dominance decided at range corners with refusal inside a crossing (`_dominant`);
  `Choice` enums (`StationaryResponse`, `SkewBatchRegime`, `EpsilonResponse`, `Structure`); `Decided` with a guard;
  declared counts with a crossover report (`Graph.positions`, `finite_width.declare`);
  `Assumptions.sinkhorn_defect_decay` is a declared Mono of rates with `Stated` text ("A stated modelling choice, not
  derived", `assumptions.py:2466-2473`), i.e. the pattern "a declared growth of a count along named axes".

## 4. Which exponents/records move with Q if H1 holds (nothing)

- Width exponents: unchanged (init, multiplier, lr, eps; SGD and Adam).
- Batch/duration factors: unchanged (they were already functions of B with the width factor outside).
- Constants: mu(Q), the in-batch tested-action coherence, and sqrt(s^2 + sigma^2/Q) move with Q at fixed n-exponent: they are
  the "O(1) base constants" the user tunes at the base Q; the transfer is at **equal Q** (width transfer at fixed Q),
  so they cancel. If the user changes Q along the transfer, the batch factors (B^1/2 etc.) apply with their stated regime.
- Records: the in-batch sign read becomes a reported crossover (already `finite_width.declare`), no change to rules.

## 5. Design (A): width exponents are Q-robust under a checkable hypothesis

**Premise (name `width-free gradient SNR`; `Stated(name, text)` in `assumptions.py` style):**

> "A stepped parameter's per-entry population gradient and per-entry per-unit gradient noise carry the same width exponent
> along the transfer, so their ratio (the per-entry critical batch, `TrainingScale.mean_noise_ratio`) is width-free: the
> width rules, derived at a fixed batch, hold at every batch and tokens per step (Q = B*T_eff, fixed along the transfer),
> with Q entering only the batch rules' monomials and O(1) constants. Not derived from data: it holds if the target
> energy captured by the width-independent feature kernel is Theta(1) per coordinate."

Attach it exactly where the engine states the sibling: in `TrainingScale.moments`' "two-moment dominance" text
(`sde.py:511-520`, whose last sentence already says "(not derived along width and depth)") as a separate `Stated` returned by
`schedule` whenever a width/depth axis exists in the derivation and the training scale does not carry it, plus a
`consequence` link to the width claims that read a fixed batch (`BATCH_COUPLED_STATISTICS` already says "Width and depth
rules read a fixed batch").

**Decided check (graph/data facts):** the premise is *falsified by structure* when the derivation shows, for a stepped
use, a population gradient whose exponent differs from its per-token gradient's along width:
1. `BroadcastMean.exponent is None` (a structural zero mean from loss invariances, `provenance.broadcast_parameter_means`) or
   `GradientScale.INIT` seeing noise alone: signal exponent = inf, regime = noise dominated at every Q: record
   `Decided("width-free gradient SNR", DERIVED, "mean is a structural zero: noise-dominated at every n and Q")`; the
   batch factors take the noise-dominated branch (already `TrainingScale.noise_dominated`, no new code path).
2. A graph-derived mean whose exponent relative to O(1) (`BroadcastMean.exponent`, "relative to the contribution's O(1)
   scale") is a nonzero Mono along width: a - b = that exponent: **not** width-free; then (B) applies (section 6), and
   `Q* = n^{2(a-b)}` is a Decided/refused comparison against the user's stated Q range.
3. Otherwise (mean exponent 0 or unmeasured): stated, not decided.
The check reads only exponents the engine already derives; no data. For data-dependent H1 (kernel energy) nothing is
decidable, so it stays a Stated premise (target-energy phrase above).

**What users declare:** nothing new in the base case. Where they set a `TrainingScale` they already supply A and sigma
as Monos in batch/tokens; the premise says width is not among their axes. `finite_width.declare` stays the place a user
declares P_eff = the covariance count of their batch (their Q_eff) to see the in-batch crossover at their sizes.

## 6. Design (B): some exponent depends on (n, Q) jointly

Not an axis `Q` in `AXIS_SYMBOLS` (`exponents.py:25`; Q = B*T_eff is already B in the engine's units, T has no role): the
existing `batch` axis carries it. Needed changes, in order of smallness:
1. **`TrainingScale` may carry a width exponent on A and sigma** (`mean_gradient`, `token_noise` are Monos; nothing but
   the tests of `displacement`/clocks restrict axes). Provide them *derived*, not declared: A's width exponent = the
   derivation's mean-part exponent for the use (`BroadcastMean`, gradient provenance), sigma's = the per-use gradient
   exponent. Rule: one per-transform/primitive hook already present for gradients (the use's `GradientScale`), so the
   knowledge sits in the primitive's gradient rule, not in a width special case.
2. **`axis_ranges` includes the width axis** (and batch): `_dominant` already decides A vs sigma/sqrt(B) at the corners
   with `sign_of_log` and refuses a crossing. The release's own ray (width 256..2048, Q = 2.6e5 fixed, batch range a point)
   is decided exactly; a crossing is the refusal "A and noise cross inside the stated axis ranges" (named reason) and the
   coefficient is `Undetermined`, consistent with the theory-only rule (a crossover with no derived constant is reported,
   never filled in).
3. `schedule` then returns mixed Monos (`n^a B^b`) for lr, eps, update, with `parameter_exposures` pattern as the template
   (`batch = B + exposure.scale`); `parameterization.py` multiplies as now. A regime change inside the range is the
   `Envelope`/refusal pair above; no new regime type.
4. Lift `parameterization.py:402-404` only if P_eff is derived as a monomial in (n, B): a Mono P_eff = B^1 gives
   in-batch sign gain max(n B^-1/2, n^1/2) automatically (`update_gains`, `SIGN_UPDATE_COHERENCE`), which would then double-
   count B in lr (the stated `PER_TOKEN_POSITIONS` risk). Recommended instead: keep the refusal; use `finite_width.declare`.
Cost: a mean-exponent derivation (item 1) is the only new derivation; items 2-3 are routing. The Lean side needs the
`sde_moment_candidate` family extended with a width argument only if A/sigma exponents on width are certified.

## 7. What I could not settle

- H1 for language data (SKETCH only for a kernel with n-free spectrum). The in-model result a - b = 0 depends on the per-entry
  signal and noise sharing delta ~ 1/n; deeper layers after many steps could break it (late-training signal vs noise);
  the engine's `regime_change`/`noise_dominated` families are the carrier, no width dependence derived.
- Whether the engine's use of `tested-use` (in-batch) for Adam's width rule reads the in-batch or population gain in its
  derived rule: from `update_gains` default (P_eff = 1) it reads the population (aligned) side; only the declared-P_eff
  record can lower it, so the release's Q >> n makes `declare` a reporting tool, not a rule change.
- Interaction of Q with the Adam second-moment clock when Q_eff per step is comparable to n (rank): not analysed.
- The separate question of D/params (duration) crossovers (work DP's) is not covered here.
