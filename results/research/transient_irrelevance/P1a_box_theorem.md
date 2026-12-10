# P1a: box-envelope reduction: what is true, where the route fails

Hand proofs only; nothing run. Code: master `onset._step_order`, `_recurrence`, `peak_gradients`, `solve.eps_readings`,
`size_eps`, `_peak_sized_steps`; #670 (`origin/cl-p448-interval-upper`) `_corners`, `_falls`, `BoxDiverges`, `_step_order`
history/matched memory. Orders are reals on one ray (the engine's `le` is "on every ray"); statements are about the
engine's exponent-level computation ("engine-equivalence"), and separately about truth ("soundness").

## 0. Verdict

1. The lead's route is **false in its literal form** at two points, true in a sharper form.
   (a) With the box B_k = [init, steady] per changed tensor, G_min = -inf (exact zero) whenever a changed parameter is
   zero-init and feeds the gradient (e.g. mid.up's gradient through mid.down): a changed zero-init parameter is never
   at exact zero again, so the lower end must be its update order, not its init.
   (b) Step 2's "(H-size) degree-d>0 sized at G_max" does not give the engine's lr: the engine's P is a least fixed
   point along a trajectory, P_engine <= max(train, G_max^B), strictly smaller in general (section 5, G2).
2. **What is exactly true (Theorem 1):** the box is unnecessary for every parameter whose update order does not depend
   on its gradient order (degree 0 with eps at or below its readings; falling step with matched memory at eps = training
   gradient). For those the recurrence is *equal* to evaluating the rules at K+1 static "staircase" states (a parameter
   at its steady order from its static onset on, at init before). Box collapse: lo = hi on changed parameters. No
   monotonicity hypothesis, no corners, no reachability gap, no Overstep, never cut. For a graph with only such
   parameters the whole transient machinery is K+1 evaluations; the two-steady-readings shortcut is the K=1 special case.
3. **Where the recurrence is real (Theorem 2):** gradient-linear steps (SGD, heavy ball), unmatched falling steps,
   damped steps (eps unsized), and every parameter whose gradient reads a tensor moved by such a parameter. There the
   box gives only a sound *upper bound* P^B >= P_engine (needs H-mono), not an equality; the lfp is the order recurrence.
4. Direction "transients only lower coefficients": true for sized eps and for lr (they are min / max over a set
   containing the steady readings), **false on the refusal path**: an unsized eps falls back to the training gradient,
   which is above min(steady readings) (section 4).
5. Decidable statically from graph + optimizer descriptor + betas (section 8), except the "unsized" bit, which is
   decided by the same K+1 static evaluations.

## 1. Definitions

- Trained parameter q: init order i_q (-inf if zero-init), update order mu_q, steady order s_q = max(i_q, mu_q).
- Static onset o_q in N u {inf} (`onset.onset`): q's gradient is structurally zero at steps < o_q (soundness (Z) assumed,
  as the engine does; K = max finite o_q).
- State theta_k: for each q its accumulated order (`grown`), None before its first update. Step k reads the gradient at
  theta_{k-1}, then theta_k,q = max(theta_{k-1,q}, u_q(k)), u_q(k) = Q_q(Gamma_q(theta_{k-1}, c_k)) (`_step_order`),
  with coherence regime c_k: aligned bracket INIT at k=1, TRAINING at k>=2; unaligned bracket INIT always (`_recurrence`).
  Gamma_q is the gradient reading (max over layer copies); changes of tensors are functions of the latest update orders,
  carried in theta (I write theta for (grown, last update)).
- Staircase sigma_k: sigma_k,q = s_q if o_q <= k else init (None/zero). sigma_0 = init state, sigma_K = steady state.
  Sigma = {sigma_0..sigma_{K-1}} are the states steps 1..K+1 read.
- Q_q(g) = mu + (g - sized)*d (d = `noise_powers[0]`), with the damped correction below eps (`_step_order`).
- F (fixed-update class): q with u_q(k) = mu_q whenever Gamma_q(theta_{k-1}) is not None. Members:
  (F1) d = 0 and eps_at <= the gradient actually read (so the damping branch is never taken);
  (F2) d < 0, matched memory (#670), eps_at = sized_by = training gradient: u = cap = mu + (eps_at - sized)*d = mu.
  Non-members (class T, "transient-bearing"): d > 0; d < 0 unmatched or eps_at != training; d = 0 with eps_at above some
  gradient read (damped).
- Read closure R(p): parameters whose update moves a tensor (value or change) that p's gradient reads (`onset._moved_by`,
  static graph reachability). p is *clean* if R(p) is contained in F; otherwise *tainted*.

## 2. Facts read from the code (each is a lemma input)

- E1 (`_step_order`): d = 0 and `not eps_at.le(g)` false  =>  returns mu exactly. For d = 0 with damping read it
  returns mu + (g - max(g,eps))*damped <= mu if damped >= 0 (every stock transform: 1 or None; `Grafted` computed, sign
  unchecked, A1 open point 2).
- E2: `grads[p]` is forced None for k < o_p (line `grads = {p: grads.get(p) if on.update[p] <= k else None}`); None gives
  update None (no step). So theta_{k,q} = init for o_q > k, for every optimizer.
- E3: `Overstep` is raised after computing `update`, before the state it would step to (`over` test then `raise`). So
  before the first Overstep every visited state has all updates <= mu.
- E4: `peak_gradients`: P starts at the training gradient, each Overstep raises P_p to `grads[p]` of the offending step
  (the gradient at the state read), nothing else lowers or raises it.
- E5: `size_eps`/`eps_readings`: eps_p = `mono_min` of {r.grad, other-scale grad, layer/slice/proven readings, every
  step's grad and layer_grad, both brackets, `slice_steps`}; None (unsized, eps stays at training, `EPS_DAMPED_ONSET`) if
  any reading is exactly zero, a recurrence refuses or is cut (`not run.bracketed`), or (d<0) the sizing gradient is not
  below every reading. So steady readings are always in the min.
- E6: `fixed_start = max(1, last onset)`; the loop returns at the first k > fixed_start with grown unchanged.
- E7 (master `plain`): `plain = all(grown[p] == scales[p].grown for p in zero_init)` selects the *steady* forward;
  only zero-init parameters are tracked. A nonzero-init parameter whose onset is later and whose steady order exceeds
  its init (a small-init projection, B1's C2) is read at steady in the forward at theta_{k-1}. The staircase reads it
  at init. #670 repairs this only for rules that fall in it (per-op corners).

## 3. Theorem 1 (staircase reduction; exact)

**Hypotheses.** (Z) static onset sound. (E0) the forward, gradient and change at step k are evaluated at the state
sigma_{k-1} for *all* trained parameters (violated by master's `plain`, E7; fix = track every parameter's onset).
(S1) every trained parameter is in F, with eps sized by E5 (so eps <= every undamped reading) or d < 0 matched.

**Claim.** (i) theta_k = sigma_k for all k, in both brackets; (ii) every `Orders` field at step k equals the rule
evaluation at (sigma_{k-1}, c_k), c_k as in section 1; (iii) no Overstep (u = mu), no cut: the run converges at
k = K+1 (E6); (iv) eps_p = min over k, brackets, layers/slices of Gamma_p(sigma_{k-1}, c_k) and the steady readings
(attained by construction); (v) refusals other than Overstep are exactly those of the K+1 static evaluations
(InvalidState/NoLimit/Unsettled at sigma_k); (vi) the damped recurrence equals the undamped (`_damps_nothing`).

**Proof.** (i) Induction on k. theta_0 = sigma_0 (init; None for all). Assume theta_{k-1} = sigma_{k-1}. For q with
o_q > k: Gamma_q is None (E2), theta_{k,q} stays init = sigma_k,q. For q with o_q <= k: Gamma_q(sigma_{k-1}) exists, and
q in F gives u_q = mu_q by definition (F1: E1 with eps_at <= g: the sized eps is the min of the very readings read, so
`eps_at.le(g)` holds on every ray; F2: cap = mu). theta_{k,q} = max(theta_{k-1,q}, mu_q) = s_q for q with some earlier
update, = mu_q if first, and s_q = max(i_q, mu_q) for nonzero-init q; zero-init q: s_q = mu_q. This is sigma_k,q only
for o_q <= k (the staircase: at or after the first step the parameter stepped). A parameter whose onset is <= k but
whose first gradient is at step j in [o_q, k] has stepped at j <= k: consistent because o_q is the first step with a
non-None gradient and Gamma_q(sigma_{j-1}) is not None for every j >= o_q (static analysis: structural zero is monotone
in the changed set; this is what `onset.onset` computes). (ii) is (i) plus the definition of `state`. (iii) E1; the
over-test compares max(grown, update) = s_q <= steady["update"] = mu_q only for update vs steady: u = mu not above. E6:
after step K all o_q <= K, grown constant. (iv) E5 with (ii). (v) `_forward_at` / `state` raise on a state only. (vi) from
(iv): eps <= every gradient the damped recurrence meets, so it reads the undamped states (the engine's own argument,
`_damps_nothing`). []

**What it says.** The "box" of the lead's route is the single point sigma_{k-1} (lo = hi = s_q on changed parameters,
lo = hi = init on unchanged ones): G_min(p) = min_{k>=o_p,c} Gamma_p(sigma_{k-1},c) and G_max symmetrically, both
**attained** by the actual trajectory. No H-mono, no `NORMALISER_INPUT` corner reading, no `BoxDiverges`: the divisor
case (C2) is just the state sigma_1 = (U changed, W_r at init), which is in the staircase because o_{W_r} = 2.

**Corollary 1.1 (two steady readings suffice when).** If for every p every parameter in R(p) has o < o_p (all upstream
growth finished before p's first step) then Gamma_p(sigma_{o_p-1}) = Gamma_p(sigma_K) at the aligned regime and eps_p =
min of the two steady readings. Else the min picks up a strictly earlier state (zero-init chain: a reading exactly zero
at sigma_0, finite at sigma_1).

**Corollary 1.2 (monotone rules).** If Gamma_p is nondecreasing in every state coordinate (no divisor on its path) and
c-regime aligned >= unaligned then the min over Sigma is the first reading k = o_p (unaligned, INIT regime) and the max
is the steady reading: transients add nothing to the SGD peak beyond train, and eps_p = Gamma_p(sigma_{o_p-1}, INIT).
Non-monotone content (divisor) is *exactly* where Gamma_p(sigma_k) can exceed the training reading.

## 4. Direction (step 3): proved on the success path, false on the refusal path

**Prop 4.1.** If sizing succeeds: eps_p <= min(r.grad, other-scale grad) (E5: both are in the min); P_p >= training
gradient (E4); wd follows lr. Hence lr(SGD) = mu - P <= mu - train, and eps <= steady-sized eps. Transients never raise.
No hypothesis beyond E4/E5.

**Prop 4.2 (counter-direction on refusal).** If the recurrence refuses or is cut, or any reading is exactly zero (E5),
eps is unsized and stays at the *training* gradient, which is >= min(steady readings): a transient *raises* eps
relative to the steady-only sizing, with `EPS_DAMPED_ONSET` stated. A box/staircase replacement computes eps at the min
over the states instead and so *lowers* it on exactly the graphs the recurrence refuses: coefficient change.
Witness: any graph whose INIT-scale reading is exactly zero (A2: readout_stack*, 8 grid sections state EPS_DAMPED_ONSET).
Under Theorem 1 the zero-test is itself a property of sigma_k (static), so the decision is reproducible, but the value
differs from "min of readings".

**Prop 4.3 (falling steps).** For d < 0 the value of eps never moves (sized at training or its sizing gradient, E5);
only the flag moves. Under #670 an unmatched falling step oversteps iff its history-max gradient exceeds eps_at on some
ray (`cap + g.max(history) - eps_at`): a refusal that depends on G_max over the trajectory, not a coefficient.

## 5. Theorem 2 (box bound for the transient-bearing class)

**Box.** B_k = {theta: q unchanged (o_q >= k) at init; q changed in [lo_q, hi_q]}, hi_q = s_q, lo_q = i_q for nonzero
init, and for zero-init q **lo_q = mu_q - d_q (P_q - G_min,q)** (its smallest possible update: the lead's lo = init =
exact zero is wrong). Also the update-order coordinates (for changes) in [., mu_q]. For q in F, lo_q = hi_q (Theorem 1).

**Lemma 2.0 (first overstep stays in the box).** Let the recurrence run with sizing P. For every j up to the first
Overstep, theta_{j-1}(P) in B_j. *Proof.* induction, as in Theorem 1: unchanged parameters at init (E2); a changed
q has theta_q = max over its updates, each <= mu_q (no Overstep yet, E3), so <= s_q; >= lo_q by the bound on its first
update, using Gamma >= G_min and sizing P_q. []

**Theorem 2.** Let G_max,p = max over k, c, theta in B_k of Gamma_p(theta, c), and P^B_p = max(train_p, G_max,p). If
G_max is finite and all F-hypotheses hold for non-D+ parameters, then (a) running with sizing P^B never oversteps
(induction: theta_{k-1} in B_k => Gamma_p <= P^B_p => u_p = mu + (Gamma - P)d <= mu for d>0; F gives u = mu; so
theta_k in B_{k+1}); (b) the engine's P satisfies P_p <= P^B_p (Lemma 2.0 + E3 + E4: each raise is to a gradient read at
a state of some B_j, hence <= G_max,p; induct on the raise rounds); (c) P >= train. So lr in
[mu - P^B, mu - train] and transients enter only through G_max.

**Computing G_max (H-mono).** If each backward/forward rule is, on the box, a max-plus expression with a fixed sign per
input (nondecreasing, or the normaliser divisor), the max over the product box of a *per-op* relaxation is attained at
the corner "falling inputs low, others high" (#670: `_corners`, `_falls`, P448 Lemma 0), sound as an upper bound for the
composite (a coordinate feeding both a numerator and a divisor makes the composite non-mixed-monotone: relaxation loses
correlations; G_max^relax >= G_max). Min-envelope rules (CLT vs LLN, golden `mid.up`) may peak inside the box:
`BOX_CORNER_PEAK` states this; no genuine counterexample constructed (B1 section 5), not proved.

**Dual for eps (G_min).** For d = 0 the box is the staircase and G_min is exact (Theorem 1). If the graph mixes D+ and d = 0
parameters, an eps-sized p tainted by D+ has theta_q anywhere in [lo_q, s_q] for a D+ q: G_min over the box is a sound
lower bound (eps <= G_min damps nothing on the trajectory) but not the engine's value.

### Tightness gaps (step 4), with the cost

**G0 (C2 is inside B, and attained).** sigma_1 = (U at mu_U, W_r at init) is a staircase state (o_{W_r} = 2) hence in B_2.
Gamma_{W_r}(sigma_1) = U^T delta / rms(a) = d^{1/2} (rms(a) at init d^{-1/2}). In C2, U's step-1 gradient has no
init/training deficit (delta and y are Theta(1)), so U reaches s_U = mu_U at step 1 and the corner is reached: P = d^{1/2},
lr(W_r) = mu - d^{1/2} = d^{-3/2}, equal to P^B. Master misses it (E7), #670 catches it by the per-op corner; the staircase
catches it with no corner machinery.

**G1 (the [init, steady] box is not attained; cost unbounded for zero-init).** For rule Gamma = theta_q - theta_p with
o_q <= o_p the corner (q low, p high) is not a state: p changed implies q changed (o_q <= o_p < k). Staircase min =
min(i_q - i_p, s_q - s_p); box min = i_q - s_p; for zero-init q it is -inf (exact zero), i.e. G_min = -inf and eps
unsized by the box where the recurrence sizes it. For nonzero-init q the cost on eps is (s_p - i_p) + (s_q - i_q) in
exponent, e.g. 1/2 + 1/2 for a normaliser whose scale grows d^{-1/2} -> d^0. Affects: eps of Adam/Muon parameters whose
gradient has a numerator parameter with early onset and a divisor with late onset.

**G2 (SGD, trajectory strictly inside the staircase: P_engine < P^B).** Tropical instance, d = 1, one ray. Parameters:
p (o=1, nonzero-init, i_p small, s_p = mu_p), r (o=2, own divisor tensor w = r: i_r < s_r), Gamma_r(theta) = c + theta_p -
theta_r (numerator from p, divisor r's own growth). p's step 1 is read at INIT regime: gradient a - 1/2 (alignment
deficit 1/2), training gradient a, so u_p(1) = mu_p - 1/2, u_p(2) = mu_p. Step 2 reads theta_1 = (p at s_p - 1/2, r at init):
Gamma_r(2) = c + s_p - 1/2 - i_r. Step 3 reads (p at s_p, r at u_r(2)): value <= c + s_p - u_r(2).
Staircase/box top corner sigma_1 = (p at s_p, r at i_r): G_max^B = c + s_p - i_r. Engine P_r = max(train_r, c + s_p - i_r -
1/2) (train_r = Gamma at steady = c + s_p - s_r; the step-3 value is also bounded by P_r after the lfp). So when
s_r - i_r > 1/2, P^B - P_engine = 1/2: the box-sized lr(r) is **lower by 1/2** than the engine's, which no-oversteps in
its own trajectory (Lemma 2.0), so the box gives a non-maximal exponent (NotMaximal, feature learning of r slowed by
d^{-1/2}). Needs only: an upstream SGD parameter whose step 1 is undersized by a CLT/LLN deficit and a downstream
parameter whose gradient has a late-growing divisor. **Graph realisation not constructed**; plant: C2's graph with the
readout gradient given an init-scale deficit (e.g. summed over tokens with random signs). Not run.

**G3 (what the box never over-reads for F).** Because Theorem 1 gives equality, the only box-vs-recurrence gaps are G1
(coarse box) and G2 (trajectory partial growth, requires a non-F parameter).

## 6. Exhaustiveness (step 5, from A1)

Coefficient- or refusal-bearing readers of transients: T1 (SGD lr, wd), T2/T2b/T11 (eps), T4 (`_peak_holds_damped`), the
refusals inside T1/T4 (`InvalidState`, `NoLimit`, `Unsettled`, `Overstep` on non-peak parameters, `not bracketed`). All
others are stated or reported (A1 table). So:
- Clean parameters of an all-F graph: replacing the recurrence by the K+1 static evaluations leaves every coefficient and
  every refusal unchanged (Theorem 1 (iv)-(v)), except where master's `plain` shortcut mis-reads (E7), where the
  replacement *changes* the engine to the correct value (C2: lr(W_r) -1 -> -3/2, by hand, not run).
- Tainted parameters: lr moves by the reachability gap P^B - P_engine >= 0 (lowered), eps by G1-type gaps (lowered),
  refusals can only grow (`BoxDiverges` when no finite box). Cost bounded by growth exponents s - i and alignment
  deficits.
- Goldens (A2): 63 Adam rows sized below training, 2 SGD sections (10 rows) with peak above training; the 63 rows are
  all D0 hence exactly Theorem 1; none can change under the staircase except where E7 applies. The 10 SGD rows are the
  tainted class and are where G2 could apply: undecided without a run (A2 open point).

## 7. Hypotheses, necessity and witnesses

Engine-equivalence (Theorem 1):
- [S] (Z) onset sound; [S] (E0) all-parameter staircase forward (master violates, E7); [S] eps <= readings (engine sizes
  it so); [N] eps sized: if eps is above some gradient the step is damped and q leaves F (W-B1' of B2: damped loop).
- d < 0: [N] matched memory (witness B1-C1: Shampoo `every=10`, root stale, update exceeds cap by g/Gamma); [N] eps_at =
  training gradient (B1-C3: eps below the sizing gradient raises the cap to sqrt(Gamma/eps_init)).
Soundness (truth) of "update <= mu" for F1:
- [N] beta2 >= beta1^2 (witness B1-C4: beta=(0.9,0.5), update exceeds mu by n^{0.696 a} for ~ln n steps; the engine's
  recurrence is over fixed steps and cannot see it, Theorem 1 holds for the engine regardless). Not decided by the
  engine; it is a static predicate on betas, absent in `calculus.py` (B1).
- [N] bounded step: d = 0 with no unbounded coordinate; Grafted `below_damping_degree` sign unchecked (A1).
- [N] no cancellation below init at normaliser inputs (witness B1-C5, `NORMALISER_NO_CANCELLATION`, measure zero in the
  base constants): needed for G_min lower bounds (a tie c = -1 can undershoot both endpoints). Not needed for upper
  bounds on update.
Theorem 2:
- [S] (H-mono) per-op sign pattern; [N] absent min-envelope interior peaks (open, unconstructed); [S] finite box.
- [N] D+ exactness fails (G2): P^B > P_engine strictly possible.
- Transfer-level necessity (B2): L2 degree trade-off holds: for d != 0 no step-independent lr is both stable and maximal
  at a mismatched transient. The engine chooses stability (P = lfp); the choice is a coefficient decision, not a report.

## 8. The transient-relevant class and its decidability

**Outside Theorem 1 (needs the recurrence or its box bound):**
1. d > 0 parameters (SGD, heavy-ball; `Optimizer.sized_by_peak`), and every parameter p with R(p) containing one
   (tainted by `_moved_by`).
2. d < 0 with `matched_memory` false (unmatched Kronecker/Shampoo with `every` > 1, or beta2 = 0 < beta1), and those
   tainted by them.
3. d = 0 parameters left damped: eps unsized (zero reading, refused/cut run, E5). Their *value* (eps = training) is
   transient-independent; the damped recurrence feeds only stated flags (S) except via `_peak_holds_damped` in graphs
   with a D+ parameter.
4. Soundness-only outside (engine-equivalence unaffected): beta2 < beta1^2; cancellation at normaliser inputs; min-envelope
   interior peaks.

**Decidability.** (1) d and `matched_memory(param)` come from the optimizer descriptor, betas and geometry
(`noise_powers`, `Transform.matched_memory`): static. (2) R(p) is graph reachability (`_moved_by`): static. (3) the
unsized bit is decided by the K+1 static evaluations of Theorem 1 (zero test, refusal, falling-step comparison): no order
recurrence, only `state` at staircase points. (4) beta2 >= beta1^2: static from betas. So membership in the
transient-relevant class is decidable per parameter from graph + descriptor + betas + K+1 rule evaluations; K and o_q
from `onset.onset`. SGD-only graphs are almost entirely tainted: the recurrence is intrinsic there.

## 9. Where the route fails, precisely

- Step 1: the box must be per-class: lo=hi=s on F parameters (collapses to the staircase), [lo_q, s_q] with lo from the
  smallest update for D+; the lead's [init, steady] is unsound as a G_min for zero-init (infinite) and strictly too coarse
  (G1). The corner count 2^n disappears for F.
- Step 2: induction goes through (Lemma 2.0, Theorem 2(a)); but "ε of damped degree-0 steps at <= G_min" is replaced by
  equality with the staircase min; "sized at G_max" gives an upper bound only (G2).
- Step 3: true on success (Prop 4.1), false on refusal (Prop 4.2).
- Step 4: G0 in B and attained; G_max over [init, steady] not attained in general (G1, G2); quantified.
- Step 5: holds with the gaps above.

## 10. Recommended replacement and open items

Replace, for clean parameters, `onset._recurrence` by a loop over sigma_0..sigma_K (K+1 calls of `state`/`_forward_at`,
no `_step_order`, no `Overstep`, no `peak`, no history, no `upper` flags); keep the order recurrence only for tainted
parameters, with their box bound as the certificate target (P <= P^B). A certified derivation then checks one
inequality per tainted parameter instead of the trajectory.

Unverified: (i) E7 is read, not run (B1 gave a plant); (ii) G2 is an abstract tropical instance; (iii) whether any
golden D+ parameter has P^B > P_engine; (iv) static soundness of `onset.onset` (assumed); (v) staircase equals the
engine's `built_by`/`stepping` handling (read, not run); (vi) the claim that the unaligned bracket fixed point equals the
INIT steady evaluation is not needed (both are in E5's min), but needed for Corollary 1.1.
