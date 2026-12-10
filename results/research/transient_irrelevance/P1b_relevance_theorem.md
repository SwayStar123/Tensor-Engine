# P1b: which transient information can change a coefficient or a refusal (relevance theorem, decision procedure)

Read-only, by hand, nothing run. Engine facts are cited at master b544cda399 (`onset.py`, `solve.py`, `calculus.py`)
and PR #670 as described in A1/B1. "By reading" = not machine checked. Orders are exponents on the engine's scale
lattice (monomials / envelopes; `le` = on every ray). B1/B2 counterexamples are treated as constraints (section 6).

## 0. Result in six lines

1. Every coefficient lr, eps, wd and every transient refusal the engine outputs depends on the run only through
   EXTREMES of gradient readings over the reachable states (a min for eps at d = 0, a max for lr at d > 0, two booleans
   at d < 0), never through the trajectory, the argmin step, K_S or an onset window (Thm 1).
2. The reachable states form a chain in the box [init state, steady state]. For a degree-0 step with eps below every
   reading (the sized case) the chain is fixed by the STATIC onset indices alone: no exponent recurrence, no
   Bellman-Ford, at most L+1 evaluations (L = number of distinct finite onset indices) (Thm 2).
3. Extremes over the box are enclosed by two mixed-corner evaluations (rising inputs at one end, falling inputs at the
   other), sound with no recurrence (Thm 3). They are EXACT iff the corner is reachable, decidable from the onset
   indices and the sign pattern of the gradient rule (Thm 4). Otherwise they over-size (witness G1, n^(1/2)).
4. "Static zeros + the two steady readings" is NOT enough: a mixed corner (C2: numerator already grown, divisor still at
   init) is neither steady reading nor the init reading (witness G2). Master's `plain` forward shortcut is exactly the
   assumption that nonzero-init parameters are at the steady state in the forward from step 1 (by reading, matches B1).
5. Transients never raise a SIZED lr or eps above the steady-only value; they raise eps only through the unsized
   fallback (stated), and wd only as the mirror of lr (lr*wd invariant) (Thm 5).
6. The transient-relevant class is decidable by a static signature test (section 4). Outside it the coefficient is
   transient-free (tier 0) or computed from E0/E1/E2 plus onset-indexed states (tiers 1, 2). Only tier 3 (partial growth:
   an SGD / falling / still-damped parameter in the cone) needs the per-step order recurrence.

## 1. Model

Trained parameters q, tensors t. State coordinates x_c in [lo_c, hi_c] (exponents): the growth g_q of each trained
parameter (lo = init order, or "zero"; hi = steady grown order `scales[q].grown`), and for each tensor t its change /
gradient coherence (lo = `GradientScale.INIT`, hi = `TRAINING`; `built_by(k)`'s `dead` shares). Each coordinate has a
static onset index tau_c from the Z analysis (`onset.update/moved/change/grad`; None = infinity); the unaligned
bracket never raises coherence coordinates. Step k reads theta_{k-1}: coordinate c is HIGH at step k iff tau_c < k.
Gradient reading of p at a state: Gamma_p(x) (the composition of the primitive gradient rules, `state`/`forward_scales`).
First reading step f_p = `on.update[p]` (before it p has no gradient and no step: not a reading, `grads[p] = None`).
E0 = Gamma_p(init state, INIT coherence) (#670 `init_forward`; on master E0 = E1 for nonzero-init params by `plain`),
E1 = Gamma_p(steady state, INIT) (`_at_other_scale`), E2 = Gamma_p(steady state, TRAINING) = `r.grad`.
Readings R_p = {Gamma_p(S_k, coherence) : k >= f_p, both brackets} (+ layer, slice readings: static, kept as is).
m_p = min R_p, M_p = max R_p. Rise_p / Fall_p = coordinates Gamma_p is nondecreasing / nonincreasing in (a sign
pattern read off the primitive rules; a coordinate in both is "unsigned"). Step degree d_p = `noise_powers[0]`.

Standing hypotheses (marked in section 5): H0 rules are mixed-monotone in the coordinates at generic constants (each
rule has a Jordan split Phi(x_up, x_down), Phi nondecreasing in the first, nonincreasing in the second, Gamma(x) =
Phi(x,x); max, min, +, composition with monotone maps and ratios keep this: Moore's inclusion property). H1 no step
over-steps (u_k <= mu), so grown_k only grows and stays <= hi. H2 after one undamped step a coordinate is at hi.

## 2. Theorems

### Thm 1 (what enters a coefficient; (a) and (b) of the question)

By degree of the update:

| d_p | lr | eps | wd | transient facts that can enter | refusals |
|---|---|---|---|---|---|
| 0, eps inert (sign, Muon-type, `below_damping_degree` None) | mu - step_entry(train): none | none | none | none | none from the step |
| 0, damped (Adam-type) | none (`step_entry` is degree 0: no g) | m_p = min R_p | none | the min, a LOWER extreme | none (u <= mu, Thm 2) |
| > 0 (SGD) | mu - step_entry(P_p), P_p >= E2 | none | via lr only (Thm 5) | P_p = fixed point over the max M_p, an UPPER extreme | no stable P (round limit / refused recurrence) |
| < 0 (falling) | none | size or None (`eps_readings` :3781) | none | boolean m_p >= size; unmatched memory: boolean M_p <= size | Overstep iff unmatched memory and M_p not <= size |

Proof, from the code. `size_eps`: eps_gradient = `mono_min` of readings (:3797-3798), a function of m_p only; a falling
step's is `size if all(size.le(g))` else None (:3781): a boolean on m_p. `peak_gradients`: P raised to the offending
gradient (:1111-1113): P is the max of readings, with feedback only through `grown` (the states S_k(P) the readings are
taken at). `Overstep` is raised only from `over` (`:1251-1253`), whose only input is `_step_order`. `_step_order`: update =
mu + (g - sized)*d [+ damped term]; at d = 0 the first part is mu, and the damped term (g - max(g, eps))*damped <= 0 when
`below_damping_degree` damped >= 0 (every stock transform: 1 or None, A1 section 3): update <= mu on every ray, no
Overstep. At d < 0 with eps_at = sized (master: `eps_readings` forces it) g >= eps gives mu + (g - sized)*d <= mu iff
g >= sized, which holds because eps_at <= g; g < eps gives <= mu. Unmatched memory (#670): update = mu + (G_max - eps_at):
Overstep iff the history max G_max is not <= eps_at = size. lr = mu - step_entry at `step_gradient` (P for d > 0, else
`r.grad`); wd = WEIGHT_DECAY_EQUILIBRIUM(ratio, lr) with ratio 1 (radius "update") or min(mu - sigma, 1): a function of
lr and static data. Nothing reads k, the argmin step, `Orders.first`, K_S or a window. QED.

(b) answered: EXTREMES suffice. The trajectory enters P only as the states S_k(P) the extreme is evaluated at.
`Orders.first`, `PEAK_STEP_ONSET`, TRAINED_ALIGNMENT, windows (spec v3 tasks 5, 6, 7) never reach a coefficient except
through the reachable set (Thm 8).

### Thm 2 (collapse of the recurrence at degree 0)

Let D0 = trained parameters of degree 0 whose eps is inert or satisfies eps <= every reading it meets in the undamped
run (both brackets, layers, `_damps_nothing`). If every trained parameter in the cone of p is in D0 (cone: parameters
that can change a coordinate Gamma_p reads) then S_k is a function of tau and k alone: grown_k[q] = hi_q if tau_q <= k
(tau_q = `on.moved[q]`), else its init; coherence coordinate c is hi iff tau_c <= k in the aligned bracket, lo always in
the unaligned one; for k > max finite tau, S_k = steady (aligned: TRAINING; unaligned: INIT at steady growth).
Hence R_p has at most 2(L+1) distinct arguments, and the damped recurrence equals the undamped one.

Proof, induction on k. Base: theta_0, all low. Step: reading of q at step k is masked to None unless `on.update[q] <= k`
(`_recurrence` :1228). By the induction hypothesis the damped and undamped states agree up to k-1, so q's reading g is
a reading the eps was sized from, hence eps <= g, the damped branch of `_step_order` is not entered, and update = mu + (g
- sized)*0 = mu_q. By H2, `after` = hi_q. `stepping` parameters get mu by :1236-1238. Before the onset update is None and
grown stays. Overstep-free since update = mu = steady["update"]. QED. (No claim about the fixed-point iteration count:
`k >= fixed_start + round_limit` never triggers; `converged` is then true at k = max tau + 1.)

Consequence: for such p the per-step order recurrence computes nothing a static pass over the <= L+1 onset-indexed states
does not; k never appears except through the order of the tau's. This is the content of the question's (c) for d = 0.

### Thm 3 (box enclosure; soundness with no recurrence)

Under H0, H1: every state S_k lies in [S_0, S_inf] (grown nondecreasing, <= hi by H1; coherence between lo and hi).
For Gamma_p with Jordan split Phi (the rule-by-rule split #670 evaluates as `low=`/`fell=`): with a = S_0, b = S_inf,

  Phi_p(a, b) <= Gamma_p(S_k) <= Phi_p(b, a)   for every k and both brackets.

Proof: Phi(a,b) <= Phi(x,b) <= Phi(x,x) = Gamma(x) <= Phi(x,a) <= Phi(b,a) by the two monotonicities, x in [a,b]. QED.
Corollary 3a (eps): eps_box = Phi_lo(p) (min with the layer/slice readings) is <= every reading of every trajectory in
the box, so it damps no step: sound at d = 0 for ALL transients, whatever K_S, windows, step order, even for over-read
(upper-only) states, as long as the upper end b of the falling coordinates is an upper bound of the true state (this
is what "upper-only readings are never sized at" needs: evaluate the falling coordinates at the over-read state and the
rising ones at S_0, never the read value). Corollary 3b (SGD): P_box = Phi_up(p) v E2 is a stable peak: by induction
S_{k-1} in the box gives G_k <= P_box, so u_k <= mu and S_k in the box; any engine round raises P to a reading taken at a
box state, so P_t <= P_box at every round (upper bound for `peak_gradients`; termination not proved, section 7).
Two evaluations per parameter (Phi_lo, Phi_up), no per-step order.

### Thm 4 (exactness of the corners and of the two-state shortcut; (c))

(i) Sign-coherent (no coordinate in both Rise_p and Fall_p) and reachable corner. Upper: if max over Rise_p of tau <
min over Fall_p of tau, the state of step k in (max_R tau, min_F tau] has every rising coordinate high and every falling
one low (aligned bracket for coherence coordinates), so M_p = Phi_up exactly (and f_p <= k is automatic when the
rising coordinates are the ones that make Gamma nonzero). Lower: if max over Fall_p of tau < min over Rise_p of tau,
m_p = Phi_lo exactly. (Unreachable corner: the box bound is strict above/below the chain, witness G1; same coordinate
in both signs: the corner needs x high and low at once, strict, the interval dependency problem.)
(ii) One-sided gradients. Rise-only (Fall_p empty): along each bracket the readings are nondecreasing in k, so
M_p = E2 (steady, TRAINING) and m_p = the unaligned reading at k = f_p, which is E0 if f_p = 1 (state S_0, INIT coherence)
and otherwise one onset-indexed state S_{f_p - 1}. Fall-only: m_p = E2 and M_p = the unaligned reading at k = f_p (E0 if
f_p = 1). Proof: monotone along the monotone paths of the two brackets (aligned: all coordinates rise with k;
unaligned: growth only, coherence at lo, which is the extreme for either sign); the unaligned path dominates / is
dominated by the aligned one at equal k on the coherence coordinates according to the sign. QED.
(iii) The two steady readings do not suffice, in either direction:
  - G2 (peak corner reachable, B1's C2): M_p is the corner, strictly above max(E0, E1, E2). Two-endpoint max is unsound.
  - Rise-only with f_p = 1: m_p = E0, which is E1 only when no coordinate has lo < hi (growth is order-inert).
    The engine's master gets E0 = E1 by `plain`; it is correct exactly on inert coordinates.
(iv) Cost in conservatism of the recurrence-free box bound: G1 below.

### Thm 5 ((d): can a transient raise a coefficient?)

Let c^ss be the coefficient computed from the steady-only readings {E1, E2, layer, slice} (no step readings, P = E2).
(i) Sized eps: eps = min(c^ss readings, step readings) <= eps^ss. Never raised. (ii) SGD: P = max(E2, step maxima) >=
E2 and step_entry is nondecreasing in g at d > 0, so lr = mu - step_entry(P) <= lr^ss. Never raised. (iii) wd: with
ratio 1, wd = 2*ratio - lr gives exponent -lr: wd RISES by exactly what lr falls; the product lr*wd (the quantity the
rule keeps constant: decay the size of the update) is transient-free. With radius "init" ratio = min(mu - sigma, 1):
also lr-independent. (iv) The only transient RAISE of eps: the unsized fallback. `eps_readings` returns None for
the whole group when a reading is refused / the recurrence is cut or not bracketed (:3714-3715, `size_eps` returns
`names`), and eps stays at the training gradient E2 >= the sized value, `EPS_DAMPED_ONSET` stated, the group may
damp steps. A recurrence-free Phi_lo cannot refuse for a transient reason: it removes this global failure mode
(it can refuse only on a static rule requirement). A falling step: eps stays size = E2 or is unsized = E2: no value
moves, only the boolean. Proof of (i)-(iii): `mono_min` of a superset of readings; P a max of a superset on the
nondecreasing lattice; arithmetic of the two formulas above. QED.

### Thm 6 (SGD, d > 0: when the recurrence is needed)

Gamma_p nondecreasing in all coordinates (Fall_p empty, incl. coherence): P = E2, exactly and least (Thm 4 ii; H1 holds
for all k because every state <= S_inf; and no stable P < E2 if the steady state is reached: its update would be
mu + (E2 - P) > mu). 30 of the 32 sgd golden sections have P = train, consistent (A2; not run).
Fall-only: P = max(E2, E0) exactly and least when f_p = 1: step 1 is at S_0 whatever P. For f_p > 1 the reading state
S_{f_p - 1}(P) depends on upstream SGD partial growth u_j = mu + (G_j - P_j) < mu: needs the (onset-level)
recurrence; the box value M_p is a sound ceiling.
Mixed with a reachable sign-coherent peak corner (G2): P = Phi_up, no recurrence needed provided the corner's feeders
all grow fully (u = mu), e.g. a feeder with G_1 = P_1. Otherwise partial growth (tier 3).
Stable P exists whenever the box ceiling is finite (Cor 3b), so the engine's "no stable peak" refusal is NOT an
instability result: it is the round limit or a refused intermediate state (`InvalidState`/`NoLimit`).

### Thm 7 (falling steps, d < 0)

Matched memory (Kronecker: `every == 1` and (beta1 = 0 or beta2 > 0)): update <= C_m * cap <= mu*const for all g with
eps = size, so no transient fact enters: only the boolean m_p >= size (a lower extreme, Thm 3/4) for sizing, and if
false eps = E2 anyway (no coefficient moves). Unmatched: update = mu + (G_max - eps_at): Overstep iff M_p not <= size
on some ray, an UPPER extreme. By Thm 3 it is implied by Phi_up not <= size (sound refusal, may over-refuse), exact
under Thm 4. Hence the new #670 refusal is again an extreme, not a trajectory fact.

### Thm 8 (K_S, windows, exact eps leader orders; the planned work)

K_S / windows prune the reachable pairs (state, coherence) or replace tau by an interval [tau-, tau+]: the reachable
set becomes a union of chains, the corner test of Thm 4 reads "possibly reachable iff max_R tau- < min_F tau+". They
can only (i) raise m_p (fewer states in the min) and (ii) lower M_p (never below E2). So they can move a
coefficient, but only an eps (up) or an SGD lr (up, bounded by the steady-only one), never in the unsound direction;
they are never needed for soundness (Cor 3a). They move eps exactly when m_p is attained at a coherence-lo state at
k >= 2 that K_S certifies is aligned. Caution: the engine's `other`-scale reading (INIT coherence at steady growth, "a
state at no one time", :3724) is in the min regardless of recurrence; pruning it is a separate premise. "Exact eps
leader order below every reading" (task 3b) moves eps DOWN only where the reading it replaces is upper-only: the
sound lower bound for such a state is Phi_lo with falling coordinates at the over-read state (Cor 3a).

## 3. Answers to (a)-(e) in one place

(a) table of Thm 1. (b) extremes. (c) Not from "static zeros + two steady readings" (G2); yes from static zeros +
onset-indexed state evaluations at degree 0 (Thm 2), and from two mixed-corner evaluations as a sound bound (Thm 3),
exact on the decidable reachable/sign-coherent class (Thm 4). G1 shows the box bound sizes differently. (d) Thm 5.
(e) section 5.

## 4. The transient-relevant class and its decision procedure

Input: graph, optimizer, derivation. Static data: onset indices (`onset(...)`), each trained parameter's d_p and
damping degree, matched_memory, and each primitive rule's input sign pattern (falling inputs: #670 `falls`).

For each trained parameter p:
1. Class by degree: Z (d = 0, eps inert), E (d = 0, damped), G (d > 0), F (d < 0).
2. Cone K_p: trained parameters whose growth/coherence coordinate lies in Rise_p u Fall_p (graph reachability).
3. Mode of K_p: "full" if every q in K_p is d = 0 (inert eps, or eps sized below its readings), "partial" otherwise
   (an SGD, falling or still-damped / unsized member: its step can be < mu, states leave the two-valued chain).
4. Tier:
   - Tier 0, transient-free: Z; G with Rise-only and no unsigned coordinate (P = E2); F matched with Rise-only (boolean
     decided by E2 <= readings); E with Fall-only (m_p = E2, needs no step reading).
   - Tier 1, endpoint (no recurrence, no onset chain): E with Rise-only and f_p = 1: m_p = E0 (+ E1, E2 redundant);
     G Fall-only and f_p = 1: P = E0 v E2; E Fall-only: E2.
   - Tier 2, onset-indexed (mode "full", mixed or f_p > 1): evaluate Gamma_p at the <= L+1 states S_0..S_L of Thm 2,
     both brackets; shortcut to ONE mixed-corner evaluation when sign-coherent and the corner test of Thm 4(i) passes;
     fall back to the box bound (sound, over-sizes) when the test fails and exactness is not required.
   - Tier 3, recurrence (mode "partial"): the per-step order recurrence over onset levels (G with f_p > 1 or mixed
     unreachable corner; E/F in the cone of an SGD or damped parameter; the unsized-eps damped re-check of `size_eps`).
5. Refusal bits: intermediate-state requirement violations (`InvalidState`, `NoLimit`) are universal statements over
   the chain: sound check = requirement at the box corners (refuses more), exact = at the Tier-2 states; Overstep: only
   tiers G, F-unmatched (Thm 6, 7); d = 0 never.

Expected content of the class on the shipped zoo (A2, by hand): every Adam / Muon / hyperp / nGPT parameter is Z or E,
chain-exact at tier 1-2; the SGD parameters with P != E2 are exactly those with a falling coordinate: the golden's 10
rows (readout_stack_final_norm, attnres depth_half). Release models (Adam / Muon, no SGD, no falling step): tiers 0-2
only, so the transient recurrence is needed for them only as a Tier-2 static evaluation. Not verified by a run.

## 5. Hypotheses, each [N] necessary (witness) or [S] sufficient

| hypothesis | status | witness / note |
|---|---|---|
| d = 0 steps are bounded by mu: bias-corrected filters with beta2 >= beta1^2 (C_m = (1-b1)/sqrt(1-b2) / sqrt(1 - b1^2/b2)) | [N] for "u <= mu at every step" | B1 C4: (b1, b2) = (0.9, 0.5): exceeds mu by n^(0.696 a) over ~ln n steps; the recurrence, fixed steps, never sees it; `calculus` states no beta2 >= beta1^2 except in the response scope. Constants C_m, H^(1/2) at hybrid memory are order-invisible and excluded here. |
| `below_damping_degree` >= 0 | [S] | Grafted's sum not excluded negative (A1): UNKNOWN. |
| eps at or below every reading, d = 0 (Thm 2) | [N] | eps above a reading damps that step: u < mu, states leave the chain (tier 3); this is `EPS_DAMPED_ONSET`. |
| d < 0: eps = size and every reading >= size | [N] | B1 C3: eps below size by n^(-1/2) gives a peak n^(1/2) over mu. |
| d < 0: matched memory | [N] | B1 C1: Shampoo2 `every = 10`, stale root: n^(1/2) over (also beta2 = 0 variants). Hybrid memory H^(1/2): unhandled constant. |
| H0 mixed-monotone rules, generic constants (no critical cancellation; sums h - h) | [N] | B1 C5: a_1 = a_0 + Delta with c = -1 gives a gradient 1/|1+c| outside the box; only generic base constants. Envelope rules min(u up, v down): enclosed by the Jordan split (Thm 3), but NOT by endpoint evaluation of the rule (B1 sec 5, #670 `BOX_CORNER_PEAK` scope): the split inside the min is an obligation on the implementation. |
| H1 (u <= mu for all k) | [N] | B1 C2: training-sized SGD (P = E2) at step 2 gives u = d^(-1/2) > mu = d^(-1): the box is left. Repaired exactly by taking P at the corner (Thm 6): H1 holds AFTER sizing. |
| H2 (one undamped step reaches hi) | [S] | master's `plain` test compares grown to `scales.grown`; zero-init with `grown_starts` not re-derived. |
| onset indices exact (Z analysis sound; None = never) | [S] | windows: union of chains (Thm 8). |
| all of cone is degree-0 undamped (tier 2 exactness) | [S] | else partial growth: any SGD upstream parameter with G_1 < P_1 changes the state an Adam parameter's gradient is read at (G1 with V under SGD sized above its step-1 gradient). |
| sign-coherent rule (exactness of the corner) | [S] | same parameter feeding numerator and divisor (norm of a sum it also feeds): corner unreachable by construction. |
| alignment monotone in coherence per rule | [S] | behind a normaliser the unaligned reading can be the larger (`_peak_onset` comment): the coherence coordinate is then falling there; the sign pattern, not the aligned/unaligned label, decides. |
| fixed betas, fixed T, width-only axis | [S] | SDE factors, depth-window constants, heavy-ball accumulation with memory growing with width (B1 iii, unconstructed) outside this order-level theorem. |

Out of scope of the theorem, consistent with it: B2's W-B1 (LLN-dead seed: the intended limit never forms at any fixed
T) is a statement about nontriviality, not a coefficient; no coefficient fixes it (B2 table), and no extreme computed
here sees it. The relevance theorem says what the engine's coefficients depend on; it does not say transfer holds.

## 6. Witness graphs (exponent level, by hand)

G1 (corner unreachable: recurrence-free box bound sizes differently; (c)). x in R^n, entries Theta(1); a = W x, W n x n
with std n^-1 (a_0 entries n^(-1/2), grown Theta(1) at the muP Adam / SGD lr n^-1); h = RMSNorm(a); output V h with V
1 x n, std n^(-3/2) (grown n^-1: lr n^-1 > init); loss with delta = Theta(1). Gradient of W's entry: x_j * delta *
V_i / rms(a): numerator V (Rise, tau_V = 1: grad V = h delta nonzero at init), divisor rms(a) (Fall via W, tau_W = 1: its
gradient is nonzero at init because V_0 != 0). States: S_0: n^(-3/2)/n^(-1/2) = n^-1; S_inf: n^-1/1 = n^-1; chain of
Adam (u = mu at step 1 for both) is {S_0, S_inf}: m_W = M_W = n^-1 = E2. Box: Phi_lo = n^(-3/2)/1 = n^(-3/2),
Phi_up = n^-1/n^(-1/2) = n^(-1/2); corner test: max_F tau = 1 is not < min_R tau = 1, upper likewise: unreachable
(coordinates tie). Recurrence-free results: Adam eps n^(-3/2) (flagged `EPS_BELOW_TRAINED_GRADIENT`) against n^-1 from
the chain; SGD P_box = n^(-1/2) against P = n^-1 (lr lower by n^(-1/2), `NotMaximal`). Sound, not exact. Tie broken by
delaying V (zero-init V: tau_V = 1, tau_W = 2) is G2.
G2 (B1's C2 in this notation): same graph with V zero-init, SGD or Adam. tau_V = 1 < tau_W = 2: upper corner reachable
at step 2, M_W = Phi_up = n^(-1/2) = d^(1/2) in B1's units; max(E0 = None, E1, E2) = n^-1. The corner is exact (Thm 4).
Master misses it (by reading, B1); #670's box catches it.
G3 (dip corner, stylised, not shown realisable by a Tensor-Programs network): divisor feeder W with tau_W = 1 through a
small nonzero numerator N_0 = n^(-3/2); numerator growth through a gate g behind a zero-init chain q1 -> q2 -> g
(tau = 1, 2, 3), N_inf = n^-1. Step 2: (N_0, D grown) = n^(-3/2) < min(E0, E2) = n^-1. Phi_lo is exact (max_F tau = 1 <
min_R tau = 3) and the two-state sizing (n^-1) damps steps 2-3 by n^(-1/2). B1's attempt to build a dip failed; I have no
realisation either (the parallel delayed gate must keep W's gradient nonzero at init): flagged unproved.

## 7. Not proved / open

1. Termination and leastness of the `peak_gradients` ascent in general (P59 Q5): only the ceiling P_box (Cor 3b), exact
   leastness in the one-sided cases (Thm 6).
2. That every shipped primitive rule has a Jordan split with the sign pattern the engine records (esp. min-envelope
   and damping-min rules, softmax / attention, cancellation sites); #670's `falls` is not audited here. Thm 3 needs it.
3. Realisability of G3 and of any genuine dip corner; whether intermediate-state requirement violations (mixed
   requirements) occur in a shipped model.
4. Graft `below_damping_degree` sign; hybrid-memory H^(1/2) and ln n windows (C4) as order-level facts.
5. The damped fixed point (tier 3 with unsized eps): existence, uniqueness, relation to `size_eps`'s final re-check.
6. Per-layer / per-slice readings (earliest-layer copies, `parts.slice_steps`) have their own chains; treated as extra
   static readings, their onset structure not analysed.
7. The claim E0 = E1 on master (`plain` shortcut) and the golden-level predictions of section 4 are by reading only.
8. Heavy-ball accumulation when the exceeding gradient lasts a number of steps growing with width (B1 iii) and the
   batch-axis same-batch vs fresh-batch alignment (B1 v): not covered; the SDE factors are outside this theorem.
9. Whether `plain` should drop for any nonzero-init parameter with lo < hi (the master-side fix implied by G2); that is an
   engine change, not asserted here.
