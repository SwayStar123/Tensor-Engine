# D_B: an interval-tropical recurrence calculus for the optimizer state (designer B, state-machine first)

Master c2b094b52a; #670 = origin/cl-p448-interval-upper. Nothing was run; everything is by reading. Labels: QUOTED (path:line),
PROVED (argument given), CONJECTURE. "RESULT" = `origin/pro-answers:results/research/transient_irrelevance/RESULT.md`;
"C2/C4" = the census files here. Findings in section 7 are unexecuted suspicions.

## 0. Thesis in six lines

1. The onset recurrence, eps sizing, the SGD peak and the staircase cases are four readings of ONE object: a finite state
   machine over exponent intervals, stepped by one operator Psi, read through a min (eps), a max (peak) and a fixed-point flag.
2. The Python rule evaluation F (`solve.state`, solve.py:8098-8127) cannot enter the core. It enters as certificate FACTS:
   "F at this state returned this reading". The core checks everything above F (the recurrence, the min, the max, the
   closure, the collapse conditions, the direction of transients), never F itself. This is exactly the shape of
   `Core/Cert.lean`: replay what is a rule, report what is "decided by the engine's Python" (QUOTED Cert.lean:27-31, `decided`).
3. The Python recurrence stays, but only as an untrusted FINDER of ~45 lines; every special reading becomes an index, a
   field of Psi, or an interval end. Soundness moves into Lean; finder bugs become "uncertified", not unsound.
4. The staircase collapse needs NO slope structure of F (point states, only point facts). Slope signs (the mixed-monotone
   embedding) are needed only outside the collapse class, i.e. for #670's box and for fixed points beyond K+1.
5. Karp is a finder. The core checks a primal certificate (fixed point + parent ranks, or a Collatz-Wielandt vector for
   fractional slopes) or a dual one (a positive cycle). It never iterates F.
6. Two-timescale: the flag ALIVE(K) vs not-alive is decided in the same calculus (L). The window's length, and
   "windowed vs dead", needs second-order (derivative) rules the engine does not have: not decided (U). Delete the window code.

## 1. Definition

### 1.1 Scalars
Lambda = `Scale` of `Core/Scale.lean` (max over groups of min of monomials, ordered on every ray; QUOTED Scale.lean:1-8) plus a
bottom `none` (the engine's `None`: exactly zero / absent). Present core operations: `le`, `witness`, `max` (= `f ++ g`), `add`
(QUOTED Scale.lean:40-46). ONE new operation is needed: `min f g := f.flatMap (F => g.map (H => F ++ H))` (a group per pair, the
monomials concatenated), the same distribution `exponents.mono_min` performs (QUOTED exponents.py:628-636).
PROVED: `atOn (min f g) = Min.min (atOn f) (atOn g)` on every ray (min of maxes distributes over max of mins). Also needed:
`equiv f g := le f g && le g f` (two core calls; Python's `==` on normal forms is not the same decision and is not used for flags).

### 1.2 Index set and state
I = (trained parameter p, copy c, bracket b), c in {representative, earliest layer, ...}, b in {aligned, unaligned}. Copies and
brackets are plain indices (section 4, readings 1-2); nothing in the operator mentions "earliest" or "aligned".
Per i the state is x_i = (lo, hi) in Lambda_bot^2 (the grown order of the accumulated update) and h_i = (lo, hi) (the history
max of the gradient). Start: x = h = (bot, bot). `attained(x_i)` is `equiv lo hi`. #670's six dicts (`grown`, `early`, `history`,
`history_upper`, `attained`, `attained_early`; onset.py(670):1388-1409) are exactly (x_lo, x_hi, h_lo, h_hi): `attained` IS the
lo end (the best attained update), `upper` IS "lo != hi" (CONJECTURE that no semantic is lost; the engine's `upper` is
computed by reachability, `_upper_reads`, not by evaluating both ends, so the interval version can only be sharper).

### 1.3 The step operator Psi_k (one round = one rule evaluation at an interval state)
```
g   = G_k(x)                      # F, black box: gradient order per i, as an interval (g_lo, g_hi); bot before onset tau_i
h'  = (max(h.lo, g.lo), max(h.hi, g.hi))
u   = U_i(g, h')                  # the step: nondecreasing in g in every shipped case (below)
x'  = (max(x.lo, u.lo), max(x.hi, u.hi))      # the self-loop of weight 0: grown never falls
```
U_i(g, h) (QUOTED onset.py:892-905; 670: 913-938) is one piecewise-linear function with the descriptor data (d = `noise_powers`,
delta = `below_damping_degree`, matched = `matched_memory`, eps_i, sized_by P_i):
- d >= 0, undamped region: mu + (max(g,h) - P) d (history only where delta is None or >= 0, 670:930).
- eps present and g below eps: mu + (max(g,eps) - P) d + (g - max(g,eps)) delta (a MIN: g - max(g,eps) = min(g - eps, 0)).
- d < 0 (falling): matched memory: the constant cap = mu + (eps - P) d; else cap + max(g,h) - eps (Thm O10.1(i)).
- a stepping parameter (`steps_at_zero_gradient`) with g = bot after its onset: mu (a constant source; onset.py:1246-1248).
U is nondecreasing in g in all the above (the falling step is read at its cap precisely so that it is). So U is a tropical RATIONAL
function (max-plus with one min), not max-plus linear: the damped/undamped dichotomy (`_damps_nothing`, onset.py:917-935) is the
statement "the min branch is inactive", i.e. eps <= every reading, checked by `le` (section 3, T2).
The coherence version v(k) (INIT at k = 1, TRAINING after in the aligned bracket, INIT throughout in the unaligned one;
onset.py:~1227) is a step-indexed parameter of G_k: the operator is TIME-INDEXED by v, which is a certificate field (section 4, reading 3).

### 1.4 Mixed-monotone embedding (where F has negative slopes)
G is not monotone in x: a normaliser divides by its input (C2 section 4). Write G's argument as (x_up, x_dn), nondecreasing
in x_up, nonincreasing in x_dn (a per-(op, input) SIGN pattern s in {+, -, 0, mixed}). Then
`G(B) = [G(x.lo on +, x.hi on -), G(x.hi on +, x.lo on -)]` encloses {G(x) : x in B} (PROVED, standard Moore/Tarski inclusion
isotonicity, composed op by op), and Psi on the information order (lo up, hi down is "more informative") is MONOTONE (PROVED:
each end is nondecreasing in its own end and nonincreasing in the other). For a rule with a `mixed` input, its largest value over
the box is at a corner ONLY IF the rule is convex (max-plus, no min) in that input (P448 Lemma 0, QUOTED C2 section 2 item 15);
then the corners are 2^{#mixed inputs}, not 2^{#free inputs} as #670's `_corners` enumerates (solve.py(670) `_corners`, ~10190).
At a POINT state (lo = hi) the embedding collapses to F itself: PROVED, no loss. So the collapse class pays nothing.
The sign pattern and convexity are read from the rule language: `Expr` has `sub`, `maxOf`, `ite`, `case` as the only places a
sign flips or a min appears (QUOTED Rules/Lang.lean:53-92); a syntactic analysis `signs : Expr -> input -> Sign` and
`convexIn : Expr -> inputs -> Bool` replaces #670's PROBES (`_falls`, `_boxed` centre check). CONJECTURE: sound for the
shipped generated rules (`Rules/Gen.lean`), with `Cond`/`ite` conservative (`mixed`).

### 1.5 The eps operator (a min) and the peak operator (a max)
For parameter p, the family R_p of readings (the enumerated `EpsReading`s: gradient scale, slice, layer, step, bracket;
solve.py:3719-3796, 3734) with interval values r = (r.lo, r.hi):
- `eps_p := min over r in R_p of r.lo` (core `min`). Sound: r.lo <= every true reading it encloses, so the sized eps damps
  nothing. `attained(eps_p)` iff some r with r.lo equiv eps_p has r.lo equiv r.hi. A `loose` eps (#670 `size_eps`, `EpsReading.upper`)
  is exactly `not attained`.
- `P_p := max(training_p, max over r of r.hi)`; lr = mu - P. Sound iff stable: every step's `u.hi <= mu` (`le`).
Both are the tropical product / sum over the SAME reading family; they differ only in which interval end and which semiring
direction. Exactly zero readings (None) refuse (QUOTED solve.py:3800-3830: `any(g is None ...)` -> unsized).

### 1.6 Fixed point and decision
The finder iterates Psi from x_0; a run is DECIDED when a certificate of one of three kinds checks (section 3, T5-T7):
- STAIRCASE (collapse class): states are the static staircase sigma_0..sigma_K, closure at K+1.
- LFP (general): a state x* with Psi(x*) = x*, plus a witness it is the least fixed point above x_0.
- BOX (tier 3): an invariant box B, Psi(B) subset B, giving a sound one-shot enclosure of every reading at every step.
- DIVERGES: a cycle of positive weight (a refusal that names its cycle).
Status of a run is three-valued, not today's `first is None` (which conflates dead, cut and refused; QUOTED RESULT section 4):
ALIVE(K) | DEAD | UNKNOWN.

## 2. The certificate: where F sits and what the core checks

### 2.1 F is a fact generator
F(sigma) at a state is a composition of per-op rule calls (`solve._sweep` forward and change, `_backward`, `_param_grads`,
`read_states`; solve.py:8098-8127) plus Python glue (max over stream blocks and layers, `_mean_scales`, the zero-limit machinery
`_forward_at`, onset.py:977-1001). The core cannot run it. Three trust tiers per reading, same ladder as `Cert`:
1. PY (stage 1): value supplied; reported as `decided (rule evaluation by the engine)`. The coefficient is "certified given
   F's values". This alone already proves recurrence consistency, min/max, closure, collapse, direction.
2. REPLAY (stage 2): the per-op calls are replayed by `Cert.replay` with the state's values in the `grown`/`mu`/`sigma` fields
   (QUOTED Cert.lean:123 `dollar := [xs, dxs, sigma, mu, grown, deviations]`; Lang.lean:20 `Var.grown`). CONJECTURE: no new
   rule machinery, only a call per op per state, because the rule language already reads the state through `ParamScales`.
3. GLUE in Lean (stage 3+): block/layer max, mean scales, zeta limits become rules; `vanish` (QUOTED Api.lean:11) already decides
   the zero set that the zeta machinery needs.
Everything in tier 1 is tested today only by conformance tests; the calculus does not weaken that, and shrinks what is trusted
to "F at the listed states", not "the recurrence".

### 2.2 What the Python emitter writes (new lines of the `timecert` request; one block per derivation)
```
tdesc  <p> <degree> <damped|-> <matched 0|1> <eps 0|1> <stepping 0|1>      # stage 1: trusted descriptor; stage 2: from `xf`
tonset <q> <tau|-> <parent|->                                               # static onset step, parent pointer (BFS cert)
tver   <b> <k> <init|trained>                                               # the coherence version of step k
tstate <b> <k> <p> <c> <x.lo|-> <x.hi|->                                    # state sigma_{k-1} that step k reads (k = 1 .. J+1)
tread  <id> <b> <k> <p> <c> <label> <g.lo|-> <g.hi|-> <origin PY|replay N>  # F's reading at that state; label = the EpsReading labels
tslope <op> <input> <+|-|0|mixed> <convex 0|1>                              # sign split, only where a box is used
teps   <p> <size> <argmin id>                                               # the claimed min and the reading achieving it
tpeak  <p> <P> <argmax id>
tclose <b> <J>                                                              # Psi(c_J) = c_J
tfix   <b> <i> <parent> <rank>  |  tcw <i> <v_i>                            # LFP witness: parents and ranks, or a CW vector
tbox   <j> <p> <c> <lo> <hi>                                                # an invariant box (tier 3)
tflag  <p> alive <K> | dead | unknown <why>                                 # the claimed three-valued status
```
The ids make each reading's provenance addressable; the existing `EpsReading` labels (QUOTED solve.py:3719) already carry
`scale`, `step`, `bracket`, `slice`, `earliest`.

### 2.3 What the Lean checker verifies, row by row
For each parameter p with an eps or an SGD lr, and each bracket/copy:
(a) TRANSITION: for each k, `x_k = Psi-step(x_{k-1}; g_k)` using the CLAIMED readings g_k as inputs (arithmetic on scales:
    `max`, `add`, `min`, `le`). This is the recurrence, checked without evaluating F.
(b) CLOSURE: `Psi(c_J) = c_J` with the reading at step J+1 (the "bracketed/converged" bit; replaces `after == grown`, onset.py:1269).
(c) EPS: `eps_p equiv min_r r.lo` and the argmin id's reading `equiv eps_p`; every reading non-bot (exactly zero refuses).
(d) PEAK: `P_p equiv max(...)`; stability `u.hi <= mu` at every step; no Overstep (`Overstep`, onset.py:1089-1097, becomes a failed row).
(e) COLLAPSE (if requested): H1-H5 (T3) and `tstate` equals the staircase built from `tonset` and mu alone.
(f) FLAGS: attained/loose/dead/alive as defined in 1.5 and T7.
The report is per coefficient (certified | uncertified: first rejected row), as `Cert.report` does (QUOTED Cert.lean:1039); credit
kinds follow from what is certified. Items resting on PY readings are listed as `decided`, never hidden.

## 3. Soundness theorems the checker needs (statements; proofs in `Proofs/Core/Time.lean`)

Model for all of them: an ABSTRACT run is a map F_k (any function of the step and the interval state, the black box), U as in
1.3, and the recurrence s_k = Psi_k(s_{k-1}) with s_0 = start. Hypotheses on F are listed per theorem and are exactly the
certificate rows that discharge them.

T1 (trajectory consistency). If a finite list c_0..c_J satisfies c_0 = start, and for each k <= J+1 the claimed reading g_k
equals F_k(c_{k-1}) (point fact, lo = hi), and c_k = Psi-step(c_{k-1}; g_k), and c_{J+1} = c_J, and F_k = F_{J+1} for k > J+1
(rule version and onset masks stable: tau_max <= J), then the true run is s_k = c_{min(k,J)} for every k, converges at J, and
each reading the run ever meets is some g_k. PROVED: induction on k; the point facts are all the hypotheses used.

T2 (eps by min; direction, Cor A1). Under T1, for every i let R_i be the claimed readings plus the steady ones, eps_i = min R_i.
Then (i) eps_i <= every reading of the true run, hence U's min branch is inactive at every step (damped run = undamped run,
`_damps_nothing`), for a step of degree 0 each update is exactly mu; (ii) eps_i <= eps_i^steady (the min over a superset) and
P_i >= P_i^steady, i.e. transients only lower a sized eps and raise an SGD peak (lr = mu - P lowers), RESULT Cor A1
(QUOTED RESULT section 3); (iii) the only way a transient raises a coefficient is the UNSIZED fallback to the training gradient:
the checker must flag `unsized` as outside T2 (it is group-wide, RESULT section 3 Cor A1). PROVED (i, ii: monotonicity of min and
max; the checker's `le` rows are the proof obligations).

T3 (staircase collapse as certificate conditions). Hypotheses, each one a row type:
- H1 [N]: every trained q in the cone of p has `degree = 0` and (`damped` >= 0 or none) in its descriptor. Cone = reachability over
  the cert's op graph (`GOp.ins`, Cert.lean:48-58). Needs `StepDesc` in the core (section 6) or a trusted `tdesc` line.
- H2 [N]: every eps of the derivation is sized (a `teps` row with an argmin, no bot reading) and `tclose` holds in both brackets.
  Per derivation, not per cone (RESULT H2).
- H3 [S]: `tonset` is the least solution of the onset system: for each q finite, `tau_q = 1 + tau_parent` (or the stepping/zero-set
  base case from the core's existing `vanish`) and no smaller step satisfies the system. PROVED shortest-path certificate:
  potentials plus parent pointers. A Boolean/ N-valued instance of the SAME max-plus operator (min-plus here).
- H4 [N run-long]: Adam beta2 >= beta1^2 or beta1 = 0: STAYS a stated schedule premise unless the clock exponents are certificate
  data (then `le` on them); not a time-axis decision of this calculus.
- H5 [N]: a stepping parameter has eps <= lambda |W|: ONE `le` between two scales both present in the certificate (checkable);
  today stated (`ZERO_PRODUCTS`).
Conclusion: `tstate` equals sigma_k = {q at mu_q if tau_q <= k else init}, built from `tonset` and mu ONLY, the readings g_k are
F(sigma_{k-1}), every update is mu from tau_q (no Overstep), the run closes at K+1, and eps_p is attained. PROVED by RESULT's
Theorem A (QUOTED RESULT section 3, "P1a Thm 1, P1b Thm 2, R_adv C1") whose induction is T1 plus U's min branch being
inactive; here the induction's only non-arithmetic input is the point fact g_k = F(sigma_{k-1}). The checker rebuilds the
staircase itself, so a `tstate` that is not the staircase fails row (e). Caveat QUOTED RESULT: a theorem about the engine's exponent
model; real-training soundness also rests on H4, H5 and the `Grafted` sign.

T4 (interval enclosure; tier 3). Hypotheses: (a) U nondecreasing in g (descriptor rows); (b) the `tslope` pattern is sound for G
and `convex` holds on its mixed inputs (stage 1: `decided`; stage 3: `Expr.signs` soundness, section 6); (c) boxes B_j with
c_0 in B_0, Psi(B_j) subset B_{j+1}, and B_J invariant (`Psi(B_J) subset B_J`, row type `tbox`). Conclusion: s_k in B_{min(k,J)} for
all k; every reading the true run meets lies in [G-(B_j), G+(B_j)]; eps := min G-(B_j) is sound (damps nothing); P := max G+(B_j)
is stable; `attained` iff lo equiv hi. PROVED (Moore inclusion + induction). Generalises T1 (points) and #670's box (one invariant box
[init, mu]); with B = [sigma_0, mu] it is RESULT's Theorem B enclosure, in ONE reading pair instead of a recurrence.
Exactness (RESULT section 3, Thm B): the box is exact when no gradient coordinate is of both signs and max tau(rising) <
min tau(falling) (P1b Thm 4): there the trajectory is points, i.e. T1 applies.

T5 (round bound; integer slopes). Hypotheses: the active affine part of Psi has slopes in {0,1} (a max-plus linear system on N
state variables with the self-loop). Conclusion: the iterates are nondecreasing and either some round is a fixed point within N
rounds after the last source (the least fixed point, `Orders.fixed_point`) or there is a cycle of positive weight and the iterates
diverge (then `Overstep` / no stable step). QUOTED C2 section 4 (PROVED there; the engine's `round_limit` is this bound,
onset.py:1214). Certificate form (checkable, no Karp): `tfix` rows give each non-source coordinate a parent j and a rank r_i > r_j
with `x*_i = x*_j + w_ij` and `Psi(x*) <= x*` (the closure row IS the no-positive-cycle proof: x* is a potential). Then Kleene from
x_0 reaches x* in max rank rounds. PROVED (Bellman-Ford with potentials). Divergence certificate: a cycle with total weight > 0
among tight rows. Karp's max cycle mean is the FINDER of that cycle; it is not compiled.

T6 (fractional slopes; Collatz-Wielandt certificate). Hypotheses: Psi is monotone (on the doubled state) with `Psi(x) =
max_pieces (A_p x + b_p)`, A_p >= 0 rational. x* with `Psi(x*) = x*`, x* >= x_0, a tight piece per coordinate with x*_i > x_{0,i}
(rows `tfix` with piece id), and a vector v > 0 with `A_tight v < v` componentwise (rows `tcw`). Then x* is the LEAST fixed point
above x_0 and the iterates converge monotonically up to it. PROVED: any fixed point y with x_0 <= y <= x* has d = x* - y >= 0
with `d <= A_tight d`; with t = max_i d_i / v_i, `d_i <= t (A v)_i < t v_i` forces t = 0 (and the lattice [x_0, x*] is
complete, Psi maps it into itself because Psi(x) >= x, so Knaster-Tarski gives the least one). The census's CONJECTURE (C2 section
4: "LP, Knaster-Tarski") becomes a checkable certificate, no LP in the core. Consequence for the engine: `converged = False`
(onset.py:1273-1275, "no fixed step") splits into `x* certified, reached only asymptotically` (then `first` = None but the fixed
point and the eps are DEFINED: eps = min over iterates, attained at the first reading since the state rises monotonically on
rising reads) and `no certificate` (UNKNOWN). CONJECTURE for the latter claim on non-monotone (normaliser) cones: use T4's box.

T7 (flags). ALIVE(K): T1's trajectory with q at steady from K (K <= max rank). DEAD: an invariant box (T4) with `hi_q` strictly below
q's steady update order on some ray; then for EVERY T the state stays in the box (PROVED by T4's induction), i.e. dead at every
fixed T. UNKNOWN: refused, no certificate, or a cut finder run. PROVED. This is the three-valued flag RESULT section 4 asks for
(`Orders.first` None is not that flag, RESULT Theorem C).

T8 (peak leastness, optional). If every rule on every path into coordinate i's gradient is nondecreasing in every grown input
(the `tslope` rows on that cone are all `+`/`0`), the peak P_i equal to an attained reading on a certified trajectory is the
LARGEST stable lr: any P'_i < P_i oversteps at the first step that reads g_{i,k} > P'_i, because under P' the earlier states are
>= the states under P and G is nondecreasing, so the reading is >= g_{i,k}. PROVED. Without monotonicity (a normaliser upstream),
leastness is NOT claimed: P59 Q5 stands (QUOTED onset.py:1098-1121 docstring "open, P59 Q5"; S3 in C2). The checker therefore
reports `stable` always and `maximal` only on a monotone cone.

T9 (boundedness of the P search, finder side). With lo = sigma_0 (init orders, always sound because grown only rises) and hi = mu,
P_box := max(training, max G+([sigma_0, mu])) is a CLOSED-FORM stable peak (one pair of evaluations), and every P the finder
meets satisfies P <= P_box when the cone is monotone. PROVED for the monotone cone; CONJECTURE otherwise. So `peak_gradients`'
round count `len(tensors) + len(peak) + 1` (onset.py:1109) becomes a proved bound on the monotone cone.

## 4. The 19 special readings (C2 section 2): map and count

A = absorbed by the operator or the state (no field, no premise); F = becomes a certificate field (data the checker reads);
P = stays a premise (a law fact, outside the exponent calculus).

| # | Reading | Where in the calculus | Class |
|---|---|---|---|
| 1 | representative vs earliest layer | copy index c in I; `Orders.layer_grad` rows are `tread` rows; the extremal-copy fact is `Ties`-style (`Core/Ties.lean`) | A |
| 2 | aligned vs unaligned bracket | bracket index b (baseline) or the coherence INTERVAL [init, trained] (stage 2); `rests_on_alignment` = lo != hi at closure; the premise TRAINED_ALIGNMENT stays as the report of that | A (+ premise residue) |
| 3 | INIT at k = 1, TRAINING after | `tver` row per step (time-indexed operator) | F |
| 4 | damped vs undamped step | U's min branch; `_damps_nothing` = "eps <= every reading" = T2(i) | A |
| 5 | zero as a zeta limit | the bottom element of Lambda_bot; the limit machinery stays INSIDE F (`vanish`) | A (state) / F-internal |
| 6 | stepping at zero gradient | U's constant-source case (`stepping` bit of the descriptor) | A |
| 7 | SGD peak loop | peak operator 1.5 + T8/T9; the P search stays a finder loop; `Overstep` = a failed `u.hi <= mu` row | F (`tpeak`, `argmax`) |
| 8 | falling step eps read in undamped run | eps is a PARAMETER of U (always a slot); `damping` flag disappears | A |
| 9 | per-entry / row-slice readings | index of the reading family R_p; `WHOLE_MATRIX_EPS` is a descriptor fact (`row_blocks`) | A |
| 10 | two gradient scales in one eps | index `scale` of R_p | A |
| 11 | open mean / unproven placed reads | reading interval (lo = proven bound, hi = executed); `open_mean` law fact stays | F (+ premise residue) |
| 12 | history-max | state component h with a self-loop | A |
| 13 | falling-step cap, matched memory | U's `d < 0` pieces; `matched` is a descriptor bit (`StepDesc`) | F |
| 14 | upper vs attained | lo equiv hi | A |
| 15 | box / corner read | mixed-monotone embedding with syntactic sign split | A |
| 16 | dropped box | projection to hi ONLY with the stated attainment premise; vacuous in the collapse class (point states) | A (+ premise residue; see finding N4) |
| 17 | singular kink density | a fact about the init law at a kink: an interval INPUT to F (kinked op density) | P |
| 18 | seed attained | the loss seed's lo end (law table `seed_attained`, objectives.py(670):49-64) | P |
| 19 | loose eps | `not attained(eps)` (argmin reading with lo != hi) | A |

Count: A = 13 (1, 2, 4, 5, 6, 8, 9, 10, 12, 14, 15, 16, 19), F = 4 (3, 7, 11, 13), P = 2 (17, 18); 13 + 4 + 2 = 19. Premise residues
carried by absorbed or field items: TRAINED_ALIGNMENT (2), open mean (11), NORMALISER_ATTAINED (16): so the "growing set" of the
owner's worry reduces to TWO law facts that feed F as interval ends plus three reports. The 6 new #670 premises (assumptions.py diff;
C2 section 3) split: INIT_KINK_DENSITY and the seed fact stay (P); NORMALISER_INIT_ATTAINED / _INIT_ROWS / _NO_CANCELLATION /
BOX_CORNER_PEAK / NORMALISER_ATTAINED are attachments chosen by reachability (`_falls_reads`, `_moved_by`): in the calculus they are
`not attained` of a specific interval end, derived (CONJECTURE: they vanish for every parameter whose readings are points, i.e. the
collapse class, which RESULT section 6 already says "are not needed for sizing").

## 5. Two timescales: onset windows, logarithmic onset, "alive from a finite step vs dead at every fixed T"

Level 0 (this calculus): exponents in n at fixed step k (the "fast clock"). The state machine decides what is reached within a
number of rounds independent of n (T5: <= N rounds). Level 1 (what logarithmic onset needs): a cycle whose level-0 weight is
EXACTLY 0 but whose per-step multiplier is 1 + c n^{-sigma}: the deficit closes after ~ (deficit/c) n^{sigma} ln n steps. Algebraically
a lexicographic weight (w_0, w_1) in Q x Q; lexicographic max-plus is a semiring, so the same operator and the same certificates
(T5/T6 with pairs) apply to the EXISTENCE of such a cycle through a dead coordinate.

What is decided:
- (L) ALIVE(K) vs not alive: T1/T5/T7, exactly, from rank certificates. "Dead at every fixed T" is also (L), not (U): T4's invariant box
  gives it for every T at once because the state is trapped (PROVED, T7); the "for all T" is absorbed by T5's round bound
  (any T >= max rank sees the fixed point). The only (U) content is the validity of the exponent model as the n -> infinity law at
  growing k, the k/n wall (QUOTED BRIEF "Known wall"), which no certificate here touches. Compare compute_not_prove: computation decides
  a value at one point (L), never uniformity (U); here the finite state space makes the n-uniform fixed-k statement a finite check,
  while k growing with n stays a stated premise (UniformInTime is one instance, C4 section 1.5).
- A dead coordinate on a zero-weight cycle: the existence of a WINDOW is level-1 data (sign of log of the per-step gain), which is a
  rule for the DERIVATIVE of the gradient in the state (the "cross-gradient derivatives" of onset.py:81-125). The engine has value
  rules, not derivative rules. So windowed vs dead is UNKNOWN here (U). RESULT section 4 says the same: a width-growing window occurs
  exactly at dead directions, and "a three-valued flag is therefore the whole limit-relevant content of a window".
- The window's COEFFICIENT (`linearized_logarithmic_onset`, onset.py:81-125, floats) needs lr, cross gradients and the deficit as numbers:
  base constants, outside "the engine's job ends at coefficients" (CLAUDE.md). It is not derivable by theory-only exponents and is
  a candidate deletion (RESULT section 6 already lists `LogarithmicOnset` and its tests); keep `linearized_log_growth_factor` only
  while `seeded.py` uses it.
So: the SAME calculus decides alive/dead (L); it cannot decide window sizes (U) and should not try.

## 6. Prototype spec (buildable in Lean by a cloud worker)

### 6.1 Lean modules under `formal/TensorEngine/Core/` (executable, Mathlib-free like `Lp.lean`)
1. `Scale.lean` (+10 lines): `Scale.min`, `Scale.equiv`; `Proofs/Core/Scale.lean`: `atOn_min`.
2. `StepDesc.lean` (~90): `structure Step := (degree : Rat) (damped : Option Rat) (matched : Bool) (eps : Bool) (zeroStep : Bool)`
   and `Desc.step : Structure.Desc -> Step`. Requires extending `Structure.Desc` (Structure.lean:23-31) with the optimizer
   fields the time axis reads (degree, eps, memory class); Python `calculus.noise_powers`, `below_damping_degree`, `matched_memory`,
   `steps_at_zero_gradient`, `has_eps` then call the core (as `core.structure` does, core.py:236) and the Python twins are deleted.
   Stage 1 may take them from `tdesc` lines as trusted data (same trust as `xf`, Cert.lean:30).
3. `Time.lean` (~280): `abbrev Ord := Option Scale`; `structure Iv := (lo hi : Ord)`; `Iv.attained`; `def stepOrder (s : Step) (mu P eps g h : Ord) : Ord`
   (U of 1.3, total); `structure St` (x, h per index); `def psi (ver : Version) (g : Index -> Iv) (st : St) : St`; `def staircase`
   (from `tonset`, mu); `def epsOf`, `def peakOf`; checkers `transitionOk`, `closureOk`, `epsOk`, `peakOk`, `collapseOk`, `flagOk`, each
   `: Except String Unit` with the first rejected row, like `Cert.verdict` (Cert.lean:1004).
4. `Onset.lean` (~80): `onsetOk` (potentials + parents over `Cert.GOp.ins`, base cases from `Vanish`).
5. `Fix.lean` (~120): `rankOk` (T5), `cwOk` (T6), `cycleOk` (positive cycle), `boxOk` (T4 invariance).
6. `TimeApi.lean` (~120): the `timecert` line parser (`Protocol.token/nat/rat`, Protocol.lean:1-37) and the report; hooked in `Api.lean` `call`
   beside `cert`: `| "timecert" :: lines => TimeApi.answer (...)`; also ops `min` and `equiv` in `Api.run` (Api.lean:63-76).
7. later `Slope.lean` (~300): `Expr.signs`, `Expr.convexIn` over `Rules/Lang.lean`'s `Expr`; theorem `signs_sound` (eval monotone in input i
   under the sign) is the single heavy proof; until then `tslope` rows are `decided`.
Proofs (`formal/TensorEngine/Proofs/Core/Time.lean`, ~500; `Fix.lean`, ~250): T1, T2, T3 (collapse from T1), T4, T5, T6, T7, T8 as stated
in section 3. Mathlib allowed in `Proofs/`; the executable side stays Mathlib-free (CLAUDE.md "executable Lean ... compiled").

### 6.2 FFI and Python
- `tensor_engine/core.py`: `scale_min` with fallback `exponents.mono_min` (exists, exponents.py:628), `time_check(text) -> str` with
  `@verified(_uncertified)`; `_uncertified` returns a report with every coefficient `uncertified: core unavailable` (no claim, no premise
  dropped). `time_certificate.py` (new, ~180): the emitter, consuming a finder trajectory and writing the rows of 2.2; `Derivation` records
  the report (`certified | uncertified` per coefficient) the way the width certificate is recorded.
- Finder (untrusted), in `onset.py`: `trajectory(F, U, start, rounds)` ~45 lines: build states, call F, apply U, stop at closure or
  `round_limit`; the P search loop (~15 lines) keeps `Overstep` as a signal; Karp (finder side) only for `DIVERGES`.
- Order is queried through `core.le`; everything that compares scales in the finder (`not seen.le(g)`, onset.py(670):1409) is re-done
  by the checker, so an UNKNOWN from the fallback only costs a certificate, not soundness.

### 6.3 Conservative fallback (no core)
Following core.py's pattern (`_unknown`, `_aligned`): `time_check` returns `uncertified` for every coefficient, `Stated` UNAVAILABLE
is attached (core.py:30-34), and every flag the finder wants to set reads `not attained`: eps `loose`, lr `NotMaximal`-style stated,
status `UNKNOWN`. No coefficient changes (the finder's values are what is emitted); nothing is claimed that needs `le`. The ONE fallback
that is a coefficient decision: where the finder's run is cut or its box is dropped, eps stays unsized and the SGD lr is refused
(today's conservative behaviour, solve.py:3843-3874, onset.py:1115-1118).

### 6.4 What it replaces (master; counts are range lengths)
| Replaced | Where | Lines | Becomes |
|---|---|---|---|
| `_step_order`, `_eps_at`, `_damps_nothing` | onset.py:892-935 | 44 | `stepOrder`, `epsOf`, row (c) |
| `_recurrence` + `Orders` flags | onset.py:1179-1277, 755-814 | 99 + 60 | finder ~45 + `tflag` three-valued |
| `Overstep`, peak-loop bound | onset.py:1089-1121 | 33 | failed row (d); loop shrinks to ~15 |
| `eps_readings` min, `size_eps` tail, `_peak_holds_damped`, `_peak_onset` | solve.py:3797-3831, 3843-3874, 3949-3995 | ~110 | `teps`/`tpeak` rows + argmin |
| #670 `_upper_reads`, `_step_attained`, `_moved_by`, `interval_params`, `_falls_reads`, `_singular_kinks` (partly), `boxed_state`, history/`attained` state | onset.py(670):939-1445 | ~190 | interval pair state, sign-split two-pass F |
| #670 `_free`, `_falling`, `_corners`, `_boxed`, `_record_falls`, `_falls`, `_largest`, `_box_issues`, `BoxDiverges`, corner hunks of `_propagate` / `_backward_sweep`, `EpsReading.upper`, `unattained_readings` | solve.py(670):10135-10247, 8210-8280, 3835-3990 + hunks | ~370 | a `side` argument per op read + `tslope` rows |
Honest scope: F is NOT replaced. `labelled_eps_readings` (63), `_column_blocks_*` (66), `merged_counts` (29), `earliest_layer` (~100),
`_forward_at` and the zero machinery (~120), `state` (30) stay; they are the rule evaluation (C2 section 1: the max-plus core is ~14% of
the ~1070 lines). Net: roughly 250 lines on master, roughly 560 of #670's +798 additions, and ~13 of 19 readings.
Tests (C4 section 3, P class, derivation halves; execution halves stay): test_eps_damped_onset (261), test_eps_gated (179),
test_eps_sizes_breakit (145), test_gradient_peak (572), test_onset_step_breakit (154), about half of test_damping (661), and in #670
test_interval_upper (582): about 2,200 lines. Plants of core-proved checks drop (CLAUDE.md latest commit: core-proved checks need no
plant): `solve:eps_mismatch` (plants/engine.py:485-488) and the `_onset_claimed` plant (:321). CAUTION: plants/engine.py:51-53 imports fixtures from
tests/test_eps_gated.py and tests/test_batch_duration.py (C4 section 3.1), so deleting those test files breaks the remaining plants. Never generate
tests for this; boundary checks are the existing differential and conformance ones.

### 6.5 Staging
S1 (collapse, ~900 Lean lines incl. proofs): `min`/`equiv`, T1-T3, rows (a)-(f) for degree-0 steps, PY readings. Replaces `_damps_nothing`, the min
of `eps_readings`, `Orders.bracketed`. S2: T4 + `tslope` as decided, interval finder, T7 flags; drops #670's masks. S3: T5/T6/T8 fixed-point
and leastness certificates. S4: `Expr.signs` soundness; replay of per-op rows (tier 2).

## 7. Engine findings (UNEXECUTED; reasoning given; not in C2's S1-S10 unless noted)

N1. #670's centre probe cannot validate Lemma 0. `_boxed` (solve.py(670) ~10205) accepts the corners' max as the box's max unless the
    rule at the box CENTRE exceeds it. A concave rule has its peak off-centre: f(x) = min(2x, 3 - 2x) on [0, 1]: corners {0, 1}, centre 1
    = the larger corner, true max 1.5 at x = 0.75. No issue is raised. CONJECTURE that a shipped rule has a min over a box input (`saturate`,
    `effectiveCount`, top-k selection); `convexIn` closes it syntactically. The code's own comment calls it "a probe, not a proof of the form".
N2. `_corners` is 2^|free| per op application (solve.py(670) ~10190, `itertools.product`), per forward/backward op; the sign-split needs 2 + 2^{#mixed}.
    A wide concat/sum with many boxed parts is exponential. CONJECTURE (cost; not measured).
N3. Dropped boxes are sound for eps (a min: the hi end of a falling input is the minimum reading) and NOT for the SGD peak (a max: the same
    reading underestimates the maximum, which sits at the input's low end at an early step). `boxed_state` (onset.py(670):1331-1352) drops a box on
    `BoxDiverges` for the whole run and for every tensor of `error.tensors`; the premise stated is `NORMALISER_ATTAINED` (assumptions.py(670), not
    read here). If its text means "the input reaches its upper order" it does not cover the TRANSIENT low end that the peak needs. CONJECTURE: check
    the premise text; if it is attainment of the min, the peak path may be under-stated (extends C2 S9, which is about stale `dropped` keys).
N4. #670 raises `Overstep` for a reading that is only an upper bound (`taken` flags are computed but the `over` block, onset.py(670):~1430, uses
    `after`, not the attained part): `peak_gradients` then raises P to a bound, so the lr can be lower than maximal with no attained flag on
    `grad_peak` (`peak_sized_step` compares only peak vs `r.grad`, solve.py:3949). Sound, silently non-maximal. CONJECTURE.
N5. Leastness (C2 S3 ii) is decidable on a monotone cone (T8) and the engine never asks: `PEAK_STEP_ONSET` is `Decision.BOUNDED` or `DERIVED`
    by the shortfall list (solve.py:3965-3995), with no cone test. Add the cone test as the maximality report; today an lr on a normaliser
    cone is not claimed non-maximal either (S3).
N6. State growth vs bound (extends C2 S7): `round_limit = len(graph.tensors) + len(trained)` (onset.py:1214) was sized for the 2|trained| `grown`/`early`
    components; #670 adds `history`, `attained`, `attained_early`, flags. In the interval calculus N = number of state components is explicit
    (|I| x 2 x 2) and the bound is T5's rank, a proved number rather than a graph-size guess. CONJECTURE for graphs with tensors ~ trained.
N7. `upper` is computed by reachability, not sensitivity (`_upper_reads` flags every parameter whose gradient READS a moved tensor or an
    inflated weight, onset.py(670):939-957), so in the collapse class (point states) it still flags readings whose interval is a point
    whenever any upstream parameter was inflated at some earlier step. This is the premise bloat of RESULT section 6 (37/39, 81/83, 58/60).
    The interval version has `upper` = (lo != hi) by evaluation: PROVED sharper (lo = hi at points).
N8. The aligned/unaligned bracket is the coherence interval and is NOT ordered behind a normaliser (QUOTED solve.py:3964 comment; RESULT). The
    engine takes eps = min over BOTH brackets and P = max over both (onset.py:1054-1121, solve.py:3797-3831), which is the correct
    enclosure of {INIT, TRAINING}-coherence runs only if the true run's coherence at step k is one of those two endpoints. It need not be (the
    alignment step is "not derived", TRAINED_ALIGNMENT): intermediate alignment is a third state. Under the mixed-monotone embedding on the
    coherence input the two-endpoint reading is exact for a PL rule that is monotone-or-convex in coherence; otherwise the min/max over
    endpoints can miss an interior value. CONJECTURE (same dependency as `_boxed`).
N9. `_step_attained` tests `g == eps_at` against the running max `history[(p, copy)]` (C2 S4 iii). In the calculus the two ends are separate
    components and the test is `equiv h.lo eps`; the stale-max reading cannot arise (PROVED by construction).

## 8. Summary (12 lines)
1. One operator Psi on an interval state (x = (lo, hi), h = history) per (parameter, copy, bracket); eps = min of reading lo's, peak = max of reading hi's, attained = lo equiv hi.
2. F (`solve.state`) stays Python and enters as per-reading certificate FACTS (tier PY, listed as `decided`), later replayed op by op through `Cert.replay` (tier 2).
3. The core checks the recurrence, min, max, closure, collapse rows and flags; the Python recurrence shrinks to an untrusted finder (~45 lines).
4. Collapse (H1-H5, RESULT Thm A) needs only point facts, no slope structure; the checker rebuilds the staircase from the onset potentials and mu.
5. Slope signs / mixed-monotone embedding are needed only for tier 3 (boxes, non-collapse); read syntactically from the rule `Expr` (convexity too), replacing #670's probes.
6. Fixed points: primal certificates (parent ranks for 0/1 slopes; Collatz-Wielandt vector for fractional slopes, T6 PROVED), dual (positive cycle); Karp is a finder, not compiled.
7. Corollary A1's direction is T2(ii): min over a superset can only lower eps, max can only raise P; the unsized fallback is the one raise and is flagged outside T2.
8. The 19 readings: 13 absorbed, 4 certificate fields, 2 law facts (kink density, seed attainment); premise residues TRAINED_ALIGNMENT, open mean, NORMALISER_ATTAINED.
9. Two timescales: alive-from-K vs dead-at-every-T is decided (L) by rank / invariant-box certificates; window size and windowed-vs-dead need derivative rules and constants (U): not decided, delete `linearized_logarithmic_onset`.
10. Prototype: Lean `Scale.min`, `StepDesc`, `Time`, `Onset`, `Fix`, `TimeApi` + `Proofs/Core/Time`; FFI `timecert` request + `core.time_check` with an `uncertified` fallback; staged S1..S4.
11. Replaces ~250 lines on master and ~560 of #670's +798, ~2,200 test lines (derivation halves) and two plants; F, the reading enumeration and zero machinery are NOT replaced.
12. New findings: `_boxed` centre probe misses off-centre concave maxima (N1), 2^free corners (N2), dropped boxes may under-state the SGD peak (N3), unattained Overstep silently lowers lr (N4), reachability-based `upper` is premise bloat (N7).
