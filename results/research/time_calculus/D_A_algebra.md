# D_A: a time-scaling algebra (algebra-first design; master c2b094b52a; read-only, nothing executed)

Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE. Paths are under `tensor_engine/` unless stated. Worked
numbers are hand evaluations of the code as read (sde.py:1135-1437), not runs. "Core" = `formal/TensorEngine/Core/`.

## 0. Verdict

1. **The exponent part of `sde.schedule` is one program, not a case tree** (PROVED by the evaluations in 1.4, which
   reproduce the code's Adam and Muon answers from one let-chain with no memory-class branch). The program lives in
   the max-min lattice the verified core already has (`Core/Scale.lean`: "max over groups of the min of each group's
   monomials", QUOTED Scale.lean:1-6), plus four new things: a **unit grading** (exposure), a **valuation of rational
   functions of the beta gaps** (`symbolic_betas.lead`, made Scale-valued), a **grade vector with an eps coordinate**
   (`grades.Grade` + eps), and **linear rows** (drift / diffusion / decay matching) with a Farkas certificate.
2. Three structural facts do most of the collapsing. (i) Memory class = zero pattern of the clock pair (C1 PROVED;
   calculus.py:410-414), so all 21 `memory is X` branches become predicates on (p1, p2). (ii) Exposure = a change of
   token unit; only quantities of nonzero token degree move (1.2). (iii) `_averaging`, `_run_sum`, `_tail_decay`,
   `_filter_gain`, `_squared_weight_ratio` are one operator, "valuation, capped at the horizon".
3. What stays analytic is exactly C1's genuine ~30%, but the algebra changes its *shape*: dominance corners, the offset
   condition and the decay edge are **arithmetic at the user's constants** (decidable, one exact `signLog` op), not
   analysis; the moving-beta step bound, the Gaussian response / susceptibility certificates and the SDE limit itself
   (`ISO_HORIZON`) are analytic premises the algebra only *selects and guards*.
4. Cost: about 1.3k executable + 3.0k proof Lean lines, about -1.2k / +0.4k Python, about 2.1k test lines redundant
   (section 5). The first stage (unit change + Theta-homomorphism + grade pairing + rows, valuations still in Python)
   already deletes the `schedule` body's dispatch.
5. The wall is real and the algebra can *name* it exactly: every engine result is valid on the cone of paths
   {w_K <= theta w_n} for a theta that only a joint-limit theorem supplies (section 4). The algebra evaluates such a
   cone; it never derives theta.

## 1. The algebra

### 1.1 Carriers and grammar

```
Axes    a in {B, D} u {e_j}                  batch, tokens, exposure axes (route k - N, ...); width n only in section 4
Exp     x = sum_a x_a a   (x_a in Q)         engine `Mono`;  tdeg(x) := x_B + x_D   (token degree)
Scale   s = max_g min_m x_gm                 Core/Scale.lean (EXISTS): +, max, min, le decided on rays w >= 0 with witness
H       := B - D  (tdeg 0);  K := -H         horizon B/D, steps D/B (SDE_STEPS, schedules.py:21)
Gap     f = P(g1, g2) / Q(g1, g2), P,Q in Q[g1,g2]       exact rational function of the two beta gaps (symbolic_betas.Gaps)
Clock   1 - beta_i = c_i * N^{p_i(w)},  c_i = 1 - base beta_i in (0,1),  p_i in Exp, p_i = 0 iff fixed
Filt    taps:[Gap], tails:[(Gap c_j, Gap r_j)], norm:{raw, bias-corrected}      linear_filter.Filter + the flag
Grade   (a, b, c) in Q^3                     degrees in first moment, root second moment, eps   (grades.Grade + eps)
Desc    (step grade g; damped nodes {g_j}; F1; F2; clocks; readout class; eps law in {co, dom, open})
```

Operators (all exact; every one is Scale arithmetic or a valuation):

```
x + y, q*x, x v y (max), x ^ y (min)        Scale lattice                                         [Core]
val(f)        : Scale x Sign   order of f on the clock ray, min over Newton faces of num minus of den; sign certified
cap(x)        := x ^ 1*H       truncation at the run: max(gap, 1/K) has order min(ord gap, 1)        [`_averaging`, `_run_sum`]
run(F)        := head-sum v  v_j ( val c_j - cap(val(1 - r_j)) )     order of sum_{k<K} h_k            [`_filter_gain`]
sq(F)         := same on h_k^2 (head squares, tail pairs c_j c_l (r_j r_l)^L / (1 - r_j r_l))
gain(F)       := H * run(F)    (0 if bias-corrected: run(F / run F) = 0);   v(F) := H * min(sq - 2 run, 1)  [`_squared_weight_ratio`]
filt(x, v)    := x + v/2       SDE_FILTERED_NOISE
<g, (u, w, e)> := a*u + b*w + c*e   SDE_TRANSFORM_RESPONSE pairing
sigma_E       := x |-> x + E * tdeg(x)       exposure = unit change B->B+E, D->D+E
rows{...}     linear equalities in exponent unknowns; solved exactly; inconsistent => Farkas certificate; free var => Unpinned
dom(x, y; box, c)                            x v y with the finite-range pick of `_dominant`: signLog over the box corners
```

Result fields are `Scale | Unresolved(reason)` with reason in six generic kinds (section 3): Unpinned(var),
Inconsistent(rows), Cancels(terms), NotHomogeneous(expr), NoFilter(transform), NeedsConstant(name).

### 1.2 Why these objects

- **Tropical rational functions are the representation, Puiseux valuations the semantics.** `lead` computes, for
  f = P/Q on clocks g_i = c_i t^{p_i}, order = min_k <k, p> over P's monomials minus the same for Q, and a sign from the
  leading face (QUOTED symbolic_betas.py:276-295: exact value at given constants, else a Bernstein certificate on the
  unit box). That is the support function of the Newton polytope (a min of linear forms in p) evaluated at the clock
  exponents; the sign is the leading Puiseux coefficient. Cancellation of a leading face (`VanishingLead`) is exactly
  Kapranov's non-generic case. PROVED standard.
- **Making valuations Scale-valued removes the single-parameter restriction.** `lead` only takes powers of one variable
  t = B/D (`horizon_power`, calculus.py:384; `_clock_powers` sde.py:828 refuses OFF_HORIZON). With p_i(w) = b_i w_B + d_i w_D
  a *linear form of the ray*, val(f) is a min of linear forms of w, i.e. a Scale. `_power_cells` (sde.py:665-677: the walls
  of positive powers where two monomials of r and 1 - r tie, "one inside each cell and on each wall") is then the Newton
  fan of the Scale, and "a tail's gap vanishes on the clocks" is one strict `le` query (Core already returns witness rays
  and Gordan certificates, Api.lean:1-17; a strict-positivity variant is CONJECTURE-small). Clocks kept in examples (B^p) stop being
  refused; the face signs are certified per cell.
- **Exposure is a unit change.** B and D both count tokens. sigma_E (QUOTED sde.py:1135-1143, three copies of
  `v + e (v.batch + v.tokens)`) is the ring homomorphism B -> B + E, D -> D + E. PROVED: it fixes exactly the
  degree-0 elements (H, every horizon clock, steps), commutes with + v ^ and q*, and pulls a ray w back to
  (w_B + E(w), w_D + E(w), ...), so it is order-preserving iff B + E >= 0 and D + E >= 0 on the cone (decidable by Core `le`).
  So an expert's beta clocks, horizon and steps are unchanged, A and Delta pick up E * tdeg, and the moment candidate
  sigma - (B + E)/2 picks up E automatically. Corollary (CONJECTURE, section 6 E1): every declared input of nonzero
  token degree must be read in the parameter's unit or declared unit-free; the engine shifts A and Delta only.

### 1.3 The evaluation of a descriptor (one program)

```
 1 u   := sigma_E on (A, Delta, noise axes)                                   -- sde.py:1135-1143, once
 2 g_i := c_i * N^{p_i};  class := zero pattern of (p1, p2)                   -- derived; no `memory is X`
 3 b   := dom(A, sigma - batch/2)    a0 := dom(A, sigma - tokens/2)           -- TrainingScale.moments (+ box signLog)
 4 (gam1, v1) := (gain F1, v F1);  (gam2, v2) := (gain F2, v F2)              -- today: F2 read as b, no gain (finding E4)
 5 Fa := dom(A, filt(b, v1)) + gam1 ;  Fb := b                                -- replaces `_filter_moment_scales` + `weak`
 6 S   := <g, (Fa, Fb, E)>                                                    -- step scale
 7 E   := ^_j <g_j, (Fa, Fb)> [co-scaled] | free generator [dom] | unpinned [open]    -- `_shared_damping`, 1196, 1283
 8 r   := <g_readout, (Fa, Fb)>;  m := A + gam1 - Fa + r;  Gam := 2 r - v1    -- `_readout_response`
 9 rows: lr = h - m + Delta ; 2m - Gam = h ; lr + wd = h + Delta - s ; lr_D = gamma_D (pinned or Unpinned)
10 out: update = lr + S ; diffusion = lr + resp + gam ; one_minus_beta_i = g_i ; eps = E
```

Every instruction carries the premise ids it needs (`needs: [...]`); the evaluator returns the union, so the ~12
`assumptions.append` branch sites of `schedule` become attachments to instructions (the primitive_calculus pattern:
"premises attached by instruction class"). Branches left are predicates on exponents (`fast = v != h and not
(linear and hybrid)` is a Scale equality query plus a grade test), not on a declared class.
Step degree a + b is also the slope of the onset recurrence (C2 section 4, "slope = degree"), so the same grade
vector feeds the onset's `_step_order` (damped branch = eps coordinate); the staircase class "degree 0" is a + b = 0.

### 1.4 Worked examples (H = B - D, h = H, exponents of B, D)

**Adam, slow memory, co-scaled eps**, input `TrainingScale.noise_dominated("tokens", gamma_D)`: A = -D/2, sigma = 0,
Delta = 0, E_unit = 0, base betas (0.9, 0.999).

```
clocks   p1 = p2 = 1: g_i = c_i H;  pattern (1,1) = SLOW           F1 = EMA: taps (g1), tail (c = g1, r = 1 - g1)
val(1-r) = H  => cap = H;  run F1 = val c - cap = 0 (bias-corrected anyway) => gam1 = 0
sq F1 = head 2H v tail (2H - H) => order 1;  v1 = H * min(1 - 0, 1) = H                     (sde.py:937-940: "EMA: v = min(p,1) h")
b  = dom(-D/2, 0 - B/2) = -B/2 (declared A/sigma = 1/2 < 1)     a0 = -D/2       => weak force (sde.py:1207) is a derived equality
Fa = filt(b, v1) + 0 = -B/2 + H/2 = -D/2 ;   Fb = -B/2
S  = <(1,-1,0),(Fa,Fb)> = -D/2 + B/2 = H/2                                                  step RMS before lr
E  = <(0,1,.),(Fa,Fb)> = -B/2                                                                eps tracks sqrt(v-hat): eps ~ B^-1/2
m  = A + 0 - Fa + S = -D/2 + D/2 + H/2 = H/2 ;  Gam = 2 S - v1 = H - H = 0 ;  2m - Gam = H = h   consistent (joint family)
lr = h - m + 0 = H/2 + D(gamma_D + 1/2)   (matched gamma_D = -1/2: lr ~ (B/D)^1/2);   lr*wd = H  => wd = H/2 - D(gamma_D + 1/2)
update = lr + S = H ;  diffusion = lr + (resp = (-1)(-B/2) + (-B/2) = 0) + 0 = lr ;  one_minus_beta1 = one_minus_beta2 = H
```

Exposed expert (E = e): A = -(D+e)/2, b = -(B+e)/2, so Fa = -(D+e)/2, S = H/2, lr and wd and both clocks unchanged
(all degree 0), eps = -(B+e)/2: the expert's eps follows its own batch. Premises attached: SLOW_MEMORY_RESPONSE (class
(1,1)), the Gaussian-innovation claims for Adam (`response_claims`), `FILTERED_RMS`, `CO_SCALED_EPS` (analytic part),
`MOVING_BETA_STEP_BOUND` guard (one clock, equal betas: Scale equality p1 = p2 plus base-beta arithmetic).

**Muon, fixed memory** (`Orthogonal`, momentum 0.95, grade (0,0,0), no damping), same input:

```
clocks   p1 = p2 = 0: g_i = c_i;  pattern (0,0) = FIXED          F1 tail r = 0.95: val(1 - r) = 0 => cap = 0
run F1 = val c - 0 = 0 => gam1 = 0;   sq F1 = order 0 => v1 = H * min(0 - 0, 1)^+ = 0           (sde.py:917-918)
Fa = filt(b, 0) = -B/2 = Fb        -- the old `_filter_moment_scales` (b, b) is the v = 0 case, not a branch
S  = 0 ;  E: none (no damped node);  m = -D/2 + B/2 + 0 = H/2 ;  Gam = 0 ;  2m - Gam = h
lr = H/2 + D(gamma_D + 1/2) ; wd = H - lr ; update = lr ; diffusion = lr + Gam/2 + 0 = lr ; clocks (0, 0)
```

Same lr / wd exponents as Adam; the difference is carried by the clocks and the premise set (fixed pattern ->
FIXED_MEMORY_RESPONSE, CENTRED_RESPONSE_LAW + SUSCEPTIBILITY, offset condition "Centred limit requires b_B = o(sqrt h)").
Heavy ball (SGD, slow): tail (c = 1, r = beta), run = 0 - cap(H) = -H, gam1 = -H*1 = -H (QUOTED `_filter_gain`:
"heavy ball's partial sum"); lr absorbs it through `Fa + gam1`. HYBRID (0, p2): pattern gives v1 = 0 for the first moment
without any `HYBRID` test (compare finding E1).

### 1.5 Exponent identity, arithmetic at constants, analytic premise

| item | kind | decided by |
|---|---|---|
| steps, horizon, exposure, clock class, grade pairing, matching rows, eps min | **E** exponent identity | Scale ops / rows |
| tail ratio in (0,1), gap orders, run sums, squared-weight ratio, leading sign | **V** valuation of an explicit family (uniformity over the run is *decided*) | `val`, Bernstein |
| `_power_cells` walls, OFF_HORIZON clocks | **V**, ray-dependent face | `le` witness over the Newton fan |
| two-moment dominance corners (sde.py:477-499) | **A** arithmetic at the user's constants: log(A/sigma) is affine in log(axes) on the box, so vertices suffice (PROVED) | `signLog` |
| fixed-memory offset 2 rho3 tau_w sqrt(D)/B <= eps_bias (707-756) | **A**, same op (it is `sign_of_log` of a product at corners, 740-750) | `signLog` |
| decay edge q = (1 - lr wd)^steps vs box (decay_reading.py:217-222; float bound 709) | **A**: exact rational power / log1p bracket; the float overflow is an artefact | `signLog` + interval |
| falling-step cap constant (calculus.py:1058) | **A** closed form | `signLog` |
| `fast`, `joint`, `gated`, `drift_only` predicates | **E** on Scale equalities | `le` both ways |
| moving-beta step bound (sde.py:1165-1189) | guard **E/A** (clock equality, 0 <= b1 < b2 < 1, eps > 0); the bound is **P** (Lean on a mirror, C4 issue 1) | claim id |
| Gaussian response, susceptibility, Mehler, centring | **P** (AdamSde* for Adam; stated elsewhere) | premise id from the readout's grade and filter |
| `ISO_HORIZON` (SDE convergence on the visited states) | **P** | stays |
| co-scaled eps "path averages carry no extra D power" (193-222) | **P** | stays, one generic premise |
| joint limit with width (k/n, T/n) | **W** | section 4 |

Correction to C1 section 6: the dominance test and the offset condition are *not* "genuine inequalities" in the analytic
sense; they are exact rational arithmetic on declared constants and ranges. Their analytic content is the single
sentence "A and sigma follow the declared power laws between the corners" (sde.py:517-526), which stays stated.

### 1.6 Soundness theorems a Lean prototype must prove

Hypotheses are theorem hypotheses (no `axiom`, C4 headline 1). "Ray" = N -> infinity with axis sizes N^{w_a}, w >= 0.

- **T0 (in Lean).** `Scale.le/max/add` are sound and complete on rays (`Proofs/Core/Scale`, QUOTED core.py:1-3).
- **T1 Theta-homomorphism (keystone, new, ~200 lines).** Positive real sequences a_i = Theta(N^{x_i(w)}) along every ray
  of a cone: the product, quotient, rational power, sum (of positives) and min of the a_i are Theta of N^{x+y}, N^{x-y},
  N^{qx}, N^{x v y}, N^{x ^ y}. Hypothesis: positivity, nothing else. Consequence: every `lean_scaling` statement of
  `claims/schedules.py` ("for ARBITRARY exponent inputs", QUOTED schedules.py:7-10) is an instance, and any let-chain of
  these operators (the program) computes the true exponent of the true composite; the Python composition `schedule` stops
  being a separate thing to trust.
- **T2 unit change.** sigma_E commutes with + v ^ q*; fixes exactly tdeg-0 elements; and (sigma_E x)(w) = x(phi_E w); it
  preserves `le` on a cone iff B + E and D + E are >= 0 there.
- **T3 valuation.** For f = P/Q in Q[g1,g2], clocks g_i = c_i t^{p_i} (c_i > 0 rational, p_i >= 0): if the leading faces
  of P and Q at weights p are nonzero at c, then f(g(t)) = L t^{ord}(1 + o(1)), ord = w_P - w_Q, sign L = sign(face P at c)
  sign(face Q at c); for unknown c in (0,1]^2 it holds when all Bernstein coefficients of each face are one-signed.
  Decidable by finite exact arithmetic; completeness only up to the supplied factorisation (gcd is an untrusted proposer,
  the checker re-multiplies). Refusal = `VanishingLead`.
- **T4 run sums.** For a filter with r_j in (0,1) (certified by T3: ord(1 - r) >= 0, ord r = 0, both signs +), the
  K-step sum of tail j lies within constants of c_j r_j^L min(K, 1/(1 - r_j)) (QUOTED SDE_FILTER_PARTIAL_SUM, in Lean for
  a, c >= 0); a sum of tails and head has the order of its least term when the tying terms' signs are certified equal
  (`_leading`, sde.py:872-880); otherwise Cancels. Squares: same with tail pairs. This proves `gain` and `v`.
- **T5 grade pairing.** A step of grade (a, b, c) at first-moment, root-second-moment and eps scales (u, w, e) has
  scale <= a u + b w + c e (upper bound, rigorous); equality needs the readout not to cancel, which is the stated
  `FILTERED_RMS` / "update RMS" premise. The grade language (`grades.Expression`: Product, Polynomial with one dominating
  power per regime) needs an inductive proof of the homogeneity rules (~150 exec, ~400 proof).
- **T6 eps trichotomy.** For damped quantities q_j of scales s_j and an added eps of scale e: if e <= s_j on every
  ray, q_j + eps = Theta(q_j); if e = ^_j s_j is attained, damping binds at constants and the step scale is the
  undamped one; if e >= v_j s_j, q_j + eps = Theta(eps) and the step scale is a F_a + b F_b + c e with c the power
  at which eps enters (`eps_premise`'s `powers_of(MARK)`). The covariance sentence of `eps_premise` (g -> c g with
  eps -> c^d eps scales the step by c^{a+b}) is exact iff `Transform.covariant`: a grade identity.
- **T7 rows.** The system {lr + m - h = Delta, 2lr + Gam - h = 2 Delta, lr + wd + s - h = Delta} has a solution iff
  2m - Gam = h as Scales (both `le`), solution lr = h - m + Delta, wd = ...; if inconsistent, a Farkas row combination
  proves it (reuses `Core/Cert.lean`'s exact duals). Already in Lean as claim identities (`SDE_HORIZON_RESPONSE`, QUOTED
  schedules.py:141-151); new is the generic row checker.
- **T8 `signLog`.** For rationals r_i > 0 and q_i the sign of prod r_i^{q_i} - 1 is decided by raising to the common
  denominator (integer comparison); an affine function of the logs on a box has its extrema at vertices.

Already in Lean: T0; each claim's `lean_scaling` (instance of T1) and `lean_identity` (matching, EMA sums, partial sums,
BETA_CLOCK) in `claims/schedules.py` + `Proofs/Schedules*.lean` (1,374 lines, C4); the Adam response / Var M_K = Theta(K) /
e-free remainders (`AdamSde*`: the semantics behind "m, Gamma" for Adam); StepShare's "premise discharged for a special case"
pattern (471 lines; the template for attaching a claim id to a premise). Not in Lean: T1 as a general theorem, T3-T8, the
composition, and anything about descriptor faithfulness (a Lean-model-vs-torch boundary: `tests/test_grades.py` and the
filter-vs-executed tests stay, per CLAUDE.md "differential tests").

## 2. Warmup and lr schedules

**Engine today.** No schedule input anywhere in derivation. `grep` for warmup / cosine / WSD / lr_schedule over `tensor_engine/`
finds only: precision's numeric shape integrals (`precision/rounding.py:186-205` `accumulated(shape)`, midpoint rule with
the weight-reach filter `w_k = (1 - q) s_k + q w_{k+1}`; `stagnation.py:216-220` `schedule_tail`), the AdEMAMix beta3 / alpha
warmup (`filter_transforms.py:28, 98-107`, "spans a fixed fraction of the steps"), and a premise text excluding "a warmup
moving b2 alone" from the Lean step bound (`update_actions.py:173`; `assumptions.py:1387`). `asserted_duration_exponent`
says "fixed batch and schedule shape" (sde.py:181-184) and `_unasserted_duration` "under a constant or floored schedule"
(sde.py:235): the shape is silently held fixed. `ISO_HORIZON` fixes "relaxation clocks and decay ... in normalised time".

**Derivable (PROVED at the exponent level, argument).** Let lr_k = eta s(k/K) with s: [0,1] -> [0,1] measurable, N-independent,
positive on a set of positive measure. In t = k/K the SDE drift and variance are K eta M s(t) dt and K eta^2 Gam s(t)^2 dt: the
shape multiplies each by a bounded factor, so the matching rows (T7) keep their exponents and only the constants change
(by int s, int s^2, int s e^{-c(1-t)}, exact rationals for piecewise-polynomial shapes). Hence every `ScheduleExponents`
field, at the *peak* lr, is shape-invariant, and "tune the peak at the base with the same shape, transfer by the exponents"
is the theorem; no shape constant is needed (consistent with CLAUDE.md "engine's job ends at coefficients"). This is a
reparametrisation tau = int s only for the drift; the variance weights s, so it is a *covariance*, not a pure time change:
say "bounded reweighting", not "time reparametrisation".

**Segment lengths are clocks.** A warmup or cooldown of L steps is a rate 1/L of gap order omega: L ~ K^omega. The existing
`GapOrder` classification applies unchanged: omega = 1 (SLOW: a fixed fraction of the run, e.g. WSD cooldown 20 % of tokens)
is a normalised-time shape and the invariance above holds; 0 < omega < 1 and omega = 0 (a fixed 2000-step warmup while K moves)
are boundary layers of normalised width K^{omega - 1} -> 0: invariant for the matching integrals (bounded s), but the engine
must *state* that the layer's transient does not reach a coefficient (the transient-irrelevance question; staircase theorem
covers degree-0 steps with sized eps only, transient_irrelevance RESULT section 3); omega > 1 (BEYOND) means the peak is never
reached: refuse. Today none of this is an input, so a fixed-step warmup is unstated.

**Not derivable.** (i) The shape constants' optimum, the best cooldown fraction, final-loss dependence on shape. (ii) Whether
warmup is *needed* for stability: Adam's first steps have |m/sqrt v| ~ 1 at any lr, an early transient the exponent model does
not see. (iii) The duration exponent gamma_D at fixed B (P135): the rows leave one free variable off the iso-horizon family;
it is `Unpinned(gamma_D)`, not a schedule property. (iv) A beta2 warmup moving one clock alone (`MOVING_BETA_STEP_BOUND`
text): the bound is a Lean statement on constant-beta mirrors with `kappa h < 1`; outside it is open.
CONJECTURE (design): add `ScheduleShape = [(segment, omega)]` to `TrainingScale`; the evaluator classifies each segment as a
clock, attaches one premise ("boundary layer irrelevant", per non-SLOW segment) and otherwise changes nothing.

## 3. Which refusals and premises the algebra decides

Hand count of ~50 distinct refusal texts (C1) by what replaces them (CONJECTURE: my classification of texts):

| class | texts | what happens |
|---|---|---|
| dissolve into the program (no text of their own) | ~28 | memory-class contradictions (1127-1129), hybrid needs second moment (5 copies), "unknown memory class" (5), `_memory_error` (4), `_clock_powers` / `_averaging` OFF_HORIZON (2, Scale-valued valuations), tail not in (0,1) (1), `_filter_gain` / `_squared_weight_ratio` / `_run_clock_carrier` (5), "no executed momentum filter" and "not evaluated at symbolic betas" (6 copies of 2 texts), `_shared_damping` crossing (1, becomes a Scale min), NO_ISO_HORIZON / NO_JOINT (3 sites = Inconsistent rows), eps UNDETERMINED (1196) and asserted-duration (`_unasserted_duration`, `UNREAD_DURATION_EXPONENT`) = Unpinned variable, `_trained_scale` (2), uncorrected V with a clock outlasting the run (1203, becomes a second-moment gain, finding E4), nonstandard clocks off the weak force (1209) |
| generic reasons, one text each | 6 kinds | Unpinned(x), Inconsistent(rows), Cancels(terms) (`_leading`, `VanishingLead`), NotHomogeneous(expr) (1237), NoFilter(transform) (a descriptor capability), NeedsConstant(name) (`_dominant`'s three texts, offset UNCHECKED statuses) |
| input validation, stay as is | ~8 | exposures not recorded / differing (66, 75), IN_BATCH_SCORES, `_objective_batch`, `entrywise_batch_law` (2), `parameter_schedules` axis ValueErrors |
| genuine, stay | ~14 | readout certificate refusals (989, 991, 998, 1006: Gaussian needed, not bounded, no LMO, negative weight vs Mehler), skewed below sqrt(D) (1224), RELATIVE_WEIGHT_SCALE (1383, but see E3), clip binds, cap under moving memory (122, LAG_LIFT: CONJECTURE, a sum of clock-dependent filters, would follow T4), explicit user UNDETERMINED (1219) |

Of ~39 `Stated` (C1: 33 in sde.py, 3 decay_reading, 3 calculus):

- **Derived, no longer stated (~7):** "optimizer memory class" (1155, it only prints derived orders), SHARED_DAMPING (a derived
  note: eps = min), BETA_CLOCK_KEPT (discharged by the clock definition + `SDE_BETA_CLOCK`, which is in Lean; the clock form
  g_i = c_i t^{p_i} is a hypothesis of T3), the identity half of CO_SCALED_EPS (a grade identity), DISPLACEMENT_READING and the
  exposure comments (one UNIT premise, below), "two-moment dominance" corner part (decided by `signLog`).
- **Merge into one generic premise (~7 -> 3):** FIXED_MEMORY_RESPONSE, SLOW_MEMORY_RESPONSE, HYBRID_LIMIT, DECLARED_RESPONSE,
  FAST_STATE_DIFFUSION_LIMIT -> **SLOW-FAST LIMIT(p1, p2)** rendered from the clock pattern; FILTERED_RMS -> **NO CANCELLATION**
  (T5's equality); the units sentence -> **UNIT** ("inputs of nonzero token degree are read at this parameter's unit").
- **Stay (~25):** ISO_HORIZON, FORGETTING_CONDITION, STEP_DIFFUSION_RESPONSE, the Gaussian / susceptibility / Mehler / centring
  family, the offset condition's analytic sufficiency, MOVING_BETA_STEP_BOUND (+ RUN_WITHIN_STEPS, REPRESENTABLE_SECOND_MOMENT),
  COUPLED_L2_BALANCE, decay_reading's 3, FALLING_STEP, LAG_LIFT, the eps "no extra D power" premise. The algebra changes *when* they
  are attached (by instruction, not by branch), not *whether*.

## 4. The wall: k/n and T/n

Note on the brief's wording: in Sakai-Imaizumi T is the number of GD steps ("Axes: width n and training horizon T (number of GD
steps)", QUOTED docs/papers/shallow_horizons.md section 1; "fast learning-rate transfer as n, T -> infinity whenever T = o(sqrt n)",
QUOTED many_tokens_limit RESULT section 1), so it is the k/n wall. Sequence length against width (attention over T >= n) is a
separate uncovered axis (many_tokens_limit section 3, "attention with T ~ n (PB G6)").

**What the exponent algebra can say.** Put n and K on the same ray lattice (w_n, w_K, w_B, w_D). A correction that is a monomial
with certified positive coefficient, e.g. the Adam walk c sqrt(k/n) (exponent (K - n)/2, many_tokens_limit section 0.6), or
Sakai-Imaizumi's sqrt-n condition (K - n/2 < 0), is a Scale; Core `le` decides on which sub-cone of paths it is negligible,
critical or dominant and `witness` returns a concrete path where it fails (k = n^{a*}). Two facts follow.

1. *The engine's composition has a ray.* TP exponents are n -> infinity at fixed k; `sde.schedule` then reads A, sigma as
   width-free ("P_noise / B is fixed along the scaled axes (not derived along width and depth)", QUOTED sde.py:522). That is
   the iterated limit lim_K lim_n, the ray with w_n >> w_K. Every coefficient the engine emits is valid on a cone
   {w_K <= theta w_n}; today the cone is unstated. PROVED by reading C4 section 1.5-1.6 and the premise texts.
2. *A premise should carry its cone.* theta = 1/2 (Sakai-Imaizumi), theta = 1 (the walk, as a heuristic), theta = anything for
   the one `UniformInTime` instance at lr <= 2^-5313. CONJECTURE (design): `Stated(text, cone)`, the cone a list of linear
   inequalities in the axis exponents, checked against the user's own transfer path by `le`. The demos (n in [256, 2048], k = 512,
   T = 1024) straddle the critical ray k/n in [0.25, 2]: the algebra's honest verdict there is "critical: constants decide".

**What no algebra decides.**

- *The theorem itself*: existence of theta > 0 for a given architecture and optimizer, the exponent 1/2 vs another, and Gronwall's
  e^{Ck}. A cone is data from an analysis; an exponent lattice cannot produce a bound whose exponent comes from a perturbation
  argument. Exact witness: heavy ball on a scalar quadratic has e_1..e_3 > 0 and e_4 = 0 at cos theta = 0.9, r = 0.7964
  (compute_not_prove RESULT section 0, "lead re-checked by hand"): a zero at one k at fixed constants, invisible to any order
  statement. The algebra's own version is `VanishingLead`, which it handles only as a refusal.
- *The critical ray and secant slopes*: on w_K = theta w_n the correction is Theta(c) with c unknown to the algebra; across a finite
  window of a factor 8 in n the measured log-slope is a secant, not an exponent (many_tokens_limit section 0.3, "the release window
  can be pre-asymptotic").
- *Sums with unknown cancellation* across the two axes (drift vs walk with unknown relative sign): needs signs, i.e. constants.
- *Implicit families.* Rule of thumb: the algebra decides uniformity over a growing axis exactly when the family is an **explicit
  closed form in that axis** (rational function of clocks, geometric sums: **U-explicit**, section 1.5 row V). It never decides
  uniformity of a family defined by the dynamics (a trained network's statistic as K grows, interchange of n -> inf and K -> inf,
  SDE convergence): **U-implicit**, in compute_not_prove's sense (computation decides a value at one point (L); the (U) part of
  every premise stays Stated, its section 0 and 7). The two tools do not substitute: a certified computation at (n, k) = (512, 512)
  is (L); the cone is a (U) statement conditional on a theorem; neither gives the other.

## 5. Size estimate (CONJECTURE: line counts of my own design, +-30 %)

| stage | content | Lean exec / proof | Python deleted / added | tests redundant (C4) |
|---|---|---|---|---|
| S0 | dedupe, no Lean: 5 copies of memory validation, 3 exposure idioms, 2 all-Undetermined fan-outs, dead `momentum_filter_tau` (tests only), `matched_horizon` parse, redundant `proved and not equal_betas` | 0 / 0 | -100 / +10 | none |
| S1 | `Core/Time/Units`: T1 (Theta-hom, ~200 proof), T2 sigma_E, `signLog` T8; ops `unit`, `dom`; Scale protocol extended | 250 / 650 | -60 (moments `_dominant` 113 -> thin, offset arithmetic 40) / +50 | dominance and offset arithmetic parts of test_batch_duration (~250) |
| S2 | `Core/Time/Gaps`: `Gaps` poly arithmetic, Newton face, Bernstein, T3, T4 run sums / squares, Scale-valued clocks | 500 / 1,300 (reuses `SDE_FILTER_PARTIAL_SUM`, `FilterKernels` 279) | -310 (helpers 254 + `lead` 44 + `_power_cells`) / +100 (marshal filters, conservative fallback) | test_beta_clocks 138 (R), test_symbolic_betas ~150, clock / memory parts of test_batch_duration ~400, plants `_memory_error`, `_run_clock_carrier` (fixtures from test_batch_duration stay): ~700 |
| S3 | `Core/Time/Program`: T5 grade language, T6 eps, T7 rows + Farkas, premise attachment; `schedule` becomes an adapter | 450 / 1,000 | -560 (`schedule` 375 -> 60, `_shared_damping`, `_readout_response`, `_trained_scale`, response / skew branches) / +150 | test_adam_sde_limit 28 + test_claims_schedules 285 (R: "the core computes the exponent from the proved rule"), ~900 of test_batch_duration, ~100 test_duration_exponent, ~150 test_sde_refutations: ~1,450 |
| S4 | schedule segments as clocks, second-moment gain, Scale-valued crossings, weight coordinate in grades | 150 / 300 | -40 / +60 | none |
| **total** | | **~1.35k / ~3.25k (~4.6k)** | **~-1.1k / +0.37k (net ~-0.75k)** | **~2.1k of 20,986 (10 %)** |

Reading: about the size of `AdamSde` (4,092) for the whole time axis; Python net -0.75k of C1's ~1.3k logic lines; 274 lines of premise
text (sde.py category c) are kept, moved into a table keyed by premise id. Tests removed are derivation halves only; execution,
conformance and descriptor-faithfulness tests stay (C4: 14.9k of N). C4's 3.25k figure is for the whole time calculus including
onset; the sde-side share is 2.1k. Plants whose check moves into the core are dropped (CLAUDE.md "core-proved checks need no plant").
Without the core the engine takes the conservative path: S1-S3 outputs `Unresolved(core unavailable)`, stated once.

## 6. Engine findings (all unexecuted; reasoning from the code as read)

- **E1 (CONJECTURE, ~35 %). Two `FIXED` tests should be "first clock is zero".** `_filter_moment_scales` returns (b, b) only for
  `memory is FIXED` (sde.py:759-762) and `require_first=memory is not MemoryClass.FIXED` (1147). HYBRID's first clock is zero
  (calculus.py:414, C1 #2: pattern (0,1)), so its first moment averages O(1) steps like FIXED's, yet in the non-weak path HYBRID
  reads F_a = a, the duration-averaged scale, and demands the first-moment dominance be decidable. In the mixed regime
  (A between noise_a and noise_b) u = a*grade.first + b*grade.second is then too small for HYBRID. The pattern form (v1 = 0) gives
  F_a = b with no class test.
- **E2 (CONJECTURE, ~40 %). No check that an exposed batch stays >= 1.** `batch = B + exposure.scale` (1135) feeds sigma/sqrt(batch)
  and A, with no test that B + E >= 0 on the transfer cone; an expert with B k / N < 1 gets a normal-approximation SDE rule. T2's order
  condition is one `le` query. (Also `parameter_exposures` raises for differing exposures of one parameter, 75: correct, the unit is unique.)
- **E3 (PROVED by reading, opportunity). `Grade.weight` is recorded and unread, while `weight_relative` is refused by special case.**
  grades.py `Grade` ("the engine reads none") vs sde.py:1383-1385 refusing a weight-relative step when "the displacement may outgrow"
  the init. With the weight as a fourth grade coordinate, S gains w * F_W with F_W = `_trained_scale(Delta, zero_init)` (1043-1054,
  already Undetermined on crossing); the refusal becomes a derived scale.
- **E4 (CONJECTURE). The second moment has no filter functional.** `_filter_gain` is first-moment only (784-813, called at 1256);
  an uncorrected V under a clock outlasting the run is refused (1201-1204, "set by its zero init ... which b does not read"). The same
  `run(F2)` gives its scale, V ~ H^{p2 - 1} E g^2 in the zero-init case, and eps then tracks it (E = <g_j, (Fa, Fb + gam2)>): the refusal
  becomes a derivation. Unverified whether the claim set covers the second moment's two-sided bounds (SDE_FILTER_PARTIAL_SUM does: a, c >= 0).
- **E5 (CONJECTURE, ~35 %). Declared-unit inputs.** C1 #1 stands in this vocabulary: `stationary_mean_response`, `integrated_covariance`
  and `token_noise` carry a token degree but are not passed through sigma_E (1141-1143, 1309-1311), `_summed` adds the *global* B to
  token_noise before the shift (171-174, 119-120: the shift then reaches mean_gradient but not token_noise, so a summed-objective expert
  has A in its own batch and sigma in the global one).
- **E6 (QUOTED, duplication). The decay clock is derived twice.** Width side `Optimizer.weight_decay`: wd = 2 ratio - lr, "lr wd has no
  width or depth exponent" (calculus.py:296-315, `WEIGHT_DECAY_EQUILIBRIUM`); time side `SDE_DECAY_DISPLACEMENT` (sde.py:1406). Their
  product is never checked against one weight clock (the weight's own one-pole filter with gap lr*wd, gap order = SLOW at lr*wd ~ H).
  CONJECTURE: one clock algebra gives both factors and their consistency.
- **E7 (QUOTED).** `matched_horizon` parses its own message (sde.py:239-244); C1 #4. In the algebra it is the free variable's binding,
  a field, not a string.
- **E8 (doc, PROVED by reading).** The brief and `many_tokens_limit` call Sakai-Imaizumi's T "sequence length"; the paper's T is GD steps (section 4 note).

## 7. Summary (12 lines)

1. One program over the existing max-min Scale lattice + unit grading + valuation of beta-gap rational functions + grade vector with eps coordinate + linear rows evaluates `sde.schedule`; worked Adam (slow, co-scaled eps) and Muon (fixed) give lr = wd = H/2 +- gamma_D shift, eps = -B/2 / none, clocks H / 0, with no memory-class branch.
2. Memory class = zero pattern of (p1, p2); exposure = change of token unit (only degree != 0 quantities move; clocks, horizon, steps invariant); `_averaging`/`_run_sum`/`_filter_gain`/`_squared_weight_ratio` = one operator, valuation capped at H.
3. Scale-valued valuations drop the single-variable (B/D)^p restriction: OFF_HORIZON clocks, `_power_cells` and `_tail_moves` become one `le` query over a Newton fan.
4. Soundness: one keystone Theta-homomorphism (T1, ~200 lines) + unit change, valuation, run sums, grade pairing (upper bound; equality = stated non-cancellation), eps trichotomy, rows + Farkas, `signLog`; T0 and every SDE_* scaling/identity already in Lean.
5. Dominance corners, offset condition and decay edge are exact arithmetic at the user's constants (one `signLog` op), not analysis; moving-beta bound, Gaussian response certificates and ISO_HORIZON stay analytic premises, selected by instruction.
6. Schedules: shape-invariance of every exponent at the peak lr is PROVED (bounded reweighting); segment lengths are clocks classified by the existing GapOrder; fixed-step warmups are boundary layers needing one stated premise; shape optima, stability and gamma_D are not derivable; the engine has no schedule input today.
7. ~28 of ~50 refusal texts dissolve into six generic reasons (Unpinned, Inconsistent, Cancels, NotHomogeneous, NoFilter, NeedsConstant); ~7 of ~39 Stated become derived, ~7 merge into 3, ~25 stay.
8. Wall: every engine coefficient is valid on a cone {w_K <= theta w_n} that the engine never states; the algebra evaluates a premise's cone (decides regime and returns a witness path) but theta comes from a joint-limit theorem; critical rays and implicit-family uniformity are not decidable.
9. Candid split: (L) values at the user's point and (U-explicit) closed-form families are decidable; (U-implicit) limit interchange, SDE convergence and secant slopes in a finite window are not (compute_not_prove's split; heavy-ball e_4 = 0 as witness).
10. Size: ~1.35k exec + ~3.25k proof Lean; Python ~-1.1k / +0.37k; ~2.1k test lines redundant (R 451 + derivation halves); staged S0-S4, S1+S3 already delete `schedule`'s dispatch.
11. Findings: HYBRID tested as FIXED (E1), no exposed-batch >= 1 check (E2), `Grade.weight` unread vs weight-relative refusal (E3), second moment lacks a filter functional (E4), unshifted unit inputs (E5), decay clock derived twice (E6).
12. Not claimed: that the ISO_HORIZON premise, the descriptor-to-executed-step tie, or any k/n theorem follows; the algebra makes their boundary exact and their attachment mechanical.
