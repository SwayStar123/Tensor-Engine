# X_B: adversary report on Design B (interval-tropical recurrence + `timecert`)

Read-only, nothing run. Master c2b094b52a; #670 = origin/cl-p448-interval-upper (read with `git show`). Labels: QUOTED (path:line),
PROVED (argument given), CONJECTURE. "D_B" = D_B_recurrence.md, "RESULT" = origin/pro-answers transient_irrelevance RESULT.md, "R_adv" = its
referee. "(670)" = #670 line numbers.

## 1. The trust boundary: what the Lean checker certifies

### 1.1 What `Cert.lean` certifies today (QUOTED)
- Cert.lean:1-33 (header): one lexicographic LP over the graph IR. A row is justified by a replay of a named call (`Rules/Model.lean`), a
  `require_le`, a recipe bound or a rebuilt desideratum; `x*` must satisfy every listed AND every rebuilt recipe row ("a row the certificate
  leaves out is not trusted away"); the dual proves lexicographic maximality. Trusted Python: op lines' `reads`, `budget`, `unit`, `mapped`,
  `split`, the `xf` descriptors, the generated rule sets (Cert.lean:6-12). `decided` (Cert.lean:~70) lists what the engine's Python decided.
- The asymmetry that makes a certificate worth having is real there: the finder is a 100s-variable LP, the check is `x*` feasibility plus an
  exact dual (cheap). The rule VALUES the rows rest on are recomputed in Lean (replay), so a wrong rule value is caught.

### 1.2 What the time certificate would certify (PROVED by reading D_B 2.1-2.3)
Stage 1 (the only stage with a concrete spec): the readings g_k = F(state) are `PY` facts, listed as `decided`. The checker then verifies
`x_k = Psi(x_{k-1}; g_k)` (max/add/min/le), closure `Psi(c_J) = c_J`, `eps = min lo`, `P = max hi`, the staircase rebuild, flags.
- Every number that carries an engine bug surface (the gradient reading at a state) is NOT checked. A wrong reading, a wrong state fed to F,
  a stale memo, a missing reading, a wrong mask all pass: the Lean side certifies "the Python's own numbers satisfy the Python's own
  recurrence".
- Bug classes it does catch (CONJECTURE, by reading C2 S1-S10): premature stop / unclosed trajectory (C2 S7: the convergence test omits the
  history / attained components; a Lean closure row over the full state catches it), a wrong min / max aggregation, a flag computed off a
  stale quantity (S4 iii). These are the ~145-line max-plus core of C2 section 1 (14% of ~1070 lines).
- Bug classes it does not catch: F-at-state errors (N1 probe, N3 dropped box, S1 stale `_eps_key`, S8 aligned-only box), reading-family
  incompleteness (below), the onset analysis (below), the second (split-graph) recurrence, everything in `_forward_at` / `earliest_layer`.

### 1.3 Three structural holes
(H-a) Reading-family completeness is unchecked. `eps = min` is sound only if the listed readings cover every reading the true run meets.
`Cert` has the opposite discipline: its `required` rows are REBUILT by the checker (Cert.lean:~29-31). D_B's `tread` rows are emitted by the
Python enumeration (`labelled_eps_readings`, solve.py:3734-3796) and nothing rebuilds the required index set (p, copy, bracket, k, scale, slice).
An omitted reading raises eps and damps; the checker certifies the smaller family. PROVED (by the row types in D_B 2.2: no coverage row exists).
(H-b) A twin. The finder "~45 lines `trajectory(F, U, start, rounds)`" (D_B 6.2) must apply U to produce the next state it feeds to F.
So U exists in Python (finder) and in Lean (`stepOrder`): a Python twin, which CLAUDE.md "Verified core, single source ... No Python twin"
forbids. The only way out is the finder calling Lean per step; then the "certificate" is just the Lean recurrence function called in a loop
and the emitter / parser / row format is pure overhead. PROVED (dilemma).
(H-c) No search/check asymmetry. A certificate pays off when finding is expensive and checking cheap (the LP). Here finding = iterate Psi
(<= K+1 rounds in the collapse class); checking = iterate Psi again with the same readings. T5's rank certificate is redundant with T1: if the
trajectory c_0..c_J with closure is listed, the run is decided by T1; the lfp characterisation is only needed when the trajectory is too long
to list, which C2 section 4 itself says is conjectured never to occur (`converged False` count not established, RESULT section 1).
Note the arithmetic is already core-backed: `core.le` is verified (core.py:188-192), `max`/`add` are exact (core.py:201-218).

### 1.4 Fraction staying in Python
By C2 section 1, the max-plus core is ~14% of ~1070 lines; D_B 6.4's own replacement count is ~346 lines of table, "net ~250". Honest net
(see 5): ~120-200 Python lines go, ~180 (emitter) come. The F side (reading enumeration, `_forward_at`, `earliest_layer`, `state`, zero
machinery, the 625-line static onset analysis, `Orders` consumers) stays: >= 75% of the soundness-critical lines and 100% of the content that
produces a value entering g_k. Stage 2 (replay per op) does not change this: the assembly of per-op calls into a reading (stream fixed
points `at=streams`, `floor`, `held` tensors, `symmetry`, solve.py:7938-7990) is Python glue; Cert has the same trusted-assembly shape, but it
does not claim to certify gradient readings. D_B 2.1's "CONJECTURE: no new rule machinery, only a call per op per state" is unargued;
stage 3 ("glue in Lean") is a port of `_sweep` / `_backward` / `_backward_sweep` (a large part of the 10k-line solve.py).
VERDICT: the certificate certifies the recurrence arithmetic, not the engine. STANDS only as "recurrence consistency given decided readings".

## 2. The theorems

### T1 (trajectory consistency). STANDS WITH FIX
- Missing hypothesis: F_k must be a PURE function of (k, state). The code is not: `orders_memo` keyed by `id()`, `_eps_key` reads eps that
  `size_eps` mutates in place (onset.py:1122-1129, solve.py(670):3856), `rule_memo.scope`, `_isolated`. C2 S1 is a latent instance. No
  certificate row discharges purity.
- The statement requires point readings (lo = hi). Real readings in the collapse class are not points: `unattained_readings`
  (solve.py(670):~4018) marks seed-read / kink / unattained parameters `upper`, i.e. a reading interval with the state still a point. T1 must
  be stated with ENCLOSURE facts (g.lo <= F <= g.hi); T3 still holds because degree-0 U ignores g, but the text "point facts only" is false
  for those parameters. PROVED (U at d = 0 is `mu + (g-P)*0`, onset.py:904-905).
- `F_k = F_{J+1} for k > J+1` hides the time-indexed parameters D_B lists only partly: `built_by(k)` dead shares from `on.grad`, `nonzero`
  from `on.nonzero`, `plain` (onset.py:1213-1235). `tver` carries coherence only.

### T2 (eps by min; direction). STANDS WITH FIX
- (c) `eps_p equiv min_r r.lo` is FALSE for falling steps: `eps_readings` sizes a d < 0 step at its training gradient, not at a min
  (solve.py(670):3846-3849, QUOTED: `elif ...noise_powers(...)[0] < 0: sizes[name] = r.eps_gradient or training_gradient(...)`). Row (c) needs a
  `sizedBy` descriptor field (min vs training), which contradicts "eps is a PARAMETER of U, the `damping` flag disappears" (D_B reading 8). Also
  undamped SIZING runs without eps: U needs `Option eps`; the flag does not disappear.
- Direction (ii) is correct and trivial (min over a superset); it restates RESULT Cor A1 and R_adv C3's corrections: the only raise is the
  group-wide unsized fallback. But note interval lo ends make eps LOWER where a box is loose (tightness loss, not soundness loss).
- (i) "damped = undamped" is the `_damps_nothing` induction, valid (RESULT section 3). It needs the undamped run first (R_adv C1 "not circular").

### T3 (staircase collapse as certificate rows). STANDS WITH FIX (H3 is unprovable as stated)
- H3 [S]: "tonset is the least solution of the onset system: tau_q = 1 + tau_parent ... PROVED shortest-path certificate". The onset system is
  NOT a graph on `GOp.ins`: it is the static zero analysis (onset.py:126-750: `forward_sweep`, `invariances`, `gradient_reach`, `_live_gradients`,
  `Primitive.backward_zero`, block invariances, zero flags per op) with AND/OR structure and symmetry-based zeros. A potentials+parents
  certificate over `GOp.ins` cannot know which op propagates non-zeroness; `Vanish.lean` decides only the zeta-limit zero set. To check H3 the
  core needs the per-primitive zero-propagation facts, i.e. that analysis ported. Until then H3 stays stated ([S]); the "PROVED" is false.
- R_adv C1 corrections not integrated: (2) K counts `on.update`, `on.grad` AND `on.change`; states are indexed by tensor onsets via
  `built_by`, so "tstate equals sigma_k built from tonset and mu ONLY" (D_B T3 conclusion) is false: the F-side masks (dead shares) are an
  input too. (4) slice readings come from a SECOND recurrence on the split graph (`parts.slice_steps`): two certificate blocks, not an index.
- "eps_p is attained" in the conclusion fails wherever a reading is `upper` (see T1).
- H5 as "ONE `le`" is fine (`ZERO_PRODUCTS`, assumptions.py ~1090 per R_adv).

### T4 (interval enclosure). STANDS WITH FIX
- (a) "U nondecreasing in g in all the above (the falling step is read at its cap precisely so that it is)" (D_B 1.3). The cap is a majorant,
  not the update. With lo / hi taken from the SAME nondecreasing formula, a point g gives lo = hi = cap: `attained`. But #670 says a falling
  step is attained only where `matched_memory and g == eps_at` (onset.py(670):958-965, QUOTED `_step_attained`). The design over-claims
  attainment for every falling step. Fix: for d < 0, u.lo = the true formula `mu + (g.hi - P)*d` (decreasing), u.hi = cap; then lo = hi iff g = eps,
  which reproduces `_step_attained`. This makes U non-monotone in g and needs the sign split on g too.
- (b) `tslope` rows are `decided` in stages 1-3; only stage 4 (`Expr.signs_sound`, ~300 Lean lines plus the heavy proof) discharges them.
  Until then T4 certifies nothing about the enclosure beyond arithmetic: #670's probes in new clothes.
- The box semantics changes: #670 uses the static init order as the box lower end (`low = init_forward`, onset.py(670):1322-1325); D_B uses the
  attained lo state. That is sharper, so coefficients move vs #670 and the goldens. D_B states "CONJECTURE no semantic lost" but never says
  "coefficients may change" (CLAUDE.md derivation goldens).
- Dependency problem: natural interval extension is loose (RESULT G1: box off by n^(1/2)). Not unsound, but "peak = max hi" then over-steps
  falsely; the exactness conditions are RESULT Thm B's only.

### T5 (round bound; integer slopes). FALLS as a certificate; STANDS as a bound
- Hypothesis "slopes in {0,1}" is about the COMPOSITE F∘U, which has F's rational exponents (depth/sqrt factors, 1/2 slopes), not `degree`. The
  engine's comment "integer slopes stabilise" (onset.py:1270-1272) is itself unverified; C2 section 4 says the zoo claim is CONJECTURE.
- `tfix` edge rows `x*_i = x*_j + w_ij` assert that F has an affine piece in x_j: a statement about F, not a point fact. Not checkable by
  the stage-1 checker; and the lfp does not matter once a closed trajectory is listed (H-c).
- The dichotomy "fixed point or positive cycle" on Scale-valued weights is per-ray: a cycle can be positive on one ray and not another.
  `le` handles it, but "rank r_i > r_j" is a per-ray notion with no total order on Scale: the certificate needs ray cells. Not stated.

### T6 (Collatz-Wielandt). The user's question: least fixed point, or some fixed point?
PROVED (my check of D_B's proof): it certifies the least fixed point above x_0 within [x_0, x*] and hence globally, GIVEN the hypotheses:
for a fixed point y in [x_0, x*], d = x* - y >= 0 satisfies d <= A_tight d (coordinates with x*_i = x_{0,i} have d_i = 0 since y >= x_0), and
`A v < v` forces max d_i/v_i = 0. Convergence of Kleene to x* follows from monotone + continuous + leastness. The proof is sound. What is
missing from the statement:
1. `Psi = max_p(A_p x + b_p)` globally (convex max-affine). That is a property of F, not a "per-reading fact". The damping min piece
   `(g - max(g,eps))*delta` (onset.py:903-904) and `saturate` (min) break convexity; under T2(i) the min branch is inactive only on the claimed
   trajectory, not on the asymptotic region.
2. Strict `A v < v` rejects every zero-weight cycle among raised coordinates, which T5's class allows (two copies feeding each other with
   weight 0, e.g. representative / earliest). T6 does not generalise T5; a mixed system needs a per-SCC split. Not stated.
3. States are Scale-valued, not rational vectors: A_tight and v depend on the ray cell.
4. Monotone in VALUE order is needed; D_B 1.4 proves monotone in the INFORMATION order (lo up, hi down) and then T5/T6 use "iterates
   nondecreasing" for the doubled state. In a mixed cone the lo end is nonincreasing in hi (it reads x.hi on `-` inputs), so Psi is not monotone in
   value order and the Knaster-Tarski / CW argument does not apply to the doubled state. D_B's closing line "use T4's box" concedes this.
   (PROVED: lo' = max(lo, U(G(lo on +, hi on -))); raising hi lowers the argument, so Psi is antitone in hi.)
5. The consequence "eps attained at the first reading since the state rises monotonically" needs a monotone cone again.

### T7 (flags). STANDS WITH FIX. "DEAD" must read "dead at every fixed T" (it says so, PROVED by T4 induction); it cannot separate dead from a
windowed direction (D_B 5 admits it). ALIVE(K) rests on T1; fine.

### T8 (peak leastness). STANDS but vacuous where it matters
PROVED (my re-derivation): under P' < P (bigger lr), update = mu + (g - P')d >= mu + (g_P - P)d for g >= g_P, so by induction while no earlier
overstep, states and readings dominate and the first reading g_{i,k} = P > P' oversteps (d > 0). Needs P' not >= P (per ray). It requires every
rule on the cone to be `+`/`0`; every release model has RMSNorm, so the cone has `-` edges and T8 never fires there (they are degree 0 anyway).
Joint leastness over the P vector is not what is stated.

### T9 (bound on the P search). FALLS for the round count
P <= P_box holds on a monotone cone (PROVED). That does not bound the number of rounds of `peak_gradients` (onset.py:1109 `rounds`): each round
raises P to a reading on a lattice with no finite height (docstring onset.py:1103-1105, QUOTED: "need not stop at the least stable P ... open,
P59 Q5"; C2 S3 i). The closed form P_box replaces the search only on monotone cones; the claim "round count becomes a proved bound" does not follow.

### The mixed-monotone embedding "read syntactically from Expr"
Checked against Rules/Lang.lean and Gen.lean (counts by grep over Gen.lean): 216 `.claim`, 209 `.ite`, 42 `.sub`, 40 `.maxOf`, 13 `.regime`,
13 `.effectiveCount`, 2 `.saturate`, 2 `Cond.le`, 15 `.scale`.
- Feasible parts: a `Claim` is data, `max over terms of sum coef*input` (Claim.lean:11-30), signs readable from `coef`; `sub`, `scale` (k<0 only
  for single terms, Lang.lean:353-357) and `Exp` are linear forms; `ite` conditions are almost all structural flags (`absent`, `flag`, `strIn`);
  only 2 `Cond.le` depend on scales.
- It cannot be SYNTACTIC. `normRoot = input0 + L2length` and norm `delta` does `(gain + change0 - input0) + normRoot` under `floorBound`
  (Gen.lean:422, 698): input0 occurs with both signs and CANCELS. A syntactic occurrence count says `mixed`; only a net-coefficient (linear-form)
  analysis says `0`. So the analysis is an abstract evaluation of Expr over linear forms (a second evaluator), not a syntactic scan.
- Non-convex nodes: `saturate` (a min; norm delta Gen.lean:698, route margin :487) and `effectiveCount`, `regime` opaque. Lang.lean:366-370:
  the Lean `saturate` returns `if x.le y then x else y`, which is not a true min on incomparable terms (not monotone in b there): another reason
  `convexIn` cannot be read off for those ops. So BOX_CORNER_PEAK (assumptions.py(670):901-906: "not shown for a rule with a min envelope")
  survives for exactly the ops with saturate, i.e. normalisers.
- Op-level signs are not F's signs. F composes ops by Python (`_sweep`, `_backward`, max over contributions, `_mean_scales`, stream blocks,
  `earliest_layer`'s held tensors). The composite sign needs path-sign propagation over the cert's op graph (`GOp.ins` exists) and, for tensors
  reached with both signs, a genuine interval sweep (each tensor carrying (lo, hi)), not "G at two corner states". D_B's "2 + 2^{#mixed}" assumes
  a global sign per grown input; with mixed inputs the per-op sweep is required. Budget not in D_B's 300 lines.
- The probes it would replace: `_falls` (solve.py(670):10223-10241) and `_boxed` centre probe (10195-10210) are replaced only at stage 4.

## 3. The 19 readings: 13 "absorbed" challenged

| # | D_B class | Verdict | Counterexample / reason (who is right) |
|---|---|---|---|
| 1 earliest layer | A | STANDS WITH FIX | `earliest_layer` reads the block with every other op HELD at the representative forward (solve.py:7938-7990, QUOTED docstring "every other op held at the representative's"). A copy index that evolves its own full state gives a different answer; the engine's hybrid is the one tied to `EARLIEST_LAYER` (solve.py:7925). The "extremal-copy fact is Ties-style" is wrong: Core/Ties.lean decides exact permutation ties along a copy axis, nothing about extremality. Premise EARLIEST_LAYER stays. |
| 2 brackets | A | STANDS WITH FIX | `TRAINED_ALIGNMENT` is DERIVED by comparing the two runs' final orders (onset.py:1146-1153), a cross-run predicate, not an index. N8's intermediate alignment is a third state. |
| 4 damped/undamped | A | STANDS WITH FIX | sizing needs the undamped run (eps unknown): `Option eps` in U (see T2). |
| 5 zeta zero | A/F | STANDS | F-internal; unchanged. |
| 6 stepping | A | STANDS | constant source; H5 listed. |
| 8 falling eps | A | FALLS | eps for d < 0 is the TRAINING gradient, not min (solve.py(670):3846-3849); needs a `sizedBy` field. |
| 9 slices | A | STANDS WITH FIX | second recurrence on the split graph with its own onsets (R_adv C1.4); two cert blocks; `_column_blocks_unread` refusal stays F. |
| 10 two scales | A | STANDS | other-scale readings are steady facts from `_at_other_scale` (not time). |
| 12 history | A | STANDS | h' = max(h,g) before U matches onset.py(670):913-938; the memory class is a descriptor claim. |
| 14 upper/attained | A | FALLS for d < 0 | see T4(a): lo = hi over-claims attainment for every falling step; right answer is `_step_attained`. |
| 15 box/corner | A | STANDS WITH FIX | BOX_CORNER_PEAK remains for saturate ops (a fourth residue D_B does not list); corners 2^{#mixed} only if convex. |
| 16 dropped box | A | STANDS WITH FIX | needs the attainment premise; N3 undecided (below). |
| 19 loose eps | A | STANDS WITH FIX | semantics change: #670's `loose` = ANY reading `upper` or below size (solve.py(670):3880-3882); D_B: argmin lo != hi. With lo = proven bound, eps = min lo is SOUND regardless of attainment (loose only costs tightness), whereas #670's eps = min of UPPER readings is unsound without EPS_DAMPED_ONSET. So the calculus replaces a soundness premise by a tightness report (good) but only if lo is a genuine lower bound of every reading, including law-level ones. |
| 17, 18 (P) | P | see below | |
| 3, 7, 11, 13 | F | | not challenged (fields). |

Law-fact inputs (17, 18, 11): the design says they "feed F as interval ends". Which end? If lo := proven bound, an unattained seed (derivative may
vanish at init) has lo = bot, so eps refuses ("exactly zero refuses", D_B 1.5), the whole group goes UNSIZED and eps RISES to the training gradient
(T2(iii), RESULT C1 item 6): mass refusals / coefficient changes on every parameter downstream of such a seed. If instead lo := the executed reading
(today's behaviour), lo = hi everywhere, `attained` is vacuous, and the premise must still be stated exactly where #670 states it. Either way the
interval calculus does not DERIVE attainment; the P facts decide it. D_B's "13 absorbed" hides that 14/19 are only as good as 17/18/11. Honest count:
cleanly absorbed 1(with fix), 4, 5, 6, 10, 12 (and 2, 9 with a second block); needing a new field or premise: 8, 14, 15, 16, 19.

## 4. Re-check of D_B N1-N9 and C2 S1-S10 against the code

### D_B findings
- N1 CONFIRMED (logic), shipped instance UNCLEAR. `_boxed` (solve.py(670):10195-10210) compares the centre reading with `largest` (corners): for
  min(2x,3-2x) on [0,1] corners max 1, centre x=.5 gives 1, true max 1.5 at .75: no issue. It also skips any non-`Mono` input
  (`isinstance(x, Mono) and isinstance(free[i], Mono)`, 10203). BUT the probe's weakness is already STATED: BOX_CORNER_PEAK text "not shown for a
  rule with a min envelope or damping min ... the centre probe checks one point" (assumptions.py(670):901-906). So it is a disclosed premise, not a
  hidden hole. Shipped shape (min of an increasing and a decreasing affine in the SAME input): norm delta `saturate` has the argument
  `gain + change0 - input0 [+ root]` against `gain` (Gen.lean:698), monotone in input0, so no instance found in Gen.lean; `effectiveCount` and
  claims are opaque/convex. CONJECTURE for the rest.
- N2 CONFIRMED (code): `_corners` = `itertools.product((False, True), repeat=len(free))` (solve.py(670):10166-10176). Cost unmeasured; the
  2^{#mixed} improvement needs net-coefficient signs (above).
- N3 UNCLEAR. NORMALISER_ATTAINED text (assumptions.py(670):915-920): "a rule falls in an input training has changed that nothing bounds
  below ... read at its upper order, an upper bound on the result only if the change is attained at that order". That is an attainment premise at the
  UPPER order, which is exactly what a dropped box needs for the peak. D_B's worry (premise = attainment of the min) is a misreading; whether it
  covers the TRANSIENT low end at early steps depends on "that order" being per step. Needs a run; cannot decide by reading.
- N4 mechanism CONFIRMED, "silently" REFUTED. The `over` block uses `after` / `after_early` (onset.py(670):~1431-1437), not the attained part; so an
  upper reading can raise P. But `peak_sized_step` emits `NotMaximal` whenever peak > training gradient (solve.py(670):4044-4052) and `_peak_onset`
  states "attainment not shown (upper readings)" via `bounded_only` (4068-4069). Reported, not silent.
- N5 CONFIRMED: `_peak_onset` (solve.py(670):4055-4076) is DERIVED/BOUNDED by shortfall only; no cone test. (`NotMaximal` is a different notion:
  below the steady update, not "largest stable lr".)
- N6 STANDS WITH FIX: `round_limit = len(graph.tensors) + len(trained)` (onset.py:1214) confirmed; the "proved rank bound" holds only for
  monotone 0/1 cones (T5).
- N7 PARTLY REFUTED (wrong mechanism). `inflated(after, attained)` is empty in the collapse class (degree >= 0 steps are attained,
  `_step_attained` True, onset.py(670):958-965), so `_upper_reads` returns empty there. The 37/39 premise reach comes from `interval_params` +
  `_moved_by` (onset.py(670):1239-1273) attaching NORMALISER_* to every parameter downstream of any recorded `fell` input, independent of `upper`.
  Bloat is real; it sits in the box/fall machinery, not the upper-read reachability.
- N8 CONFIRMED (mechanism): `_peak_onset` comment "behind a normaliser the unaligned one may be the larger" (solve.py(670):4059); eps and P take both
  brackets. Intermediate alignment as a third state is CONJECTURE.
- N9 REFUTED as a difference: #670 passes `history[(p, copy)]`, the UPDATED running max, to `_step_attained` (onset.py(670):~1409). D_B's
  `equiv h.lo eps` is the same running-max test; "cannot arise by construction" is false; C2 S4(iii) (conservative) applies to the calculus too.

### C2 S1-S10
S1 UNCLEAR-CONFIRMED discrepancy: `_eps_key` uses `r.eps_gradient or r.grad` (onset.py:1122-1129) while `_eps_at` reads `eps_gradient or training`
(906-916); staleness needs `r.grad != training` and equal X: CONJECTURE latent.
S2 CONFIRMED mechanism (`_damps_nothing` tests `at.le(g)` on upper readings), but stated: `size_eps` marks `loose` names EPS_DAMPED_ONSET
(solve.py(670):3880-3882).
S3 CONFIRMED (i) heuristic `rounds` (onset.py:1109), (ii) docstring admits P59 Q5 (1103-1105).
S4 (ii) UNCLEAR (not read `calculus.matched_memory`), (iii) CONFIRMED (above). The dead-branch claim UNCLEAR (needs calculus.py).
S5 CONFIRMED in code (condition at onset.py(670):930 and `_step_attained` tests degree < 0 only); no shipped `damped < 0` per C2 (CONJECTURE).
S6 UNCLEAR, minor.
S7 mechanism CONFIRMED (`after == grown and after_early == early`, onset.py(670):~1465 omits history/attained); DIRECTION REFUTED: step k's
`upper` uses `attained` from the end of k-1, which can be lower, so the last recorded flag is spuriously upper (conservative), not a missing mark.
S8 CONFIRMED code (`init = ... if aligned else {}`, `low = ... if aligned else None`, onset.py(670):~1322-1325); effect CONJECTURE.
S9 CONFIRMED code (`dropped[t]` set for every tensor of `error.tensors`, `low.pop(t, None)` only removes those in `low`, onset.py(670):1331-1352).
S10 CONFIRMED: the `size.le(g)` check moved to `loose` / EPS_DAMPED_ONSET (solve.py(670):3880-3882, 3846-3849); stated, not a bug.

## 5. Size claim
Master (QUOTED ranges): `_step_order` 892-905 (14) + `_eps_at` 906-916 (11) + `_damps_nothing` 917-935 (19) = 44 ✓; `Orders` 755-814 (60) ✓,
`_recurrence` 1179-1277 (99) ✓; Overstep + peak 1089-1121 (33) ✓; the ~110 solve lines (3797-3831, 3843-3874, 3949-3995) are mostly plumbing:
`eps_readings` is regime / `own_reading` / stated plumbing around ONE `mono_min` (solve.py(670):3846-3856); `size_eps` also stores eps, the
falling-step size, `loose`, and the damped re-run that sets EPS_DAMPED_ONSET (3852-3882).
- `Orders` cannot be deleted: its consumers (`alignment_params`, `gradient_rests`, `compounding`, `readings.step_one_orders`, `validate.first_step*`,
  `bounds._unbuilt`, `tp/compare`; RESULT section 1) read per-step orders, `first`, `fixed_point`, `bracketed`. A report container stays.
- My estimate (CONJECTURE, by reading): ~120-200 Python lines deleted on master (not 250), against the emitter ~180 lines (D_B 6.2) plus ~1000
  executable and ~750 proof Lean lines (D_B 6.1: 10+90+280+80+120+120+300 and 500+250). Net Python size grows or is flat; Lean grows by ~1.7k.
- #670: of D_B's ~560, ~190 onset (`_upper_reads` 19, `_step_attained` 8, `_moved_by` 19, `interval_params` 16, `_falls_reads` 26, `boxed_state` 22 delete
  cleanly) but history / attained state (~55) becomes an interval pair as big; of ~370 solve lines, `_free/_falling/_corners/_boxed/_record_falls/_falls/
  _largest/_box_issues/_isolated` (solve.py(670):10135-10247, ~113) go, but the corner hunks in `_propagate` / `_backward_sweep` (~70) become the
  `side` argument (they transform, not vanish), and `BoxDiverges` / `Diverges` stay for divergence. Realistic: 250-300 of 560.
- Tests ~2,200: FALLS for most. The files tested (C4 lines 143-153: test_eps_damped_onset, test_eps_gated, test_eps_sizes_breakit, test_gradient_peak,
  test_onset_step_breakit) assert end-to-end exponents that depend on F at a state (e.g. the lr -1.5 test, R_adv C2); under the design F is still
  tested only by those. Only the recurrence-logic subset (min/max, closure, direction) is superseded. CLAUDE.md says proofs replace tests where the
  property is proved; here F-at-state is not proved. Estimate 20-30% of the 2,200.
- Plants: `solve:eps_mismatch` (plants/engine.py:485-488) compares one optimizer's sized eps and eps-damped onsets with a fresh derivation for another
  optimizer (solve.py:3934-3946); a single-derivation cert cannot prove it. FALLS: the plant stays (core-proved checks need no plant only for what is
  core-proved). The `_onset_claimed` plant (engine.py:321) is the same check.

## 6. Verdicts

| Claim | Verdict |
|---|---|
| Thesis 2: certificate = replay-shaped like Cert | STANDS WITH FIX: it certifies recurrence arithmetic only; F stays decided; coverage rows absent |
| Thesis 3: finder is untrusted | FALLS as stated: the finder needs U, a Python twin (H-b) |
| Thesis 4: collapse needs only point facts | STANDS WITH FIX: enclosure facts, `Option eps`, `sizedBy`, F purity, tensor-level masks |
| T1 | STANDS WITH FIX (purity, enclosure) |
| T2 | STANDS WITH FIX (falling eps, undamped sizing) |
| T3 | STANDS WITH FIX; H3 PROVED claim FALLS (onset analysis is not a BFS over `GOp.ins`); R_adv C1.2/C1.4 omitted |
| T4 | STANDS WITH FIX (falling-step lo, tslope decided until stage 4, goldens move) |
| T5 | FALLS as a needed certificate (redundant with T1; slope hypothesis is about F; per-ray ranks) |
| T6 | STANDS WITH FIX: sound proof, but needs max-affine F, excludes zero cycles, ray cells, value-order monotone cones only |
| T7 | STANDS WITH FIX (wording: dead at every fixed T) |
| T8 | STANDS, vacuous behind RMSNorm |
| T9 | FALLS (round count not bounded; P_box only on monotone cones) |
| Syntactic sign / convexity from Expr | STANDS WITH FIX: a linear-form abstract evaluator, not syntactic; saturate keeps BOX_CORNER_PEAK |
| 13 absorbed | FALLS: ~6 clean, 5 need a field or premise (8, 14, 15, 16, 19) |
| Size 250 / 560 / 2,200 tests / plants | FALLS (see 5) |

## 7. Overall: is the certificate worth its Lean?
No, not as specified. Stages S2-S4 (T4-T9, `tslope`, `Expr.signs`, fixed-point certificates; ~1000+ Lean lines) address tier 3 (SGD peaks: 10 lr
rows in 2 zoo sections, no falling-step row, release models degree 0 per RESULT section 1) and rest on facts Python still decides until
`signs_sound` lands. S1 (collapse rows) is the content with value, and it is cheaper without the certificate machinery:
- Keep from RESULT's route: a class check (H1 descriptor degree 0 / damping >= 0, H2 all eps sized and bracketed, which is a by-product of
  evaluating the <= K+1 staircase states) and replace `_recurrence` by static staircase evaluation in the class; keep the recurrence or Thm B's
  box for tier 3 (RESULT O-g is the owner's decision). Same guarantee on the release class (Thm A is a statement about the engine's exponent
  model, R_adv C1), at a fraction of the cost; it removes #670's corner machinery for the class (RESULT section 6).
- If a verified core is wanted, expose `Scale.min`, a `time.step` (U) and `time.closed` / `time.eps` / `time.peak` as core OPS called in the Python
  loop (like `le`, `max`, `add` today), no `timecert` text format, no emitter, no finder twin: ~150-300 Lean lines, single source for U, closure,
  min, max. That is D_B's S1 without the parser. I rate it the best of the three for the same guarantee. CONJECTURE (cost by reading).
- The collapse-theorem's Lean proof (T1 induction + U inactive) is small (~100-200 lines in Proofs/Core); its tie to the engine is the executed
  `staircase`/`epsOf` functions. That counts under CLAUDE.md "Formal work verifies the engine".
The route "build the staircase-collapse class check and delete the tier-3 machinery" is cheaper for the same release-class guarantee but gives up
SGD peak coefficients outside the class unless tier 3 stays or is replaced by the Thm B box (sound, loose by n^(1/2) on G1-type graphs).

## 10-line summary
1. The Lean checker certifies the recurrence arithmetic (min/max/closure) on Python-decided readings; F-at-state, reading-family completeness, onset analysis stay unchecked (>= 75% of soundness-critical lines, 100% of value content).
2. Cert.lean's asymmetry (LP find vs dual check, replayed rule values, rebuilt required rows) has no analogue: iterating Psi to check equals iterating to find, and no coverage rows are rebuilt.
3. The finder must run U: a Python twin of `stepOrder`, against CLAUDE.md; the way out (finder calls Lean) makes the certificate format overhead.
4. T3's H3 "PROVED shortest-path certificate" is false: the onset system is the 625-line static zero analysis, not a graph on `GOp.ins`; R_adv C1.2/C1.4 (tensor onsets, split recurrence) are omitted.
5. T2(c) eps = min is wrong for falling steps (sized at training gradient); `damping` does not disappear (sizing needs the undamped run).
6. T4/T14: lo = hi over-claims attainment for every falling step (`_step_attained` needs matched and g == eps); fix = true formula for lo, cap for hi.
7. T5 is redundant with T1; T6's proof is sound (least fixed point) but needs max-affine F, excludes zero-weight cycles, ray cells and a value-order-monotone cone; T9 does not bound the round count.
8. Mixed-monotone signs are not syntactic (input0 cancels in norm delta, Gen.lean:698); saturate keeps BOX_CORNER_PEAK; `tslope` stays decided until a 300-line `signs_sound`.
9. Of 13 absorbed readings ~6 are clean; 8, 14, 15, 16, 19 need a field or premise; N1, N4 are disclosed premises/reports, N7 and N9 have the wrong mechanism, S7's direction is conservative.
10. Sizes fall: ~120-200 Python lines gone vs ~180 emitter + ~1.7k Lean; most of the 2,200 test lines test F; `solve:eps_mismatch` plant stays. Build the staircase class check plus core ops (step/min/max/closed), not `timecert`.
