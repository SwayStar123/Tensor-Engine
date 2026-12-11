# C2: census of the onset / transient / eps-sizing machinery (master c2b094b52a vs PR #670 = origin/cl-p448-interval-upper)

Nothing was run. Every claim is by reading. Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE. Engine findings are
unexecuted suspicions. Paths: `onset.py` = `tensor_engine/onset.py`, `solve.py` = `tensor_engine/solve.py`. "670" = the #670 head.
Line numbers for 670 come from `git show origin/cl-p448-interval-upper:<path>`. Staircase theorem quoted from
`origin/pro-answers:results/research/transient_irrelevance/RESULT.md` ("RESULT").

## 0. The recurrence in one paragraph (what is being counted)

QUOTED onset.py:1179-1277 (`_recurrence`). State s_k = (`grown`, `early`): per trained parameter the order its accumulated update has
reached, at the representative layer and at the stream block's earliest layer. One round does: forward at the state
(`_forward_at`, 1228) -> `solve.state` (grads, tensor grads, change) -> `_step_order` per parameter (892) -> `after = max(grown, update)`
(1249) -> compare with the steady `mu` (`Overstep`, 1251-1257) -> stop when `after == grown` (1269) or at the round limit (1273).

PROVED from the code: `after[p] = mono_max(grown[p], update[p])` (onset.py:1249), so each parameter's grown order is nondecreasing in k on
every ray. The gradients are not: they are rule evaluations at the state and contain normaliser divisions (negative slopes).

## 1. Table: block | location | lines | category

Categories: (a) generic max-plus / exponent-lattice recurrence, (b) special reading, (c) eps sizing as min over readings,
(d) refusal, (e) stated premise, (f) memo / plumbing. Line counts are range lengths (comments and docstrings included).
The static zero analysis (onset.py:126-750, ~625 lines: `onset`, `invariances`, `gradient_reach`, ...) does not use orders and is not in
this census; neither is the log-onset utility (onset.py:81-125, 45 lines).

### master

| block | location | lines | cat |
|---|---|---|---|
| `NoLimit`, `DegenerateInit` | onset.py:42-50 | 9 | d |
| `TRANSIENT_PROPAGATION`, `TRAINED_ALIGNMENT`, `REFUSED_RECURRENCE` | onset.py:52-79 | 28 | e |
| `Orders` (fields, `at`, `fixed_point`, `bracketed`, `rests_on_alignment`, `first`) | onset.py:755-814 | 60 | a/f |
| `CommonPart`, `alignment_params`, `_alignment`, `GradientRests`, `gradient_rests`, `common_parts` | onset.py:815-891 | 77 | e |
| `_step_order` (undamped + damped branch) | onset.py:892-905 | 14 | a + b(damped) |
| `_eps_at` | onset.py:906-916 | 11 | c + b(damped, falling-always) |
| `_damps_nothing` | onset.py:917-935 | 19 | b(damped=undamped certificate) |
| `_vanishing`, `_at_rate_zero`, `_exceeds_in_limit` | onset.py:936-976 | 41 | b(zero as zeta limit) + d(`NoLimit`) |
| `_forward_at` | onset.py:977-1001 | 25 | b(zero-init forward) + d(`InvalidState`) |
| `zero_init_params`, `init_forward`, `init_reading`, `_zeroed` | onset.py:1002-1053 | 52 | b |
| `orders` (peak default, memo, free vs damped dispatch) | onset.py:1054-1088 | 35 | f |
| `Overstep` | onset.py:1089-1097 | 9 | d |
| `peak_gradients` | onset.py:1098-1121 | 24 | b(peak) + d |
| `_eps_key` | onset.py:1122-1129 | 8 | f |
| `_scoped`, `_orders` (aligned + unaligned brackets, `trained_alignment`), `_start` | onset.py:1130-1178 | 49 | b(bracket) + e + f |
| `_recurrence` | onset.py:1179-1277 | 99 | a core; b inside (early layer, stepping, k=1 INIT coherence, cut) ; d (Overstep, cut) |
| `eps_params`, `WHOLE_MATRIX_EPS` | solve.py:3614-3623 | 10 | c |
| `_column_blocks_unread` ... `_unequal_concat_upstream` | solve.py:3624-3689 | 66 | c (a refusal of a size: concat column blocks) |
| `merged_counts` | solve.py:3690-3718 | 29 | c (`open_mean`) |
| `EpsReading` | solve.py:3719-3733 | 15 | c |
| `labelled_eps_readings` | solve.py:3734-3796 | 63 | c |
| `eps_readings` | solve.py:3797-3831 | 35 | c |
| `executed_eps_readings`, `_other_scale` | solve.py:3832-3842 | 11 | c |
| `size_eps` | solve.py:3843-3874 | 32 | c + d (returns the unsized) |
| `_at_other_scale`, `_state_eps_damped`, `_size_all_eps`, `eps_sized_for`, `eps_mismatch` | solve.py:3875-3910, 3934-3948 | 80 | c/e/f |
| `peak_sized_step`, `_peak_onset`, `_peak_holds_damped`, `_peak_sized_steps` | solve.py:3949-4029 | 81 | b(peak) + e |
| `earliest_layer` (+ `_read_earliest`) | solve.py:7938-~8040 | ~100 | b(earliest layer) |
| `state` | solve.py:8098-8127 | 30 | a (the rule evaluation) |
| `objectives.py` (whole; no onset logic) | objectives.py:1-93 | 93 | seed only |

Master total in the recurrence / eps path: onset.py 1054-1277 + 892-1001 + 755-891 ~ 520 lines; solve.py 3607-4029 ~ 420 lines;
plus `earliest_layer`/`state` ~130. About 1070 lines for the machinery, of which the max-plus core (`_step_order`, `_recurrence`,
`state`) is ~145 (14%).

### #670 additions (numstat: onset.py +216/-20 now 1473 lines; solve.py +413/-88; objectives.py +18/-0; assumptions.py +55/-7; calculus.py +35/-8)

| block | location (670) | lines | cat |
|---|---|---|---|
| history-max + falling-step cap in `_step_order` | onset.py:913-938 (was 14, now 26) | +12 | b |
| `_upper_reads` | onset.py:939-957 | 19 | b(upper) |
| `_step_attained` | onset.py:958-965 | 8 | b(attained) |
| `Orders.upper`, `interval_inputs`, `upper_at`, `bounded_only`, `first` edits | onset.py:~774-835 | ~30 | b/f |
| `interval_params` | onset.py:1239-1254 | 16 | e |
| `_moved_by` | onset.py:1255-1273 | 19 | e/a (reachability closure) |
| `_singular_kinks` | onset.py:1274-1282 | 9 | b(kink) + e |
| `_falls_reads` | onset.py:1283-1308 | 26 | e (chooses which premise a box read rests on) |
| `boxed_state` (drop box on `BoxDiverges`) | onset.py:1331-1352 | ~22 | b + d |
| `history`, `history_upper`, `attained`, `order`, `inflated`, `taken`, `moved_upper`, `out.upper` in `_recurrence` | onset.py:1388-1445 | ~55 | b |
| `init`, `low`, `fell`, `dropped` setup, `_singular_kinks` call | onset.py:1322-1330, 1366-1368 | ~12 | b |
| `_free`, `_falling`, `_corners`, `LOWERED`, `_boxed`, `_record_falls`, `_falls`, `_largest`, `_box_issues`, `_isolated`, `_by_channel` | solve.py:10135-10247 | ~115 | b(box/corners) |
| `_EvalContext` fields low/fell/boxed/box_issues/unsolved | solve.py diff +12 | 12 | b/f |
| `_propagate` corner reads (delta rules) | solve.py diff hunk @9693 | ~+25 | b |
| `_backward_sweep` corner reads | solve.py diff hunk @10051 | ~+45/-15 | b |
| `state(low=, fell=)`, `BoxDiverges`, `_refused`, `_unsolved_streams`, `Diverges.path` | solve.py:8210-8280 | ~70 | b + d |
| `earliest_layer(like=)` | solve.py:8045 | ~+8 | b |
| `EpsReading.upper`, `unattained_readings`, `reading_attained`, `seed_read_params`, `training_gradient`, `loose` in `size_eps`, `_steps_hold`, `eps_unsettled` | solve.py:3835-3990, 4079 | ~+110 | c + d + e |
| `forward_premises`, `_row_premises` split | solve.py:2735-2780 | ~+35 | e |
| `_forward_free`, `_check_frozen` edit | solve.py:5639 | ~+15 | f (frozen params) |
| `seed_attained` | objectives.py:~49-64 (diff +18) | 18 | e (a law-dependent Boolean) |
| `matched_memory` (Optimizer + Transform + Kronecker), `HYBRID_FALLING_STEP`, `FALLING_STEP` rewording | calculus.py (+35/-8) | ~35 | b + e |
| six new `Stated` + `EPS_DAMPED_ONSET` / `UNIT_LOSS_GRADIENT` rewording | assumptions.py (+55/-7) | ~55 | e |

## 2. Special readings inventory (the owner's "growing set")

Each line: what it is, path:line, its algebraic operation, and whether one operator of an interval-tropical recurrence could express it.
"Interval-tropical" below means: state in pairs (lo, hi) of exponent vectors, the semiring (max, +) for sums over paths / copies / time, and
the mixed-monotone embedding for negative-slope (normaliser) edges (lo and hi swapped across a negative edge). All "could" statements
are CONJECTURE unless a PROVED note is attached.

### On master (11)

1. Representative vs earliest layer: `early`, `update_early`, `layers`, `readings[p][-1]` (onset.py:1210, 1237-1240, 1250; `solve.earliest_layer` 7938).
   Operation: max over a finite family of copies (tropical sum over the copy index). Yes: a second index on the same state, one operator.
2. Aligned vs unaligned bracket: `_recurrence(..., aligned)`, `Orders.lower`, `trained_alignment` (onset.py:1135-1158, 1179-1181).
   Operation: the same recurrence under two rule versions (coherence INIT vs TRAINING); the result is read as min or max over the pair. It is
   a parameter of the rule, so a projection onto one of two operators. As an interval component: lo = unaligned, hi = aligned holds only
   where the aligned read is the larger, which RESULT (section 5 / spec) says is false behind a normaliser (onset.py comment at solve.py:3964).
   Not one operator unless the bracket is made an explicit interval axis.
3. INIT coherence at k = 1, TRAINING at k > 1: `scale = ... if aligned and k > 1` (onset.py:~1227), `built_by` (1193-1198). Operation: a
   k-dependent rule version (time-indexed operator). Yes, as a time-varying operator; the engine's version is hard-coded to the step 1 / 2 split.
4. Damped vs undamped step: `_step_order` damped branch (onset.py:900-904), `_eps_at` (906-916), `_damps_nothing` (917-935), `orders` free/damped
   dispatch (1054-1088). Operation: g -> mu + (max(g,e)-s)d + (g-max(g,e))*damped, a piecewise-linear function with a min (g - max(g,e) =
   min(g-e, 0)). Not tropical-linear (min in a max-plus context); it is a tropical rational function. Expressible as a max-plus operator only
   by splitting into two regimes; `_damps_nothing` is the certificate that one regime applies.
5. Zero as a formal limit: `_zeroed`, `_vanishing`, `_at_rate_zero`, `_exceeds_in_limit`, `_forward_at` (onset.py:936-1053). Operation: zero = -inf
   realised by an infinitesimal axis zeta and a limit (a projection to the zeta -> inf ray), with a max-of-mins normal form and refusal when the
   limit does not exist (`NoLimit`). In tropical terms: the -inf element of the semiring. One operator (the semiring zero) in the idealised
   setting; the engine's version needs the extra axis because exponents have no -inf.
6. Stepping at zero gradient: `stepping`, `on.moved`, onset.py:1191, 1246-1248. Operation: a constant source term (update := mu with no gradient).
   Yes: a constant edge from a source node.
7. Peak-sized lr (SGD): `peak_gradients` (onset.py:1098-1121), `sized = training.max(peak)` (1200), `_peak_sized_steps` (solve.py:3997). Operation: an
   outer monotone max-plus iteration on P wrapped around the recurrence (P := max(P, g) at each Overstep), then lr = mu - P. A tropical fixed
   point of the pair (P, state), not a reading of the inner recurrence. Could be the same operator at a larger state (P as a component whose
   update is max with the over-stepping gradient). Termination open (section 5).
8. Falling step: eps read in the undamped run too (`_eps_at` 910-912, `FALLING_STEP`). Operation: a different reading of eps (a parameter of the
   rule, not an exponent operation).
9. Per-entry / row-slice readings: `slice_gradients`, `slice_steps`, `WHOLE_MATRIX_EPS` (solve.py:3614, 3770-3790). Operation: min over a family of
   readings (indexed by row slice). Yes: tropical product over the index set (eps = min).
10. Two gradient scales in one eps: `EpsReading(scale=...)`, `_at_other_scale` (solve.py:3775-3880). Operation: min over two rule versions (same as 2).
11. Open mean / unproven placed reads: `open_mean`, `proven_grad` (solve.py:3693-3718, 3760). Operation: a flag that removes step readings from the
    min (a mask), plus a lower-bound reading substituted for an unplaced read. A projection / mask on the reading family.

### Added by #670 (8)

12. History-max: `_step_order(..., history)` (onset.py 670:913-938), `history` dict (1388-1409). Operation: h_k = max(h_{k-1}, g_k), then read g := max(g, h). A
    second state component with a self-loop of weight 0, i.e. exactly the tropical sum over time. PROVED to be one operator: it is the
    max-plus "memory" the semiring already has; it needs only a state variable. Yes.
13. Falling-step cap: `degree < 0 and eps_at is not None` branch (913-930), matched vs unmatched (`calculus.matched_memory`). Operation: a constant
    (ignores g) when memory matched, else cap + max(g, h) - eps. A projection of the rule onto its eps-side supremum (the sup over the damping
    peak) plus a Boolean. Yes as a different piecewise piece of #4; no for the Boolean.
14. Upper vs attained: `Orders.upper`, `_upper_reads`, `_step_attained`, `inflated`, `attained`, `taken` (onset.py 670:939-965, 1388-1445). Operation: a second
    component per quantity marking a reading as an upper bound only; propagated by reachability (`_upper_reads`), consumed by `first` and
    `EpsReading.upper`. Interval (lo, hi) with lo = hi meaning attained, lo < hi meaning only the bound. Yes: this is exactly the interval
    component; the engine encodes it as a Boolean mask plus reachability instead of a numeric lo.
15. Box / corner interval read: `low`, `_corners`, `_free`, `_falling`, `_largest`, `_boxed` (solve.py 670:10135-10247; onset.py 670:1322-1352). Operation:
    interval extension of a non-monotone rule by max over the corners of the box [init order, upper order]; sign split probed by lowering an
    input (`_falls`). This is the mixed-monotone embedding done by probing. Yes: one operator, if the sign split is read from the rule's slope signs instead of probed.
16. Dropped box: `BoxDiverges`, `boxed_state` catch (solve.py 670:8254; onset.py 670:1331-1352). Operation: projection of an interval input to its hi end
    when the box has no finite state. Yes: a refusal-then-widen = projection to hi.
17. Singular kink density: `_singular_kinks`, `INIT_KINK_DENSITY` (onset.py 670:1274-1282). Not an exponent operation: a Boolean fact about the init
    law at a kink. No (premise sheaf, not recurrence).
18. Seed attainment: `seed_attained`, `seed_read_params`, `unattained_readings` (objectives.py 670:~49; solve.py 670:3943-3965). Boolean fact about the loss law;
    marks readings as upper. No (it is a premise-derived mask feeding #14's flag).
19. Loose eps: `loose` in `size_eps` (solve.py 670:~3920), `EpsReading.upper`, `_steps_hold`. Operation: a mask over the eps readings (eps sized
    at min, but flagged where any reading is an upper bound). Mask over #9 / #14.

Count: 11 on master, 19 on #670 (+8, +73%). Of the 19, expressible as one operator of an interval-tropical recurrence (CONJECTURE): 1, 3, 5, 6, 9, 10, 12,
14, 15, 16 (10); needs a rule-version parameter rather than an exponent operation: 2, 4, 8, 13 (4, partly 4 is a min); an outer fixpoint:
7; masks / Booleans about laws, not exponents: 11, 17, 18, 19 (4). The shape: the exponent-valued ones collapse into
{max over families, memory self-loop, interval (lo, hi) with mixed-monotone swaps}; the rest are facts about laws that belong with premises.

## 3. Totals

| quantity | master | #670 |
|---|---|---|
| `onset.py` lines | 1277 | 1473 (+216 / -20) |
| `solve.py` (the diff) | 3607-4029 eps/peak ~ 420, + earliest_layer/state ~130 | +413 / -88 |
| `objectives.py` | 93 | 111 (+18) |
| `assumptions.py`, `calculus.py` | n/a | +55/-7, +35/-8 |
| tensor_engine/ total of the whole #670 diff | | +798 / -160 across 15 files |
| whole #670 diff incl. tests / goldens | | +4224 / -2236 across 61 files; `tests/test_interval_upper.py` alone +582 |
| the five files above | | +737 / -123 |

Stated premises the recurrence path attaches (QUOTED unless noted):
- master, fixed names: `TRANSIENT_PROPAGATION`, `TRAINED_ALIGNMENT`, `REFUSED_RECURRENCE` (onset.py:52-79), `EPS_DAMPED_ONSET` (assumptions.py:906) = 4 core;
  plus `EPS_BELOW_TRAINED_GRADIENT` (solve.py:4137), `SGD_PEAK` (4022), `INIT_SIZED_STEP` (4083) on the peak / eps path = 7. Conditional on `reading`: "unsettled
  built shares", `joint_rule(Checked.BOUNDED)`, `NESTED_BUILT_SHARE` (onset.py:1159-1178). Unbounded family: `provenance.backward_regimes_at` regimes (onset.py:1204-1206, solve.py:3827).
- #670, new: `NORMALISER_INIT_ATTAINED`, `NORMALISER_INIT_ROWS`, `INIT_KINK_DENSITY`, `BOX_CORNER_PEAK`, `NORMALISER_NO_CANCELLATION`, `NORMALISER_ATTAINED`
  (assumptions.py diff, 6), plus `HYBRID_FALLING_STEP` (calculus.py diff) = 7 new; `EPS_DAMPED_ONSET` and `UNIT_LOSS_GRADIENT` widened. Core = 4 + 6 = 10;
  broader = 7 + 7 = 14. Dynamic additions: `floor_attained("output", t).remainder`, `forward_premises(...)` (a row's own premises + `noncancelling`).
- Reach (QUOTED from RESULT section 6): the `NORMALISER_*` premises attach to 37/39 (Llama), 81/83 (V4.1) and 58/60 (K3) parameters. `interval_params` + `_moved_by`
  attach them to every parameter whose later gradient reads anything the falling input's upstream parameters move (onset.py 670:1239-1273).
- RESULT (section 6): "Under Theorem A those premises are not needed for sizing. They remain only as attainment reports."

## 4. Fixed point and convergence

What `_recurrence` does (onset.py:1214-1275): `fixed_start = max(1, last)` (last = largest static onset step), `round_limit = len(graph.tensors) + len(trained)`.
After step k > fixed_start: return when `after == grown and after_early == early`; at `k >= fixed_start + round_limit` set `converged = False` and return.
The comment (1270-1272): "integer slopes stabilise within one round per quantity (Bellman-Ford, no positive cycle); a fractional slope may converge only
geometrically: at no fixed step". Consequences of `converged False`: `Orders.first` None (onset.py:801-812), `fixed_point()` None, `bracketed` False, so `size_eps` leaves the
eps unsized (solve.py:3843-3874), `peak_gradients` refuses (onset.py:1115-1118).

PROVED (standard max-plus, plus the code fact in section 0): if the state-to-update map U is max-plus linear with slopes in {0,1} and no negative slopes
(F(s) = max(s, A (x) s + b), A a matrix of additive weights on the N = T + P state variables), then the iterates are nondecreasing, F has a least fixed point
above s_0 iff the maximal cycle mean of A (self-max loops included, weight 0) is 0 (no positive cycle), and in that case the iteration
reaches it in at most N-1 rounds after the sources are in (Kleene star / Bellman-Ford). `round_limit` = N is exactly this bound. If a positive cycle exists the
iterates grow without bound and the engine meets `Overstep` (any bounded steady `mu`), so no fixed point is claimed.

Karp's algorithm computes the maximal cycle mean in O(N M) exact rational arithmetic; PROVED that it decides "positive cycle (diverge)" vs "no positive cycle
(finite convergence in <= N rounds)" in the max-plus-linear class, and the limit is the Kleene star. For that class it replaces the round limit with an exact decision.

Where it stops being exact (PROVED by counterexample): scalar x_{k+1} = max(x_k, r x_k + b), 0 < r < 1, b > 0 converges to b/(1-r) geometrically and never
reaches it in finitely many rounds in exact rational arithmetic; the engine cuts it and reports "no fixed step". Karp does not apply (slope r is not 0/1),
though the limit x* = b/(1-r) is computable.

CONJECTURE (monotone convex case): if every entry of the step map is nondecreasing in the state and convex piecewise linear, F(x) = max_i (A_i x + b_i),
A_i >= 0 with fractional entries, then the least fixed point above s_0 is the optimum of the LP "minimise sum x s.t. x >= A_i x + b_i, x >= s_0" (Knaster-Tarski:
the least fixed point of a monotone map is the least pre-fixed point), which the engine's exact-rational LP can solve; finite-step attainment holds iff the iterate
sequence hits x* exactly (decidable by simulating at most as many rounds as the rational denominators allow, bound not derived). The cycle quantity is the spectral
radius of the max-times slope matrix, not a cycle mean. CONJECTURE: on the shipped zoo `converged False` never fires (RESULT section 1: "Overstep, recurrence refused,
`DegenerateInit`: 0 rows" counts refusals, not cuts, so cuts are not established).

CONJECTURE (non-monotone, with normalisers): a normaliser has a negative slope (it divides by its input). F is then not monotone and neither Kleene nor the LP
applies; #670's box / corner read is the standard mixed-monotone embedding (evaluate F on (lo, hi) with lo and hi exchanged across negative edges). Under it the doubled
system (lo, hi) is monotone, so the monotone analysis applies to the doubled state; this is exactly special reading 15 in operator form.

Relevance (QUOTED, RESULT section 3): for degree-0 steps with every eps sized and the run bracketed, the recurrence is <= K+1 rule evaluations at static staircase states
("Each q in the cone has update order exactly mu_q from tau_q on: no Overstep, and the run converges at K+1"). Karp, round limits and boxes only matter in tier 3: SGD-like
steps (slope = degree, integer for shipped descriptors), falling steps, unsized eps.

## 5. Suspected engine bugs (UNEXECUTED; each is a suspicion with its reasoning)

S1. `_eps_key` change (onset.py master 1124 `r.eps_gradient or r.grad` vs 670 1184 `r.eps_gradient`). Reasoning: `_eps_at` reads `eps_gradient or training` (onset.py:906-916),
    where `training` = `steady["grad"]` = the TRAINING-scale state's gradient (`_start`, 1159-1178), not `r.grad` (which is the derivation's scale; INIT by default). On master an
    unsized parameter with `r.grad = X` and a sized one with `eps_gradient = X` produce the same key although the recurrence reads `training` in the first case. Both keys sit in
    the same derivation's memo and `size_eps` mutates `eps_gradient` in place (solve.py:3856), so a stale hit is possible only if training != r.grad and X equals both. 670's key (None for unsized)
    is the correct distinction, so this reads as a bug fix on master with a latent staleness there. CONJECTURE: no golden changes on master from it. Residual on 670: the key
    still omits `r.grad_peak` (carried by `sized`, fine) and the damping group switch, no new hole found.
S2. `_damps_nothing` skip conditions (onset.py:917-935). `continue` when `at is None` (no damping read) or when the undamped recurrence also reads eps (`_eps_at(..., False)` not None: falling
    steps). Both are sound in master: nothing damps, or damped == free by definition. Suspected gap on 670: the test `at.le(g)` runs against readings that may be flagged `upper`
    (`Orders.upper`); eps = min over readings includes the upper ones, so `eps <= upper reading` holds by construction while the true gradient may sit below eps. `_damps_nothing` then returns
    True and `orders` returns the undamped run as the damped one (onset.py:1054-1088); `size_eps` states `EPS_DAMPED_ONSET` for such a name (`loose`, solve.py 670:~3920) but the orders reported to
    other consumers (`alignment_params`, `gradient_rests`, `compounding`) are the undamped ones. CONJECTURE.
S3. `peak_gradients` monotonicity (onset.py:1098-1121). PROVED nondecreasing (`peak[p].max(g)`). Not shown: (i) termination within `rounds = len(tensors) + len(peak) + 1`: each round
    raises one parameter's peak on a lattice of rational exponent vectors that has no finite height; the bound is a heuristic and failing it is a refusal (`DerivationError`), so sound but
    possibly incomplete; (ii) leastness: raising P lowers a step, which can raise another gradient behind a normaliser, so the final P need not be the least stable one, the lr may be below
    maximal (docstring admits "open, P59 Q5"). Also `Overstep.grads` holds the gradient at the first overstepping step only; later steps overstep in later rounds, so more rounds than the bound
    is possible. CONJECTURE.
S4. `_step_order` falling-step branch when `matched_memory` is false (670 onset.py:925-929): returns `cap + max(g, history) - eps_at`. (i) `history` is per recurrence and per copy, so the window's largest gradient
    from the other bracket, from steps before onset (g None are skipped at 1396) or from the init-scale reading is not included. (ii) `calculus.matched_memory` defaults False (`Transform.matched_memory`), True only
    where `every == 1`, so every other falling transform is read at the Thm O10.1 (i) bound; this raises no premise but yields `Overstep` refusals for unmatched falling steps (a completeness loss, not unsound).
    (iii) `_step_attained` tests `g == eps_at` against `history[(p, copy)]`, the running max, not the current g (670:1409): a reading exactly at eps at one step is flagged upper when another reading is larger. Conservative.
    The branch `eps_at is None` for degree < 0 falls through to the plain formula and ignores `history`; it is unreachable because `calculus` raises for an undamped falling step (calculus.py diff, line ~262-268): dead code, a CLAUDE.md "no dead code" item. CONJECTURE.
S5. History-max for steps with damped degree < 0 (670 onset.py:930 `degree >= 0 and (damped is None or damped >= 0)`). For a step with degree >= 0 and damped < 0 the step falls in g below eps, so an upper reading of g underestimates it
    and neither history-max nor `_step_attained` (which tests `degree < 0` only, 958-965) flags it. No shipped transform has damped < 0 (QUOTED calculus.py: the `below_damping_degree` implementations return 1 or None), so this is a latent hole in a
    general rule. CONJECTURE. Separately: for degree 0 history-max is a no-op, and for degree > 0 it is subsumed by raising P to the largest gradient read (`peak_gradients`), so its only effect is the `upper` marking (PROVED from the formula: `mu + (max(g,h) - P) * 0` is mu; with P >= every earlier g the max is below P).
S6. `first()` with upper readings (670 onset.py:815-826). `fixed_point()` (unchanged) counts an upper-only read as a fixed point; `first()` returns None for it. The two differ on a run whose last steps are all upper, so
    `PEAK_STEP_ONSET` reports "attainment not shown" while `fixed_point()` is a number: consistent in meaning ("stable, not attained") but a consumer reading only one gets the other story. Index use is consistent:
    `upper_at(q, n, k-1)` indexes `upper[k-2]` (step k-1). The guard `bool(self.upper)` makes master-built `Orders` safe. Minor.
S7. Convergence test omits the new state (670 onset.py:1465): `after == grown and after_early == early` ignores `history`, `history_upper`, `attained`, `attained_early`. Step k+1's upper flags
    read `attained` as updated at the end of step k, so the flags can still change one round after the recurrence returned, and the last `out.upper` entry may not be its fixed point. Reasoning only; the effect would be
    a missing `upper` mark, i.e. an attainment over-claim in `first()` and `EpsReading.upper`. CONJECTURE.
S8. The interval read is aligned-only (670 onset.py:1322-1325 `init = ... if aligned else {}`). The `lower` bracket reads a normaliser's input at its upper order with no box, while eps (a min) and `peak_gradients` (a max)
    consume both brackets. For eps a reading at the upper order of a falling input is lower than the box maximum (safe for a min), but for the over-step check it can underestimate the gradient at INIT coherence, so a corner over-step
    visible only in the unaligned bracket may be missed. CONJECTURE (the engine's own note, solve.py:3964, says the unaligned bracket may be the larger behind a normaliser).
S9. `boxed_state` drop loop (670 onset.py:1331-1352): on `BoxDiverges` it sets `dropped[t]` for every tensor in `error.tensors` but pops only those in `low`; a tensor with no box gets a stale `dropped` reason
    that `_falls_reads` later attaches as `NORMALISER_ATTAINED.refused_by(...)` on a read that never had a box. Premise text only. `low` and `dropped` persist across rounds and the lower bracket is untouched (S8).
S10. `size_eps` for falling steps on 670 (solve.py 670:~3900-3930): eps is set to `training_gradient` before reading, and `eps_readings` no longer checks `size.le(g)` for every reading; the check moves to `loose` and `EPS_DAMPED_ONSET`.
    The undamped-run self-consistency (RESULT: "a falling step's ε is read in the undamped run too, so its sizing is a self-consistency check, not a pre-sizing") is therefore stated, not decided. Not a bug; a place a hand-coded check was weakened to a premise.

## 6. Observations for the calculus question

1. QUOTED (RESULT section 3): for the class {degree 0, every eps sized, run bracketed} the recurrence equals <= K+1 static evaluations (staircase collapse); K is `last` (onset.py:1213).
   In that class special readings 12, 13, 14, 15, 16, 8, 7 are all vacuous (no history effect, no falling step, no peak, no box). They exist only for tier 3.
2. The census splits cleanly: ~14% of the lines are the generic recurrence; the rest is readings. The growth from master to #670 (+8 readings, +6 premises, +196 lines in `onset.py`, +413 in `solve.py`) is
   entirely tier-3 and entirely interval / mask machinery.
3. CONJECTURE: an interval-tropical state (lo, hi) with a memory component and mixed-monotone swaps would absorb 10 of the 19 readings as one operator and turn the Booleans (14, 17, 18, 19) into
   lo = hi tests; the remaining ones (rule-version parameters 2, 3, 4, 8, 10) are choices of which rule to evaluate, not operations on exponents.
