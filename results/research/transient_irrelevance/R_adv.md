# R_adv: adversarial referee of the converging claims C1-C6

Read-only, by hand, nothing run. Code read at master b544cda399 (`onset.py`, `solve.py`, `parts.py`, `calculus.py`,
`tests/test_gradient_peak.py`) and `git diff master...origin/cl-p448-interval-upper`; spec v3 via `git show`.
Paper quotes checked in `references/papers/tp4b/TP4b.tex` (lines 200, 688, 1380, 1422): all four as cited.

## Verdicts

| claim | verdict |
|---|---|
| C1 staircase / collapse | CONFIRMED WITH CORRECTION (P1a mis-indexes the staircase; hidden hypothesis for `stepping`) |
| C2 master `plain` shortcut bug | GAP: the line is as described, the coefficient miss (lr -1 vs -1.5) is NOT established; likely wrong via the unaligned bracket |
| C3 direction | CONFIRMED WITH CORRECTION (one extra raise path, one wording fix) |
| C4 planned work | CONFIRMED WITH CORRECTION (the "cannot move eps at all" phrasing is false; 3b lowers eps) |
| C5 transfer | CONFIRMED WITH CORRECTION (T3(i) hypothesis; "finite or never" needs two qualifiers); adjudication below |
| C6 exhaustiveness | CONFIRMED (additions are statements or static) |

## C1. Staircase theorem

What I tried and could not break:
- **Circularity of sizing.** Resolved by construction, not circular. `labelled_eps_readings` runs
  `orders(d, optimizer, damping=False)` (solve.py ~3712) and `_eps_at` returns None when `damping` is False for any
  degree >= 0 step (onset.py ~907-914), so the readings eps is sized from are the undamped states. The damped
  recurrence is then the undamped one exactly when `_damps_nothing` holds (onset.py 917, used at 1084), i.e. every
  sized eps is at or below every reading both brackets and layers meet. So P1a (vi) is the engine's own shortcut.
  It needs ALL names sized: an unsized name has eps = training gradient, damps (u < mu), leaves F, and taints every
  parameter whose cone it is in (P1a's F1 says so; keep it in the theorem statement).
- **Update = mu at a CLT-small first gradient.** True in the engine's arithmetic: degree 0 gives `mu + (g - sized)*0 = mu`
  for any order of g, given `eps_at.le(g)`, which sizing enforces on the unaligned bracket (that is where the n^-1/2
  seeds live). Truth is a different matter: the seed's sign is Gaussian (P2a class B), so the step is Theta(1) with a
  random sign. The order claim holds; coherence of that step with the inputs is read by the aligned bracket as aligned
  (`changed = TRAINING if aligned`, onset ~1262), which is right for rank-one outer-product matrices and wrong for a
  scalar sum-gate; the lower bracket covers the latter. Not a counterexample to the order statement.
- **Momentum, Adam bias correction.** Degree 0 returns mu regardless; truth needs beta2 >= beta1^2 (B1 C4) and
  beta2 > 0; P1a states both as [N] and separates engine-equivalence from soundness. Heavy ball is degree 1, so outside
  F. Fine.
- **Depth copies (`update_early`).** Same function at the earliest layer's reading; the layer readings are in the eps
  min (labelled_eps_readings, `layer_grads`, `run.layer_grad`), so F1 covers both copies. Fine.

Corrections (must-fix):
1. **P1a indexes the staircase by `on.update`; the code steps by `on.moved`.** For a `stepping` parameter (L2 coupled
   into a normalised step, `Optimizer.steps_at_zero_gradient`) `moved = 1` (onset.py 707) and `_recurrence` sets
   `update = mu` while its gradient is still None (lines 1246-1248), so `grown` becomes mu at k = 1. P1a's E2 ("a None
   gradient gives a None update for every optimizer") and its sigma_k (parameter at steady from `o_q` = update onset)
   are false for these. P1b's Thm 2 already uses `tau_q = on.moved[q]`: use that in P1a.
2. **K is undercounted in P1a.** The loop returns at `k > fixed_start = max(1, last)` and `last` ranges over
   `on.update`, `on.grad` AND `on.change` (onset.py ~1214). Also state k depends on `built_by(k-1)`, whose dead shares
   come from `on.grad > k` (tensor-gradient onsets), a time-indexed coordinate that is not a parameter's growth. The
   corrected statement: "the recurrence equals at most K'+1 rule evaluations, K' = max finite onset over update, grad,
   change, at the states indexed by all three onset kinds". P1b's tau_c coordinates have this right.
3. **Hidden hypothesis for `stepping`.** Their update = mu before any loss gradient is asserted with no eps reading:
   the gradient they see is lambda W alone, and `labelled_eps_readings` has no reading for it. It rests on the
   `ZERO_PRODUCTS` statement ("finite only while eps or (lambda W)^2 does not vanish", assumptions.py ~1090). Add it
   to the ledger: [S] eps <= lambda |W| at the stepping parameter, stated, not derived.
4. **Slice readings come from a second recurrence.** `parts.slice_steps` runs `orders` on the split graph, whose
   slices have their own onsets. Thm 1 applies to each recurrence separately; eps is the min over the main staircase
   and the split-graph staircase (and the steady slice readings). State it so; it does not break the theorem.
5. **#670 is not the staircase.** `boxed_state` reads every rule at its falling inputs' init orders and the corners at
   every step of the aligned recurrence, for clean parameters too. P1a's "box collapses to a point" is about the exact
   semantics (and the proposed replacement), not about what #670's code computes; on #670 the eps min still includes
   those over-reads (A1: "value unchanged by the flag"). Say "replacing #670's recurrence by the staircase would change
   it" rather than "equals".
6. **Unsized spill-over.** In `size_eps` a single refused reading, a cut or non-bracketed run, or an Overstep out of the
   undamped sizing run (e.g. an Adam parameter with a stale falling-step neighbour on #670) returns `names`: the whole
   group falls back to training, not just the offender. Part of Prop 4.2; keep it in the theorem's refusal clause.

## C2. Master `plain` bug

Line by line on master:
- Line ~1234: `plain = not dormant and all(grown[p] == scales[p].grown for p in zero_init)`; `zero_init` is only the
  exactly-zero trained parameters. With U zero-init, after step 1 `grown[U] = update_1(U)`; for SGD sized at U's
  training gradient that is mu_U = `scales[U].grown`, so `plain` is True at k = 2 and `forward = derivation.forward`
  (steady). W_r (nonzero-init, first update at k = 2) is therefore in the steady forward at k = 2. Also, a graph with no
  zero-init parameter has `plain` True from k = 1. As a statement about the code, B1 / P1a E7 hold.
- **The coefficient claim does not follow.** `orders` runs BOTH brackets and `peak_gradients` raises P on an Overstep
  from either. The lower bracket reads gradients at `GradientScale.INIT` at every k (`scale = TRAINING if aligned and k > 1
  else INIT`). B1/P1a only follow the aligned bracket's TRAINING read at k = 2 (d^0).
  Evidence the INIT read is already d^{1/2} under a plain forward: `tests/test_gradient_peak.py`
  `test_init_gradient_above_the_training_gradient_sizes_the_sgd_lr` uses the same graph with U NONZERO-init. There
  `zero_init` is empty, so `plain` is True from k = 1 (steady forward) and k = 1 is INIT scale: exactly the pair
  (INIT scale, plain steady forward). The test asserts `width(first) == 0.5` and lr exponent -1.5 on master. For
  zero-init U the lower bracket at k = 2 is the same pair with U nonzero, so it should read d^{1/2} too, overstep
  (d^{-1/2} > mu = d^-1), and raise P: lr -1.5, no miss. B1's own argument ("the exponents must agree: any difference
  is a miss") is a prediction, not a result, and it ignores the lower bracket. I cannot exclude that the d^{1/2} in the
  test comes from `state` rebuilding the normaliser input under the INIT assumption (then the same holds at k = 2).
  Either way the one place a difference could arise is whether `U`'s grown part, as read in the lower bracket's
  `built_by(1, INIT)` shares, is nonzero at k = 2. Unresolved without the plant.
- **What would still be wrong on master if E7 is real:** the aligned bracket reads steady growth at steps where W_r has
  not moved, so (a) aligned-bracket readings, hence the eps min where the aligned reading is the minimum, and
  `PEAK_STEP_ONSET` records can differ from the staircase; (b) for a graph with no zero-init parameter the k = 1 forward
  is steady, so E0 is read as E1 (P1b Thm 4(iii)). Whether either moves a coefficient is not shown anywhere.
- **#670:** does not touch `plain` (`grep plain` on the branch: same three lines). It catches the corner through
  `low`/`falls`, an interval read independent of `plain`.

Verdict: GAP. Must-fix: do not state "master under-sizes the SGD peak (-1 vs -1.5)" as a result; state it as a
prediction with the plant (`normalised_projection(zero_init unembed)`, assert lr exponent) and the competing prediction
(-1.5 via the lower bracket). The staircase replacement is still the cleaner semantics, but it is not "fixing a
coefficient bug" until the plant says so.

## C3. Direction

Confirmed: a sized eps is `mono_min` of a superset of the steady readings (eps_readings, `r.grad` and
`other.params[name].grad` always present), so it is at or below the steady-only value; SGD lr = mu - step_entry(P) with
P >= `r.grad` (peak starts there, `peak_gradients`), so at or below. wd: `calculus.weight_decay` -> exponent wd = 2 ratio -
lr (claims/schedules.py WEIGHT_DECAY_EQUILIBRIUM); a lower lr raises wd by exactly that amount; lr*wd has exponent
2 ratio, independent of transients.

Corrections:
- P1b Thm 5(iii) says that with radius "init" the ratio is "also lr-independent". True of the ratio only; wd is still
  2 ratio - lr, so wd rises by exactly lr's fall in BOTH radius modes. Reword: "lr*wd is transient-free in both".
- The only raise is "unsized fallback to the training gradient", but its trigger is global (C1 item 6): one refused
  reading or one Overstep in the undamped sizing run unsizes every name of the group, so a transient in one
  parameter's cone raises eps of unrelated parameters. Direction claim unchanged; the scope of "unsized" widens.
- "Never above steady-only" is relative to a hypothetical steady-only sizing (min of own-scale, other-scale, layer and
  slice readings), not to anything the engine computes; say so.
- Under #670 upper-only readings sit in the min and only lower eps further; consistent with the direction, but the
  value may then be below the true minimum gradient (eps too small, flagged `EPS_BELOW_TRAINED_GRADIENT`, not a damping
  risk). The unsound direction is a reading above the truth being the minimum (damps): that is what `EPS_DAMPED_ONSET`
  states.

## C4. Planned work

- **"K_S cannot move eps unless the other-scale reading is pruned": false as phrased.** `EpsReading(other...grad)` (INIT
  coherence at steady growth, solve.py ~3724) is always in the min, so it CAPS how far eps can rise; it does not
  prevent a rise. For a gradient rising in the state, lower-bracket readings are nondecreasing in k, so the min is the
  reading at k = f_p (first gradient step). If f_p >= 2 and K_S certifies alignment is built by f_p, that unaligned
  reading is pruned, and eps rises to min(E1, aligned readings), which is strictly above the pruned value whenever
  the growth at f_p is below steady (the lower-bracket reading at partial growth is below E1). Correct statement
  (P1b Thm 8's own text is right, the question's summary is not): "K_S / windows can raise eps, by at most up to E1
  and the remaining readings, and only when the min is a lower-bracket reading at k >= 2 below E1 and below the k = 1
  reading." On release models spec v3 states "no exponent moves", consistent.
- **Task 3b lowers eps.** Spec v3 3b: "eps's exponent moves only where an exact order below every reading is derived":
  eps moves DOWN where the engine's reading is an over-read (upper-only, #670). So "exact eps-leader orders can only
  raise eps toward the box value" is wrong for 3b. And it is not "never needed for soundness": today the over-read
  case is covered by a statement (`EPS_DAMPED_ONSET`), not by a sound value. P1b Cor 3a (Phi_lo with falling
  coordinates at the over-read state) is the alternative sound value; 3b is the exact one. Keep both; reword.
- Task 5 (K_S rule): only changes `Orders.first` and statements; spec says no coefficient moves; consistent with C4.

## C5. Transfer

Checked and agreed:
- eps-at-min-reading Adam outside the literal Master Theorem: yes. The argument g/eps is Theta(1) at the min step and
  grows at larger readings, so Q_rho(z) = Q(z/rho) has Lipschitz constant 1/rho; TP4b.tex:1422 says the relaxation to
  sgn is only "likely" (not proved), TP4b.tex:688 covers Adam "with eps > 0" in the fixed form. P2a's tier table
  (damped literal-MT but "unfaithful", TP4b.tex:1380; exactly faithful literal; engine tier Lemma-E, SKETCH) is right.
- No step-independent lr / multiplier / wd / abc exponent revives a dead direction at a maximal stable fixed point:
  P2a Thm 4 (u_peak - u_* = gamma (P - o(g_*)) is invariant under any shift of o(eta m)) needs gamma != 0. For
  degree 0 a shift delta moves every step alike, so reviving a damped loop by delta over-steps the undamped steady
  step. Edge to add: eps ABOVE all steady gradients makes Adam gradient-linear (gamma = 1) and then Thm 4 applies in
  its SGD form; no hole.

Corrections:
1. **P2a T3(i) "deficit values never enter the limit" needs the strong (S_T).** A positive n-power absorbed inside a
   scale-invariant op (normaliser divisor) lets a damped numerator (deficit > 0) and a small divisor combine to Theta(1);
   there the limit is the rescaled program and the deficit DIFFERENCE enters (P2a's own 4.4 absorbed over-step; also
   C2). State T3 under (S_T) with no absorbed positive powers, and add the absorbed class as an exception whose limit
   depends on deficit values through the rescaling.
2. **P2b Thm 1 "finite or never".** (a) Alive-set monotonicity (P2b Lemma 2, P2a Lemma 2) is for the state's alive
   closure, not for the per-step update flag: with a finite batch cycle a gradient can be exactly zero on some batch,
   so "alive at step t" is not nondecreasing in t; define alive on the parameter's value / closure. (b) Exact
   cancellations (tied constants, interpolation at a finite step, c = -1) are excluded only by (G); keep (G) in the
   statement. With those, sign-changing loops do not give an intermediate onset time: a limit recursion's value at fixed
   t either is nonzero or not, and Theta(1) onset is a first t.
3. **P2a "alive set is a Boolean closure" for SGD gates**: sound (dead is certified by the independence test, alive by
   (G)); fine.

Adjudication of the two disagreements:
- **Init change as repair.** Side with P2a: init is part of the data D at which the theorem is stated. Raising a
  parameter's init (R-init, P2b) changes the limit's identity (initial GP / seed amplitude, TP5.tex zero-init
  discussion) and, for zero-init by architecture, the model. It is therefore not "a coefficient that repairs the same
  limit", it is a different D. The engine's init is derived (maximal stable at init, zero only where declared), so there
  is no free exponent to offer; for a user-declared small init (C2's W_r) the init is the user's data, and raising it
  is advice, not a coefficient. P2b's statement stands as a remark on what a user could change, with its cost
  (randomness vs dead seeds).
- **Peak guard a "freedom"?** Not a freedom: P2a is right that the engine's lowered lr (sigma = P - o(g_*)) leaves the
  admissible set A_0 (no maximal-and-stable coefficient exists), and the greatest stable lr is unique, so the engine
  has no choice to make. P2b is right that the guard is a coefficient decision made by a transient. Reconcile: "the
  guard is a determined coefficient with no free parameter; the family below it is a genuine freedom with different
  limits (sigma = sigma_min one-step kick, larger sigma frozen), which the engine resolves by taking the greatest
  stable one and reporting `NotMaximal`." Neither text should call it a repair.

## C6. Exhaustiveness

Grepped every importer of `onset`/`orders`/`peak_gradients`/`alignment_params`/`gradient_rests`/`grad_peak`/
`eps_gradient` in `tensor_engine/` and `tools/`. A1's consumer list is complete for coefficients and refusals:
T1 (`_peak_sized_steps`, `peak_gradients`), T2/T2b/T11 (`size_eps`, `labelled_eps_readings`, `parts.slice_steps`), T4
(`_peak_holds_damped`), and the refusals out of `orders` (`InvalidState`, `NoLimit`, `Unsettled`, `Overstep`,
`not bracketed`). Additions, none a coefficient:
- `orders()` computes `peak_gradients` itself when the scale is TRAINING and some `grad_peak` is unset (onset.py
  ~1067-1072), so any peak refusal propagates to EVERY `orders` caller (eps sizing, slice_steps, alignment_params,
  range). The refusal readers are "everything that calls `orders` on a graph with a gradient-linear step", not only T1/T4.
- `parameterization.py:559` derives `ONSET_EPS_SCHEDULE` from whether `eps_gradient` lies below `r.grad`: a statement
  whose trigger is a transient-derived value. S.
- `parts.row_block_steps` sets per-slice eps (`steps.eps_gradients`, parts.py 157/168) from steady slice gradients, not
  from a recurrence; `size_eps` lowers it further. Static.
- `bounds._unbuilt` (bounds.py 119-148) reads step-1 orders to floor bounds: step 1 is the INIT reading, static in
  content; it is a bound-kind decision for validation, not a coefficient (I did not trace whether any derivation reads
  those bounds: A1 classes it S).
- `alignment_params` states a coupled L2 decay's dependence on the gradient order (`coupled`), which is the steady
  `r.grad`, not a transient order. S.
No consumer found that reads a transient order into a coefficient or a refusal beyond A1/P1a section 6.

## Must-fix list

1. P1a: staircase onset = `on.moved` (stepping), K' = max over update/grad/change onsets plus `built_by` dead shares;
   delete E2's "None gives None for every optimizer"; add the eps-vs-lambda W hypothesis for stepping (C1 items 1-3).
2. P1a/B1/P1a E7: downgrade the C2 master miss to a prediction; name the competing prediction (lower bracket gives
   -1.5, as the nonzero-U test shows); require the plant before any claim of a master coefficient bug (C2).
3. P1a Thm 1: apply per recurrence (main and split graph); say #670 computes a box, not the staircase (C1 items 4-5).
4. P1b Thm 5(iii): "wd = 2 ratio - lr in both radius modes"; unsized fallback is group-wide (C3).
5. C4 statement: K_S can raise eps up to the other-scale reading; 3b lowers eps and is a soundness repair, not optional
   (C4).
6. P2a T3(i) hypothesis: strong (S_T), absorbed class excepted; P2a/P2b: init is part of D, peak guard is determined,
   not a freedom (C5).
7. P2b Thm 1: alive closure not per-step flag; keep (G).

## Claims that survive unchanged

- Collapse of the order recurrence at degree 0 with eps at or below every reading to evaluations at onset-indexed
  states, and `_damps_nothing`'s equality of damped and undamped recurrences, given all names sized (modulo the
  indexing corrections above).
- No Overstep at degree 0 (A1 section 3; engine-equivalence), with beta2 >= beta1^2, bounded step and
  `below_damping_degree >= 0` as the stated soundness hypotheses.
- A sized eps and an SGD lr are never above their steady-only values; wd moves oppositely to lr; the product is fixed.
- eps-at-min-reading Adam is outside the literal MT hypotheses (TP4b.tex:688, 1380, 1422 as quoted).
- Step-independent lr / multiplier / wd / abc cannot repair a dead direction while keeping the fixed point maximal and
  stable (degree != 0 invariance; degree 0 over-steps the steady step).
- The transient readers are exactly T1, T2 (+T2b, T11), T4 and the refusals inside them; the rest is stated or
  reported.
