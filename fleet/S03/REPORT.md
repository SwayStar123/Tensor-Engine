# F200-S03: static soundness read of `tensor_engine/solve.py` 5701-8600

Master bbf02df. Read once, end to end, in ~45 min. **The verified core was not built** (no Lean toolchain in the
session; `apt` failed), so the repros ran on the engine's core-unavailable path. None of the three findings reads
the core. Repro: `python fleet/S03/repro.py` (6 s; output in `out.txt`). All three go through `derive_for` (public).

## Findings (3 reproduced, all severity W: wrong, silent)

### F1. An init value that is neither `"zero"` nor a `Mono` is dropped
- Repro: `derive_for(g, ADAM, init={"fc2.weight": "Zero"})` and `init={"fc2.weight": 0.5}`.
  Got: the baseline table (fc2 sigma `n^(-1/2)`), no issue, `given_inits == {}`. Expected: a refusal.
- Root cause: `solve.py:5711` matches only `== "zero"`, `solve.py:5747` keeps only `is_mono(m)`; `5707` checks the
  names, nothing checks the values. `unstepped_graph` (`6058`) has the same `== "zero"` test.
- Fix: validate `init` once where it enters (`derive`): each value is `"zero"` or a `Mono`, else `DerivationError`.
- Refusal today: the same check, raised beside the unknown-name check at `5707`.

### F2. `init_independent_of` naming no scaling axis is dropped
- Repro: `init_independent_of=("widht",)`. Got: the baseline (unconstrained) rules, no issue. The correct
  `("width",)` is honoured (here `Infeasible`), so the typo returns rules the user asked to exclude.
- Root cause: read only by membership (`solve.py:6543` `axis in independent`, `6586`, `6902`, `6914`, `6957`);
  never compared with `graph.scaling_axes`.
- Same hole, not run: a bare string (`init_independent_of="width"`). `6543` then tests substrings while `6586`
  intersects with the set of its characters, so on a multi-axis graph the per-axis pins hold the inits and the
  joint rays float them.
- Fix: normalise to a tuple of axis names and refuse any not in `graph.scaling_axes`, as `_fill_derived` already
  does for `sinkhorn_defect_decay` (`6274`).
- Refusal today: that check in `_derive_with`.

### F3. A given init on an axis the graph lacks is held at 1
- Repro: `init={"fc2.weight": Mono.of(widht=-1)}`. Got: fc2 sigma `1`, fc1 `(n^(-1/2), n^(-1/2))`, fc2 mu
  `n^(-1/2)`, one `degenerate` issue, and `given_inits` reporting `widht^-1`. Every other rule moved to
  accommodate an init the user never gave. Expected: a refusal.
- Root cause: `solve.py:6545` (`_given_pins`) and `6603` read `m.get(axis)` per graph axis, which is 0 for any
  axis the Mono does not name; the Mono's own axes are never compared with `graph.scaling_axes`. `given_inits`
  (`5818`) then reports the unprojected Mono, disagreeing with the returned sigma.
- Fix: the same entry validation as F1: a given init's axes must be scaling axes (general: every user-supplied
  exponent is checked against the graph's axes on entry).
- Refusal today: `DerivationError` at `5707` when `m.axes - graph.scaling_axes`.

## Suspected, not reproduced (static only)

- **W? A `Mono` init on a `zero_init` parameter is ignored** (`5711` puts it in `zero`, `5747` in `fixed`;
  `evaluate_at` `6619` and the objective read `zero` first). `5713-5718` refuse the two analogous clashes for
  fixed-constant inits, not this one. Not built: the quickstart trace has no zero-init parameter.
- **V? `evaluate` (not in `__all__`) accepts a trainable parameter with `mu=None`** and reports no issue
  (`_scales`, `6131`): run, got a clean audit of a table with no update for fc2. Intended for first-step
  readings; a hand-written table audit cannot tell the two apart. Extra names in `factors` are also ignored
  (`7940` checks only missing ones): run, no refusal.
- **`_growth_limits` skips an op raising `UndeclaredSums`** (`6382`): no ray limit from it. Whether another
  check refuses such an op was not traced.
- **`_sampled_readers` beyond 64 joint points, or with a failed point, sets `owners=None`** ("every rule reads
  it", `5934`, `6002`): conservative as long as every reader of `Verdict.owners` treats `None` as all. Not
  checked outside the range.

## Checked and clean (by reading; none executed beyond the repros)

- `_derive_with` fixed points (`5761-5830`): every non-settling loop raises; the grown-starts change under the
  coupled rules raises; certificate failures raise or become `_UnverifiedInits`.
- `_check_previous_solve`: the early return is only for a build with no frozen reads; otherwise stated per
  parameter unless `frozen_reads.greatest` certifies.
- `_along_assumptions`: every exponent-valued field of `Assumptions` is mapped (shares, default, ranks,
  overlaps, collisions, diagonals, defect decay, broadcast-mean exponents).
- `_evaluated` memo key: graph, the assumptions' token, `scales_key`, exact factor keys. `_own_copy` on return.
- `check_ray_domain(build=True)`: floats are converted exactly (`Fraction`), sign decided by `sign_of_product`;
  an axis absent from the ratios reads as ratio 1.
- `_couplings`: a failed ray, an unidentified piece, groups that do not add up, a floated init without a
  certified atlas and an excluded diagonal each fall back to the per-axis product with a `KEPT`/`HELD` verdict.
  `_envelope` rules are labelled `SAMPLED`. `bool(Mono)` is always true, so the `or` chain at `5977` is safe.
- `_float_held`: every early return sets `HeldCheck.unchecked` with a reason.
- `_derived_propagation`: unsettled shares return the whole-change read with an issue; non-plain ascents run
  the second start and state `PROPAGATION_START`; bounded reads carry a `BOUNDED` verdict.
- `_sweep_changes` / `_least_fixed_point`: every failure unsettles the context or raises; the filter solve's
  result is discarded.
- `_fill_derived`, `_check_coherent_tensors`, `_check_assumed_names`: supplied names and dims are validated.
- `evaluate` with a parameter missing from `scales`: refused (`no parameter scales`), run.

## Not covered

Excluded by the task: premise loss in `_decide_desiderata`, pretraining, `parameterize`, eps copy,
`_evaluate_returned`. Not reached in the time: whether F1-F3's wrong rules survive `parameterize`/`export_rules`
unchanged (expected, since nothing downstream knows the request), multi-axis repros, and anything needing the core.
