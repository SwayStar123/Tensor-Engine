# F200-C05: static soundness read of `tensor_engine/solve.py` 1-2850

Master bbf02df. Read: the LP build (`_LPContext`, `_build_rows`, `_built`, `_deviation_var`, noise), pruning,
attainment paths, `_order_choices`, the `Derivation` readers. Excluded as asked: `_decide_desiderata`, the
pretraining / parameterize / eps-copy / `_evaluate_returned` premise losses. Repros ran on Linux, torch 2.16, with the
verified core built (`tools/build_core.py`); each is `python fleet/C05/<file>` and takes under 10 s.

Severity: W wrong silent, P premise lost, C over-credit, V vacuous check.

## Findings

### F1 (W, core-less path only): a dead zero-init network gets Adam rules
- Repro: `f1_dead_zero.py`. MLP with two of three weights zero (every gradient exactly 0 forever).
  Without the core (the script's default; `core` as argument keeps it): `rules for 3 parameters, lr {W_in: 1, W_h: n^-1, W_out: n^-1}, issues=[], settled=True`.
  With the core: `DegenerateInit` (expected). The only trace without it is the generic `verified core unavailable`
  statement and `attainment unknown: recurrence refused`.
- Root cause (outside the range, found from `_build_rows`' `init_zero`, solve.py:2095): the zero / change flags
  are two-valued and their core-less default is "nonzero, may change" (`primitives/base.py:1866`, `jet(...).zero`),
  which is the conservative side for "does it stay still" and the unsafe side for `Onset.never`
  (`onset.py:684-689`), so `onset()` at solve.py:5725 raises nothing; `_steps_hold` then swallows the recurrence's
  `NoLimit` (solve.py:4437-4438) where SGD's `_peak_sized_steps` unsettles (4459-4462). In range the same flags
  feed solve.py:2222 (`nonzero`): a zero tensor's exact form is read as a lower bound.
- General fix: three-valued flags (zero / nonzero / unknown) from the one decision; each reader names the side it
  needs. No per-reader default.
- Refusal today: without the core, a non-empty zero set whose liveness is not proven refuses
  ("zero-init liveness undecided without the verified core"), and `_steps_hold` unsettles on any refusal.

### F2 (W): readings on a ray with a shrinking axis are extrapolated, no refusal
- Repro: `f2_exponent_at_joint_ray.py`. in -> a -> b -> a -> out, a = width, b = width * heads, ray
  width^1 heads^(-1/2) (every size grows). `ray_refusal` is None; `sigma[W_ba]` got 0, expected -1/4;
  `forward[W_ba]` got +1/4 (a blow-up), expected -1/4; seven readings differ from `derive_for(graph.along(ray))`.
  The shipped `Rule.init_std[W_ba] = heads^-1 n^(-1/2)` evaluates to 1 at width x256, heads /16; fan_in^(-1/2) is 0.25.
- Root cause: solve.py:654-690. `ray_refusal` checks only `ray_limits` and skipped diagonals; scales are exact on the
  nonnegative orthant only (`exponents.py:3`), which `FaceAtlas.covers` (solve.py:392) enforces and
  `exponent_at` / `rules_along` / `unsound_along` do not. Tensor quantities (671-675) also bypass the joint point.
- General fix: one domain decision (the certified cone of rays) that every reader of a scale on a ray calls,
  `Rule` values included.
- Refusal today: `ray_refusal` returns `Undetermined` for any negative rate.

### F3 (P): an `order selection` premise is lost by declaration order
- Repro: `f3_late_order_unprobed.py`. Two independent trades at one depth: U/W (exact rescaling) and V/Z (through a
  floored norm). V/Z alone: `order selection` at (V, Z). U/W declared first: got `[]`; V/Z declared first: got one
  at (U, V, W, Z). Expected the V/Z selection in both. Same with and without the core.
- Root cause: solve.py:2840-2843. Only `late[:1]` is promoted and one ranking probed; `fix(structural=True)` returns
  silently when that one point is an exact exchange (2768-2770), so `late[1:]` is never probed, against its
  docstring ("every other order").
- General fix: the read-count tie-break goes through the same `trading` groups as the operand walk (each lowered
  op linked to what it trades with, each group's orders probed).
- Refusal today: `unchecked(ops, ...)` (`order choice unchecked`) whenever `len(late) > 1`.

### F4 (V): the non-lazy check does not see blocks an imposed factor silences
- Repro: `f4_imposed_scale_lazy_stream.py`. Residual factor imposed at L^-3 n^-1 (derived: L^-1). Got the same
  lr (W1 = W2 = n^-1), `delta[res] = 1`, `lazy = {}`, `issues = []`. With the start frozen the engine itself gives
  `delta[res] = L^-2 n^-1` and lists ln, lnf lazy, still `issues = []`.
- Root cause: `Derivation._learning` leaves out stream tensors (solve.py:783-785) and `lazy` reads the total change
  (777), which the start's change carries; the `imposed_scale` desideratum (2101-2115) bounds only the branch's
  own scale from below, not the stream's written change.
- General fix: a stream's written change (S / Sprop over its own update terms, which `_solve` already lowers to)
  is a non-lazy member like any tensor, with budget its depth share.
- Refusal today: where an imposed factor is strictly below the derived one, the issue "imposed scale leaves the
  blocks' writes below their budget", as `imposed scale cannot be honoured` does for an infeasible one.

### F5 (V, static, no repro): a variable missing from a joint point reads its per-axis product
- solve.py:677-681. `_coefficient_at` falls back to `scale.at(rates)` for any rule variable the atlas or
  `_solve_point` point lacks, on a ray that `needs_reading`. Whether a point can lack one was not established.
- Fix / refusal: a missing variable on a coupled ray is `Undetermined`.

### F6 (C, static, no repro): a frozen saturation's case split is not marked frozen
- solve.py:1044-1045 set `frozen` for the minimum's rows, but 1091 builds its `Desideratum` without the flag, so
  `_frozen_note` and the frozen-last ordering (2451) treat a split resting on the previous solve's scales as exact.
- Fix: `minimum` passes `self.frozen`.

## Checked and clean
- `_built` memo key (2468): graph, assumptions token, known, zero, grown, desiderata flag. `structure` is a function
  of the key (6561, 6940); the formal build bypasses the memo (`frozen_reads.py:61`).
- `read_values`' `known.get(owner, ONE)` (1028): the default is re-read until the reads settle (5798-5803,
  `_check_previous_solve`); a trained scale read at the previous forward scale errs high.
- `_proved` cap (1068-1070): past `MAX_PROOF_FORMS` the read is held. `nonpositive` (1239-1248): zero or unbound
  leftovers fail.
- `_pruned` across desideratum kinds: enforcement is all-or-nothing per axis and violations are re-checked on the
  evaluated point (6622-6629).
- Every bound variable has its `<= 1` row: `_bound_var`, stream S / Sprop (2280-2281), noise (2342), deviations (2543).
- `minimum` key (1080) carries op, channel and pieces; `_keep_minimums` re-adds rows through `le`.
- `_attained_runs` (1962): a run that read the previous solve returns nothing.
- `_unattained_paths_of` evaluates claims at O(1) (1483): no backward rule branching on values found (grep); the
  invariant is not enforced.
- `MAX_ORDERS` and `OrderUnchecked` both state `order choice unchecked` (2836, 2846).
- Held inits (given `init=`), Adam, MLP: too small and too large inits give consistent rules or vanishing reports.
- Frozen zero-init parameter: refused. `require_unit` on a multi-term sum: refused (2147).

## Not done
No full-suite run (not asked). F5, F6 are unreproduced. F2 and F4 need the core (their graphs are refused without it); F3 gives the same output with and without.
