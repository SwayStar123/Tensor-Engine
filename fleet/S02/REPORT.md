# F200-S02: static soundness read of `tensor_engine/solve.py` 2851-5700 (master bbf02df)

Severity: W wrong silent, P premise lost, C over-credit, V vacuous check. Five findings: F1-F3 executed
with the verified core built (each script under 3 s), F4 and F5 read off the code only.

## Findings

### F1 (W) a FAILED auxiliary-seed decision withholds nothing
- Where: `_auxiliary_loss_premises`, solve.py:4716-4739 (three FAILED branches, 4725/4729/4731).
- What: a singleton, unknown or growing visible key count records `AUXILIARY_SELECTOR_OBJECTIVE` FAILED ("the
  unit seed fails ... sampled gradient has RMS 1/sqrt(keys)") and returns. No `NotDerived` is appended and the
  premise is not stated, so the parameters behind that loss (`gradient_sources(d.graph, [t])`) keep gradients,
  eps and gradient-linear lrs read at the unit seed the same function just refuted; they still carry `unit loss
  gradient per entry` as a stated premise, the one decided failed. Every other FAILED in
  this range pairs with a refusal (`refute_premise` 4763, `_post_solve_premises` 4803, `_held_stated` 5351).
- Repro `f1_aux_seed_failed_no_refusal.py` (the `tests/test_compression.py` selector model with `seq`
  growing), got (expected: a refusal on `W_iq`, or its eps `seq^(1/2)` lower by the failed seed's `seq^-1/2`):
```
decided FAILED: ['index: under the cross-entropy reading with spread weights and targets, the unit seed fails when visible key c']
issues naming W_iq: [] | unsettled: ()
auxiliary premise stated on W_iq: False
grad[W_iq] returned: seq | eps gradient: seq^(1/2)
got: parameterize returned W_iq's rule: lr 1 | eps seq^(1/2) | refused: ()
expected: a refusal (NotDerived on W_iq, W_ik) or the seed read at seq^-1/2 as the FAILED reason says
unit-seed premise still on W_iq: ['unit loss gradient per entry']
```
- General fix: make the refusal part of the decision: `decide(..., Decision.FAILED, ...)` takes the parameters
  that read the obligation and appends the `NotDerived` itself (one rule for every FAILED), or the seed is read
  at the derived `keys^-1/2`.
- Sound today: append `NotDerived(reason, tuple(gradient_sources(d.graph, [t])))` in the three branches.

### F2 (P) `_state_consumer_sums` reads the zero set from `Param.zero_init` only: executed
- Where: solve.py:4990 (`zero = {name for name, p in graph.params.items() if p.zero_init}`); the same
  expression at solve.py:8404 (outside the range). The solve's own zero set is 5711 (`p.zero_init or
  init.get(name) == "zero"`), and neighbours use `zero_params(d.graph, zero_set(d))` (4299).
- What: with `init={"Wb": "zero"}` the flag stays False on `d.graph`, `unattained_paths(...).edges` loses the
  cut edge through `Wb`, its lower bound counts as a witness, "dominance" is claimed and
  `consumer-sum noncancellation` is dropped from the upstream parameter.
- Repro `f2_consumer_sum_zero_set.py` (also runs without the core), got:
```
Param.zero_init=True -> W1 rests on: ['consumer-sum noncancellation'] | lr[W1] grad: n^-1 | unsettled: False
init={'Wb': 'zero'}  -> W1 rests on: [] | lr[W1] grad: n^-1 | unsettled: False
expected: identical premises for the two spellings of the same zero init
```
- General fix: one zero-set accessor (`provenance.zero_params(graph, zero_set(d))`) for every post-solve
  reader; delete the ad hoc flag sets (4990, 8404, and 5010's third spelling `s.sigma is None`).
- Sound today: state `consumer_sum_noncancellation` on every multi-consumer tensor downstream of a parameter
  that `zero_set(d)` zeroes without the flag.

### F3 (W) column blocks are read as equal through any op linking the axis to two inputs
- Where: `_joins_unequal_parts`, solve.py:4011-4012 (`if len(linked) != 1: return False`).
- What: the walk back from a per-entry-eps reader to an unequal feature concat stops with "no unequal blocks"
  at an op whose output axis links to several inputs (add, mul, a residual). `eps_readings` (4194) then sizes
  the eps on the whole-matrix readings and `size_eps` states nothing, the damping
  `tests/test_eps_sizes_breakit.py::test_a_concat_readers_small_column_block_is_eps_damped` pins for the
  single-input cases. The undeclared-links branch three lines up (4007-4008) already takes the conservative
  answer (`_unequal_concat_upstream`).
- Repro `f3_column_blocks_through_add.py` (that test's bottleneck plus an n^-1 side term added to the concat,
  which leaves the blocks as unequal as before), got:
```
side term=False: eps-damped onset stated on W_mix: True | eps sized at None | forward h, u: 1 n^(-1/2) | unsettled: False
side term=True: eps-damped onset stated on W_mix: False | eps sized at n^-1 | forward h, u: 1 n^(-1/2) | unsettled: False
expected: stated in both (the u column block's gradient is n^-1/2 below every reading in both)
```
- General fix: blocks are a partition carried per axis: a multi-input link returns the join of its inputs'
  partitions (unequal if any input's is), as a rule on `axis_links`, not a per-op case.
- Sound today: `return _unequal_concat_upstream(d, other, op)` where `len(linked) != 1`.

### F4 (W, read only) `_unequal_concat` compares init forwards, never the trained parts
- Where: solve.py:4034-4035 (`at.forward[part.name] for at in (d, other)`).
- What: `other` is `d`'s scales evaluated at the other gradient scale, so `forward` is the same dict twice and
  "at either gradient scale" compares one thing. A training-scale gradient's column blocks follow the parts'
  trained sizes (`Derivation.trained`, as `_concat_built` reads them at 4864-4865): parts equal at init and
  unequal once one of them grows are missed, with the same silent eps as F3. No repro built.
- General fix: compare the parts at each scale's own operand reading (init: `forward`; training: `trained`).
- Sound today: treat a concat as unequal when either `forward` or `trained` differs across parts.

### F5 (V, read only) `open_mean` picks an arbitrary count where none is smallest
- Where: solve.py:4161-4162 (`next((s for s in shrinking if all(s.le(t) ...)), shrinking[0])`).
- What: with two shrinking merged counts that are incomparable (each shrinks on its own axis) the default is
  the first in graph order. `validate` (validate.py:2314, 2323) reads `open_mean.get(axis) == 0` as "this step
  reading is the executed one along `axis`", so on the other count's axis the eps check compares against
  readings that rest on an underived mean.
- General fix: `mono_min(shrinking)` (an envelope), read per axis by `validate`.
- Sound today: `open_mean` = the product of the shrinking counts' negative powers (every axis any shrinks on).

## Suspects, not confirmed (no finding claimed)
- `_post_solve_premises` 4815-4820 strips a refuted premise by name from every parameter unless another op's
  `Primitive.stated` lists it; a premise reaching a parameter by another channel (row regimes, charged
  entries) under the same name would go too. No such second channel found for the two refuted kinds.
- `_use_crossovers` 5079/5086 closes with `d.assumptions`; `_row_premises` 3067 closes at TRAINING ("a superset
  of the init one's reads"). An INIT-scale derivation's crossovers may miss training-only reads.
- `_broadcast_param_stated` 5229 skips a training-only mean at INIT scale, while `size_eps` reads the TRAINING
  evaluation there; the eps then rests on that statistic only where the training reading is the smallest.

## Checked and clean
- `_solve_axis_unlogged` memo (3375-3405): key is the exact expressions, variables, order, axis, pins,
  desiderata; infeasible entries keyed by reasons too; failures re-raised on a hit.
- `_memo_key` / `_BUILD_ROW_KEYS` (3408, 2474): id-keyed, but the entry holds the list and no caller mutates a
  `Build`'s rows (`RowLog.extended` builds a new list).
- `_lexicographic_solve` (3762-3856): every float is a proposal; value from an exact feasible dual, attained
  by an exact point, unbounded by an exact ray, infeasible by an exact Farkas witness, else `_undecided`.
- `_lexicographic_max` memo (3725): key covers pins' types and the certificate reasons; certificates copied.
- `_certify_branches` (3465): result checked against the certified maximum and the requested pins.
- `_refute` / `_minimal_conflict`: the `1e-9` level only proposes a split; pieces are confirmed exactly;
  diagnostic naming only.
- `_solve_certificates` / `_branch_requests`: always set together (`_certifying`, `_probing`); the
  desiderata branch's `del certificates[before:]` never drops a certificate without a search request.
- `size_eps` / `eps_readings` / `labelled_eps_readings`: every None / refused / unsettled path returns "all
  damped"; `r.eps_gradient or ...` is safe (`Mono`, `Envelope` define no `__bool__`/`__len__`).
- `eps_sized_for`, `eps_mismatch`, `structure_mismatch`: copies drop the other optimizer's sizes and reasons.
- `derive_uncertified` 4521-4549 (init-sized steps): `stated` is the conservative default. Its DERIVED
  branch needs a premise-free gradient reading, which no drawn-weight model has (`Gaussian init draws` is
  always there), so it does not over-credit in practice.
- `_descriptor_operators`, `_decide_grown_operators`: a reading is emptied only under the certified bound.
- `_concat_consumers` / `_concat_built`: undecided keeps the premise; None on any unsupported reader.
- `_held_outcome` / `_held_stated`: `held_maximal` needs every floated init in the check and certified reads.
- `_gradient_sized`: an underived reading answers True.
- `_use_sum_stated`, `_use_positions_stated`, `_mean_shares`: unknown counts state the premise.
- `_verify_sampled_rules`, `_verify_gradients`: a missing sample, evaluator or cover raises.
- `_derive` cheap-step cache: only the propagation varies between its calls.

## Environment
`pip install -e '.[torch,dev]'` (torch 2.16.0+cpu), elan with the pinned toolchain, libgmp-dev and libuv1-dev,
`python tools/build_core.py` (built; about 12 min). No suite run, no engine, test or doc file edited.
