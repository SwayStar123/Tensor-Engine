# F200-S14: premise plumbing (assumptions.py, absorption.py, soundness.py and the paths their premises travel)

Master bbf02df. **Run without the verified core** (no `lake` on the VM; an elan build did not fit the time box), so the
repro is on the engine's stated conservative path; graphs needing the core (masked attention) were not probed.
`absorption.py` and `soundness.py` create and carry no `Stated`; the plumbing is in `solve.py`, `parameterization.py`,
`verification.py`, `rules_data.py`, `validate.py`. Two findings reproduced, four read off the code and **not run**.

Repro: `PYTHONPATH=. python fleet/S14/repro_frozen_premises.py` (public API only: `Graph`, `derive_for`,
`parameterize`, `export_rules`). Output:

```
frozen ('W_h1',)
  W_h1 status frozen init_std {'kind': 'mono', 'exponents': {'width': '-1/2'}}
  op premises of W_h1: ['vanishing Z-dot', 'random forward independence', 'Gaussian init draws', 'update-input alignment']
  Rule.assumes: [] | export rests_on: []
  Derivation.param_stated has W_h1: False
  missing from derivation_rests_on: []
frozen ('W_in', 'ln', 'W_h1', 'W_out')
  W_h1 status frozen init_std {'kind': 'mono', 'exponents': {'width': '-1/2'}}
  Rule.assumes: [] | export rests_on: []
  missing from derivation_rests_on: ['vanishing Z-dot', 'random forward independence', 'Gaussian init draws']
  init_std level: stated | len(derivation_rests_on) = 16
```

## Findings

### 1. P (reproduced): a model with no trainable parameter exports init coefficients without their op premises
- `solve.py:4562-4565` (`derive_uncertified`): `by_param` is built over `p.trainable` only, and every later source is
  guarded `if name in by_param` (4566-4592), including the per-op loop over `measurable.stated`. `d.stated` then gets
  only `used` (from `by_param`, 4610-4613). Op premises otherwise arrive through `_export_premises` (3155-3158), which
  reaches an op only through some trainable parameter's rows (`rests_on`).
- With every parameter frozen, `init_std = width^(-1/2)` for `W_h1` is exported while `random forward independence`
  and `Gaussian init draws` (its CLT reading) are in neither `Derivation.stated`, `param_stated`, `Rule.assumes` nor
  the export. (`vanishing Z-dot` is a training premise and arguably not owed.) The level still reads `stated`, from
  unrelated premises.
- Fix: compute each coefficient's premises from the rows it reads (`rests_on` on the `forward`/`param` rows of every
  parameter with a coefficient, frozen included), not collect them over the trainable set.
- Sound refusal: `parameterize`/`export_rules` refuse a rule whose op has an undischarged `measurable.stated` premise
  absent from `charged(d, rules)`.

### 2. W (reproduced): a frozen parameter's rule carries no premises of its own
- `parameterization.py:519/581/592`: a frozen rule's `assumes` is `coefficient_premises` (`QUALIFYING_KINDS` of
  `param_stated`, 417-423), and `param_stated` has no frozen names (finding 1's guard). Export `parameters.W_h1.rests_on`
  is `[]` beside a derived `init_std`; the premises survive only in the derivation-wide list (via trainable rows).
  May overlap the excluded `parameterize` item; the root is the `solve.py:4562` guard, which is not on that list.
- Fix and refusal: as finding 1.

### 3. W (static, not run): `_post_solve_premises` withholds by name, derivation-wide
- `solve.py:4814-4820`: a premise refuted at one op is removed from `d.stated` and every `param_stated` by `s.name`.
  `still_open` reads only `Primitive.stated`; the same name stated through `op_stated` (rows' derived reads),
  `provenance.own_reading`, `Graph.stated` or a post-solve hook at another op is not counted, so it would be dropped.
  I found no graph that does this.
- Fix: remove the (op, premise) pair from the per-op scope and recompute the lists from scopes. Refusal: withhold only
  when no scope still holds the name, else keep it stated.

### 4. W (static, not run): `validate`'s held-selection copy drops by set difference
- `validate.py:2217,2230`: `dropped = free.stated - held.stated` is removed from `d.stated`, though `d.stated` may hold
  the same (equal) premise for a reason outside the evaluation (the `changes()` helper just above keeps what derive
  added for rows; the stated list has no such guard). Affects the premises a `Check` lists, not coefficients.
- Fix: drop only what `d` holds solely because `free` stated it (`d.stated - free.stated` kept unconditionally).

### 5. W (static, not run): `_concat_consumers` clears `d.stated` but not `param_stated`
- `solve.py:4937-4938`: `INPUT_PROPORTIONAL_UPDATE` leaves `d.stated` when every concat is decided; `param_stated`
  keeps it, and `charged` (`verification.py:63`) re-adds it to the export. Over-statement only; the two lists disagree.

### 6. W (static, not run): the export round trip loses identity-free fields
- `rules_data.py:95-101`: `_stated` writes no `whole`, `remainder`, `trained`, `summed`, `rank_floor`,
  `gradient_rank`, `counted_rank`, `entails`. A loaded premise cannot place its remainder (`beside`) or scope as whole
  (`certificate.py:353`). Nothing I found reads these after `load_rules`, so no coefficient is affected today.

## Checked and clean (by reading; first two also by a run on `dropout_both_kinds`, `rope_on_fixed_input`, a relu MLP)
- Every `Derivation.stated_at(op)` premise is in `stated` or `param_stated`; every `param_stated` premise of a stepped
  parameter is in its `Rule.assumes` or `d.stated`; each coefficient's `Verification.stated` covers both (ADAM, MUON).
- `Stated` equality (`assumptions.py:280-299`): `at`, `kinds`, `reasons`, evidence are identity, so `dict.fromkeys`
  merges do not collapse per-site premises; the compare-free flags differ only between a module constant and itself.
- `_deduplicate` (`solve.py:4624-4638`): one registered pair (`ATTAINED_STEP_MAGNITUDE` implies `NORMALISATION_FLOOR`),
  both on the parameter's own step; the child stays reported through `capture.deduplicated` and the export record.
- `_Choices.merge` (`solve.py:2650-2658`), `_export_premises`, `_size_all_eps` (4244-4258), `_nested_stated` and
  `_start_stated` (8233-8272), `step_damping` (191-277), `charged`, `certificate._premise_lines`: additive or
  name-replacing with the replacement restated.
- `_tied_updates` (4748): identity removal of a premise decided BOUNDED and reported `NotMaximal`.

Not covered: the other ~500 `Stated(` sites' individual guards, `onset.py`, `parts.py`, `frontend.py` plumbing,
anything needing the core. SGD on the two coverage graphs did not settle, so its rules were not checked.
