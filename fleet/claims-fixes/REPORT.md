cl-claims-fixes-f200 | statement-audit fixes (fleet/LS1) and two refereed Pairing claims (fleet/T11, fleet/T29)

Base: master `bbf02df`. No branch of task 81ce4529 was on the remote, so nothing was rebased on it.

# Part 1: the audit's five claims

| claim | was | now | change |
|---|---|---|---|
| `shortconv_window` | rule, Cauchy-Schwarz proved only under tap independence | rule | Cauchy-Schwarz is its own hypothesis-free conjunct; the CLT identity keeps its premises |
| `flat_update_action` | rule, exact for the ideal polar factor only | conditional | fourth conjunct: Q = U diag(s) V^T, 0 <= lo <= s_c <= hi, two-sided action and Frobenius bounds; `rests=(FLAT_SPECTRUM,)` |
| `step_first_order_gain` | rule, `used_by` claimed every `first_step` | rule | `used_by` cut to the quintic's coefficients, the only thing read |
| `used_once_init_rate` | rule, about `Limits.gvars` | rule (constants only) | `residual_init_window`, the executed bound, is now read: its `evaluator` is the width `min_width._UsedOnce.width` computes (`residual_init_window`: rule) |
| `keymask_restriction` | rule, tautologies on an inline `if` | conditional | `conditional_on`: no Lean op, backward not stated; prose no longer claims derivative facts |

Not done:
- `keymask_restriction` on an executed masked op with its VJP and a primcheck against `masked_fill` (todo).
- `shortconv_window`'s CLT hypotheses stay untagged (ledger count 3, unchanged): `TAP_INDEPENDENCE` lives in
  `primitives/shortconv.py`, and naming it in `rests` would make the whole claim conditional.
- `shortconv.DELTA` reads the CLT term without stating `TAP_INDEPENDENCE` (reviewer's finding, a rule change: todo).

# Part 2: new claims (area Pairing, not routed)

| theorem | bounds | hypotheses that can fail | witness | prose |
|---|---|---|---|---|
| `momentum_steady_state_pairing` | a model: the EMA of the whole past of a wide-sense stationary sequence in a real inner product space (L^2: expectations) | stationarity and steady state (`hp_stationary_gradients`): both fail in training and before the zero-init buffer's warm-up | alternating G_t = (-1)^t: oscillating, attains A = 1/(1 + b) | linear EMA only; Adam's direction, Lion, Muon not covered; sqrt(1 - b^2) sharpness not formalised |
| `readout_pairing` | the chain rule through the executed `Ops.linear` readout, a batch in aggregate | differentiability at the step (`hp_differentiable_at_the_step`): fails on a relu kink | x(V) = V^2 at V = 1: G = 2, pairing -4 | first order only; no width-uniform lower bound; the LOWER conjunct is the equality summed |

`momentum_steady_state_pairing` needs no spectral representation: both bounds on A and the cosine floor are
Cauchy-Schwarz between G_t and m_t. Cut from T11's proposal: Lion's positive-real condition, the truncated EMA.

Reworded: `momentum_late_step_no_pairing` ("needs stationarity"), `readout_coherence` (both premises),
`ATTAINED_STEP_ACTION`, `ATTAINED_ACCUMULATED_UPDATE`. New `Stated`s: `stationary gradients`,
`differentiable at the step` (premises of the two claims; no derivation states them).

# Review

One statement reviewer (no author reasoning). Lean statements: no change asked. Must-fix prose items M2-M6 applied;
its minor tag item applied (`hd_steady_state_buffer` -> `hp_stationary_gradients`).

# Todo changes (for the main session)

- State `keymask_restriction` on an executed masked op with its VJP (primcheck against `masked_fill`).
- `shortconv.DELTA`'s CLT read of random taps states no `TAP_INDEPENDENCE`.
- `hd_partial_isometry` and the other `hd_` tags: one pass asking whether the executed op meets each by construction
  (LS1 cross-cutting).
- `docs/formalization_map.md` is train-only and was not regenerated.

# Checks

- Lean: `python tools/lean_cache.py build` (7701 jobs) `Build completed successfully`; `TensorEngine.Axioms.Pairing`
  prints only `[propext, Classical.choice, Quot.sound]`; no `sorry` added.
- Tests (4-CPU cloud VM, `-n 3 --dist loadfile`): `tests/test_claims.py test_claim_credit test_claim_readers
  test_claims_{pairing,recurrence,updates,compression,rates,step_constants,premises,positivity,rulecheck}
  test_formalization_map test_premise_lint test_min_width test_keymask_diagonal`:
  `22 failed, 2239 passed, 17 warnings in 2944.95s (0:49:04)`.
  - 2 were this branch's, fixed after that run: `test_min_width.py::test_window_names_its_claim` (`1 passed in
    58.04s`) and `test_formalization_map.py::test_every_claim_hypothesis_is_mapped` (the new theorems' data binders,
    4 each, added to `tools/hypothesis_ledger.txt`; the check then lists only the three master items below).
  - 20 fail the same way on untouched master bbf02df (worktree run: `14 failed, 58 passed in 1276.01s` for
    `test_min_width.py` + `test_executed_shampoo_pairing`; `5 failed in 31.33s` for the `scalar chart law` ones):
    13 `test_min_width.py` (moment enclosure, kernel prediction, least width), `test_executed_shampoo_pairing`,
    and 6 from `'scalar chart law'` having no `ASSUMPTION_DISPOSITIONS` entry (5 `test_formalization_map.py`,
    `test_premise_lint.py::test_every_stated_premise_has_a_disposition`).
  - Master also leaves `chart_transfer_identity_holds` (1) and `chart_transfer_unit_holds` (4) untagged and
    `hd_selection_indicator` unused in `check_hypotheses`; not touched here.
- `tools/lean_imports.py --write` also rewrites 7 files this branch does not touch (drift on master); left alone.
