F200-L04 | NEGATIVE | 5 of ~420 optimizer/seed parametrize sites carry an unread axis: 23 ids droppable, ~17 s

Read-only audit at master bbf02df. No tests were run. Seconds are the file's mean per test
(`tests/file_times.json` holds per-file totals only) times the ids dropped.

## Totals

| axis | sites | unread | ids to drop | seconds saved |
|---|---|---|---|---|
| seed | 72 | 0 | 0 | 0 |
| optimizer | 350 (230 with the optimizer as the only name) | 5 | 23 | ~17.5 |

Suite total in `file_times.json`: 111,548 s over 25,468 tests, so the saving is 0.016 %.

## Rows

| site | keep | drop | line proving the axis is unread | s saved |
|---|---|---|---|---|
| `tests/test_liveness.py:529` | one of sgd / adam / muon | 2 | `solve.py:4486` `stepped = unstepped_graph(graph, init)`; `solve.py:6044` takes no optimizer; `onset.py:261` `invariant_params(graph, ...)` | 2.7 |
| `tests/test_liveness.py:543` | one | 2 | same | 2.7 |
| `tests/test_exact_arithmetic.py:245` | adam | lion | same (`d.unstepped` is fixed before `_for(stepped[0], optimizer, ...)`) | 3.3 |
| `tests/test_claims_composition.py:76` | one optimizer (6 ids) | 12 | `MLP_INIT_FORWARD.exponent(sigma2=, fan_mid=, sigma1=, fan_in=, x=, factor1=, factor2=)`: the forward rule reads the returned sigmas, not the optimizer | 5.9 |
| `tests/test_claims_composition.py:91` | one optimizer (3 ids) | 6 | `MLP_INIT_BACKWARD.exponent(...)` under `gradient_scale="init"`, same | 2.9 |

Confidence: the three key-bias rows are certain. The two composition rows are a judgement: `derive_for` takes the
optimizer and returns different sigmas, but the identity checked is an init forward / backward rule fed those sigmas.

## Seed axis

All 72 sites thread the seed into a draw (`torch.Generator().manual_seed(seed)`, `random.Random(seed)`,
`np.random.default_rng`, or a helper that does: `_gaussian_scores`, `run_stack`, `case`, `_counterexample`, `_raw`,
`_draws`, `_initial`, `draws`, `_tied_step`, `analyse`, `check`, `generic_model`). There is no `_fixed_rng` in `tests/`.
Whether 12 to 30 seeds are needed per site is a different question (repetition, not an unread axis); the largest are
`test_piecewise.py` (6 sites, 20 to 30 seeds), `test_fixpoint.py:221` (30), `test_claims_route_flips.py` (4 x 20),
`test_fixpoint_cells.py` (6 x 12), `test_library_api.py:115` (16).

## Method and limits

1. AST scan of every `parametrize` whose names or values mention an optimizer / seed.
2. Dataflow from the parameter to every assert, `raises` and call statement, plus a check that no same-file helper
   ignores the argument. 8 optimizer sites were flagged and read: all false alarms (closures), none dropped.
3. Read by docstring and body: the 84 single-optimizer sites with no branch on the optimizer and no execution. The
   other 266 optimizer sites were checked by dataflow only, not read one by one.

Not counted as unread, but the same shape (an optimizer-free decision compared across two derivations), worth a
second look: `test_frontend.py:1707`, `:1735` (dead branch), `test_op_order.py:191`, `:206`, `:294`, `:307` (operand
order), `test_dropout.py:115`, `test_routing.py:224` (names).
