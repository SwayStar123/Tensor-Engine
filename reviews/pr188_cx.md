## MUST-FIX

- **`tensor_engine/primitives/route.py:428–431` — fixed `k` does not justify a fixed-member limit.** The guard now admits `top=Mono()` when the member dimension grows with width.

  Concrete shipped-primitive graph: let `N = g.dim("members", base_size=4, width=1)`, feed a fixed nonzero input into independent `linear(x, N)` and `grouped(x, N, one)` parameters, apply `softplus` to the router logits, then route with `top=Mono()`, `top_base_size=1`, and `normalize=False`. Append a linear readout and loss.

  At init, the routed output is `softplus(max_i Z_i) * Y_selected`, with independent Gaussian router logits and member values. Its mean square grows proportionally to `log(N)`: there is no finite order-zero limit coefficient. The new path instead selects among `4 * virtual` particles and returns a finite order-zero coefficient. Increasing width never changes that selection population.

  Previously, Mono execution refused this graph. The newly enabled path must retain a growing-member refusal unless an appropriate order-statistics limit is implemented. Add an executed negative regression; the new fixed-Mono tests all use width-fixed members and miss this case.

## SHOULD-FIX

None additional.

Earlier reviews: none, so no FIXED/NOT FIXED adjudications apply. Reviewed only `origin/pr187..1611ea136`, excluding the stacked PR and merged master changes. `gh pr view` failed with HTTP 401; scope was established from git history and the diff.

The transform-preflight condition matches execution’s `lr is None` handling. No assumption removals, new statistical detectors, derived coefficient formulas, or material documentation bloat appear in this scoped diff. The integer tolerance uses floating-point error terms rather than an empirically tuned threshold.

Read-only review; no tests, builds, or benchmarks run.

CHANGES