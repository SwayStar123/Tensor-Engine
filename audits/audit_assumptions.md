# Audit: `assumptions.py` / `Derivation.stated` contract (origin/master b7a039b1a9, 2026-12-31)

Read-only, nothing run. Every reproducer below is unexecuted: the code path is traced, the printed values are not.

Counts: soundness 0, wrong-coefficient 0, over-refusal 0, quality 2 (both CONFIRMED-BY-READING), plus 2 latent
leads (SUSPECTED, no live case found). Most of this report is what was checked and held.

## 2. `Derivation.stated` never holds what an unstepped parameter's verdict rests on (quality, CONFIRMED-BY-READING)

`unstepped_graph` (`solve.py:6086-6122`) returns, per trainable parameter it does not step,
`(LOSS_INVARIANT_PARAMETER, *reliance)` or `(GRADIENT_CUT_PARAMETER, *through)`, and `_derive_stepped`
(`solve.py:5360-5366`) stores it in `Derivation.unstepped` only. Nothing adds it to `Derivation.stated` or
`param_stated` (every use of `.unstepped` is a reader: `parameterization.py:578-594`, linting, validate).
`_state_invariance_premises` (`solve.py:4927`) states the reliance on the *other* parameters upstream of the invariant
tensor, never on the unstepped one. `UNREACHED_PARAMETER` is the same.

So the two reports differ: `Rule.assumes` and `export_rules(...)["derivation_rests_on"]` (`verification.charged`
unions the rules' `assumes`) carry it, `derive_for(...).stated` and `format_stated(d.stated)` do not.

Reproducer (a key bias before a softmax, or a one-entry gain before a normaliser; any graph with a nonempty
`d.unstepped` whose entry is not `()`):

```python
import tensor_engine as te
d = te.derive_for(g, te.ADAM)                 # g: a graph where d.unstepped[name] is nonempty
rules = te.parameterize(d, te.ADAM)
name = next(n for n, why in d.unstepped.items() if why)
missing = [s.name for s in d.unstepped[name] if s not in d.stated]
print(missing, [s.name for s in rules[name].assumes])
```

Expected: `missing == []` (the verdict "not stepped, no lr / eps / decay" is a result of the derivation, and it holds
only under the invariance premise: under MSE instead of cross-entropy the parameter is live). Actual by reading:
`missing` lists `loss-invariant parameter` (or `gradient-cut parameter`) and each reliance premise no other parameter
happens to state.

Fix: in `_derive_stepped`, after `derivation.unstepped = unstepped`, union the values into `derivation.stated` and
`param_stated[name]` (one place, so `parameterize` reads `param_stated` and drops its own `d.unstepped[name] + ...`).

## 1. A frozen or unstepped parameter's `Rule.assumes` carries none of the premises its init and multiplier rest on (quality, CONFIRMED-BY-READING)

`docs/todo.md` O32: "`Rule.assumes` carries the premises of the rows its rule reads ... Extra premises are sound, a
missing one a bug." For a parameter with `r.mu is None` (frozen, or not stepped) `_rendered` builds

```python
rules[name] = Rule(name, _shape(r.param), alpha, init, None, ..., assumes=tuple(dict.fromkeys(
    d.unstepped.get(name, ()) + premises[name])), ...)            # parameterization.py:589-597
```

with `premises = coefficient_premises(d)`, which keeps only `QUALIFYING_KINDS` (`parameterization.py:423`). Its
`init_std` and `multiplier` are derived coefficients (sigma from the stability of its use's forward row), yet nothing
of `d.param_stated[name]` and nothing of its rows' premises reaches the rule. Upstream, `_premises_by_rule`
(`solve.py:3081`, `if p.trainable and ...`) never computes a frozen parameter's rows, and `derive_uncertified`'s
`by_param` starts from trainable parameters only (`solve.py:4603-4606`).

The derivation-level list is complete (a trainable parameter downstream has the same forward rows in its closure, and
`verification.statuses` charges every coefficient with everything), so no credit level is wrong. What is wrong is
the per-rule list and the export's `parameters[name]["rests_on"]`, both empty for a coefficient that is not
premise-free.

Reproducer (random frozen features, trained readout):

```python
import tensor_engine as te
from tensor_engine.solve import forward_premises
g = te.Graph()
d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
h = g.act(g.linear(h, n, "W_h"), "relu", name="h1")
g.loss(g.linear(h, d_out, "W_out"), te.CROSS_ENTROPY)
g.freeze("W_h")
d = te.derive_for(g, te.ADAM)
rules = te.parameterize(d, te.ADAM)
use = next(op.output.name for op in d.graph.ops if op.param is not None and op.param.name == "W_h")
print(rules["W_h"].init_std, rules["W_h"].assumes)            # a derived init, assumes == ()
print([s.name for s in forward_premises(d, use)])              # what that init's forward row rests on
print([s.name for s in rules["W_out"].assumes])                # the same premises, on the trainable reader
```

Expected: `set(forward_premises(d, use)) <= set(rules["W_h"].assumes)` (whatever the forward row of `W_h`'s use
rests on: the activation's input-law premises of `h0`, any undischarged `RANDOM_FORWARD_INDEPENDENCE`). Actual by
reading: `rules["W_h"].assumes == ()` on every graph without a qualifying premise. If `forward_premises` is empty on
this MLP (every premise certified), freeze a matrix behind a softmax or a norm instead.

Fix: give `_premises_by_rule` a frozen parameter's forward rows (its uses' `("forward", t)` closure; no delta, grad
or param row) and have `_rendered` read `d.param_stated[name]` on the frozen branch as on the stepped one.

## Latent leads (SUSPECTED, no live case found)

- **Init-time facts discharge a premise on every row of the op.** `_EvalContext.rule` (`solve.py:7823-7830`) drops a
  logged `MOMENTS` premise whenever the core's init fact for the op's output matches, for any `quantity`;
  `_row_premises` (`solve.py:3118-3121`) drops every regime in `measurable.discharged(op, facts)` from every row,
  delta / grad / param included. Sound today because the discharged premises (`INDEPENDENT_FACTORS`,
  `ORTHOGONAL_ADDENDS`, `RANDOM_FORWARD_INDEPENDENCE`, `VANISHING_Z_DOT`, `CONTRACT_FORWARD_PRODUCT_LAW`,
  `UNCORRELATED_SUMMED_COORDINATES`, `INJECTIVE_SELECTION`) are logged by init readings only (`MUL_FORWARD`,
  `ADD_FORWARD`, `LINEAR_INIT_FORWARD`'s hand site). A change or training-scale rule that logs one of these names
  would be discharged by a fact that says nothing about trained tensors. Cheap guard: discharge only on the
  `forward` row (and the init gradient scale).
- **`MULTIPLIER_SCALE_BOUNDS` decided from one recorded table.** `defn/rules._fixed_decided` records it DERIVED when
  `bounds.known_scale(op)` finds the *recorded* entries nonzero and finite (`defn/bounds.py:152-175`), while the
  premise is uniform in the scale N. For a module buffer `LOADED_TABLE_ENTRIES` is stated beside it ("a multiplied
  table is bounded away from zero"), which covers it. Not traced: whether a recorded table with no `buffer`
  attribute (a traced constant tensor whose smallest entry falls with width, e.g. `x * (1 / arange(1, d + 1))`) can
  reach this path without the frontend refusing or restating it.

## Checked and held (by reading)

- **Cache hits.** `rule_memo.Logs` records and replays claim reads and change regimes; a replay inside a
  `regimes_read` it was not recorded under is refused (`replayable`), and backward regime reads force a run
  (`must_run`). No `defn.memo.fact` / `dependent` function reads a claim or calls `read_under`.
- **Filters that remove from `stated`.** `_tied_updates` (replaced by BOUNDED + `NotMaximal`), `_concat_consumers`
  (the concat rule's own training read already takes `g + x_i - x_cat`, so a decided slice is never under-read),
  `_post_solve_premises` (withheld by name only where no other op still states it; the refuted use's parameters are
  refused), `_nested_stated`, `_size_all_eps` (stale `EPS_DAMPED_ONSET`), `HELD_KINDS` (the derivation-wide form
  stays), `BROAD_PREMISE_EXPORT` (a convention).
- **Dedup.** One entailment exists (`attained step magnitude` implies `damped normalisation floor`, claim
  `attained_damping_floor`); the child stays in `d.stated` through the capture's own list.
- **Overrides.** `copy_common`, `depth_tied`, `grown_starts`, `propagation`, `depth_coherence` each state the reading
  an override switches to (`UNCORRELATED_COPY_GRADIENTS`, "per-layer buffers differ", `nested_share`,
  `ASSERTED_DEPTH_COHERENCE`).
- **Dispositions.** Every `Stated(check=...)` names a function that exists in `validate.py` and is listed in
  `CHECKS`. `ASSUMPTION_DISPOSITIONS` (in `tools/formalization_map.py`) was not audited entry by entry.
- **Certificates.** `independent_where_read` (core `fresh`, depth-tied weights kept out of the per-layer rename),
  `backward_scale._tall`, `erasure_contracts`.
- **Init law.** A non-Gaussian `init_law` restates the Gaussian-only regimes from `init_` / `generate`
  (`init_law._uncertified`); the derivation itself does not know the law, as its docstring says.

## Skipped as known

`docs/todo.md`: "Premises into export and codegen" (the generated file and `Generated.stated` carry qualifying
premises only), `eps_sized_for` sharing `crossovers`, O6 (onset regimes reach no stated list), the `assumed:` own-row
notes. README: rules from a bare `derive(graph)` render for display only. Prior audits' items (smooth Z-dot input,
`solve.py` ~4920 upstream premises).

## Not covered

`sde.parameter_schedules`' `assumes`, `capture.certificates`' obligations, `provenance.gradient_premises`, the
frontend's `g.stated` sites, and the per-statement wording of the ~300 `Stated` constants against their rules.
