# F200-X03: route agreement on coefficients and stated premises

Master bbf02df, verified core built (`libtecore.so`; needed elan, which the stated setup omits). Optimizer: ADAM.

## What ran

`routes.py` fingerprints one model through every route; `compare.py` diffs the fingerprints; `inspect_routes.py`
sizes each difference; `derive_route.py` is M2's snippet.

- Models (8): traced `MLP`, `GPT` (width x depth), `Llama` (width x depth), `CNN` (`model_zoo/torch_models.py`);
  graphs `deep_transformer`, `hdit_graph`, `multi_stream`, `topk_moe(True)` (`model_zoo/models.py`).
- Routes: `trace` + `derive_for` + `parameterize` (table, `Rule` coefficients, `Rule.assumes`, `qualified_by`,
  `Derivation.stated` / `conventions`, `coefficient_premises`, factors, `factor_branches`); `parameterize` twice;
  `derive(graph, optimizer=ADAM)` + `parameterize`; `export_rules` -> JSON -> `load_rules`; setup from rendered and
  from loaded rules (`apply_multipliers`, `init_`, `param_groups(optimizer=ADAM)`, `EngineOptimizer(groups)`,
  `param_groups(stock=True)`, `codegen.generate`).
- Cache states: each model cold in its own process; all 8 in one process forward and reversed, each with a second
  (warm) pass; a mixed order of 4 under another `PYTHONHASHSEED`. 40 fingerprints compared with the cold one.

## Agreed (no mismatch)

- Cold vs warm vs call order: all 40 fingerprints are identical to the cold one, the exported JSON text included.
- Coefficients: identical on every route for all 8 models. Loaded `Rule`s equal rendered ones (`==`), as do
  `Rule.assumes`, `qualified_by`, `coefficient_premises` / `LoadedRules.premises`, conventions and factors.
- Setup: groups from rendered and loaded rules are identical; `EngineOptimizer.param_groups` changes no value (it adds
  `constraint`, `gradient_coupled_l2`, `momentum`); stock groups and `codegen.generate`'s groups carry the same lr,
  eps, betas and weight decay per parameter.

## Mismatches (2, both on stated premises; none on coefficients)

### M1. `Derivation.stated` is a strict subset of what the rules rest on

README's route prints `format_stated(derivation.stated)` as "what the coefficients rest on"; the JSON route's
`derivation_rests_on` holds more. On all 8 models it adds `decay equilibrium` and `decay step stationarity` (CNN also
`loss-invariant parameter`): premises `parameterize` attaches to the weight-decay coefficient
(`parameterization.py:655-656`) and the export unions in (`rules_data.py:669-670`, `verification.charged`,
`verification.py:60-64`). 2 to 46 `Rule.assumes` entries per model are not in `d.stated` (hdit: 46).

```python
d = derive_for(traced.graph, ADAM)
rules = parameterize(d, ADAM)
doc = export_rules(d, rules, optimizer=ADAM, base_sizes=traced.bases)
set(format_stated(load_rules(doc).derivation_rests_on).splitlines()) - set(format_stated(d.stated).splitlines())
# {'decay step stationarity: ...', 'decay equilibrium: ...'}
```

General fix: one public reader of "everything these rules rest on", which is `verification.charged(d, rules)`; the
README and `format_stated` examples call it in place of `derivation.stated`. No rule changes.

### M2. `derive(graph, optimizer=ADAM)` + `parameterize(d, ADAM)`: Adam's coefficients under another step's premises

Coefficients equal `derive_for`'s on all 8 models, but the stated premises do not: 11 to 21 lines are missing (unit
loss gradient, dense gradient support, eps-damped onset, attained step magnitude, sign-update coherence, ...),
`update-input alignment` appears instead (topk_moe: also `non-lazy tensor`, `attained change not cancelled`), and
`format_table` drops the `+` marker. `coefficient_premises` agree. Cause: `derive` reads every step as gradient-sized
(`solve.py:5288-5292`) and `parameterize` renders the optimizer's exponents without restating. Setup is safe:
`param_groups` refuses these rules (no contract, `contract.py:163`), though its message says "derive() without an
optimizer" when one was passed. Snippet: `derive_route.py` (prints `coefficients equal: True`, `stated lines: 31 vs
21`, `param_groups refused`).

General fix: `parameterize` marks such a rendering in the rule itself (a status `format_table` shows and
`export_rules` carries) when the derivation has no contract for the optimizer rendered, so a displayed table cannot be
read as resting only on `d.stated`; the refusal text names the case "derive(), which records no contract".

## Not a mismatch

`format_table(loaded.rules)` lists rows in another order: the harness dumped with `sort_keys=True`, and the order of
`parameters` lives only in JSON object key order. Rows are equal as a set.

## Limits

One optimizer and the default gauge; no `training=` / `run=` / unit-gauge renderings; `include_provenance` off; the
validate and `derive_in_limit_regime` helpers not run. A stray `/look.py` (my scratch script, written by mistake at the
filesystem root of the cloud VM) could not be removed by me.
