# Audit: what a user takes away (generated files, rules export, tables, README) — 2026-12-31

Scope: `codegen.py`, `setup_plan.py`, `setup_runtime.py`, `rules_data.py`, `parameterization.format_table`,
`assumptions.format_stated`, `torch_bridge.param_groups`, `stock_reading.py`, the `Traced` setup methods and README
"Using the library", read at origin/master `b7a039b1a9`. Read-only: **no reproducer below was run**; each is written
for a sandbox. Line numbers are origin/master's.

Not re-reported (prior `audits/audit_codegen.md`, todo): process-global markers, another plan's multipliers, names-only
binding, Conv2d out=1, free module with bias, nested free module, undetermined beta clocks on load, refused rows
printing exponents, `eps_sized_for` sharing crossovers with export (todo line 142).

Checked and found consistent (no finding): every compared `Rule` field round-trips (`Decided.outcome` re-parsed,
`Stated` identity fields, `Crossover` and `PastCrossover` fields, `Reading`, `step_share`, exposure); stock SGD picks
its transform by name (`sgd` vs `sgd_no_momentum`), amsgrad / Lion / Nesterov / coupled L2 get no stock class;
generated floats are `repr`'d (exact) and ratios kept as fractions; a missing axis in `scale` / `reference` raises
(`exponents.joint`); `EXCLUDED_RULE_DIRECTIONS` is stated on every source parameter and factor, so the load-side
"restricted rule and ray_limits accompany each other" check cannot fire on an engine export; numeric constants come
from the same `Primitive.numeric_scales` in the derivation and in setup; README's quickstart, section 2 and
`read_optimizer` paragraphs match the signatures and refusals in code.

---

## 1. `export_rules` / `load_rules` drop a factor's crossovers unless the derivation has ray limits

Severity: **over-refusal**, and a dropped refusal (**soundness gap**) for anyone who works around it.
CONFIRMED-BY-READING.

Cause: `rules_data.py:685` `branches = factor_branches(derivation) if domains else {}` (`domains` is non-empty only
with `derivation.ray_limits`), and `rules_data.py:702-703` writes a factor's `past_crossover` only for a
`FactorBranch`. Without ray limits `factor_branches` returns a plain tuple of `PastCrossover` per factor
(`parameterization.py:243`), which is never written. On load, `rules_data.py:1036-1038` builds
`LoadedRules.factor_branches` only `if limits`, so it is `{}`.

Every setup call with factors requires branches for each factor (`setup_plan.py:206-209`,
`parameterization.py:283-284`, `frontend.py:1629`). So for any model with a `multiplier(...)` marker or a `free`
module and no ray limits (the common case), loaded rules cannot be set up: `loaded.factor_branches` raises
"derived factors [...] have no branches: pass their derivation's `factor_branches`", and the document holds nothing to
rebuild them from. Passing `{name: ()}` by hand sets up silently past the crossover the in-memory path refuses.
A parameter's own `past_crossover` is exported (`rules_data.py:660`); only the factor's is lost.
The only test of `loaded.factor_branches` uses a ray-limited graph (`tests/test_feature_softmax.py:453-463`).

Reproducer (the graph of `tests/plants/floors.py:_free`, whose plant shows the factor's branch ends near 3.16x):

```python
from tensor_engine import ADAM, CROSS_ENTROPY, Graph, Mono, derive_for, export_rules, factor_branches, load_rules, parameterize
from tensor_engine.parameterization import require_factor_branch

g = Graph()
d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1), "scaled")
g.loss(g.linear(g.scale(g.norm(h, "norm", eps=1e-1), None, "free"), d_out, "W_out"), CROSS_ENTROPY)
d = derive_for(g, ADAM)
rules = parameterize(d, ADAM)
doc = export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})
loaded = load_rules(doc)

print(factor_branches(d)["free"])                    # a non-empty tuple of PastCrossover
print("past_crossover" in doc["factors"]["free"], loaded.factor_branches)
require_factor_branch(factor_branches(d), ["free"], {"width": 2})        # passes
require_factor_branch(loaded.factor_branches, ["free"], {"width": 2})    # ?
require_factor_branch({"free": ()}, ["free"], {"width": 100})            # the only workaround
```

Expected: the document carries the factor's crossovers; `loaded.factor_branches["free"]` admits ratio 2 and refuses
ratio 100 with `DerivationError`, as `factor_branches(d)` does. Actual (by reading): `False {}`; the loaded call raises
`ValueError` at every ratio, the admitted one included; the workaround accepts ratio 100.

Fix (general): write `past_crossover` for every factor whatever the domain, and load one shape for both cases
(`FactorBranch(limits, past)` with `limits` possibly empty; `require_factor_branch` already handles it). Have
`factor_branches` return that one shape too, so the tuple / `FactorBranch` split disappears. Bump `SCHEMA_VERSION`.

---

## 2. Provenance ablations render without `base`, so they are compared against rules rendered with it

Severity: **quality** (wrong `depends_on` lists in the export). Omission CONFIRMED-BY-READING; effect SUSPECTED.

Cause: `rules_data.py:582` renders the exported rules with
`parameterize(derivation, optimizer, gauge, training, decay_radius, run, base)`. `_provenance` takes no `base`
(`rules_data.py:513-515`, called at `601-602`) and renders each ablation with
`parameterize(ablated, optimizer, gauge, training, decay_radius, run)` (`rules_data.py:542`). `base` feeds
`sde.schedule(betas=..., eps=...)` (`sde.py:163-166`), which decides the response window and the moving-beta step
bound from it (`sde.py:1022`, `1035-1037`). Where a base turns a schedule coefficient from undetermined to determined
(or the reverse), the ablated value differs from the exported one for that reason alone, and
`rules_data.py:547-550` records the ablation as a dependency. Every valid ablation would then be listed for that
coefficient.

Reproducer: any traced model with `training=TrainingScale(...)` and `base=BaseHyperparameters(...)` where
`parameterize(d, ADAM, training=t, base=b)` and `parameterize(d, ADAM, training=t)` differ in some rule's `lr`, `eps`,
`weight_decay` or beta clock (not found by reading; search the SDE tests for one). Then
`export_rules(d, rules, optimizer=ADAM, base_sizes=..., training=t, base=b, include_provenance=True)`.
Expected: `depends_on` lists only assumptions whose toggle changes the coefficient under the same `base`. Predicted:
every toggleable assumption listed for the coefficients `base` decides.

Fix: pass `base` through `_provenance` to the ablated `parameterize` (one argument).

---

## 3. `format_table` prints init std `0` for a parameter no loss reaches, which `init_` leaves untouched

Severity: **quality** (the table disagrees with setup and with the export). CONFIRMED-BY-READING.

Cause: `parameterization.py:720` renders `"0" if r.init_std is None`. An unreached parameter's rule has
`init_std=None` and `Status.UNREACHED` (`parameterization.py:581-585`). `Traced.init_plan` skips it
(`frontend.py:1411`: left at the module's own init), and `export_rules` writes `not_applicable`, not `zero_init`
(`rules_data.py:610-611`). The table alone says zero, the same cell a dropped (`UNSTEPPED`) parameter gets, which
`init_` does zero.

Reproducer: a traced module with a parameter the forward reads only into an output no loss reaches (the fixtures
behind `UNREACHED_PARAMETER`); `print(format_table(rules))`, then `traced.init_(model, rules, scale)` and compare the
parameter with its value before. Expected: the cell reads `-` (or names the status). Actual: `0`, and the tensor is
unchanged.

Fix: render the cell from `Rule.status` (`-` for `UNREACHED`), the same decision `export_rules` makes.

---

## 4. A derivation's unresolved issues reach the user only as a level name

Severity: **quality** (dropped field on the documented path). CONFIRMED-BY-READING; how often a renderable
derivation carries such issues is not established here.

`Derivation.issues` ("violated checks after solving", `solve.py:460`) that are not `NotDerived` do not refuse
anything: `parameterize` copies only `NotDerived` ones into `Rule.refused` (`parameterization.py:535-539`). The rest
go into every rule's `verification.issues` (`verification.py:86-88`), which lowers the level to `stated`.

- `format_table` has no marker for them (`parameterization.py:713-738`: `*`, `~`, `+`, `^`, `!` only).
- `format_stated(derivation.stated)` does not include them.
- `verification.summary` prints level counts and names, never the issue text (`verification.py:151-168`).
- The generated file keeps the level for lr, eps, decay and betas only (`torch_bridge.py:173-175`); `INIT`,
  `PARAMETER_MULTIPLIERS`, `FACTORS` carry no level, and no issue text is written anywhere (`codegen.py:132-152`).
- `init_`, `apply_multipliers`, `param_groups` and `generate` take rules, not the derivation, and do not read
  `verification.issues`.

Only `export_rules`' `diagnostics` and `lint` show the text. A user following README's quickstart (table, stated,
conventions, set up, train) never sees a violated stability check.

Reproducer: a graph whose derive leaves a non-`NotDerived` entry in `d.issues` yet renders (take one from the lint
tests for infeasible desiderata); run the quickstart's three prints. Expected: the issue text appears, or the affected
rows are marked. Actual: none of the three outputs mentions it.

Fix: one more marker and footer in `format_table` from `Rule.verification[...].issues` (the data is already on the
rule), and a `VERIFICATION` / `ISSUES` block in the generated file covering init and multipliers too.

---

## Docs nits (no behaviour)

- README section 1: "Every coefficient is an exact rational monomial or min/max envelope, zero initialization, or not
  applicable" omits the `undetermined` status (with its reason) that `export_rules` writes (`rules_data.py:613-617`).
- README section 1: "Record the optimizer and gauge beside the document." `training`, `decay_radius`, `run` and `base`
  are equally unrecorded and equally needed to re-render or re-export (`export_rules` refuses rules that do not match
  them, `rules_data.py:583-586`; a decided base or decay run binds `param_groups`' base values,
  `torch_bridge.py:122-126, 136-141`).
- README section 2: "so `init_` is reproducible across processes" follows from the base std being read under a fixed
  seed; the draws themselves use the caller's RNG (`setup_runtime.init_`). Say which.
- `format_table` shows no row for derived factors (markers, free modules), though setup requires them and they have
  their own premises and crossovers (`coefficient_premises`, `factor_branches`).
