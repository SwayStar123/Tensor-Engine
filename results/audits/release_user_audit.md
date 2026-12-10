# Release user audit: a first-time ML engineer's view (origin/master ccc268bcd3, 2026-12-10)

Read-only audit through `README.md`, `tensor_engine.__all__`, docstrings and examples. Nothing was run.

## Ranked must-fix list

1. **The verified core does not reach pip users, and nobody is told.** `setup.py:27` builds the core only if `lake`
   is on PATH and `formal/` is present. The sdist ships no `formal/` (`MANIFEST.in:2`; pyproject packages only
   `tensor_engine*`), so an sdist install never builds the core. A wheel built with the core is tagged
   `py3-none-linux_x86_64` (`setup.py:45-47`), which PyPI rejects: it needs manylinux or auditwheel. No macOS or
   Windows wheel is planned (`README.md:834-835`). Without the core, ε sizing is lost on unproven reads
   (`tests/test_core.py:169-191`), so the README's μP table (`README.md:201-205`) is not what such a user gets. The
   suite refuses to start without the core (`tests/conftest.py:713-717`), so the README is never checked on the no-core
   path. The only sign is one `verified core unavailable` line among ~50 stated items (`tensor_engine/core.py:28`).
   Install (`README.md:25-29`) never mentions the core. Fix: build manylinux, macOS and Windows wheels with the core;
   warn loudly at derive time when it is missing; document the core under Install.
2. **No transformer happy path, and the release models need undocumented knobs.** The quickstart is a 3-layer MLP.
   The release-model driver passes `confirmed=`, `reference_confirmed=` (from `validate.premised_locations`),
   `base_steps=` and a `reference_executors` context (`experiments/release/arms.py:78-96,103-121,149-157`). The README
   mentions none of them (0 hits for `confirmed=` or `base_steps`). Without them, `param_groups`/`init_` refuse with
   `"<p> at ratios {...}: init_std undetermined past crossover at width an underived ratio, located under the premises
   of X: eps-free branch of Y"` (`tensor_engine/parameterization.py:268`, text from `:145-152`). That message names no
   remedy. Fix: add a short Llama-style quickstart (token ids `"BT"`, `CROSS_ENTROPY`, a depth axis, norms) showing how
   to confirm premises, and name `confirmed=` in that refusal.
3. **Stated assumptions are research notes, not checkable statements.** There are 131 distinct names across the
   goldens and 50-56 per transformer derivation (`tests/golden/derivation/transformer.txt:158,504,850`). The quickstart
   prints each `name: statement` (`README.md:101-102`). Each statement is a dense paragraph citing internal ids, e.g.
   "P60c 5d" (`assumptions.py:727-732`), "task 129, P51" (`:703-708`), `solve._premises_by_rule` (`:883-885`) and
   "unverified gpt-pro answer" (`:1410-1414,1655,1682`). The engine has 26 gpt-pro/astra mentions and 227 P-/task-ids in
   all. Names repeat per op without saying which op. Which ones a user can test (`Rung`/`CHECKS`, `assumptions.py:166-181`)
   is not shown. Fix: one plain sentence plus "how to check" per name (the validate check, or "untestable"), dedup by
   name with the op list, and strip process ids.
4. **The verification levels never say "proved" on any golden graph.** Every `verified:` line in
   `tests/golden/derivation/*` reads `0 proved, 0 derived` (1,194 lines are all `stated`; the rest have `undetermined`
   too). `README.md:177-182` and Status `:601-614` ("Formal verification", "proved for the ops the engine runs") invite
   reading the coefficients as Lean-proved. Todo R0 records strict 0/355 certified. Fix: state plainly in README that
   today every coefficient is `stated` at best, and why.
5. **The README is ~25% contributor and CI process, with leaks and stale references.** `README.md:638-845` (~210 lines)
   covers shard trains, `full_tier.json`, the R2 bucket's trust boundary, `dep_map`, release steps and "Owner actions".
   Leaks include "P300 (14)" (`:520`), "findings 2026-10-14" (`:579`), "the train lead runs" (`:678`) and "R9 stays
   open" (`:828`). The Layout table points to `docs/todo.md` and `research/`, which do not ship (`:636`), and `:546`
   points to `docs/papers/modular_norm.md` (not shipped). Fix: move `Running the tests` and `Release` into
   CONTRIBUTING, cut the leaks, and fix the Layout row.
6. **The shipped docs are internal logs.** `tools/release_files.txt` ships `docs/findings_log.md` (12,648 lines: 152
   PR refs, 86 task refs, 28 gpt/astra/codex mentions, 90 lead/pool/train mentions), `docs/formalization.md` (3,141
   lines, 55 task refs), `docs/findings.md` (1,388 lines; cross-architecture index entries `:198,1202,1345,1357`,
   "gpt-6-pro p21" `:208`) and `formalization_map.md`. `experiments/demos/PROTOCOL.md:263-304` keeps the dropped arm (d)
   history (correctly marked dropped). Todo R4 lists 474 open export blockers. Fix: ship a curated findings summary and
   keep the logs private, or scrub them.
7. **The quickstart breaks its own rule.** It traces at batch 2 (`README.md:96`) and trains at batch 32 (`:110`), while
   `:255-256` and the `trace` docstring say "trace with the training step's shape" (the batch caps gradient ranks). The
   README also never says how `reference={"width": 8}` relates to `widths=(4, 8)`. Later blocks are not standalone:
   they run in one shared namespace (`tools/package_check.py:51-58`).
8. **Errors: 5 of 15 sampled are actionable** (table below). Internal invariant failures are raised as
   `DerivationError` (`solve.py:824,1056,6031`), so they look like refusals, against `errors.py:78-80` ("any other error
   ... is a bug"). `FirstStepRefused` at `calculus.py:827` carries no reason.
9. **`validate.verify` cannot take `objective=`** (`validate.py:4367-4373` calls `trace` without it), yet
   `README.md:129-133` says an undeclared objective field is refused under SGD. Users then need the undocumented
   `verify_traced`.
10. **The README documents non-public names:** `tensor_engine.probes` (`README.md:471-475`), `formats.BF16` (`:408`),
    `GraphModel` (`:266,297`) and `UNIT_BASE_RATIOS` (`:269`). None is in `__all__` (`__init__.py:14-44`). Export them
    or drop them from the user docs.
11. **"Scaling rules in plain language" is not plain** (`README.md:47-51`: ρ_T, Gram ratio, Q(L), "depth-free stream
    makeup"). It also omits the known counterexample class that `docs/findings.md:16-21` records for that premise.
12. **The headline evidence is pending and negative so far.** The transferred engine is 1.3% (Llama) and 5.5% (ViT)
    worse than tuned SP (`README.md:357-367`). The width demos have "No results yet" (`:532-538`). DeepSeek and Kimi are
    "not ready" (todo R1). README `:563` presents them as working. Say what is ready.
13. (Unverified, needs a check) Calling `init_` and `param_groups` without `apply_multipliers` appears not to be
    detected (`setup_runtime.py:147-160` only guards a double apply). Derived factors would then drop silently.

## 1. Happy path

The README's `nn.Module` → `EngineOptimizer` quickstart (`README.md:82-115`) is short and copy-pasteable. Every
Library-workflow block runs as a fast-tier test (`tests/test_library_api.py:62-71`), and a 16-seed test checks that
it learns (`:74-95`). Each API name checked against the code exists with the README's signature: `trace`
(`frontend.py:1450`), `Traced.init_`/`apply_multipliers`/`param_groups` (`:1182,1338,1096`), `derive_for`
(`solve.py:3529`), `parameterize`/`format_table`/`factor_branches` (`parameterization.py:414,622,226`),
`export_rules`/`load_rules` (`rules_data.py:525,809`), `validate.verify` (`validate.py:4367`), `limit_reference`
(`tp/reference.py:138`), `lint` (`linting.py:47`), `EngineOptimizer` (`torch_optim.py:136`), and `PRESETS`, `HYPERP`
and every optimizer the README names (`__init__.py`). Friction:
- the optimizer is passed three times (`derive_for`, `parameterize`, `param_groups`);
- `base_betas` is mandatory;
- `factors=derivation.factors, branches=factor_branches(derivation)` is required boilerplate (refused if half given:
  `setup_plan.py:128-137`);
- the layout letter codes are explained only in the `trace` docstring.

## 2. Errors (15 sampled raise sites)

| Site | Message (gist) | Actionable? |
|---|---|---|
| frontend.py:5567 | loss fn in forward: "return the prediction and pass trace(..., objective=...)" | yes, exemplary |
| frontend.py:1518 | widths: "pass two sizes (low, high), e.g. (32, 64)" | yes |
| torch_optim.py:167 | groups without betas: "build groups with Traced.param_groups(..., base_betas=...)" | yes |
| calculus.py:3745 | "assignment ... has no rule for p: add a rule that applies to it" | yes |
| solve.py:5534 | pretrained but unstepped: "freeze it without pretrained=" | yes |
| frontend.py:9736 | copies ambiguous: "broadcast over positions implicitly" | partly (jargon) |
| solve.py:8351 | init_coherent leaves out a count "(leave init_coherent None ...)" | partly |
| exponents.py:687 | envelope branches move differently: "move along builds where every branch scales alike" | partly |
| frontend.py:8089 | embedding with padding_idx/max_norm/scale_grad_by_freq "is not modelled" | partly (implied remedy) |
| frontend.py:6654 | attention mask from activations: "needs a visible-count law or a score-bias rule" | no: theory gap, no workaround (HF padding masks) |
| frontend.py:8796 | "fixed projection ... would become a new input of assumed O(1) scale" | no |
| parameterization.py:268 | "undetermined past crossover at width an underived ratio ..." | no (`confirmed=` unnamed) |
| seeded.py:303 | "the seed is undetermined: ... sums internally over lengths no primitive rule declares" | no |
| solve.py:1056 / 6031 | "forward alternatives ... do not reproduce" / "exchanges' midpoint is no exact rescaling" | no: engine bug as refusal |
| calculus.py:827, step_constants.py:1818 | "first-step coefficients of transform X" / "cannot be composed with prediction metadata" | no |

Frontend errors locate well (node plus module path, `frontend.py:426-434`). Derivation errors speak the engine's
internal vocabulary.

## 3. Top-20 stated assumptions (frequency over `tests/golden/derivation/*`)

| # | Name (count) | Can a user understand and check it? |
|---|---|---|
| 1-4 | floored divisor gradient at its mean moment in training / at init (688 each); attenuation attained in training (688) / at init (538) | No. One norm's eps regime, stated as a paragraph on E[1/(m+eps)] (`assumptions.py:1923-1940`). Plain form: "each norm's input RMS stays well above its eps"; checkable (`upstream_floor_rows`, `divisor_rows`) but not said |
| 5 | uniform ids (175) | Clear, and **false for language data** (Zipf), which the statement itself admits (`:2277-2282`). Embedding lr/eps/wd rest on it. Needs a headline warning |
| 6 | trained random backward independence (147) | No: "Z-dot", "P60c 5d" (`:727-732`) |
| 7 | summed backward noncancellation (147) | No: "Z-dot parts", "task 129, P51" (`:703-708`) |
| 8 | premises read broadly (147) | No: engine bookkeeping, not a model assumption (`:883-885`); should not be listed |
| 9 | non-lazy tensors (147) | Mostly ("the layer is not linear in its parameters") |
| 10 | backward alignment (147) | No: "grown weight part's W^T g" (`:812-815`) |
| 11 | random backward independence (145) | No (same family as 6) |
| 12-13 | dense gradient support / ... beyond the sample (145) | Yes (no always-zero input coordinate); checkable |
| 14-15 | bounded radial share / ... beyond the sample (145) | No: "radial share", "P39 (unverified)" (`:2186-2192`) |
| 16 | change terms not anticorrelated (140) | Borderline: cites `add_bound`, `mul_delta` |
| 17 | symmetric activation input (137) | Yes: a pre-activation symmetric at init; a bias can break it |
| 18 | product change moments (135) | Borderline: "no magnitude conspiracy" helps; the rest is dense |
| 19 | unit crossover constant (132) | No: a solver convention (`crossover.py:26-30`) |
| 20 | canonical built part (132) | No: "b = k W^T v", `transpose_reuse_mixed` |

Verdict: 4 of 20 are plain and checkable (5, 12-13, 17), 3 are borderline, and the rest are internal. Two of them
(8, 19) are engine conventions, not facts about the user's model.

## 4. Docs

See must-fix 5, 6, 10, 11. The README has no d6 or cross-architecture claim (checked). It is 845 lines; the user
part ends at line 637.

## 5. Install

- Extras: `[torch]` (unpinned), `[dev]`, `[experiments]` (`pyproject.toml:15-21`). Base dependencies pin
  `highspy==1.15.1`, which can conflict in user environments.
- Python is >= 3.11.
- Without torch, torch names raise an error naming the extra (`__init__.py:58-62`), which is tested.
- The Lean core build needs elan, cmake, a C++ compiler and gmp/libuv headers (`tools/build_core.py:5-8`).
- Without the core: conservative fallbacks and a stated `verified core unavailable`, and coefficients differ. See
  must-fix 1.
- The licence is still an owner-confirm placeholder (`README.md:842`).
