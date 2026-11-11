# Linus audit: engine core (solve / calculus / provenance / parameterization / assumptions / sde / primitives/base + neighbours)

Read-only audit at master 982e7dd47. Nothing was run except git/grep/sed/wc and three stdlib-`ast` scripts over the
source text (no repo import, no torch). Paths are relative to `tensor_engine/`. Confidence: **certain** = I read the
quoted lines and grepped callers across `tensor_engine/ tests/ experiments/ tools/`; **likely** = read the code, did
not trace every caller; **suspected** = pattern is there, the harmful path is not demonstrated.

Counts used below (ast-measured): `solve.py` 6039 lines, 202 top-level functions + 25 classes, 72 nested defs;
`Primitive` 109 methods + 25 class flags, 46 subclasses; `Transform` 34 methods + 27 declaration attributes;
654 function-level imports in the package, 481 of them intra-package; 26 `ContextVar`s.

## 1. Findings, worst first

**1. `exponents.py:56,88-99,111-120` — the engine monkeypatches `builtins.isinstance` for the whole process. (certain)**
```python
isinstance = builtins.isinstance        # this module's own type tests answer by representation (`free`)
...
    with _HOOK_LOCK:        # installed while any thread is inside: other threads' `_FREE` is empty
        _HOOKED[0] += 1
        builtins.isinstance = _type_test
```
Entered from `solve.py:4599` (`with free(axes.values()), rule_memo.suspended():`). While a derive is inside that
block, every `isinstance` call in the interpreter (torch, stdlib, the user's other threads) goes through a Python
function that inspects `Mono`/`Envelope` and can raise `NotUniform`, naming the caller via `sys._getframe(1)`. The
docstring admits the guard is not even complete (`type(x) is`, `match`, union types "are not guarded here") and is
propped up by a hand-kept allowlist in a test (`tests/test_stream_sweeps.py:471 UNGUARDED_FORM_READS`). A library
that rewires a builtin to enforce its own internal invariant is not a library. Fix: make the free pass run on a
distinct symbolic type (a `FreeScale` wrapper whose `Mono`/`Envelope` discrimination is a method that raises), so the
type system does the guarding and nothing global is touched.

**2. `solve.py:72,2824,2537,2607,3292` + `assumptions.py:1238,1241-1242` — the "fully general" solver names Route and Sinkhorn. (certain)**
```python
from .primitives.route import refresh_routed_support, selection_crossovers, support_stated      # solve.py:72
    refresh_routed_support(graph)                                                              # solve.py:2824, first line of _derive
        if not any(op.kind == "sinkhorn" and op.attrs["eps"] > 0 for op in graph.ops):         # solve.py:3292
    sinkhorn_defect_decay: Mono = field(default=Mono(), metadata=UNNAMED)                      # assumptions.py:1238
    held_selection: bool ...; route_margin_exponent: Fraction ...                              # assumptions.py:1241-1242
```
`refresh_routed_support` (`primitives/route.py:518-542`) *mutates the user's graph* on every derive: it pops and
rewrites `support_over / support / exposure_scale / exposure_constant / private_input` in the `attrs` of **other**
ops, which `primitives/linear.py:413,436,452`, `param_geometry.py:374,380` and `sde.py:50-53` then read back by string
key. So Route talks to Linear through a stringly side channel that the solver has to remember to refresh. The global
`Assumptions` dataclass carries three single-primitive knobs. This is exactly the CLAUDE.md "nothing specific to a
layer role" violation, in the solver's first line. Fix: a generic per-primitive `prepare(graph)` / `stated(op)` /
`crossovers(op)` pass iterated over `PRIMITIVES` (the hooks already exist for `stated`), route's facts computed into
a derived structure instead of written into foreign `attrs`, and primitive-owned assumption fields registered by the
primitive, with the "declared but no such op" check living in `Sinkhorn`.

**3. `primitives/base.py:375-1082` — `Primitive` is a 708-line, 109-method, 25-flag base class; 23 hooks have exactly one overrider. (certain)**
Measured over real subclasses (46): overrider histogram 0:14, 1:23, 2:9, 3:10. The one-overrider hooks:
`declared_regime_reads`(Attend) `floored`(Norm) `averaging`(Attend) `numeric_scales`(Sinkhorn)
`input_composition_depth`(HyperResidual) `param_stated`(Residual) `contraction_certificate`(Act)
`capture_write_law`(Residual) `unit_l2_over`(Norm) `noise_channel`(Dropout) `param_transposed`(Linear)
`deferred_inputs`(HyperResidual) `parameter_scaled_inputs`(Residual) `copy_axes`(Expand) `keeps_history`(DepthStack)
`added_table`(Offset) `param_is_multiplier`(Residual) `pair_restriction`(Keymask) `fixed_sums`(Sinkhorn)
`mixing_bound`(Sinkhorn) `eps_dominated`(Norm) `base_factor`(Contract) `weight_norm`(Bias).
Several are private phone lines between two primitives routed through the base class:
`input_composition_depth` is overridden only by HyperResidual and called only at `primitives/sinkhorn.py:139`;
`mixing_bound` is overridden only by Sinkhorn and called only at `primitives/hyper_residual.py:168`;
`floored` is Norm-only, called from `norm.py:278` and `residual.py:32`. And `applies_matrix` (set only at
`linear.py:167`) plus `param_transposed` (Linear only) are read at 13 + 11 sites in 9 modules: that is
`op.kind == "linear"` laundered through a boolean. This is the "growing set of base-class hooks for one family"
CLAUDE.md calls the warning sign, already at 23. Fix: split the interface into capability protocols
(`StreamUpdate`, `Normaliser`, `MatrixUse`, `Capture`, `Executed`, `TPLimit`), consumers ask
`capability(op, MatrixUse)`; two-primitive conversations become a shared claim/record type, not a base hook.

**4. `solve.py:2858-2884` — the solver regex-parses its own English to recover structure. (certain)**
```python
    for note in d.joint_optimality_unchecked:
        why = note.removesuffix(f"; {PRODUCT_KEPT}")
        group = re.match(r"every sigma over \((.*?)\): held", note)
        label = re.match(r"(sigma|mu|alpha)\[(.*?)\]: ", note)
        if note.startswith("every crossed fan's init: held") or group:
        ...
        elif label and label.group(1) == "sigma" and "a crossed fan's init, held" in note:
        elif share := re.match(r"built share of (.*?): ", note):
```
The notes are produced as f-strings at ~10 sites (`solve.py:2854,3082,3627,3660,3923,3963,3971,3979,4002,4005`).
Reword one and a parameter's `Rule.assumes` silently changes bucket (the `else:` arm attaches it to *every*
parameter). The same disease elsewhere: `onset.py:716 issue.startswith(UNSETTLED_SHARES)`;
`solve.py:4009 found[0][2].startswith(ATLAS)`; `solve.py:2803 c.names[i].startswith(("sigma[", "mu[", "alpha["))`;
`sde.py:526-528` builds `status = f"{'passes' if ... else 'fails'} over ..."` and two lines later derives the enum
with `status.startswith("passes")`; `onset.py:577` finds statements by `s.name == f"{COPY_COMMON_PREFIX}{site}"`.
`tests/` match `.issues` prose in 54 places, so the prose is frozen API. Fix: `joint_optimality_unchecked`,
`issues`, `unsettled` hold small frozen records (`kind` enum, `owner`, `axes`, `detail`); text is rendered at the
edge; `_held_stated` becomes a `match` on `kind`.

**5. `solve.py` — one 6039-line module holding at least six concepts, with god functions and a 52-field mutable result. (certain)**
Sections by its own comments: LP build (476-1900), LP solve/case-split/certificates (1900-2470), derive
orchestration (2470-3360), `_solve` (3360-3665), couplings/atlas (3794-4150), exact evaluation and backward
(4150-6039). Worst units: `_solve` 305 lines, 12 params, 15 closures sharing `rows/values/order/mode/attained` (one
`nonlocal rows, values` at 3554, `order[:] = ordered`, `mode[axis] = "rejected"`): a class written as a function.
`_build` 302 lines (1095). `_couplings` 222 lines with **16** parameters, 5 of them callbacks (3794-3795).
`_attained_change` 14 positional parameters (1058). `Derivation` (300-474) has 52 fields including caches and a
callable (`orders_memo`, `desiderata_builder`, `reach`), and is finished by 35 post-construction attribute writes
scattered over ~12 functions (`.stated` alone is written 16 times: 2488, 2550, 2574, 2701, 2710, 3038, 3039, 3088, 3595,
3601, 3606, 3609, 3613, 4270, 5219, 5271), some deduplicating with `dict.fromkeys`, some with
`if s not in derivation.stated`, some not at all. The "assumptions it rests on" output, the product's whole point,
is assembled by drive-by appends. Fix: split along the six seams (`lp_build`, `lp_solve`, `derive`, `couplings`,
`evaluate`, `backward`); `_solve` becomes a `_AxisSolver` object; `Derivation` frozen, built once from a
`StatedLedger` that owns ordering and dedup.

**6. `calculus.py` — one boolean is declared or forwarded 12 times through 7 layers. (certain)**
`second_moment_normalised`: `Optimizer` 123, `rule_data_for` 160, `transform_rule_data` 392/399, `Transform` 430,
`Wrapper` 679, `Elementwise` 1114, `Kronecker` 2101, `Rotated` 2293, `Grafted` 2511, `Chain` 2801, `Assignment`
3147 (+ `TransformRuleData` 361). `memory_class`: 17 sites; `normalises_after_filter`: 10. `Wrapper` (659-700)
hand-forwards 16 declarations and 11 hooks with `_inner(...)`/`_inner_hook(...)`. `Optimizer` (68-222) is an
"abstract base" of 22 methods with exactly two implementers in the whole repo (`Chain`, `Assignment`; `Sphere` is a
constructor), and most `Chain` methods are `return self._for(param, geometry).<attr>` (2784-2808). Every new
transform property costs edits in 6-7 classes; miss one and a wrapped/grafted/assigned transform silently reports
the base default (`False`). Fix: one resolved, frozen `TransformRuleData`-style record produced by
`optimizer.resolve(param, geometry)`; consumers read fields off it; `Wrapper` uses `__getattr__` delegation or
composes records; delete the `*_for` forwarding layer.

**7. `calculus.py` — "one concept per module" has five in it, glued by function-level imports. (certain)**
A `Transform` carries the symbolic rule (`entry`, `eps`), the torch execution (`execute`, `filtered`; 8
function-level `import torch`: 954, 964, 1231, 1253, 1791, 2206, 2214, 2435), first-step constants (`first_step`,
`action_ratio`; 6 lazy `from .step_constants import ...`), the TP limit (`limit_rule`; 3 lazy `from .tp.limits`),
and the SDE filter (`momentum_filter`, `step_scale_filter`). `Undetermined` lives in `sde.py:351` but the lower
layer needs it, hence `from .sde import Undetermined` inside functions at 214, 2721, 2830. Fix: `Undetermined` to
`exponents`/`errors`; execution to `torch_optim` keyed by transform type; first-step and limit rules registered from
their own modules.

**8. Package-wide import cycles papered over with 481 intra-package function-level imports. (certain)**
Per module: `provenance` 33, `solve` 27, `primitives.base` 22, `primitives.route` 19, `capture` 14, `calculus` 13.
Cycles in my area: `solve` <-> `onset` (8 lazy imports, each annotated `# cycle: onset imports solve`: 1091, 2508,
2953, 3098, 3124, 4797, 4843, 5923); `solve` <-> `provenance` (provenance 1100, 1160, 1216); `roles` <->
`provenance`; `calculus` <-> `sde`, `calculus` <-> `step_constants`; `graph` <-> `primitives` (graph.py:767 imports
at the bottom, `# noqa: E402`). `provenance.py:1011,1028` and `assumptions.py:617` import a *concrete* primitive
module (`primitives.linear.read_fans`, `primitives.act.subgaussian_claims`). Nobody can state the layer order of
this package because there is none. Fix: declare layers (exponents < graph < rules/primitives < provenance/roles <
solve < onset < calculus < sde < parameterization) and enforce with an import-linter contract; `onset` and `solve`
are one layer and should share a lower module for what they exchange.

**9. `DerivationError` is the house `except Exception`; the certificate alarm is guarded in 3 places and unguarded in 3. (pattern certain; an actual swallow suspected)**
`errors.py`: `CertificateValidationError`, `CaseSplitLimitError`, `ScaleTooComplex` (and `Infeasible`, `Unbounded`,
`Unsettled`, `Unsolved`, `InvalidState`) all subclass `DerivationError`. So the code needs
`except CertificateValidationError: raise` before each broad catch (`solve.py:3467, 3828, 4610`), and forgets it at:
```python
    except (NotUniform, DerivationError):          # solve.py:4681
        return None
            except (DerivationError, ScaleTooComplex) as error:     # solve.py:5245, 5257 (ScaleTooComplex is redundant)
                rows, settled = None, False
```
There a failed certificate, an `InvalidState`, or a rule bug ("a rule reads the change ... negatively") becomes
"growth not proved" / "its probe's sweep fails". `solve.py` has 40 `except` clauses and memoises exception objects
to re-raise them (`1993-1994: raise memo[hit][0].with_traceback(None)`). Search outcomes (infeasible, unbounded, out
of budget) are data, not exceptions. Fix: `CertificateValidationError` and `InvalidState` leave the
`DerivationError` tree (they are engine faults); `_solve_axis` returns `Solved | Infeasible | Unbounded | OutOfBudget`.

**10. `sde.py:818-1135` — `schedule` is a 318-line straight-line branch maze threading an error as a string. (certain)**
22 `MemoryClass.` tests and 26 uses of `moment_error` (a `str | None` accumulated with `moment_error = moment_error
or f"..."`), `response_source` assigned six magic strings (`"transform"`, `"stated"`, `"derived"`,
`"transform_declared"`, `"underived"`, `"moment dominance"`: 923-1054) and then branched on
(`1062: response_source != "underived"`), although the same file defines enums for the neighbouring fields. Helper
results are `value | str` unions tested with `isinstance(x, str)` (421, 440, 579, 586, 639, 687, 706). The same
try/except is pasted three times (413-418, 572-577, 673-678):
```python
    except NotImplementedError:
        return None, f"transform {data.transform.name} declares no executed momentum filter"
    except NotEvaluated as reason:
```
and `except NotImplementedError` as a "hook absent" protocol also eats any unrelated `NotImplementedError` raised
inside a filter. Fix: one `_filter(data, which) -> Filter | Refusal`; a `Refusal` dataclass instead of strings;
`ResponseSource` enum; split `schedule` per memory class behind a small table.

**11. `calculus.py:1035-1332` — `Elementwise(damped=False)` is Lion wearing an Adam costume. (certain)**
`LION = Chain(Elementwise(damped=False), "lion")` (2848). `self.damped` is branched on 25 times in the class and
changes the default memory class (1058), bias correction (1054-1055), the momentum filter (1323-1326: EMA vs
"Lion's sign argument"), and the executed step (1252-1258: `torch.sign(self.filtered(...))`); `moments()` raises
when it is False. A flag named for "has eps" selects a different optimizer. That is an optimizer special case
inside a transform, the thing the design principles forbid. Fix: `Sign` transform of its own (or
`Elementwise` = normaliser composed with a `Momentum` choice, as `Orthogonal` already does with `form`).

**12. Ambient state decides what arithmetic means. (certain)**
26 `ContextVar`s in the package (solve 6, claims/core 6, exponents 5, rule_memo 4). In `exponents.py` 39 reads of
`_SWEPT/_EXACT/_FREE/_MESSAGE/_MAX_HOOK` sit inside `Mono`/`Envelope` operations: comparison, hash and `str` of a
scale raise or not depending on the dynamic scope (`swept` docstring, 64-68). Flags are smuggled as fake axis names
with string prefixes and recovered with `startswith`: `solve.py:973 UNATTAINED_MARK = "?unattained"` (+
`exponents.py:544,551,561`), `solve.py:4594 f":free {len(sweeping())}.{i}"`, `solve.py:4677 f":step ..."`.
`_solve_axis` behaves differently under three ContextVars (`_solve_memo`, `_solve_certificates`,
`_branch_requests`, 1904-1906) and mutates emitted certificates afterwards (1950-1957). Fix: pass an explicit
`SolveSession` object; tag terms with a field, not an axis name.

**13. `assumptions.py` is a 1353-line junk drawer that contradicts its own docstring. (certain)**
`Stated` docstring (169-171): "fixed, owned by the primitive or transform that makes it". Reality: 93 of the
package's 285 `Stated(...)` literals live in `assumptions.py` (lines ~342-1066), including ones for unrelated
modules (compounding rounding bias, 540-565). Two are orphans no code references: `MEAN_FIELD_RATCHET` (546),
`MEAN_FIELD_SUM` (561); only docstrings in `compounding.py:101,148` mention them, so the approximation they describe
is never reported in any output, which is the "assumptions are explicit" rule failing silently. Fix: move each
`Stated` next to the rule that returns it; add a test that every module-level `Stated` is reachable from some
`stated(...)`/`assumes`.

**14. Dead and test-only code in the core. (certain unless marked)**
- `solve.py:2739 _sampled_value`: zero references anywhere.
- `solve.py:441 Derivation.noise_target`: zero code references (only `docs/done.md`, `findings_log.md`).
- `solve.py:106 STREAM_OPS`: unused by the engine; two tests read it. Its comment is stale too (`("stream",
  "residual")`; five primitives now set `stream_role`).
- `graph.py:312 BOUNDED_INPUT = of_scale("bounded_input")`: never referenced in code.
- `step_constants.py:959 ParamStep.coherent_amplitude`: zero references.
- Test-only: `provenance.py:788 coherence_disagreements`, `roles.py:299 tied_params`, `calculus.py:2745
  Chain.normalises_gradient`, `calculus.py:782 falling_step_cap`, `solve.py:452 Derivation.vanishing`,
  `solve.py:255 Build.frozen_splits`, `step_constants.py:421 sign_function_space`, `:791 muon_rank_cap_range`
  (the last two are "read by" generated Lean docs but by no engine path: a claim tied to code nobody runs).
- `provenance.py:805-862 update_structures`/`UpdateStructure`: used by one experiment and its test; the field
  `derived` ("structure in the TP limit") is the literal `Structure.ALIGNED` for every parameter (861), so `agrees`
  compares the optimizer against a constant.
- `primitives/base.py:556-568 _rules / runs_rule_set / defines`: detect overriding by
  `getattr(type(self), direction) is getattr(Primitive, direction)`, but no primitive overrides
  `forward/delta/backward/param_activation` any more (grep: only base.py defines them) and
  `primitives/__init__.py:66-67` *refuses* any that would for forward/delta; `__init__.py:97`'s
  `if primitive.runs_rule_set("forward") else None` is therefore a dead branch. Migration scaffolding left standing.

**15. `roles.py:227` — a hook called with `None, None` for two of its three arguments. (certain)**
```python
    writes = primitive.capture_write_inputs(op, None, None)
```
Signature is `capture_write_inputs(self, op, laws: list, scales: dict)` and the base default is
`tuple(range(len(laws)))` via `capture_inputs` (`base.py:496-502`): it works only because the three overriders
ignore the arguments. A capture-law hook is being reused as a structural "which inputs are stream writes" query.
Fix: a separate `stream_writes(op)` declaration; `capture_write_inputs` derives from it.

**16. `primitives/base.py:760-764` — the base class imports and type-tests one of its own subclasses. (certain)**
```python
        from .dependence import Gather              # cycle: dependence's rules read base's
        ...
        return ins[0] if isinstance(self, Gather) and len(set(ins)) == 1 and len(parts) == 1 else None
```
Put the gather case in `Gather.law`. This is the only concrete-class ladder I found in the base, which makes it
more embarrassing, not less.

**17. Silent fallbacks in the user-facing coefficient path. (likely)**
- `calculus.py:219`: `ratio = r.mu - r.sigma if radius == "init" and r.sigma is not None else ONE`. A user who asks
  `decay_radius="init"` gets the "update" radius for every zero-init weight; the only trace is two docstrings
  ("falls back to 'update'", `calculus.py:211`, `parameterization.py` parameterize docstring). Nothing in
  `Rule.assumes` says which radius a given parameter got.
- `calculus.py:3060`: `manifold = manifold if manifold is not None and manifold.holds(param) else None`. An
  `Assignment` rule that puts a zero-init matrix on a sphere is "ignored elsewhere" (class docstring) with no
  statement on the rule.
- `solve.py:604`: `known = {v: self.known.get(v.owner, ONE) ...}`: a negatively-read scale with no previous-solve
  value is read as Theta(1). Probably the fixed-point seed, but it is indistinguishable from a missing entry.
  (suspected)
Fix: each fallback appends a `Stated` to the affected parameter, or raises.

**18. Stringly-typed enumerations beside a perfectly good `Choice(StrEnum)`. (certain)**
`calculus.py`: `rank: str | Mono = "full"` with `"auto"`/`"one"` compared at 1362, 1747, 1749, 1869, 2132, 2172,
2181, 2306, 2347; `branch: str = "polar"` vs `"linear"` (1867-2041); `manifold.step == "tangent"` at 3062 while
3 lines of the same file use `ManifoldStep.RAW`; `weight_decay(..., radius: str = "update")` receives
`DecayRadius(decay_radius).value` from `parameterization.py` and re-wraps it (`calculus.py:216`). `solve.py`: LP
variable kinds are bare strings (`"F" "T" "S" "Sprop" "V" "sigma" "mu" "alpha" "grown"` + `"D"/"A"/"N"`+channel),
45 comparisons; per-axis `mode` is `"order" | "enforced" | "rejected"` (3462-3533). `roles.py:580-583` builds
`role_key` out of `f"position:{...}"`, `f"side:{...}"` strings and classifies with `p.startswith("output:")`.
`parameterization.Rule` exports `memory_class: str`, `response_source: str`, `biased_drift: str`,
`augmented_state: str`. Fix: enums / small records; `Var.kind` an `Enum`.

**19. Copy-paste. (certain)**
`cap` property identical in `Orthogonal` (1942), `Kronecker` (2161), `Rotated` (2352); `structure` identical in
`Orthogonal` (1946) and `Kronecker` (2165); `vectors()` returning `Elementwise(memory_class=self.memory_class)` at
1968, 2199, 2425. `X[name] = X.get(name, ()) + items` for `param_stated`/`by_param`/`result` 14 times in `solve.py`
(2531, 2576, 2626, 2651, 2706, 2708, 2713, 2895, 3597, 3608, 3615, 5031 ...).
`weights = {axis: Fraction(1)} if isinstance(axis, str) else axis` at `solve.py:1948, 2049, 2257, 2330, 3642`.
`parameterization.py`: five `None if extra is None else extra.<field>` in one call, and two
`Rule(name, shape, ONE, None, None, None, None, None, None, ...)` with six positional `None`s.

**20. Docs that narrate history instead of the code. (certain, minor)**
`calculus.py:210` and the `parameterize` docstring: "reproduces the old lr * wd invariant"; `provenance.py:39-40`:
"It replaces the `delta_propagation` choice". There is no "old" in a project with no users and no compat; the
`solve.py` module docstring (lines 1-50) is a 50-line essay on a file whose rule is "short docs".

## 2. What is actually good

- Almost no architecture/optimizer `isinstance` ladders: outside the frontend I found one on a concrete transform
  (`filter_transforms.py:58`) and one on a primitive (`base.py:764`). `op.kind == "<literal>"` occurs once in my
  whole area (`solve.py:3292`). The discipline is real; the leaks are through hooks and attrs, not ladders.
- No bare `except`, no `except Exception` in any audited file; refusals are typed and carry reasons.
- Every primitive's forward/delta runs a rule-language rule set, enforced at import (`primitives/__init__.py:63-70`);
  no primitive carries hand-written exponent Python.
- Exact rationals throughout, LP results re-verified by certificate (`lp.verify`, `_require_result_coordinates`),
  solver output re-evaluated exactly. That is the right paranoia.
- `Undetermined` is propagated instead of guessed (`parameterization._schedule_factor`); `Assumptions.__post_init__`
  validates inputs hard; `parameterization.py` and `geometry.py` are small and readable.
- Truly dead code is rare for 64k lines (about ten items); no compat shims or aliases found.
- Paper claims are not hard-coded in the solver; presets are data (`SGD = Chain(Identity(), "sgd")`).

## 3. Systemic patterns and what would stop them

1. **Feature-by-accretion on the base class.** Each new primitive or optimizer family lands as "one more hook with
   a safe default" (23 single-overrider hooks, 27 Transform flags, 3 single-primitive `Assumptions` fields). Rule:
   a new base-class member needs two overriders or goes in a capability protocol. Tool: a test that fails when a
   `Primitive`/`Transform` method has exactly one overrider outside an allowlist that can only shrink.
2. **Prose as data.** Notes, issues and statuses are f-strings that later code parses. Rule: nothing may
   `startswith`/`re.match`/`in` a string the engine itself produced. Tool: a lint over `tensor_engine/` for those
   calls on `issues|note|why|status|reason|.name`, and stop tests asserting on prose substrings.
3. **No layering, so cycles are solved locally.** 481 lazy imports. Tool: `import-linter` (or a 30-line ast test)
   with a declared layer order and a budget of zero new function-level intra-package imports.
4. **Size budgets exist for Lean but not Python.** Tool: fail on functions > 80 lines, > 7 parameters, modules >
   1500 lines, with today's offenders allowlisted and the list only allowed to shrink.
5. **Exceptions and ContextVars as plumbing.** Search outcomes travel as exceptions under a single base class;
   session state travels as ambient variables; in the limit this produced the `builtins.isinstance` patch. Rule:
   expected outcomes are return values; engine faults are a separate exception tree; session state is an argument.
6. **Results built by mutation.** `Derivation` is appended to from a dozen places. Rule: result objects are frozen
   and built once.
