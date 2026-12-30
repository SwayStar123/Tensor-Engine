# Audit: verified core ↔ Python boundary (origin/master b7a039b1, 2026-12-30)

Read-only. Nothing was built or run: every reproducer's "actual" output is predicted from the code path, not observed.
Five slice auditors (Sonnet) read the slices; the lead re-read the cause lines of findings 1-4 and 6.
Counts: soundness 1, wrong-coefficient 2 (one interpretation-dependent), quality 3, plus 3 unconfirmed leads.

## 1. A wrapper inherits its inner's structure descriptor: RMSprop is decided `aligned`, Adam `sign`
**Severity:** wrong-coefficient. **CONFIRMED-BY-READING** (structure path); lr difference predicted from `update_gains`.

- `calculus.py:1002` `Wrapper.descriptor = _inner("descriptor")`; `update_norms.PostSecondMoment` (`update_norms.py:~598`)
  overrides neither `descriptor` nor `structure`.
- `stock_reading.py:63-75`: `torch.optim.RMSprop` → `PostSecondMoment(Identity(FIXED, form=None), ENTRY, beta=alpha)`.
  Descriptor is `"plain"`; `Core/Structure.lean:63` `.plain => .aligned`. `Elementwise` (`calculus.py:1458`) sends
  `"elementwise"` → `.sign` (`:64`).
- Theory: with V₀ = 0, RMSprop's first step is G/√((1-α)G²) = sign(G)/√(1-α), Adam(β1=0)'s step up to an O(1)
  constant. `rules.update_gains` (`rules.py:391`): sign gain max(fi − P_eff/2, fi/2), aligned gain fi. They differ
  whenever positions grow.
- The only cover is `ENTRY_REWEIGHT_ALIGNED` (`update_norms.py:591`, "read as aligned, a positive reweighting"), written
  for Newton-Schulz inners; for a raw-gradient inner it is false (G/|G| is Sign(G)). `Structure.decide_sound` proves
  only descriptor → kind, so the theorem says nothing about the composed step: boundary check (d) fails here.

```python
from tensor_engine import Graph, Mono, Chain, Elementwise, derive_for, parameterize
from tensor_engine.calculus import Identity, SecondMoment
from tensor_engine.update_norms import PostSecondMoment

def graph():
    g = Graph(positions=Mono.of(width=1))          # P_eff grows with width
    d = g.dim("d", width=1, base_size=64)
    x = g.input("x", g.dim("in", base_size=8), encoding="dense")
    h = g.act(g.linear(x, d, "W_in"), "tanh")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"))
    return g

adam = Chain(Elementwise(memory_class="fixed"))
rms = Chain(PostSecondMoment(Identity(memory_class="fixed", form=None), SecondMoment.ENTRY, beta=0.99))
for o in (adam, rms):
    d = derive_for(graph(), o)
    print(d.assumptions.structures, {n: r.lr for n, r in parameterize(d, o).items()})
```
Expected: identical structures (`sign`) and width lr exponents. Predicted actual: `sign` for Adam, `aligned` for
RMSprop, RMSprop's lr lower on parameters bound by the update-gain row (up to d^-1/2 on the head). HANDOFF's
"RMSprop width = Adam" holds only at fixed positions. `Grafted(direction=PostSecondMoment(...))` inherits it
(`calculus.py:3270`).

**Fix:** the descriptor describes the composed step. Give `Core/Structure.lean`'s `Desc` an
`entrywiseNormalised inner` (and rows/columns) constructor decided in the core, and make `Wrapper.descriptor` abstract
for any wrapper whose map is not a positive scalar, so none inherits silently.

## 2. Step leaves raise no hazard: an indicator gate drops the non-PL premises relu states
**Severity:** soundness (stated assumptions missing; no coefficient change found). **CONFIRMED-BY-READING.**

- `primitives/base.py:1379-1392`: `kinked` / `dead_entries` read `bounds.hazards(defn.out)`.
- `defn/bounds.py:274-299` `_events` yields only for `Sel`, `Red` max, `Co("clamp")` and `Co` names in
  `activations.ACTIVATIONS`. `steps.STEPS` (`steps.py:42`: positive, negative, nonnegative, nonpositive, floor, ceil,
  round, trunc) are not there, so `Step.defn`'s `Co(fn, x)` (`primitives/step.py:28`) sends no event; the core's
  `hazards` ORs over what it is sent. The omission is in the Python encoding, outside any theorem.
- Consumers: `kernel_regularity.non_pl` (`:29-32`, `RANK_STABLE_LIMIT`), `feeds_norm_kink` (`:58-67`,
  `KINKED_NORM_STEP`), `onset._singular_kinks` (`INIT_KINK_DENSITY`).
- Theory: h·1[h>0] is relu(h); its backward dy·1[h>0] jumps in h and is 0 on a half-line, exactly relu's kernel.
  Traced `(a > 0) * a` lowers to `g.step` (`defn/program.py:413`), so traced models are affected.

```python
from tensor_engine import Graph, derive_for, SGD, LION
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import RANK_STABLE_LIMIT, KINKED_NORM_STEP

def mlp(gate, norm=False):
    g = Graph(); n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "gelu", name="h0")
    h = g.linear(h, n, "W_h")
    if norm: h = g.norm(h, "n1")
    h = g.act(h, "relu", name="h1") if gate == "relu" else g.mul(h, g.step(h, "positive", "ind"), "h1")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g

for gate in ("relu", "step"):
    print(gate, RANK_STABLE_LIMIT in derive_for(mlp(gate), SGD).param_stated.get("W_h", ()),
                KINKED_NORM_STEP in derive_for(mlp(gate, True), LION).param_stated.get("W_h", ()))
```
Expected `True True` for both; predicted actual `relu True True`, `step False False`.

**Fix:** a `Hazard.step` case in `Core/ScalarBounds.lean` read from `Step.leaf` (value jumps, derivative 0 on open
sets: dead and kink), emitted by `_events` for every `STEPS` leaf; an indicator-gate plant in
`tests/plants/kernel_regularity.py`. (`docs/todo.md:911` covers only `.clamp` dead=false.)

## 3. Two-moment dominance drops the exposure constant the offset premise of the same request applies
**Severity:** wrong-coefficient. **Path CONFIRMED-BY-READING; whether it is a bug depends on what
`mean_noise_ratio` means** (`sde.py:470`: "A / sigma where every scaled axis is 1 (absolute units)", one number for
every parameter).

- A routed member has `Exposure(scale, constant=k0/N0)` (`primitives/route.py:449`, `sde.py:34`). `Exposure.seen`
  shifts by `scale` only (`sde.py:46-48`); the constant goes as one token (`core.py:790`).
- `Core/TimeProgram.lean:138-156` `offset` uses it (`(i.constant, -1/2)`); `dominant` (`:123-135`) compares corners of
  r·∏x^q with no constant. So the offset reads the effective batch as c·B·E, dominance as B·E. Same for
  `time.dominant` (`core.dominant`, `sde.py:227`, `:517`).

```python
from fractions import Fraction as F
from tensor_engine.sde import schedule, TrainingScale, Exposure
from tensor_engine.calculus import ADAM
from tensor_engine.exponents import Mono
s = TrainingScale(mean_noise_ratio=2.0, axis_ranges=(("batch", 1, 1024), ("tokens", 1024, 1 << 20)),
                  stationary_mean_response=Mono(), integrated_covariance=Mono.of(tokens=1, batch=-1))
r = schedule(ADAM, s, exposure=Exposure(constant=F(1, 64)))
print(r.lr, r.eps, r.assumes)
```
At the member's own batch A/(σ/√B_eff) = 2√(B/64) runs 0.25..8 over B ∈ [1, 1024]: it crosses 1, so the engine must
refuse ("A and noise cross inside the stated axis ranges"). Predicted actual: it checks 2√B (2..64), declares A
dominant and sizes eps at that order.

**Fix:** carry the constant into `Demand` as one more corner factor c^(unit degree of mean − noise) (signLog already
takes rational bases); or state that the ratio is per parameter and refuse one `TrainingScale` across differing
exposure constants.

## 4. Without the core, `Balanced(iterations=n)` claims the sign outer product for every n
**Severity:** quality (fallback not conservative for this caller; `UNAVAILABLE` is stated). **CONFIRMED-BY-READING.**

`update_norms.py:~356` `_rank_one_is_sign = core.structure(f"balanced 1 {n}") is Structure.ALIGNED`. The fallback
(`core.py` `_aligned`) answers ALIGNED for every descriptor; the core answers aligned only for odd n ≥ 3
(`Core/Structure.lean:56,68`), `flat` otherwise. "Largest gain" is conservative for an lr exponent, not for a caller
that reads ALIGNED as a positive fact (`one_use_direction`, the sign-step closed form in `first_step`).
Reproducer: with `tensor_engine/_core/` absent, `Balanced(iterations=1, rank="one")._rank_one_is_sign` → True; with
the core, False. **Fix:** fallbacks return an undecided value (as `le` does with `UNKNOWN`); a caller wanting the
largest gain asks for that explicitly.

## 5. The verified scale order certifies three call sites; every other comparison runs its Python twin
**Severity:** quality (assurance gap against "No Python twin"; no disagreement found). **CONFIRMED-BY-READING.**

`core.scale_max` / `core.scale_add` have no engine caller (tests and `tools/core_differential.py` only);
`core.le` / `core.witness` are called at `assumptions.py:77`, `defn/bounds.py:105`, `defn/stochastic.py:73`. Coefficient
comparisons, envelope reduction and `onset._lower_corners` use `Mono.le` / `Envelope.le` / `exponents.witness`
(`exponents._violation`, `_positive_ray`). `le_true` / `le_false` / `violation_*` and the `sval_max` / `sval_add`
entries in `Core/Queries.lean` therefore cover almost no shipped computation, while `core.py`'s docstring says the
order is "computed by Lean code". **Fix:** route `exponents._violation` through `core.witness` (Python keeps only the
conservative path), delete `scale_max` / `scale_add` and their protocol arms.
Unconfirmed side note: `core._answer` skips the swept-axis guard (`exponents._read`) that the Python order applies; no
reaching path shown.

## 6. `time.filter` / `core.filter_report` has no engine caller
**Severity:** quality. **CONFIRMED-BY-READING.** Callers are tests and `tests/plants/core.py`; the engine reaches
`Filter.report` only through `time.schedule` and uses `filter_reply` for refusals (`sde.py:877`). The wrapper accepts
beta = 0 and returns refusal strings in `X | str` fields (truthy) that no engine code guards. **Fix:** delete the op,
wrapper, plant and boundary tests.

## Unconfirmed leads (SUSPECTED, no reproducer, not traced end to end)
- **Unrenormalised mask on attention weights:** `Core/ScalarKeys.lean` `keyReply` answers `.plain` for
  `mul(weights, window_pred)`; `Primitive.visible_keys` (`primitives/base.py` ~1620) then reads every key visible
  (T, not the window w). Unknown whether a traceable model produces the term.
- **Gate by division:** `Core/Slots.lean` `links` covers mul / sharedMul / ein / where; `Poly.supported` excludes div,
  so x / w with a parameter-only divisor reports no gate (role/grouping effect only).
- **Missing position counts compare equal:** `defn/slots.py` `_wire` uses `counts.setdefault(l.count, ...)`, so all
  count-less labels share an id and `symmetricCounts` passes on empty `own`; cross-attention Q and K might read as
  exchangeable unless `Graph.automorphism` compares extents itself.
- **Axis names in `Exp.toStr` replies:** `core._exp_mono` splits `a:p,b:q` and treats `1` as the unit; a user axis
  named with `:` or `,` (or `rulecheck_fields._powers`' unescaped names) breaks or misreads it. Contrived.
- A lowered `clamp` / `minimum` with a scalar bound is written with `abs` (`aten_lowering._extreme`): kink=True,
  dead=False despite flat regions (same class as todo:911, other path).

## Checked and found sound (by reading)
- **Scale protocol:** `_name`/`_unname` vs Lean escape/decode, hex integers, denominator refusals, `wf`, the 256 cap,
  `unit-shift` wire; `_reply` cache keyed on exact representations with normalisation applied per call. UNKNOWN is
  tested by identity before use at every site; `le_*` / `violation_*` hold on all nonnegative rays as callers assume;
  `sval_unitShift`, `corner_sound`, `signLog_sound` hypotheses match their callers.
- **No-core paths:** `solve.derive` states `UNAVAILABLE` (the only early return without it carries no coefficients);
  `sde.schedule` returns all-undetermined with it; `unit_shift`, `sign_of_product`, `dominant`, `clip_binds`,
  `time_round`, `Step.step`, quad/nest refuse; `hazards` → (True, True); parity/vanish/separable/ties/copy/keys/
  index-map fallbacks are undecided or False; certificate verdicts are the `UNAVAILABLE` object, never "certified".
- **Degrees / charts:** `_chart_nodes` rejects any `Co` with an attr, one-hot inputs, tables, a second input; floats
  convert exactly; unknown leaf names are refused by `Chart.decode`; `core.degrees`' one caller states
  `NORM_EPS_NEGLIGIBLE` on its fallback; `chart_profile` sign/veto order; `half_line_moments` at tau = 0.
- **Structure / rank / overlaps / passes / product / moments:** reply decoding (`_`, `exact`, missing entry =
  not derived, 0-based `passes`), descriptor fields of Orthogonal, Kronecker, Rotated, Dual, Balanced, Grafted.
  Certificate reply decoding (`certificate._report`) rejects digest/mode mismatch, missing/extra/duplicate verdicts,
  differing values, bad counts; `Rule.verification` does not read the checker.
- **Time:** `time.schedule` request matches `TimeProgramApi.input` field by field (flag arities, optionals,
  `eps=None` → two 0 flags reaching only stated premises); reply tags all decoded; number bases agree for every
  reader; `time.round` / `time.class` encodings and the state echo; `time_class(...) is True` reads UNKNOWN as no;
  `staircase_feedback`'s K and readings match its hypotheses.
- **Copies / keys / writes / alternating / reads wire** (labels, predicates, bands), partial.

## Not covered
`Core/Reads.lean` pull/join/demand and most of `Proofs/Core/Reads*`, `Term`, `Support`; `Fold`, `Transport`,
`AxisImage`, `Projection`, `Selection`, `Lookup`, `Dependence`, `ReadsDemand`; `rowReply`'s theorem; `provenance.py`,
`seeded.py`, `affine_lineage.py` beyond their call sites; `Product` / `Dependence` graph-line fields (`unk`, `vt`,
`grp`, `mv`) and the Lean row-replay credit logic; `crossover.py`, `param_geometry.py`, `backward_scale.py`,
`entrywise_cones.py`, `measurable.py`; `InitMoment` and `TimeProgram*` theorem statements (their coverage rests on
`Queries.lean`'s list, not on reading each statement). With `betas=None` an unchecked window can still give
`response_source="derived"` (the premise says "not checked"); `check_betas` passes "undecided"/"pole" step bounds on
the strength of the step's stated bound, not verified per transform.
