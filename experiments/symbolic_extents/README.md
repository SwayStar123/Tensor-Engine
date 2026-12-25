# Symbolic extents: can exact shape expressions replace the replay certificate?

Prototype and measurements for one question: instead of re-running baked values at a few other batch and position
extents (`frontend._Builder.extent_free`, `replays`, `copy_extents`) and falsifying Dynamo's guards by running and
re-tracing the model (`dynamo_guards`, branch `cl-frontend-holes-3`), give every shape-derived value an exact symbolic
expression and let the verified core prove what the coefficients need. Shipped code is untouched; the plugin wraps the
shipped certificate at run time and asks the symbolic route the same question at every call.

Measured on `origin/cl-frontend-holes-3` (b689036, which has `Core/Guard.lean`), torch 2.14.1, 4 vCPU, with this
directory linked into that checkout. On master (no `shape_guards`) `proved` falls back to sympy's reduction: not
measured.

## The route (`symbolic.py`)

1. **One symbolic run per build.** The traced fx graph (the engine's own, already checked equal to the model) runs once
   on fake tensors whose batch and position axes are `ShapeEnv` symbols, under torch's Python dispatcher (without it
   C++ composite kernels such as `pad` and `interpolate` specialise every extent). Every tensor gets a symbolic shape,
   every shape-derived scalar an exact expression (`(s//100) + 1`, `Mod(s, 8)`), and `ShapeEnv` records a guard for
   every shape decision an op makes. No `torch.export`: the graph is not re-traced, so no branch is dropped that the
   engine's trace kept.
2. **Scalars.** A baked scalar is extent-free when `expr == traced value` holds at every extent >= 2: an exact
   falsifier search first (a counterexample is the refusal's text), then the core's `always`
   (`Core/Guard.lean`), under the stated domain.
3. **Tensors.** A value-free tensor is certified by an abstract interpretation at the ATen level (`Stability`): each
   axis is fixed, uniform along a symbolic extent, or indexed along it, and the tensor is *stable* when its entry at an
   index is the same at every extent where the index exists (the replay's "repeat" and "prefix" comparisons, as a
   property). One rule per ATen op class: factories, `arange`, pointwise ops (torch's own tag), slices from a fixed
   start, expand, triangles, cumulative sums, contractions over a fixed axis, lookups by a stable index; anything else
   over a symbolic extent refuses.
4. **Guards.** Proved at every extent by the core: certified. `expr == number` (what `ShapeEnv` records when an op
   takes a symbolic scalar as a literal: an eps, an integer index, a literal view size) or a guard of the model's own
   leaf code that is false at some larger extent: one run of the model there. It raises: the guard is the model's
   domain, stated (a position table of 64 rows, a fixed grid). It runs: a literal was read from an extent, refused.
   Shape branches inside torch's kernels are dropped (stated once: a kernel computes one function on all its shape
   branches). Two inputs' equal extents are one extent, stated.

## Measurements

`python -m pytest tests/test_frontend*.py tests/test_generality_audit_frontend.py tests/test_community_model_corpus.py
-n 4 -p experiments.symbolic_extents.plugin` with `SYMEXT_LOG=<dir>`, then `python -m
experiments.symbolic_extents.report <dir>`.

2,676 tests ran, about 98% (one test of `test_frontend.py`,
`test_multihead_attention_appended_zero_keys_have_first_step_constants`, does not finish here with or without the
plugin; the tests behind it on its worker are not in the data). 10 tests fail, the same 10 without the plugin. 2,913
traces, 1,047 of which asked a certificate; 3,284 symbolic runs (one per build), 9 stopped early (a modulo by zero
inside a kernel), no plugin error.

**Same answers, call by call.**

| `extent_free` calls (2,099) | symbolic accepts | symbolic refuses |
|---|---|---|
| replay accepts | 2,057 (1,168 constant, 889 stable tables) | 13 |
| replay refuses | 2 | 27 |

- The 13: every certificate of a trace whose run found a literal read from an extent. 2 are the tests' own `eps`
  cases (the replay refuses them one node later). 10, in 9 traces of 2 models, are a reshape pinning an extent where
  the model runs at other extents; in the one inspected the fx graph holds a literal view size
  (`sigmoid.reshape(8, 4)` at B T = 8) and does not run elsewhere, which the shipped route accepts because a view's
  sizes only set the shape. To adjudicate. 1 is a prototype gap (a kernel branch whose op was not attributed).
- The 2: a position extent the model fixes with a literal grid. The replay cannot run elsewhere and refuses; the
  symbolic route states the fixed extent (the model raises off it). A policy choice, one model.
- `copy_extents` (273 calls): 266 the same roles; 4 differ on a batch traced at one entry (not a symbol: 5 of 1,047
  runs, the route would ask for an example of 2 or more); 2 are `repeat_interleave` by a tensor of repeats (a
  data-dependent size, refused); 1 a batch of one again.
- Whole traces, among the 1,105 that asked a certificate or met a guard: 830 both accept, 47 both refuse for an
  extent, 11 only the symbolic route refuses (the cases above), 7 only the shipped trace refuses, each by a modelling
  refusal elsewhere in the frontend (a table selector outside its class, ambiguous copies), which this route does not
  replace; 210 are refused for reasons that are not extents.

**What it catches that the replay misses** (`probes.py`; each is accepted by the shipped trace with nothing stated):

| baked value | shipped | symbolic |
|---|---|---|
| scale `1 + T // 100` | accept | refuse: 1 as traced, 11 at T = 1024 |
| scale `(B + 100) // 100` | accept | refuse: 3 at B = 256 |
| scale `1 + (T % 8) (T % 17)` | accept | refuse: 17 at T = 33 |
| norm gain table `full(1 + B // 64)` | accept | refuse: filled with a value computed from an extent |
| norm eps `1e-5 (1 + T // 100)` | accept | refuse: `layer_norm` read it as a literal |
| `if T > 64 and T % 2 == 0: h = 2 h` (Dynamo) | accept | accept on the stated domain `T <= 64` |

Controls agree: `B`, `1 + T % 8` refused by both; `T // T`, `(2T + 2) // (T + 1)`, `(B T) // T - B + 1` and a position
table accepted by both (the scalars by simplification or a core proof).

The run also states what the replay never sees: 2,138 guards pin an extent to its traced value (a fixed grid, a
buffer of T rows), 457 couple two inputs' extents, 202 bound the domain, 823 are shape branches inside torch's
kernels. Of the 2,340 unproved guards the model raises where 2,178 are false (its own domain), runs where 48 are (the
literal reads above), and 114 are false at no tested extent above. Only 135 of 6,380 guards are proved outright: most
are equalities with a fixed size, true only at the traced extent.

**What it misses.**

- Hidden state and in-place writes the record does not show: the replay's first step (same inputs) catches them, a
  symbolic run does not. No test here refuses for that reason, but the check has to stay (it is the graph check's job).
- Data-dependent sizes (`repeat_interleave(x, tensor)`), values read out of fixed tensors as extents: refused, where the
  replay reads the constant. An extent traced at 1 is not a symbol.
- Tensor rules are per ATen op: 21 op calls over a runtime extent had no rule in the whole run (`repeat_interleave`,
  two reshapes, `linalg_vector_norm`, `floor_divide`) and refuse by default; none caused a disagreement.
- In-place writes through views are not tracked by `Stability` (functionalise the run first).
- The modelling refusals (about 33 of the 55 extent refusals) are untouched.

**Speed: it is not cheaper than the replay.**

| seconds over the run | shipped | symbolic |
|---|---|---|
| `extent_free` + `copy_extents` | 30.5 | 286 |
| Dynamo guard procedure | 357 | proofs under 1 ms each |
| total | 387 (18.5% of trace time) | 286 (x1.35) |

The replay runs small cones; the symbolic run runs the whole graph on fake tensors (3,284 runs: 87 ms mean, 50 ms
median, 4.8 ms per fx node; 18 s of the 286 are the runs of the model where a guard is false), 9 times the replay's
cost on these models (corpus: 43 s against 7 s). The total is lower only because the guard falsification and re-trace go
(their cost against the one kept run is not measured separately). The run's cost does not grow with tensor sizes,
and it need only run when the graph reads a size; run on every trace it would add about a third to trace time here.

## Design

**What the core must prove.**

- *Scalar extent-freedom*: `forall x >= 2 in D, e(x) = c`. `Core/Guard.lean` proves the closed form today
  (`(2T + 2) // (T + 1) = 2`, `(B T) // T - B + 1 = 1`, `min(T, 9) = 9` on `T >= 9`). Missing: hypotheses. `always`
  starts every extent at `m + 2`; with a per-extent range (`x = m + lo`, a bounded extent enumerated) it proves claims
  on a stated interval domain, which is what `symbolic.proved_on` does around the core today. Float expressions are
  proved over the rationals: exact for integer-valued expressions, to be stated for float ones.
- *Tensor stability*: the `Stability` rules as one decision procedure in the core (`Core/Extent.lean`), over the
  executable ops in `Ops/`, with soundness `stable t -> forall x x' i, i in shape x -> i in shape x' -> t x i = t x' i`
  and one lemma per op class. This is a calculus (restriction naturality), not a per-table proof, and it replaces the
  finite comparison at B - 1, 2B + 1, T // 2, T + 1.
- *Copy roles*: an output axis is the batch extent (`eq expr B`, a `Guard` formula) or reads position extents only (a
  syntactic check on the expression's symbols).
- Trusted, not proved: `ShapeEnv` and the fake kernels (as fx and Dynamo are today). One differential check keeps the
  boundary covered: the symbolic shapes evaluated at one other extent against a real run there (test-side).

**Guards.** `Core/Guard.lean` is reused as is for Dynamo's guards and for the run's own. Guards come as sympy from the
`ShapeEnv` (Dynamo's is reachable from its example values), so `shape_guards.formula`'s parse of guard source text goes.
`false_points`, its root search and the re-trace go: a guard is proved, or it is the stated domain; only a guard false
above the traced extents costs one run of the model there (`graph_is_model`, kept).

**What it deletes** (line counts on `cl-frontend-holes-3`).

- The replay certificate, 244 lines of `frontend.py`: `_replay`, `_resized`, `_replayed_equal`, `_Draws`,
  `_certificate_inputs`, `_recorded_call`, `extent_free`, `replays`, `extent_steps`, `stand_in`, `copy_extents`.
- Of the guard procedure, about 190 lines: `_dynamo_structure` (24), the false-point half of `dynamo_guards` (about 60
  of 101), `shape_guards.false_points`, `_nearest_false`, `_side_holds`, `_roots`, `_decided` (78), `formula` and
  `_size_read` (42, once guards are read from the `ShapeEnv`).
- Stage 2, about 220 lines: the hand-written extent lineage (`runtime_position` expressions, `canonical_extent`,
  `selector_expression`, `extent_expression`, `depends_on_runtime_extent`, `reject_runtime_literal`,
  `rebase_position_lineage`, `check_copy_roles`, the three-valued lineage), which re-derives by hand what the symbolic
  shapes give exactly.
- Refusals: of the frontend's 543, 55 concern extents. 14 (the certificate's and the guard procedure's) become the
  route's five verdicts; about 8 "unknown lineage" refusals become decidable; about 33 are modelling limits and stay.

**Migration.**

1. Ship the symbolic run beside the replay as a second, independent certificate: refuse where either refuses, state the
   run's domain. This closes the sparse holes at once and keeps the replay as the differential check.
2. Port `Stability` to the core with its soundness proof; extend `Guard.always` with per-extent ranges.
3. Read guards from the `ShapeEnv`; drop `false_points` and the re-trace; keep the one run where a guard is false above.
4. Delete the replay certificate and its tests (each replaced by the core proof or the differential check).
5. Stage 2: replace the extent lineage by the symbolic shapes.

**First step.** Step 1 for scalars only: run the graph symbolically, and at each scalar `extent_free` certifies also
require `constant` (falsifier, then `Guard.always`); refuse on a literal read the model does not raise at. It needs no
new Lean, deletes nothing, and closes four of the six probes above (the gain table needs the tensor rules, the
Dynamo branch the stated domain).

## Files

- `symbolic.py`: the route. `plugin.py`: the pytest plugin comparing it with the shipped certificate call by call.
  `report.py`: the tables. `probes.py`: adversarial models (`python -m experiments.symbolic_extents.probes`).
