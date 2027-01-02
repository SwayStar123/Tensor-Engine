# Scoping: the derivation hot path in the verified core (2027-01-02)

This note answers the owner decision to move `derive_for` into executable Lean (`formal/TensorEngine/Core`, compiled by
`tools/build_core.py`). It has four parts: map, design, a measured prototype, and an estimate. All measurements were
taken on one 4-vCPU cloud box, single-threaded, with the core built. Profiles come from py-spy at 100–200 Hz.
The prototype is on branch `claude/derivation-verified-core-y3u98w`, and is not for merge:
- `Core/SweepBench.lean` and `Core/AlgebraBench.lean`;
- the `rulecheck`, `sweep-bench` and `algebra-bench` verbs in `Core/Api.lean`;
- `experiments/core_derive_scope/`: `run_case.py` and `analyze.py` (profiles), `bench_sweep.py` and `bench_algebra.py` (§3), `estimate.py` (§4).

Earlier profiles are in `docs/research/engine_speed.md`.

## 1. Map

Call graph, with file:line in `solve.py` unless a file is named:

```
derive_for :3973 ─ derive_uncertified :4525 ─ _derive_stepped :5353 ─ _derive :5554
  _derived_propagation :8047      shares fixed point (≤10) around _derive_with :5735
    _derive_with: known-scales loop (≤10) and coupled loop (≤10) around _solve :6562 → _solve_rows :6597
      _built :2492 → _build_rows :1997        LP rows: rules under _LPContext :940 (symbolic, Affine)
      settle (≤10) × axes → _solve_axis :3350 → _lexicographic_solve :3804 (HiGHS, lp.exact_dual / verify)
                                             desiderata.enforce (case splits) + _certify_branches :3507
      _couplings :7207         per component: _rays(k,(1,2,4)) × (1+2k) × solve(w) = LP + evaluate_at on Graph.along
    _sampled_readers :5965     ≤64 corners, each _evaluated + eps_readings → onset.orders (onset.py:1190)
  evaluation: _evaluated :7955 → evaluate_with_shares → _resolved :8780 → _sweep :8383 (copy rounds ≤200)
      → _propagate :10673 / _backward :10933 (≤4 sweeps, then _least_fixed_point :8554)
      rules under _EvalContext :7751 (concrete Mono/Envelope), memoised by rule_memo.py, interpreted by rulelang/semantics.py
  exchange.certify (exchange.py:49): one derive_uncertified per order of each exchange (0% on all three inputs)
```

**Where the core is called.** Only for leaf questions, one text request each, with the reply `lru_cache`d in Python:
- defn facts (`scalar.*`, `reads.*`, `slots`, `chart*`, `init.moment`, …);
- onset (`time.round`, `time.class`, `box.corner`);
- calculus (`structure`, `rank`, `time.*`);
- `measurable` (`product`, `moments`);
- `sign-log`.

The certificate checker (`cert`) is never called inside `derive_for`; only tools call it.

**Overlap with logic the core already holds.** One true twin and two partial overlaps:
- **Twin:** the envelope order, `exponents._violation` / `_positive_ray`, against `Core/Scale.lean`'s proved `violation` / `le`.
- **Partial:** the rule interpreter. `rulelang/semantics.py` and `Rules/Lang.lean` run the same generated ASTs (`Rules/Gen.lean`, all 46 primitives). The Lean side evaluates monomials only: no envelopes, no symbolic pass, no attribution.
- **Partial:** `lp.verify` against `Core/Lp.lean`. The Lean checker covers lexicographic certificates only, not search, disjunction or piece certificates.

Measured inputs, `derive_for` time on this box:
- the grid `transformer` / adam: 33 ops, 3.0 s;
- HF Llama (`lint_demo` `hf_llama`) / adam: 44 ops, 5.4 s, plus 11–13 s of tracing;
- the kimi_k3 reduced replica / hyperp: 141 ops, 784 s, plus 9 s of tracing and 7 s of `parameterize`.

Inclusive shares of `derive_for` in %. A stage's share includes the stages it calls:

| stage | small | HF | kimi |
|---|---|---|---|
| evaluation `_resolved` (all callers) | 27.5 | 42.1 | 49.5 |
| ├ `_propagate` | 24.3 | 38.0 | 41.3 |
| └ `_backward` | 6.1 | 7.7 | 14.3 |
| LP rows `_build_rows` | 24.1 | 16.6 | 0.5 |
| LP solve (HiGHS, exact dual, enforce) | 1.7 | 11.3 | 5.2 |
| onset recurrence (`orders`, `onset`) | 15.0 | 13.4 | 27.8 |
| `_couplings` | 0 | 5.8 | 54.9 |
| `_sampled_readers` | 0 | 0 | 36.9 |
| `_certified_searches` / `_verify_*` | 0 | 0.1 | 1.3 |
| structural facts (`provenance`, `defn/`) | 23.3 | 19.0 | 20.5 |
| rule interpreter (`rulelang/semantics.py`) | 45.9 | 33.8 | 27.9 |
| `rule_memo` (wraps every rule call) | 59.6 | 66.8 | 57.7 |
| core calls (`core.request`) | 2.2 | 1.7 | 5.9 |
| envelope normal form + order | 1.2 | 1.8 | 3.2 |

Inside kimi's two drivers:
- **`_couplings`:** 93% goes to its per-ray `solve(w)`. Of that, 72% is evaluation, 12% LP and 4% `Graph.along` copies.
- **`_sampled_readers`:** 75% goes to `onset.orders`, reached through `eps_readings`, and 22% to evaluation. Text core calls (`time.round`) take 13%.

Self time by module, in % of `derive_for`:

| module | small | HF | kimi |
|---|---|---|---|
| `exponents.py` | 13 | 20 | 16 |
| `claims/` | 18 | 16 | 11 |
| `rulelang/` | 15 | 9 | 9 |
| `solve.py` | 8 | 9 | 11 |
| `defn/` | 9 | 8 | 10 |
| `rule_memo` | 2 | 4 | 5 |
| `fractions` | 4 | 3 | 3 |
| `core.py` ctypes | 3 | 2 | 6 |
| LP | 1 | 2 | 6 |

There is no single hot loop. The cost is interpretive: the rule interpreter, monomial algebra and claim bookkeeping, re-run by the drivers (couplings rays × evaluation, reader corners × onset).

## 2. Design

**Owner decisions first.** Both need a CLAUDE.md change before S1:
- Once evaluation runs only in Lean (S1), "without the core, a conservative path" becomes "without the core, no derivation (refused)".
- `exponents.py`'s order and normal form stay in Python as a recorded temporary twin from S1 to S5. Their other callers (`_LPContext`, onset, provenance, desiderata, the drivers) build `Envelope`s until their own stage, and a core call per operation (about 7.5 µs) loses to the Python copy (0.44 µs).

**Data model (Lean, `Core/`):**
- Axes are interned per derivation as ids in name order; the names stay in Python.
- A `Mono` is one flat `Array Int` of `(axis, num, den)` triples, reduced, merged linearly. A dense vector per axis is wrong: monomials are sparse over 34 (small, HF) to 86 (kimi) axes, because the engine mints tracer axes (`zz_claim*`, `?upper*`, `zz_x0`). The prototype measured dense at 7–24x slower than the flat form.
- A `Scale` is a max of mins, `Array (Array Mono)`. The normal form ports `exponents._normal_form` with its exact tie-breaks.
- `Affine` is a constant `Scale` plus a sorted `Array (VarId × Rat)`.
- The graph is an `Array` of `Rules.OpInfo` with interned tensor ids. The rule vocabulary is resolved in Python once per graph, and structural facts are passed in per graph until S4.
- Rules keep the generated `Rules.Expr` ASTs. `Lang.eval` is generalised over a value class with two instances: concrete `Scale` and symbolic `Affine`.
- Effects are returned as data, not read from ContextVars: requires, issues, regimes, claim and attainment reads, and branches. `rule_memo.py`'s replay of side effects disappears, and memoisation becomes plain function calls.

**Boundary:** a graph handle, one per derivation (`te_core_graph(bytes) → lean_object*`, binary, interned ids). Calls on it are coarse: first one evaluation per call, then one pass, then one `derive`. Two measurements rule out anything finer:
- a minimal text round trip costs 4–5 µs;
- text parsing costs 100–160 ns per byte, which was 90–96% of the prototype's Lean call.

A cached Python monomial operation costs 0.44 µs, so a call per operation loses. Python keeps tracing, torch, `parameterize` and reporting; it decodes replies to `Mono` / `Envelope` for output only.

**Stages.** Each stage lands alone and keeps the derivation golden byte-identical. The line ledger after the table checks net-negative.

| stage | moves into Lean | deletes (Python, lines) | soundness statement |
|---|---|---|---|
| S1 algebra + evaluation | handle and binary codec; `SMono` / `Scale` with normal form, `_violation`, `_summands`, `mono_min`; `_evaluated` in one call: shares fixed point, copy rounds, `_propagate`, `_backward`, least fixed point; the claim layer those read (`Claim.exponent` reading, attribution, attainment readings, boxes, falls) | the `solve.py` evaluation functions (1.7k); `fixpoint.py`'s solver (0.7k; `bounded`, `memoized`, the refusal classes and `substituted` stay as flags and wrappers for `provenance`, `readings`, `step_damping` and onset); the evaluation half of `rule_memo.py` and of `claims/` (~0.5k); `core.py`'s scale codec. Kept: the order and normal form (temporary twin), and `test_rulecheck_differential*`, which now checks the Lean evaluation against `semantics.py` | refinement `toExp (op a b) = Exp.op (toExp a) (toExp b)`; `sval (normal s) = sval s` on every ray; the existing `Scale` order theorems; the existing sweep theorems (`Proofs/RuleCheck/Sweep*.lean`, 1.4k lines) lifted from `Exp` to `Scale` |
| S2 onset | `onset.orders` on S1's kernel, `time.round` in-core | the recurrence in `onset.py` (~0.6k) | existing `round_roundTrip` and `sval_stepOrder`, plus the recurrence's spec |
| S3 symbolic rows | `_LPContext`, `_build_rows`, `Affine` | rows (0.9k). `semantics.py` stays: `defn/`, `provenance`, `graph.py`, `frozen_reads.py`, `bound_types.py`, `claim_readers.py`, `claims/attainment.py` and five primitives still call it | a row is sound where substitution is proved to commute with `eval`: `Proofs/Core/Replay.lean` proves it on a fragment (no `maxOf`, `prune`, `saturate`, gains or `le`). Rows outside the fragment show as uncertified, with the first rejected row, in `cert` and the coefficient-certificates generator only; `derive_for`'s output and the golden do not change |
| S4 structural facts | `provenance` (init provenance, correlated operands, block means) and the defn facts the rules read, computed from the handle; many already call the core. The cold rule callers (`graph.py`, the primitives, `bound_types`, `claim_readers`, `frozen_reads`, `attainment`) switch to one memoised core request per rule quantity | `provenance.py` (2.6k); `rulelang/semantics.py` and `vocabulary.py` (0.9k); `test_rulecheck_differential*` and its shared module (4.3k test lines); the `defn/` code the handle replaces (unmeasured, out of 15k) | each fact's existing core theorem (`Proofs/Core/*`), now applied in place of a Python re-derivation |
| S5 drivers + LP | couplings rays, reader corners, settle and order loops, the parametric atlas, uniqueness; an exact lexicographic simplex, untrusted, whose certificates a proved checker accepts. `Core/Lp.lean` is extended to search, disjunction and piece certificates. HiGHS stays as a proposer only if the Lean simplex loses on the largest LPs | drivers and LP in `solve.py` (1.65k), `lp.py`'s certificate code (0.3k), `desiderata.py` (0.4k), `parametric*.py` (2.1k), the twin in `exponents.py` (0.25k) | `lp_certificate_identity_holds`, `certified_maximal` / `_unique` (both exist); termination by fuel |

**Line ledger**, in thousands of lines. Proofs are counted as added, and tests they make redundant as deleted ("Proofs replace tests"). Whether proof lines count toward the owner's rule is the owner's call:

| stage | adds: Lean code + proofs | deletes: Python + tests | net |
|---|---|---|---|
| S1 | 3 + 1.5–3 | 2.9 + ~1.5 (`test_fixpoint*`, `test_stream_sweeps`, the evaluation half of `test_rule_memo`) | +0.1 to +1.6 |
| S2 | 1 + 1 | 0.6 + 0.4 (`test_eps_damped_onset`, `test_onset_step_breakit`) | about +1 |
| S3 | 1.5 + 2–4 | 0.9 + none identified | +2.6 to +4.6 |
| S4 | 2 + 1 | ≥3.5 + 4.3 (the rulecheck differential) | at most −4.8 |
| S5 | 3 + 1 | 4.7 + 2.5 (`test_desiderata`, `test_parametric_lp`) | about −3.2 |

S1–S3 cannot each be net-negative: the data model, evaluation and proofs are paid before the large deletions become possible. The running balance turns negative at S4 at best and at S5 at the midpoints. The owner must choose: land S1–S4 as one train, net-negative together only at the optimistic end, or apply the rule to the running balance.

## 3. Prototype, measured

**Sweep.** `solve._propagate` iterated to its streams' fixed point. The Lean side is the existing rules model (`Rules/Sweep.lean` plus `Lang.eval` over `List (String × Rat)`), reached through the real core library.

*Asserted equal to solve's own run:* every tensor's forward scale, its change per channel, the streams and convergence, all as the rulecheck differential harness records them.

*Not modelled, so not compared:* claim attribution (`claims_used`, `typed_delta`, `_attained_roles`, `_delta_readings`), free-box corners, falls, issue and require records, and the exact stream solve (the harness forces the Kleene iteration).

*Timing method:* Python replays the same recorded `_propagate` calls, with structural scopes warm as in a derive. "Cold" means a fresh `rule_memo`; "warm" means every memo lookup hits.

| graph | ops / sweeps | Python cold | Python warm | Lean call (text parse + eval) | Lean eval |
|---|---|---|---|---|---|
| mlp2_relu | 8 / 1 | 14.9 ms | 1.5 ms | 1.7 ms | 0.18 ms |
| transformer | 33 / 1 | 88 ms | 15 ms | 9.4 ms | 1.1 ms |
| deep | 21 / 2 | 73 ms | 12.6 ms | 6.0 ms | 1.4 ms |
| HF Llama | 44 / 2 | 91 ms | 19 ms | 17.8 ms | 1.8 ms |
| kimi replica / adam, per ray | 141 / 2 | 372 ms | 65 ms | 171 ms | 6.8 ms |

kimi's sweep is piecewise, so the harness runs one query per ray. The row covers 2 of the 36 rays: each ray rebuilds its `Graph.along` copy and recomputes structural provenance in Python, and the full run passed 30 min without finishing.

- The bare rule arithmetic and sweep run 50–82x faster than cold Python and 8–14x faster than warm (kimi: 55x and 9.5x).
- In the derive profiles, `claims/` frames sit under 39–52% of `_propagate` samples, and `claims/` or `defn/` under 44–59%. The real S1 speedup is therefore unmeasured and lower than these ratios.
- The text protocol costs 5–25x the evaluation itself. kimi's query is 1 MB, and parsing it is 96% of the call.

**Algebra.** The `_combine` and `_powers_le` calls recorded from a real derive (the first 200k). Every Lean result is checked equal to Python's:

| per op | small (148k calls) | HF (199k) | kimi (200k, 86 axes) |
|---|---|---|---|
| Python raw (`_combine.__wrapped__`) | 2578 ns | 3559 ns | 1418 ns |
| Python as shipped (lru hits) | 438 ns | 470 ns | 450 ns |
| Lean `Exp` (`List (String × Rat)`, the rules model) | 427 ns | 405 ns | 504 ns |
| Lean dense `Array Int` per axis | 1322 ns | 1067 ns | 3299 ns |
| Lean flat sparse triples (`SMono`) | 152 ns | 146 ns | 135 ns |
| one core call per op (text) | 7533 ns | 7064 ns | 7817 ns |

Over shipped Python, the flat form gains only about 3x per operation. Today's `Exp` gains nothing. The sweep's 8–14x warm gain comes from dropping the interpretive layers around the operations (ContextVar reads, memo keys, isinstance dispatch), not from faster arithmetic.

**What fast Lean has to look like:**
- Flat scalar arrays, interned ids and enums: no `String` keys, no per-entry objects, no `eraseDups` plus insertion sort per op. The last one is what `Rules/Exp.lean`'s `build` does today.
- Linear merges, and `Array` updates under unique ownership, so they happen in place.
- No `List.mapM` over large inputs: the prototype overflowed the stack at 200k items.
- No persistent maps in inner loops; index arrays by tensor id.
- `SMono` still has headroom: the benchmark dispatches on an op string, and small `Int`s are boxed.

## 4. Estimate

**Method.** `estimate.py` computes these from the raw profiles. The arithmetic:
- p is the union share of `derive_for` samples under the stages ported so far. Structural-fact samples are excluded until S4 ports them.
- Speedup = 1/((1−p) + p/r). The ported-part speedup r is not measured beyond the bare sweep, so each cell gives r = 3 / 10 / 40: roughly the algebra-only gain, the warm sweep, and the cold sweep.
- Suite worker-s = 35.9k + 25.0k × (derivation-test share kept) × Σ w·(0.15 + 0.85/speedup).
  - The 60,864 worker-s total and its 41% derivation share are the owner's 2027-01-02 figures.
  - Three terms are assumptions, not measurements: that 85% of derivation-test time is `derive_for`; the weights w = 0.5 kimi-like, 0.3 HF-like, 0.2 small-like; and that `test_rulecheck_differential*`, 7.3% of `tests/file_times.json`'s recorded seconds, lies inside the derivation share and is deleted at S4.

| after | p small / HF / kimi | speedup small / HF / kimi (r = 3 / 10 / 40) | suite worker-s (r = 3 / 10 / 40) | Lean, new | proofs, new lines |
|---|---|---|---|---|---|
| S1 | .24 / .37 / .43 | 1.2–1.3 / 1.3–1.6 / 1.4–1.7 | 55.6k / 53.7k / 53.1k | ~3k | 1.5–3k (lifting the 1.4k of sweep proofs and the 0.75k of scale proofs to `Scale` values; refinement) |
| S2 | .34 / .48 / .65 | 1.3–1.5 / 1.5–1.9 / 1.8–2.8 | 53.2k / 50.6k / 49.7k | ~1k | ~1k |
| S3 | .55 / .62 / .66 | 1.6–2.2 / 1.7–2.6 / 1.8–2.8 | 52.0k / 48.9k / 47.9k | ~1.5k | 2–4k for the full-language substitution lemma; `Replay.lean` is 1k lines for its fragment |
| S4 | .78 / .81 / .86 | 2.1–4.2 / 2.2–4.8 / 2.4–6.3 | 46.7k / 43.4k / 42.3k | ~2k | ~1k of glue to the existing fact theorems |
| S5 | .98 (assumed) | 2.9–22 | 45.0k / 41.0k / 39.8k | ~3k | ~1k (certifying: the checker is already proved; extend it to search, disjunction and piece certificates) |

Three effects are not modelled:
- **Upside:** pure functions let structural facts and evaluations be shared across rays and corners instead of recomputed per `Graph.along` copy.
- **Downside:** S5's exact simplex may lose to HiGHS on the largest LPs.
- **Downside:** the claim layer in S1 may resist the speedup that the bare sweep shows.

**Build cost.** Today's core is 258 modules and about 26.7k lines. A from-scratch build here took 4m38s, including the runtime; an incremental one takes about 2.5 min. Most of that is `build_core.py` compiling each module's C serially, so parallelising that loop is a cheap first fix. Each stage adds an estimated 5–15% to compile time.

**Target.** Even at r = 40 the derivation tests fall only from about 25k to about 4k worker-s, leaving the suite near 40k. The 12.6k target needs the non-derivation 36k cut too, which this migration does not reach. Most of the derivation gain arrives at S4–S5: before S4, structural facts and drivers cap the speedup at about 3x.

**Risks:**
1. **Golden byte-identity.** Lean must reproduce Python's incidental orders: normal-form tie-breaks, dict iteration in sweeps, first-found witnesses, refusal texts. Each port needs a differential run while it is written.
2. **Implicit state.** Swept and free axes (`NotUniform` reads), budgets (`MAX_MONOMIALS`, search steps), hooks (`_MAX_HOOK`, attribution) and regime and claim logs must become explicit inputs and outputs. The tracer axes can stay as sparse monomial entries.
3. **Facts that need evaluation.** Some vocabulary and facts read evaluation results, for example measured moment facts that swap rule sets. They cannot simply be passed in per graph before S4.
4. **Substitution lemma.** The full-language lemma (S3) is the open proof. Until it lands, rows outside `Replay.lean`'s fragment are uncertified.
5. **Net-negative.** S1–S3 add more than they delete (ledger above). The `defn/` deletion at S4 is unmeasured, and it decides how early the balance turns.
6. **Windows.** The cross-build (Wine) grows with the core. Nothing is expected to break, but it needs checking at each stage.

**Quick wins, independent of the migration:** parallel C compilation in `build_core.py`, and batching or caching the onset recurrence's `time.round` text calls (13% of kimi's reader time).
