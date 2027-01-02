# Scoping: the derivation hot path in the verified core (2027-01-02)

This note answers the owner decision to move `derive_for` into executable Lean (`formal/TensorEngine/Core`, compiled by
`tools/build_core.py`). It has four parts: map, design, a measured prototype, and an estimate. All measurements were
taken on one 4-vCPU cloud box, single-threaded, with the core built. Profiles come from py-spy at 100–200 Hz.
The prototype is on branch `claude/derivation-verified-core-y3u98w`, and is not for merge:
- `Core/SweepBench.lean` and `Core/AlgebraBench.lean`;
- the `rulecheck`, `sweep-bench` and `algebra-bench` verbs in `Core/Api.lean`;
- `experiments/core_derive_scope/`: `run_case.py` and `analyze.py` (the profiles), `bench_sweep.py` and `bench_algebra.py` (§3).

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
  exchange.certify (exchange.py:49): one derive_uncertified per order of each exchange
```

The core is called only for leaf questions, one text request each, with the reply `lru_cache`d in Python:
- defn facts (`scalar.*`, `reads.*`, `slots`, `chart*`, `init.moment`, …);
- onset (`time.round`, `time.class`, `box.corner`);
- calculus (`structure`, `rank`, `time.*`);
- `measurable` (`product`, `moments`);
- `sign-log`.

Three things are Python only:
- The envelope order and normal form (`exponents._violation`, `_positive_ray`, `_normal_form`), although `Core/Scale.lean` already decides `le` / `violation` with proofs.
- The LP certificate check (`lp.verify`), although `Core/Lp.lean` holds a proved LP certificate checker.
- The rule interpreter (`rulelang/semantics.py`), although `Rules/Lang.lean` evaluates the same generated rule ASTs (`Rules/Gen.lean`, all 46 primitives).

These three are Python twins of logic the core already holds. The certificate checker (`cert`) is never called inside `derive_for`; only tools call it.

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
| rule interpreter (`rulelang/semantics.py`) | 45.9 | 33.8 | 27.9 |
| `rule_memo` (wraps every rule call) | 59.6 | 66.8 | 57.7 |
| defn facts | 15.5 | 13.8 | 13.7 |
| core calls (`core.request`) | 2.2 | 1.7 | 5.9 |
| envelope normal form + order | 1.2 | 1.8 | 3.2 |

Inside kimi's two drivers:
- **`_couplings`:** 93% goes to its per-ray `solve(w)`. Of that, 72% is evaluation, 12% LP and 4% `Graph.along` copies.
- **`_sampled_readers`:** 75% goes to `onset.orders`, reached through `eps_readings`, and 22% to evaluation. Text core calls (`time.round`) take 13%.

Self time by module, in % of `derive_for` (small / HF / kimi):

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
| LP (HiGHS, lp, desiderata) | 1 | 2 | 6 |

There is no single hot loop. The cost is interpretive: the rule interpreter, monomial algebra and claim bookkeeping, re-run by the drivers (couplings rays × evaluation, reader corners × onset).

## 2. Design

**Data model (Lean, in `Core/`):**
- Axes are interned per derivation as ids in name order; the names stay in Python.
- A `Mono` is one flat `Array Int` of `(axis, num, den)` triples, reduced, merged linearly. A dense vector per axis is wrong here: a derivation's monomials are sparse over ~34 axes, because the engine mints tracer axes (`zz_claim*`, `?upper*`, `zz_x0`). The prototype measured dense at 7x slower than the flat sparse form.
- A `Scale` is a max of mins, `Array (Array Mono)`. The normal form ports `exponents._normal_form` with its exact tie-breaks, so the golden stays byte-identical.
- `Affine` is a constant `Scale` plus a sorted `Array (VarId × Rat)`.
- The graph is an `Array` of `Rules.OpInfo` with interned tensor ids. The rule vocabulary (`rulelang/vocabulary.py`) is resolved once per graph in Python.
- Rules keep the generated `Rules.Expr` ASTs. `Lang.eval` is generalised over a value class with two instances: concrete `Scale` (today's `_EvalContext`) and symbolic `Affine` (`_LPContext`).
- Effects are returned as data, not read from ContextVars: requires, regimes, claim and attainment reads, and branches. Memoisation becomes plain function calls, with a memo only where recomputation costs more than the lookup. `rule_memo.py`'s replay of side effects disappears.

**Boundary:** a graph handle, one per derivation (`te_core_graph(bytes) → lean_object*`, the encoding binary with interned ids). Calls on it are coarse: first one evaluation per call, then one pass, then one `derive`. Two measurements rule out anything finer:
- a minimal text round trip costs 4–5 µs;
- parsing text costs about 100 ns per byte, which was 90% of the prototype's Lean call.

A Python monomial operation costs 0.4 µs when cached, so a call per operation loses. Python keeps tracing, torch, `parameterize` and reporting; it decodes replies to `Mono` / `Envelope` only for output.

**Stages.** Each stage lands alone, keeps the derivation golden byte-identical, and deletes the Python it replaces in the same change, along with tests the proofs make redundant:

| stage | moves into Lean | deletes (Python) | soundness statement |
|---|---|---|---|
| S0 algebra + boundary | handle API and binary codec; `SMono` / `Scale` ops; normal form, `_violation`, `_summands`, `mono_min`, called once per distinct input (cached) | the ~450-line order / normal-form twin in `exponents.py`; `core.py`'s scale text codec | refinement `toExp (op a b) = Exp.op (toExp a) (toExp b)`; `sval (normal s) = sval s` on every ray; the existing `Scale.le_true/false` and `violation_none/some` |
| S1 concrete evaluation | `_evaluated` in one call: shares fixed point, copy rounds, `_propagate`, `_backward`, the least fixed point, attainment readings, boxes and falls | `_EvalContext` and the evaluation sweeps (~3k lines of `solve.py`), `fixpoint.py`, the evaluation half of `rule_memo.py`, `test_rulecheck_differential*` (the Lean model becomes the engine) | rule semantics by construction (the claims are proved about these definitions); the sweep is monotone, and `conv` implies a fixed point (the least one for the solve) |
| S2 onset | `onset.orders` on S1's kernel, `time.round` in-core | the recurrence in `onset.py` | existing `round_roundTrip` and `sval_stepOrder`, plus the recurrence's spec |
| S3 symbolic rows | `_LPContext`, `_build_rows`, `Affine`; exact dual and verify on `Core/Lp.lean` | `rulelang/semantics.py` and `vocabulary.py` (the last Python interpreter), `lp.verify` / `exact_dual` | substitution commutes with `eval` over the full language (`Proofs/Core/Replay.lean` covers a fragment today). Until then each row is certificate-checked, because the checker and the builder are now one implementation |
| S4 drivers + LP | couplings rays, reader corners, settle and order loops; a lexicographic exact simplex, untrusted, whose certificates `Lp.check` accepts | `_couplings`, `_sampled_readers` and the solve loops in `solve.py`; HiGHS as a dependency | `lp_certificate_identity_holds`, `certified_maximal` / `_unique` (both exist); termination by fuel |
| S5 rest | claim bookkeeping and the defn facts the rules read, giving one call per `derive_for` | `claims/core.py`'s evaluation path, `provenance` memo scopes | as above |

## 3. Prototype, measured

**Sweep.** `solve._propagate` iterated to its streams' fixed point. The Lean side is the existing model (`Rules/Sweep.lean` plus `Lang.eval` over `List (String × Rat)`), reached through the real core library. Setup:
- The outputs are asserted equal to solve's own run, as the rulecheck differential harness records it.
- Python replays the same recorded `_propagate` calls, with structural scopes warm as in a derive.
- "Cold" means a fresh `rule_memo`; "warm" means every memo lookup hits.

| graph | ops / sweeps | Python cold | Python warm | Lean call (text parse + eval) | Lean eval |
|---|---|---|---|---|---|
| mlp2_relu | 8 / 1 | 14.9 ms | 1.5 ms | 1.7 ms | 0.18 ms |
| transformer | 33 / 1 | 88 ms | 15 ms | 9.4 ms | 1.1 ms |
| deep | 21 / 2 | 73 ms | 12.6 ms | 6.0 ms | 1.4 ms |
| HF Llama | 44 / 2 | 91 ms | 19 ms | 17.8 ms | 1.8 ms |

- Lean evaluation is 50–82x faster than cold Python and 8–14x faster than warm.
- The model leaves out `_delta_readings`, the attainment readings, which take 26% of Python's `_propagate`. Like for like, the speedup is therefore about 35–60x cold.
- The text protocol costs 5–10x the evaluation itself.

**Algebra.** The `_combine` and `_powers_le` calls recorded from a real derive: 148k calls on small, 199k on HF, 34 axes. Every Lean result is checked equal to Python's.

| per op | small | HF |
|---|---|---|
| Python raw (`_combine.__wrapped__`) | 2578 ns | 3559 ns |
| Python as shipped (lru hits) | 438 ns | 470 ns |
| Lean `Exp` (`List (String × Rat)`, the rules model) | 427 ns | 405 ns |
| Lean dense `Array Int` per axis | 1322 ns | 1067 ns |
| Lean flat sparse triples (`SMono`) | 152 ns | 146 ns |
| one core call per op (text) | 7533 ns | 7064 ns |

**What fast Lean has to look like:**
- Flat scalar arrays, interned ids and enums: no `String` keys, no per-entry objects, no `eraseDups` plus insertion sort per op. The last one is what `Rules/Exp.lean`'s `build` does today.
- Linear merges, and `Array` updates under unique ownership, so they happen in place.
- No `List.mapM` over large inputs: the prototype overflowed the stack at 200k items.
- No persistent maps in inner loops; index arrays by tensor id.
- `Except` / `StateT` per rule only where a rule can fail.
- `SMono` still has headroom: the benchmark dispatches on an op string, and small `Int`s are boxed.

## 4. Estimate

Projection method:
- Amdahl over the ported shares from §1, at a ported-part speedup of r = 10 (the warm floor) to r = 40 (cold, with the flat representation).
- Suite worker-seconds = 35,910 + 24,954 × (0.15 + 0.85 / s). Derivation tests are 41% of 60,864; I assume 85% of their time is `derive_for`, the rest tracing and `parameterize`; s is the `derive_for` speedup.
- The Lean figures are new code per stage, judged from the prototype and the existing modules.

| after | derive speedup small / HF / kimi | suite worker-s | Lean, new | proof effort, risk |
|---|---|---|---|---|
| S0 | ~1.0x (the normal form is 1–3%) | 60.9k | ~1.5k lines | low: refinement lemmas and normal-form value preservation |
| S1 | 1.3 / 1.6–1.7 / 1.8–1.9 | ~51.8k (−1.1k of rulecheck tests) | ~3k | medium: `Envelope`-valued `eval`, fixed-point theorems, attainment spec |
| S2 | 1.6–1.7 / 2.0–2.2 / 3.3–4.1 | ~47.2k | ~1k | medium |
| S3 | 2.5–2.9 / 2.9–3.4 / 3.3–4.1 | ~45.9k | ~2k | high: substitution lemma for the full language (certified per row until then) |
| S4 | 3.1–3.7 / 4.3–5.8 / 6.1–10.7 | ~42.9k | ~2.5k | medium: certifying simplex, checker already proved |
| S5 | ~8–22 | ~41.2k | ~2k | medium |

Two further effects are not modelled. One works for the migration: pure functions let evaluations be shared across rays and corners, and `Graph.along` copies go away. One works against it: S4's exact simplex may be slower than HiGHS on the largest LPs.

**Build cost.** Today's core is 258 modules and about 26.7k lines. A from-scratch build here took 4m38s, including the runtime; an incremental one takes about 2.5 min. Most of that is `build_core.py` compiling each module's C serially, so parallelising that loop is a cheap first fix. Each stage adds an estimated 5–15% to compile time.

**Target.** The migration takes derivation tests from about 25k to about 5k worker-s. The 12.6k target also needs the other 59% of the suite, about 36k, to shrink. That is outside this scope. Each stage's deletions of tests made redundant by proofs (rulecheck differential at S1, conformance rule checks as claims are credited) chip at it.

**Risks:**
1. **Golden byte-identity.** Lean must reproduce Python's incidental orders: normal-form tie-breaks, dict iteration in sweeps, first-found witnesses, refusal texts. Each port needs a differential run while it is written, not after.
2. **Implicit state.** Swept and free axes (`NotUniform` reads), budgets (`MAX_MONOMIALS`, search steps), hooks (`_MAX_HOOK`, attribution) and regime and claim logs are all ContextVar state today and must become explicit inputs and outputs. Tracer axes could stay as sparse monomial entries, which are cheap, or become explicit provenance, which is cleaner but changes logic.
3. **No-core fallback.** With derivation in the core, "without the core, a conservative path" becomes "without the core, no derivation (refused)". That needs an owner decision and a CLAUDE.md change.
4. **Graph-dependent vocabulary.** Some vocabulary calls Python analyses (defn facts, `param_geometry`, measured moment facts that swap rule sets). These must be precomputed into `OpInfo` or ported, and some of them read evaluation results.
5. **Substitution lemma.** The full-language lemma (S3) is the one open proof. Until it lands, S3's soundness rests on the certificate checker.
6. **Windows.** The cross-build (Wine) grows with the core. Nothing is expected to break, but it needs checking at each stage.

**Quick wins, independent of the migration:** parallel C compilation in `build_core.py`, and batching or caching the onset recurrence's `time.round` text calls (13% of kimi's reader time).
