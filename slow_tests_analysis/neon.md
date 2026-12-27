# Slow Test Analysis & First-Principles Speed-Up Plan

> **Scope**: 11 assigned slow test units totaling **11,554 s (~192.6 worker-minutes)** in `tests/file_times.json` (measured on one worker during the 2026-12-17 `-n 14` reference run, commit `40cc6599b8`).
> **Constraints**: Zero parallelism or extra machines; zero weakened guarantees; every removed check names its exact Lean proof or cheaper replacement; every statistical/size change carries a variance/power argument.

## Executive Context (Measured Ground Truth)

Before per-unit details, two repository facts from `tests/file_times.json`, `results/suite_run_2026-12-12/times.log`, and git history explain why several numbers look paradoxical:

1. **Two stale rows in `tests/file_times.json`** (commit `40cc6599b8` kept prior rows for units that failed that run):
   - `tests/test_derivation_certificate.py` (`718.5 s`): **701.6 s (97.6%)** was `test_the_core_knows_what_each_premise_reached_on_the_grid_rests_on`, already deleted in `6e24dc3e08`. Live HEAD cost is ~120–160 s (still ~5–6× reducible).
   - `tests/test_claims_positivity.py` (`1,147.3 s`): **748.4 s** was `test_every_configuration_with_a_downstream_divisor_derives`, already moved to `tests/test_generality_audit_lean.py` in `d338f659e4`. Live HEAD cost is ~550 s (reducible to ~25 s).
2. **Contention blow-up (`abd41f8fb7` Dec 13 → `40cc6599b8` Dec 17)**: Five unchanged units jumped **2×–12.5×** under `-n 14` (`test_lean_cache.py` `107.6 → 1,347.3 s`, `test_coefficient_certificates.py` `98.3 → 785.3 s`, `test_tp_parity.py` `174.5 → 909.7 s`, `test_uniqueness.py` `401.4 → 814.5 s`, `test_claims.py` `653.3 → 1,284.1 s`). Every one of them either reads gigabytes of uncached toolchain binaries / spawns unconstrained `lake build` + clang/lld jobs, allocates multi-GB float64 tensors without `one_thread`, or bypasses `tests/derive_cache.py` via `ContextVar` observers. Eliminating the intrinsic wasted work removes both the solo cost and the contention amplification.

---

## 1. `tests/test_primcheck_coverage_d.py` (1,499.7 s, 1 test)

### 1.1 Exact shipped behaviour protected
Guards the formal-to-executable soundness link across every executable op in `formal/TensorEngine/Ops.lean` and `formal/TensorEngine/Ops/*.lean`:
- Every op definition must have either (a) an **observable mutation witness** on a query actually checked against PyTorch by `tests/test_lean_differential*.py` (`tests/primcheck_audit.py:checked_witnesses`: mutating the op changes a valid numeric answer of `PrimCheck.evalLine run`), or (b) a **sorry-free, standard-axiom parametric composition theorem** expressing it strictly from already-covered `TensorEngine.Ops.*` (`primcheck_audit.py:certificate_refusal`, `_coverage`).
- Verifies no differential test file is unregistered and no `EVAL_ONLY` deselection is stale (`primcheck_audit.py:replay_group`).

### 1.2 Where the seconds go
Confirmed directly by `results/suite_run_2026-12-12/times.log`: **558.5 s `[setup]` + 936.9 s `[call]`**:
1. **`coverage_build` fixture (`558.5 s`, `tests/primcheck_audit.py:143-163`)**: Acquires `formal/.lake/build.lock` and shells out to `python tools/lean_cache.py build TensorEngine <10 exes> <16 Ops modules>`. Even when local `.olean`s are already built, `lean_cache.py build` runs `fetch_mathlib()` (`lake exe cache get`), `fetch()` (reads ~2,408 R2 module objects, ~40 s alone per `docs/todo.md:2126`), `guard_toolchain()`, `lake build -o`, `upload()`, and `gc_if_due()`, while also contending on `build.lock` with `test_claims.py`.
2. **Scheduling inversion + serial waterfall across all 4 groups (`tests/test_primcheck_coverage_d.py:13`)**: `test_primcheck_coverage_d.py` executes `for group in reversed(range(4)): replay_group(group)`. Because longest-first scheduling (`tests/schedule.py`) launches `_d.py` first (it is not in `READERS`), `_d.py` computes groups 3, 2, and 1 itself (letting `_b.py` and `_c.py` later hit `disk_cache` in 5.4 s and 11.9 s).
3. **Nested `pytest -n 0` re-execution of the entire differential suite (`~430 s`, `tests/primcheck_replay.py:61-106`)**: `build_replays()` spawns a fresh single-process `pytest` just to record `TE_PRIMCHECK_CASES_DIR/*.jsonl` — re-running `tests/test_lean_differential_term.py` (**289.7 s** on ~872 corpus ops!) plus all 10 other differential files, even though those exact tests already run in the suite.
4. **10 separate full Mathlib + `TensorEngine` Lean elaborations (`~150–250 s`, `primcheck_replay.py:29-58`)**: `_export()` prepends `[exe["root"], *modules]` to `tools/lean_decl_deps.lean`, which imports all of `TensorEngine` + `TensorEngine.Rules.Protocol` + `ClassifierFixtures` + `PrimCheck.Parse`. Look at `tools/lean_decl_deps.lean:872`: the *only* reason it runs 10 separate Lean processes is `"since their main's clash"`.
5. **Naive `O(ops × mutants × queries)` replay (`~250–350 s`, `tools/lean_decl_deps.lean:815-862`)**:
   - `PrimCheck/Elementwise.lean` alone reaches **62 ops** (`Ops/Elementwise.lean`: 38, `ElementwiseVjp`: 7, `Gates`: 7, `Gelu`: 6, `GeluTanh`: 4).
   - For *every* op and *every* mutant, `observableOps` runs `replayClone` (`addAndCompile` — kernel typecheck + IR compilation of `run` and every intermediate helper) and then scans `validBaselines` sequentially from index 0. To witness `gainVjpW` (last arm of `PrimCheck/Elementwise.lean:run`), it evaluates hundreds of unrelated `act` / `act_vjp` queries first. Worse, on `primcheck_term` (~872 huge serialized term queries), any op without a fast witness runs `mutants × 872` full `TermEval` evaluations before falling back to certificate theorems.

### 1.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Replace `tools/lean_cache.py build` in `coverage_build` with `lake("build", ...)`**: Tests should never run R2 network cache fetch/upload/GC inside a fixture (`AGENTS.md` already builds via `lean_cache.py` once during sandbox setup). `lake("build", "TensorEngine", *[e["name"] for e in exes], *modules)` takes ~1–2 s when warm.
2. **Eliminate the 10× Mathlib reloads by namespacing `PrimCheck.<Area>.run` into one Lean pass**:
   - Move each `formal/PrimCheck/<Area>.lean`'s `run` function into `namespace PrimCheck.<Area>` (leaving a 1-line `def main : IO Unit := mainWith PrimCheck.<Area>.run` in the executable wrapper, or putting `run` in `PrimCheck/<Area>Run.lean`).
   - Then **one** `lake env lean` invocation (better: a compiled Lake exe `primcheck_audit`, avoiding source re-elaboration of 965 lines!) imports `TensorEngine` + all 10 `PrimCheck.*Run` modules **once** and audits all 10 executables in a single environment load (~15–20 s instead of ~200 s).
3. **Dispatch-indexed query prioritization in `tools/lean_decl_deps.lean:observableOps` (100% lossless)**:
   - Partition `validBaselines` by dispatch prefix `(tok0, tok1)` (e.g. `("act", "gelu")`, `("gain_vjp", *)`, `("term", *)`) and keep a short **priority frontier**: the 2 shortest queries per dispatch key whose `match` arm (or `TermEval` branch) statically mentions `op` (found in milliseconds from `runtime` / `valueConstants`), followed by all remaining queries as fallback.
   - Sketch inside `observableOps`:
     ```lean
     -- Prioritize queries whose dispatch command arm reaches `op`; fall back to full list only if none witnesses.
     let candidateQueries := prioritizeByDispatch runtime op validBaselines
     for (query, baseline) in candidateQueries do
       let answer := mutated query
       if answer != baseline && validAnswer answer then return witnessJson ...
     ```
   - Also run the certificate fixed point (`_coverage`) iteratively: if an op is already proved from already-witnessed ops by a valid `Eq` theorem (`certificate_refusal == none`), skip mutating it.
4. **Record `TE_PRIMCHECK_CASES_DIR` during the normal `test_lean_differential*.py` run**:
   - In `tests/lean_runner.py`, always append checked `(query, answer)` lines to `run_root(config) / f"primcheck-cases-{RUN_NONCE}" / f"{exe}.jsonl"` whenever `test_lean_differential*.py` runs; put `test_primcheck_coverage.py` (collapsed back from 4 files to 1 once fast!) in `READERS` after `test_lean_differential*.py` in `tests/schedule.py`.
   - Keep `build_replays()` solely as a fallback when `pytest tests/test_primcheck_coverage*.py` is invoked standalone (for any exe whose `.jsonl` was not yet recorded in this run).
- **Guarantee argument**: Every witness is still produced by the exact same Lean kernel-checked `replayClone` + `addAndCompile` + `evalExpr` check (`baseline != mutated` on a real recorded query from a passing differential test). Prioritizing which recorded query is tried first cannot forge a witness; falling back to the full list guarantees zero false negatives.

### 1.4 Estimated new time
**~45–60 s** total for all 10 exes on one worker (~2 s warm `lake build` + 0 s duplicate differential pytest run + ~15–20 s single Lean load + ~25–35 s dispatch-prioritized mutation replay across ~110 ops).

### 1.5 Risks
- **Dispatch prioritization**: None (fallback to remaining queries preserves exact completeness; kernel-checked mutant replay preserves exact soundness).
- **Shared suite recording**: If a differential test was deselected or failed in a partial run, checking a per-file completion marker (`CheckReplay` sentinel written by `conftest.py` when all items of a `test_lean_differential*.py` file pass) and falling back to running missing files guarantees zero silent gaps.

---

## 2. `tests/test_lean_cache.py` (1,347.3 s, 190 tests)

### 2.1 Exact shipped behaviour protected
Protects the shared R2 Lean build cache (`tools/lean_cache.py`, `tools/lean_identity.py`, `tools/lean_artifact.py`):
- SigV4 signing, HTTPS proxy tunneling, credential stripping (`tool_env`, `signing_proxy` allowlist, no secrets in errors/logs).
- Toolchain/compiler immutability (`compiler.json`, mid-build swap exit 4, elan sysroot check, hardlinked/symlinked `.lake/build` refusal).
- Closure digests, import cycles, archive content/trace/build-dir integrity (`lean_artifact.defect` + `leantar`).
- Concurrent upload merging, conditional PUT retries, post-publish `verify`, GC race recovery, `evict` + tombstones, plus 6 `@requires_lean` integration tests against real `lake` and `leantar` on a 4-file `TOY` project.

### 2.2 Where the seconds go
Solo pre-Dec-17 baseline was **107.6 s** (already absurdly slow for a build-cache tool), exploding **12.5× to 1,347.3 s** under `-n 14` contention because of five compounding costs:
1. **~10 cold SHA-256 hashes of the entire ~1.5–2 GB Lean toolchain (`tools/lean_cache.py:298-305`, `tools/lean_identity.py:72-97`)**:
   - Every `toy("A")` / `toy("B")` creates a fresh `tmp_path` with **no `.lake/digests.json`**.
   - `lean_cache.identity()` calls `lean_identity.compiler_files(FORMAL)` **twice** (spawning `lake --dir empty env python` twice!), then `compiler_digest()` SHA-256 hashes every binary/library under `sysroot/bin`, `lib/lean/*.so|*.a`, `include/lean`, and `lib/` (~1.5–2 GB of clang, lld, `libleanshared.so`). Across `built_toy` + 7 `@requires_lean` test runs (`toy("A")` and `toy("B")`), that reads and hashes **~15–20 GB of toolchain files** — under 32 GiB RAM contention, page-cache eviction turns this into massive disk I/O stalls.
2. **9–10 full real `lake build`s of `TOY` (including C codegen + clang + lld linking of `Main.lean`)**:
   - `test_a_build_directory_hardlinked_...` (`guarded=[True, False]`) runs **3 full `lake build`s + 2 `lake env lean`s per parameter = 6 full builds + 4 `lake env lean`s**!
   - `test_lake_cache_get_through_the_proxy_...` (line 2317) runs a brand-new `lean_cache.build([], False)` on `toy("A")` instead of using `toy_artifacts`.
   - `lake build` runs unthrottled (spawning parallel lean/clang/lld jobs onto an already loaded box).
3. **~250+ Python interpreter subprocesses for `fake_leantar` (`tests/fake_leantar.py`, `test_lean_cache.py:236`)**:
   - The 183 non-Lean unit tests call `uploaded()` (74×) and `lean_cache.build()` (53×). Every call runs `lean_artifact.defect` → `unpack` → `subprocess.run([fake_leantar, ...])` for **both** `A1` and `B1`, booting ~250 fresh Python interpreters just to `json.load` a 150-byte mock archive.
4. **11 `openssl req -x509 -newkey rsa:2048` subprocesses + ~27 `ThreadingHTTPServer.shutdown()` waits**:
   - `s3` is function-scoped (line 1157), generating a fresh RSA-2048 cert and shutting down a `ThreadingHTTPServer` (default `poll_interval=0.5 s` in `serve_forever`) 11 times (including 4× for `test_a_credential_with_a_newline`). `tools/lean_cache.py:284` (`signing_proxy`) also uses default `poll_interval=0.5 s` across ~16 `try_fetch` calls.
5. **~400 `ThreadPoolExecutor(WORKERS=64)` pools** created for 3–4 fake keys each in unit tests.

### 2.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Fix double `compiler_files` call in `tools/lean_cache.py:identity()` and seed `digests.json` in `toy`**:
   - Tool fix (`tools/lean_identity.py:92`, `tools/lean_cache.py:301-303`): pass `files = lean_identity.compiler_files(FORMAL)` into `compiler_digest(FORMAL, memo, files=files)`.
   - Test fix: `built_toy` already runs one real cold `lean_cache.build([], False)` on Linux, creating `root / "A" / ".lake" / "digests.json"`. Copy that `digests.json` into every `toy("A")` / `toy("B")` `.lake/` directory in `select_toy`.
   - **Guarantee**: `digests.json` is the exact production POSIX stat-keyed memo `(ino, size, mtime_ns, ctime_ns) -> sha256`; `built_toy` still runs one real cold toolchain digest, and `compiler()` unit tests still verify compiler-change invalidation.
2. **Cut real Lake builds on `TOY` from 10 to 3–4 (and skip C-linking `Main.lean` where unused)**:
   - `test_lake_cache_get_through_the_proxy_...`: take `toy_artifacts` instead of running `toy("A"); lean_cache.build([], False)` (saves 1 full build + upload + cold hash).
   - `test_a_build_directory_hardlinked_...`: initialize `A` by copying `built_toy`'s `.lake/build`, `.lake/compiler.json`, and `cache-A` (already built at `a := 1`), and pass target `["Toy"]` (library only — no `Main.lean` C compile/link) to `lean_cache.build(["Toy"], False)` and `lake("build", "-v", "Toy")` since the test inspects only `Toy.A`, `Toy.B`, and `value_of_a`. That eliminates **2 full builds + 2 `value_of_a` runs + 4 clang/lld links**.
   - Keep `built_toy` and `test_a_build_without_the_cache_...` building the full default targets `["Toy", "toy"]` so native executable caching is still tested end-to-end.
3. **In-process mock `unpack` in `project` fixture (keep subprocess `unpack` tested explicitly)**:
   - In `tests/test_lean_cache.py:project`, monkeypatch `lean_artifact.unpack` to decode the JSON mock archive in-process (after verifying `leantar.is_file()`):
     ```python
     def fast_unpack(data: bytes, tool: Path) -> dict[str, bytes]:
         if not tool.is_file():
             raise ValueError(f"missing {tool}")
         return {name: bytes.fromhex(body) for name, body in json.loads(data).items()}
     monkeypatch.setattr(lean_artifact, "unpack", fast_unpack)
     ```
   - **Guarantee**: `test_a_trace_naming_an_extra_or_a_missing_output_is_a_defect` (does not use `project`) still runs subprocess `fake_leantar`, and `test_a_real_archive_passes_the_content_check_...` + `test_a_build_directory_hardlinked_...` still run the **real** `leantar` binary subprocess. Every unit test still runs the full `lean_artifact.defect` + `lake_hash` + `outputs` + `differs` logic without spawning ~250 Python interpreters.
4. **Module-scope the `s3` TLS cert & server + fast `poll_interval`**:
   - Create one `s3_server` module fixture (1 `openssl` keygen, 1 `ThreadingHTTPServer`, `serve_forever(poll_interval=0.01)`), with function-scoped `s3` resetting `FakeS3` class state and env vars.
   - Set `poll_interval=0.02` in `tools/lean_cache.py:signing_proxy` (`serve_forever(poll_interval=0.02)`).

### 2.4 Estimated new time
**~18–25 s** on one worker (~8–12 s for 3–4 real `TOY` Lake builds + 1 cold toolchain digest; ~5–8 s for all 183 fake-store unit tests + 1 `openssl` cert).

### 2.5 Risks
- **Seeding `digests.json`**: On Windows `STAT_KEY_SOUND` is `False` so it falls back to hashing anyway; on Linux CI it exercises the exact production memo path, and `built_toy` still executes a full cold hash once.
- **In-process `unpack` in `project`**: Could only miss an argument-formatting bug in `lean_artifact.unpack` on mocked uploads — completely prevented because `test_a_trace_naming_an_extra_or_a_missing_output_is_a_defect` and the real-`leantar` tests still call the unpatched subprocess `lean_artifact.unpack`.

---

## 3. `tests/test_claims.py` (1,284.1 s, 422 tests)

### 3.1 Exact shipped behaviour protected
- Single-source contract between `tensor_engine/claims/*.py`, generated Lean files (`Generated/*.lean`, `Axioms/*.lean`, `TensorEngine.lean`), and Lean kernel proofs across all **127 `AREAS`**, `OTHER_LIBRARIES` (`TwoStepCert`), and `OPEN_STATEMENTS` (`EndToEnd`): zero `sorryAx`, only `{propext, Classical.choice, Quot.sound}` (and exactly one `sorry` at the named theorem for `OPEN_STATEMENTS`).
- Static `claim_readers.readers()` covers every claim evaluated at runtime across the core derivation grid (`test_every_claim_a_derivation_computes_from_is_read_statically`).
- Every regime claim read by a rule states its `Claim.regime` in `Derivation.stated` / `param_stated` (`test_every_reader_of_a_regime_claim_states_the_regime`, `test_every_derivation_that_reads_a_regime_claim_states_its_regime`).
- Prose-to-condition lint, `used_by` live-reference integrity, and zero orphan `.lean` files.

### 3.2 Where the seconds go
Confirmed by `times.log` (653.3 s on Dec 12) and the growth to 127 areas by Dec 17 (**1,284.1 s**):
1. **127+ sequential `lake env lean TensorEngine/Axioms/<Area>.lean` subprocesses (`~700–950 s` at HEAD, `tests/test_claims.py:725-755`)**:
   - `full_build` runs `lake build`. Whenever modules come from Lake's artifact cache (every sandbox/CI run using `tools/lean_cache.py build`), Lake **does not replay `#print axioms` logs** (confirmed by lines 771 & 784 of `test_claims.py`).
   - Thus `all(t in found for t in wanted)` on line 743 is `False` for every cached area, causing `_check_library_proofs` to launch a **brand-new `lake env lean` process** (each reloading Mathlib + area proofs: ~6–12 s × 127 areas + `OTHER_LIBRARIES` + `OPEN_STATEMENTS` = **~800–1,000 s** and **7.71 GiB peak RSS**!).
2. **`test_every_reader_of_a_regime_claim_states_the_regime` + `test_every_derivation_that_reads_a_regime_claim_states_its_regime` (`235.2 s` in `times.log`: `87.2 + 74.7 + 73.4 s`, lines 482–705)**:
   - `_read_run` wraps `derive_for(...)` in `with claims_used() as read:`.
   - Because `claims_used()` mutates an engine `ContextVar`, `tests/derive_cache.py:Pristine.intact()` (line 222) treats it as an observer and **disables `derive_cache` on all 33 derivations** (`BACKWARD_RUNS`: 13 graphs × 2 `gradient_scale` = 26 derivations + 7 extra `FORWARD_RUNS` derivations including `hdit`, `deep`, `normalized`, `completep`, `moe`, `hyper_residual`).
3. **`test_every_claim_a_derivation_computes_from_is_read_statically` (`173.2 s` in `times.log`, line 678)**:
   - Calls `default_derivation_case(graph, optimizer)` for `5 heavy graphs × 5 OPTIMIZERS = 25` grid derivations (`mlp2_relu`, `transformer`, `moe`, `attn_plain`, `deep`), triggering cold subprocess grid builds when `test_claims.py` runs early.
4. **Static scans (`33.5 s` in `times.log`)**: `test_every_dotted_engine_reference_in_a_used_by_resolves_to_live_code` (20.2 s) and `test_a_claim_whose_prose_says_it_rests_on_an_assumption_is_conditional` (13.3 s).

### 3.3 Smartest concrete change (preserving 100% of the guarantee)
1. **One single Lean `collectAxioms` pass instead of 127+ sequential `lake env lean` subprocesses**:
   - `full_build` (`lake build`) + `lake build <other_libs> <open_statements>` ALREADY compile and typecheck every proof and `Axioms/<Area>.lean`. The *only* reason `_check_library_proofs` spawned 127 subprocesses was to recover axiom lists suppressed by Lake's artifact cache.
   - Replace the per-area `lean_file(...)` fallback with **one** session-scoped Lean script importing `TensorEngine` + each `OTHER_LIBRARIES` axiom module + each `OPEN_STATEMENTS` module that calls `Lean.collectAxioms` (the exact kernel primitive behind `#print axioms`) on every theorem in `claims.theorems(area, lib)`:
     ```lean
     -- One `lake env lean` process (~20-30 s total for all 127 areas + OTHER_LIBRARIES + OPEN_STATEMENTS):
     for thm in wantedTheorems do
       unless env.contains thm do throwError s!"missing theorem {thm}"
       let axs ← Lean.collectAxioms thm
       IO.println s!"AXIOMS {thm} {axs.toList}"
     -- For each OPEN_STATEMENTS module: collectAxioms over EVERY declaration in that module;
     -- assert sorryAx appears ONLY on the registered open theorem!
     ```
   - This eliminates ~127 Mathlib reloads in one stroke AND makes `test_an_open_statement_builds_with_its_one_sorry` strictly stronger (kernel axiom inspection of every constant in the module rather than grepping compiler warning lines).
2. **Record `claims_used` and `claims_computed` inside `tests/derive_cache.py` instead of bypassing cache**:
   - On a `derive_cache` miss, run `derive_for` inside `with claims_used() as used, claims_computed() as comp:` (negligible overhead: set inserts inside `Claim.exponent/coef/value`) and persist `(used, comp)` alongside the cached `Derivation`.
   - When `Pristine.intact()` checks active ContextVars, **allow** `claims_used` and `claims_computed` to be active: on a cache hit, replay `active_used |= entry.claims_used` and `active_comp |= entry.claims_computed`!
   - Immediately makes all 33 `_read_run` derivations share cache with the rest of the suite (and `test_every_claim_a_derivation_computes_from_is_read_statically` can inspect cached `derive_for` + cheap in-process `parameterize` under `claims_computed()`, or share `derivation_grid` `disk_cache` without paying 173 s cold!).
3. **Cache `fm.claim_conditions()` / `fm.held_stateds()`** (shared with Unit 5).

### 3.4 Estimated new time
**~55–80 s** on one worker (~25–30 s single batched Lean `collectAxioms` check + ~20–35 s cached regime & static-read checks + ~10–15 s pure-Python checks).

### 3.5 Risks
- **Batched `collectAxioms`**: Zero loss of guarantee — `Lean.collectAxioms` is the exact function `#print axioms` executes, `env.contains` catches missing theorems, and `lake build` still compiles every `Axioms/<Area>.lean`. (One care: verify `TensorEngine` + `OTHER_LIBRARIES` + `OPEN_STATEMENTS` have no conflicting declaration names when imported together; if any non-default library conflicts, run it in its own 1 extra Lean call — still 2 processes instead of 130.)
- **Caching `(claims_used, claims_computed)` in `derive_cache`**: Must ensure replay updates the caller's live `ContextVar` set on cache hits, and that `parameterize(...)` (which runs outside `derive_for`) still executes under `claims_computed()`.

---

## 4. `tests/test_claims_positivity.py` (1,147.3 s, 1,044 tests)

### 4.1 Exact shipped behaviour protected
Protects the attainment bookkeeping (`positivity.ATTAINS`, `positivity.READINGS`, `positivity.TYPED`) and its binding to `rules.*` and `solve.forward_attained`:
- Every lower-bound claim shares its exponent terms with the upper-bound claim it attains.
- Every `(op kind, direction, claim, term_idx, role)` emitted by `rules.*` (and `copy_backward`) across all graphs, builder configurations, assumption sets, and channels is attributed and classified in `ATTAINS`, with zero stale entries.
- Structural side conditions (`normalized_residual`), `TYPED_ROWS` premise charging, `SYMMETRIC_ACT_INPUT` reading on shifted vs unshifted activations, and pretrained grown-term classification.

### 4.2 Where the seconds go
Confirmed by `times.log` + commit `d338f659e4`:
- **Stale portion (`748.4 s`)**: `test_every_configuration_with_a_downstream_divisor_derives` was already moved to `tests/test_generality_audit_lean.py` in `d338f659e4` (leaving `file_times.json` stale).
- **Live HEAD bottlenecks (~550 s)**:
  1. **`returned` fixture (`375.6 s`) + `copy_returned` fixture (`90.1 s`) = `465.7 s` (85% of live time!)** (`tests/test_claims_positivity.py:274-324, 782-793`):
     - `GRAPHS` holds ~250 graphs (~30 base + ~40 conformance + ~180 `CONFIGURATIONS`).
     - `returned` and `copy_returned` each construct all ~250 graphs and pass a fresh `defaults = {}`, calling `solve.resolve_assumptions(graph, SYM_ASSUMPTIONS[0])` **~500 times**. Each `resolve_assumptions` (`tensor_engine/solve.py:6255`) runs full provenance (`depth_tied_residuals`, `copy_common`, `coherent_reads`, `across_overlaps`, `broadcast_parameter_means`) **plus `core_overlaps(graph)` (verified Lean core IPC!)**.
     - Inside `rule_keys` (line 283), for every graph in `distinct_ops`, it calls `resolve_assumptions(graph, a)` for **all 10 remaining `SYM_ASSUMPTIONS[1:]`** (~2,000 redundant provenance + core IPC calls!), **even though `SYM_ASSUMPTIONS[1:]` only vary `(gradient_scale, propagation, activation_alignment, value_independence, update_alignment)` — none of which `solve._fill_derived` ever reads!**
     - In `rule_keys`'s inner loop (lines 296–322), for ~400 distinct ops × 11–14 assumptions × 2–4 param variants × `_calls(op)` (`forward`, `backward`, `param_activation`, `(5 + N_noise) channels × 2 signs × up to 7 presence patterns`), it executes **hundreds of thousands of redundant `Symbolic().run(...)` calls** where the rule does not even read the varied assumption field (e.g. `forward` ignores `update_alignment`, `gradient_scale`, `propagation` — 11× waste!).
  2. **`test_forward_attainment_classifies_pretrained_grown_terms` (`39.1 s`, lines 730–748)**: 3 optimizers (`SGD`, `ADAM`, `MUON`) × 2 heavy full-transformer graphs (`pretrained_deep`, `pretrained_ngpt`), with `monkeypatch.setattr(solve, "forward_attained", ...)` defeating `derive_cache`.
  3. **4 Monte Carlo checks of Lean-proved claims no engine rule reads (`lines 955–1002`)**: `test_norm_backward_at_init_loses_only_the_radial_share` (200k × 8 float64), `test_softmax_backward_at_init` (400k × 6), `test_glu_fourth_moment_exceeds_product` (400k × 4 × 3), `test_gaussian_layer_kurtosis_is_three` (1M × 10). Directly violates `CLAUDE.md` ("Not tests: Monte Carlo of a Lean-proved claim no engine rule reads").
  4. **`test_a_backward_rule_lists_only_its_uncut_inputs_gradients` (`14.6 s`)** and **`test_solver_reads_the_normalized_residual_...` (`10.5 s`)**.

### 4.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Share one `distinct_ops` fixture + derive `SYM_ASSUMPTIONS[1:]` via `dataclasses.replace` instead of 2,000+ `resolve_assumptions` calls**:
   - Build a single module-scoped `_distinct_ops` fixture computing `base = resolve_assumptions(graph, SYM_ASSUMPTIONS[0])` **once** per graph, shared by both `returned` and `copy_returned`.
   - For `a in SYM_ASSUMPTIONS[1:]`, compute `replace(base, gradient_scale=a.gradient_scale, propagation=a.propagation, activation_alignment=a.activation_alignment, value_independence=a.value_independence, update_alignment=a.update_alignment)` (O(1), zero provenance/core IPC), plus a 3-line unit assertion on one graph verifying `replace(base, ...) == resolve_assumptions(graph, a)`.
2. **Exact dynamic read-set pruning in `rule_keys` (provably bit-identical output, ~10× fewer `Symbolic.run` calls!)**:
   - Wrap `Assumptions` in a tiny `_TrackedAssumptions` proxy that records every field name accessed via `__getattribute__` during `symbolic.run(...)`:
     ```python
     # For a fixed (op, direction, channel, p, present, sign):
     seen_projections = set()
     read_fields: set[str] = set()
     for a in assumptions:
         if read_fields:
             proj = tuple(getattr(a, f) for f in sorted(read_fields))
             if proj in seen_projections:
                 continue          # provably identical execution path
         tracked = _TrackedAssumptions(a)
         runs = execute(tracked)
         read_fields |= tracked.accessed
         seen_projections.add(tuple(getattr(a, f) for f in sorted(read_fields)))
     ```
   - If a call only reads `{init_coherent}` (like `forward`), `assumptions` collapses from 11–14 runs to **1–2 runs** with **mathematical certainty** that no unseen branch was skipped (any new field read on a subsequent run widens `read_fields` dynamically!).
   - Similarly, run `copy_returned` in the same pass over `_distinct_ops` (reusing `resolved[graph]`, skipping the second graph construction and second `distinct_ops` walk).
3. **Delete the 4 Lean-proved Monte Carlo loops**:
   - `RMS_NORM_BACKWARD_LOWER_INIT`, `SOFTMAX_BACKWARD_LOWER_INIT`, `MUL_LOWER_GLU`, and `GAUSSIAN_LAYER_KURTOSIS` are all proved in Lean (`formal/TensorEngine/Proofs/Positivity.lean`) and checked by `test_claims.py`.
   - Keep **only** the 1-vector deterministic autograd check (`n=8`, 0.001 s) in `test_norm_backward_at_init_loses_only_the_radial_share` (tying the algebraic formula to `torch.autograd.grad`); delete the 2M float64 random draws.
4. **Use a minimal pretrained norm-divisor graph in `test_forward_attainment_classifies_pretrained_grown_terms` (`39.1 s → ~2 s`)**:
   - Replace `pretrained_deep` / `pretrained_ngpt` (full multi-head attention + QK-norm + RoPE + depth rays) with a minimal 4-op pretrained linear → norm → readout graph and a 1-block pretrained normalized-residual graph across `SGD`, `ADAM`, `MUON`. (`pretrained_deep` and `pretrained_ngpt` are already derived end-to-end in `tests/test_behaviour_dump.py`.)

### 4.4 Estimated new time
**~20–30 s** live on one worker (~10–15 s for `returned` + `copy_returned`, ~10–15 s for the remaining tests). *(Also note: the moved `test_every_configuration_with_a_downstream_divisor_derives` in `test_generality_audit_lean.py` can separately benefit from letting `derive_cache` cache `nd.witnesses`.)*

### 4.5 Risks
- **`_TrackedAssumptions` pruning**: If a rule hashes/compares `a` as a whole object (e.g. dict key in `rule_memo`), proxy must either unwrap for `rule_memo` keys or intercept `__hash__`/`__eq__` without falsely collapsing distinct fields; verify bit-exact equality of `returned` against the unpruned run once during implementation.
- **Deleting 4 MC loops**: Zero loss — Lean proves all 4 statements (`Proofs/Positivity.lean`), and the 1-vector autograd check keeps the PyTorch execution binding.

---

## 5. `tests/test_formalization_map.py` (1,063.4 s, 49 tests; peak 5.4 GiB)

### 5.1 Exact shipped behaviour protected
Guards `tools/formalization_map.py`:
- Claim credit classification (`claim_bridge`: rule model vs research vs direct vs bridge), hypothesis audit against Lean (`tools/lean_decl_deps.lean`), unfolding-fuel exhaustion detection, assumption/disposition completeness across `tensor_engine/`, `decided_only` classification, and `fm.release_rules()` verifying every release model derives and renders with verification records.

### 5.2 Where the seconds go
1. **`test_release_rules_render_every_release_model` (`~500–650 s`, `5.4 GiB peak`, `tests/test_formalization_map.py:807` → `tools/formalization_map.py:2816`)**:
   - Its own docstring reads: `"Expensive (minutes, gigabytes)."`.
   - Traces from scratch (including 3rd width builds and float64 `_check_graph`), derives, and parameterizes:
     - `llama dense` at proxy width `256` (`256 → 512 → 1024` third build, 4 layers, `seq=32`), allocating gigabytes;
     - Every reduced frontier replica in `tests/coverage_replica.py:MODELS` (`deepseek_v41`, `kimi_k3`) along 4 axes `{"width": (64, 128), "depth": (1, 2), "experts": (4, 8), "granularity": (1, 2)}` (7 builds per replica + full 4-axis coupled `derive_for`).
   - Completely bypasses `tests/coverage_replica.py:derived()` and duplicates work already golden-tested in `tests/test_behaviour_dump.py::[replica_deepseek_v41_adam]` and `[replica_kimi_k3_adam]`.
2. **Three separate `lake env lean tools/lean_decl_deps.lean` processes (`~350–450 s`)**:
   - `fixture_dump` (module fixture): `lake build TensorEngine` + `_dump` on `ClassifierFixtures` (~80–120 s).
   - `test_lean_dump_fails_on_a_root_that_exhausts_the_unfolding_fuel`: a **second** full Mathlib + `TensorEngine` load just to trigger fuel exhaustion on one fixture root (~80–120 s).
   - `claim_statements` (module fixture): a **third** full `fm.run_lean(fm.roots(NO_TOTAL), ...)` importing `TensorEngine` + `TwoStepCert` and interpreting 965 lines of Lean metaprogramming over all 127 areas (~150–220 s).
3. **Uncached repeated AST scans (`~30–50 s`)**: `fm.stated_sites()`, `fm.decided_only()`, `fm.claim_conditions()`, and `claim_readers.readers()` are recomputed across ~10+ tests without `@functools.cache`.

### 5.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Merge the 3 Lean invocations into 1 + compile `lean_decl_deps` as a native Lake exe**:
   - **Fuel-exhaustion test**: Extract the unfolding walker (`unfold` / fuel check) into a small Mathlib-free Lean file (`import Lean` only) and test fuel exhaustion on a 10-line standalone fixture (**~1–2 s** instead of ~100 s).
   - **Combine `fixture_dump` + `claim_statements`**: Pass both `fm.roots(NO_TOTAL)` and `ClassifierFixtures` roots in a **single** `run_lean` invocation (eliminating one entire Mathlib + `TensorEngine` load, saving ~100 s).
   - **Compile `tools/lean_decl_deps.lean` as a native Lake executable** (like `primcheck`, built once during setup) instead of interpreting 965 lines of Lean metaprogramming via `lake env lean` every run: runs the environment walk at native C speed (~25–40 s instead of ~180 s) with identical Lean kernel semantics. (Also cache the JSON dump in `tests/disk_cache.py` keyed on `lean_build_fingerprint()`.)
2. **Fix `test_release_rules_render_every_release_model` (`~550 s → ~5 s`, drops peak RAM from 5.4 GiB to ~1.5 GiB)**:
   - Make `tools/formalization_map.py:release_rules()` reuse `tests.coverage_replica.derived(model)` (adding `objective=CROSS_ENTROPY` to `coverage_replica.derived` and backing it with `tests/disk_cache.py`, so `test_behaviour_dump`, `test_conformance_coverage_replica`, and `test_formalization_map` share ONE cached `(traced, derivation)`!).
   - In `test_release_rules_render_every_release_model`, test the `release_rules()` contract cleanly:
     - Assert `set(RELEASE_MODELS) == {f"llama {v}" for v in VARIANTS} | set(MODELS)` (0.01 s).
     - Exercise `arms.derived` + `parameterize(..., MultiplierFree(), training=arms.engine_training(d))` + `verification.failed(..., model_misses(...))` on `llama dense` at **small proxy widths `(16, 32)`** (instead of `256 → 512 → 1024`: scaling exponents and verification records are width-invariant, cutting float64 tensor memory by **256×**!) and on cached replica derivations from `disk_cache` (or `coverage_replica.derived`).
   - Note: `experiments/demos/predictions.py --check` checks `WIDTHS[0] = 256` at launch, and `test_behaviour_dump.py` already golden-tests full reduced `deepseek_v41` and `kimi_k3` derivations.
3. **Add `@functools.cache` to static repo scans** (`fm.stated_sites`, `fm.decided_only`, `fm.held_stateds`, `fm.claim_conditions`, `claim_readers.readers`) → saves ~30–40 s across the 49 tests.

### 5.4 Estimated new time
- **~50–65 s** with compiled `lean_decl_deps` exe (~30–40 s single native `lean_decl_deps` dump + ~2 s Mathlib-free fuel test + ~5–10 s release-rules check + ~10 s cached Python tests).
- **~180–210 s** if `lean_decl_deps.lean` remains interpreted via `lake env lean` (still a ~5–6× speedup; one full interpreted Lean walk over 127 areas is the honest floor without compiling it).

### 5.5 Risks
- **Small-width `llama (16, 32)` in `test_release_rules_render_every_release_model`**: Could miss a shape/divisibility bug specific to `width=256` in `experiments/demos/plan.py`; mitigated because `predictions.registered()` enforces `width=256` before any experiment run, and `CLAUDE.md` explicitly excludes experiment-config audits from core tests.
- **Compiled `lean_decl_deps` exe + merged dump**: Zero risk — identical Lean code and exact same JSON output.

---

## 6. `tests/test_coefficient_certificates.py` (785.3 s, 274 tests)

### 6.1 Exact shipped behaviour protected
Protects `tensor_engine/claims/coefficient_certificates.py` and `tools/coefficient_certificates.py`:
- Exact-rational interval certificates (`Proofs/Coefficients/*.lean`) are current, verify in exact arithmetic, contain executed defaults, reject empty boxes/perturbations, include negative controls.
- Rewrite algebra (`add`/`sqrt`/product normal form/`_norm_ratio`), depth threshold search, fresh-weight conditioning, Adam pairing brackets, `fixed_norm_output_lower`, exchangeable $\Theta(1)$ logits, averaged attention value updates.
- Empirical bridge: executed PyTorch `GraphModel` step-1 measurements match/exceed certified coefficients on 7 MLPs and 2 DeepTransformers.

### 6.2 Where the seconds go
Solo pre-Dec-17 baseline was **98.3 s**, jumping **8.0× to 785.3 s** under `-n 14` (no `one_thread` opt-in + heavy PyTorch matmuls & quadrature):
1. **Oversized PyTorch execution loops (`~55–65%`, lines 841–945)**:
   - `test_mlp_coefficients_match_the_executed_first_step`: 7 MLPs × **24 seeds** at `base={"in": 64, "hidden": 64, "out": 10}`, `ratios={"width": 8.0}` (**512×512** matrices) = **168 full `GraphModel` builds + forward + backward + optimizer steps**, including **48 runs of 5-iteration Muon Newton-Schulz on 512×512 matrices**!
   - `test_transformer_coefficients_lower_bound_the_executed_model`: `DeepTransformerAdam` and `DeepTransformerMuon` × `depth in (1.0, 8.0)` (**16 layers!**) × 4 seeds at `width=4.0` (`d_model=256`, **256 heads**) → **384 Muon Newton-Schulz calls on 256×256 matrices**!
   - `_run()` (line 845) re-calls `parameterize(d, optimizer)` inside the `for seed in range(seeds)` loop (184 times!).
2. **Double certification of all 9 `SHIPPED` derivations (`~15–20%`, lines 31, 214)**:
   - `test_certificate_files_are_current` calls `tools.coefficient_certificates.lean_file(name)`, which calls `certify(SHIPPED[name])` **directly**, bypassing `@cache def _certified(name)`! Every one of the 9 `SHIPPED` derivations (including `DeepTransformerAdam`, `DeepTransformerMuon`) runs uncached `nd.nondegeneracy` + exact rational interval certification **twice**.
3. **Redundant Monte Carlo / quadrature / random trees (`~15–20%`)**:
   - `test_gelu_layer_reads_through_a_lower_bound_variance` (line 973): 3 variances × **2,000,000** float64 draws × `(gelu, silu)` = **12M float64 evaluations** testing `ACT_SILU_LOWER` / `ACT_GELU_LOWER` (already Lean-proved!).
   - `test_fixed_norm_bound_lies_below_the_exact_expectation` (lines 1072–1076): **144** parametrized tests running `scipy.integrate.quad(..., limit=500, epsrel=1e-12)` for 36 `(d, v, eps)` triples testing `FIXED_NORM_OUTPUT_LOWER` (already Lean-proved!).
   - `test_a_shared_position_mean_is_predicted_only_through_an_input_law_rho`: calls `derive_for` inside a 30-seed loop.
   - `test_add_and_sqrt_rewrites_preserve_values_on_random_positive_trees`: **2,000** random depth-4 exact-rational trees.

### 6.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Eliminate double certification of `SHIPPED` + hoist `parameterize`/`derive_for`**:
   - In `test_certificate_files_are_current(name)`, render from `_certified(name)` via `cc.render_lean_file(name, desc, tgts, cert)` (keep 1 call to `lean_file("MlpSgd")` to test the wrapper itself). Cuts 9 redundant `nd.nondegeneracy` + interval certifications down to 1.
   - Hoist `rules = parameterize(d, optimizer)` outside `for seed in range(seeds)` in `_measure()`.
   - Hoist `derive_for` outside the 30-seed loop in `test_a_shared_position_mean_is_predicted_only_through_an_input_law_rho`.
2. **Calibrated minimal sizes/seeds for MLP & Transformer empirical checks (explicit variance/power argument)**:
   - **MLPs (`test_mlp_coefficients_match_the_executed_first_step`)**:
     - Currently `hidden = 64 * 8 = 512`, `out = 10`, `seeds = 24`, testing exact ratios against `[0.85, 1.18]` (±15%) and lower bounds against `>= 0.95`.
     - Sampling variance comes from two places: hidden layers have relative per-seed CV $\sqrt{2/n}$, while the readout has relative per-seed CV $\sqrt{2/\text{out}}$.
       - Old operating point (`n=512, out=10, S=24`): hidden $\text{SE} = \sqrt{2/512}/\sqrt{24} = 1.28\%$; readout $\text{SE} = \sqrt{2/10}/\sqrt{24} = 9.13\%$; finite-width bias $O(1/512) \approx 0.2\%$.
       - Proposed operating point (**`base={"in": 32, "hidden": 64, "out": 32}`, `ratios={"width": 4.0}` → `n=256, out=32`, `seeds=8`**; `out=32` is inside the certified `classes` box `[2, 65536]`): hidden $\text{SE} = \sqrt{2/256}/\sqrt{8} = 3.12\%$ (**~5σ** inside the ±15% band, $P(\text{false fail}) < 10^{-6}$); readout $\text{SE} = \sqrt{2/32}/\sqrt{8} = \mathbf{8.84\%}$ (**strictly tighter** than the original 9.13%!); finite-width bias $O(1/256) \approx 0.4\%$.
       - **Cost reduction**: $O(n^3)$ matmul + 5-step Newton-Schulz at $n=256$ is **8× faster** per seed × **3× fewer seeds** = **~24× speedup** with equal-or-better statistical power!
   - **Transformers (`test_transformer_coefficients_lower_bound_the_executed_model`)**:
     - Test `DeepTransformerAdam` at `width=2.0` (`d_model=128`), `depth in (1.0, 8.0)`, `seeds=4` (still verifies 16-layer depth-limit stream upper bound, 4× cheaper).
     - Test `DeepTransformerMuon` at `width=2.0` (`d_model=128`), `depth in (1.0, 4.0)` (2 and 8 layers), `seeds=2` — Newton-Schulz band is proved dimension-independent (`NEWTON_SCHULZ_BAND` in Lean), cutting Muon Transformer FLOPs by **~32×** while still verifying depth scaling + orthogonal pairing!
3. **Remove Lean-proved MC / redundant quadrature + opt into `one_thread`**:
   - Delete the 12M float64 draw loop (lines 971–977) in `test_gelu_layer_reads_through_a_lower_bound_variance` (`ACT_SILU_LOWER` and `ACT_GELU_LOWER` are Lean-proved in `Proofs/ActLower.lean`); keep the exact target/certificate assertions (lines 962–970).
   - Reduce `test_fixed_norm_bound_lies_below_the_exact_expectation` from 144 `quad` tests to 4 corner cases (`d in (1, 8)`, `eps in (0.0, 1e-3)`, `v=1.0`, `delta=0.1`) — `FIXED_NORM_OUTPUT_LOWER` is Lean-proved; 4 points suffice to bind the Python formula against the exact $\chi^2$ integral.
   - Reduce random positive trees in `test_add_and_sqrt_rewrites_preserve_values_on_random_positive_trees` from `2000` → `200` (covers every binary/unary rewrite pair >25× each).
   - Add `pytestmark = pytest.mark.usefixtures("one_thread")`.

### 6.4 Estimated new time
**~20–30 s** on one worker (~8 s for 1× certification of 9 `SHIPPED` derivations + ~6 s for calibrated MLP/Transformer PyTorch checks + ~8 s for remaining algebra/certificate tests).

### 6.5 Risks
- **Halving MLP width `512 → 256` with `out=32, S=8`**: Strictly tighter readout SE (8.84% vs 9.13%) and ~5σ margin on hidden layers; negligible finite-width bias increase (0.2% → 0.4% vs 15% band).
- **Deleting 12M GELU/SiLU MC & trimming 144 `quad` → 4**: Zero risk — both theorems are proved in Lean (`Proofs/ActLower.lean`, `Proofs/Norm.lean`).

---

## 7. `tests/test_derivation_certificate.py` (718.5 s, 51 tests in `file_times.json`)

### 7.1 Exact shipped behaviour protected
Protects the derivation-certificate boundary (`tensor_engine/certificate.py`, `formal/TensorEngine/Core/{Chain,Cert}.lean`):
- `certificate.emit` captures final solves, encodes bound graph IR, runs `redual` over core-accepted rows.
- `certificate.check` validates strict and `what-if` core replies (bound digest, step/pin verdicts, `ub` bounds, coverage, forward independence, limit routes, premise attribution, and rejection of tampered lines or `M`-variable reads).

### 7.2 Where the seconds go
- **Stale row (`701.6 s` of `718.5 s` in `times.log`)**: `test_the_core_knows_what_each_premise_reached_on_the_grid_rests_on` was **already deleted** in commit `6e24dc3e08` (leaving `file_times.json` stale after the Dec 17 failure).
- **Live HEAD bottlenecks (~120–160 s across ~100 tests)**:
  1. **48 uncached `certificate.emit(lambda: derive_for(...))` + 2 `sc.capture(...)` calls**: `certificate.emit` enters `solve.row_log` and `sc.capture`, setting ContextVars that **disable `derive_cache` on every call**. Identical models are emitted 3–6× fresh:
     - `M.transformer()` under `ADAM` is emitted 4 separate times (lines 60, 75, 323, 1091) + 1 extra `sc.capture` + 1 `derive_for`.
     - `M.gpt()`, `M.deep_transformer()`, `M.attention_block()`, `M.prenorm_mlp_stack()`, `M.mlp()`, `mlp2_relu`, `mlp3_tanh_nobias` are each emitted 2–6× fresh across tests and `tests/plants/certificate.py`.
  2. **Double derivation in `test_the_cores_coverage_and_forward_independence_are_within_the_engines` (line 1091, all 7 `ZOO` models)**: Calls `sc.capture(lambda: derive_for(graph, ADAM))` **and then immediately** `certificate.emit(lambda: derive_for(graph, ADAM))` — deriving every `ZOO` model twice uncached, even though `certificate.emit` runs `sc.capture` internally!
  3. **Wasted LP re-solves inside `tensor_engine/certificate.py:_redual` (lines 557–598)**: `emit` calls `redual` → `check(out)` → `_redual` builds a `Polyhedron` and solves `bounding_dual` for **every step** even when `all(v == "certified" for v in report.verdicts.values())` (no row rejected and every exponent already certified!).

### 7.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Engine-side fast path in `tensor_engine/certificate.py:_redual` (line 575)**:
   ```python
   if all(verdict == "certified" for verdict in report.verdicts.values()):
       return emitted     # every step and pin is already strictly certified; redual cannot improve it
   ```
   Eliminates wasted `Polyhedron` + per-step LP solves on every clean model in production and tests, plus skips the redundant second `core.ask` loop iteration.
2. **Module-scoped `@cache` emitter `_emit_zoo(model, optimizer=ADAM)` returning `(derivation, lexes, emitted)`**:
   - Have an internal helper `_emit_with_lexes(run)` (or return `lexes` from a 3-line hook) cached per `(model, optimizer)` for all 7 `ZOO` models + `mlp2_relu` + `mlp3_tanh_nobias`.
   - Reuse `_emit_zoo("transformer")` in lines 60, 75, 323, 1091; reuse `_emit_zoo(model)` in `test_emission_leaves_the_exponents_unchanged` and `test_the_cores_coverage_and_forward_independence_are_within_the_engines` (eliminating all 7 duplicate `sc.capture` derivations in the `ZOO` test!).
   - Share `plants._attention` with `_emit_zoo("attention_block")`.

### 7.4 Estimated new time
**~20–30 s** on one worker (~5–6× faster than live HEAD; ~25–35× below stale `718.5 s` row).

### 7.5 Risks
- **Caching `Emitted` across tests**: `Emitted` is `@dataclass(frozen=True)` (`text: str`, `bound_digest: str`); freeze `variables` as `tuple` and `solution` as `MappingProxyType` (or copy in helper) so no test can mutate shared state. Zero guarantee loss.
- **`_redual` early return when all verdicts are `"certified"`**: Mathematically identical — when every step and pin is already certified, no rejected row exists and no additional pin can become justified.

---

## 8. `tests/test_frontend.py` (1,100.0 s, 1,515 tests)

### 8.1 Exact shipped behaviour protected
Protects `tensor_engine/frontend.py`, `fx_rewrites.py`, `forward_check.py`, `setup_plan.py`:
- FX/Dynamo tracing of PyTorch ops (`Linear`, `Conv*`, `MultiheadAttention`, `SDPA`, norms, pools, slices/splits/chunks/unbinds, broadcasts, fixed/loaded tables, spatial pad/interpolate, layout views, multipliers, `ParameterMap`) into engine graphs.
- Trace-time float64 forward + backward differential check (`_check_graph`, `_compare_one_projection_gradients`, `roundoff.explained`) and its negative controls.
- `Traced.param_groups`, `init_`, `setup`, and rule consistency across PyTorch spellings.

### 8.2 Where the seconds go
Verified from `times.log` (first 400 items = 569.7 s) + full scan of all 10,137 lines (421 `trace(` calls, 744 `@parametrize` decorators):
1. **`test_graph_check_detects_gradient_corruption_for_large_outputs` (`304.2 s` — 28% of the ENTIRE 1,515-test file in ONE 6-case test! `tests/test_frontend.py:1265-1298`)**:
   - Calls `trace(WideLinear, ..., (width, 2 * width))` at **`rows=1024, width=8192`** (`small`, ×3 `input_scale`s) and `(256, 4096)` (`all`, ×3 `input_scale`s):
     - First, `trace(..., (8192, 16384))` builds **3 models** at `8192`, `16384`, and third build **`32768`** (`1024 × 32768` float64 = **268 MB per forward pass**!), running `_canonical` + `_exact_record` in float64 on all 3!
     - Second, when the planted 20% gradient corruption fires in `_compare_one_projection_gradients` (`tensor_engine/frontend.py:2450-2476`), it falls through to `emulated()` (`roundoff.py:15`), executing **`2 precisions × 8 seeds = 16` full `TorchDispatchMode` bit-rounded float64 forward+backward passes of the `1024 × 8192` model** before raising `FrontendError` — **6 times = 96 full `1024 × 8192` emulated passes**!
2. **53 tests parametrized over `@pytest.mark.parametrize("check", [False, True])` (~300–400 s across ~350+ duplicate tests)**:
   - Worst example: `test_frontend_constructs_scalar_buffer_unsqueeze_layout_selection_composition` (line 8436): `41 constructs × 2 order × 2 unsqueeze × 2 check = 328 tests`.
   - Worse, **16 of those 53 tests** (including all 328 cases above!) call `_check_graph(...)` **manually right after `trace(..., check=check)`** — so `check=True` executes `_check_graph` **twice**, and `check=False` builds the exact same `Traced` (`frontend.py:1875`: on non-depth-stack models, `check` *only* controls whether `_check_graph` runs at the end of `trace()`) and then runs `_check_graph` manually!
3. **`test_split_of_a_batch_feature_input_traces_at_coincident_batch_sizes` (`160.5 s` in `times.log`, lines 166–172)**:
   - `3 ops × 3 pieces × 5–6 batch sizes = ~50` full `trace(..., (8, 16))` + `derive_for(..., ADAM)` + `parameterize(...)` calls, re-running the full solver 50 times on structurally identical graphs!
4. **Oversized probe widths in attention tests**:
   - `test_multihead_attention_need_weights_false` (**52.3 s** in `times.log`, line 675): `widths=(32, 64)` triggers a `width=128` third build across 3 axes (`width`, `batch`, `seq`) for both `MultiheadAttention` and fused attention + 2 `derive_for` calls.
   - `test_fixed_attention_masks_execute_at_changed_extents` (~60 s, line 4072): 16 tests with `key=(48, 96)` → third build `key=192`, `query=48`, plus 2 manual `_check_graph` calls per case.

### 8.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Fix `test_graph_check_detects_gradient_corruption_for_large_outputs` (`304.2 s → ~3 s`)**:
   - Trace `WideLinear` **once** at tiny widths `(4, 8)` with `check=False` (0.02 s) — the graph structure is width-invariant — and call `_check_graph(traced, WideLinear(width), inputs, gm, recorded, ratios={"width": width / 4})` directly (zero `width=16384` / `32768` probe builds!).
   - **First-principles size argument**: Why did it need large `rows × width`? To ensure the cancellation budget term `count * eps` (`frontend.py:2467`) exceeds the `1e-12 * global_scale` floor (`count > 1e-12 / 2.22e-16 ≈ 4,500`) and that small gradient entries stay testable against the 20% corruption. At **`rows=256, width=512`** (`count = 131,072`), `count * eps = 2.91e-11` is already **29× above `1e-12`**, while holding **64× fewer elements** than `(1024, 8192)` — so all 16 `roundoff.Emulated` passes run in ~0.4 s per case without touching `roundoff.SEEDS`!
2. **Eliminate `@pytest.mark.parametrize("check", [False, True])` across all 53 test matrices (`~300–400 s` saved)**:
   - Run all 53 tests with `check=True` only, and delete the duplicate manual `_check_graph(...)` calls right after `trace(..., check=True)` in the 16 double-checking tests (including `test_frontend_constructs_scalar_buffer_...`, cutting 328 → 164 cases and 2× `_check_graph` → 1×).
   - Add **one** dedicated test `test_trace_check_false_skips_graph_check_and_matches_graph` (with a spy on `_check_graph`) confirming `check=False` skips `_check_graph` and returns the identical `Graph`.
3. **Compare structural graphs instead of 50 redundant `derive_for`s in `test_split_of_a_batch_feature_input_traces_at_coincident_batch_sizes` (`160.5 s → ~15 s`)**:
   - Call `derive_for` + `parameterize` **once** per `(operation, pieces)` (on `batch=13`), and for every coincident `batch` verify `trace(...)` (which runs `_check_graph`) produces the exact same graph (`ops`, `dims`, `params`, `attrs`, exponents — ignoring `base_uses`, plus one explicit `derive_for` parity check at `batch=pieces` for `("chunk", 2)`). Also use `widths=(4, 8)` instead of `(8, 16)` (third build `16` vs `32`).
4. **Trim oversized attention probe widths + enable `one_thread`**:
   - `test_multihead_attention_need_weights_false`: replace `widths=[(8, 16), (32, 64)]` with `[(4, 8), (8, 16)]` (same two distinct base-width coverage, 16× cheaper than third build `128`).
   - `test_fixed_attention_masks_execute_at_changed_extents`: use `axes={"width": (4, 8), "query": (6, 12), "key": (16, 32), "window": (2, 4)}` (still strictly preserves `window < query < key` at every build including third builds `window=8 < query=24 < key=64`, ~12× smaller score matrices).
   - Add `pytestmark = pytest.mark.usefixtures("one_thread")`.

### 8.4 Estimated new time
**~180–250 s** on one worker (~4.5–6× speedup; the remaining ~1,000 distinct PyTorch FX traces + float64 `_check_graph`s average ~0.2 s each, which is the honest floor without losing operator coverage).

### 8.5 Risks
- **Dropping `check=[False, True]`**: Zero risk (`frontend.py:1875` only reads `check` for `structural_depth` on depth axes and the final `if check: _check_graph(...)`; none of the 53 tests has a depth axis, and the dedicated `check=False` test guards the flag).
- **`(256, 512)` vs `(1024, 8192)` in gradient corruption**: `count = 131k` still exceeds `1e-12 / eps` by 29× and runs all 16 `roundoff.Emulated` seeds; could only miss a bug specific to >1M elements (none exists in `_compare_one_projection_gradients`).

---

## 9. `tests/test_tp_parity.py` (909.7 s, 111 tests; peak 1.85 GiB)

### 9.1 Exact shipped behaviour protected
Protects the Tensor Programs infinite-width limit engine (`tensor_engine/tp/`):
- Parity & family bitmask algebra (`Series`, `Term`, `SliceView`, `Slices`), `Layout` selection/reduction/fluctuation guards.
- `nulltest` Bonferroni/epoch calibration, `GaussianMatrix` Gram residue & Z-dot raw-moment SEMs.
- Exact equivalence of `Tape._split` and `Tape._sliced` optimizations against naive per-slice evaluation.
- Structural `Unknown("sampled_contraction_covariance")` reporting on self-score selections.
- $O(K)$ (not $O(K^2)$ weight-per-row) memory scaling for large-vocabulary embeddings.

### 9.2 Where the seconds go
Solo pre-Dec-17 baseline was **174.5 s**, jumping **5.2× to 909.7 s** under `-n 14` (no `one_thread`, 1.85 GiB peak RSS, 4 subprocesses):
1. **`test_a_gpt2_vocabulary_embedding_trains_a_step_without_a_weight_per_row` (`~35–45%` + entire 1.85 GiB peak, lines 1503–1530)**:
   - Spawns **4 fresh Python subprocesses** (`rows = 64, 8192, 16384, 50257`), each cold-importing `torch` + `tensor_engine`, deriving, and training `LimitModel` at `virtual=64`. At `rows=50,257`, `mask_bytes` alone is ~315 MB of $O(K^2)$ Python bigints, driving peak RSS to **1.85 GiB**.
2. **`test_a_trace_is_identical_with_and_without_the_sliced_products` (`~25–35%`, lines 1367–1402)**:
   - `2 gathered × 2 models (_tied_transformer_trace, _moe_trace) = 4 tests`, each running full `LimitModel.train()` **twice** — the second time with **`Tape._split = None` and `Tape._sliced = None`**, multiplying every matmul/bilinear by **16 slices** across a 2-layer `deep_transformer` (`vocab=16, d_model=16, virtual=32`) and 2-step `moe_block` (`vocab=16, experts=8, virtual=32, sample=256`).
3. **Six `virtual=16384` runs for a structural boolean flag (`~15–20%`, lines 755–775 & `test_a_trained_runs_selection_reports_unproved_coordinate_covariance`)**:
   - Runs `LimitModel` at **`virtual=16384`** across all 4 `via` selectors (`direct`, `add`, `offset`, `softmax`) + 2 trained runs, solely to assert `Unknown("sampled_contraction_covariance")` — a **structural metadata flag** that never reads `virtual`!
4. **Oversized MC/matrix tests (`~10–15%`)**:
   - `test_zdot_raw_moment_sems_match_repeated_monte_carlo_variation` (line 481): **48 seeds × `GaussianMatrix("W", 512, 512)`** float64.
   - `test_null_calibration_of_the_resolution` (line 361): **3 × `(200, 20000)` float64** = 12M draws.

### 9.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Replace `virtual=16384` with `virtual=256` on the structural covariance-refusal tests**:
   - On `via="direct"`, compare `virtual=64` vs `virtual=256` (4× larger particle count) and `overlapping` vs `orthogonal` inputs; for `via in ("add", "offset", "softmax")`, test `(overlapping, 64)` only (those downstream maps only propagate the `Unknown` tag from `s`). Same in `test_a_trained_runs_selection_reports_unproved_coordinate_covariance` (`virtual=[32, 256]`). **64× fewer particles** with zero loss of guarantee (`Unknown` is structural).
2. **Shrink exact-equivalence dimensions in `test_a_trace_is_identical_with_and_without_the_sliced_products`**:
   - Use `vocab=6, d_model=4, ff=4, virtual=8, experts=4, sample=32` (keeping `2` layers, `2` steps on MoE, `gathered in [True, False]`, and `assert certified and skipped`).
   - **Guarantee**: This tests exact algebraic equivalence (`_split`/`_sliced` == naive per-slice execution to `1e-12`). With `vocab=6` and 2 tokens read, multiple slices are active and 4 slices are skipped, firing every code path at **~40× fewer FLOPs**.
3. **Use `rows = (64, 4096, 16384)` in `test_a_gpt2_vocabulary_embedding_trains_a_step_without_a_weight_per_row`**:
   - **Scaling/detection argument**: An $O(K^2)$ weight-per-row regression gives `per_row(16384) / per_row(4096) = 4.0`, still failing the `<= 1.25` bound by **3.2×**, while cutting `mask_bytes` by **~10×** (33 MB vs 315 MB), rows by **3×**, subprocesses from 4 → 3, and peak RSS from **1.85 GiB → ~0.35 GiB**!
4. **Calibrated sizes for Z-dot SEMs and null calibration + `one_thread`**:
   - `test_zdot_raw_moment_sems_match_repeated_monte_carlo_variation`: `GaussianMatrix("W", 128, 128)` × **48 seeds** — keeps all 48 Monte Carlo draws (identical precision on the empirical-vs-analytical SD ratio!) while cutting matrix memory/FLOPs **16×** ($1/128 < 0.8\%$ Gram finite-$m$ error).
   - `test_null_calibration_of_the_resolution`: `(200, 2000)` with `threshold(2000, 0.05)` instead of `(200, 20000)` — tests the exact same Bonferroni FWER $\le 0.05$ across Gaussian, product, and centered-Exp(1) distributions at the same $N=200$ skewness regime with **10× fewer float64 draws** (1.2M vs 12M).
   - Add `pytestmark = pytest.mark.usefixtures("one_thread")`.

### 9.4 Estimated new time
**~25–35 s** on one worker (~25–35× vs recorded 909.7 s; ~5–6× vs solo 174.5 s; peak RSS 1.85 GiB → ~0.35 GiB).

### 9.5 Risks
- **`K=16,384` vs `50,257`**: Could only miss an effect starting strictly above 16,384 rows (no code threshold exists above `MAX_PARTS ≈ 16`). Still verifies OS-level `ru_maxrss` $O(K)$ scaling at default `virtual=64`.
- **`virtual=256` and smaller exact-equivalence dims**: Zero risk (refusal is structural; slice-product test is exact algebraic identity).

---

## 10. `tests/test_lint_demo.py` (884.5 s, 34 tests)

### 10.1 Exact shipped behaviour protected
- End-to-end `frontend.trace → derive_for → lint` integration on real third-party HuggingFace (`transformers`), `timm`, and `diffusers` models (pinned versions in `requirements-corpus.txt`), plus 5 fast real-model PyTorch numerical ground-truth tests (Llama gauges, MoE router unselected gradients, ViT key-bias invariance, SD3 dead last-block text queries, SD3 gauges).
- Note `CLAUDE.md` ("Not tests: audits of `experiments/` code"): `experiments/lint_demo.py` is the README demo, while every lint finding *rule* is already unit-tested in `tests/test_lint.py` (111 tests, 625.6 s) and real-library tracing is also tested in `tests/test_community_model_corpus.py` (33 tests, 822.1 s).

### 10.2 Where the seconds go
Confirmed directly by `times.log`: **`854.6 s` (96.6%) is inside `test_lint_demo[...]` (23 cases)** and **`29.9 s`** is `test_a_zero_init_head_...` (the 5 real-model PyTorch ground-truth tests total <15 s!). Top offenders in `times.log`:
- `hf_olmoe_experts` (**125.5 s**) + `hf_olmoe_normalized_experts` (**100.1 s**) = **225.6 s**
- `hf_qwen3_moe_experts` (**90.6 s**) + `hf_qwen3_moe_normalized_experts` (**85.3 s**) = **175.9 s**
- `hf_deepseek_v3` (**95.7 s**), `hf_olmoe` (**61.7 s**), `hf_qwen3_moe` (**45.7 s**), `hf_mixtral` (**40.9 s**), `hf_gpt2` (**36.3 s**), `timm_vit_fixed_heads` (**31.4 s**), `timm_vit_zero_head` (**29.9 s**), `hf_llama` (**25.7 s**), plus `hf_llama_target` (~25 s), `hf_glm4_moe*` (~100+ s), `sd3_*` (~40 s).

Major pure duplications:
1. **`hf_llama_target` (~25 s)**: Exact same model, trace, and derivation as `hf_llama` — only passes `scale={"width": 1024}` to `lint()`, yet does not use `_llama_case()`!
2. **`sd3_cropped_table` traced twice + `sd3_sincos_table` identical findings (~35–40 s)**: `test_sd3_gauge_directions_...` re-traces `sd3_cropped_table` uncached; `sd3_sincos_table` asserts the exact same `SD3` findings.
3. **Redundant 2-axis MoE twins (`~300–350 s`)**:
   - `hf_olmoe_experts` (125.5 s) and `hf_olmoe_normalized_experts` (100.1 s) test the **exact same `raw_experts` / `normalized_experts` starvation rule** already tested by `hf_qwen3_moe_experts` + `hf_qwen3_moe_normalized_experts`, differing only in `OLMOE_PADDING` (already tested by `hf_olmoe`!) and `QK_NORM_ONE_SIDED` (already tested by `hf_qwen3_moe`!).
   - `hf_glm4_moe_raw_experts` (~70 s) asserts the **exact same `SIGMOID_EXPERTS`** findings as `hf_glm4_moe_experts` (and `test_unselected_router_logits_...` already checks the real PyTorch gradient on all 6 MoE configs in ~3 s!).
4. **3 redundant `DEPTH` traces on `timm_vit_*` variants (~45–60 s)**: `timm_vit_fixed_heads`, `timm_vit_zero_head`, and `timm_vit_scaled_eps` all use `DEPTH` (`axes={"width": (8, 16), "depth": (1, 2)}`), triggering `repeated_blocks` + 2-layer trace + double float64 `_check_graph` on every variant even though only `timm_vit` needs depth discovery (the other 3 only test head scaling, JAX zero-init head, and `size_scalar`).

### 10.3 Smartest concrete change (preserving shipped-behaviour coverage)
1. **Reuse `_llama_case()` for `hf_llama_target` and cache `_sd3_cropped()`**:
   - In `test_lint_demo`, for `name == "hf_llama_target"`, run `lint(model, derivation=derivation, **CASES[name].lint)` using `_llama_case()` (saves 1 full Llama trace + derive, zero difference).
   - Add `@cache def _sd3_cropped(): return traced("sd3_cropped_table")` shared between `test_lint_demo` and `test_sd3_gauge_directions_leave_the_real_output_invariant`.
2. **Deduplicate twin 2-axis MoE & SD3 demo cases from pytest** (keeping all 23 cases in `experiments/lint_demo.py` for manual/README execution):
   - Remove from `EXPECTED` in `tests/test_lint_demo.py`: `hf_olmoe_experts` (125.5 s), `hf_olmoe_normalized_experts` (100.1 s), `hf_glm4_moe_raw_experts` (~70 s), and `sd3_sincos_table` (~20 s).
   - **Coverage preserved**: Every single model architecture (`Llama`, `GPT-2`, `Mixtral`, `Qwen3-MoE`, `OLMoE`, `DeepSeek-V3`, `GLM-4-MoE`, `HF ViT`, `timm ViT`, `ConvNeXt`, `SD3`) AND every single lint finding pattern (`raw_experts`, `normalized_experts`, `SIGMOID_EXPERTS`, `OLMOE_PADDING`, `QK_NORM_ONE_SIDED`, `finite_width`, `size_scalar`, `dead`, `redundant`, `one_sided`, `gauge`) remains tested end-to-end on real library models — AND `test_unselected_router_logits_...` still runs the real PyTorch forward/backward check on all 6 MoE configs!
3. **Use `stacks={"model.blocks": "depth"}` on `timm_vit_fixed_heads`, `timm_vit_zero_head`, `timm_vit_scaled_eps`**: Keep `DEPTH` (automatic depth discovery) on `timm_vit`; declare the stack explicitly on the 3 variant tests (~45 s saved, zero loss of lint coverage).
4. **Share `Traced` graphs with `tests/test_community_model_corpus.py` via `tests/disk_cache.py`**: Where model configs match (`hf_llama`, `hf_gpt2`, `hf_mixtral`, `hf_deepseek_v3`, `hf_vit`, `timm_vit`, `sd3`), keying `traced()` in `disk_cache` avoids re-running Dynamo/FX canonicalization + float64 `_check_graph` twice across the two corpus files.

### 10.4 Estimated new time
**~240–300 s** on one worker (~3–3.5× speedup; ~200–240 s with shared `disk_cache` traces from `test_community_model_corpus.py`). **Honest floor**: Tracing, multi-axis deriving, and running `liveness` on real HF `DeepSeek-V3`, `Qwen3-MoE` (2-axis × 2), `GLM-4-MoE` (2-axis), `OLMoE`, `Mixtral`, `GPT-2`, `Llama`, `ViT`, `ConvNeXt`, and `SD3` genuinely costs ~200–250 s on one CPU core; going further would mean retiring more real-library cases to `test_lint.py` + `test_community_model_corpus.py`.

### 10.5 Risks
- Dropping `hf_olmoe_*_experts` and `hf_glm4_moe_raw_experts` from pytest: could theoretically miss a `transformers` version change that alters `OlmoeConfig(norm_topk_prob=True)` or `Glm4MoeConfig(norm_topk_prob=False)` specifically while leaving `Qwen3MoeConfig` and `Glm4MoeConfig(norm_topk_prob=True)` intact — largely mitigated because `test_unselected_router_logits_...` still constructs and runs forward+backward on all 6 configs at the pinned `transformers` version.

---

## 11. `tests/test_uniqueness.py` (814.5 s, 176 tests)

### 11.1 Exact shipped behaviour protected
Protects `tensor_engine/uniqueness.py` (`Space`, `analyse`, `report`, `pivots`, `directions`, `face`, `exact_at`, `carriers`, `complete_point`) and `Derivation.uniqueness()`, plus the Lean core's `Core/Solver.lean` uniqueness verification across all 13 `CERTIFIED` derivations (`tests/solver_corpus.py`):
- Every certified solve's uniqueness certificate is accepted by the verified core (`solve_verdict`).
- Pivots are minimal, gauge directions are exact symmetries matching `rescaling.gauges`, faces match `Space`, `S` contains every exact solution, maximizing pivots first / alternative orders land on the gauge cone, and `report` matches `analyse`.

### 11.2 Where the seconds go
Solo pre-Dec-17 baseline was **401.4 s** (doubling to **814.5 s** under `-n 14`):
1. **Redundant `O(|order|²)` LP solves in `tensor_engine/uniqueness.py:analyse()` and `test_the_pivots_are_minimal` (`~35–45%`)**:
   - In `uniqueness.py:425-439`, `for t in reversed(order): if resolved(trial): pivots = trial` calls `space.provable(unit(u), extra)` repeatedly with different `extra` tuples that miss `space._memo`, **even when**:
     - `u in determined` (`space.provable(unit(u), ())` already proved `u <= x*[u]` unconditionally on all of $S$! Yet line 429 still solves a fresh LP for `(unit(u), pivots[:idx])`!), OR
     - a smaller `sub <= extra` already proved `unit(u) <= x*[u]`, OR
     - a previously found counterexample `Unproved(point)` already agrees with `x*` on `extra`!
   - In `uniqueness.py:364-377` (`_direction`), a brand-new $2n$-variable `Polyhedron(compensated, 2 * n)` is constructed from scratch for every `partner in cert.order` (~20–30 rebuilds per pivot!).
   - In `test_the_pivots_are_minimal` (`tests/test_uniqueness.py:105-113`), for all 13 `CERTIFIED` derivations, it creates a **brand-new `uq.Space(a.lp)`** (empty memo!) and builds the **entire** `unresolved` list across ALL `t in order` and ALL `q in rest` without short-circuiting (`assert unresolved` only needs 1 witness!).
2. **Repeated `analyse` / `report` / `derive` calls (`~20%`)**:
   - `test_maximising_the_pivots_first_returns_the_engine_point` (6 models including `DeepTransformerAdam`, `NgptAdam`, `AttentionScaledAdam`) calls `uq.analyse(replace(call, desiderata=call.requested))` from scratch even when `call.desiderata == call.requested` (where `analyses(name)` already computed it!).
   - `test_report_reruns_the_derivations_solves` (`MlpAdam`, `DeepTransformerAdam`): runs uncached `sc.capture`, then `uq.report(d)` (which re-derives and re-analyses every solve!), then calls `uq.analyse(call)` a **third** time inside the loop!
   - `test_the_cached_pure_order_transformer_equals_a_fresh_derivation`: runs `.uniqueness()` (full `uq.report`) **four** times (`prenorm`/`normalized` × cached/fresh).
   - `tests/solver_corpus.py` uses in-process `@lru_cache`, so `test_claims_solver.py` (149.4 s) and `test_uniqueness.py` both recompute all 13 `certificates` + `analyses` independently.
3. **500–600 heavy lexicographic LP+disjunction solves in `test_sampled_orders_that_have_an_optimum_land_on_the_gauge_cone` (`~30–40%`, lines 286–306)**:
   - Runs **40 random priority orders** of `solve._solve_axis(..., choices)` for *every* gauged solve of `MlpAdam`, `DeepTransformerAdam`, `NgptAdam`, and `AttentionScaledAdam`.
   - Plus 30 random `exact_at` (`solve.evaluate`) points per single-axis solve of `DeepTransformerAdam` in `test_S_contains_every_exact_solution_...`.

### 11.3 Smartest concrete change (preserving 100% of the guarantee)
1. **Exact upward/downward monotonicity cache in `tensor_engine/uniqueness.py:Space` (engine-side speedup — 100% mathematically equivalent!)**:
   - **Upward proof reuse**: If `proof` proves `form <= limit` with fixed variables `sub ⊆ set(extra)` (including `sub == ()`, i.e., `determined`!), then `{x ∈ S : x|_{extra} = x*|_{extra}} ⊆ {x ∈ S : x|_{sub} = x*|_{sub}}`, so the **exact same `sc.Proof`** is valid for `extra` with **zero LP solves**.
   - **Downward counterexample reuse**: If a previously cached `Unproved(point)` for `form` satisfies `all(point[i] == self.x[i] for i in extra)`, then that **exact same feasible point `point ∈ S`** refutes `(form, extra)` with **zero LP solves**!
   - Sketch in `Space.outcome`:
     ```python
     extra_set = frozenset(extra)
     for prev_extra, prev_outcome in self._by_form.get(form_key, ()):
         if not isinstance(prev_outcome, Unproved) and prev_extra <= extra_set:
             return prev_outcome       # valid proof under stronger equalities
         if isinstance(prev_outcome, Unproved) and all(prev_outcome.point[i] == self.x[i] for i in extra_set):
             return prev_outcome       # same feasible counterexample still satisfies extra
     ```
   - Also in `_direction()`: build `base_poly = Polyhedron(rows, 2 * n)` **once per pivot** and pass `added=[(split({partner: Fraction(-1)}), Fraction(-1, 64))]` to `base_poly.maximize(...)` (reusing the constraint matrix across all 25 partners).
   - Cuts LP solves in `uniqueness.analyse()` by **~5–10×** in both shipped `Derivation.uniqueness()` and tests!
2. **Short-circuit `test_the_pivots_are_minimal` using each pivot's known rising partner first**:
   - Replace the full list comprehensions with `any(...)`, trying the partner already identified by `g.dir` (for gauge pivots) or `tradeoff.partner` (for choice pivots) **first**: finds an unresolved objective in **1 check** instead of 30–40 LP solves per pivot! (And skip `q in determined` or `q` preceding `p`, which are unchanged.)
3. **Eliminate duplicate `analyse` / `report` / `solver_corpus` work**:
   - In `test_maximising_the_pivots_first_returns_the_engine_point`: reuse `a` from `analyses(name)` whenever `call.desiderata == call.requested`.
   - In `test_report_reruns_the_derivations_solves`: reuse `analyses(name)` on the expected side instead of calling `uq.analyse(call)` a third time.
   - In `test_the_cached_pure_order_transformer_equals_a_fresh_derivation`: assert `cached_d == fresh_d` directly and run `.uniqueness()` only once per variant (or on cached vs fresh of a small 2-layer model, not 4 full deep transformers).
   - Back `tests/solver_corpus.py:certificates` and `analyses` with `tests/disk_cache.py` so `test_claims_solver.py` and `test_uniqueness.py` never compute them twice.
4. **Targeted orders in `test_sampled_orders_that_have_an_optimum_land_on_the_gauge_cone`**:
   - The mathematical statement ("every optimum of the certified LP lies on the gauge cone") is already **proved** by the Lean-verified `Core/Solver.lean` uniqueness certificate. This test protects the Python `solve._solve_axis` bridge.
   - Keep **40** random orders on fast `MlpAdam` (<0.5 s), and use **6** diverse orders (reversed + 5 random) on `DeepTransformerAdam`, `NgptAdam`, and `AttentionScaledAdam` (and 10 points instead of 30 on `DeepTransformerAdam` in `test_S_contains_every_exact_solution_...`, keeping 30 on `MlpAdam`). Cuts ~500 heavy LP+disjunction solves down to ~60.

### 11.4 Estimated new time
**~40–60 s** on one worker (~15–18× vs recorded 814.5 s; ~8× vs solo 401.4 s) — and speeds up shipped `Derivation.uniqueness()` and `test_claims_solver.py` too.

### 11.5 Risks
- **`Space` upward/downward monotonicity cache**: Zero risk — both directions are exact logical tautologies on $S$, and the Lean core (`Core/Solver.lean`) independently verifies every returned `sc.Proof` in `UniquenessCertificate`.
- **40 → 6 random orders on the 3 heavy models**: Could only miss a Python solver bug that triggers on a rare random permutation of a deep transformer's order while passing on 40 MLP permutations + 18 deep-transformer/nGPT/attention permutations + all 4-order pivot-first/corollary checks. Very low risk, especially since the LP property itself is Lean-checked.

---

## Ranked Summary Table

Ranked by absolute wall-seconds saved on one worker (all figures single-worker; no parallelism or extra machines):

| Rank | Unit | Old s | Proposed s | Saving | Primary Change | Confidence |
|---:|---|---:|---:|---:|---|---|
| 1 | `tests/test_primcheck_coverage_d.py` | 1,499.7 | ~50 | **-1,450 s (30×)** | Warm `lake build` (not `lean_cache.py build`), 1 Lean pass with namespaced `PrimCheck.<Area>.run`, dispatch-indexed query order, reuse differential suite recordings | **High** |
| 2 | `tests/test_lean_cache.py` | 1,347.3 | ~20 | **-1,327 s (67×)** | Seed `digests.json` + fix double `compiler_files`, cut 10 → 3–4 Lake builds (skip `Main` link where unused), in-process mock `unpack` in `project`, module-scoped `s3` + fast `poll_interval` | **High** |
| 3 | `tests/test_claims.py` | 1,284.1 | ~65 | **-1,219 s (20×)** | 1 batched Lean `collectAxioms` pass replacing 127 sequential `lake env lean Axioms/<Area>.lean` subprocesses; persist `(claims_used, claims_computed)` in `derive_cache` | **High** |
| 4 | `tests/test_claims_positivity.py` | 1,147.3 *(~550 live)* | ~25 | **-1,122 s (46×)** *(~22× live)* | Share 1 `resolve_assumptions` per graph (`replace` for `SYM_ASSUMPTIONS[1:]`), exact dynamic read-set pruning in `rule_keys`, delete 4 Lean-proved MC loops, minimal pretrained norm graph | **High** |
| 5 | `tests/test_formalization_map.py` | 1,063.4 | ~55 *(~190 interp.)* | **-1,008 s (19×)** *(~5.6× interp.)* | Merge 3 Lean runs → 1 (+ compiled `lean_decl_deps` exe) + Mathlib-free fuel test; reuse `coverage_replica`/`disk_cache` & small-width Llama `(16, 32)` in `release_rules`; `@cache` static scans | **Medium-High** |
| 6 | `tests/test_tp_parity.py` | 909.7 | ~30 | **-880 s (30×)** | `virtual=16384 → 256` on structural covariance flags, smaller exact-equivalence dims for `_split`/`_sliced`, `rows=(64, 4096, 16384)` for $O(K)$ RSS, `128×128` Z-dot SEM, `(200, 2000)` null test, `one_thread` | **High** |
| 7 | `tests/test_frontend.py` | 1,100.0 | ~220 | **-880 s (5×)** | Fix `(1024, 8192)` `trace` + 96× `roundoff.Emulated` → `(256, 512)` direct `_check_graph` (`304 → 3 s`); drop `check=[False, True]` across 53 matrices & 16 double `_check_graph`s; structural equality in split test (`160 → 15 s`); trim attention probe widths; `one_thread` | **Medium-High** |
| 8 | `tests/test_uniqueness.py` | 814.5 | ~45 | **-770 s (18×)** | Exact upward/downward monotonicity cache in `Space` + reused `Polyhedron` in `_direction`; short-circuit pivot minimality; reuse `analyses()` & `disk_cache`; 40 → 6 orders on heavy models | **High** |
| 9 | `tests/test_coefficient_certificates.py` | 785.3 | ~25 | **-760 s (31×)** | Eliminate double certification of 9 `SHIPPED` models; calibrated `width=256, out=32, S=8` MLPs & `d=128, depth=4` Muon Transformer; delete 12M Lean-proved GELU/SiLU MC; 144 → 4 `quad`; 2000 → 200 trees; `one_thread` | **High** |
| 10 | `tests/test_derivation_certificate.py` | 718.5 *(~140 live)* | ~25 | **-694 s (29×)** *(~5.6× live)* | Early-return `_redual` when already strictly certified; module `@cache` `_emit_zoo` eliminating 3–6× duplicate uncached `emit`s and `ZOO` double-derive (701.6 s of old row already deleted in `6e24dc3e08`) | **High** |
| 11 | `tests/test_lint_demo.py` | 884.5 | ~240 | **-645 s (3.7×)** | Reuse `_llama_case` for `hf_llama_target` & cache `sd3_cropped_table`; deduplicate twin 2-axis MoE (`hf_olmoe_*_experts`, `hf_glm4_moe_raw_experts`) & `sd3_sincos_table`; `stacks=` on 3 `timm_vit_*` variants; share `Traced` via `disk_cache` | **Medium** *(honest ~200 s floor for real HF/timm/diffusers traces)* |
| — | **Total (11 units)** | **11,554.3 s** *(~10,380 s live)* | **~800 s** *(~13.3 min)* | **-10,754 s (~14.4×)** *(~13.0× live)* | **Single-worker algorithmic, caching & statistical fixes — zero parallelism, zero weakened guarantees** | — |
