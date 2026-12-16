# Engine and test speed: open work (todo P0.12)

Targets 5 / 15 / 5 min on 4 cores, no file over 3 min; task 66 left the full suite at 47 min, fast at 16 min,
Lean differential at 0.5 min (`docs/done.md` "Test runtime, part 2"). CPU-bound; the profile and estimates are in
PR #115.

## P0.12 Open work
Task 89's derivation-golden profile: `_couplings` 54 % inclusive (`parametric_explore` 19 %, `certified` 21 %), the
desiderata split 17 %, `_sweep` 16 %, rule evaluation 15 %. Fast tier −3 %, derivation golden −5 %, DeepSeek SP 60 s
(master: killed at 10 GB after 29 min).
- `_couplings`: the largest derive cost, not yet profiled finely.
- Measured, not merged: rule closures (~1 %: the 15 % is the `Mono` / claim arithmetic rules call); a HiGHS model per
  case split (~1 %; warm starts can return another optimal vertex, which steers the split); superset pruning (fires on
  0 of 8075 nodes).
- Done: one-shot LPs share a per-thread `Highs`; the solver evaluates each solution once per `rule_memo` scope
  (2.9k of 5.7k evaluations repeated); both memos restart at one memory bound, `MAX_KEYS` (an unsettled sweep keys
  new entries per pass). Its peak memory: HDiT 665 MB, DeepSeek V4.1 dual 1.91 GB (1.85 at a 256-entry `once` bound,
  which emptied that memo every pass: 1.6x slower HDiT, 1.8x Kimi K3 HyperP), Kimi K3 HyperP 4.2 GB.
- DeepSeek V4 reduced, Adam 3x Muon (task 103): its coupled derivation floats crossed inits that fail at the returned
  rules, so `_derive` retries with them held, and those shares oscillate (4 propagations, ~20-30 s each) to the
  operator-norm fallback; Muon settles in two steps. Inherent; the restarted iterations' repeats are now reused
  (210 -> ~182 CPU-s). The rest is flat: HiGHS solves ~20 %, the parametric atlas ~25 %, rule evaluation ~25 %.
- Small graphs (task 103): `_couplings` 30-60 % of each derivation (sampled-fallback ray solves 26 % of `_solve`, the
  atlas 19 %), HiGHS ~12 % (~0.2 ms a solve; warm starts may change the vertex); conformance cases ~83 % derivation.
- Test-process costs found (task 103): fx's patch table grown by recompiles, leaked torch thread counts, GC walking
  earlier modules' survivors (~9 %), AST trees retained while parsing the repository (GC 70 % of the deleted `test_select.Graph`).
- Diverging sweeps stop at a proved constant growth (`solve._constant_growth`, `_jump`). Not covered: `copies.deviations`'
  own sweeps and the gradient / noise stream loops.
- Derivation memo: unsound as a library cache (tests patch engine rules; `derive` writes ContextVars).
- The rulecheck corpus build (~900-1000 CPU-s) and `helper_only[contains]` (a witness search that can't succeed).
- Files over 3 min (task 89 full suite, summed durations under `-n 4`), each measured, none cheap to cut further:
  - fuzzer calibrations, one test each (`fuzz_gate` 1535 s: two calibration runs; `fuzz_clocks`, `fuzz`, `fuzz_optim`);
  - statistics at their powered seed counts (`conformance` 805, `lipschitz` 497, `rank_regime_measured` 370,
    `claims_blocks` 249);
  - real shell / subprocess runs (`release_slurm`, `release_dryrun`); DeepSeek derivations (`release_stage1` /
    `train`, the replica files: one or two 70-120 s derivations each, already shared);
  - `rule_findings_grid` (35 derivations, half patched), `behaviour_dump` (the golden), `routing` (flat).
- `coord_check_axes`, `hdit_jupiter`, `damping_regime`: HDiT and replica derivation time (the items above).
- Harness: `_SharedCopies` detects changes one container level deep; the sharded run (deleted since) was exercised on one
  shard per selection.

## Derivation cost against distinct structure (design, 2026-12-08)

Measured on master 2808cff with the verified core, 4-core VM. Probes and every raw `RESULT` line (`probe/raw/`, never
merged): branch `cl-derive-scaling-probe` at 9ad22680f10c6c512b7ac8ad28568b227af81075. Clean = uninstrumented wall s;
shares come from instrumented runs (~2x slower). Repeat runs of one case differ by up to 2x (stack K=6: 4.6 and 8.3 s).

### What grows

- **Not depth, heads, experts or groups.** A stream is one representative block plus `earliest_layer`; the trace builds
  depth 1 and 2. DeepSeek-V4.1 traces to 281 ops with the experts axis based at 4, 8 and 16; clean derivation 255 s
  at 4, 195 s at 16.
- **Ops: about linear** (clean s, Adam): unrolled MLP 2-32 layers (8-98 ops) 0.3-3.5; unrolled transformer 1-8 layers
  (18-123 ops) 1.2-15.6; collapsed stack of K = 1-12 distinct kinds (14-78 ops) 1.3-13.6, K copies of one kind 0.8-9.
  Equal blocks share nothing. Memory flat (810-860 MB with torch).
- **Coupled axes: steep**, through the largest sampled component. 4-block stack (31 ops): width 2.3-2.6, +depth
  3.4-3.7, +heads 3.7-4.2, +positions 7.1, +ffn 9.2-9.4, +positions+heads 87.6, +positions+ffn 1415-1557 (3.4 GB);
  the last at K = 1 / 2: 3.4 / 56.5.
- **Replicas** (clean): DeepSeek-V4.1 Adam 255 s (1.8 GB); Kimi K3 HyperP with 1 / 2 / all KDA layers 436 s (2.9 GB) /
  615 s (4.8 GB) / 2143 s (7.4 GB).

### Where the time goes (instrumented)

DeepSeek (533 s): `_couplings` 195 s (27 ray evaluations 88 s), `_sampled_readers` 152 s, HiGHS 44 s (14,707 LPs,
37 per `_solve_axis`), `size_eps` 34 s, `built_parts` 23 s. Kimi K3 (2009 s): HiGHS 935 s, 401,073 LPs, 300 per
`_solve_axis` (31 and 61.5 at 1 and 2 KDA layers): `_enforce`'s case-split search solves every node cold. Both sample
the (experts, granularity, width) component after its atlas budget runs out. Sweeps: 64 % (DeepSeek) to 92 % (Kimi 2
KDA) of op visits have the previous pass's inputs; content-equal repeats of computed rules are ~10 % of DeepSeek.

### Rays and the fallback

Per component of k ≥ 2 coupled axes, `_couplings` tries a certified atlas of the lexicographic LP over the cone
(`_cone_family`, `explore`) and samples rays when: (1) the pins are not linear on the cone (a face changes their
support, or `pins(1,..,1)` is not the sum of the face pins); (2) `explore` exhausts `PARAMETRIC_REGION_BUDGET` (256,
512 with floated inits); (3) `AtlasUncertified` with floated inits (held inits: it propagates and the derivation
fails); (4) no `Envelope` renders the regional map; (5) the desiderata moved a solution off the atlas (`_off_atlas`).
Sampling costs `_rays(k, (1, 2, 4))` interior rays (5 / 19 / 65 / 211 at k = 2-5) with 2k neighbours each, plus the
`_rays(k, (0, 1, 2))` boundary rays not already sampled (2 / 12 / 50 / 180): 27 / 145 / 635 / 2501 solves, counted by
`_rays`, not measured. A variable coupled in several groups adds `_rays(n, (1, 2))` joint rays over their n axes
(3 / 7 / 15 / 31). Neighbours are 79-84 %. Each solve is an
LP and a whole-graph evaluation on a `Graph.along` copy. Every measured fallback is (2); the explorer defect behind it
is todo "Symbolic explorer".

**Conjecture: the exponents are piecewise linear in the ray.** The LP part is a parametric LP, but its lexicographic
optimum is piecewise linear only where each stage's optimum is unique or the tie-break is; the evaluation part is
piecewise linear only if every read is a sign test of a homogeneous linear form, and reads of integers, `Fraction`s,
`min`/`max` of scales or `Mono.value` are not refused outside `_SWEPT` (`NotUniform` is raised only there). Test:
evaluate at random rays on `Graph.along` and compare with the envelope.

### (a) Exact per-derivation algorithms

1. **Certificate pieces.** Read the affine map on each sampled ray's optimal basis (`exact_dual`) in place of its 2k
   finite-difference neighbours. Same pieces wherever a difference found one; at a kink the basis offers an adjacent
   piece, still checked against every sample, so a rule moves only where the samples admit it. Diff grid and replicas.
2. **Content-keyed rule memo.** Key `rule_memo` by op content (kind, exact attrs, operand positions, exponents), not
   identity, so `Graph.along` copies, rays and identical layers share; memoise forward rules. Byte-identical if
   replay is; today's memo is: the 2- and 4-block 4-axis stacks give identical bytes with it on, typed-only off, or off.
3. **Worklist sweeps.** Revisit only ops whose inputs changed; replay the rest. Same for `_sampled_readers`.
4. **Case-split LP reuse.** Memoise `_enforce` nodes by exact row set; keep node order and tie-breaks (no warm starts:
   they change the vertex, P0.12).
5. **Exact parametric couplings**, after the explorer fix: region-parametric evaluation with the desiderata's splits
   in the family; a non-homogeneous read raises and that component keeps sampling. Changes only rules where sampling
   missed a piece.

### (b) Compositional summaries

A per-block summary must carry two-sided gradient maps, its LP rows, stream write maps and depth boundary states, while
the LP, stream fixed point and whole-graph analyses stay global. Most of its reuse is (a)2's; build only after (c).

### (c) Persistent derivation cache

- **Key**: canonical graph (ops with kind, exact attrs, operand positions, dims, params, streams, names), assumptions,
  optimizer descriptor, `init_independent_of`, `init`; unkeyable means uncached. Only successful derivations are
  stored; a failure (`AtlasUncertified`, infeasible, `RecursionError`, memory) never is. A key holds several manifests
  (one per environment that derived it); a hit needs one to match in full.
- **Manifest** (recorded on a miss; anything a channel cannot hash, such as a closure, a torch module or a
  `ContextVar`, makes the entry miss, never skipped):
  - code run (`sys.monitoring` PY_START) with nested constants; a changed method name read anywhere misses (overrides);
  - every module or class attribute loaded, hashed by content (deep: in-place mutation and registry additions from any
    module miss);
  - definitions of classes whose instances are in the value, and of `<string>` code (dataclass / namedtuple methods);
  - files and directories the derive path reads, wherever they live (inside `tensor_engine/` too: rule JSON,
    generated data), by content: audit events `open`, `ctypes.dlopen`, `os.listdir`, `os.scandir`, `import`;
  - binaries by content, not version: every shared object mapped into the process after derive (`/proc/self/maps`),
    which covers what the dynamic loader brings in without an audit event: the compiled Lean core, HiGHS, the BLAS;
  - interpreter (version, implementation, bytecode magic), platform, arch, `sys.flags.optimize`, versions of every
    module in `sys.modules`, HiGHS and BLAS thread counts, and the CPU dispatch level torch and numpy report;
  - environment keys read: `os.environ` is replaced by a recording mapping during derive (today it sees
    `TE_CORE_LOG`); only each key's value hash is stored, never the value.
  - native-read environment (C `getenv` bypasses the mapping): every variable prefixed `OMP_`, `OPENBLAS_`, `MKL_`,
    `GOTO_`, `KMP_`, `HIGHS_`, by value hash.
  Where `/proc/self/maps` cannot be read (non-Linux, the Windows execution-golden machine, restricted containers) the
  cache is off: the conservative path.
  `PYTHONHASHSEED` must be pinned (the cache is off otherwise, since string-set iteration order would differ per run
  and no hit could be trusted); the seed is part of the manifest.
  Assumed, and tested only by the gate below: no ordering by `id()` or address on the derive path (a lint forbids
  `id()` there outside memo keys; identity-hashed set iteration is not linted). The derive path reads no clock
  (`validate.py`'s worker timeouts use `time.monotonic`, outside `derive`). A patched engine global or a non-default
  engine `ContextVar` bypasses the cache.
- **Value**: a non-executable canonical encoding of the `Derivation` (no pickle), decoded by a closed type table.
  Shared R2 entries are written only by CI and signed; readers verify the signature.
- **Privacy**: lookup is local by default. A shared-store lookup for a model outside the repository is opt-in, since
  even the key hash identifies the model; a user's graph is never uploaded.
- **Acceptance gate** (before any test uses the cache):
  1. planted faults (`tests/plants/`), deterministic, each a planted case that must miss beside a clean case that
     must hit: a mutated data file under `tensor_engine/`; a swapped core `.so`; a changed `os.environ` key the engine
     reads; a different `PYTHONHASHSEED`; a changed BLAS thread count; an unhashable value (a closure, a `ContextVar`
     set non-default); an unreadable maps file; a changed `MKL_CBWR` or `OPENBLAS_CORETYPE`;
  2. regression layer: history replay over the 142 commits of the measured window that touch `tensor_engine/`,
     `formal/` or packaging, where every derivation whose manifest hits at a commit is re-derived there in a fresh
     process and must be byte-identical; and mutation testing, with mutants sampled only where a derivation's
     manifest records nothing (a recorded mutant always misses) from 9,203 engine functions and 4,122 module-level
     assignments (a grid derivation runs 1,500-2,300 functions). 200 (mutant, derivation) pairs at ~16 s each (the
     derivation grid's 50 CPU-min over its 185 cases) cost ≈ 53 CPU-min; every one must re-derive byte-identically.
     With no failure, a channel that wrongly hits on ≥ 1.5 % of such pairs is excluded at 95 % (rule of three).
  Release verification runs `--no-cache` and fails on any difference.
- **Measured hit rate**, an upper bound: the static probe (`probe/hitrate.py`) sees code and module-level names, not
  module versions, contents, environment or data files. 323 first-parent master commits 2026-11-22..2808cff; commits
  touching `formal/`, a non-`.py` engine file or packaging (42) invalidate everything; 100 touch engine `.py`.
  - 25 grid graphs: valid after 64-65 % of commits; of the 100, 71 invalidate all, 5 some.
  - 2 replicas (DeepSeek-V4.1 Adam, Kimi K3 1 KDA HyperP): 63 %; 78 and 77 of the 100 invalidate them.

### (d) Test policy and projection

Per change, goldens compare and only manifest misses re-derive; rule-patching tests bypass. Trains run `--no-cache` plus
the gate. Suite today ~2,670 CPU-min (`tests/file_times.json`), ≥ 510 derivation-bound (replicas 246, grids 74,
behaviour 20, conformance ~170). At 10x the models: ~7,260; with (c), re-deriving 37 % of the replicas' 2,460 and 35 %
of the other 2,640: ~4,000 at best (1.5x today; the rates are upper bounds). (a)'s gains are unmeasured until built.

### Ranking (value per effort)

| item | value | size |
|---|---|---|
| (c) cache with its gate | up to 63-65 % of derivations skipped per master commit; a seen model free | M |
| (a)2 content-keyed memo | ~10 % of DeepSeek, more on equal layers | S |
| (a)4 case-split LP reuse | Kimi K3's 47 % in HiGHS | S-M |
| (a)1 certificate pieces | 79-84 % of a sampled component's solves | S |
| (a)3 worklist | readers 28 % of DeepSeek; 64-92 % of visits unchanged | M |
| (a)5 exact couplings | removes sampling where reads are homogeneous | L |
| (b) summaries | after (c) | XL |

Build first: (c)'s manifest recorder with its acceptance gate, then (a)2 and (a)4.

## Engine speed (roadmap, 2026-11-05)

Task 52 follow-up: the rulecheck branch-coverage tests that failed in the combined fast tier were
diagnosed as corpus-build timeouts (> 900 s under load), not isolation; #87's once-per-session parallel corpus should
fix them: confirm on a fast tier. Task 66's brief named the remaining targets as per-stage exact duals,
`test_lipschitz` and tp jvp / vjp.
