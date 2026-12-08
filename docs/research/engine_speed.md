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
  (2.9k of 5.7k evaluations repeated); both memos restart at a bound (an unsettled sweep keyed new entries per pass).
- DeepSeek V4 reduced, Adam 3x Muon (task 103): its coupled derivation floats crossed inits that fail at the returned
  rules, so `_derive` retries with them held, and those shares oscillate (4 propagations, ~20-30 s each) to the
  operator-norm fallback; Muon settles in two steps. Inherent; the restarted iterations' repeats are now reused
  (210 -> ~182 CPU-s). The rest is flat: HiGHS solves ~20 %, the parametric atlas ~25 %, rule evaluation ~25 %.
- Small graphs (task 103): `_couplings` 30-60 % of each derivation (sampled-fallback ray solves 26 % of `_solve`, the
  atlas 19 %), HiGHS ~12 % (~0.2 ms a solve; warm starts may change the vertex); conformance cases ~83 % derivation.
- Test-process costs found (task 103): fx's patch table grown by recompiles, leaked torch thread counts, GC walking
  earlier modules' survivors (~9 %), AST trees retained while parsing the repository (GC 70 % of `test_select.Graph`).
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
- `--changed-since` selects nearly every file for an engine edit (imports inside functions).
- Harness: `_SharedCopies` detects changes one container level deep; the real `--shard` command line is run on one
  shard per selection (the rest through `select_shard`).

## Derivation cost against distinct structure (design, 2026-12-08)

Measured on master 2808cff with the verified core on a 4-core VM. Probes live on `cl-derive-scaling-probe` (never
merged); the raw numbers are in the PR that added this section. "Clean" means uninstrumented wall seconds. Shares come
from instrumented runs, which are about 2x slower.

### What grows

- **Depth, heads, experts and groups do not grow the graph.**
  - A stream is one representative block plus its earliest-layer reading (`earliest_layer`); the trace builds depth 1
    and 2 only.
  - Heads, experts and groups are dims with exponents. DeepSeek-V4.1's graph is 281 ops at 4, 8 and 16 experts, and
    its derivation takes the same time at 4 and at 8.
  - Only unrolled layers grow the graph.
- **Ops grow cost about linearly, more with attention.**

  | graph (Adam) | ops | clean s |
  |---|---|---|
  | unrolled MLP, 2/4/8/16/32 layers | 8-98 | 0.3 / 0.5 / 0.8-1.0 / 1.6-1.9 / 3.3-3.5 |
  | unrolled transformer, 1/2/4/8 layers | 18-123 | 1.2 / 2.2 / 5.4-6.0 / 15.3-15.6 |
  | collapsed stack, K distinct kinds (1/2/4/6/8/12) | 14-78 | 1.3-1.7 / 1.6-2.0 / 2.9-3.2 / 4.6-8.3 / 6.0-12.2 / 10-13.6 |
  | the same stack, K copies of one kind | 9-64 | 0.8 / 1.2-1.5 / 2.3 / 3.5-7.0 / 4.6-9.8 / 7-9 |

  Repeating one kind costs about as much as distinct kinds of the same size: nothing is shared across equal blocks.
  Peak memory stays flat (136-149 MB for the MLP, 810-860 MB once torch is loaded).
- **The coupled axes grow cost steeply, through the size of the largest sampled component.** The 4-block stack
  (31 ops), coupled clean s by axes:

  | width | +depth | +heads | +positions | +ffn | +positions+heads | +positions+ffn |
  |---|---|---|---|---|---|---|
  | 2.3-2.6 | 3.4-3.7 | 3.7-4.2 | 7.1 | 9.2-9.4 | 87.6 | 1494 (3.4 GB) |

  The 4-axis set with ffn costs 3.4 s at K=1, 56.5 s at K=2 and 1494 s at K=4.
- **Replicas** (clean): DeepSeek-V4.1 Adam full takes 255 s (1.8 GB). Kimi K3 HyperP full takes 2143 s (7.4 GB). With
  1, 2 and all KDA layers, Kimi takes 436 s (2.9 GB), 615 s (4.8 GB) and 2143 s.

### Where the time goes (instrumented, inclusive)

| | DeepSeek-V4.1 Adam (533 s) | Kimi K3 HyperP (2009 s, light) |
|---|---|---|
| `_couplings` | 195 s: 27 ray evaluations 88 s, `_components` 32, explore 35 | 991 s: 145 evaluations 473 s |
| `_sampled_readers` | 152 s (28 %) | inside `_solve_axis` |
| HiGHS | 44 s, 14,707 LPs, 37 per `_solve_axis` | 935 s (47 %), 401,073 LPs, 300 per `_solve_axis` |
| `size_eps` / `built_parts` | 34 / 23 s | |
| sampled components | (experts, granularity, width): budget exhausted, held | the same, 155 rays, 12 composed rules |

Kimi's superlinear growth with KDA layers is the number of LPs per axis solve: 31 at 1 layer, 61.5 at 2 and 300 at all.
These come from the desiderata's case-split search (`_enforce`), one cold LP per node and lexicographic stage.

### Where the rays come from; the exact fallback condition

`_couplings` groups axes by the pair diagonals that leave the per-axis product. For each component of k ≥ 2 axes it
tries a certified atlas of the lexicographic LP over the cone (`_cone_family`, `explore`). It falls back to sampled
rays when any of these holds:

1. **Pins not linear on the cone.** A face changes their support, or `pins(1,..,1) != sum of the face pins` (attained
   stream changes, floated inits, `free_axes` multipliers).
2. **Budget exhausted.** `explore` uses up `PARAMETRIC_REGION_BUDGET` (256 work units, 512 with floated inits).
3. **Uncertified.** `AtlasUncertified` is raised with floated inits. Without floated inits it raises instead.
4. **No envelope.** `atlas_envelope` cannot render a regional map (an `Envelope` is a min of maxes).
5. **Desiderata off the atlas.** The desiderata moved an axis or diagonal solution off the stability-only atlas
   (`_off_atlas`).

If the inits floated and no atlas results, the inits are held and the component is regrouped.

A sampled component evaluates `_rays(k, (1, 2, 4))` interior rays, each with 2k finite-difference neighbours (h = 1/8),
plus boundary rays and joint rays. That is 27 solves at k=2, 145 at k=3, 635 at k=4 and 2501 at k=5; neighbours are
79-84 % of them. Each solve is an LP plus a whole-graph evaluation on a `Graph.along` copy.

Every sampled component measured here falls back through (2), and raising the budget does not help. On the 2-block,
4-axis stack:
- at 2048 units, the explorer returns "invalid explored symbolic atlas: active piece is not guarded throughout the
  region" (inits floated, so the component is sampled);
- at 16384 units, the held family raises `AtlasUncertified` and the derivation fails.

The budget therefore hides an explorer defect on symbolic (envelope) bounds. The maps it would return are two-piece
mins.

**Are the exponents piecewise-linear in the ray? Yes, under one condition.**
- **The LP part.** It is a homogeneous parametric LP, so its lexicographic optimum is piecewise linear and degree-1
  homogeneous in the rates. The sampler already assumes this: `_rays` normalises by gcd.
- **The evaluation part.** It is piecewise linear on the arrangement of the comparisons its rules make, provided every
  read is a sign test of a homogeneous linear form.
- **The residual.** Reads of constants, of `Mono.value` and counts at concrete ratios, and of text break this. These
  are exactly the reads `exponents.swept` refuses (`NotUniform`).

### Sweep redundancy

| | DeepSeek | Kimi 1 KDA | Kimi 2 KDA |
|---|---|---|---|
| op visits whose inputs equal the previous pass's | 64 % (172k / 271k) | 88 % | 92 % (102k / 111k) |
| forward rules (no memo) repeating a same-shaped op at the same inputs | 94 % of 242k | | 99.5 % of 218k |
| computed delta rules repeating one | 81 % of 97k (641k calls, 85 % memo hits) | | 98.6 % of 146k |

"Same-shaped" means the same kind, attrs and operand positions, with digits stripped from names. A worklist would skip
the 64-92 %. A memo keyed on content would skip the repeats, which are about 13 % of DeepSeek's instrumented time.

### (a) Exact per-derivation algorithms

Each one replaces work, never a rule: the rules run on the same inputs, or their recorded effects replay (`rule_memo`).

1. **Pieces from the ray's certificate, not finite differences.**
   - In the interior of its optimal basis region, the lexicographic solution at a ray is affine in the rates, and the
     exact basis (`exact_dual`) gives that map. Reading it replaces the 2k neighbour solves of every interior ray.
   - It finds the same pieces wherever the difference found one.
   - What changes: at a ray whose neighbours sit across a kink (a degenerate basis, or a desiderata verdict flipping
     within h), the difference reads no piece, but the basis reads an adjacent one. That piece is only a candidate: the
     envelope must still reproduce it on every sample, so the returned rule moves only where the samples admit it.
   - Diff the grid and replicas before landing; a changed rule is a finding.
2. **Content-keyed rule memo.**
   - `rule_memo` keys ops by identity, so `Graph.along` copies and identical layers never share.
   - Keyed by content instead (kind, exact attrs, operand positions, exponent values), it replays across copies, rays
     and sweeps, and covers the unmemoised forward rules.
   - Byte-identical, provided replay is.
3. **Worklist sweeps and incremental readers.**
   - A pass revisits only the ops whose operands, stream state, deviations or parameter scales changed since their last
     visit, and replays the rest's effects in op order. Byte-identical by construction.
   - The same machinery makes `_sampled_readers` incremental (28 % of DeepSeek): moving one sampled rule re-evaluates
     only what its parameter reaches.
4. **Case-split LP reuse.**
   - Each node of `_enforce`'s search solves its stages cold (Kimi: 300 LPs per axis solve).
   - Memoise nodes by their exact row set, and prune a branch whose relaxation is already dominated. Warm starts are
     ruled out, since they can return another optimal vertex (P0.12).
   - Byte-identical if node order and tie-breaks are kept.
5. **Exact parametric couplings.** This replaces sampling wherever it holds. In order:
   - Fix the explorer defect above. Then restrict the family to the lexicographic stages up to the last candidate and
     the rows connected to them, so the budget counts the candidates' regions rather than every variable's.
   - Put the desiderata's case splits into the family as disjunctions.
   - Evaluate the graph once per region, with scales as affine forms in the rates and no `Graph.along` copy. Each
     comparison becomes an exact feasibility question on the region; an undecided comparison splits the region. A
     non-homogeneous read raises (as `swept` does), and that component keeps sampling.
   - Output: the exact envelope. It differs from today's only where the samples missed a piece, where today's envelope
     is wrong. Solves drop from (2k+1)·|rays| to the number of regions.

### (b) Compositional summaries

**What a summary is.**
- It is the derivation of a canonical block: a stream's representative block, or a subgraph between cut tensors, with
  names replaced by positions.
- Its key is its content hash plus its boundary state: operand scales and changes, the gradient seeds at its outputs,
  the stream state and deviations it reads, the depth factor, the earliest-layer state, and the assumption fields its
  rules read.

**What a summary carries.**
- Per-op forward, change and gradient terms, as piecewise-linear maps of the boundary state.
- Its LP rows and order segments, with their provenance.
- Its replayable logs, `stated` and `regime_reads`, so `Derivation.stated` is the union of the summaries used plus the
  global analyses.
- A summary with an unreplayable log is not reused.

**Where compositionality breaks.**
- **The LP.** The lexicographic order runs upstream-first over the whole graph, and the desiderata read the whole
  evaluated graph, so the solve stays global.
- **Gradients.** A block's gradient depends on everything downstream, so a summary is a two-sided map.
- **The residual stream.** It is a fixed point over all writers: summaries supply monotone write maps, and
  `_least_fixed_point` stays global.
- **Depth.** It enters as two boundary states.
- **Whole-graph analyses.** Copies and deviations, unattained paths, built shares, crossovers, `size_eps`, liveness
  and absorption stay global over the composed results.

**Where the reuse is.** Within a model it is identical layers. Across models it needs equal boundary exponents, which
differ per optimizer. Most of the evaluation reuse comes from (a)2 without restructuring. Summaries add LP-row and
cross-model reuse, and are worth building only once (c) exists.

### (c) Persistent derivation cache

**Key.**
- The canonical graph: ops in order with kind, exact attrs, operand positions, dims, params, streams, uses, batch,
  positions and `stated`. Names are kept, because rules are by name.
- The assumptions, the optimizer descriptor, `init_independent_of` and `init`, as `rule_memo._exact` keys. Anything
  that cannot be keyed is not cached.

**Value.** The `Derivation`, pickled with its graph replaced by a reference to the caller's equal graph. The graph does
not pickle today, so making it pickle is the first piece of work.

**Manifest.** Recorded on a miss; each entry is (what, hash of it now). The entries are:
- **Code run.** Every engine code object run (`sys.monitoring` PY_START, disabled after its first event, re-armed per
  derivation), hashed with its nested constants.
- **Names read.** Every name such code loads, resolved through `__globals__` and module attributes to its binding and
  its defining top-level statement.
- **Class families.** For each class that owns a method that ran: the namespace keys of its MRO and of every engine
  subclass, so an override added anywhere in the family misses.
- **Native libraries.** The verified core's hash and availability, and the highspy, numpy and Python versions.

A primitive's rule module enters only through the code that runs and the names read. A change to a primitive therefore
misses only the graphs that contain it.

**Hit.** The key is stored and every manifest entry's live hash equals the recorded one. A monkeypatched function, a
planted constant or a moved override therefore misses.

**Bypass (neither read nor written).**
- Any engine module global or class attribute differs by identity from its import-time snapshot (`tests/patching.py`,
  monkeypatch, registry edits).
- An engine `ContextVar` is not at its default on entry.
- Engine code calls code outside the hashed tree.

Entries are written only from a fresh interpreter, whose process caches are empty.

**Why a hit is sound, and how a wrong hit is ruled out.**
- A derivation is a deterministic function of its key, the code it ran, the bindings and data it read, and the native
  libraries. `tensor_engine` reads no clocks, and its budgets count work.
- The equality is checked by test, not taken on argument. A canary plants each kind of change (function body, constant,
  class attribute, added override, shadowing def, primitive rule) in every engine file a golden derivation names. It
  checks that a manifest hit re-derives byte-identically and that a miss is reported.
- Release verification runs `--no-cache` and fails on any difference from the cached bytes.
- Determinism is a precondition, checked, not assumed. On the 2- and 4-block 4-axis stacks, the clean run, the run
  with the typed memo off and the run with every rule memo off produce byte-identical outputs (4 blocks: 1415-1557 s
  with memos, 1830 s without). A faulty first probe instrument changed the 4-block verdicts (cause not isolated),
  so the canary must also cover the manifest recorder itself.

**Store.** One object per key digest, holding the manifest and the value, in the R2 bucket `tools/lean_cache.py` uses,
with its credentials. Entries expire by age. Without credentials, the store is a local directory.

**Measured hit rate.** On the 25 grid graphs (Adam), against the last 150 master commits that touch `tensor_engine/`
(2026-11-22 to 12-08; 159 of 366 master commits touched it):
- The manifest keeps 44 % of (commit, derivation) pairs valid.
- 58 commits invalidate none. 79 invalidate all: 50 change a function every derivation runs (40 in `solve.py`), and 29
  change module-level definitions every derivation reads.
- Executed code alone would keep 43-47 %, but it is unsound: 85 pairs changed a module-level definition the derivation
  read without running its file.
- Per master commit, about 0.57 + 0.43 × 0.44 ≈ 76 % of derivations are skipped.

### (d) Test policy and projection

**Policy.**
- **Per change:** every golden compares, and only derivations whose manifest misses re-derive. Tests that patch rules
  bypass the cache and run as today.
- **Release and integration trains:** `--no-cache` over the full set, plus the canary.

**Projection.** Today's suite is about 2,670 CPU-min (`tests/file_times.json`: fast 1,073, slow 1,485, lean 59,
release 51). At least 510 of those are derivation-bound: replicas 246, the derivation grid 50, the rule-findings grid
24, the behaviour dump 20 and conformance about 170.
- At 10x the models (derivation work x10), the suite is about 7,260 CPU-min (2.7x today).
- With (c), at today's 76 % skip rate, it is about 2,160 + 0.24 × 5,100 ≈ 3,380 (1.3x today).
- With (a)1-4 on top, each multi-axis derivation is about 1.5-2x cheaper, giving about 2,900.

### Ranking (value per effort)

| item | value | size |
|---|---|---|
| (c) cache | 76 % of derivations skipped per master commit; a seen model is free for users | M: manifest recorder, canary, store, `Derivation` pickling |
| (a)2 content-keyed memo | ~13 % of DeepSeek, more on identical layers | S |
| (a)1 certificate pieces | 79-84 % of a sampled component's solves | S |
| (a)4 case-split LP reuse | Kimi K3's 47 % in HiGHS | S-M |
| (a)3 worklist and incremental readers | readers 28 % of DeepSeek; visits 64-92 % unchanged | M |
| (a)5 exact parametric couplings | removes sampling where reads are homogeneous; the explorer fix is a correctness item regardless | L |
| (b) summaries | LP-row and cross-model reuse, after (c) | XL |

**Build first:** (c)'s manifest recorder and canary, since they are the soundness-critical part. Alongside them, (a)2
and (a)1 as two small byte-identical PRs. File the explorer defect now: raising the budget fails a derivation.

## Engine speed (roadmap, 2026-11-05)

Task 52 follow-up: the rulecheck branch-coverage tests that failed in the combined fast tier were
diagnosed as corpus-build timeouts (> 900 s under load), not isolation; #87's once-per-session parallel corpus should
fix them: confirm on a fast tier. Task 66's brief named the remaining targets as per-stage exact duals,
`test_lipschitz` and tp jvp / vjp.
