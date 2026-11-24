# cost: what one kappa replica costs at B = 1, P = 32 (arm (d) release pairs), and what refuses

Piece `cost` (designated heavy runner). Every number below is **numerical** (a wall-clock / RSS measurement on this
shared 4-core 15 GB VM) or **extrapolated** (labelled, with the measured points it rests on). Nothing here is a
constant of any certificate.

Scripts and raw logs: `/home/user/Tensor-Engine/results/pro_answers/HARD_kappa_certificate.d/cost/`
(`replica_cost.py` driver, `chain{1,2,3}.sh` run lists with `chain*.status` exit codes, one `<code>_<model>_<group>_v<w>[_mfK].log/.json`
per run, `summarize.py` table, `pyspy_dense_v16_initfwd.txt` profile).

## 0. Which PRs are in the checkout

- Checkout `36fae2e` (master). **None of #435, #437, #440 is merged** (`git log --grep` empty; GitHub: all three
  `open`, base `36fae2e`).
  - #435 head `claude/arm-d-kappa-estimate-1iq8gu` (`1e86ce7`).
  - #437 head `claude/optimize-shortconv-limit-kappa-sbwy73` (`cf7de07`).
  - #440 head `claude/gdn-arm-d-selection-noise-wka7l4` (`0fe4ec4`). It is stacked on #437, so its head = master + #437 + #440.
- Measured code:
  - `pr440_*` runs: the #440 head, in worktree `S/wt440` (master + #437 + #440). This is the primary target.
  - `master_*`: one run on the checkout itself.
  - `ref10bb_*`: one run on `10bb50f`, the master ancestor the P410 referee branch forked from.
  - The givens' referee timings (14 s / dense replica at v4) and #437/#440's timings were taken on #430's head
    (`035cf35`, not an ancestor of master; map F1), so they are not directly comparable.

## 1. Driver

`replica_cost.py` follows the referee's `saturation_probe.py`. It runs `tp.kappa._run` once: seed 0, pilot step
(`step=None`, so 2 pilot forwards + c = 0 + 4 stencil forwards = 7 stepped forwards), B = 1, P = 32, Adam, the
config's betas. It uses the same `probe` batches and the same `rules`, freezing every other group (`replace(rule, lr=None)`).

It wraps the following, all without changing them:
- `LimitModel.forward`, `backward` and `step`: wall time, CPU time, RSS and 1-minute load at each phase.
- `LimitModel._run` per op: forward seconds, split into ops downstream of the group's parameter tensor and the rest
  (the "trunk").
- `_Line.forward`: logs c. `--max-forwards K` stops after K stepped forwards and is used for timing only.
- A 0.2 s RSS watchdog that kills the run at 10 GB.

Group names are the frozen matches in `arm_d_inputs.json`: `tok.weight`, `norm.weight`, `out.weight` (the same in
dense, gdn and kda). The driver uses 3 BLAS threads, but CPU/wall is about 1.0–1.4, so a replica effectively uses one core.

**Caveat: contention.** Other workers shared the VM, with load 2–8 on 4 cores. Every phase line records `load1`.
- Reference runs: dense v8, v16 and v32 (`*_mf*`) and gdn v8 ran at load about 2.1–2.6.
- Contended runs: gdn v4 (load 7–8, and also the first GDN process: its 352 s build and 446 s init forward are **not
  used**), dense norm/tok v32 and gdn v32 (load 4–7).
- The VM rebooted once mid-piece (usage-limit pause).

## 2. Measurements (numerical)

Times are wall seconds (CPU seconds in brackets where contended). "init" is the step-0 forward; "trunk / down" is its
split. "fwd1" is one stepped forward. "RSS" is the resident size after the phase. "peak" is the whole process, whose
early peak of about 6–7 GB is the model derivation in `graph_model`, not the replica.

| run (code, model, group, virtual) | build model | init (trunk / down) | backward | stepped fwds | replica-phase RSS | peak | status |
|---|---|---|---|---|---|---|---|
| master dense out v4 (full) | 19.7 | 41.9 (35.8 / 6.1) | 43.5 | 7 × 33–38 | 2.4 GB (4.9 in bwd) | 6.8 | **ran**: row (a_h, b_h, a_h/2, b_h/2) = (5.611, 0.3346, 5.611, 0.3346), h = 8.73e-4, reach 0, radial (0, 0); stated: joint buffer law, fixed-eps particles |
| ref10bb dense out v4 (mf1) | 40.1* | 62.2 (56.2 / 6.0)* | 109* | 47.9* | 2.2 GB (bwd peak 9.94) | 9.9 | timing only |
| pr440 dense out v8 (mf2) | 12.5 | 43.3 (37.4 / 5.9) | 35.0 | 39.8, 37.0 | 2.6 GB | 6.4 | timing only |
| pr440 dense out v16 (mf1) | 13.0 | 44.9 (39.4 / 5.5) | 36.3 | 41.2 | 3.8 GB | 6.4 | timing only |
| pr440 dense out v32 (mf1) | 13.1 | 51.1 (44.4 / 6.7) | 40.9 | 41.2 | 6.5 GB | 6.9 | timing only |
| pr440 dense out v32 (full) | 15.0 | 69.6* | 100.8* | — | 6.5 GB | 6.6 | **killed by the kernel OOM killer** (exit 137) at the first stepped forward: machine-wide pressure from other workers |
| pr440 dense norm v32 (mf1) | 71.4* | 82.5* (74.5 / 8.1) | 122.7* | 68.1* | 6.5 GB | 6.9 | timing only (2 downstream ops) |
| pr440 dense tok v32 (mf1) | 57.0* | 144.7* (all downstream) | > cap | — | > 10 GB | 10.0 | **over the 10 GB cap in the backward** |
| pr440 dense out v64 (mf1) | 11.8 | > cap | — | — | > 10.15 GB | 10.15 | **over the 10 GB cap in the init forward** (89 s in) |
| pr440 gdn out v4 (full, cut at 1500 s) | 352* | 446* | 399* | 50, 41, 44, 42 (+ 5th started) | 2.4 GB | 5.8 | 25-min cap after 5 stepped forwards. The c = ±h stencil forwards passed `_admissible`: **no R3 refusal** for `out.weight` |
| pr440 gdn out v8 (mf1) | 16.6 | 47.7 (40.8 / 6.9) | 81.6 | 48.0 | 3.1 GB | 7.2 | timing only |
| pr440 gdn out v32 (mf1) | 177* | 606 [787 cpu] (597 / 8.6)* | 561 [1024 cpu]* | not reached | 8.0 GB | 8.1 | **25-min cap before the first stepped forward** |
| pr440 kda out v8 (mf1) | 194* | **1228 [1660 cpu]** (1179 / 48.7) | not reached | — | 4.8 GB | 5.5 | **25-min cap right after the init forward** |

`*` marks a contended run (load 3.8–7.5).

Further observations, all numerical:
- **Readout overhead.** Beyond the forward itself, each stepped forward costs about 9–10 s of readout work
  (`_logits` plus `_halves`, which evaluates the readout op once per particle half). The dense v32 replica therefore
  assembles as L ≈ 8 s (LimitModel construction) + init 51 + backward 41 + 7 × (41 + 9.5) ≈ **455 s ≈ 7.5 min**
  (extrapolated from the mf1 phases). It matches the one full run, 416 s at v4 on master.
- **Dense time is nearly flat in width from 4 to 32.** The init forward goes 42 → 43 → 45 → 51 s. The cost is Python
  and series overhead: `pyspy_dense_v16_initfwd.txt` puts about 40 % in `Linear.limit → LimitModel.param →
  fixed_map / Tape.linear_map` and 26 % in `Reshape.limit`.
- **Dense memory is linear in width:** replica RSS 2.4 / 2.6 / 3.8 / 6.5 GB at v4 / 8 / 16 / 32, so about 0.14 GB per
  unit of virtual width. v64 died at 10.15 GB inside the init forward. **Extrapolated:** about 11 GB at v64 and
  about 20 GB at v128.
- **GDN grows steeply in width.** From v8 to v32 the init forward grows ×12.7 wall and ×13.6 CPU, a width exponent of
  about 1.8–1.9; the backward grows ×6.9 wall and ×10.7 CPU. Replica RSS goes 3.1 → 8.0 GB, about 0.2 GB per unit of
  width; **extrapolated** to about 14.5 GB at v64 and about 27 GB at v128.
- **KDA is about 25× GDN at v8** (init forward 1228 s against 48 s). A py-spy sample sits in `Linear.limit →
  Tape.bilinear → series.bilinear`, with `Layout.collapsed` / `Parity.__iter__` overhead.
- **No master regression, but an unexplained gap to the published numbers.**
  - Master and `10bb50f` cost the same order at dense v4 (init 42 s against 62 s under load 3.8).
  - The referee's 14 s per replica at v4 B = 3, #437's GDN V/2 init forward of 26 s, and #440's of 75 s were all taken
    on #430's head or measured elsewhere.
  - Here GDN v32's init forward is 606 s wall. Contention explains at most about ×2.
  - The ×8–20 gap between master/#440 and those published numbers is **unexplained**. It is the first thing to check
    before pricing a production run.

## 3. Refusals and blockers at B = 1, P = 32 (what was reached)

| model / group | v4 | v8 | v32 | v64 | v128 |
|---|---|---|---|---|---|
| dense out.weight | ran (row above) | phases ok | phases ok; full run OOM-killed by the kernel (shared VM) | > 10 GB in the init forward | not attempted (about 20 GB extrapolated) |
| dense norm.weight | — | — | phases ok | not attempted (≈ 11 GB extrapolated) | not attempted |
| dense tok.weight | — | — | **> 10 GB in the backward** | not attempted | not attempted |
| gdn out.weight | 5 / 7 forwards, no refusal (time cap) | phases ok | time cap before the 1st stepped forward | not attempted (about 14.5 GB, about 5 h per replica extrapolated) | not attempted |
| gdn norm / tok | not reached | not reached | not reached (time budget) | — | — |
| kda out.weight | — | time cap after the init forward | not attempted (init forward about 4 h extrapolated) | — | — |
| kda norm / tok | not reached | — | — | — | — |

- **Engine refusals.** No `LimitRefusal` was raised in any run reached: dense `out.weight` v4 complete, and GDN
  `out.weight` v4 through both ±h admissibility checks.
- **Resource blockers.** Every other blocker is time or memory.
- **Not reached.** The complete replica row was obtained only for dense `out.weight` at v4. The R3 smooth-region
  refusal #440 reports for GDN is on a trunk group (`wq`). For `out.weight`, `smooth_reach` was 0 (the trunk does
  not move), as expected.

## 4. Pricing a full certified run (extrapolated from §2)

Per-replica seconds used (single job, about one core):
- **dense:** v32 455 s (assembled from measured phases), v64 ≈ 560 s, v128 ≈ 700 s. That assumes +25 % per width
  doubling; the measured growth is +13 % from 16 to 32.
- **gdn:** v32 ≈ 5,400 s. That is the measured init (606 s) and backward (561 s) plus 7 × about 610 s for the stepped
  forwards, taking stepped ≈ init as measured at v8. v64 ≈ ×3.5 and v128 ≈ ×12.2 (width exponent 1.8).
- **kda:** v8 ≈ 3 h (init forward 1228 s × about 9 passes); v32/v64/v128 ≈ ×12.2 / ×43 / ×149 of that. This is the
  weakest extrapolation: one phase at one width.

One replica-triple, i.e. widths (32, 64, 128) for one seed: dense ≈ 0.47 h, gdn ≈ 25 h, kda ≈ 610 h.

Single-stream hours for a full certified run of 3 groups × 3 widths × R replicas per model:

| R | dense (3 groups) | gdn (3 groups) | kda (3 groups) | total |
|---|---|---|---|---|
| 132 | 188 h | 9,900 h | 242,000 h | ≈ 252,000 h |
| 160 | 228 h | 12,000 h | 293,000 h | ≈ 306,000 h |
| 256 | 365 h | 19,200 h | 469,000 h | ≈ 489,000 h |

Per group, divide by 3: for example `out.weight` alone at R = 160 is dense 76 h, gdn 4,000 h, kda 98,000 h. Role
makes little difference for dense `out` and `norm` (measured within contention noise); `tok.weight` costs more memory
(over 10 GB at v32).

**Boxes.**
- **4-core, 15 GB box:** infeasible at the target widths on memory, not time. Dense v64 exceeds 10 GB, v128 needs
  about 20 GB, and gdn v64 about 14.5 GB. At v32, at most two dense jobs fit, and one was OOM-killed next to light
  neighbours. So no certified run at V = 64 on this box.
- **64-core node:** about one core per job, so concurrency is limited by RAM. Assuming 512 GB (an assumption, not a
  spec), v128 jobs at about 20–27 GB allow about 18–25 concurrent.
  - dense, 3 groups, R = 160: about 9–12 h of wall.
  - gdn: about 670 h (about 4 weeks).
  - kda: about 16,000 h (about 2 years).
  - **Only the dense side is affordable** on current code.

## 5. What is shared, and the forward-only certificate for `out.weight` / `norm.weight`

- **One init forward can serve all three groups.**
  - Code reading: `_stepped` (kappa.py:465-510) draws the init from `seed` and builds `classes` from the targets and
    `transform_of(...).linear`, which is the same for all three groups under Adam.
  - Its other inputs (rules with lr=None for the frozen groups) do not enter the step-0 forward.
  - The backward could also be shared, with all three groups unfrozen, though #440's pruning then skips less.
  - **Saving: small** — about 11 % (init) + 9 % (backward) of a dense or gdn replica for 2 of 3 groups. 70–80 % of a
    replica is the 7 stepped forwards, which are group-specific.
- **Trunk replay is avoidable for frozen-trunk roles** (measured). For `out.weight` (1 downstream op) and `norm.weight`
  (2), each stepped forward replays the whole trunk with frozen values:
  - dense v32: 44.4 of 51.1 s of the forward is trunk (87 %); for norm, 74.5 of 82.5 s (90 %);
  - gdn v8: 40.8 of 47.7 s (86 %);
  - kda v8: 1179 of 1228 s (96 %).
- **The backward is avoidable too.** It transposes every trunk matrix (35–41 s dense, 82 s gdn v8, 561 s gdn v32),
  although the `out.weight` and `norm.weight` gradients need only readout-local quantities.
- **Forward-only replica (extrapolated, a design, not shipped code):** LimitModel construction + one init forward +
  O(1) readout evaluations at about 6–9 s each. The step is affine in c for `out.weight`; the measured rows at h and
  h/2 coincide exactly, matching Astra.
  - Per replica: dense v32 ≈ 75 s (against 455 s), gdn v32 ≈ 640 s (against 5,400 s), kda v8 ≈ 1,270 s (against
    about 3 h).
  - With one init forward serving both `out` and `norm`, the certified run of those two roles costs, at R = 160:
    dense ≈ 12 h, gdn ≈ 475 h, kda ≈ 11,000 h single-stream. That is about ×13–25 cheaper than the full replica path.
  - `tok.weight` needs the trunk (all 107 / 137 / 143 ops are downstream) and gets no such saving.
- **What still dominates:** for gdn and kda, the init forward alone (width exponent about 1.8) and its memory at
  v64/v128. A forward-only design makes dense trivial and gdn feasible on a node in days. It does not make kda feasible
  without speeding up its mixer's limit (`Linear.limit` / `series.bilinear` in KDA's blocks).

## 6. Not reached / open

- The complete replica row was measured only at dense `out.weight` v4, on master. No full replica ran at v ≥ 8.
- Not run at all, for time: gdn `norm`/`tok`, kda `norm`/`tok`, kda v32, any v128, and v64 under a larger memory cap.
- gdn v32's stepped forwards were not reached; their cost is taken equal to the init forward, as measured at v8.
- The ×8–20 gap between these timings and #437/#440's published GDN numbers is unexplained (§2).
- Side finding: `DataLaw.zipf` (assumptions.py:1967) computes `math.fsum(weights)` inside the generator, which is
  O(K²): about 20 s per call at K = 50304, once per model build. It does not affect the estimand.
