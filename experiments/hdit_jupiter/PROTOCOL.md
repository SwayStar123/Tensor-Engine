# JUPITER transfer on HDiT along four independent axes: pre-registration

Written before any stage ran and never edited after its first stage runs; later changes go in the change log at the
end, each with its reason, and no criterion is edited after a run. The code is `experiments/hdit_jupiter/` on top of
`experiments/hdit_transfer.py`; nothing here has run on a GPU yet.

## Question and method

The CPU pre-registration (`experiments/hdit_transfer_preregistration.md`) applies **verbatim**: the question, the model
and task (HDiT on CIFAR-10 epsilon-prediction, its splits, batches keyed by (seed, step)), the three arms and their
matched policies, the nine sweeps with their axes, arms and coordinates, lr grids and seeds (half-octave grids of 7,
extensions and shifts, seeds 2 and 3 at the best point and its neighbours), the optimum and drift-slope fits, the
transfer comparison, the overall rule (all nine engine verdicts pass), "a failure is a finding", and the known limits.
The verdicts are the calibrated tests of "Verdicts and seeds", which replaced the CPU registration's range rules (its
change log, 2026-11-06). Schedule and analysis are the CPU code (`stage.py` calls its pure schedule; `analyze` and
`plot` are its commands): nothing is reimplemented. This file states only what differs.

## What differs

| | CPU | here | why |
|---|---|---|---|
| proxy (wo, wm, lo, lm) | 32, 64, 1, 1 | 256, 512, 4, 4 | TP5 states a minimum scale for transfer with example values (`docs/papers/tp5.md`:62, TP5.tex:626: "e.g." width 256, depth 4, batch 32, sequence 128, 5000 steps). The proxy meets them on every axis except the middle level's 64 tokens (< 128; the outer level has 256). The below-proxy conditions (x = -1: `wo` 128, `w` (128, 256)) do not meet the width example; they are reported with and without, as on the CPU |
| conditions | wo 16-128, wm 32-256, depths 1-4 | wo 128-1024, wm 256-2048, depth 4-16 per stack; same coordinates x, so same table shape | targets are 2 doublings above the proxy, 3 doublings of span with the below-proxy condition, as the CPU gate 2.1. A third doubling is limited by cost, about 4x per added doubling of a width axis at the wide end (FLOPs ~ width^2: `wo` 2048 is 6100 s per run against 1700, `w` (2048, 4096) 9200 against 2400). Memory rules out only `wo` 2048 and `w` (an estimated 79 and 108 GiB at batch 128, over the smoke gate's 80); `wm` 4096 (39.5 GiB) and depth 32 (73 GiB) fit, and the batch could be split exactly by accumulation, which is not implemented |
| steps, batch | 300, 32 | 5000, 128 | steps: TP5's minimum; batch 128 = 640k samples, 13.5 epochs of the 47500 training images (fresh noise each step), against 0.2 epoch on the CPU; warmup is 2% = 100 steps |
| lr grid centre | log2 lr = -9 | -10 | a centre only; SP's optimum falls with width and a longer run favours a smaller lr; extensions (capped as on the CPU) cover a miss and are in the worst-case budget |
| precision | fp32 | fp32 parameters, optimizer states and loss; matmuls in TF32 (`torch.set_float32_matmul_precision("high")`, `Protocol.matmul`); no autocast, no `torch.compile` | the claim is about lr transfer, so no bf16 rounding of updates enters it |
| device | CPU | `Protocol.device = "cuda"`, one GPU per run | init is drawn on the CPU and moved, so a seed gives the same init as on the CPU path; each (seed, step) batch is drawn on the host and moved, so batches equal the CPU's |
| budget rule | load-factor drops of muP / baseline seeds | none: `budget.json` records no load factor (`null`) and no drops, every arm runs seeds 1-3 | the drops are a wall-time allowance on a shared CPU box, keyed to its measured seconds; here the cost is the table below |
| claim seeds | fixed: seeds 1-3 (as the budget gives), κ from seeds 2-3 | κ's sequential looks, then seeds 2..n+1 at every claim point (`Protocol.sequential`) | the power rule; "Verdicts and seeds" |
| engine depth bases | 1 (= the proxy) | 1; the proxy is at depth 4 | the frontend traces one block per stack; see "The engine at this proxy" |
| execution | one pool of workers | Slurm array of nodes, 4 slots (one GPU each) per node, each slot runs its runs one after the other | no internet and no shared memory between nodes |

## Verdicts and seeds

`experiments/verdicts.py`, as in the release PROTOCOL's "Paired verdicts"; h = ½ octave.

- **Engine verdict** per sweep: the optimum is determined at every condition and the drift slope is shown within ±τ
  by `drift_fixed` (TOST, each side at 0.05, a weighted line fit whose weight 1/(1 + 12d²/h²) tracks each vertex's
  variance, d its offset from its parabola's centre grid point; SE from the weighted residuals). τ = h/(2D), D the doublings from the
  proxy to the sweep's target along each grown axis (2 for every sweep: τ = 0.125 octave per doubling): a drift within
  τ costs at most the grid's own Δ at the target. With 3 or 4 conditions the test has 1 or 2 df (t = 6.31 / 2.92);
  six of the nine sweeps have 3. A failure reads **drifts** (the slope shown past ±τ) or **unshown** (determined, but
  neither shown fixed nor shown drifting: no evidence either way) or undetermined; the overall rule (all nine pass)
  is False on any of them, and its report lists the unshown sweeps apart.
- **Expected power** (`python -m experiments.optimum_power`, `hdit_power`: the shipped `hf_transfer` path (grid centred
  on the previous condition, shifts, extensions, edge = undetermined, `arm_stats`, `engine_verdict`) on synthetic
  per-condition losses at the sweeps' coordinates, τ = 0.125, 3 seeds, 4000 draws; r = σ/(κh²) as in the release
  PROTOCOL, σ the shift-free run noise, the per-seed shift sd σ): P(pass) at r = 0.25 / 0.5 / 1, with 3 conditions (1 df)
  and 4 (2 df):

  | | r = 0.25 | r = 0.5 | r = 1 |
  |---|---|---|---|
  | size, slope +τ / −τ, 3 conditions | 0.053 / 0.055 | 0.041 / 0.043 | 0.028 / 0.021 |
  | size, slope +τ / −τ, 4 conditions | 0.058 / 0.047 | 0.048 / 0.052 | 0.032 / 0.031 |
  | power, slope 0, 3 / 4 conditions | 0.29 / 0.82 | 0.08 / 0.24 | 0.03 / 0.05 |
  | mutant, slope 2τ, 3 / 4 conditions | 0.000 / 0.000 | 0.007 / 0.000 | 0.011 / 0.004 |

  (Seed 0, the default run; `--seed 1` reruns it independently: worst size 0.059.) The worst size is 0.058, ≈ 2.4
  binomial SE (0.0034 at 4000 draws) above 0.05, at r = 0.25 with 4 conditions. P(all nine sweeps
  pass | engine fixed), the per-sweep power rates multiplied (six sweeps have 3 conditions, three have 4; independent
  draws, whereas the real sweeps share the proxy's runs): 3e-4 at r = 0.25, 4e-9 at r = 0.5, 6e-14 at r = 1. The
  overall rule is calibrated but almost never passes at these noise levels, and most single sweeps end unshown, not
  drifts. The decision is the user's (more conditions per sweep, or a pooled SE across sweeps).
- **Informative:** SP's slope shown negative (`drift_negative`, 0.05). **Gate 2.1:** the engine verdict and SP
  informative. A drifts or undetermined engine failure reads as an engine finding if μP passes the engine verdict, finite-size
  first if μP's slope is shown past ±τ, else unread; an unshown failure reads unshown (no evidence, not a finding: the
  registered "μP passes and the engine fails" needs a failure the data show).
- **Claims** (test loss at the target): runs paired by seed. A seed sets the init draw and the data generator's key,
  so two arms' same-seed runs see the same batches; their init draws differ in scale, so the pairing is partial.
  "Matches": TOST (`equivalent`); "not worse": non-inferiority (`non_inferior`); both at Δ. Level: 0.05 given Δ;
  ≤ 0.10 overall (Δ's bound holds at 0.95). The drift verdict's level: nominal 0.05, measured ≤ 0.059 (above).
- **Δ** = κ_lcb h²/8 from the Engine's proxy val curve at seed 1's best grid point ± 1, without seed 1 (the chooser).
  κ is the mean of the seeds' second differences (a per-seed shift or tilt cancels in each), its lower bound their t
  interval, taken at looks 1-5 of 4, 8, 16, 32, 64 seeds besides seed 1 (look 1 = seeds 2-5), each look at
  0.05 / 5 (Bonferroni), until a bound is positive and within 1/√2 of its estimate or the last is in; Δ uses the largest
  positive bound walked (`verdicts.walk`). Seeds 4.. run at those three lrs in the "looks" phase, after the sweeps. No
  positive bound after the last look: Δ undetermined, the claims untested, no transfer phase.
- **n:** the power rule (`seed_count`: TOST power ≥ 0.95 at a true difference 0) at the spread √2·max(σ̂_Engine,
  σ̂_SP), σ̂ the across-seed sd pooled over the proxy anchor's three lrs (`verdicts.pooled_spread`): SP's seeds 1-3, the
  Engine's every seed walked there (seeds 1..1+s of the last look). Every claim's two points (transfer and tuned
  rows) run seeds 2..n+1 in the transfer phase: a tuned point's best was chosen with seed 1's grid and the seed-mean,
  so seed 1 (whose own loss chose the grid's points) is left out of the claims, as of κ (winner's curse); seeds 2-3
  also entered the choice (a residual selection, not removed). Fits and optima keep seeds 1-3.
- **Cost:** the budget table counts 2-3 transfer runs per arm and no looks (the claims' seeds 2..n+1 are the same count). The looks add at most 186 Engine proxy runs
  (15.2 GPU-h at 294 s). n can be large (release PROTOCOL, "Noise floor and power"), so the driver stops before the
  transfer phase until `$HDIT_OUT/ACCEPT_SEEDS` holds n; the stop reason gives n, the runs and their GPU-hours.

## Stages

- **S, smoke** (`smoke.sh`, then `stage smoke-report`; `--init` refuses unless every gate passed). Two short jobs:
  - *Memory and speed:* a 12-step probe of the engine arm at the proxy and at each sweep's target (10 points).
    Gate: peak memory <= 80 GiB at every one. If one exceeds it, the batch is halved to 64 for the whole plan (before
    `--init`, change log) and the smoke directory is deleted and re-run.
  - *GPU path = CPU path:* the CPU proxy (32, 64, 1, 1), 30 steps, batch 32, `matmul = "highest"`, seed 1, lr grid
    point -18, SP and Engine, on one GPU and on the CPU of the same node. Gate: val and test loss agree within a
    relative 1e-4. Why: the two paths share the init (drawn on the CPU) and the batches, so only float summation
    order differs. Calibration, measured on the CPU and not on this hardware: the same runs at 1 and 4 threads
    differ by at most 4e-8 relative, while seeds 1 and 2 (other init and batches) differ by 3.5e-4 (val 0.79419 vs
    0.79447), so 1e-4 is 2500 times the summation noise and a third of the seed effect that a wrong batch or
    device mix-up would at least produce.
  - *Requeue* (release gate 1b.3's analogue): 12 SP runs of 3000 steps in one slot, submitted with `--time=00:11:00`, so
    pack.sbatch's `--signal=B:USR1@600` fires 60 s in. Gate: the slot stopped at least once (`stops.jsonl`) and every
    run was executed exactly once (`executions.jsonl`) with its file present: the element requeued, skipped the
    finished runs and finished the rest.
  - *Time scale:* the largest probed step time over the registered table's (at least 1). It sizes node counts and
    time limits only (see Budget), and goes in the change log with the pin; it is no statistical input.
- **P / sweeps / looks / T:** the CPU order: proxy seed-1 grids, then every sweep's schedule, κ's looks, then the
  claims' points, each phase complete before the next. A round is every point the schedule currently asks for; its runs
  are spread over at most 8 nodes, longest-estimated first, about 3 h of estimated work per slot. A noise-free synthetic
  replay of the registered schedule took 5 rounds (proxy, three sweep rounds, transfer); every grid extension, seed
  shift or condition that waits on an undetermined centre adds a round, so expect 5-10, each waiting in the queue.
- **A, analysis:** `analyze.sh` writes `summary.md` and the plots from the run files. A sweep with missing runs is
  listed as incomplete.
- **Failures:** a run that diverges is loss = infinity, as on the CPU. A run that crashes or is killed by the time limit
  leaves no file and is scheduled again next round; a point scheduled 3 times without a file stops the driver
  (`stage/STOPPED`; `stage.sh --reset` after a fix, the round log is kept). A round enters the log only after its
  array job was submitted, so a failed `sbatch` costs no attempt.

## Engine commit

`stage.sh --init` derives the engine once on the login node, writes `engine.txt` (as the CPU's: rule table, stated
assumptions, coupled entries, base init stds, derived factors, unchecked joint optimality) and `pin.json` (HEAD commit and
the hash of the `tensor_engine/` files on disk, committed or not: `hf_transfer.tree_hash`). Every job carries the pinned
hash and `execute_job` refuses a worker whose hash differs, as the CPU pool's does; each slot also re-derives and refuses
an `engine.txt` that differs; the analysis refuses mixed trees. The sweep runs on the commit the CPU sweep ran on (task 48
items 1-3), unless the CPU result changes a rule, in which case the new commit is used and the change log says so. Before
the first round the change log records that commit, the tree hash, the sha256 of `engine.txt` and the smoke time scale,
and the engine-vs-muP differences are rechecked against that table; this recording is manual (nothing reads the
change log). The slots' derivations equal the login node's `engine.txt` only if torch's RNG and the architecture
agree (the base init stds are sample statistics); a mismatch refuses the run, it never runs unpinned.

## The engine at this proxy

The CPU text "every engine group's lr factor, eps, decay and beta equal the base values at the proxy" holds there because
its proxy depths are 1, the depth bases. Here the proxy is at depth 4 and the engine's depth bases stay 1 (one block
per stack is traced), so at the proxy each depth ratio is 4: the depth-dependent groups' lr, eps and decay are the rules'
values at that ratio, not the base values (checked: the real derivation's proxy lr factors differ from the base, and
equal it at depth 1). The registered reading: the engine's base lr is the constant at the trace base (depth 1), the proxy
grid tunes it with the proxy's depth factors applied, and every other condition applies the same rules at its own ratios.
SP and muP have no depth rules, so the proxy is their base point.

## Budget

Per run: seconds = steps x step + 20, step = 3 B F / (494e12 x 0.15) + 0.002 x (2 lo + lm); F = 2 lo L(wo, 256) +
lm L(wm, 64) + 4 x 256 x 12 wo + 4 x 64 x 4 wo wm (forward FLOPs per image); L(d, t) = 26 t d^2 + 4 t^2 d (qkv, out,
up, down matmuls and attention; norms and elementwise ops are left to the MFU). 494 TF is the GH200's TF32 dense peak, 15%
an assumed MFU (head dim 16 attention and unfused elementwise ops), 2 ms an assumed eager launch time per layer. Memory
is 4 x 35 x B x tokens x width x layers bytes of activations plus 16 bytes per parameter (assumed 35 saved floats per
token, layer and unit of width). Runs per (arm, condition) other than the proxy: 14 typical (8 seed-1 + 6 seeds 2-3),
27 worst (15 + 2 + 10, every extension and shift cap hit); 2 / 3 transfer runs per arm at the target. The proxy runs once
for SP and Engine (muP reuses SP's). Contingency is the worst-case column. GPU-h is work (runs x estimated seconds), not billed node-hours: a node bills
all 4 GPUs for the whole job, including each slot process's startup (the engine derivation, about 110 s, and the data
load, once per slot per round) and any idle slot.

| stage | target (wo, wm, lo, lm) | s/run at target | est. GiB | typical GPU-h | worst GPU-h |
|---|---|---|---|---|---|
| proxy | 256, 512, 4, 4 | 294 | 11 | 2.3 | 4.4 |
| wo | 1024, 512, 4, 4 | 1703 | 39 | 32.0 | 60.6 |
| wm | 256, 2048, 4, 4 | 985 | 21 | 21.2 | 40.2 |
| lo | 256, 512, 16, 4 | 847 | 38 | 11.2 | 21.3 |
| lm | 256, 512, 4, 16 | 552 | 18 | 7.9 | 14.9 |
| w | 1024, 2048, 4, 4 | 2425 | 49 | 42.9 | 81.1 |
| l | 256, 512, 16, 16 | 1105 | 45 | 14.2 | 26.9 |
| wo_lm | 1024, 512, 4, 16 | 1961 | 46 | 22.6 | 42.7 |
| wm_lo | 256, 2048, 16, 4 | 1538 | 47 | 18.5 | 34.9 |
| wm_lm | 256, 2048, 4, 16 | 3286 | 57 | 34.3 | 64.6 |
| **total** | | | | **207.2** | **391.6** |

`python -m experiments.hdit_jupiter.budget` prints the table; a test checks it against this file. The table is an
unvalidated estimate and is never edited. Node counts and time limits use the smoke time scale times its seconds
(scheduling constants, `stage.py`): a node's limit is min(12 h, 3 x its slowest slot's estimate + 20 min), and the driver
stops if a single run does not fit 3 times over. Slurm's USR1 arrives 600 s before the limit; runs are not
checkpointed, so a limit kill loses the in-flight run and a requeue resumes at run granularity (the lost run restarts at
step 0); a killed run is scheduled again by the next round. Wall time is set by the
queue; the longest single run is 55 min at scale 1 (wm_lm target).

## Known limits, stated now

The CPU limits stand (head dim 16 everywhere, global attention, `check=False` trace, 1-D decay removed, the outer
width x depth product verified only along each factor). Also: two levels of 16 x 16 and 8 x 8 tokens at 32 x 32 (no
higher resolution); targets 4x the proxy, not further; TF32 and GPU nondeterminism make a re-run of a lost run differ
slightly from the original; the budget's MFU, launch and memory constants are assumptions that the smoke stage checks
but does not change; eager AdamW with one group per tensor (96-180 groups) adds launch time that deep conditions feel.

## Running (JUPITER login node, repository root)

```
export ACCOUNT=... RELEASE_ROOT=... RELEASE_VENV=$SCRATCH/...
bash experiments/release/slurm/setup_env.sh              # wheels, from the login node
bash experiments/hdit_jupiter/slurm/stage_data.sh        # CIFAR-10, checksummed, under $RELEASE_ROOT/hdit_jupiter/data
bash experiments/hdit_jupiter/slurm/smoke.sh             # stage S: two jobs; derives twice on the login node (~4 min)
"$RELEASE_VENV/bin/python" -m experiments.hdit_jupiter.stage smoke-report --root $RELEASE_ROOT/hdit_jupiter/smoke
bash experiments/hdit_jupiter/slurm/stage.sh --init --dry-run    # pins; derives; shows round 1
# record commit, tensor_engine tree hash, sha256 of engine.txt and the time scale in the change log below, commit
bash experiments/hdit_jupiter/slurm/stage.sh             # submits round 1 and chains the rest
# at the stop before the transfer phase: review n and its GPU-hours ("Verdicts and seeds"), then
printf '<n>\n' > "$HDIT_OUT/ACCEPT_SEEDS" && bash experiments/hdit_jupiter/slurm/stage.sh --reset
bash experiments/hdit_jupiter/slurm/analyze.sh           # when stage.sh reports done
```

`stage.sh` is idempotent and re-runnable; it refuses to submit while the last round's job is listed by `squeue` and
stops if `squeue` fails. It submits `experiments/release/slurm/pack.sbatch` (4 GPUs, requeue, USR1 600 s before the
limit: no new run starts, the element requeues and skips finished runs) and a follow-up job on the development
partition that runs it again when the round ends (`stage/follow-<id>.log`; a failing follow-up writes `stage/ALERT`).
After a stop (`stage/STOPPED`) and a fix, `stage.sh --reset`. After a change of batch or protocol, delete the smoke
directory and the results directory (their `protocol.json` refuses the new protocol).

## Change log

- Before any stage ran: written.
- Before any stage ran (2026-11-06, task 84): verdicts, Δ and seed counts are the calibrated tests ("Verdicts and
  seeds"), replacing the CPU registration's range rules. The CPU results in findings were judged under the range rule;
  this bundle is registered with the calibrated tests before any run. The engine verdict's failures read drifts or
  unshown, and the test's expected power at these sweeps is stated (low at 3 conditions).
- Before any stage ran (2026-11-06, task 84): the drift fit is weighted by each vertex's offset from its parabola's
  centre point (equal weights had made the TOST anti-conservative: size 0.062 at r = 0.25, 4 conditions, now ≤ 0.059);
  κ comes from per-seed second differences (df s − 1) at looks of 4, 8, 16, 32, 64 seeds (2 seeds: df 1); tuned
  claim points and, sequentially, every claim point run seeds 2..n+1, not seed 1. The expected-power table is
  recalibrated.
