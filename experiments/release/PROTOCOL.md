# Release experiment: regular tuning vs engine transfer

Pre-registered: written before any stage ran. Changes after Stage 1a starts are appended to the change log at the end,
each with its reason; gates are never edited after their stage has run.

## Question

Does the engine's coefficient set, with O(1) base constants tuned only on a small proxy, match or beat a baseline
tuned at the target size, on (1) a Llama-style transformer and (2) the DeepSeek-V4.1-Flash replica?

## Models

- **Llama** (`experiments/models/llama.py`): pre-RMSNorm, SwiGLU (hidden 11/4·d: close to Llama's 8/3 and exactly proportional to width), RoPE (base 10⁴),
  GQA with kv heads = heads/4 (SDPA `enable_gqa`), QK-norm (parameter-free per-head RMSNorm),
  untied embeddings, no biases. Head dim 64.
- **DeepSeek** (`experiments/models/deepseek.py`, `DeepSeekV41`): the replica with its fixed sizes raised to release
  values (`Dims`): head dim 64, rotary dim 16, indexer dim 32 × 4 heads, window 128, top-k 64 (encoder) / 128
  (decoder), 2 output groups, 8 experts with k = 2, 4 mHC streams. Depth L = encoder blocks = decoder blocks.
  - The engine traces the dense-dispatch module (every expert computed, `route` selects).
  - Training executes `sparse_moe=True`: only the selected experts run, with the same parameters, the same top-k
    selection, the same weights and the same sum.
  - The frontend's graph check ties the dense module to the traced graph. Every run then checks, before step 0,
    that each MoE module's sparse forward output and parameter gradients equal its dense ones on that run's
    weights (float64, max abs difference ≤ 1e-10 × output scale). The run refuses to start otherwise.
  - The lightning indexer is trained as DeepSeek-V3.2 describes (`docs/papers/deepseek_v32.md` §3). Its loss is the
    KL divergence from the main attention's distribution over the selected compressed keys (summed over heads,
    renormalised, detached) to the softmax of the index scores restricted to the same keys. It is added to the LM
    loss. The indexer's inputs are detached, so the indexer receives only this signal and the rest of the model only
    the LM loss. This is the auxiliary objective the traced graph declares (`keymask.objective`).
  - Deviation from V3.2: there is no dense warm-up phase; the indexer trains jointly from step 0.
  - Training sets `indexer_loss=True`. The trace runs without it, and the logits are identical either way.
- Both models: vocabulary 50304 (GPT-2 BPE, 50257, padded), sequence 1024, bf16 autocast, fp32 master weights and
  optimizer states.

## Data

- Corpus: FineWeb-Edu `sample-100BT` (HuggingFaceFW/fineweb-edu, ODC-By), GPT-2 tokenizer, EOS between documents.
  Shards are uint16 with a SHA-256 manifest.
- Split by crc32(document id) mod 1000: 0 test, 1 val, the rest train.
- Training windows are a seeded affine permutation of fixed 1025-token windows; no window repeats within a run.
- Val (10M tokens) selects every constant. Test (10M tokens) is only reported.

## Arms

| arm | init | per-group lr / eps / wd / betas | tuned |
|---|---|---|---|
| **SP** | every ≥2-D weight N(0, 0.02) (Llama) / N(0, 0.006) (DeepSeek, V3 report); other parameters as constructed | one lr; AdamW β (0.9, 0.95), ε 1e-8, wd 0.1 on ≥2-D weights; grad clip 1.0 | lr at every size |
| **μP** | TP5 Table 3 (Adam), base-width form (`docs/papers/tp5.md`); width-scaled dims found by comparing parameter shapes of two builds (as the `mup` package does); width only | as SP; hidden and output lr ÷ ñ; output init var ÷ ñ (ñ = width / base width) | lr on the proxy only |
| **Engine** | `trace` → `derive_for(…, ADAM)` → `parameterize(…, ADAM, MultiplierFree(), training=TrainingScale.weak_force())`; `Traced.init_` and `Traced.param_groups` (ratios: width, experts, depth, batch, tokens) into `torch.optim.AdamW` | engine per group; base β (0.9, 0.95), ε 1e-8, wd 0.1 at the reference (proxy) point; no clipping (the theory is silent on it) | base lr on the proxy only |

- Every arm uses the same schedule: linear warmup over 2% of steps, then cosine to 10% of peak.
- lr grids are half-octave (×√2).
- An engine run logs the derivation's stated assumptions. It refuses to start if `derivation.issues` is non-empty or
  any rule it uses is `Undetermined`.

## Stages of evidence

Batch B is counted in sequences of 1024 tokens. A "grid" is 7 half-octave lr points, extended by 2 points when the
minimum is at an edge. Seeds: seed 1 runs the full grid; seeds 2 and 3 run the best point and its two neighbours.

| stage | Llama | DeepSeek | arms | shows |
|---|---|---|---|---|
| **W** width | d ∈ {256, 512, 1024, 2048}, L 8 | d ∈ {256, 512, 1024, 2048}, L 2 | all | (a) landscapes vs width |
| **L** depth | L ∈ {4, 8, 16, 32} at d_L | L ∈ {1, 2, 4, 8} at d_L | all | (a) landscapes vs depth |
| **D** duration | proxy at ¼, 1 and 4 × its tokens | — | SP, Engine | duration rule check |
| **P** proxy | d 512, L 8, 20 tok/param, B 128; grid of 9 points × 3 seeds | d 512, L 2, same | SP (= μP at the proxy), Engine | the only tuning of SP-transfer, μP and Engine |
| **T** target | see the budget table; 20 tok/param, B 256 / 512 | see the budget table | all | (b) final loss, (c) tuning compute |

- **W and L** use a fixed B = 256 and fixed tokens D_W per variant, so they test pure width / depth transfer.
- **T:** the engine transfers width, depth, batch and duration at once from P.
- **Target runs:**
  - Engine: 3 seeds at the P optimum.
  - Tuned SP: 5 grid points × 1 seed, centred on the extrapolation of the SP optima in W (a linear fit of log₂ lr*
    vs log₂ non-embedding params), then 2 more seeds at its best point.
  - SP-transfer (P's SP optimum): 1 seed.
  - μP-transfer: 1 seed.
- **β control (pre-registered):** one Engine run at the target, seed 1, identical to the headline Engine run except
  that every group's betas are held at the proxy values (0.9, 0.95). The headline Engine arm keeps the derived
  betas whatever this control shows. The control is reported next to it.

## Deliverables and analysis

- **(a)** Val loss vs log₂ lr per width / depth / duration for each arm.
  - Optimum location: a parabola fit in log₂ lr over the best point ± 1 (seeds averaged).
  - Drift slope per arm: the least-squares slope of the optimum location vs log₂ width (or log₂ depth).
- **(b)** Test loss at the target: Engine (3-seed mean and range) vs tuned SP (3 seeds), SP-transfer, μP-transfer and
  the β control.
- **(c)** Tuning GPU-hours per arm. For the transfer arms this is the P sweep; for tuned SP it is the target sweep.
  Landscapes are evidence, not tuning, and are counted for no arm.
- **Claim rule:** "Engine matches tuned SP" iff the gap between the 3-seed means is within the larger of the two
  3-seed ranges. Otherwise the sign and size of the gap are reported.
- A diverged run counts as loss = ∞.

## Exploratory arm: cross-architecture constants (not part of the headline claim)

**Question.** Can base constants tuned on the Llama proxy be used directly on the DeepSeek proxy? Both use the same
data, tokenizer and tokens per parameter.

**Theory status.** The engine does not imply this. It fixes exponents only.
- Per `docs/research/per_group_constants.md`, each group's O(1) constant is a task statistic of the model on the
  data: its residual-weighted curvature spectrum.
- Those statistics generally differ between architectures, and some DeepSeek groups have no Llama counterpart.
- Pre-registered expectation (H0): the transferred constants lose to DeepSeek's own by more than seed noise, and at
  least one role's optimum shifts by ≥ 1 octave.
- Stated hypothesis (H1, the u-μP intuition): under the unit-scaling gauge (`UnitInit`), the per-role optima are
  closer across the two architectures than under the μP gauge.

Each outcome is informative:
- (b) or (c) within seed noise of (a) is evidence that this pair of tasks shares its constants.
- A gap measures how far constants are architecture-specific, and how much of that one scalar absorbs.

**Roles** come from the traced engine graph, never from names. A parameter's role is read from its engine dims and
rule:
- **in**: fan-in fixed, some other dim width-scaled (an embedding);
- **hidden**: fan-in and fan-out width-scaled, and its lr has no depth factor;
- **write**: as hidden, but its lr carries a negative depth exponent (the parameter writes into the residual stream);
- **out**: fan-in width-scaled, fan-out fixed;
- **vector**: 1-D and width-scaled;
- **other**: no width-scaled dim.

An expert axis counts as fixed. Llama has no "other" parameters, so DeepSeek's "other" groups (mHC α / bias
scalars, fixed indexer tables) have no counterpart and keep multiplier 1, the gauge's base default. DeepSeek's mHC
projections `hc.fn` and `collapse.fn` fall in "out" by their scaling class; this is stated, not adjusted.

**Constants.** Each role r gets an lr multiplier m_r on top of the engine's per-group lr; its default is 1. Every
other base constant (init, ε, wd, betas) stays as in the Engine arm.

**Procedure.** All runs are at the P shapes, P token counts and P batch, in the μP gauge (MultiplierFree), and again
in the unit gauge.
1. Global base lr per architecture: P's grid (μP gauge, already in the plan). For the unit gauge, a 9-point grid
   plus seeds 2 and 3 at its best point.
2. Per-role scans per architecture, at its own global optimum: one coordinate pass over roles in the fixed order in,
   hidden, write, out, vector. Each pass is m_r ∈ {¼, ½, 1, 2, 4}, seed 1, with the roles already scanned held at
   their fitted optima (parabola over the best point ± 1, rounded to half-octaves). The resulting vector m*, plus
   the global optimum, is that architecture's constants. Runs at m* use 3 seeds.
3. Arms on DeepSeek P:
   - (a) DeepSeek's own constants.
   - (b) Llama's global base lr and Llama's m*, applied zero-shot to the matched roles.
   - (c) Llama's m* with the global base lr re-tuned on DeepSeek: a 7-point grid, then seeds 2 and 3 at its best.
   - (a), (b) and the best of (c) use 3 seeds.
   - (d) Theory-converted constants: the recipe of `docs/research/cross_arch_conversion.md` §6, μP gauge only,
     specified below. It is pre-registered here before any exploratory run.
4. Report:
   - the gaps (b − a) and (c − a), with the 3-seed ranges;
   - per role, the optimum shift log₂(m*_DeepSeek / m*_Llama) in octaves;
   - the H1 comparison: the sum over roles of |shift| in each gauge.
5. If (b) or (c) is within the larger 3-seed range of (a), in either gauge, run one DeepSeek target-scale run (T
   shape, seed 1) with the transferred constants, next to the Engine DeepSeek target run. This runs in Stage 3 for
   MEDIUM.

**Arm (d): theory-converted constants** (`docs/research/cross_arch_conversion.md` §2 and §6; its JUPITER statements
are hypotheses). Groups are the engine roles above, split by exposure. A matched group h on DeepSeek gets
c_B,h = c*_A,g · (κ_g / κ_h) · e_h^(1/(α̂+1)) (Theorem S, second form).

The inputs:
- **c*_A,g:** Llama's per-role constants m*, times its global optimum (procedure step 2).
- **α̂:** one global value, from the Llama Engine optima of Stage D at 1× and 4× proxy tokens, using
  c*_T ∝ T^(−α/(α+1)). Its horizon schedule is reported.
- **e_h:** the exposure, k/N for routed experts and 1 otherwise, read from the engine's rule output, never from
  names or configs.
- **κ:** measured on both models at corresponding checkpoints: step 200 of the seed-1 P run at each architecture's
  own global optimum, with the same data order, warm-up, schedule, betas and step index. κ is the directional
  derivative of the logits along the group's unit-constant Adam update direction u_h (taken from the checkpoint's
  optimizer state) on a fixed probe batch of 16 val windows:
  - D(ε) = ‖f(θ + ε u_h) − f(θ)‖ / ε, with ε₀ = 10⁻³ ‖θ_h‖ / ‖u_h‖ and ε_i = ε₀ / 2^i for i = 0…6;
  - accept the first i with |D(ε_{i+1}) / D(ε_i) − 1| ≤ 0.05 and return 2 D(ε_{i+1}) − D(ε_i);
  - κ is *undefined* if no i ≤ 6 is accepted, if ‖θ_h‖ or ‖u_h‖ is zero or non-finite, or if any D(ε_i) is zero or
    non-finite.
  - The gradient-spectral probe of the note's §3 is refuted and is not used.

The unconverted set U is each group counted once among:
- the unmatched groups (role "other");
- the gated groups (parameters whose output enters a multiplicative gate), from the engine's branch structure;
- the matched groups whose κ is undefined (these keep their zero-shot constant).

No taring is applied.

Variants:
- **d0:** U at the gauge default, multiplier 1.
- **d1:** d0 plus one global scalar re-tuned on DeepSeek (7-point grid, seed 1, then seeds 2 and 3 at its best).

d0, d1 and the replacement runs below use 3 seeds.

Replacement regrets: for each group h, a DeepSeek run at (a)'s constants except h at its arm-(b) value gives
reg_h(b) = R(that run) − R(a). From these, I_b = (b − a) − Σ_h reg_h(b), S = Σ_{h ∈ U} reg_h(b) and D = d0 − a,
using the same R (P val loss) throughout. The rule, fixed now, uses pooled standard errors from the seed scatter:
- **void** if |I_b| > 2 SE(I_b), because the additive premise fails;
- otherwise **pass** if |D − S| ≤ 2 SE(D − S), and **fail** if it is larger.

Secondary rule, with H = ½(b − a):
- **substantial** if D − H < −2 SE(D − H);
- **inconclusive** if |D − H| ≤ 2 SE(D − H);
- **insufficient** if D − H > 2 SE(D − H).

The theory predicts *substantial* when the matched non-gated replacement regrets exceed H.

Reported signatures:
- a matched group whose converted constant lies outside its own optimum by more than the α̂ error (a spectral-shape
  change);
- the routed-to-shared expert optimum ratio vs e_h^(1/(α̂+1)−1/2).

Arm (d) runs only when the engine exports the role key with branch membership and gates, and each rule's exposure
(the note's §5 "missing" column). Until then it stays registered but not run; nothing is computed ad hoc.

**Cost.** About 100 GPU-h at the proxy (both gauges, both architectures), plus about 25 GPU-h for arm (d): κ
measurement, plus about 30 DeepSeek P runs (d0, d1, and the replacement runs for each group). It runs inside Stage 2, because P is
shared by every variant. The optional target run costs one DeepSeek T run (33 GPU-h for medium, 6 for small).

## Validation ladder (go / no-go before MEDIUM)

On JUPITER, generate Stage 2 phases only after `collect --stage 1b` has written `calibration/micro.json`.

Each gate has a numeric criterion, the reference it is checked against, and the action on failure. A failed gate
stops the ladder until it is diagnosed. The fix and the re-run are logged below. No gate is loosened to pass.

### Stage 0: local, CPU only, single process, tiny widths

| gate | criterion | reference | on failure |
|---|---|---|---|
| 0.1 tests | `tests/test_release_*.py` pass: both models × three arms build and step; config, sweep and analysis tools | — | fix the code |
| 0.2 resume | a run stopped through its STOP file and resumed gives **bit-identical** train-loss and eval records (deterministic mode) | the uninterrupted run | fix checkpoint / RNG / data position |
| 0.3 traced = executed | the frontend's graph check passes at release `Dims`, and the sparse MoE forward and gradients equal the dense ones within 1e-10 relative (float64) | the traced graph, via the dense module | fix the dispatch; report to the main session if it needs an engine change |
| 0.4 dry run | `analyze.py` and `collect.py` produce every plot, table and gate file from synthetic final.json / log.jsonl files | — | fix the pipeline |

### Stage 1a: JUPITER, small-scale GPU validation (one array submit, one collect command)

| gate | criterion | reference | on failure |
|---|---|---|---|
| 1a.1 coordinates | `coord.py`, widths 128 / 256 / 512 / 1024, 3 seeds, at init and after 10 steps at lr 2⁻⁸ (engine base) / 2⁻¹⁰ (SP, μP), both models. Engine and μP: the per-width-doubling log₂ slope of the RMS of every block output, the final residual and the logits lies within ±0.15. SP after 10 steps: the logits' slope is ≥ +0.3. The engine arm also passes `validate.module_conformance` at tolerance 0.4 on both models at 49 seeds (widths 128 / 256 / 512, depth 2 / 4 / 8 blocks, experts 4 / 8 / 16, every other stack at 2 blocks; a measurement error fails; the first block has no in-stack update upstream, an O(1/L) share that the engine's block-averaged reference includes; change log 2026-10-30, 2026-10-31). | width-independent RMS (Engine, μP); TP5's prediction that SP Adam updates grow with width (SP) | engine failure: stop and report it as an engine finding. μP / SP failure: fix the baseline code. |
| 1a.2 tiny landscape | both models, widths 128 / 256 / 512, depth 2 (Llama 4), 7 lrs, all arms, 2000 steps × B 64 on FineWeb-Edu; `analyze.py` produces every plot and gate table | — (a dry run of the analysis; the numbers are not a claim) | fix the pipeline |
| 1a.3 GPU resume | on one GPU, deterministic mode: STOP after step 30 and resume gives bit-identical records to the uninterrupted 60-step run (both models); in non-deterministic bf16 mode, the per-step losses agree within 1e-3 relative | the uninterrupted run | fix checkpoint / RNG / data position |

### Stage 1b: JUPITER, multi-node mechanics and throughput (one submit, one collect)

| gate | criterion | on failure |
|---|---|---|
| 1b.1 environment | `check_env`: torch sees 4 GPUs, bf16, the flash SDPA backend, NCCL all-reduce across 2 nodes, torch.compile of one block of each model, and both engine traces at release sizes | switch to the Apptainer fallback |
| 1b.2 throughput | each distinct engine configuration across every Stage W / L / P / T shape tries the estimated micro-batch and its two quarter-step reductions for 60 steps on its planned node count. Select the largest finishing at or below 88 GB; record its tokens/s, MFU, and peak allocated memory, replace the assumed MFU with the measured one, and recompute the budget. For DeepSeek, also record sparse vs dense MoE throughput. | adjust micro-batch / act_ckpt / compile; report the revised budget |
| 1b.3 requeue | a 2-node run with `--time=00:20:00` and `--signal=B:USR1@300` checkpoints on the signal, requeues and resumes. The loss continues from the checkpointed step, and the step / token counters match. | fix the sbatch / trainer |
| 1b.4 data order | across 2 nodes, every rank's batch indices equal the single-process global batch slice (the trainer's logged hashes) | fix data.py |

### Stage 2: pilot (the SMALL variant end to end, plus μP in W and the parity run)

| gate | criterion | reference / null | on failure |
|---|---|---|---|
| 2.1 engine optimum fixed | Engine's fitted optimum over W widths 256 to 2048 (Llama and DeepSeek): range ≤ 0.75 octaves, and the drift slope magnitude ≤ 0.25 octaves per width doubling. SP's drift slope < 0 (lr* falls with width). | the half-octave grid spacing; for SP, TP5 Table 3 (SP Adam needs lr ∝ 1/fan_in for hidden weights) | stop; diagnose the coefficients (coord check at the failing width, `module_conformance`); report as an engine finding; no MEDIUM |
| 2.2 parity | SP Llama with d 768, L 12, B 512, lr 6e-4, warmup 715 steps, 10B tokens (build-nanogpt's GPT-2-124M settings) reaches a test loss below the OpenAI GPT-2 124M checkpoint's loss on our test split. build-nanogpt's 124M run passes that checkpoint within 10B FineWeb-Edu tokens; the margin is unpublished, so only the inequality is used. | `gpt2` checkpoint evaluated by `analyze.py --reference-gpt2` | stop; audit data / loss / loop |
| 2.3 transfer | Engine's 3-seed mean test loss at the pilot target ≤ tuned SP's 3-seed mean + the larger of the two 3-seed ranges, for each architecture | tuned SP | stop and diagnose before MEDIUM |
| 2.4 β control | report the control − Engine gap. If the control is better by more than the Engine's seed range, flag it to the user before MEDIUM. The headline arm stays as pre-registered. | Engine headline run | decision for the user |
| 2.5 stability | no divergence at the best grid point or its neighbours in any seed, and every curve has an interior minimum after at most one 2-point extension | — | widen / shift the grid for MEDIUM (logged) |

Analysis and plots must run end to end on the pilot data.

Stage 2 also runs the exploratory arm's proxy part. It has no gate: it is reported, not used for go / no-go.

### Stage 3: MEDIUM

Starts only after every Stage 2 gate passes and the user gives go.

## Compute (GPU-hours, GH200 at 989 TF bf16 peak; MFU assumed until Stage 1b measures it)

- **FLOPs per token:**
  - Llama: 6·(non-embedding + head params) + 6·L·T·d.
  - DeepSeek: 6·(active non-embedding + head params) + 42·L·T·d (materialised attention). Active means 2 of the 8
    routed experts, since the MoE is sparse.
- **Assumed MFU:** Llama 25% (d ≤ 512), 35% (1024), 40% (≥ 2048); DeepSeek half of that.
- **Tokens** = 20 × total params, embeddings and all experts included.
- **Contingency:** +15% for grid extensions and failed or requeued jobs.
- **Exploratory arm:** about 125 GPU-h in Stage 2 (including arm (d)) (pilot) for every variant, plus at most one DeepSeek T run in Stage 3. It is not in the totals below.

| variant | D_W | d_L (Llama / DeepSeek) | T Llama | T DeepSeek | W | L | D | P | T (incl. β control) | total (+15%) | days on 32 GPUs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small = pilot (+ μP in W, + parity run) | 1.05B | 512 / 512 | d1024 L16, 280M, 5.6B tok (7 h/run) | d1024 L4, 234M, 4.7B (6 h) | 296 | 140 | 74 | 68 | 160 | **850** | 1.1 |
| medium | 2.1B | 1024 / 512 | d2048 L24, 1.27B, 25B (130 h) | d1536 L6, 594M, 12B (33 h) | 590 | 627 | 74 | 68 | 2118 | **4000** | 5.2 |
| large | 4.2B | 1024 / 1024 | d2560 L32, 2.47B, 49B (503 h) | d2048 L8, 1.24B, 25B (137 h) | 1179 | 1625 | 74 | 68 | 8310 | **12900** | 17 |

- Each run uses whole nodes (4 GPUs).
- Jobs stop at 12 h. A job checkpoints on SIGUSR1 (sent 10 min before the limit) and every 30 min, then requeues
  itself.
- Resume restores model, optimizer, RNG and data position exactly.

## Running on JUPITER

1. On the login node: clone the repository; enter its root; export `ACCOUNT`, `RELEASE_ROOT`, and a
   `RELEASE_VENV` path on `$SCRATCH`; then run `bash experiments/release/slurm/setup_env.sh`.
2. Download there with `"$RELEASE_VENV/bin/python" -m experiments.release.preprocess download --out
   "$RELEASE_ROOT/source" --files N`, then run `sbatch --account="$ACCOUNT"
   experiments/release/slurm/preprocess.sbatch` to tokenize and verify it. Its log reports the train tokens. They
   must be at least 11B for Stages 1–2 (the parity run needs 10B) and at least 26B for MEDIUM. If they fall short,
   download more files, delete `$RELEASE_ROOT/data` and tokenize again.
3. Run `bash experiments/release/slurm/stage1a.sh`, then `"$RELEASE_VENV/bin/python" -m
   experiments.release.collect --stage 1a --root "$RELEASE_ROOT"`. If it passes, run `bash
   experiments/release/slurm/stage1b.sh`, then the same collect command with `--stage 1b`.
4. Run `bash experiments/release/slurm/stage2.sh`; when it finishes, collect Stage 2 with the command from step 3.
5. If every Stage 2 gate passes and the user approves, run `touch "$RELEASE_ROOT/GO_MEDIUM" && bash
   experiments/release/slurm/stage3.sh`; when it finishes, collect Stage 3.

Apptainer fallback:
1. Build once: `apptainer build "$RELEASE_ROOT/release.sif" experiments/release/slurm/release.def`.
2. Export `RELEASE_CONTAINER="$RELEASE_ROOT/release.sif"` before setup or submission.
3. Re-run `setup_env.sh`; all launchers then use the container with `--nv`.

For other independent one-GPU commands, put one command per line in `TASKS` and submit `sbatch
experiments/release/slurm/pack.sbatch TASKS [TASKS_PER_NODE]`. The packer assigns one GPU per command and requeues an
array element when any trainer exits with the checkpoint code.

## Change log

- 2026-10-23, before any stage ran: gate 1a.1's `module_conformance` part is gated only where the engine can
  measure the model. On both release models it raises today: Llama's fused SDPA internals are unobservable, and
  DeepSeek fails with "delta keymask: non-finite or negative RMS". That is reported to the engine (P0.10) and
  recorded in the coord JSON. The RMS-slope criteria are unchanged.
- 2026-10-30, before any stage ran: gate 1a.1's `module_conformance` part applies to both models again, and the
  sizes are now stated. Both models measure every quantity: fused SDPA internals run on a reference path checked equal
  to the fused op; DeepSeek's keymask NaN (`-inf - -inf` in the module delta) was already fixed by #27. New: depth is
  measured from 2 blocks (2 / 4 / 8) and the other axes with 2 blocks, since a one-block stack has nothing upstream of
  its first block (Llama's attention-norm delta slope was +1.54 from that alone); every top-k selection (keymask, MoE
  route) is held through the measured step, as the engine's rules assume, so selection flips are not tested; a
  measurement error fails. Each check reports its slope's standard error: 3 seeds do not resolve DeepSeek's scalar mHC
  gates. CPU result of `coord.py`'s conformance call: Llama passes; DeepSeek fails (findings 2026-10-30,
  "Release-model conformance").
- 2026-10-31, before any stage ran: gate 1a.1's `module_conformance` compares a stack quantity, measured as the RMS
  over the stack's blocks, with the engine's RMS over the same blocks instead of its typical block. Derivation: the
  measured mean square over L blocks is (f² + (L − 1) t²) / L, with f the first block's prediction (no earlier block's
  write upstream, `solve.first_block_change`; zero for a gradient onset nulls there by copy symmetry,
  `onset.first_block_null`) and t the typical block's, their O(1) constants taken equal. A first-block zero gives
  √((L − 1) / L) t: +0.20 in slope over 2 / 4 / 8 blocks (DeepSeek's first read gate). Tolerance and pass rule unchanged
  (findings 2026-10-31).
- 2026-10-31, before any stage ran: gate 1a.1's `module_conformance` runs 49 seeds (was the coord check's 3), so a
  check whose expected slope equals the engine's misses 0.4 through seed noise with family-wise probability ≤ 0.05.
  Derivation: a parameter check's per-seed value is its step-0 gradient's mean square, which for a Gaussian gradient
  is a weighted χ² with relative variance ≤ 2, the bound attained by a scalar (χ²₁: DeepSeek's mHC gates); at the
  gate's geometric 3 sizes the slope error is log(M₃ / M₁) / (4 ln 2) with M ~ χ²_k / k, an F(k, k) law, so a χ²₁
  check misses with probability 0.39 at k = 3 (#49's 30–50%; `Check.se` from 3 seeds understates it: median 0.32 vs
  0.49, a 6-degree-of-freedom variance of χ²₁ values) and ≤ 1.8e-4 from k = 49. Boole over the 273 parameter checks
  (DeepSeek 83 per axis, Llama 12 per axis) gives 0.045 (each arch's gate run recomputes it from the parameter
  checks it measured and fails above 0.05: `coord.conformance_failures`); the other checks (RMS of many entries) add
  < 1e-20 at their 95%-upper 16-seed se. The bound needs no estimated variance. Checked on the shipped path (DeepSeek 16 seeds, Llama 12): the
  scalar-like checks' pooled per-seed values are lighter than χ²₁ (relative variance 1.3–1.5 against 1.8 for χ²₁ at 16
  seeds, tail quantiles below), and at k = 49 the 25 largest null tails sum to 0.0026 both by the F law at each
  check's measured ν and by seed bootstrap. Plugging the measured ν in gives k = 29 (point) or 48 (95% lower bounds).
  A planted deviation of 1 is caught with probability > 0.9999 (`tests/test_release_coord_seeds.py`, which also checks
  the χ²₁ bound numerically for weighted χ²). A parameter's stacked blocks now count as one sample per seed
  (`_module_measure`). Cost: ~16× the 3-seed run (DeepSeek ≈ 1.6 h on the 4-core reference CPU).
- 2026-10-31, before any stage ran (task 38's mHC item): a gradient the
  engine reports as an upper bound over a smaller attained reading (`solve.attained_grads`: a copy-symmetric part
  cancelled up to stated, contracting Sinkhorn marginal defects) is compared as the interval [attained, bound]
  (`validate.Check.bound`), tolerance unchanged; derivation in findings 2026-10-31. A cancelled part is measured at its
  float32 rounding floor (DeepSeek's MoE res rows), so from 2026-11-01 the conformance call runs in float64
  (`coord.py`: `module_conformance(dtype=torch.float64)`; the engine's claims are about exact arithmetic).
- 2026-11-01, before any stage ran (task 38 item 7): gate 1a.1 compares the change made by the first optimizer step
  with the interval [eps-damped, sign-like] of the engine's step-1 readings (`validate._step_changes`, `Check.bound`),
  tolerance unchanged. Derivation: Adam's first step on an entry is −lr g / (|g| + ε). The engine's ε tracks the
  training-scale gradient, so where an entry's init-scale gradient has a smaller exponent (G₀ < E) the step is
  lr · min(1, c n^(G₀ − E)) up to O(1), with c = |g| / ε at the base size: a base constant (ε's) the engine leaves to
  tuning, not an architecture fact. Each entry's log-slope along the axis then lies in [G₀ − E, 0], and an RMS (or a
  sum of such terms with the propagated ones) has a log-slope that is a weighted average of its terms', so the measured
  slope lies between the reading where every such update is damped (`damping`, the exact asymptotic claim) and the
  one where none is (the sign-like mu). Which end a measured size sits at is set by c, which no exponent carries:
  DeepSeek's mHC gates (α = 0.01) sit at the damped end (median |g| / ε ≈ 10⁻³), `mix`'s weights and the
  hyper_residual primitive case's read gates at BASE_EPS at the sign-like one. Step 1's change is built from
  init-scale gradients, so its built shares are derived at that reading (`provenance.derive_propagation`; a router's
  and a gate projection's are n^-1/2 there, measured CLT). Offline on #49's data (3 seeds): DeepSeek's width-delta
  misses go from 35 to 1, every primitive conformance case and Llama still conform. The remaining miss,
  `dec.0.attn.body.wkv.weight` (measured −0.44, engine 0 at both ends), is pre-asymptotic in another constant: its
  input change's part built through wkvᵀ has share 1 (every write into the stream and the norm gain before wkv carry
  wkv's part of the stream gradient, n⁻¹ like the whole), with a small constant c: the excess E of W₀'s row space
  (32 of n dims) over a random direction's share of Δx is c² n / 32, measured 0.07 ± 0.05, 0.01 ± 0.04, 0.11 ± 0.04,
  0.28 ± 0.09 at widths 128, 256, 512, 1024 (c ≈ 0.085; χ² 2.4 on 3 dof against 9 for a flat E). The coherent
  part of W₀Δx then overtakes the CLT one (slope −0.55 measured) only at n ≈ 32 / c² ≈ 4400; under the gate's
  equal-constant envelope convention the reference is 0, and nothing in the exponents places that crossover.
- 2026-11-01, before any stage ran (task 38, interval): the low end of a compared change also reads only the built
  parts whose constants the structure fixes (`validate._step_changes`, `provenance.built_parts(structural=True)`),
  tolerance unchanged. Derivation: a built share is an alignment. W₀Δx = W₀Δx_built + W₀Δx_rest; the exponents fix the
  built part's share, not its constant c, and at finite n the sum's log-slope is the average of the coherent and the
  CLT terms' slopes weighted by their shares of the sum, from the CLT one (c n^(coherent − CLT) ≪ 1) to the coherent
  one. Where a source's gradient reaches the loss only through W, its whole update is built and W₀ meets it in a Gram
  form W₀JJᵀW₀ᵀg, coherent at a constant the network fixes: kept (a sole readout; a frozen head beside a second one
  measures −0.19 ± 0.02, alone −0.10 ± 0.01 at widths 64–1024, both conforming; `tests/test_conformance.py`
  checks the two references). A source with other gradient paths (c a ratio of gradient parts) and an
  opposite-orientation forward part (W₀JW₀ᵀz, a Gram form only for a positive J) are dropped. Damping's open low end
  is gone: it fired only on an "upper_bound" status nothing set (0 open-below checks on either model); a deficit of
  undetermined order is read at its smallest so far. Offline on #49's data no check changes (DeepSeek 2703 checks, 14
  misses at 3 seeds; Llama 204, 0): wkv's low end stays n⁰ because its own update ΔW x₁ is n⁰ in both readings (its
  measured RMS 0.0148, 0.0128, 0.0107 at widths 128–512, slope −0.23, against W₀Δx's 0.040, 0.026, 0.019), a Θ(1) term
  with a 3× smaller constant than W₀Δx's there. That ratio is one of base constants across groups, which the gate's
  equal-constant reference does not carry: the miss stays open.
