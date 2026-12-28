# CPU transfer on HDiT along four independent axes: pre-registration

Written and committed before any run of `experiments/hdit_transfer.py`. Changes after the first run go in the change
log at the end, each with its reason; the criteria are never edited after a run. Results are reported as measured.
The method is that of the Hugging Face transfer sweep (`experiments/hf_transfer_preregistration.md`), with the additions
listed under each heading.

## Question

Through the public API only: with the base lr tuned on a small HDiT, does the engine's Adam lr optimum stay fixed when
`width_outer`, `width_mid`, `depth_outer` or `depth_mid` grows alone, and when two grow together, while SP's optimum
drifts? μP (TP5 Table 3) is the width baseline.

## Model, task, data

- `HDiT(width_outer=, width_mid=, depth_outer=, depth_mid=)` (`tensor_engine/model_zoo/hdit.py`): 32×32 images,
  patch 2, levels of 16×16 and 8×8 tokens, head dim 16 (heads grow with width), global cosine-similarity attention,
  mapping network at `width_outer`, HDiT's own zero inits.
- `experiments/hdit_diffusion.py`: CIFAR-10 ε-prediction, σ = exp(−1.2 + 1.2 z), noisy = (x0 + σ ε)/√(1+σ²),
  c_noise = log σ / 4, MSE on ε. The Hugging Face sweep's splits (the last 2500 of a fixed permutation of the training
  images are val, the other 47500 train; a fixed 2500 test images are test); pixels in [−1, 1]; no augmentation. Val and
  test images and their σ, ε are fixed. Val selects every constant; test is only reported.
- Training images, σ and ε come from a generator keyed by (seed, step) only, separate from the init RNG, so every
  arm and condition sees identical batches for a given seed.

## Engine version

The sweep runs on the HDiT branch at the commit after the merge / split derivation lands. Before the first
sweep run, the change log records that commit, its `tensor_engine/` tree hash and `engine.txt` (rule table, stated
assumptions, coupled entries); the 5cce0bd description below was then replaced by that table and the conditions and
the engine-vs-μP differences are rechecked against it. The sweep starts after the coordinate check of the four axes has
run on that commit; its result is reported whatever it is and does not gate the sweep. Each run records its commit, a
dirty flag and the tree hash; the analysis refuses runs whose trees differ. No rule changes during the sweep.

`trace_hdit` traces with `check=False` (HDiT's sliced-feature reshape has no executable rule), so the frontend's
graph-equals-model check does not run and a mistraced graph is not excluded.

## Arms

All arms: AdamW β (0.9, 0.95); 300 steps, batch 32, linear warmup over 2% of the steps, then cosine to 10% of peak;
fp32, CPU, one thread per run. **Matched policies:** no arm clips; no arm decays a 1-D tensor; every arm decays ≥2-D
tensors (SP and μP at 0.1, the engine at its rule × 0.1). That sweep's first comparison was confounded by exactly these
two differences and its follow-up removed them; here the arms differ only in init, lr, ε and the ≥2-D decay
coefficient. SP and μP decay is lr-coupled (torch AdamW), as TP5 prescribes (`docs/papers/tp5.md`:131, 137).

| arm | init | optimizer groups |
|---|---|---|
| **SP** | Gaussian at the module default's per-tensor std (`nn.Linear`: variance 1/(3 fan_in)); zero inits stay zero; constants kept (norm gains 1, attention temperature 10, lerp factor 0.5) | one lr; ε 1e-8 |
| **μP** | SP's, except nonzero output tensors: std × ñ^(−½) | as SP; hidden and output lr ÷ ñ |
| **Engine** | `trace_hdit` → `derive` → `parameterize(…, ADAM)` (default gauge); `scale` = the condition; `Traced.init_`, `Traced.apply_multipliers(…, factors=derivation.factors)` | `Traced.param_groups(…, base_eps=1e-8, base_weight_decay=0.1, base_betas=(0.9, 0.95))` into `torch.optim.AdamW`; 1-D groups' decay set to 0, nothing else changed |

- **Engine.** Width axes are traced at (proxy, 2 × proxy), depth axes at (1, 2) (the frontend traces one block per
  stack, so depth bases are 1, as the proxy's are). A run refuses to start on `derivation.unresolved`, on any
  `Undetermined` lr / ε / weight-decay / β rule it uses, or on a rule AdamW cannot execute.
- **At the proxy** (pinned engine, nothing trained): every engine group's lr factor, ε, decay and β equal the base
  values, but `init_` draws Gaussian at the seeded trace's base-build sample std, which differs from SP's 1/√(3 fan_in)
  by up to 2.5% per tensor (`time_in`). So the engine is not exactly SP there and runs its own proxy grid. μP is
  exactly SP at the proxy (every ñ = 1) and uses SP's proxy runs.
- **Coupled entries (pinned engine).** `sigma[merge.proj.weight]` = min(width_mid^½ width_outer⁻¹, width_outer^(−½)) and
  `sigma[split.proj.weight]` = min(width_mid⁻¹ width_outer^½, width_mid^(−½)), both certified; nothing held unchecked.
- **μP** (TP5 Table 3, base-width form, `docs/papers/tp5.md` §4). Table 3 gives SP Adam lr 1 on every tensor, μP
  1/fan_in on hidden and output (TP5.tex:427-458; argument in App. J, TP5.tex:2295ff). SP's init variance is already
  ∝ 1/fan_in (TP5's SP, TP5.tex:398-399), so only output tensors change: 1/fan_in² is 1/(fan_in·ñ) in base-width form
  (`eqn:MUPMLP_basewidth`), std × ñ^(−½). (The Hugging Face sweep's multipliers were relative to a constant-std SP.)
  Zero inits stay zero (TP5.tex:1108-1110). ñ = the tensor's fan_in at the condition over its fan_in at the proxy:
  fan_in replaces n for hidden and output tensors under varying width ratios, fan-out for input tensors, which is moot
  for Adam (input lr is 1) (TP5.tex:2527-2534). Roles come from shapes, never names: (fan_out, fan_in) ratios between
  builds at the proxy widths and with the condition's grown width axes doubled, at the condition's depths: (2, 2)
  hidden, (1, 2) output, otherwise input (a tensor with no grown dim is scalar-like, held at SP, TP5.tex:1091-1102);
  1-D vector. Head dim is fixed and heads grow, so attention is unchanged (TP5.tex:2521-2525).

| tensor (fan_out × fan_in) | `wo` | `wm` | `w` |
|---|---|---|---|
| `patch_in` (wo × 12) | input | – | input |
| outer-level, mapping and outer AdaRMSNorm matrices | hidden | – | hidden |
| `merge` (wm × 4·wo) | **output** | input | hidden |
| middle AdaRMSNorm linears (wm × wo, zero init) | output | input | hidden |
| middle-level matrices | – | hidden | hidden |
| `split` (4·wo × wm) | input | **output** | hidden |
| `patch_out` (12 × wo, zero init) | output | – | output |
| 1-D (norm gains, attention temperatures, `split.fac`) | vector | vector | vector |

("–": no grown dim, SP.) μP is width-only: it is not run on sweeps with a depth axis (on depth sweeps it equals SP;
on the cross pairs it differs from SP along one width axis only, which that axis's own sweep measures).

- **Engine vs μP (pinned engine**; every arm built at every width condition, per-tensor lr and init std compared,
  nothing trained), so a failure can be attributed. Init and lr match μP on every tensor except at the below-proxy
  conditions (`wo` 16, `wm` 32), where `merge`'s and `split`'s init std is ×0.71 of μP's (the crossed-fan envelope
  switches branch at the proxy). In every sweep the engine's ε scales with width (μP: 1e-8) and its ≥2-D decay keeps
  lr·wd fixed (μP's lr·wd falls as 1/ñ).

## Conditions

Proxy: width_outer 32, width_mid 64 (HDiT's default 1:2; 2 and 4 heads), depth_outer 1, depth_mid 1. A condition's
coordinate x is the number of doublings of its grown axes from the proxy (equal for both axes of a pair).

| sweep | grows | conditions (proxy in bold) | arms | target s/run |
|---|---|---|---|---|
| `wo` | width_outer | 16, **32**, 64, 128 | SP, μP, Engine | 259 |
| `wm` | width_mid | 32, **64**, 128, 256 | SP, μP, Engine | 102 |
| `lo` | depth_outer | **1**, 2, 4 | SP, Engine | 170 |
| `lm` | depth_mid | **1**, 2, 4 | SP, Engine | 82 |
| `w` | width_outer, width_mid | (16, 32), **(32, 64)**, (64, 128), (128, 256) | SP, μP, Engine | 325 |
| `l` | depth_outer, depth_mid | **(1, 1)**, (2, 2), (4, 4) | SP, Engine | 197 |
| `wo_lm` | width_outer, depth_mid | **(32, 1)**, (64, 2), (128, 4) | SP, Engine | 276 |
| `wm_lo` | width_mid, depth_outer | **(64, 1)**, (128, 2), (256, 4) | SP, Engine | 205 |
| `wm_lm` | width_mid, depth_mid | **(64, 1)**, (128, 2), (256, 4) | SP, Engine | 290 |

- The proxy is shared by every sweep; a sweep's **target** is its farthest condition. Width sweeps span 3 doublings
  (gate 2.1); depth cannot go below 1, so sweeps with a depth axis span 2.
- **Pairs.** `w` and `l` are ordinary width and depth. `wo_lm` grows the outer level's readouts (merge, the
  conditioning) into a deeper middle stack, along the coupled entries' crossing; `wm_lo` grows the middle level's
  readout (split) into deeper outer stacks; `wm_lm` is the same-stack width × depth product in the middle level
  (a quarter of the tokens, so affordable). The outer same-stack pair `wo`+`lo` is not run: its target costs 904 s
  per run (2.5 s/step), three times the costliest registered target.

## Grids and seeds (the Hugging Face sweep's, with these additions)

- lr grids are half-octave (×√2) in log₂ lr. The proxy's grid for every arm is the 7 points centred on log₂ lr = −9
  (the 2026-09-30 HDiT sweeps found optima near 2^−9; a centre only). Every other condition's grid is the 7 points
  centred on its arm's seed-1 optimum (the parabola vertex over seed 1's best point ± 1, else seed 1's best point) at
  the nearest already-run condition of the same sweep, rounded to the grid; conditions run outward from the proxy.
- A grid whose seed-1 minimum is at an edge is extended by 2 points on that side, at most 4 times; a curve still
  without an interior minimum has an undetermined optimum.
- Seed 1 runs the grid. Seeds 2 and 3 run seed 1's best point and its two neighbours. If the seed-averaged minimum of
  those three is at an end, seeds 2 and 3 run the next point outward (and seed 1 too if missing), at most twice.
- A diverged run (non-finite training or val loss) has loss = ∞.
- *Additions:* a seed sets the init RNG (including HDiT's Fourier-feature buffer) and the data generator's key; the
  proxy runs are shared by all sweeps; μP uses SP's proxy runs; every arm runs seeds 1–3 unless the budget rule
  drops μP seeds.

## Analysis (the Hugging Face sweep's, with x for log₂ width, and these additions)

- **Optimum** per (arm, condition): the vertex of the parabola in log₂ lr through the seed-averaged val losses at the
  seed-averaged best point and its two neighbours; undetermined if the best is at an end of the 3-seed points, any of
  the three is ∞ (reported as "at the stability edge"), or the parabola is not convex.
- **Drift slope** per (arm, sweep): least-squares slope of the optimum vs x, octaves per doubling (needs 3 determined
  optima). **Range:** max − min of the optima.
- **Seed ranges:** per seed, the vertex through that seed's losses at the final three points if convex with an
  interior minimum, else its best of the three; per-seed slopes and ranges, min and max reported. A verdict whose
  aggregate and per-seed slopes or ranges straddle its threshold is "pass/fail (noise-limited)".
- **Transfer at the target** (test loss): Engine at the proxy's optimum base lr (the grid point nearest the proxy's
  fitted optimum), 3 seeds, vs tuned SP (its seed-averaged best grid point), 3 seeds. "Engine matches tuned SP" iff
  the gap between the 3-seed means is within the larger 3-seed range; otherwise the gap's sign and size are reported.
  Where μP runs: Engine-transfer vs μP-transfer and tuned Engine vs tuned μP by the same rule. SP-transfer is
  reported beside them, with per-seed paired differences and per-seed optimum shifts (target − proxy). Transfer
  points not run in the sweep are run after it and feed no optimum. An arm whose proxy optimum is undetermined has
  no transfer point; this is reported.
- *Additions:* each arm's per-seed optimum SD at the proxy is reported; if the engine's exceeds 0.3 octaves, every
  sweep is labelled "noisy proxy" (verdicts unchanged). Every width-axis slope (`wo`, `wm`, `w`) is reported with and
  without the below-proxy condition; the verdict uses all conditions.

## Verdicts (one per sweep)

- **Engine verdict** (every sweep): Engine's optimum determined at every condition, range ≤ 0.75 octaves, |slope| ≤
  0.25 octaves per doubling (of both axes for a pair), with the noise-limited rule above.
- **Informative** flag (every sweep): SP's slope < 0 and SP's range > 0.75 octaves. An engine pass with the flag false
  is "pass, uninformative".
- **Gate 2.1** (`wo`, `wm`, `w`, as the protocol writes it): engine verdict pass and SP's slope < 0. If the engine
  fails and μP has range > 0.75 or |slope| > 0.25, the failure is read as finite-size first; if μP passes and the
  engine fails, it is an engine finding. μP is reported, not gated.
- **Overall:** "transfers along every axis and pair" iff all nine registered sweeps' engine verdicts are "pass"; a
  "pass (noise-limited)" never counts as a pass. Uninformative passes are listed. No sweep is ever dropped.

**A failure** is an engine finding to diagnose, never a reason to re-tune: the coordinate check along the failing
sweep's axes (`experiments/coord_check_axes.py`) and `validate.module_conformance` at the failing condition, recorded
as a finding. A rule changes only after a derivation, and is then validated by a new pre-registered sweep.

## Budget

Timing script (idle box, one thread, batch 32, random tensors, forward + backward + AdamW with one parameter group,
so the per-tensor groups' optimizer overhead is not included; no lr grid, no losses compared, nothing selected):
proxy 0.150 s/step and 0.42 s per 250 eval images (0.145–0.18 s/step over four repeats; two concurrent runs were
0–15% slower each); the targets' per-run seconds (300 steps + 5000 eval images) are in the conditions table, the
proxy's 53 s.

- **Typical plan:** per arm and condition 8 seed-1 runs (7 + extensions) and 6 for seeds 2–3, plus 2 transfer runs
  per arm at each target: 29.0 core-hours idle, 7.2 h wall at 4 runs.
- **Worst case** (every grid extended 4 times and shifted twice, 3 transfer seeds per arm everywhere): 54.8
  core-hours, 13.7 h; the extension and shift caps bound it.
- **Budget rule (time only, fixed now).** 8 h of wall time at 4 runs (the allowance on this shared box) is
  32 core-hours at load factor f = the median seconds of the non-diverged runs of the proxy's seed-1 grids (including
  their extensions) / 53, written to the results once, before any non-proxy run. Drops follow gating status, never
  a gated sweep: if f > 1.10, μP runs seed 1 only (27.2 core-hours); if f > 1.18, SP- and μP-transfer points also
  run seed 1 only (26.5 core-hours). Past f = 1.21 the plan exceeds 8 h; it runs to completion all the same, as does
  any plan the extensions make longer than projected.
- 300 steps, not the Hugging Face sweep's 400: at 400 the typical plan is 36.8 core-hours (9.2 h at f = 1).

## Known limits, stated now

- Below TP5's minimum scale for transfer (width 256, depth 4, batch 32, sequence 128, 5000 steps; TP5.tex:626):
  300 steps (a fifth of an epoch), depths 1–4. Optima reflect early training.
- Head dim 16 everywhere, below the d_k = 32 TP5 recommends (small heads give noisy HP landscapes; docs/papers/tp5.md:197);
  `wo` 16 has one head, which is why slopes are also reported without the below-proxy condition.
- Few sizes: with 4 conditions the slope's standard error is about 0.45× one optimum's, with 3 about 0.7×. The proxy
  is at the bottom of every depth axis; depth 1 is a one-block stack.
- The outer level's width × depth product rule is verified only along each factor (`wo`, `lo`), not jointly.
- The engine's 1-D decay is removed (matched policy), so its norm-gain and bias decay rules are not tested.
- Warmup is 6 steps, shorter than β₂ = 0.95's ~20-step memory (the protocol fixes 2%).
- `check=False` (above); global attention, not the reference HDiT's neighbourhood attention at high resolution.

## Implementation (`experiments/hdit_transfer.py`)

- Import from `experiments/hf_transfer.py`, never copy: the grid, schedule, fit, gate and claim helpers (`grid_index`,
  `vertex`, `seed_optimum`, `seed1_grid`, `seed1_optimum`, `plan`, `Fit`, `fit_condition`, `arm_stats`, `gate`,
  `transfer_claim`, `paired_differences`, `seed_shifts`, `lr_factor`,
  `code_version`). Rename `_write_atomic` / `_json_safe` there to `write_atomic` / `json_safe` and generalise `_drive`
  to take the execute function, updating its callers (no output change). The `Protocol` here carries the fields
  those read (`radius`, `extend_by`, `max_extensions`, `max_shifts`).
- One JSON per run, `runs/o{wo}_m{wm}_do{lo}_dm{lm}_{arm}_k{k}_s{seed}.json`: condition, arm, log₂ lr, seed, steps,
  val, test, diverged, seconds, commit, dirty flag, `tensor_engine/` tree hash. The schedule is a pure function of
  the run files (resumable).
- Refusals: a `protocol.json`, `budget.json` or `engine.txt` that differs from the one in the results directory;
  runs with different engine trees; the engine refusals above.

## Change log

- Before any run: amended after independent review (items 1–9 and nits): engine pin and coupled entries; engine-only
  verdicts plus an informative flag; `wm_lm` added; budget drops never touch a gated sweep; (seed, step)-keyed data;
  Gaussian SP / μP init; engine-vs-μP differences; proxy-noise and below-proxy reporting; wording.
- 2026-11-01, before any run, implementation decision where the spec was open: the budget's load factor f is the median
  over the pooled SP and Engine proxy seed-1 grids (extensions included), not per arm.
- 2026-11-01, before any run, implementation decision where the spec was open: the noisy-proxy SD is the sample SD
  (ddof = 1) of the engine's per-seed proxy optima; with fewer than two it is undetermined, reported as such, and no
  sweep is labelled. `uninformative_passes` lists plain passes only (a noise-limited pass is no pass).
- 2026-11-01, before any run, implementation decision where the spec was open: `trace_hdit` is seeded (TRACE_SEED = 0),
  so every worker re-traces to the same engine init stds. All seeds therefore share one init-std realization (the
  engine's `init_` draws at that trace's sample std; the seed sets only the weights' draw), and the "up to 3.2%" figure
  above is re-stated from `engine.txt` at pin time. `engine.txt` also pins the base init stds, the derived free
  factors, `joint_optimality_unchecked` and the coupled entries, so a changed draw or factor is refused.
- 2026-11-01, before any run, implementation decision where the spec was open: `trace_hdit` resets the global torch RNG
  (`torch.manual_seed`), so every caller's RNG state changes, including `coord_check_axes`'s.
- 2026-11-01, before any run, implementation decision where the spec was open: "Engine vs SP transfer" is reported only;
  no gate, verdict or the overall line reads it (labelled so in `CLAIMS`).
- 2026-11-01, before any run, implementation decision where the spec was open: the tree hash is one definition shared
  with `coord_check_axes`, `hf_transfer.tree_hash` (SHA-256 of the imported `tensor_engine/` files as on disk, so it
  names the code that ran, committed or not; the dirty flag is still recorded). The driver reads it once at launch,
  every job carries it and a worker refuses to run on another; the git-tree hash and the dirty-engine refusal are gone.
- 2026-11-01, before any run, implementation decision where the spec was open: with muP seeds dropped to seed 1, muP's
  proxy fit and SD read only seed 1 of SP's shared proxy runs (SP's seeds 2 and 3 stay SP's); a muP run file at the
  proxy is refused.
- 2026-11-01, before any run, implementation decision where the spec was open (behaviour-neutral): `hf_transfer`'s
  helpers are public beyond `write_atomic` / `json_safe` / `drive` (`grid_centres`, `loss_row`, `tuned_row`, `claim`,
  `optimum_shift`, `finite`, `fmt`, `span`, `check_adamw_executable`, `width_role`, `tree_hash`, ...), `gate` is split
  into `_verdict` / `_engine_noise` / `engine_verdict`, and the images are held as uint8 and converted per batch
  (identical values, a quarter of the memory per worker).
- 2026-11-01, engine pin, before any sweep run: the HDiT branch at b9386fae6 (`tensor_engine/` tree
  8c8a75364c8c24c6914ffd9eb662038a3a7d28505a20dda9920bd7a202a6965d, the tree the four-axis coordinate check ran on at
  ab7f8b4b2; its verdicts are in the 2026-10-31 HDiT merge / split finding). `engine.txt` sha256
  c331365ab926dae5672e0aaca3d4dc7901835128052cd336cb1ec9587ad121a2. The 5cce0bd descriptions (proxy, coupled entries,
  engine vs μP) are replaced by the pinned engine's. The engine fix was still under review at pin time; the analysis
  reports whether the branch's final head derives the same `engine.txt` for this trace.
- 2026-11-01, before any sweep run: the pin line's promise is carried out by `python -m experiments.hdit_transfer engine
  --out <results dir>`, which derives `engine.txt` at the current tree and prints, per section, "identical" or the diff
  from the pinned one, with both tree hashes; no analysis step reads it.
- After the sweep: every run was made by the code at c2c322775 (tree 8c8a7536, the pin), 2026-11-01 06:24-19:41 UTC.
  A container restart killed the sweep at about 07:21; it resumed at 09:04 from the saved runs, same commit (no run
  file was partial: they are written atomically). The proxy's load factor was 1.454 (4 workers beside other jobs), so
  both budget drops applied: μP ran seed 1 only, and SP- / μP-transfer points 1 seed. `hdit_transfer engine` at the
  branch's final head (tree 42115c78): every rule section of `engine.txt` identical to the pin; the Stated list
  differs in two entries (the grown-starts text reworded; "inits held on joint rays" added).
- 2026-11-06, after the sweep: the range rules are replaced by the calibrated tests of
  `experiments/verdicts.py` (release PROTOCOL "Paired verdicts"), and `analyze` now judges these runs by them.
  - Engine verdict: optimum determined everywhere and `drift_fixed` (TOST on the drift slope, residual SE, each side
    at 0.05, the line fit weighted by 1/(1 + 12d²/h²), d each optimum's offset from its parabola's centre grid point)
    within τ = h/(2D), D the doublings from the proxy to the sweep's target along each grown axis (2 for
    every sweep: τ = 0.125). Range, per-seed ranges and slopes, and the noise-limited rule are gone.
  - Informative: SP's `drift_negative`. Gate 2.1's reading: an engine failure that is only unshown (not shown
    fixed, not shown drifting) reads "unshown", no finding; otherwise engine finding if μP passes the engine verdict,
    finite-size first if μP's slope is shown past ±τ, else none.
  - Claims: paired by seed (a seed sets the init draw and the data generator's key, so same-seed runs see the same
    batches; the init pairing is partial). TOST ("matches") and non-inferiority ("not worse") at Δ = κ_lcb h²/8
    from the proxy's Engine curve at seed 1's best grid point ± 1, κ bounded from seeds 2-3 (1 df, t = 6.31: Δ is
    mostly undetermined at r ≳ 0.15 on the non-sequential path; noncentral t on the seeds' second differences, 63 %
    determined at r = 0.1, 45 % at 0.15, 28 % at 0.25); the power rule's n is reported. A tuned point's best was chosen
    with seed 1's grid, so tuned rows and every claim that has one use the
    seeds after seed 1 (2, 3 here; 2..n+1 sequentially), pairing on the seeds both rows ran; μP's one seed is seed 1,
    so its tuned row and "Tuned engine vs tuned μP" do not exist. With both budget drops (this sweep's), Engine vs
    SP / μP transfer is unpaired and untested.
  - The CPU results (2026-11-01) were judged under the range rule. The JUPITER bundle is
    registered with the calibrated tests before any run.
- 2026-11-08, after the sweep, analysis only (no run or selection changes): the engine verdict's residual-SE drift
  test (`verdicts.drift_fixed` / `drift_negative` on the seed-mean vertices) is removed; the verdict fails on an
  undetermined optimum and is otherwise undecided (never passes), and the drift slopes are reported as descriptive.
  Reason (re-review of the calibrated tests): per-seed tilts shared across conditions move every vertex along a line,
  leaving ~0 residual and an uncertain slope; at a true drift τ = 0.125 the shipped planner → fits → verdict declared
  fixed in 229/500 draws (W sweep, tilt sd 0.2 octave per doubling, run and shift noise 0.002 nat, κ = 1; the reviewer's
  228/500). Gate 2.1's calibrated test (`verdicts.optimum_drift`) needs compared seeds on seed 1's whole window; here
  seeds 2, 3 run best ± 1 and shifts their own losses choose, and 2 compared seeds have no power even on the window
  (0/200 at drift 0 under those tilts), so no decision is made until a registered design gives it one. The informative
  label, gate 2.1's readings and the overall rule's "pass" go with it (overall: False on a failure, else undecided).
