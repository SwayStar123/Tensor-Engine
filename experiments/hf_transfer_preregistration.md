# CPU transfer on Hugging Face models: pre-registration

Written and committed before any run of `experiments/hf_transfer.py`. Changes after the first run go in the change
log at the end, each with its reason; the criteria are never edited after a run.

## Question

Through the public API only, does the engine's coefficient set keep the Adam learning-rate optimum fixed across width
and depth on two model families people use, while SP's optimum drifts? This is the CPU-scale copy of
`experiments/release/PROTOCOL.md` stages W, L and gate 2.1.

## Models (built from configs, random init)

- **Llama:** `transformers.LlamaForCausalLM` (5.20.2, `tests/requirements-corpus.txt`): vocabulary 256 (bytes),
  sequence 128, head dim 32, heads = width / 32, kv heads = heads / 2, intermediate 11/4 · width,
  untied embeddings, no dropout, default RoPE. Traced with `stacks={"model.model.layers": "depth"}`: the frontend's
  depth-axis discovery cannot trace a standalone HF decoder layer (a finding, reported, not worked around inside the
  engine); the declaration is the public alternative.
- **ViT:** `timm.models.vision_transformer.VisionTransformer` (1.0.30): 32×32 images, patch 4 (64 patches + class
  token), head dim 32, heads = width / 32, MLP ratio 4, 10 classes. Traced with `axes={"width": ..., "depth": (1, 2)}`
  (the depth stack is discovered). HF `ViTForImageClassification` traces only with a declared stack, like HF Llama;
  timm is chosen so that one model exercises the discovered depth axis.

## Data

- **Llama:** TinyStories V2 (GPT-4) validation shard, raw bytes. Contiguous split: first 90% train, next 5% val, last
  5% test. Training windows are uniform random 129-byte windows from train (seeded). Val: 512 fixed windows; test:
  512 fixed windows (fixed seeds, the same for every run).
- **ViT:** CIFAR-10. The last 2500 training images (fixed seeded permutation) are val; the other 47500 train; a
  fixed seeded 2500 of the 10000 test images are test. Pixels scaled to [-1, 1], no augmentation. Training batches are seeded draws from train.
- Val selects every constant (grid optimum, best point, proxy lr). Test is only reported.

## Arms (`experiments/release/PROTOCOL.md`, at CPU scale)

| arm | init | optimizer groups | clipping |
|---|---|---|---|
| **SP** | the model's own init (HF Llama: N(0, 0.02); timm ViT: its default) | one lr; AdamW β (0.9, 0.95), ε 1e-8, wd 0.1 on ≥2-D weights, 0 otherwise | grad norm 1.0 |
| **μP** | TP5 Table 3, base-width form (`docs/papers/tp5.md` §4, `eqn:MUPMLP_basewidth`), base = proxy width 128: SP init with hidden std × ñ^(−½) and output std × ñ^(−1), ñ = fan_in / (that tensor's fan_in at d 128); input weights and vectors as SP | as SP; hidden and output Adam lr ÷ ñ (wd lr-coupled, as torch's AdamW) | grad norm 1.0 |
| **Engine** | `trace` with bases d 128, L 1 → `derive` → `parameterize(…, ADAM)` (default gauge `MultiplierFree()`); `scale` = the condition's {width, depth}; `Traced.init_`, `Traced.apply_multipliers(…, factors=derivation.factors)` | `Traced.param_groups(…, base_eps=1e-8, base_weight_decay=0.1, base_betas=(0.9, 0.95))` into `torch.optim.AdamW` | none |

- μP deviates from `experiments/release/arms.py`, whose μP keeps hidden std constant and divides output variance by
  ñ only: relative to a constant-std SP, Table 3 needs hidden variance ÷ ñ and output variance ÷ ñ² (docs/papers/tp5.md:72, 83).
  `arms.py` was then corrected to this form (PROTOCOL.md change log, 2026-10-31).
- Hidden / output / input are found by comparing parameter shapes of two builds (the `mup` package's method), never
  names: both dims width-scaled = hidden; only fan-in width-scaled = output; otherwise input / vector.
- Head dim is fixed and heads grow, so μP keeps 1/√d_head attention (TP5.tex:2521-2525: with n_head → ∞ at fixed
  d_k the rules "already work").
- μP is width-only (Table 3): on the depth sweep, at the base width, it equals SP and is not run separately.
- An engine run refuses to start if `derivation.unresolved` is non-empty or any lr / eps / weight-decay / beta rule it
  uses is `Undetermined`. The derivation's stated assumptions are written to the results.
- Every arm: linear warmup over 2% of steps, then cosine to 10% of peak. 400 steps. Llama batch 16 sequences
  (2048 tokens); ViT batch 32 images. fp32, CPU, one thread per run.

## Conditions

| sweep | Llama | ViT | arms |
|---|---|---|---|
| **W** width | d ∈ {64, 128, 256, 512}, L 2 | d ∈ {64, 128, 256, 512}, L 2 | SP, μP, Engine |
| **L** depth | L ∈ {2, 4, 8}, d 128 | L ∈ {2, 4, 8}, d 128 | SP (= μP), Engine |

The **proxy** is d 128, L 2 (shared by both sweeps). The **targets** are d 512, L 2 and d 128, L 8.

## Grids and seeds

- lr grids are half-octave (×√2) in log₂ lr. The proxy's grid for every arm is the 7 points centred on log₂ lr = −9
  (for the engine, its base lr). Every other condition's grid is the 7 points centred on its arm's seed-1 optimum (the
  parabola vertex over seed 1's best point ± 1, else seed 1's best point) at the nearest already-run condition of the
  same sweep, rounded to the half-octave grid; conditions run outward from
  the proxy (W: 128, 64, 256, 512; L: 2, 4, 8).
- A grid whose seed-1 minimum is at an edge is extended by 2 points on that side, at most 4 times; a curve still
  without an interior minimum has an undetermined optimum.
- Seed 1 runs the grid. Seeds 2 and 3 run seed 1's best point and its two neighbours. If the seed-averaged minimum of
  those three is at an end, seeds 2 and 3 run the next point outward (and seed 1 too if missing), at most twice.
- A seed controls init, data order and nothing else; val and test sets are fixed.
- A diverged run (non-finite training or eval loss) counts as loss = ∞.

## Analysis

- **Optimum location** per (model, arm, condition): the vertex of the parabola in log₂ lr through the seed-averaged
  val losses at the seed-averaged best point and its two neighbours. Undetermined if the best is at an end of the
  3-seed points, any of the three is ∞, or the parabola is not convex.
- **Drift slope** per (model, arm, sweep): the least-squares slope of the optimum location vs log₂ width (W) or
  log₂ depth (L), in octaves per doubling. **Range:** max − min of the optimum locations.
- SP's slope uses its determined optima and is undetermined (W gate fails) with fewer than 3.
- **Seed ranges:** per seed, the optimum is the parabola vertex through that seed's losses at the final three points
  if convex with an interior minimum, else that seed's best of the three; per-seed slopes and ranges follow; the report
  gives min and max. A verdict whose per-seed slopes or ranges straddle its threshold is reported as "pass/fail
  (noise-limited)".
- SP and μP runs log the fraction of clipped steps.
- **Transfer at the targets** (the protocol's claim rule, on test loss): Engine at the target with the proxy's
  optimum base lr (the grid point nearest the proxy's fitted optimum), 3 seeds, vs tuned SP at the target (its
  seed-averaged best grid point, 3 seeds). "Engine matches tuned SP" iff the gap between the 3-seed means is within
  the larger of the two 3-seed ranges; otherwise the sign and size of the gap are reported. SP-transfer and
  μP-transfer (each arm's proxy lr at the target, 3 seeds) are reported beside them. Any of these points not run in
  the sweep is run with 3 seeds after the sweeps; they feed no optimum. At the L target μP-transfer equals
  SP-transfer.

## Gate (one verdict per model and sweep; W: protocol gate 2.1, same thresholds over the same 3 doublings; L: an extension of 2.1 to depth, not in the protocol)

- **W:** Engine's optimum is determined at every width, its range is ≤ 0.75 octaves and |drift slope| ≤ 0.25 octaves
  per width doubling; **and** SP's drift slope is < 0. Both models must pass for "transfers along width".
- **L:** Engine's optimum is determined at every depth, its range is ≤ 0.75 octaves and |drift slope| ≤ 0.25 octaves
  per depth doubling. No SP criterion (Table 3 is width-only; the protocol has no depth prediction for SP).
- μP is reported with the same statistics; it is a check of the baseline, not part of the gate.
- If Engine fails a W gate and μP also has range > 0.75 or |slope| > 0.25, the failure is read as finite-size
  first; if μP passes and Engine fails, it is an engine finding.
- A failing gate is an engine finding to diagnose (coordinate check at the failing condition,
  `validate.module_conformance`), recorded in `docs/findings_log.md`; nothing is re-tuned to pass.

## Known limits, stated now

- Below TP5's stated minimum scale for transfer (width 256, depth 4, batch 32, sequence 128, 5000 steps;
  TP5.tex:626): 400 steps, widths from 64, depth from 2.
- Warmup is 8 steps, shorter than β₂ = 0.95's ~20-step memory (kept: the protocol fixes 2%).
- With 3 depths the L slope's standard error is about 0.7× one optimum's, weaker than W's (about 0.45×).
- Budget: projected from the proxy runs' times under 4-way load; if over 6 h, drop in order μP seeds 2–3, then
  SP-/μP-transfer to 1 seed. Nothing gated is dropped.
- Byte-level text and a quarter-epoch of CIFAR-10: optima reflect early training.
- Clipping differs by arm (as in the protocol): SP and μP clip at 1.0, Engine does not.

## Follow-up: matched policies at the width target (registered 2026-10-31, before any of its runs)

The pre-registered comparison at d 512 is confounded: SP and μP clip and the engine does not; the engine decays norm
gains and biases and SP / μP do not; μP has one seed. This follow-up removes those differences; it is not part of the
gates and does not replace the results above.

- Same models, data, steps, schedule, grid, extension, seed and fit rules as above, except: **no arm clips**; **no arm
  decays 1-D parameters** (every arm decays ≥2-D tensors: SP and μP at 0.1, the engine at its rules × 0.1); μP and
  the SP- / μP-transfer points run 3 seeds. The arms then differ only in their init, lr, ε and decay coefficients.
- Conditions: d 128 (proxy) and d 512, L 2, both models; a separate results directory.
- Reported at d 512, test loss, 3-seed mean and range: each arm transferred (its proxy-optimal grid point) and tuned
  (its own seed-averaged best grid point). Claim rule as above (gap within the larger 3-seed range) for engine-transfer
  vs tuned SP, engine-transfer vs μP-transfer, and tuned engine vs tuned μP. Each arm's optimum shift from d 128 to
  d 512 is reported.

## Diagnostic: the engine's ε and matrix decay at ViT d 512 (registered 2026-10-31, before any of its runs)

Post hoc, after the matched follow-up showed the engine trailing tuned SP at ViT d 512. ε and ≥2-D weight decay are
engine coefficients (part of the treatment, not confounds); this asks whether they account for the gap.

- One arm: the engine at ViT d 512, L 2, under the follow-up's matched policies, with every group's ε set to SP's
  (1e-8) and every ≥2-D group's weight decay set to SP's (0.1); init, lr and all else the engine's. Base lr: the
  follow-up's engine proxy optimum (log₂ lr = -10.0). Seeds 1-3; its own results directory.
- Reported: test loss, 3-seed mean and range, beside the follow-up's engine-transfer and tuned SP; the claim rule
  (gap within the larger 3-seed range) for diagnostic vs engine-transfer and diagnostic vs tuned SP. If the
  diagnostic matches tuned SP and differs from the engine, ε / matrix decay account for the gap; if it matches the
  engine and not tuned SP, they do not; anything else is reported as inconclusive.

## Change log

- Before any sweep run: one 20-step d128 run per arm and width-512 timing runs (no lr grid; nothing selected) put
  the plan at 10+ h. Resized: 400 steps (was 500), Llama val / test 512 windows (was 1024), ViT val 2500 and test a
  fixed 2500 of CIFAR-10 test (was 5000 / 10000). The projection is still about 7.5 h, so both budget drops apply:
  μP runs seed 1 only, and SP- / μP-transfer use 1 seed. Engine and tuned SP keep 3 seeds; nothing gated changes.
- During the first sweep (code unchanged; it was in place before the first run), from the code review:
  - The shape rule calls a token-embedding table (an `nn.Embedding`) input, not output: its shape alone cannot tell
    it from a readout, and TP5 App. B makes the word embedding an input weight (docs/papers/tp5.md:118). Tensors with more than
    two dims whose only width-scaled dim is trailing (`pos_embed`, `cls_token`) are vector-like, so input.
  - Weight decay differs by arm, as specified: SP and μP decay every ≥2-D tensor (including `pos_embed` and
    `cls_token`) and no 1-D one; the engine decays per its rules, which include norm gains and biases. A stated
    confound, not changed.
- After the sweeps: every run was made by the code at commit 7de09e0 (11:21-15:40 UTC). Review fixes made on a
  separate branch meanwhile were merged after the last run: provenance records (so these runs have none), refusal of
  non-executable rules, separate val / test divergence, undetermined centring when no seed-1 loss is finite, the
  aggregate in the noise-limited check, reporting. None alters a record (no run diverged) or a verdict.
- Follow-up: designed after the d 512 results above were seen (post hoc against them), registered before its own
  runs. It matches clipping and 1-D decay only; ≥2-D decay remains each arm's coefficient (the engine's rules keep
  lr·wd fixed in width, μP's falls as 1/ñ). Its runs (02:21-05:09 UTC, 2026-10-31) were interrupted by a container
  restart at 03:28 and resumed from the saved runs; `experiments/hf_transfer.py` is identical across the restart
  (4668d1d, 834fecb). Afterwards, 1055bfa changed reporting only (no gate for two-condition sweeps; tuned rows carry
  the fit's reason); no record or verdict changes.
- Diagnostic: run 2026-10-31 at commit 129bb81 (clean; it differs from the code commit 21e5c4b only in
  `docs/findings_log.md`), recorded in each run's `code` field.
- 2026-11-06 (task 84): the range rules (gate range ≤ 0.75 and |slope| ≤ 0.25 with the noise-limited rule; "matches"
  within the larger 3-seed range) are replaced by `experiments/verdicts.py`'s calibrated tests, shared with HDiT. Gate:
  optimum determined and `drift_fixed` within τ = h/(2D) (D = 2 for both sweeps: τ = 0.125 octave per doubling); SP's
  criterion `drift_negative`. Claims: paired by seed (a seed sets init and data order), TOST / non-inferiority at
  Δ = κ_lcb h²/8 from the proxy's Engine curve, κ from seeds 2-3 (1 df, t = 6.31: Δ is mostly undetermined at r ≳ 0.15
  on the non-sequential CPU path; noncentral t, 63 % determined at r = 0.1, 45 % at 0.15, 28 % at 0.25). A tuned
  point's best was chosen with seed 1's grid,
  so tuned rows (and the claims with one, paired on the seeds both rows ran) use seeds 2, 3, not seed 1. The default
  protocol's one-seed μP rows are unpaired or, tuned, absent, so their claims are untested. An engine failure that is only unshown reads "unshown", not the registered "engine
  finding" (that reading needs a failure the data show). Reports change with the helpers; the CPU results in findings were judged under the
  range rule.
- 2026-11-08, after the sweeps, analysis only (no run or selection changes): the engine verdict's residual-SE drift
  test (`verdicts.drift_fixed` / `drift_negative` on the seed-mean vertices) is removed; the verdict fails on an
  undetermined optimum and is otherwise undecided (never passes), and the drift slopes are reported as descriptive.
  Reason (task 96 re-review): per-seed tilts shared across conditions move every vertex along a line, leaving ~0
  residual and an uncertain slope; at a true drift τ = 0.125 the shipped planner → fits → verdict declared fixed in
  229/500 draws (W sweep, tilt sd 0.2 octave per doubling, run and shift noise 0.002 nat, κ = 1; the reviewer's
  228/500). Gate 2.1's calibrated test (`verdicts.optimum_drift`) needs compared seeds on seed 1's whole window; here
  seeds 2, 3 run best ± 1 and shifts their own losses choose, and 2 compared seeds have no power even on the window
  (0/200 at drift 0 under those tilts), so no decision is made until a registered design gives it one. SP's falling
  criterion and the μP readings go with it. The CPU results in findings were judged under the range rule.
