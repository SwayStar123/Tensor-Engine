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
| **μP** | TP5 Table 3 (Adam), base-width form (`docs/papers/tp5.md`); width-scaled dims found by comparing parameter shapes of two builds (as the `mup` package does); width only | as SP; hidden and output lr ÷ ñ; against SP's constant std, hidden init var ÷ ñ and output ÷ ñ² (ñ = width / base width) | lr on the proxy only |
| **Engine** | `trace` → `derive_for(…, ADAM)` → `parameterize(…, ADAM, MultiplierFree(), training=TrainingScale.weak_force())`; `Traced.init_` and `Traced.param_groups` (ratios: width, experts, depth, batch, tokens) into `torch.optim.AdamW` | engine per group; base β (0.9, 0.95), ε 1e-8, wd 0.1 at the reference (proxy) point; no clipping (the theory is silent on it) | base lr on the proxy only |

- Every arm uses the same schedule: linear warmup over 2% of steps, then cosine to 10% of peak.
- lr grids are half-octave (×√2).
- An engine run logs the derivation's stated assumptions. It refuses to start if `derivation.issues` is non-empty or
  any rule it uses is `Undetermined`.

## Stages of evidence

Batch B is counted in sequences of 1024 tokens. A "grid" is 7 half-octave lr points, extended by 2 points when the
minimum is at an edge. Seeds: seed 1 runs the full grid; seeds 2 and 3 run the best point and its two neighbours. P's
Engine arm adds seeds at its anchor (seed 1's best ± 1) in looks until κ's lower bound is precise ("Paired verdicts").

| stage | Llama | DeepSeek | arms | shows |
|---|---|---|---|---|
| **W** width | d ∈ {256, 512, 1024, 2048}, L 8 | d ∈ {256, 512, 1024, 2048}, L 2 | all | (a) landscapes vs width |
| **L** depth | L ∈ {4, 8, 16, 32} at d_L | L ∈ {1, 2, 4, 8} at d_L | all | (a) landscapes vs depth |
| **D** duration | proxy at ¼, 1 and 4 × its tokens | — | SP, Engine | duration rule check |
| **P** proxy | d 512, L 8, 20 tok/param, B 128; grid of 9 points × 3 seeds (Engine: more seeds at its anchor) | d 512, L 2, same | SP (= μP at the proxy), Engine | the only tuning of SP-transfer, μP and Engine |
| **T** target | see the budget table; 20 tok/param, B 256 / 512 | see the budget table | all | (b) final loss, (c) tuning compute |

- **W and L** use a fixed B = 256 and fixed tokens D_W per variant, so they test pure width / depth transfer.
- **T:** the engine transfers width, depth, batch and duration at once from P.
- **Target runs** (n per architecture: the power rule of "Paired verdicts"):
  - Engine: seeds 1..n at the P optimum.
  - Tuned SP: 5 grid points × 1 seed, centred on the extrapolation of the SP optima in W (a linear fit of log₂ lr*
    vs log₂ non-embedding params), then seeds 2..n at its best point.
  - SP-transfer (P's SP optimum): 1 seed.
  - μP-transfer: 1 seed.
- **β control (pre-registered):** Engine runs at the target, seeds 1..n (paired with the Engine's), identical to the
  headline Engine runs except that every group's betas are held at the proxy values (0.9, 0.95). The headline Engine
  arm keeps the derived betas whatever this control shows. The control is reported next to it.

## Deliverables and analysis

- **(a)** Val loss vs log₂ lr per width / depth / duration for each arm.
  - Optimum location: a parabola fit in log₂ lr over the best point ± 1 (seeds averaged).
  - Drift slope per arm: the least-squares slope of the optimum location vs log₂ width (or log₂ depth).
- **(b)** Test loss at the target: Engine (n-seed mean) vs tuned SP, SP-transfer, μP-transfer and the β control;
  against tuned SP and the β control, the paired mean gap with its two one-sided 95% bounds and the verdict.
- **(c)** Tuning GPU-hours per arm. For the transfer arms this is the P sweep; for tuned SP it is the target sweep.
  Landscapes are evidence, not tuning, and are counted for no arm.
- **Claim rule:** "Engine matches tuned SP" iff the TOST of "Paired verdicts" shows the Engine's test loss
  equivalent to tuned SP's within Δ, at seeds 1..n. Otherwise the sign and size of the paired gap are reported.
- A diverged run counts as loss = ∞.

### Paired verdicts

`experiments/verdicts.py`. Every verdict comparing two arms runs on their per-seed differences, at a registered
tolerance Δ.
- **Pairing.** Every release arm seeds its init (`torch.manual_seed`) and data order (`Order`) from the run's seed, so
  two arms' runs with the same seed share the data order exactly. The init pairing is approximate: different arms
  draw from the same RNG stream at different scales. bf16 non-determinism makes even a rerun of one seed a nearly
  independent draw ("Where σ comes from", σ_prec), so the pairing correlation may be small. Compared arms must have
  the same seeds.
- **Tests,** each at 0.05: non-inferiority (one-sided paired t: mean difference ≥ Δ rejected) for the one-sided uses;
  TOST (both one-sided tests: the 90% interval inside (−Δ, Δ)) for "matches". Normal differences are assumed (an
  approximation: `experiments/paired_power.py` also runs the size table with Student-t₃ differences as a robustness
  check).
- **Δ = κ_lcb h²/8** per architecture. The half-octave grid leaves a grid-tuned point up to h/2 from its optimum,
  costing up to κh²/8 ("Noise floor and power"). A gap below that is one two perfectly tuned arms can show by grid
  placement alone, so no smaller Δ is meaningful; a larger one would be a choice, not derived. κ_lcb is a one-sided
  lower confidence bound on κ from P's Engine curve (μP gauge, val loss), found sequentially. Seed 1 chooses the anchor
  (its argmin, ± 1: the three lrs where the other seeds run), so its loss at the centre is biased low and it is left
  out of κ̂: κ̂ = (ȳ₋ − 2ȳ₀ + ȳ₊)/h² from the per-lr means of seeds 2..1+s, SE = √(6/s)·σ̂_res/h² (σ̂_res the two-way
  seed × lr residual sd over the three points, 2(s − 1) df: the seed shift cancels in the second difference),
  κ_lcb = κ̂ − t·SE (`verdicts.curvature_bound`).
  - **Looks (registered).** s ∈ `verdicts.LOOKS` = (2, 4, 8, 16, 32, 64), each look's bound one-sided at `LOOK_LEVEL` =
    0.05/6. Looks are numbered from 1: look j uses seeds 2..1+s_j (look 1 = seeds 2–3, P's seeds phase; look 2 = seeds
    2–5, ...), and the ladder's `kappa-j` phase runs look j's new seeds. Until a look's bound is precise (positive and ≥
    `PRECISION` = 1/√2 of κ̂, so n ∝ Δ⁻² is within 2× of its plug-in) or the last look is in, the ladder's `kappa-seeds`
    phase (P's Engine arm only, both architectures) runs the next look's new seeds at the anchor's three lrs. Δ = κ_lcb
    h²/8 uses the largest positive bound walked (`verdicts.walk`). Measured in Stage 2 before any target run. Stopping
    at a barely positive bound inflated n 4-19×.
  - **Why a bound.** Bonferroni over the registered looks: P(some look's κ_lcb > κ) ≤ 0.05 (normal noise), however the
    looks are correlated, so P(Δ_lcb > Δ) ≤ 0.05 whichever look stops or bound is taken. Each test's rate under its null
    at the true Δ is then ≤ 0.05 and the unconditional rate ≤ 0.10, derived. n is planned at the plug-in Δ_lcb and σ̂,
    so the realised power is not exactly 0.95. `experiments/paired_power.py` checks the chain through `analyze`.
- **Seed count n** per architecture: the smallest n ≥ 2 at which TOST has power ≥ 0.95 at a true difference 0 (the same
  rule and power as gate 1a.1's; it bounds non-inferiority's power at 0 from below), with spread σ̂_d = √2·max(σ̂_E,
  σ̂_SP). σ̂² per arm: the across-seed sample variance pooled over P's best ± 1 lrs (the SP arm's seeds 1..3 at each;
  the Engine arm's seeds 1..1+s of the last look walked, all its seeds there: more df), seed shift included (paired
  differences share it only partly) and seed 1's selection too (a few percent on σ̂²; n is a plug-in); √2 assumes no
  pairing correlation, conservative when it is ≥ 0.
- **Proxy to target (assumption, stated):** Δ and n come from P's val loss; the target verdicts use test loss at T.
  κ carrying over is an assumption (transfer fixes the optimum's location, not the curvature at another scale and
  duration); σ does for SP, and shrinks with width for the Engine (σ_init), so n is conservative there. One Δ per
  architecture serves both exploratory gauges (from the μP gauge's curve).
- **Undetermined:** no positive κ_lcb in any look walked (the noise is then too large for the protocol to resolve its
  own grid), or no interior minimum, gives no Δ, and a zero or non-finite spread no n; the verdicts needing them FAIL
  and the target phase is not generated. While the next look's runs are absent and the walk is not done, Δ is pending,
  not undetermined. A diverged Engine seed 2.. at P's anchor leaves κ, hence Δ, undetermined (its table has a non-finite
  loss); a diverged seed 1 (not in κ's table) or SP seed leaves Δ determined and only σ̂ and n undetermined. Either way
  gates 2.3 and 2.4 fail (and 2.5, stability, which sees the divergence); the ladder
  stops before the target phase with that reason (`kappa-seeds` or `target` fails with "diverged seed at its anchor"),
  so parity and X wait until it is fixed.
- **Divergence** (loss ∞): a diverged seed of the tested arm fails both tests; a seed where only the reference
  diverged is dropped from non-inferiority (the remaining finite pairs are tested; fewer than 2 fail: no test is
  possible, so a control diverged at all but one seed FLAGs gate 2.4 and tuned SP diverged at all but one seed fails
  2.3) and fails TOST. Reports list the dropped seeds.
- **Winner's curse:** tuned SP's seed 1 at its best point is the minimum of its grid, biased toward SP: conservative
  for non-inferiority, but for TOST it can shrink a real Engine advantage toward "matches". Exploratory (c)'s seed 1
  at its retuned argmin biases (c) low: anti-conservative for its non-inferiority against (a).

## Noise floor and power (derived; changes no arm, gate, grid or seed count)

Notation: x = log₂ lr, h = ½ octave, L(x) ≈ L* + κ(x − x*)²/2 near the optimum, d = x* − (fit centre), s seeds per
fitted point, σ = std of final val loss across seeds at fixed lr after removing each seed's common shift (a seed sets
init and data order, so its lrs share a shift, which cancels in a vertex fit with the same seeds at every point, and a
tilt, which is a real per-seed optimum shift). r = σ/(κh²) is the noise over twice the loss rise one grid step away.

- **Vertex SE (small noise).** δx̂ = [(ε₋ − ε₊) − (2d/h)(ε₋ − 2ε₀ + ε₊)]/(2κh), so
  SE(x̂)² = σ²(1 + 12d²/h²)/(2sκ²h²) = r²h²(1 + 12d²/h²)/(2s). Valid while the second difference's noise
  √(6/s)·σ ≪ κh² (Monte Carlo, `python -m experiments.optimum_power`: within 5 % at r ≤ 0.1, about +25–45 % at
  r = 0.25, ×2–3 at 0.5).
- **Seeds to separate two optima Δ octaves apart** (size α, power 1 − β, equal σ, κ):
  s ≥ (z₁₋α/₂ + z₁₋β)² r²h²(1 + 12d²/h²)/Δ²; at 5 % / 80 %, h = ½, d = 0: s ≥ 1.96 r²/Δ².
- **The protocol's estimator** (seeds 2, 3 run at seed 1's best ± 1; the fit takes best ± 1 of the seed-averaged
  curve, whose other points carry seed 1 only) is outside the small-noise regime at realistic r. Monte Carlo SE
  (octaves, per-seed shift 1σ): r = 0.25 / 0.5 / 1 → 0.075 / 0.17 / 0.32 at s = 3; 0.042 / 0.12–0.16 / 0.31 at
  s = 16. Extra seeds at best ± 1 buy little once r ≳ 0.5, because the fit mixes in seed-1-only points. At s = 3,
  the Δ resolvable at 5 % / 80 % is 2.8·√2·SE ≈ 1.2 r octaves.
- **Gate 2.1, size and power** (`python -m experiments.optimum_power`: the protocol's estimator, s = 3, offset 1σ, four
  widths, 4000 draws; Llama τ 0.125 / DeepSeek τ 0.158; P(pass) of `drift_fixed` at the null edge β = ±τ, at β = 0, at
  a mutant β = 2τ; SP's `drift_negative` at β = 0 and at β = −0.5):

  | r | edge ±τ (L / D) | β = 0 (L / D) | β = 2τ (L / D) | SP β = 0 | SP β = −0.5 |
  |---|---|---|---|---|---|
  | 0.25 | 0.058–0.065 / 0.059–0.068 | 0.70 / 0.81 | 0.000 / 0.000 | 0.048 | 0.999 |
  | 0.5 | 0.042–0.043 / 0.041–0.046 | 0.15 / 0.23 | 0.001 / 0.001 | 0.047 | 0.925 |
  | 0.75 | 0.026–0.027 / 0.027–0.033 | 0.06 / 0.10 | 0.003 / 0.001 | 0.053 | 0.773 |
  | 1 | 0.014–0.017 / 0.024–0.026 | 0.02 / 0.05 | 0.005 / 0.003 | 0.050 | 0.627 |

  Size is at most 0.05 from r = 0.5 on. At r = 0.25 the protocol's vertex estimator makes the test slightly
  anti-conservative: measured 0.058–0.068 at level 0.05, because the test's normal approximation does not hold for the
  vertex's law at that noise; registered as an approximation, the level is unchanged. **Power is low:** four widths
  leave 2 df, so at r ≥ 0.5 a truly fixed engine passes in 2–23 % of pilots (r = 0.25: 70–81 %); gate 2.1 then FAILs for
  lack of evidence, not for drift (a decision for the user: more widths, more seeds, or a wider τ with a source). A
  drifting engine (2τ) almost never passes; SP's falling optimum is shown at 0.63–1.00.
- **Former claim rule:** "match" iff |mean gap| ≤ larger 3-seed range. P(match) at a true gap δ = 0 / 1 / 2 / 3 /
  4 σ: 0.95 / 0.85 / 0.55 / 0.24 / 0.06 (s = 3); 1.00 / 1.00 / 0.98 / 0.73 / 0.27 (s = 10): more seeds made it more
  lenient (numbers from the removed rule's Monte Carlo, `experiments/optimum_power.py` in git history). Replaced by
  "Paired verdicts" (change log 2026-11-06).
- **Seed count of the paired verdicts.** With σ_d = √2σ, Δ/σ_d = 1/(8√2 r), and the power rule (`verdicts.seed_count`)
  gives, at the true Δ (the realised counts, from Δ_lcb ≤ Δ, are larger: see "Realised counts"):

  | r | 0.05 | 0.1 | 0.25 | 0.5 | 0.75 | 1 |
  |---|---|---|---|---|---|---|
  | n | 6 | 19 | 106 | 418 | 937 | 1665 |
  | T multiplier (3n + 6)/13 | 1.85 | 4.85 | 24.9 | 96.9 | 217 | 385 |
  | T GPU-h small / medium | 295 / 3.9k | 775 / 10k | 4.0k / 53k | 16k / 205k | 35k / 459k | 62k / 815k |
  | T GPU-h large | 15k | 40k | 207k | 805k | 1.8M | 3.2M |
  | DeepSeek exploratory extra GPU-h | 11 | 60 | 389 | 1.6k | 3.5k | 6.3k |

  Per architecture the T column counts 5 SP grid + 2 SP seeds + 3 Engine + 1 β control + 2 transfer = 13 equal-cost
  runs, now 5 + (n − 1) + n + n + 2 = 3n + 6 (the same n for both architectures; T figures 160 / 2118 / 8310 incl.
  β control, no contingency). The exploratory extra is 3 arms × 2 gauges × (n − 3) P-shape runs at ≈ 0.63 GPU-h per P run.
  **At r ≳ 0.25 the target budget grows by an order of magnitude or more.** That is the price of resolving the grid's
  own resolution κh²/8. n is driven by TOST (the "matches" report); non-inferiority alone would need about 20% fewer.
  The Compute table's totals still assume 3 seeds.
- **The decision (the user's).** r is measured from Stage 2's P runs first; `ACCEPT_SEEDS` stays the gate before the
  target phase; the budget decision is the user's then. Accepting the counts, or registering a wider Δ with a source
  before any stage, is that decision. The realised table below is what the user decides from.
- **Realised counts** (`python -m experiments.paired_power`, ≈ 3.5 min: synthetic P curves with a per-seed shift and
  independent run noise; the Engine arm's seeds 2..65 at its anchor, the analysis reading only up to the last look
  walked; Δ_lcb from `arch_tolerance` through the looks (2 .. 64 seeds at level 0.05/6), n from the power rule at Δ_lcb
  and the Engine's pooled σ̂ (all its seeds to the last look) and the SP arm's 3-seed σ̂). Look rows: 2000 draws per
  r (±0.010 at 0.95); verdict rows: 60 draws per r (±0.076 at a rate of 0.1, 95% binomial), the verdict drawn from the
  sample mean and variance's laws since n reaches 10⁵ (`non_inferior_passes`, checked against `non_inferior`).

  | r | 0.1 | 0.25 | 0.5 | 1 |
  |---|---|---|---|---|
  | P(Δ undetermined after all looks): gates 2.3 / 2.4 FAIL | 0.000 | 0.000 | 0.000 | 0.013 (0.017 in the 60-draw chain) |
  | last look walked, 2 / 4 / 8 / 16 / 32 / 64 seeds (%) | 10 / 52 / 38 / 0 / 0 / 0 | 1 / 2 / 9 / 57 / 31 / 0 | 0 / 0 / 0 / 1 / 7 / 92 | 0 / 0 / 0 / 0 / 0 / 99 (1.3 undetermined) |
  | extra P Engine runs per architecture beyond seeds 2..3, median (mean, max) | 6 (10, 42) | 42 (54, 90) | 186 (178, 186) | 186 (186, 186) |
  | median Δ_lcb / Δ, given determined | 0.79 | 0.78 | 0.75 | 0.52 |
  | coverage P(Δ_lcb ≤ Δ or undetermined) (≥ 0.95) | 0.984 | 0.974 | 0.959 | 0.952 |
  | n, median (quartiles) | 34 (25, 46) | 188 (155, 226) | 794 (631, 1114) | 7226 (4006, 18130) |
  | non-inferiority rejects at gap = Δ (unconditional, ≤ 0.10) | 0.00 | 0.02 | 0.00 | 0.02 |
  | fails at gap = 2Δ (unconditional) | 1.00 | 1.00 | 1.00 | 1.00 |

  Target cost at the realised median n, by the same arithmetic ((3n + 6)/13 × the T column; one n for both
  architectures; no contingency) and the extra P cost per architecture (186 runs at most × 0.63 GPU-h per P run, 117
  GPU-h; with seeds 2..3's six, the 192-run anchor is 121):

  | r | 0.1 | 0.25 | 0.5 | 1 |
  |---|---|---|---|---|
  | n (median) | 34 | 188 | 794 | 7226 |
  | T multiplier | 8.3 | 43.8 | 184 | 1668 |
  | T GPU-h small / medium | 1.3k / 17.6k | 7.0k / 92.9k | 29k / 389k | 267k / 3.5M |
  | T GPU-h large | 69k | 364k | 1.5M | 13.9M |
  | extra P GPU-h per architecture, median (mean) | 3.8 (6.3) | 26 (34) | 117 (112) | 117 (117) |

  The sequential design replaces "Δ undetermined → the gates FAIL" (33 / 71 / 86% of pilots at r = 0.25 / 0.5 / 1 with κ
  from seeds 2 and 3 alone) by more P seeds: Δ is determined in all 2000 draws at r ≤ 0.5 and in 98.7% at r = 1. Looks
  stop at a precise bound, so n is within 2× of its plug-in at the walked bound and 1.8-4.3× the true-Δ count (19 / 106
  / 418 / 1665); at r ≳ 0.5 almost every pilot walks to 64 seeds and keeps the largest bound. The budget at r ≳ 0.25 is
  far beyond what the ladder carries (Compute), which is why it is the user's decision after r is measured. The tests
  stay conservative at the true boundary (Δ_lcb ≈ 0.5-0.8 Δ) and fire on the 2Δ mutant. Coverage 0.95-0.98 (≥ 0.95) is
  the Bonferroni conservatism of the six looks (0.952 at r = 1: the one place it is tight).
- **Blur of a measured optimum in loss.** Excess loss κ·E(x̂ − x*)²/2 = σ·SE²/(2rh²): ≈ 0.18 σ·r at s = 3, so
  misplacing the lr by its own noise costs < σ for r ≤ 1. The Engine target uses P's seed-1 grid argmin
  (`sweep.proxy_lr`), not the fitted optimum: quantisation alone costs ≤ κh²/8 = σ/(8r).

**Where σ comes from** (task 17 parts 1–3, `experiments/width_butterfly.py`; toy-sized, stated not proven here).
σ² = σ²_init + σ²_data + σ²_prec.
- Loss noise is first order in function divergence: L(f_a) − L(f_b) = ⟨∇_f L, f_a − f_b⟩ + O(D_f²), and ∇_f L ≠ 0 at
  a trained net's val loss (softmax − label ≠ 0), so σ_L = c·D_f with c a task statistic (assumption: smooth L,
  generic direction); only the mean shift is O(D_f²).
- σ_init: engine ∝ n^-½ at step 300 (same-data seed null D_f slope −0.45), SP not (−0.15 fixed lr); at saturation it
  fell like n^-0.38 (64-512), not n^-½, so σ²_init ∝ n^-0.76. σ_data: the TP limit is deterministic given the data,
  not across data orders, so σ_data has no width taming (prediction). Engine: σ²(n) = σ²_data + a²·n^-0.76 (measured
  exponent, 64-512; the rate after init is assumed, not computed by the engine), so the narrowest W width still sets
  gate 2.1's noise; κ width-independent is the transfer assumption itself.
- σ_prec: every release run is non-deterministic bf16 (`deterministic: False` outside 0.2 / 1a.3). Rounding seeds a
  divergence (~√K·u for reordered K-term sums, ~2√u after Adam's first step) that grows: on the toy, bf16-vs-fp32 D_f
  was 0.09 of the seed null at step 300 and saturated at 0.79 of it by step ~3000 at every width (10k-step addendum),
  so over a release horizon σ_prec ≈ 0.8 σ_init: a rerun of the same seed is a nearly independent draw, not a
  replicate. Gate 1a.3's 1e-3 tolerance over 60 steps is predicted to hold unless an fp32 escape fires; unmeasured
  at release widths (the CPU toy's escapes grow with width).

**Plugging in the pilot.** σ and κ are task statistics; the engine does not supply them. κ̂ = 2a of the parabola fit
(1a.2 gives it, seed 1 only, so no σ̂). σ̂ first comes from Stage 2: the lr × seed two-way residuals of P's 9 × 3 grid
(16 df) and of each W landscape at best ± 1 (4 df). With r̂ = σ̂/(κ̂h²), read SE, gate 2.1's false-fail rate and seeds
from above, or rerun the Monte Carlo at r̂. Illustration only, not a
measurement: σ = 0.005 nats and +0.02 nats one octave off (κ = 0.04) give r = 0.5, SE ≈ 0.17 octaves, gate 2.1
false-fail 1–4 %, Δ ≈ 0.65 octaves resolvable with 3 seeds.

## Exploratory arm: cross-architecture constants (not part of the headline claim)

**Question.** Can base constants tuned on the Llama proxy be used directly on the DeepSeek proxy? Both use the same
data, tokenizer and tokens per parameter.

**Theory status.** The engine does not imply this. It fixes exponents only.
- Each group's O(1) constant depends on the model and the data. These generally differ between architectures, and
  some DeepSeek groups have no Llama counterpart.
- Pre-registered expectation (H0): the transferred constants lose to DeepSeek's own by more than Δ, and at
  least one role's optimum shifts by ≥ 1 octave.
- Stated hypothesis (H1, the u-μP intuition): under the unit-scaling gauge (`UnitInit`), the per-role optima are
  closer across the two architectures than under the μP gauge.

Each outcome is informative:
- (b) or (c) non-inferior to (a) within Δ is evidence that this pair of tasks shares its constants.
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
   the global optimum, is that architecture's constants. Runs at m* use 3 seeds (DeepSeek's: n_ds, below).
3. Arms on DeepSeek P:
   - (a) DeepSeek's own constants.
   - (b) Llama's global base lr and Llama's m*, applied zero-shot to the matched roles.
   - (c) Llama's m* with the global base lr re-tuned on DeepSeek: a 7-point grid, then seeds 2..n_ds at its best.
   - (a), (b) and the best of (c) use seeds 1..n_ds, n_ds DeepSeek's count ("Paired verdicts").
   - (d) Theory-converted constants: the recipe of `docs/research/cross_arch_conversion.md` §6, μP gauge only,
     specified below. It is pre-registered here before any exploratory run.
4. Report:
   - the paired gaps (b − a) and (c − a) in val loss, with their TOST verdicts at DeepSeek's Δ;
   - per role, the optimum shift log₂(m*_DeepSeek / m*_Llama) in octaves;
   - the H1 comparison: the sum over roles of |shift| in each gauge.
5. If (b) or (c) is non-inferior to (a) within DeepSeek's Δ in val loss, seeds 1..n_ds, in either gauge, run one
   DeepSeek target-scale run (T shape, seed 1) with the transferred constants, next to the Engine DeepSeek target run.
   This runs in Stage 3 for MEDIUM.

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
| 1a.1 coordinates | `coord.py`, widths 128 / 256 / 512 / 1024, each model's seed count derived by the power rule below from a pilot at these widths, in the same job (`slurm/coord_chain.sh`: pilot, `seeds.py`, gate; the count is recorded in `coord/<arch>.count.json`; a CPU number is never used), at init and after 10 steps at lr 2⁻⁸ (engine base) / 2⁻¹⁰ (SP, μP), both models, every arm. The per-width-doubling log₂ slope of the RMS of every residual stream (over its blocks) and every loss input (the logits), at init and of its change since init, lies within ±0.15 of the exponent the engine derives for that arm and quantity (Engine: its derivation; SP, μP: `solve.evaluate` of the arm's init and lr width exponents); a quantity without a derived exponent fails (change log 2026-11-03). A quantity whose slope a crossover along width moves (`Derivation.crossover_reach`: a claim's dropped finite-width term set by a fixed count; the derivation's sweep re-run on the ray with that claim's value probed down and up, so a crossover reaches only the rows it moves, in the direction it moves them) is compared one-sided: measured ≤ e + 0.15 where every reaching crossover lowers it, measured ≥ e − 0.15 where every one raises it (the claim read with a negative coefficient, e.g. P_eff in a sign update's 1/P_eff). Beyond that side, their joint law RMS^q = a·n^{qe} + Σᵢ bᵢ·n^{q(e−gᵢ)} (q = p/κ and gᵢ = κ·(leading − dropped exponent), p the claim's power, κ the row exponent's derived coefficient on the claim's value; e.g. RMS² = a + b·n₀/n; q < 0 where they raise it) is fitted per seed over the widths (least squares relative to each width's seed mean; cross terms of crossovers acting multiplicatively are omitted, an approximation that biases toward failing). The law must hold, its lack-of-fit F against the seeds' pure error ≤ the F quantile, and its a must be significantly positive, a's seed mean over its standard error ≥ the one-sided Student-t quantile (seeds − 1 df); both at 0.05 / 2 per model run over that run's low-side fits (Bonferroni). 0.05 is the gate's stated rate of failing an arm whose law holds and of passing one whose law has no leading term (registered 2026-11-04). No more widths than the law's terms, fewer than two seeds, or seeds that do not vary leave the law unidentifiable: undetermined (change log 2026-11-04). **Seed count (power rule):** per model, the smallest count ≥ 2 at which every low-side t-test has power ≥ 0.95 at its level, the noncentral t with the effect a and the per-seed spread of a measured in that model's pilot (`coord.py --pilot`: seeds 101–103, disjoint from the gate's 1..n; `seeds.py`; the gate runs `coord.py --count`, which refuses a count derived at other widths or steps or from a pilot not on a GPU); a pilot with a ≤ 0, a non-finite or zero spread, or an undetermined or missing row supports no count and is reported (change log 2026-11-04, power rule). A row reached by a crossover of a claim that is not an identity, by one moving it both ways or whose coefficient is not derived (the small probes' sides move it by different amounts, or the raised sweep diverges without periodic growth; or a raised sweep lifts a gain-1 cycle: its growth per hop is recorded by convention, but the row mixes powers of the claim with weights not derived, so its law is not; change log 2026-11-06), by crossovers lowering and raising it, or by laws of different powers is undetermined and fails (change log 2026-11-04, crossover direction). coord.py labels a run not on a GPU `CPU check` and records its device; collect fails a coord result that is not the gate on a GPU. A row of SP, outside the theory's domain, undetermined because it rests on a rule requirement violated along width (`Derivation.unsound`), is reported, not gated; every other undetermined row fails, on every arm (change log 2026-11-04); the others are two-sided (change log 2026-11-03, crossovers). The engine arm also passes `validate.module_conformance` at tolerance 0.4 on both models (widths 128 / 256 / 512, depth 2 / 4 / 8 blocks, experts 4 / 8 / 16, every other stack at 2 blocks; a measurement error fails; change log 2026-10-30), at 3 seeds in the gate run only: the power rule derives the count for the low-side t-tests, and the ±0.4 band is no test with a derived power, so the pilot does not run it and the count file does not set its seeds. | the engine's derived exponents per arm | engine failure: stop and report it as an engine finding. μP / SP failure: fix the baseline code. |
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
| 2.1 engine optimum fixed | Engine's fitted optimum over W widths 256 to 2048 (Llama and DeepSeek), per architecture: the least-squares drift slope is shown within ±τ octaves per doubling (`verdicts.drift_fixed`, TOST at 0.05, SE from the fit's residuals, 2 df, so wandering widens it), τ = h/(2D) with D = log₂(MEDIUM's target width / the proxy width) read from the sweep's shapes (Llama 2048/512: τ = 0.125; DeepSeek 1536/512: τ ≈ 0.158): the transferred optimum misses MEDIUM's by \|β\|D, costing κ(βD)²/2 ≤ the grid's Δ = κh²/8 iff \|β\|D ≤ h/2. SP's slope is shown negative (`verdicts.drift_negative`, one-sided 0.05). | the half-octave grid spacing; for SP, TP5 Table 3 (SP Adam needs lr ∝ 1/fan_in for hidden weights) | stop; diagnose the coefficients (coord check at the failing width, `module_conformance`); report as an engine finding; no MEDIUM |
| 2.2 parity | SP Llama with d 768, L 12, B 512, lr 6e-4, warmup 715 steps, 10B tokens (build-nanogpt's GPT-2-124M settings) reaches a test loss below the OpenAI GPT-2 124M checkpoint's loss on our test split. build-nanogpt's 124M run passes that checkpoint within 10B FineWeb-Edu tokens; the margin is unpublished, so only the inequality is used. | `gpt2` checkpoint evaluated by `gpt2_reference.py` | stop; audit data / loss / loop |
| 2.3 transfer | per architecture, Engine's test loss at the pilot target non-inferior to tuned SP's within Δ, seeds 1..n ("Paired verdicts"); FAIL without Δ or n, or if tuned SP diverged at every seed-1 target grid point (no baseline) | tuned SP | stop and diagnose before MEDIUM |
| 2.4 β control | report the paired Engine − control gap. FLAG to the user before MEDIUM unless the Engine is non-inferior to the control within Δ, seeds 1..n. The headline arm stays as pre-registered. | Engine headline runs | decision for the user |
| 2.5 stability | no divergence at the best grid point or its neighbours in any seed, and every curve, exploratory (X) ones included, has an interior minimum after at most one 2-point extension (both its seed-1 best and its seed-averaged minimum) | — | widen / shift the grid for MEDIUM (logged) |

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
- **Seeds:** the totals assume 3 target seeds; the paired verdicts' counts and their cost are in "Noise floor and power".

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

Every command runs from the repository root on a login node. In every new login shell, first run (after
`jutil env activate -p <project>`, which sets `$SCRATCH`):

```bash
export ACCOUNT=<project> RELEASE_ROOT=$SCRATCH/release RELEASE_VENV=$SCRATCH/release-venv
source experiments/release/slurm/env.sh
```

`env.sh` loads the modules that provide torch and numpy and sets `release_python` (the venv's Python, inside the
container under the Apptainer fallback); a bare `$RELEASE_VENV/bin/python` would miss both. Every stage script checks
its inputs and fails before `sbatch` with a one-line message naming the fix; `--dry-run` prints what it would submit.
GPU-hours use the assumed MFU (Compute) until Stage 1b replaces it; wall times assume the jobs start at once.

0. **Locally (any CPU machine), before anything is submitted:** `python -m pytest tests/test_release_*.py` and the
   end-to-end dry run, which runs download (from a local stand-in hub), tokenize, every arm × architecture, STOP /
   SIGKILL / resume, advance and collect offline (≈ 5 min on 4 cores):

   ```bash
   python -m experiments.release.dryrun --root /tmp/release-dryrun
   ```

1. **Environment** (once; minutes):

   ```bash
   bash experiments/release/slurm/setup_env.sh
   ```

   `setup_env.sh` installs the pinned `slurm/requirements.txt` as binary wheels only and fails if any of them would
   replace the module's torch or numpy.
2. **Download** (login node, the only networked step; hours). It picks the file count for 26B train tokens (MEDIUM's
   need, so the data is tokenized once) from the remote sizes at an assumed 2 bytes per token with a 25% margin.
   Resumable: rerun after an interruption and it skips complete files. It also fetches the GPT-2 tokenizer and the
   GPT-2 124M checkpoint for gate 2.2.

   ```bash
   "${release_python[@]}" -m experiments.release.preprocess download --out "$RELEASE_ROOT/source" --train-tokens 26000000000
   ```

3. **Tokenize** (1 booster node, CPU only, ≤ 4 h; billed as a node, ≤ 16 GPU-h). Its log reports the train tokens; they
   must be ≥ 11B for Stages 1–2 (the parity run needs 10B) and ≥ 26B for MEDIUM. If short, download more files, delete
   `$RELEASE_ROOT/data` and resubmit.

   ```bash
   sbatch --account="$ACCOUNT" experiments/release/slurm/preprocess.sbatch
   ```

4. **Preflight** (login node, minutes; it hashes every shard). It checks the install's binaries against the machine
   (aarch64), that nothing shadows the module's torch / numpy, the paths (absolute, writable, not under `$HOME`), the
   disk needed for the variant's checkpoints, and that everything later stages read is present offline. Fix every
   `PREFLIGHT FAIL` line before submitting.

   ```bash
   "${release_python[@]}" -m experiments.release.check_env --preflight release --variant small
   ```

5. **Stage 1a** (one array of 1-node elements, 4 tasks each: 126 tiny-landscape runs, 8 resume runs, 2 coordinate
   chains (pilot, seed count, gate: `slurm/coord_chain.sh`); ≈ 6 GPU-h of training at the assumed MFU, but start-up
   dominated (compile, engine trace): budget ≤ 1 h per element apart from the coordinate chains (two coord runs each,
   change log 2026-11-04; each run's derivations and crossover probes on the node's CPU, measured on a 4-CPU box:
   Llama ≈ 5 s, DeepSeek ≈ 55 min, of which the SP arm's unsettled derivation ≈ 51 min, change log 2026-11-05),
   ≤ 140 GPU-h).

   ```bash
   bash experiments/release/slurm/stage1a.sh
   ```

   ```bash
   "${release_python[@]}" -m experiments.release.collect --stage 1a --root "$RELEASE_ROOT"
   ```

6. **Stage 1b** (if 1a passes): the 2-node environment job (≤ 30 min, ≤ 4 GPU-h; it first reruns the environment preflight with CUDA and the
   CPU mask on every rank), the throughput benches (60 steps per micro-batch per shape, ≈ 4 GPU-h) and then the 2-node
   requeue job (two or three 20-min slices, ≤ 8 GPU-h; after the benches, which hold the 8 nodes).

   ```bash
   bash experiments/release/slurm/stage1b.sh
   ```

   ```bash
   "${release_python[@]}" -m experiments.release.collect --stage 1b --root "$RELEASE_ROOT"
   ```

7. **GPT-2 reference for gate 2.2** (one node, minutes; after step 3, outside a Stage 2 phase, whose arrays hold the
   8 nodes):

   ```bash
   sbatch --account="$ACCOUNT" experiments/release/slurm/reference.sbatch small
   ```

8. **Stage 2, SMALL** (after `collect --stage 1b` wrote `calibration/micro.json`; ≈ 850 GPU-h; ≥ 1.1 days on 32 GPUs:
   phases run in sequence, each as long as its longest run, ≈ 7 h for the targets). `advance.sh` submits one phase at a
   time (one array per node count, together ≤ 8 nodes) and a follow-up job (≤ 30 min) that submits the next; a failure
   in it is written to `STOPPED` too. A diverged run is a result (loss ∞). The ladder stops, writing the reason to
   `$RELEASE_ROOT/advance/STOPPED`, when a run crashes, a run is missing after its phase ends, or a curve has only
   diverged runs (a DeepSeek transfer source whose seed-1 runs all diverged just does not qualify for the optional
   target run). After fixing the cause (for a failed run, one whose `final.json` is neither finished nor diverged,
   delete `$RELEASE_ROOT/runs/<name>`; a run without `final.json` resumes from its checkpoint), `bash
   experiments/release/slurm/stage2.sh --retry` (`stage3.sh --retry`) resubmits the phase's missing runs. P's Engine arm
   first runs the κ looks the data need, until a bound is precise (`kappa-2` ... `kappa-6` in the plan, `kappa-j` = look
   j's new seeds; a look no data need is skipped). The ladder also stops before the target phase until the derived seed
   counts ("Paired verdicts") are accepted: r is measured from Stage 2's P runs first; `ACCEPT_SEEDS` stays the gate
   before the target phase; the budget decision is the user's then. The reason line (and `gates.md`) gives per
   architecture r̂ = σ̂/(κ̂h²) (κ̂ of the look whose bound gave Δ, r̂ undetermined if κ̂ ≤ 0; σ̂ the Engine's pooled sd), Δ, σ̂_d, n and the T GPU-h at
   n (`sweep.target_runs`: 5 SP grid + (n − 1) SP seeds + n Engine + n β control + 2 transfers = 3n + 6 runs, at the Compute table's per-run estimate); after reviewing the budget ("Noise floor and power"), write
   the counts, one line per architecture, and rerun `stage2.sh --retry`. A count
   that later changes no longer matches and stops it again:

   ```bash
   printf 'llama <n>\ndeepseek <n>\n' > "$RELEASE_ROOT/ACCEPT_SEEDS"
   ```

   ```bash
   bash experiments/release/slurm/stage2.sh
   ```

   ```bash
   "${release_python[@]}" -m experiments.release.collect --stage 2 --root "$RELEASE_ROOT"
   ```

9. **Stage 3, MEDIUM** (only after every Stage 2 gate passes and the user approves; ≈ 4000 GPU-h; ≥ 5.2 days on 32
   GPUs, the Llama target ≈ 9 h per run on 4 nodes). Gate 2.4 reads FLAG unless the Engine is non-inferior to the β
   control within Δ; after reviewing it, record the row you accepted (a re-collect that changes it voids that):

   ```bash
   grep '^| 2\.4 ' "$RELEASE_ROOT/collect/2/summary.md" > "$RELEASE_ROOT/ACCEPT_2.4"
   ```

   Rerun the preflight for MEDIUM's disk and tokens first:

   ```bash
   "${release_python[@]}" -m experiments.release.check_env --preflight release --variant medium
   ```

   ```bash
   touch "$RELEASE_ROOT/GO_MEDIUM" && bash experiments/release/slurm/stage3.sh
   ```

   ```bash
   "${release_python[@]}" -m experiments.release.collect --stage 3 --root "$RELEASE_ROOT"
   ```

**Requeue and failures.** Training jobs checkpoint every 30 min and on SIGUSR1 (10 min before the 12-h limit),
then requeue themselves. Checkpoints are written to `step_N.tmp` and renamed when complete, so a killed save leaves
the previous checkpoint loadable, and a resumed run cuts `log.jsonl` back to its checkpoint, so its records equal an
uninterrupted run's. A finished run deletes its checkpoints once `final.json` is written (nothing reads them), so the
disk peak is the checkpoints in flight (the preflight prints the estimate). A job requeues at most
`RELEASE_MAX_REQUEUES` (default 5) times; beyond that it exits with a message and keeps its checkpoint. A resume with a
different number of processes than the checkpoint fails loudly. Compute jobs run with the Hugging Face libraries
offline.

**Host memory.** Each rank of an engine run traces its model at start (float64 graph check), > 11 GB host RAM at the
release vocabulary and sequence length; the 1b environment job measures time, peak RSS and lint there (1b summary).

Apptainer fallback:
1. Build once: `apptainer build "$RELEASE_ROOT/release.sif" experiments/release/slurm/release.def` (the base image is
   pinned by digest to a multi-arch manifest with an arm64 entry).
2. Export `RELEASE_CONTAINER="$RELEASE_ROOT/release.sif"` and a new `RELEASE_VENV` (the host venv's Python is not the
   container's) in every shell, then source `env.sh` again.
3. Re-run `setup_env.sh`; all launchers then use the container with `--nv`.

For other independent one-GPU commands, put one command per line in `TASKS` and submit `sbatch --account="$ACCOUNT"
--array=0-<elements - 1>%8 experiments/release/slurm/pack.sbatch TASKS [TASKS_PER_NODE]`. The packer assigns one GPU per
command and requeues an array element when any trainer exits with the checkpoint code. The P0.6 bundle:
`"${release_python[@]}" -m experiments.p06_jupiter prefetch` (it refuses unless `HF_HOME`, `TE_DATA` and `TE_BASES` are
env.sh's, under `$RELEASE_ROOT`), then the `sbatch` lines `"${release_python[@]}" -m experiments.p06_jupiter tasks
--out-dir DIR` prints.

## Engine lint (2026-11-03)

`lint(traced, ADAM, training=…)` on the engine arm's trace, at the tests' smoke vocab / seq / widths (lint reads the
graph's structure, not its sizes; the 1b environment job reruns it at release size, over 11 GB):
- Llama and DeepSeek: 0 derivation issues. Every finding is a rescaling gauge (the loss is invariant to rescaling
  norm gains against the weights they feed, q/k under qk-norm, ...) or, for DeepSeek, the routed experts and routers
  `starved` (exposure E ∝ 1/experts at fixed top-k, carried by the rules' batch / duration clocks). The arm executes
  each gauge's fix: every parameter a gauge names has weight decay > 0. No dead, lazy, vanishing or undetermined
  findings; DeepSeek's indexer is live through `keymask.objective` (its KL loss).
- `arms.make_groups` refuses rules AdamW cannot execute (non-plain steps, ungrouped parameters, missing
  coefficients). `tests/test_release_train.py::test_engine_arm_executes_every_lint_fix` pins this.

## Change log

- 2026-10-23, before any stage ran: gate 1a.1's `module_conformance` part is gated only where the engine can
  measure the model. On both release models it raises today: Llama's fused SDPA internals are unobservable, and
  DeepSeek fails with "delta keymask: non-finite or negative RMS". That is reported to the engine (P0.10) and
  recorded in the coord JSON. The RMS-slope criteria are unchanged.
- 2026-10-29: added "Noise floor and power", a power analysis derived from task 17 (pathwise precision) and checked by
  `experiments/optimum_power.py`. Reason: the seed count behind gates 2.1 / 2.3 had no stated power. It changes no
  arm, gate, grid or seed count; where it finds them under-powered it says so for the user to decide.
- 2026-10-29, open, needs the user's decision (gate not edited): under Table 3 the logits at init scale like
  width^-1/2 (TP5: a GP of variance Θ(σ²/width)), so 1a.1's ±0.15 logit criterion fails for μP and Engine by
  construction (CPU, 1 seed: init slope −0.50 for both, −0.35 to −0.46 after 3 steps, the init part still dominating).
  Options: (a) gate the logits' change since init, RMS(logits_t − logits_0), which Table 3 makes Θ(1), instead of
  the logits themselves; (b) zero-init the output layer in both arms (TP5's recommendation; an arm change).
  Recommendation: (a). Resolved 2026-11-03 (below): the gate compares with the engine's derived exponents.
- 2026-10-30: implementation of the grid rules, as written above: a diverged run is loss = ∞ and never the minimum, so
  it neither stops the ladder nor triggers an edge extension; whether a curve extends is decided from its 7 grid
  points, so it extends at most once (the code had re-decided from the extended curve).
- 2026-10-30: implementation, as written: the unit gauge's global grid runs seeds 2 and 3 at its seed-1 best (no
  phase generated them); the optional DeepSeek target run is one run, among the (gauge, source) pairs qualifying on
  the 3-seed val mean at the source's best point (the code chose by single test losses, one run per gauge, scaled from
  the wrong reference); tuned SP's target grid is centred on the W fit at the target's non-embedding parameters (the
  code used the largest W model); MEDIUM's W / L runs are named apart from SMALL's (the code reused SMALL's).
- 2026-10-30: implementation: tuned SP's target centre requires every W SP curve's seed-1 best to be interior with
  finite neighbours (gate 2.5's anchor; the location stays the seed-averaged parabola); a variant's runs are identified
  by shape and tokens only, so 1b.2 adjustments between SMALL and MEDIUM keep the shared P, D and X results. Gate 2.3
  reads FAIL (the code crashed) when tuned SP diverged at every seed-1 target grid point (no baseline): open for
  the user to confirm (confirmed 2026-11-03).
- 2026-10-30, before any stage ran (supersedes 2026-10-23): gate 1a.1's `module_conformance` part gates both models,
  at the sizes the row states; both now measure every quantity (fused SDPA internals on a checked reference path). A
  stack is measured from 2 blocks and every top-k selection is held through the measured step, as the engine's rules
  assume, so selection flips are not tested; a measurement error fails. CPU result: Llama passes, DeepSeek fails
  (findings 2026-10-30, "Release-model conformance").
- 2026-10-31, before any stage ran: the σ_init law in "Where σ comes from" now carries the measured n^-0.38 (σ² ∝
  n^-0.76) instead of n^-½, says the rate after init is assumed, and marks the gate 1a.3 fp32-escape prediction
  unmeasured at release widths. Changes no arm, gate, grid or seed count.
- 2026-10-31, before any stage ran: the μP arm's code is corrected to its registered definition (TP5 Table 3,
  base-width form). Against the constant-std SP init, hidden init variance ÷ ñ and output ÷ ñ²; the code had kept
  hidden constant and divided the output variance by ñ only. The arm row said "output init var ÷ ñ", which is Table 3
  only against TP5's 1/fan_in SP; it now states both factors against the constant-std SP.
- 2026-11-03, before any stage ran (user decision): gate 1a.1 compares each measured slope with the exponent the
  engine derives for that arm and quantity, ±0.15, replacing the fixed bands. Reason: TP5's μP readout init
  (variance 1/fan_in²) gives logits ∝ width^-½ at init by design, so the old band failed μP and Engine by
  construction; the engine predicts −½ there and 0 for the change since init. Arms unchanged.
- 2026-11-03, before any stage ran (user decision): gate 2.3 reads FAIL (stop and diagnose) when tuned SP diverged at
  every seed-1 target grid point; MISSING while some have not reported. No baseline must not pass vacuously.
- 2026-11-03, before any stage ran (crossovers; the one-sided rows and SP's failure are user decisions): gate 1a.1
  compares a slope resting on crossovers one-sided. Cause: the derivation drops finite-width terms, e.g. the head's
  sign law n²/P_eff + n (P_eff ≤ 1024 uses per step) and its propagation split (crossover at fan-out = vocabulary 320),
  so the logits' change measured −0.2…−0.3 (1 seed, CPU) against a derived 0. Rule: a row resting on crossovers
  (`Derivation.crossovers_along`) passes iff measured ≤ e + 0.15, since an identity claim's dropped terms only lower
  the local slope (a propagation split's identity holds under its stated canonical built part). At the registered
  config every gated change row is one-sided: its low side is ungated. A crossover of a claim that is not an identity
  (a bound, alternatives, a lower bound) or of a forward rule (a forward scale may be read inversely) leaves the row
  undetermined; so do SP's rows resting on violated requirements (`Derivation.unsound`), and an undetermined row fails
  the gate, so SP fails 1a.1 by construction. Not two-sided: base constants not derived. The measured change is
  cumulative over 10 steps, the crossovers derived per step (stated). The engine traces the run's 8 sequences per
  step. Arms and run config unchanged.
- 2026-11-03, before any stage ran (user decision): gate 2.5's interior-minimum check covers every curve, exploratory
  X curves included (the literal reading; the code already did). It now holds for the seed-averaged minimum as well
  as the seed-1 best: anchoring on the seed-1 best alone (2026-10-30) had loosened it.
- 2026-11-04, before any stage ran (user decision): a crossover row's low side is gated by the law the engine's own
  crossovers declare. Reason: the one-sided check alone passed a vanishing update (every gated change row is
  one-sided at the registered config). The law's form (power, exponents, size inputs) comes from the derivation; a
  and b are fitted inside the gate only and never fed back. The law must fit the seeds (lack-of-fit F) and keep a
  significantly positive leading term (a's standard error from the per-seed fits): a fast vanishing update fails on
  a < 0, a slow one (lr ∝ width^-0.3) on the fit. The gate had no stated error rate; 0.05 is registered here as the
  rate of failing an arm whose law holds and of passing one with no leading term, split equally between the two models'
  runs and then over a run's fits; the failing rate holds for a law that is exactly two-term, so a third
  finite-width term, or a law the over-inclusive crossover closure attaches to a row it does not describe, fails the
  row as an engine finding. On CPU the real llama arms' fits pass at the registered widths (F 0.16-2.57 against 10.23).
  At three widths (the DeepSeek CPU run, 128-512: 1024 does not fit CPU memory) the fit has 1 df, so a decay close to
  the law (n^-0.05, n^-0.45 at 0.5% seed noise) is caught only about half the time. As registered (3 seeds) the
  DeepSeek CPU run fails μP's keymask_1 and mix_5 changes on the low side (t 7.5 and 2.9 against 14.1; their laws fit);
  6 seeds give t 11.6 and 5.1 with a unchanged: a seed count for the user to decide, not changed here.
- 2026-11-04, before any stage ran (user decision, power rule): gate 1a.1's seed count is per model, the smallest
  (≥ 2) at which every low-side t-test reaches power 0.95 at its registered level (0.05 kept), from the effect a and
  the per-seed spread of a measured in the model's CPU pilot (`coord.py --pilot`, seeds 101–103, disjoint from the
  gate's; `seeds.py`: the noncentral t, the per-seed a taken as normal). Reason: 3 seeds were hand-picked and left
  DeepSeek's μP low side under-powered; a count derived from the gate's own test replaces the hand pick. A pilot with
  a ≤ 0, a non-finite or zero spread, or an undetermined or missing row supports no count and is reported. Registered:
  Llama 3 (lowest a/spread 25.5, power 1.000 at 3, 0.522 at 2), DeepSeek 8 (CPU widths 128–512; μP mix_5 a/spread
  2.46: power 0.980 at 8, 0.930 at 7; keymask_1 2.67). The power is per fit; plugging in a 3-seed spread is noisy
  (stated). A count holds at its pilot's widths and steps only; a gate run with other seeds, widths or steps is no verdict. DeepSeek's 1024 needs a pilot there (open, the user's decision). Arms, levels and thresholds unchanged.
- 2026-11-04, before any stage ran (user decision): on JUPITER each model's count comes from a pilot at the
  registered widths 128–1024, run in the same Stage 1a job before the gate (`slurm/coord_chain.sh`). Reason:
  DeepSeek's 8 came from a 128–512 pilot (1024 does not fit CPU memory), and a count holds only where it was
  derived. The CPU numbers above (Llama 3 at 128–1024, DeepSeek 8 at 128–512, both of which pass) are a CPU check and
  are never reused on JUPITER: this entry supersedes the registered counts above. coord.py labels a `--count` run at
  other than the registered widths or steps `CPU check` and a `--seeds` run `diagnostic`, neither a verdict; collect
  fails a gate output not run at its count file's seeds and widths. The chain runs coord.py twice (pilot, gate), each
  deriving every arm (DeepSeek: about 20 min on one CPU core), so its elements are outside Stage 1a's 1 h per element
  estimate; a time-limit signal requeues it, and a rerun skips the finished steps. Arms, widths, levels and thresholds
  unchanged.
- 2026-11-04, before any stage ran (user decision): SP's rows undetermined because SP violates the engine's own
  requirements (`Derivation.unsound`) are reported, not failed. Reason: SP is outside the theory's domain; that is
  the finding, not a baseline bug to fix. Undetermined rows for any other reason, and every undetermined Engine or μP
  row, still fail.
- 2026-11-04, before any stage ran (crossover direction; supersedes the 2026-11-03 crossovers entry's "an identity
  claim's dropped terms only lower the local slope", its forward-rule exclusion and its over-inclusive closure):
  each crossover's direction and reach are derived (`Derivation.crossover_reach`). Cause: a rule may read a claim's
  value with a negative coefficient, e.g. P_eff (claims.ROUTED_EFFECTIVE_POSITIONS, an identity) in a sign update's
  coherent part fan_in²/P_eff: its dropped term raises the row's slope (the MoE block's routed change along experts
  measured +0.27 above the engine, findings 2026-11-04). Rule: the derivation's sweep is re-run at its scales on the
  ray (every scale an exponent of width alone) with the crossover's claim readings probed: their value lowered and raised by 1/1024 of the gap
  (raising catches a tie, a max of equal terms), and lowered by the whole gap. A row is reached where its slope
  moves, lowered where it moves with the claim, raised where against it (the monotone path between the probes is
  assumed); its coefficient on the claim is the moving side's. A raised sweep that does not settle within 8 sweeps
  (a tie in a residual stream's grown channel, a fixed point of gain 1, creeps up) gives the sign only. A row
  lowered by all its crossovers is one-sided above, raised by all one-sided below with the mirrored law (negative
  power); a mixed crossover, both directions, or a coefficient not derived leaves it undetermined. The law joins the
  reaching crossovers' terms (one fit per row) and reads each through the row's coefficient (1 for every gated row
  that has a law at the registered config, where it was taken as 1). tests/test_routing.py judges rows with the same
  functions (`coord.row_law`, `low_side`, `fit_passes`, `slope_holds`). Effect at the registered config (CPU
  derivation): Llama (every arm), no gated row changes. DeepSeek (Engine and μP; SP's derivation exceeds the box's
  50 min and was not re-run): enc.stream's and dec.stream's changes, one-sided before, are undetermined, so the
  gate fails DeepSeek as registered: the hyper-connection mixers' (`hc.fn`) crossovers lower them but sit tied in the
  streams' grown channel, so their coefficient and the law are not derived; keymask_1's, mix_5's and the logits'
  changes and every init scale keep their reading. Whether to gate those two rows one-sided above without a low-side
  law, or derive the tie's coefficient, is the user's decision (open). The gate runs on a GPU only:
  coord.py records the device, a CPU run at the registered widths and steps is a `CPU check`, and collect fails a
  result that is not the gate on a GPU. Arms, widths, levels and thresholds unchanged.
- 2026-11-05, before any stage ran (supersedes the 2026-11-04 crossover-direction entry's "its coefficient on the claim
  is the moving side's" and "creeps up"): a row's coefficient on a crossover is derived only where one small probe
  moves it or both move it equally. Cause: at a breakpoint (branches of different coefficients tied at the base) the
  two sides differ and the row carries both terms, so a law on either side's gap alone can fit a > 0 spuriously. A
  raised sweep that does not settle diverges (~200 probes per sweep, linearly), so its side's slope is unknown and no
  coefficient is derived there either. The probe's premises (monotone between the probes, linear over the small ones,
  an unsettled raised sweep's sign) are a stated assumption (`crossover.CROSSOVER_PROBE`), recorded with the
  derivation and on each reached row. The joint law omits the cross terms of crossovers acting multiplicatively
  (with them two gaps leave no fit to test at four widths): stated, it biases toward failing. `seeds.py` records the
  pilot's device in the count, and `coord.py --count` refuses a count from a pilot not on a GPU for the gate (a CPU
  chain still runs, as a CPU check). Arms, widths, levels and thresholds unchanged.
- 2026-11-05, before any stage ran: the crossover probe's cost, measured per coord run on a 4-CPU box (derivation /
  probe): Llama 1 s / 0.4 s per arm; DeepSeek Engine 59–86 s / 72–74 s, μP 71 s / 82 s (54 crossovers, 162 probe
  sweeps; the 8 diverging raised sweeps are 57% of it), SP 3055 s / 1444 s. SP's derivation does not settle, so its
  probe re-ran an unsettled sweep for nothing: an unsettled derivation now reads every crossover row undetermined
  without probing (the same verdict, and SP's rows are reported, not gated), which saves ≈ 24 min per DeepSeek coord
  run, ≈ 48 min per chain. Open: reusing the unaffected upstream values (≈ 34% of a probe) and an earlier divergence
  cutoff. Arms, widths, levels and thresholds unchanged.
- 2026-11-05, before any stage ran (train 11): gate 1a.1's `module_conformance` check keeps |error| ≤ 0.4 at 3 seeds,
  now on the mean of the seeds' per-seed log-slopes (`validate.fit`: `Check.measured`) instead of the slope of
  the seeds' mean RMS, the one estimator validate keeps (Jensen shift measured: median 0.001, 99th percentile 0.034,
  findings_log 2026-11-05). Not `validate.off`: its k standard errors at 3 seeds (Student-t, 2 df, Bonferroni over the
  checks) exceed 0.4, so every check would fail as underpowered; a power-ruled seed count for it is open. The low-side
  rows' slope is unchanged (the seeds' mean RMS). Arms, widths, levels and thresholds unchanged.
- 2026-11-06, before any stage ran (user decisions: derive DeepSeek's stream-row coefficient, then keep the
  convention but make the verdict independent of it): a raised probe that lifts a cycle of gain 1 at the derived fixed
  point (DeepSeek's hc mixers: the mixing's change acting on the stream's own change) has no fixed point; it is hopped
  from the derived one and records a row's growth per hop (`crossover.CYCLE_RATE`, a labelled convention). Such a row
  sums the paths through the cycle k = 0, 1, ... times, path k reading the claim with coefficient kμ, with weights
  (the cycle's O(1) constant) not derived, so no single power law describes it and no structure bounds its effective
  power: it is undetermined. Copy deviations that run out of sweeps unsettle the derivation (they capped silently at
  200). `coord.py --skip-conformance` runs a CPU check without module_conformance (refused for the gate): no check
  result, exit 1, its lines tagged with the run's kind. Arms, widths, levels and thresholds unchanged.
- 2026-11-06, before any stage ran: the range rule ("match" iff |mean gap| ≤ the larger seed range; gates 2.3, 2.4,
  exploratory step 5) is replaced by the paired tests of "Paired verdicts" at Δ = κ_lcb h²/8 (a lower confidence bound;
  reference-only diverged seeds dropped), with seed counts from gate 1a.1's power rule, accepted by the user through
  `ACCEPT_SEEDS` before the target phase. Reason (external review): an Engine worse by exactly 3 on every paired seed
  failed at 3 seeds, but two more seeds with the same differences widened the ranges and flipped it to "match"; the rule
  was not calibrated against its null. Gate 2.1's range ≤ 0.75 / |slope| ≤ 0.25 / SP slope < 0 on point estimates
  (false-fails 14–36 % at r ≥ 0.75, a drifting engine passing half the time at the boundary) is replaced by TOST on the
  drift slope within ±τ = h/(2D) and a one-sided test of SP's falling ("Noise floor and power": size, and low power at 4
  widths); arm (d) already uses standard-error rules. At r = 0.25 the vertex estimator makes the TOST slightly
  anti-conservative (measured size 0.058–0.068 at level 0.05; the normal approximation), registered as an approximation
  with the level unchanged. Added the same day (still before any stage): κ_lcb is sequential. P's Engine arm adds seeds
  at the seed-1 anchor's three lrs at looks of 2, 4, 8, 16, 32, 64 seeds (besides seed 1), each at level 0.05/6
  (Bonferroni: every bound holds at once with probability ≥ 0.95). Looks continue until a bound is positive and within
  1/√2 of its estimate (n ∝ Δ⁻² within 2× of plug-in) or the last is in; Δ uses the largest positive bound walked, and
  none leaves Δ undetermined (gates FAIL). Reason: with κ from seeds 2 and 3 alone, Δ was undetermined in 33 / 71 / 86%
  of pilots at r = 0.25 / 0.5 / 1; stopping at a barely positive bound inflated n 4-19×. Cost: at most 186 extra P runs
  (≈ 117 GPU-h) per architecture; the realised n grows (table in "Noise floor and power"). The decision stays the
  user's: r is measured from Stage 2's P runs first; ACCEPT_SEEDS stays the gate before the target phase; the budget
  decision is the user's then, with the table.
