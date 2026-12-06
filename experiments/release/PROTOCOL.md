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
| **Engine** | `trace` → `derive_for(…, ADAM)` → `parameterize(…, ADAM, MultiplierFree(), training=TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))`; `Traced.init_` and `Traced.param_groups` (ratios: width, experts, depth, batch, tokens) into `torch.optim.AdamW` | engine per group; base β (0.9, 0.95), ε 1e-8, wd 0.1 at the reference (proxy) point; no clipping (the theory is silent on it) | base lr on the proxy only |

- Every arm uses the same schedule: linear warmup over 2% of steps, then cosine to 10% of peak.
- lr grids are half-octave (×√2).
- An engine run logs the derivation's stated assumptions. It refuses to start if `derivation.unresolved` is non-empty or
  any rule it uses is `Undetermined`.

## Stages of evidence

Batch B is counted in sequences of 1024 tokens. A "grid" is 7 half-octave lr points, extended by 2 points when the
minimum is at an edge. Seeds: seed 1 runs the full grid; seeds 2 and 3 run the best point and its two neighbours (W's
Engine and SP: seeds 2..17 on seed 1's whole finite grid, gate 2.1). P's Engine arm adds seeds at its anchor (seed 1's
best ± 1) in looks until κ's lower bound is precise ("Paired verdicts").

| stage | Llama | DeepSeek | arms | shows |
|---|---|---|---|---|
| **W** width | d ∈ {256, 512, 1024, 2048}, L 8 | d ∈ {256, 512, 1024, 2048}, L 2 | all | (a) landscapes vs width |
| **L** depth | L ∈ {4, 8, 16, 32} at d_L | L ∈ {1, 2, 4, 8} at d_L | all | (a) landscapes vs depth |
| **D** duration | proxy at ¼, 1 and 4 × its tokens | — | SP, Engine | duration rule check |
| **P** proxy | d 512, L 8, 20 tok/param, B 128; grid of 9 points × 3 seeds (Engine: more seeds at its anchor) | d 512, L 2, same | SP (= μP at the proxy), Engine | the only tuning of SP-transfer, μP and Engine |
| **T** target | see the budget table; 20 tok/param, B 256 / 512 | see the budget table | all | (b) final loss, (c) tuning compute |

- **W and L** use a fixed B = 256 and fixed tokens D_W per variant, so they test pure width / depth transfer.
- **T:** the engine transfers width, depth, batch and duration at once from P.
- **Target runs** (n per architecture: the power rule of "Paired verdicts"; every comparison runs the n confirmation
  seeds, written c₁..c_n: IDs 2 + L..1 + L + n with L = 64 the last κ look's seeds, after every seed P can run,
  `sweep.confirmation_seeds`):
  - Engine: seeds c₁..c_n at the P optimum.
  - Tuned SP: 5 grid points × 1 seed, centred on the extrapolation of the SP optima in W (a linear fit of log₂ lr*
    vs log₂ non-embedding params), then seeds c₁..c_n at its best point (seed 1 chose it).
  - Retuned Engine (small and medium only, `sweep.RETUNED_VARIANTS`): 5 grid points × 1 seed centred on the P
    optimum, then seeds c₁..c_n at its best point (seed 1 chose it); where that is the P optimum, the Engine's own
    seeds serve. Neither tuned grid's best is chosen, nor 2.3 decided, before all 5 seed-1 points are reported
    (`analyze.tuned_best`, terminal runs at the registered points): an unreported point could still win.
  - SP-transfer (P's SP optimum): 1 seed. μP-transfer: 1 seed.
- **β control (pre-registered):** Engine runs at the target, seeds c₁..c_n (paired with the Engine's), identical to
  the headline Engine runs except that every group's betas are held at the proxy values (0.9, 0.95). The headline
  Engine arm keeps the derived betas whatever this control shows. The control is reported next to it.

## Deliverables and analysis

- **(a)** Val loss vs log₂ lr per width / depth / duration for each arm.
  - Optimum location: a parabola fit in log₂ lr over the best point ± 1 (seeds averaged).
  - Drift slope per arm: the weighted least-squares slope of the optimum location vs log₂ width (or log₂ depth),
    each fit weighted by `verdicts.vertex_weight` of its offset from the fit's centre point. Gate 2.1 reads W's optima
    and slope its own way (its row).
- **(b)** Test loss at the target: Engine (mean of seeds c₁..c_n) vs tuned SP, the retuned Engine, SP-transfer,
  μP-transfer and the β control; against tuned SP, the retuned Engine and the β control, the paired mean gap with its two one-sided 95% bounds and the verdict.
- **(c)** Tuning GPU-hours per arm. For the transfer arms this is the P sweep; for tuned SP it is the target sweep.
  Landscapes are evidence, not tuning, and are counted for no arm.
- **Claim rule:** "Engine matches tuned SP" iff the TOST of "Paired verdicts" shows the Engine's test loss
  equivalent to tuned SP's within Δ at seeds c₁..c_n; what that does and does not claim is in "Release claims".
  Otherwise the sign and size of the paired gap are reported.
- A diverged run counts as loss = ∞.

### Release claims

The only claims the release states from gates 2.1 and 2.3, each per architecture and each a confidence statement at
its gate's level ("Gate 2.1, transfer regret"; "Paired verdicts"):
- **Width transfer** (gate 2.1's regret): at W widths 1024 and 2048, against each lr of the block seed 1 selected at
  that width (`sweep.finite_block`), the carried lr's (seed 1's choice at width 512) jointly finished mean regret,
  E[L(c) − L(g) | c and g both finish] in held-out test loss, is below Δ; and zero divergences of the carried lr were observed in the n
  compared seeds there, a one-sided bound of 1 − α_k^(1/n) on its divergence rate (about 14.2% at the first look,
  6.5% at the last). Not claimed: regret against the best stable grid lr (one past a seed-1 divergence is not
  compared) or the continuous optimum, at other widths, or for a rarer divergence.
- **Step conformance** (gate 2.1): not claimed until its executor and #418's prediction exist.
- **Transfer** (gate 2.3, non-inferiority): the Engine's paired test loss not worse than tuned SP's (and, in small and
  medium, the retuned Engine's) by Δ at seeds c₁..c_n. A diverged Engine seed fails it; a seed where only the
  reference diverged is dropped.
- **"Matches tuned SP"** (the claim rule's TOST, reported, not gated): equivalence within Δ of the paired test losses
  on seeds where neither arm diverged, any divergence failing it. With divergence scored as infinite loss this is not
  equivalence of expected losses: it adds, from zero events in n paired seeds, a one-sided bound 1 − 0.05^(1/n) on
  the probability that either arm diverges on a paired seed (valid at that n: n is chosen from P's runs alone, whose
  seeds the confirmation seeds never share, so it is a fixed design for T).
- Not claimed from width: the engine's exponents ("Gate 2.1 below the vocabulary's loaded token count").

### Paired verdicts

`experiments/verdicts.py`. Every verdict comparing two arms runs on their per-seed differences, at a registered
tolerance Δ.
- **Pairing.** Same-seed runs of two arms share the data order exactly; the init pairing is approximate and bf16
  non-determinism may leave little correlation ("Where σ comes from"). Compared arms have the same seeds.
- **Compared seeds never include seed 1.** Seed 1 chooses a grid point by its own loss (P's anchor and the Engine's
  lr, tuned SP's best target point, exploratory (c)'s retuned point, the role scans), so its loss there is biased low
  (winner's curse). T's comparisons (Engine, β control, tuned SP, the retuned Engine) and XT's run use confirmation
  seeds disjoint from every seed P can run (c₁..c_n = 2 + L..1 + L + n, L = 64 the last κ look's seeds, `sweep.confirmation_seeds`; CTO, 2026-11-25): n is
  derived from P's runs, so it is a fixed design for them. The exploratory arm's comparisons at P's shape ((a), (b),
  (c)) use seeds 2..n_ds + 1.
- **Tests,** each one-sided at 0.05 given Δ: non-inferiority (paired t: mean difference ≥ Δ rejected) for the one-sided
  uses; TOST (the 90% interval inside (−Δ, Δ)) for "matches". Δ's lower bound holds at 0.05 too, so a test's
  unconditional level is ≤ 0.10. Normal differences are assumed (`paired_power.py` also checks Student-t₃).
- **Δ = κ_lcb h²/8** per architecture: the half-octave grid leaves a grid-tuned point up to h/2 from its optimum,
  costing up to κh²/8 ("Noise floor and power"), so no smaller Δ is meaningful and a larger one would be a choice.
  κ_lcb is a one-sided lower confidence bound on κ from P's Engine curve (μP gauge, val loss). Seed 1 chose the anchor
  (its argmin ± 1, the three lrs where the other seeds run), so it is left out. Each of seeds 2..1 + s gives one draw of
  κ, its second difference (y₋ − 2y₀ + y₊)/h² (a per-seed shift or tilt cancels; the lrs need not share a noise level);
  κ_lcb = κ̂ − t·sd/√s, s − 1 df (`verdicts.curvature_bound`).
  - **Looks (registered).** s ∈ `verdicts.LOOKS` = (4, 8, 16, 32, 64), each bound at `LOOK_LEVEL` = 0.05/5 (a 2-seed
    look has 1 df and only spends level); look j uses seeds 2..1 + s_j. The ladder's `kappa-seeds-j` phase (P's Engine arm)
    runs look j's seeds that the seeds phase (2, 3) has not, at the anchor's three lrs, until a bound is positive and ≥
    `PRECISION` = 1/√2 of κ̂ (n ∝ Δ⁻² within 2× of plug-in) or the last look is in. Δ uses the largest positive bound
    walked (`verdicts.walk`), measured in Stage 2 before any target run.
  - **Why a bound.** Bonferroni over the looks: P(some look's κ_lcb > κ) ≤ 0.05 however the looks correlate, so
    P(Δ_lcb > Δ) ≤ 0.05 whichever look stops (`tests/test_release_paired.py`, also under a per-seed tilt and a noisier
    middle lr). n is planned at the plug-in Δ_lcb and σ̂, so the realised power is not exactly 0.95.
- **Seed count n** per architecture: the smallest n ≥ 2 at which TOST has power ≥ 0.95 at a true difference 0 (gate
  1a.1's rule; it bounds non-inferiority's power from below), spread σ̂_d = √2·max(σ̂_E, σ̂_SP) with σ̂ the across-seed sd
  of an arm's val loss pooled over P's best ± 1 lrs (SP: seeds 1..3; Engine: seeds 1..1 + s of the last look walked),
  seed shift included (n is a plug-in); √2 assumes no pairing correlation.
- **r̂** (printed at the `ACCEPT_SEEDS` stop and in gates.md) = σ̂/(κ̂h²): σ̂ the shift-free residual sd of the Engine's
  anchor table (`verdicts.run_noise`) and κ̂ both from the look that gave the largest bound (`verdicts.Walk.look`),
  seeds 2..1 + s of that look.
- **Proxy to target (assumption, stated):** Δ and n come from P's val loss, the target verdicts use test loss at T. κ
  carrying over is an assumption (transfer fixes the optimum's location, not the curvature at another scale);
  σ does for SP and shrinks with width for the Engine (σ_init), so n is conservative there. One Δ per architecture
  serves the exploratory arm.
- **Undetermined:** no positive κ_lcb in any look walked, no interior minimum, or a diverged Engine seed 2.. at P's
  anchor gives no Δ; a zero or non-finite spread, or a diverged seed 1 or SP seed, gives Δ but no n. The verdicts
  needing them FAIL and the target phase is not generated. While the next look's runs are absent Δ is pending.
- **Divergence** (loss ∞): a diverged seed of the tested arm fails both tests; a seed where only the reference
  diverged is dropped from non-inferiority (fewer than 2 finite pairs left: FLAG for 2.4, FAIL for 2.3) and fails TOST.

## Noise floor and power (derived; changes no arm, gate, grid or seed count)

Notation: x = log₂ lr, h = ½ octave, L(x) ≈ L* + κ(x − x*)²/2 near the optimum, d = x* − (fit centre), s seeds per
fitted point. **σ is the shift-free run noise**: the sd of final val loss across seeds at fixed lr after removing each
seed's common shift (a seed sets init and data order, so its lrs share a shift, which cancels in a vertex fit with the
same seeds at every point, and a tilt, a real per-seed optimum shift). **r = σ/(κh²)**, the noise over twice the loss
rise one grid step away. The Monte Carlos (`optimum_power.py`, `paired_power.py`) draw the shift with sd σ as well: a
run's across-seed sd is √2σ and a paired difference's, without pairing correlation, 2σ (Δ/σ_d = 1/(16r)).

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
- **Gate 1a.1, design, tests and looks** (`coord.py`, `design.py`, `seeds.py`; change log 2026-11-11; earlier history:
  change logs 2026-11-03 to 2026-11-10).
  - **Rule** (the registered row's full text). `coord.py`, widths per model (`coord.WIDTHS`): Llama 128 / 256 / 512
    / 1024 / 2048 / 4096 (4096: change log 2026-11-09), DeepSeek 128 / 256 / 512 / 1024 / 2048 (2048: change log
    2026-11-06, mix law), at the registered design and looks below (`coord.py --gate`, `slurm/coord_chain.sh`; a CPU
    number is never used), at init and after 10 steps at lr 2⁻⁸ (engine base) / 2⁻¹⁰ (SP, μP), both models,
    every arm. The per-width-doubling log₂ slope of the RMS of every residual stream (over its blocks) and every
    loss input (the logits), at init and of its change since init, lies within 0.15 plus its Student-t margin (the
    slope the mean of per-seed slopes; change log 2026-11-06, slope margin; a margin above 0.15 is underpowered and
    fails) of the exponent the engine derives for that arm and quantity (Engine: its derivation; SP, μP:
    `solve.evaluate` of the arm's init and lr width exponents); a quantity without a derived exponent fails (change
    log 2026-11-03). A quantity whose slope a crossover along width moves (`Derivation.crossover_reach`: a claim's
    dropped finite-width term set by a fixed count; the derivation's sweep re-run on the ray with that claim's value
    probed down and up, so a crossover reaches only the rows it moves, in the direction it moves them) is compared
    one-sided: measured ≤ e + 0.15 plus its one-sided margin where every reaching crossover lowers it, measured ≥ e
    − 0.15 minus its one-sided margin where every one raises it (the claim read with a negative coefficient, e.g.
    P_eff in a sign update's 1/P_eff). Beyond that side, their joint law RMS^q = a·n^{qe} + Σᵢ bᵢ·n^{q(e−gᵢ)} (q =
    p/κ and gᵢ = κ·(leading − dropped exponent), p the claim's power, κ the row exponent's derived coefficient on
    the claim's value; e.g. RMS² = a + b·n₀/n; q < 0 where they raise it) is fitted per seed over the widths (least
    squares relative to the leading power r^{qe} per width; cross terms of crossovers acting multiplicatively are
    omitted, an approximation whose bias on a is unsigned). A row a crossover reaches as a tie or through a gain-1
    cycle is a path mix, fitted as RMS² in u = (n₀/n)^{p·(leading − dropped)} to the highest order the widths
    identify (fourth at Llama's 6 widths, third at DeepSeek's 5), undetermined below second (`coord.law_drops`,
    `crossover.PATH_MIX`; change log 2026-11-06, mix law and remainder). The law's tests and the looks: below. A row
    reached by a crossover of a claim that is not an identity, by one moving it both ways or whose coefficient is
    not derived (the small probes' sides move it by different amounts, or the raised sweep diverges without periodic
    growth), by crossovers lowering and raising it, or by laws of different powers is undetermined and fails (change
    log 2026-11-04, crossover direction). coord.py labels a run not on a GPU `CPU check` and records its device;
    collect fails a coord result that is not the gate on a GPU at its model's registered widths. A row of SP,
    outside the theory's domain, undetermined because it rests on a rule requirement violated along width
    (`Derivation.unsound`), is reported, not gated; every other undetermined row fails, on every arm (change log
    2026-11-04); the others are two-sided (change log 2026-11-03, crossovers). The engine arm also passes
    `validate.module_conformance` on both models (widths 128 / 256 / 512, depth 2 / 4 / 8 blocks, experts 4 / 8 /
    16, every other stack at 2 blocks; a measurement error fails; change log 2026-10-30) under `validate.gate` at
    allowance 0.4 (fails outside 0.4 plus k·se, or underpowered), at the same looks.
  - **Design** (`design.DESIGN`): per step Llama 1 sequence × 32 positions, vocabulary 64; DeepSeek 1 × 32, vocabulary
    64; uniform tokens. Each is the first design along `design.search` (from START, halving the counts the crossovers
    propose) at which every crossover reaching a gated row lies below width 128 and both decay bounds have power on K
    (from `Derivation.crossover_reach`: sign coherence crosses at uses·π/2, 2× that for the down-projections; the head's
    vocabulary split at the vocabulary); larger vocabularies at 1 × 32 were not tried. Before any seed,
    `design.certificate` certifies for every low-side row that the decayed family d⊙K (RMS × n^−0.3) meets K only at 0:
    a mix by a separating functional, polar to K and strictly positive on d⊙K, each side bounded by `polar_support`; an
    exact law by disjoint exponent sets at enough widths (Descartes' rule of signs). A failing design refuses every run.
    The design tests the regime n ≫ uses, where the theory's leading exponent is claimed. The release regime, uses ≫ n,
    is the other side of the same crossovers and is not tested: it needs every crossover above the largest width (uses ≳
    7000 per step for Llama, ≳ 10 000 for DeepSeek's sign crossovers; the experts' and hc's splits do not move with
    uses), compared with the engine's reading of that side.
  - **Tests.** A row's law must hold: its lack-of-fit test rejects only on a certified bound against the
    p-dimensional Hotelling quantile (`experiments.quantiles`), level ≤ α at any cross-width covariance. An unmixed
    row: Hotelling's T² of the seeds' residuals off the law (normaliser the law's leading power r^{qe}) against 0,
    bounded below on an enclosed exact annihilator of the law's columns. A mixed row: gpt-6-pro's P37 two-cone
    statistic T± against the exact cone K of `crossover.PATH_MIX`'s family (`coord.mix_atoms`), along certified polar
    directions; its float screen measures T± against a certified outer wedge K⁺ ⊇ K (`coord.outer_section`), so a
    rejection or a run-out certificate needs K's T± past the threshold, up to the screen's rounding and the
    probability that an ill-conditioned covariance skips the screen (bounded below 10⁻⁶ α at the calibration rows;
    change log 2026-11-11, outer wedge). Undetermined, so never passing: more reaches than `coord.MAX_FACTORS`, a
    family whose grid columns pass `coord.FAMILY_BYTES` (counted before any is built), a certificate whose support
    search runs out undecided. Its a must be significantly positive (one-sided t, seeds − 1 df), and its decay excluded:
    `coord.decay_exclusion` rejects H_dec: E y ∈ d⊙K by the same certified test on the law with its leading exponent
    lowered by 0.3 (d⊙K's image in the shifted coordinates is K's; the statistic is unchanged by the normaliser). A
    fit is refused only on certified degeneracy, never on a numerical rank threshold.
  - **Decay bounds** (`coord.decay_contrast`; every row with a derived exponent, reached by a crossover or not), one per
    side. Per seed, x = y_W / c − y_1, y = RMS^q at the last and first widths (q the row's law power; 1 on a row no
    crossover reaches), r the last width over the first. Open side: c = r^{q(e−0.3)} (e + 0.3 where crossovers raise the
    row). Closed side: c = ρ_K r^{0.3q} (r^{−0.3q} where they raise it), ρ_K an outward bound on the least end ratio f_W
    / f_1 of the row's family K (its greatest where the open side's move raises y, q·shift > 0; r^{qe} on a row no
    crossover reaches, whose K is its power law; `coord.family_end_ratio`: box vertices, or `polar_support` on a mix). x
    is negated wherever the move raises y. A row passes only if both one-sided t's reject H_slow: E x ≤ 0. Coverage
    (`claims.DECAY_CONTRAST_NULL`, Lean): a law f ≥ 0 whose end ratio is at most the derived power law's, f_W ≤ r^{qe}
    f_1 (lowering crossovers, or none), decayed like n^−δ with δ ≥ 0.3, has mean (f_1, τ f_W) with τ ≤ r^{−0.3q}, so E x
    ≤ 0: H_slow holds every such law, whatever its terms and constants, inside K's box or not. x is linear in y, so
    under Gaussian seeds its t is exactly Student's on the boundary and smaller inside: level ≤ the look's pass level on
    all of H_slow, and ≤ α_B over the nested looks by the union bound (`spent_level`; a pass-class test takes no
    Bonferroni divisor, so the data-dependent test count does not enter). The closed side is the same claim's mirror at
    ρ = ρ_K: a law of K (end ratio at least ρ_K on a lowered row) moved like n^+δ, δ ≥ 0.3, has E x ≤ 0; growth on a row
    no crossover reaches. Here K's box enters: a law outside K past ρ_K is not in the closed side's null, and only the
    fail-class lack-of-fit test speaks against it (change log 2026-11-13, review). Its power on K needs m κ > 1, m = ρ_K
    / r^{qe} and κ = r^{0.3|q|}, which for a lowering row is the open side's condition too.
  - **Levels.** Two shares (`claims.SPENT_LEVEL`): α_A = 0.025 for tests whose rejection fails the engine (slope
    checks, lack of fit, module_conformance), Bonferroni over a run's such tests and the two models; α_B = 0.025 for
    tests whose rejection is needed to pass (both decay bounds, a > 0, the decay exclusion), each at the full share:
    passing needs every one to reject, so one true null bounds the pass (intersection-union). α_A bounds failing a
    correct engine by a rejection; α_B passing an engine some row of which is a law moved past its derived end ratio
    by n^∓δ, δ ≥ 0.3, on its open side, or a law of K moved past K's extreme end ratio on its closed side (the decay
    bounds' nulls), or whose law's fitted leading coefficient has mean ≤ 0. Gaussian seeds
    (`assumptions.GAUSSIAN_GATE_SEEDS`) are the one approximation.
  - **Looks** (`coord.LOOKS`, `coord.look_schedule`): n_k = ⌈n₀·2^{k/2}⌉ ≤ cap, seeds 1..n_k; look k spends
    2^−(k+1) of each share (`coord.look_level`; Lean `spent_level`, `sequential_rejection_level`,
    `sequential_exact_level`), so all looks together stay within each share. At look k (`coord.decide`) the gate fails
    on any α_A rejection, an undetermined or missing row or a conformance error; passes when every row passes and
    module_conformance is powered; else takes the next look; after the cap it fails as underpowered. Registered:
    Llama pending; DeepSeek pending (the selector pilot below sets them; `coord.LOOKS_PENDING`, whose models `--gate`
    refuses). No option sets them; a run under another schedule, a re-look of a published output and a cap reaching
    the selector's seeds are refused.
  - **Planner** (`seeds.plan`; cost only, validity never rests on it). The selector pilot (`coord.py --selector`,
    p_max + 3 seeds from 10⁶) gives point estimates; P_k is a union lower bound on every pass-class test rejecting and
    every slope margin being within 0.15 at look k (noncentral t, the decay bound's too; an exact law's decay exclusion
    noncentral F; a mix's
    directional noncentral t at its two-cone distance from ±d⊙K). n₀ is the least identifiable n with P₀ ≥ ½; the cap
    four √2-steps past the first look with P_k ≥ 0.95.
  - **Selector pilot** (the registered procedure; it sets the looks and nothing else). Once per model, before any gate
    seed, from a committed checkout at the registered widths, steps and design:
    `python -m experiments.release.coord --arch ARCH --selector --out DIR/ARCH.selector.json` (seeds 10⁶ to 10⁶ +
    p_max + 2: Llama 7, DeepSeek 6; rows and module_conformance), then
    `python -m experiments.release.seeds DIR/ARCH.selector.json`. The printed n₀ and cap are registered as printed, in
    one commit: `coord.LOOKS[ARCH]`, the model out of `coord.LOOKS_PENDING`, the Looks bullet's "Registered" line and
    the table cell (a test ties the three), with the pilot's commit, device and the planner's output in the change
    log. Any device, recorded: the looks are a cost choice, so a CPU pilot is admissible; `--skip-conformance` only
    where module_conformance outgrows the box, which leaves its margins unplanned (the cap may then fall short: a
    failure as underpowered, never a pass). The pilot is run once: its output is final, and it is not repeated,
    extended or re-read at other seeds. "No plan" (an undetermined row, P₀ < ½ below 10⁶ seeds, no cap) is reported
    as a finding and the model's gate stays refused. Until then `coord.py --gate` refuses the model.
  - **Constants.** None is derived; each was registered before the data it is read on and is never re-tuned on pilot
    data. SLOPE_TOLERANCE = 0.15: the slope error a two-sided row tolerates, registered with the gate before any
    measurement (it predates the change log's 2026-10-29 entry); rows without a crossover have no derived finite-width
    term to set it. DECAY = 0.3 (user decision, 2026-11-06): the slowest vanishing the gate must exclude, twice
    SLOPE_TOLERANCE, so a decayed row misses the two-sided band by a full tolerance in expectation (the band's margin
    admits up to a second tolerance, so the band alone bounds no wrong pass); slower decays are not covered,
    and faster ones are in the decay bound's null.
    TOLERANCE = 0.4 (module_conformance's allowance, registered with it before any stage ran): the rule mutations
    conformance is checked against move a module's exponent by a multiple of ½ (a √fan_in or a √count misplaced),
    which 0.4 fails with 0.1 left for finite width. Derived finite-width terms for the uncrossed rows and for
    module_conformance would replace 0.15 and 0.4; nothing derives 0.3, which names the alternative.
  - **Not tested by Gate 1a.1** (Llama; the change log's 2026-12-05 power test, an unshipped CPU
    study whose numbers are not reproduced by any shipped tool: each shipped coefficient of the engine arm, of each
    group and of all groups, moved by (n/128)^±½, judged by `coord`'s rows, at seeds 1..n_k of the registered looks
    under the owner's criterion, the sp and μP arms' clean rows counted in each look's level). Every ±½ fault not
    listed here fails a decided row by look 4 (n 32), weight decay + of all groups and of the embedding included (the
    stream row's lack of fit), except init − of W_3, caught at look 5 (n 46; T1 delta of the W_2 read, −0.172, se
    0.003).
    - Uncovered: a −½ fault that only shrinks its own term of a read another path also moves, so the read's slope moves
      by less than SLOPE_TOLERANCE (own-read slope; the clean run's −0.04 for the head's, within 0.01 of 0 else): lr
      of W_2 (−0.147, se 0.004, look 4) and the head (−0.141, look 4), of W_o (−0.11) and the gains (−0.11); init of
      W_v (−0.11), W_o (−0.13), W_2 (−0.11) (look 0, se ≤ 0.011). Two-sided rows fit no law, so a slope inside the band
      fails at no look.
    - Not exercised, structurally: the W_q, W_k multipliers. The loss is invariant to rescaling q and k before the
      qk-norm (`onset.loss_scale_invariant`, resting on the norm floor).
    - Not exercised, by the loss criterion (upper 95% bound of |paired mean change of the final training loss| below
      0.1 of the clean run's seed spread at every width, 7 selector seeds): every ε fault (largest bound 6.3e-6 against
      ≥ 1.4e-3); weight decay ± of W_q, W_k, W_v, W_o, W_1, W_2, W_3 and − of the embedding, head and gains (largest
      bound 1.0e-3, W_v + at 4096, against its threshold 1.47e-3).
    - Uncovered, exercised: weight decay − of all groups (1.48e-3 against 1.47e-3 at 4096), + of the head (3.6e-3) and
      the gains (5.6e-3); no row moves by more than 0.007.
- **Gate 2.1, transfer regret** (`verdicts.regret_bound` / `regret_look` / `bounds_power`, walked by
  `analyze.regret_walk`, decided by `gates.DECIDERS["2.1"]`; change log 2026-11-24).
  - **Rival set.** At each target width, the lrs of seed 1's finite block there (`sweep.finite_block`: the
    contiguous run of seed-1-finite grid points around seed 1's best, its extension included), plus c itself. A stable
    lr past a point where seed 1 diverged is not a rival; the collector lists the seed-1-finite lrs outside the block.
  - **Estimand (conditioned).** A diverged run is loss ∞. Two parts, each a confidence statement ("Release claims"):
    (i) per rival g, E[L(c) − L(g) | c and g both finish], read on the compared seeds where both finished, so a rival
    that sometimes diverges stays in the test (fewer than 2 such seeds: the width's bound is infinite, the gate cannot
    pass, and the collector names the width); (ii) c's divergence rate at each target width, bounded by
    `verdicts.divergence_bound` because any recorded divergence of c fails the walk (before Δ is known, at any width,
    whichever look's seed).
  - **Statistic.** Per target width and rival g, the paired t upper bound on (i) over the jointly finished compared
    seeds' test losses (same seed: same init and data order, so each seed's shift cancels). The width's bound is the
    largest; a look passes iff every target width's bound is below Δ and c never diverged. A run without an outcome
    (a crash or OOM) leaves its point pending.
  - **Level.** Conditional on seed 1's choice of c and the blocks (independent of the compared seeds), a false pass at
    a look rejects at least one true component null ((i) of some rival, or (ii): P(no divergence in n_k seeds) ≤ α_k
    whenever the rate is at least the bound): intersection-union, no split over rivals, widths or the two parts. The
    looks spend 0.0484375 of 0.05 (`looks.look_level`), even with their overlapping seeds; with Δ's own 0.05 bound,
    ≤ 0.0984375 unconditionally. The t bound is exact for paired differences Gaussian conditional on both runs
    finishing; the truncation cases below are sensitivity checks of that assumption.
  - **Calibration** (the shipped `regret_look`, `tests/test_release_paired.py`, 4000 draws per null, at looks 0 and
    4): c diverging at the certified rate passes at most at the look's level, and at p = 0.001 with 0.999^n (0.976 at
    look 0); a rival diverging with p = 0.01 or 0.2 at the null's edge on the jointly finished seeds passes at most at
    the look's level.
  - **Sensitivity** (40000 draws): a rival whose divergence (p = 0.2) truncates one tail of the latent paired
    difference, centred so the jointly finished mean is exactly Δ. Truncating the high tail passes 1.85% / 0.100% at
    looks 0 / 4 (nominal 2.50% / 0.156%); the low tail 3.10% / 0.230%: up to about 1.5 × the look's level. The test
    holds the high tail to the level and the low one to 1.5 times it.
  - **Assumptions.** Δ is P's (κ carried from the proxy shape to W, as in "Paired verdicts").
  - **Power** (`bounds_power`, a Bonferroni lower bound over the rivals, checked by Monte Carlo in
    `tests/test_release_paired.py`): κ = 1, Δ = κh²/8, paired sd √2σ (r = σ/(κh²); the tilt ignored), rivals the six
    other grid points, at look 0 (24 seeds, level 0.025) / the best single look (bounding the walk's pass rate from
    below), by the target optimum's offset from c:

    | r | offset 0 | h/4 | h/2 (R = 0 against the grid, the grid's own worst case) |
    |---|---|---|---|
    | 0.05 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
    | 0.1 | 1.00 / 1.00 | 1.00 / 1.00 | 0.99 / 1.00 |
    | 0.25 | 1.00 / 1.00 | 1.00 / 1.00 | 0.38 / 0.67 |
    | 0.5 | 0.97 / 1.00 | 0.70 / 0.98 | 0.13 / 0.13 |

    Δ = κ_lcb h²/8 < κh²/8 lowers these. An informative transfer test (owner's HARD_crossover_demo_3) may replace the
    tolerance or the rival set; the statistic and this table are what it would refine.
  - **Cost.** No new runs where c is on every target width's block (W's widths share one registered grid); otherwise
    c's compared seeds at each target width it misses, at most 6.0 / 11.9 / 23.9 GPU-h per compared seed (small /
    medium / large, both architectures, both target widths), unplanned (the contingency). The Engine's looks stop on
    the regret instead of the slope, at the same cap.
- **Gate 2.1 below the vocabulary's loaded token count** (round-2 and round-3 crossover referees, numerical, toys).
  At widths n below the vocabulary's loaded token count V the optimum's width drift does not test the engine's
  exponents: a −¼ exponent error reads +0.01 per doubling, the engine's own rule −0.32. An absolute slope tests an
  exponent only from n ≥ 16V (the toy's onset). W's widths are far below the release vocabulary's, so the Engine's and
  μP's width drift are undetermined, not tested; the shipped slope test passes a drift of 0.04 with probability 0.30
  at r = 0.3, so it reports only. SP's minus the Engine's measures a weighted update mismatch, not an exponent. What
  decides: the regret, in the loss's own units (a flat bowl passes it, and should), and the step test, which separates
  an exponent error (¼ octave per doubling at the read) from a finite-size term (√(1 + h/n), at most 0.07 octave over
  256..2048 at the probe's fans). Not registered: per-class location scans (their levels hold only on cubic class
  curves; a flat-bottomed curve reads a ¼ shift as 0.01-0.09) and the four-run weight estimator.
- **Gate 2.1, step conformance** (`verdicts.step_conformance` / `step_control` on `validate.conformance`'s `Check`s;
  simulated by `python -m experiments.step_conformance`).
  - **Runs.** The first 32 updates of the Engine's W configuration (its own schedule) at the carried lr c, at every W
    width, seeds 2..33, three conditions: as derived, and one hidden-to-hidden matrix (every dim width-scaled) with its
    lr exponent moved by +¼ and by −¼ (`validate.measure`'s `edit_rules`).
  - **Statistic.** Per read (each parameter's output; the derivation's premise "each update moves its layer's output
    by Θ(1)"), at updates 1, 8, 16 and 32: the seeds' log-log slope of the update's change along width minus the
    derived exponent, its se from the seeds' scatter (the null calibration: each seed's slope over the same widths).
  - **Decision.** As derived: every read with a derived exponent shown within ±⅛ (TOST, each side 0.05;
    intersection-union over reads and updates, so no split); a read measured across a crossover of its exponent
    (`Derivation.crossed_along`), bounded on one side only, or uncalibrated is reported, not tested. Both controls
    fire: the planted read's error shown beyond ⅛ on the planted side (one-sided 0.05).
  - **Executor requirements.** The change across update k itself (parameters before and after update k, on one
    probe batch), not `validate.module_conformance(steps=k)`'s cumulative change from init. Before release, #418's
    finite-size prediction is validated on both release models at all four registered updates at the ±⅛ margin,
    with both controls.
  - **Prediction.** The derived exponent plus the finite-size term ½ log₂((1 + h_n/n)/(1 + h_2n/2n)) at the batch's
    measured fan h (`finite_width.SignAction.delivered`, PR #418, not on master). The simulation shows the term is
    needed: without it the as-derived reads fail the TOST at update 1 half the time.
  - **Simulated** (MLP depth 3, Adam, widths 128..1024, 6 seeds, 10 repetitions): both controls fire 10 of 10 at
    updates 1 and 8 (16 and 32 not simulated), the seeds' slope sd 0.03 / 0.04; as derived, with no finite-size term,
    update 1 passes 5 of 10 (the fixed-size readout's finite-size drift, −0.08 per doubling at these widths, spends
    the margin) and update 8 passes 9 of 10.
  - **Power** (`python -m experiments.step_conformance --power`: `bounds_power`, 64 reads × 4 updates): 0.95 at
    |error| ≤ 0.035 needs 5 seeds at slope sd 0.03 and 35 at 0.1 (the model-seed scatter's range, 5-17% per width);
    32 registered. The controls' one-sided power at ¼ is above 0.99 there.
  - **Cost.** 32 updates are 0.8% of a W run: 0.058 GPU-h per seed and condition over every W width and both
    architectures, 5.6 GPU-h per variant for 3 × 32, plus each short run's start-up (about 25 GPU-h at 2 minutes per
    run unless batched).
  - **Executor pending.** The release recorder of the reads at these updates (`validate.module_conformance` on the
    release models with real batches), its sweep phase, the finite-size prediction and collect's reading are not built
    (todo): until they are, gate 2.1 reads MISSING whatever the regret shows, and `advance.sh` refuses to launch
    (`gates.launch`).
- **Gate 2.1, size and power** (`verdicts.optimum_drift`: since 2026-11-24 the reported slope lines; `collect._arm21` walks it for `coupled_optimum`'s power; this bullet is the method's
  one explanation, change log 2026-11-07 "drift test" says why it replaced the residual-SE test).
  - **Estimand.** Per width k, m*_k is the argmin over the grid's span of the local interpolant through the expected
    losses on the collector's grid (`verdicts.exact_pieces`: piece j the cubic through grid points j−1..j+2, shifted
    inside the grid; C⁰, a parabola at three points; change log 2026-11-10, local estimand): a fixed functional of
    observable means, the argmin itself for curves cubic over the grid, otherwise off a smooth curve's argmin by its
    interpolation error. Under sub-grid shifts of the toy's seed-mean curves (natural spline, |d| ≤ h/2; the same
    protocol for both): max 0.076 / 0.059 / 0.028 octave at widths 32 / 64 / 128 against the not-a-knot spline's
    0.074 / 0.040 / 0.015 (#148 quoted 0.035 from a scratch driver), 0.097 against 0.029 on the quartic double well: a
    minimum at a knot can jump across it. The gate bounds θ = Σ a_k m*_k (a: the OLS coefficients over log₂ width). τ's
    transfer bound holds for θ, and for the true argmin only up to the slope of the interpolation errors, which the data
    do not bound (Σ|a_k| × 0.076 ≈ 0.06 per doubling at four widths with the toy's errors, half of Llama's τ). The local
    support is what makes the gate usable where runs diverge (a missing loss enters only the tests reading it); P50 asks
    for an interpolant with this locality and the not-a-knot accuracy. A grid read without such a convention (a vertex,
    a cubic fit) carries a shape bias seeds do not shrink, so per-seed tests of it over-pass more as n grows.
  - **Test.** Per width and side ±, the reach (`verdicts.argmin_reach`) is the farthest m from the opposite grid end
    that survives one-sided tests on the compared seeds' per-seed interpolants S (W = the widths with a_k ≠ 0): slope
    ±S′(m) > 0 at 0.006/W and, for each of the g grid points x, gap S(m) − S(x) > 0 at 0.024/(gW). Each
    test reads only its support (its piece's four points, and x): a t on all n seeds (n − 1 df) where every seed
    observes the support, else a certified-sign count (gpt-6-pro's P38, Lemma 4: the seeds observing the support whose
    value is positive, against the exact binomial tail b_n(k) = 2⁻ⁿ Σ_{r≥k} C(n, r) over all n compared seeds) at
    0.005/W. Then, side σ's bound is the largest σΣ a_k m_k over the box Π_k [opposite end, reach_k] that survives the
    joint t at 0.015 on the per-seed T(m) = Σ_k σa_k S′_k(m_k) (`verdicts.joint_reach`; a width's term dropped where m_k
    is its grid end opposite σ a_k; run on a box only where every width's slope support is observed by every seed).
    U and L the two sides' bounds; the Engine passes iff −τ < L and U < τ, SP iff U < 0
    (`verdicts.DRIFT_LEVELS`: slope 0.006, gap 0.024, sign 0.005, joint 0.015).
  - **Level.** A diverged run's loss is a missing value of its latent Gaussian loss (completion set: all of ℝ; a
    divergence certifies no bound: `train.py` marks a run diverged at its first non-finite training loss and records no
    bound on its final loss). m*_k has E S′(m*_k) = 0 (interior), one-sided slopes signed at a kink (left ≤ 0 ≤ right at a knot: the piece
    before the knot in the reach's direction carries the condition, and the reach keeps a point any piece keeps), or
    ±E S′(m*_k) ≤ 0 (at the end on its side); and E S(m*_k) ≤ E S(x) at every x. A t whose support every seed observes equals the latent test, so it
    cuts m* with probability ≤ its level (P38, Theorem 3); a sign count is at most the latent count, dominated by
    Bin(n, ½); E T(m*) ≤ 0 in the box whose piece per width is the one before m*_k in direction sign(σa_k), so the
    joint t rejects m* with probability ≤ 0.015 (conservative at a knot and at a dropped end, where a box bounds both
    pieces or both terms: power only, open). U < θ only if m* is
    excluded: P ≤ 0.006 + 0.024 + 0.005 + 0.015 = 0.05 at any curves (non-convex, several wells, an argmin at a grid
    end or a knot), any covariance across widths and lrs, any divergence (at random or depending on the losses), and
    every n ≥ 2. Where runs diverge, θ rests on latent means no data identify (P38, Counterexample 1): the gate bounds
    that counterfactual estimand. It assumes Gaussian latent losses and compared seeds iid and independent of seed 1,
    which alone sets the grid. The slope test locates the argmin; the gap tests cut stationary points the data show
    above another grid point. Where a seed misses a loss, only the tests reading it lose that seed (their sign count
    needs k + m: P38, Theorem 8); the top pieces next to a diverged top point are cut by signs only. A width with all
    compared losses finite whose seed-mean interpolant has no interior minimum fails (an incomplete width is read by its
    reaches alone).
  - **Computation.** A reach is the far end of the kept set {m: no test cuts m} over the continuum.
    `argmin_reach` finds it by subdivision in 16 parts, farthest first, discarding a part only where interval bounds
    certify a cut on all of it (each t in standardised form κ·mean > ‖deviations‖; per-term bounds on t ≥ 0; every
    rounding covered by Higham's γ against the bound with absolute values; the data differenced to the gap's grid
    point, so a loss offset carries no rounding; each test's differences and each comparison's deviations scaled by
    exact powers of two before squaring, underflow covered by an absolute floor, a non-finite bound never cutting). The
    reach so errs only outward (the level holds), by ≤ 2⁻⁴⁰ of a piece where cuts are certifiable, for any finite
    losses; exactness, not the level, is lost only where deviations are below ~2⁻¹⁰⁰⁰
    times the largest difference, or differences overflow (\|loss\| near 10³⁰⁸): those parts are kept. The first
    version rooted n·mean² − c²·variance and lost narrow kept intervals to cancellation: on the review's repro
    (quadratics, minima drifting exactly τ, noise sd 1e-9, 8 seeds) it declared fixed in ≈ 240 / 500 draws, directly or
    through the collector; now 0 / 500 (change log 2026-11-08). A sign test shares this subdivision and these bounds
    (a cut needs the certified count ≥ k on all of a part). `joint_reach` is a best-first branch and bound over boxes of
    one piece per width, a box discarded only where the joint t is certified on all of it by the same bounds, stopped
    once the bound is on a known side of the verdict's thresholds (so the bounds it reports are as tight as the
    verdict needs; resolution 2⁻¹⁵, ≤ 2¹⁶ box evaluations); ≈ 0.1–0.25 s per gate decision at 16 seeds.
  - **Calibration** (`coupled_optimum.gate_rates`: the sweep's runs, seed 1's extension included, the collector's own
    walk over the registered looks, `analyze.drift_walk`; τ from Llama's shapes, 0.125). Size: the pass rate among draws whose truth on the collector's grids is in the null (fixed: \|θ\| ≥ τ;
    falls: θ ≥ 0); power: the pass rate at drift 0. Laws:
    toy, CPU Llama widths 32–128 standing in for W's, its measured seed-mean curves moved to the drift and its measured
    covariance (past the grid: the end chords and the nearest end's noise, unmeasured; the record regenerated on #148's
    code, `coupled_optimum --designs registered --seeds 32`); cubic, 1 + 2u² + cu³ at W's four widths, c = 0.8 / 0 /
    −0.8 / 0.4, iid sd 0.3 plus a per-seed tilt common to all widths, sd 0.1 per octave; quartic, a double well (minima
    an octave apart, depth gap 0.017) at sd 0.01 and tilt 0.005; a size law's shapes placed so the estimand's θ is ±τ
    exactly (null share 1.000 in every size cell), the drift-0 laws by each shape's smooth argmin; edge, the
    cubics at a quarter of the asymmetry centred an octave right (seed 1's best on the grid edge in 0.5–37 % of draws
    per width: its extension runs); diverge, the cubics with every run at or past the top grid point diverging with
    probability 0.15; mnar, the cubics with a run at or past the top grid point diverging when its latent loss exceeds
    its mean by 1.645 sd (5 % per run, depending on the loss).
  - **Registered looks** (change log 2026-11-11): 24 / 34 / 48 / 68 / 96 compared seeds, look k at 2^-(k+1) of every
    share. Calibration: `python -m experiments.coupled_optimum --families cubic quartic edge diverge mnar --reps 1000
    --null-reps 300` (`gate_rates` through `collect._arm21`, seed 7; sizes 300 null draws, every draw's truth in the
    null; power 1000 draws; 95 % Clopper–Pearson intervals; expected seeds = mean compared seeds the decision read):

  | law | fixed at +τ / −τ | falls at 0 | drift-0 pass | expected seeds | pass per look | SP falls at −τ: pass, seeds | at −2τ | compared divergence read |
  |---|---|---|---|---|---|---|---|---|
  | cubic | 0 [0, 0.012] / 0 [0, 0.012] | 0 [0, 0.012] | 1.000 [0.996, 1] | 24.5 | 0.95 / 0.05 / 0 / 0 / 0 | 1.000 [0.996, 1], 24.2 | 1.000 [0.996, 1], 24.0 | 0.00 |
  | quartic | 0 / 0 (same) | 0 | 1.000 [0.996, 1] | 38.7 | 0.25 / 0.37 / 0.30 / 0.08 / 0 | 0.299 [0.271, 0.328], 88.9 | 0.872 [0.850, 0.892], 63.6 | 0.00 |
  | edge | 0 / 0 | 0 | 1.000 [0.996, 1] | 24.8 | 0.93 / 0.07 / 0.01 / 0 / 0 | 1.000 [0.996, 1], 24.0 | 0.958 [0.944, 0.970], 24.0 | 0.00 |
  | diverge | 0 / 0 | 0 | 0.992 [0.984, 0.997] | 54.3 | 0.06 / 0.23 / 0.30 / 0.31 / 0.09 | 0.994 [0.987, 0.998], 46.1 | 0.999 [0.994, 1], 40.8 | 1.00 |
  | mnar | 0 / 0 | 0 | 1.000 [0.996, 1] | 27.5 | 0.70 / 0.26 / 0.03 / 0 / 0 | 1.000 [0.996, 1], 26.3 | 1.000 [0.996, 1], 25.5 | 0.99 |

    (every size cell 0 of 300, interval [0, 0.012].) The toy is not re-run (its CPU record is not on the box that ran
    this; it reached 0.95 at 11 seeds at the full levels). SP's quartic power is low at −τ (0.30): a double well whose
    fall of τ the C⁰ interpolant reads poorly; edge at −2τ 0.958, its 4 % failures at look 0 being the no-interior-
    minimum rule. A look's levels are fixed (the shares spent as 2^-(k+1)), so "beyond t" is no longer reported.
- **Seed counts and budget** (`python -m experiments.paired_power`, ≈ 10 min). At the true Δ the power rule (Δ/σ_d =
  1/(16r)) gives n = 10 / 35 / 210 / 834 / 1873 / 3328 at r = 0.05 / 0.1 / 0.25 / 0.5 / 0.75 / 1. The realised counts
  come through the chain `analyze` runs on synthetic P curves (the Engine's seeds 2..65 at its anchor; Δ_lcb and n from
  the looks and the power rule at the pooled σ̂): 2000 draws per r for look rows (±0.010 at 0.95), 60 for verdict rows
  (±0.076 at a rate of 0.1; drawn from the sample mean and variance's laws since n reaches 10⁵, checked against
  `non_inferior`).

  | r | 0.1 | 0.25 | 0.5 | 1 |
  |---|---|---|---|---|
  | P(Δ undetermined): gates 2.3 / 2.4 FAIL | 0.000 | 0.000 | 0.000 | 0.172 |
  | last look walked, 4 / 8 / 16 / 32 / 64 seeds (%) | 16 / 57 / 27 / 0 / 0 | 1 / 3 / 12 / 60 / 24 | 0 / 0 / 0 / 0 / 99 | 0 / 0 / 0 / 0 / 83 |
  | extra P Engine runs per architecture beyond seeds 2..3, median (max) | 18 (90) | 90 (186) | 186 | 186 |
  | coverage P(Δ_lcb ≤ Δ or undetermined) (≥ 0.95): plain / tilt / hetero | 0.989 / 0.986 / 0.981 | 0.971 / 0.969 / 0.963 | 0.965 / 0.956 / 0.961 | 0.958 / 0.956 / 0.963 |
  | non-inferiority rejects at gap = Δ (unconditional, ≤ 0.10) | 0.00 | 0.00 | 0.02 | 0.02 |
  | n, median (quartiles) | 59 (50, 78) | 386 (310, 500) | 2080 (1424, 3301) | 36980 (12460, 160289) |

  Tilt (per-seed slope, σ across one grid step) and heteroscedastic noise (the anchor's middle lr 2× noisier) keep
  coverage ≥ 0.956 and rejection at gap = Δ ≤ 0.033 (n at r = 0.25 / 0.5: 577 / 4160 and 738 / 7758); the 2Δ mutant
  fails in every draw. Heteroscedastic noise leaves Δ undetermined in 8.5% of draws at r = 0.5 and 62% at r = 1.

  | target cost at the median n | r = 0.1 | 0.25 | 0.5 | 1 |
  |---|---|---|---|---|
  | T multiplier (3n + 7)/13 | 14.2 | 89.6 | 481 | 8534 |
  | T GPU-h small / medium | 2.4k / 31k | 15k / 194k | 81k / 1.0M | 1.4M / 19M |
  | T GPU-h large | 122k | 768k | 4.1M | 73M |
  | extra P GPU-h, median, Llama / DeepSeek | 9 / 13 | 47 / 67 | 98 / 139 | 98 / 139 |

  A target set is 5 SP grid + n SP + n Engine + n β control + 2 transfer = 3n + 7 runs per architecture (one n for
  both) against the Compute table's 13-run target set, at its per-run T cost; no contingency; 0.52 / 0.75 GPU-h per
  Llama / DeepSeek P run (`sweep.run_gpu_hours`); the exploratory arm's n-dependent DeepSeek P-shape runs are 3n
  (own, zero-shot and retuned seeds), 3n + 32 in all (arms (d) and d-init add about 42). From r ≈ 0.25 the budget is
  far beyond what the ladder carries (Compute); n is driven by TOST (non-inferiority alone needs about 20% fewer). r is
  measured from Stage 2's P runs first; `ACCEPT_SEEDS` stays the gate before the
  target phase; the budget decision is the user's then. Accepting the counts, or registering a wider Δ with a source
  before any stage, is that decision.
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
(1a.2 gives it, seed 1 only, so no σ̂). σ̂ first comes from Stage 2: the lr × seed two-way residual of P's Engine anchor
table (`verdicts.run_noise`) and of each W landscape at best ± 1 (4 df). With r̂ = σ̂/(κ̂h²), read SE and seeds from above, or
rerun the Monte Carlo at r̂ (gate 2.1's pass rate: `coupled_optimum.gate_rates` at the W landscapes' law, "Gate 2.1,
size and power"). Illustration only, not a measurement: σ = 0.005 nats and +0.02 nats one octave off (κ = 0.04) give
r = 0.5, SE ≈ 0.17 octaves, Δ ≈ 0.65 octaves resolvable with 3 seeds.

## Exploratory arm: cross-architecture constants (not part of the headline claim)

**Question.** Can base constants tuned on the Llama proxy be used directly on the DeepSeek proxy? Both use the same
data, tokenizer and tokens per parameter.

**Theory status.** The engine does not imply this. It fixes exponents only.
- Each group's O(1) constant depends on the model and the data. These generally differ between architectures, and
  some DeepSeek groups have no Llama counterpart.
- Pre-registered expectation (H0): the transferred constants lose to DeepSeek's own by more than Δ, and at
  least one role's optimum shifts by ≥ 1 octave.
- Not tested: the u-μP intuition that per-role optima are closer across architectures under unit scaling. The
  engine's `UnitInit` gauge only moves each scale between init and forward multiplier; on this all-AdamW arm it
  trains the μP gauge's trajectory for the same base constants (`docs/research/cross_arch_constants.md`
  Proposition 4; change log 2026-11-12), so its optima are μP's by construction.

Each outcome is informative:
- (b) or (c) non-inferior to (a) within Δ is evidence that this pair of tasks shares its constants.
- A gap measures how far constants are architecture-specific, and how much of that one scalar absorbs.

**Roles** come from the traced engine graph, never from names. A parameter's role is read from its engine dims and
its contact with the residual stream (`roles.stream_contacts`):
- **in**: fan-in fixed, some other dim width-scaled (an embedding);
- **hidden**: fan-in and fan-out width-scaled, and its output is not carried into the residual stream;
- **write**: as hidden, but its output is carried into the residual stream (`stream_contacts == {out}`); a weight that
  both reads and writes the stream is refused as ambiguous;
- **out**: fan-in width-scaled, fan-out fixed;
- **vector**: 1-D and width-scaled;
- **other**: no width-scaled dim.

An expert axis counts as fixed. Llama has no "other" parameters, so DeepSeek's "other" groups (mHC α / bias
scalars, fixed indexer tables) have no counterpart and keep multiplier 1, the gauge's base default. DeepSeek's mHC
projections `hc.fn` and `collapse.fn` fall in "out" by their scaling class; this is stated, not adjusted.

**Constants.** Each role r gets an lr multiplier m_r on top of the engine's per-group lr; its default is 1. Every
other base constant (init, ε, wd, betas) stays as in the Engine arm.

**Procedure.** All runs are at the P shapes, P token counts and P batch, in the μP gauge (MultiplierFree).
1. Global base lr per architecture: P's grid (already in the plan).
2. Per-role scans per architecture, at its own global optimum: one coordinate pass over roles in the fixed order in,
   hidden, write, out, vector. Each pass is m_r ∈ {¼, ½, 1, 2, 4}, seed 1, with the roles already scanned held at
   their fitted optima (parabola over the best point ± 1, rounded to half-octaves). The resulting vector m*, plus
   the global optimum, is that architecture's constants. Runs at m* use 3 seeds (DeepSeek's: n_ds, below).
3. Arms on DeepSeek P:
   - (a) DeepSeek's own constants.
   - (b) Llama's global base lr and Llama's m*, applied zero-shot to the matched roles.
   - (c) Llama's m* with the global base lr re-tuned on DeepSeek: a 7-point grid, then seeds 2..n_ds + 1 at its best.
   - (a), (b) and the best of (c) use seeds 2..n_ds + 1, n_ds DeepSeek's count ("Paired verdicts"; seed 1 chose (c)'s
     point and the role scans' m*).
   - (d) Theory-converted constants: the recipe of `docs/research/cross_arch_conversion.md` §6, specified below,
     with its variant d-init. It is pre-registered here before any exploratory run.
4. Report:
   - the paired gaps (b − a) and (c − a) in val loss, with their TOST verdicts at DeepSeek's Δ;
   - per role, the optimum shift log₂(m*_DeepSeek / m*_Llama) in octaves.
5. If (b) or (c) is non-inferior to (a) within DeepSeek's Δ in val loss, seeds 2..n_ds + 1, run one
   DeepSeek target-scale run (T shape, seed c₁, "Paired verdicts") with the transferred constants, next to the Engine
   DeepSeek target run.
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
  own global optimum, with the same data order, warm-up, schedule, betas and step index. κ = b / a, the loss's
  curvature over its decrease along the group's unit-constant Adam update direction u_h (taken from the checkpoint's
  optimizer state; the note's §2), from finite differences of the loss L on a fixed probe batch of 16 val windows,
  in float64 (change log 2026-11-14, confirmed by the owner):
  - a(ε) = (L(θ − ε u_h) − L(θ + ε u_h)) / 2ε, b(ε) = (L(θ + ε u_h) − 2 L(θ) + L(θ − ε u_h)) / ε², D(ε) = b(ε) / a(ε),
    with ε₀ = 10⁻³ ‖θ_h‖ / ‖u_h‖ and ε_i = ε₀ / 2^i for i = 0…6;
  - accept the first i with |D(ε_{i+1}) / D(ε_i) − 1| ≤ 0.05 and return (4 D(ε_{i+1}) − D(ε_i)) / 3;
  - κ is *undefined* if no i ≤ 6 is accepted, if ‖θ_h‖ or ‖u_h‖ is zero or non-finite, or if any a(ε_i) or b(ε_i)
    is non-positive or non-finite.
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

**Variant d-init: engine init κ** (registered 2026-11-12). Arm (d) with κ_g and κ_h taken from the engine instead of
measured. It tests whether the init-κ ratio predicts the conversion as well as the measured step-200 κ.
- **Inputs:** `tensor_engine.architecture_part(llama, deepseek, ADAM, betas=…, batch=…, seq_len=…)`
  (`tensor_engine.cross_arch`) on the two P models' `GraphModel`s, at the Engine arm's betas, P batch and sequence
  length. Per DeepSeek group h it gives the matched Llama groups g, each match's ratio κ_g / κ_h at init
  (`KAPPA_AT_INIT`: b / a of the first step's quadratic model, given only where structure certifies a Jacobian-only
  rescale, else undetermined with the reason, as where the engine refuses a primitive), the exposure ratios e_h / e_g,
  the factorised share φ_h, `shares` and the gates. It is theory only; c*_A,g and α̂ stay as in (d).
- **Conversion** (the export's first-order rule, κ_h c_h = φ_h Σ_g κ_g c_g, under `FACTORISED_RATE_SPLIT`):
  c_B,h = φ_h · Σ_g c*_A,g · (κ_g / κ_h) · (e_h / e_g)^(1/(α̂+1)), with φ_h = 1/m for one of m factors of a composed
  map and 1 otherwise. With one match, φ_h = 1 and e_g = 1 this is (d)'s formula.
- **κ in one definition per arm:** (d) takes both sides' κ at step 200, d-init the engine's init ratio, so each ratio
  κ_g / κ_h compares like with like.
- **U:** (d)'s unmatched and gated groups, plus the matched groups with an undetermined engine ratio (these keep their
  zero-shot constant).
- **Runs:** d0-init and d1-init as (d)'s d0 and d1, 3 seeds; the replacement regrets are (d)'s (they do not depend on
  κ), so D = d0-init − a.
- **Rule:** (d)'s pass / fail / void rule and its secondary rule, unchanged. Reported next to (d): both verdicts and
  the paired gap d0-init − d0.
- It runs when at least one matched non-gated group has a determined engine ratio κ_g / κ_h; otherwise it stays
  registered but not run, as (d) does. Llama → DeepSeek certifies no Jacobian-only rescale, so as registered it does
  not run (change log 2026-11-14).

Neither (d) nor d-init has runner code yet: no sweep phase, κ probe or conversion code exists.

**Cost** (at the 3-seed pilot, n_ds = 3; 0.52 / 0.75 GPU-h per Llama / DeepSeek P run, `sweep.run_gpu_hours`):
- steps 2–3, arms (a)–(c): 28 Llama runs (25 role scans, 3 at m*) and 3n_ds + 32 = 41 DeepSeek runs (25 role scans,
  n_ds each for (a) and (b), 7 + n_ds for (c)), about 45 GPU-h;
- arm (d): about 30 DeepSeek P runs (d0, d1, and the replacement runs for each group), about 23 GPU-h, plus the κ
  measurement;
- d-init: 12 DeepSeek P runs (d0-init 3, d1-init 7 + 2), about 9 GPU-h; the export runs on CPU.

About 77 GPU-h in all. It runs inside Stage 2, because P is shared by every variant. The optional target run costs one
DeepSeek T run (33 GPU-h for medium, 6.2 for small).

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
| 1a.1 coordinates | Every residual stream and loss input of both models, every arm, at init and after 10 steps, over each model's registered widths (`coord.WIDTHS`: Llama 128–4096, DeepSeek 128–2048): its width slope matches the engine's derived exponent (one-sided where crossovers move it, beyond that side its law fitted and tested), and the engine arm passes `validate.module_conformance`. Design, tests and looks: "Gate 1a.1, design, tests and looks" (Noise floor and power). Design (uses per step, vocabulary): Llama 64, 64; DeepSeek 32, 64, certified before any seed. Levels α_A = α_B = 0.025; looks Llama pending; DeepSeek pending (selector pilot) | the engine's derived exponents per arm | engine failure: stop and report it as an engine finding. μP / SP failure: fix the baseline code. |
| 1a.2 tiny landscape | both models, widths 128 / 256 / 512, depth 2 (Llama 4), 7 lrs, all arms, 2000 steps × B 64 on FineWeb-Edu; `analyze.py` produces every plot and gate table | — (a dry run of the analysis; the numbers are not a claim) | fix the pipeline |
| 1a.3 GPU resume | on one GPU, deterministic mode: STOP after step 30 and resume gives bit-identical records to the uninterrupted 60-step run (both models); in non-deterministic bf16 mode, the per-step losses agree within 1e-3 relative | the uninterrupted run | fix checkpoint / RNG / data position |

### Stage 1b: JUPITER, multi-node mechanics and throughput (one submit, one collect)

| gate | criterion | on failure |
|---|---|---|
| 1b.1 environment | `check_env`: torch sees 4 GPUs, bf16, the flash SDPA backend, NCCL all-reduce across 2 nodes, torch.compile of one block of each model, and both engine traces at release sizes | switch to the Apptainer fallback |
| 1b.2 throughput | each distinct engine configuration across every Stage W / L / P / T shape tries the estimated micro-batch and its two quarter-step reductions for 60 steps on its planned node count. Select the largest finishing at or below 88 GB; record its tokens/s, MFU, and peak allocated memory, replace the assumed MFU with the measured one, and recompute the budget. For DeepSeek, also record sparse vs dense MoE throughput. | adjust micro-batch / act_ckpt / compile; report the revised budget |
| 1b.3 requeue | a 2-node run with `--time=00:20:00` and `--signal=B:USR1@300` checkpoints on the signal, requeues and resumes. The loss continues from the checkpointed step, and the step / token counters match. | fix the sbatch / trainer |
| 1b.4 data order | across 2 nodes, every rank's batch indices equal the single-process global batch slice (the trainer's logged hashes) | fix data.py |

### The gate table

`experiments/release/gates.py` is the one place Stage 2 / 3 decisions are made.
- **Inputs.** Each gate's inputs are declared run sets (Δ, the W regret walks, step-conformance evidence, the reported
  slopes, the parity run, P's design, each tuned target grid's registered points, the compared target seeds per
  comparison, the landscapes), evaluated once into a record. Completeness counts terminal runs only (finished or
  diverged; a crash or OOM is none).
- **Content addressing.** A run's name and directory are its content (`sweep.run_name`: a hash of every config
  field, the data's identity and the topology included), so its final record, checkpoint and resume belong to exactly
  that config: a refit that moves a constant is a new run. The data's identity (`data.manifest_identity`) hashes the
  train, validation and test splits' manifest (their shard files and the hashes preprocessing recorded); every loader
  drops a run on another manifest than the root's. The trainer refuses a job whose nodes or ranks per node are not its
  config's (`train.topology`).
- **Recipe identity.** Readers match runs by recipe (`sweep.recipe_id`: the content less how a run executes, its
  micro-batch, compile, activation checkpointing and checkpoint cadence, and less the data identity the loaders
  verify). Each curve or arm is the set of recipes its phases register from the current evidence
  (`sweep.phase_configs`), lr and seed included: a W / L / D / P curve's seed-1 grid and, once every grid point is
  terminal, its extension (`sweep.seed_one`); then the seeds phase's points (`sweep.follow_points`, derived only from a
  complete seed-1 curve) and each look reached. Every reader (P's anchor and lr, gate 2.1's blocks and carried
  divergence, tuned SP's centre, the exploratory comparisons, every gate, the plots, optima and tuning hours) takes a
  run only at those points. `authorize` admits a config only as its own content, on the current data, at a recipe its
  phases register now; a diagnostic stage's run must be one Stage 1 registers (`sweep.DIAGNOSTIC_PHASES`). The parity
  run's eval record and the reference must both name the same test split.
- **Persisted prerequisites.** The calibration file, each stage's verdicts and GO_MEDIUM hold the hash of the inputs
  they were computed from (`sweep.inputs_hash`, `gates.stage_inputs`: the runs' records and the parity reference);
  every reader recomputes it, and a mismatch is stale: no calibration, no launch, until recollected and reapproved.
- **Verdicts.** One pure function per gate maps the record to a verdict (status plus components); a gate with an
  incomplete input or component is MISSING whatever its other components say (a FAIL among them included, shown as a
  diagnostic: the verdict waits for its inputs), except gate 2.5's FAIL that no run can change: a duplicate, a curve
  whose seed-1 runs all diverged or whose seed-1 best is on the grid edge, or a diverged run at seed 1's best or a
  neighbour. `collect`'s summary and `analyze`'s gates.md render the verdicts
  alone; `collect` also persists them (`collect/<stage>/verdicts.json`), which a later stage's launch reads.
- **Launch and authorization.** Per variant the gates its stage decides, the earlier gates it needs passed (medium:
  all of Stage 2, 2.4's FLAG once accepted for that row) and its approval (GO_MEDIUM). `advance.sh` launches no stage
  `gates.launch` refuses (`--dry-run` previews past a refusal); `gates.authorize` runs before any side effect of a
  Stage 2 / 3 run (a standalone `sweep` writing its list, `run.sbatch` before its run directory or srun, `train`
  before its distributed start, on the config it executes, in every rank) and holds the runs that follow the paired
  seed counts (T, X, XT) to ACCEPT_SEEDS. A run the variants share (P, D, X) may run once one of them may launch. A
  finished run's checkpoint pruning waits for its authorization too. Every stage's launch needs Stage 1b's calibration,
  and a calibrated stage's run its shape's calibrated micro-batch; every run's recipe must be one the current evidence
  registers ("Recipe identity"). `env.sh` writes nothing, so `run.sbatch` sources it before authorizing, which runs
  without the release's cache variables (torch's import creates the inductor cache).
- **Tests.** `tests/test_release_tools.py` walks the table from a passing Stage 2; `tests/test_release_slurm.py`
  runs the launchers as shipped (run.sbatch with the real env.sh; advance.sh through the sweep CLI up to a later W
  look) unless a test asks for the pending inputs cleared.

### Stage 2: pilot (the SMALL variant end to end, plus μP in W and the parity run)

| gate | criterion | reference / null | on failure |
|---|---|---|---|
| 2.1 width transfer | Per architecture, two parts, both required: the Engine's transfer regret ("Gate 2.1, transfer regret") and step conformance ("Gate 2.1, step conformance"); what a pass claims: "Release claims"; inputs and launch: "The gate table". Slopes reported only. | Δ ("Paired verdicts"); the step margin ⅛, half the planted ¼ | stop; diagnose the coefficients (coord check at the failing width, `module_conformance`); report as an engine finding; no MEDIUM |
| 2.2 parity | SP Llama with d 768, L 12, B 512, lr 6e-4, warmup 715 steps, 10B tokens (build-nanogpt's GPT-2-124M settings) reaches a test loss below the OpenAI GPT-2 124M checkpoint's loss on our test split. Only the registered run counts (`sweep.parity_config`, evaluated on the reference's test windows). build-nanogpt's 124M run passes that checkpoint within 10B FineWeb-Edu tokens; the margin is unpublished, so only the inequality is used. | `gpt2` checkpoint evaluated by `gpt2_reference.py` | stop; audit data / loss / loop |
| 2.3 transfer | per architecture, Engine's test loss at the pilot target non-inferior within Δ to tuned SP's and to the retuned Engine's (what a retune of the user's own model buys), seeds c₁..c_n ("Paired verdicts"; both must pass, an intersection-union test: unconditional level ≤ 0.10); the retuned comparison passes trivially (differences 0) where seed 1's best is P's lr, and otherwise reuses 2.3's n (power unmodelled: its difference's sd is not measured before T); FAIL without Δ or n, or if tuned SP or the retuned Engine diverged at every seed-1 target grid point (no baseline) | tuned SP | stop and diagnose before MEDIUM |
| 2.4 β control | report the paired Engine − control gap. FLAG to the user before MEDIUM unless the Engine is non-inferior to the control within Δ, seeds c₁..c_n. The headline arm stays as pre-registered. | Engine headline runs | decision for the user |
| 2.5 stability | every required curve (`gates._required`: by identity, so the β control is not the Engine's curve, and the retuned Engine's target grid among them), read at its registered coordinates only: a terminal seed-1 run at each registered point, no divergence at the best grid point or its neighbours in any seed, and an interior minimum after at most one 2-point extension (both its seed-1 best and its seed-averaged minimum) | — | widen / shift the grid for MEDIUM (logged) |

Analysis and plots must run end to end on the pilot data.

Stage 2 also runs the exploratory arm's proxy part. It has no gate: it is reported, not used for go / no-go.

### Stage 3: MEDIUM

Starts only after every Stage 2 gate passes and the user gives go.

## Compute (GPU-hours, GH200 at 989 TF bf16 peak; MFU assumed until Stage 1b measures it)

The table is generated: `python -m experiments.release.sweep --compute-table` prints it (`sweep.compute_table`) and
`tests/test_release_tools.py` checks this copy. Nothing in it is measured; Stage 1b's throughput replaces the MFU.
- **GPU-hours per run** (`sweep.config_gpu_hours`) = FLOPs per token × tokens / (peak × MFU), the FLOP model
  `arms.flops_per_token`:
  - Llama: 6·(non-embedding params, the untied head among them) + 6·L·T·d.
  - DeepSeek: 6·(active non-embedding params, head included) + 42·L·T·d (materialised attention). Active means 2 of the 8
    routed experts, since the MoE is sparse.
- **Assumed MFU:** Llama 25% (d ≤ 512), 35% (d ≤ 1024), 40% (wider); DeepSeek half of that.
- **Tokens:** W and L D_W; the others 20 × total params (embeddings and all experts included, counted exactly on the
  model), D at 0.25 / 1 / 4 × the proxy's.
- **Runs** (`sweep.planned_runs`): seed 1's grid per arm (7 lrs, P 9; SP, μP and Engine, D SP and Engine), seeds 2 and
  3 at best ± one grid step, except W's Engine and SP, whose compared seeds run seed 1's whole grid at gate 2.1's looks (counted at the first,
  24; up to 72 more);
  T the target set at the 3 registered seeds (`sweep.target_runs(2, variant)` = 20 runs per architecture in small and medium, the retuned Engine's seeds counted as if its best moved; 13 in large, which runs no retuned Engine), small adding the
  parity run. A row counts its own P and D, which MEDIUM reuses from the pilot (the same runs).
- **Contingency** (assumed): +15% for grid extensions and failed or requeued jobs.
- **Not in the totals:** Stages 1a / 1b; P's κ looks and T beyond 3 seeds ("Noise floor and power"); the
  exploratory arm, about 77 GPU-h in Stage 2 (including arm (d) and d-init) for every variant at the 3-seed pilot
  (its n-dependent DeepSeek P-shape runs are 3n at the chosen n), plus at most one DeepSeek T run in Stage 3.
- **W's compared seeds:** each adds 103 / 205 / 410 GPU-h (small / medium / large: 7 lrs × 4 widths × 2 arms × 2
  architectures).
- **Gate 1a.1** (Stage 1a, not in the totals): a measurement is one one-block model, 10 steps at the registered
  design (Llama 1 × 32 tokens, DeepSeek 1 × 32) and two recording forwards; measurements = seeds × widths × 3 arms.
  The selector pilots: Llama 7 × 6 × 3 = 126, DeepSeek 6 × 5 × 3 = 90. The gate: at most cap × widths × 3 per model,
  the cap pending the selector pilot (change log 2026-11-11, design). Start-up and launch overhead dominate on a GPU
  and are not measured there (Stage 1b's throughput is not theirs). Measured on CPU at the earlier 8 × 128 tokens, an
  upper bound for this design (2 threads of a loaded 4-core box, 2026-11-09): one measurement takes 0.3 / 0.5 / 1.6 /
  4.8 / 18 / 71 s at Llama 128–4096 and 2.2 / 3.7 / 7.5 / 17 / 50 s at DeepSeek 128–2048, so Llama's selector pilot
  is at most ≈ 0.6 CPU-h and each further seed ≈ 5 CPU-min. Derivations and probes per coord run: Running on JUPITER,
  Stage 1a.

| variant | D_W | d_L (Llama / DeepSeek) | T Llama | T DeepSeek | W | L | D | P | T (incl. β control) | total (+15%) | days on 32 GPUs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small (+ parity run) | 1.05B | 512 / 512 | d1024 L16, 283M, 5.67B tok (6.8 GPU-h/run) | d1024 L4, 234M, 4.69B tok (6.2 GPU-h/run) | 2658 | 202 | 174 | 57 | 265 | **3858** | 5.0 |
| medium | 2.1B | 1024 / 512 | d2048 L24, 1.29B, 25.8B tok (134.1 GPU-h/run) | d1536 L6, 594M, 11.9B tok (32.8 GPU-h/run) | 5315 | 609 | 174 | 57 | 3339 | **10917** | 14.2 |
| large | 4.2B | 1024 / 1024 | d2560 L32, 2.51B, 50.2B tok (522.3 GPU-h/run) | d2048 L8, 1.24B, 24.9B tok (136.8 GPU-h/run) | 10630 | 1574 | 174 | 57 | 8568 | **24154** | 31.5 |

- Each run uses whole nodes (4 GPUs); a stage runs at most 8 nodes at once (`sweep.MAX_NODES`).
- A Slurm array holds at most MaxArraySize elements (indices 0..MaxArraySize − 1): Slurm's default 1001
  (`sweep.MAX_ARRAY_SIZE`), assumed for JUPITER (no JUPITER source in the repository states it); the release preflight
  (step 4) reads it from `scontrol show config` and fails below 1001. A longer list is submitted as the fewest arrays
  that fit, contiguous, sizes within one (`sweep.array_chunks`), together within the 8 nodes: W's seeds phase at small
  (1840 one-node runs) is two arrays of 920.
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
   (aarch64), that nothing shadows the module's torch / numpy, the paths (absolute, writable, not under `$HOME`),
   Slurm's MaxArraySize (≥ 1001, Compute), the disk needed for the variant's checkpoints, and that everything later
   stages read is present offline. Fix every `PREFLIGHT FAIL` line before submitting.

   ```bash
   "${release_python[@]}" -m experiments.release.check_env --preflight release --variant small
   ```

5. **Stage 1a** (one array of 1-node elements, 4 tasks each: 126 tiny-landscape runs, 8 resume runs, 2 coordinate
   gates (`coord.py --gate` over the registered looks, `slurm/coord_chain.sh`); ≈ 6 GPU-h of training at the assumed
   MFU, but start-up dominated (compile, engine trace): budget ≤ 1 h per element apart from the coordinate gates (each
   run's derivations, crossover probes and design certificate on the node's CPU: Llama seconds, DeepSeek ≈ 10 min per
   arm on a 4-CPU box; their cost: Compute, gate 1a.1), ≤ 140 GPU-h).

   ```bash
   bash experiments/release/slurm/stage1a.sh
   ```

   ```bash
   "${release_python[@]}" -m experiments.release.collect --stage 1a --root "$RELEASE_ROOT"
   ```

6. **Stage 1b** (if 1a passes): the 2-node environment job (≤ 30 min, ≤ 4 GPU-h; it first reruns the environment preflight with CUDA and the
   CPU mask on every rank), the throughput benches (60 steps per micro-batch per shape, ≈ 4 GPU-h) and then the 2-node
   requeue job (sized to two slices' work at the assumed MFU, `requeue.slices`, so it runs in two or three 20-min slices, ≤ 8 GPU-h; after the benches, which hold the 8 nodes).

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

8. **Stage 2, SMALL** (after `collect --stage 1b` wrote `calibration/micro.json`; ≈ 3858 GPU-h; ≥ 5.0 days on 32 GPUs:
   phases run in sequence, each as long as its longest run, ≈ 2 h for the targets on one node). `advance.sh` submits
   one phase at a time (one array per node count and MaxArraySize slice, together ≤ 8 nodes) and a follow-up job
   (≤ 30 min) that submits the next; a failure
   in it is written to `STOPPED` too. A diverged run is a result (loss ∞). The ladder stops, writing the reason to
   `$RELEASE_ROOT/advance/STOPPED`, when a run crashes, a run is missing after its phase ends, or a curve has only
   diverged runs (a DeepSeek transfer source whose seed-1 runs all diverged just does not qualify for the optional
   target run). After fixing the cause (for a failed run, one whose `final.json` is neither finished nor diverged,
   delete `$RELEASE_ROOT/runs/<name>`; a run without `final.json` resumes from its checkpoint), `bash
   experiments/release/slurm/stage2.sh --retry` (`stage3.sh --retry`) resubmits the phase's missing runs. P's Engine arm
   first runs the κ looks the data need, until a bound is precise (`kappa-1` ... `kappa-5` in the plan, `kappa-j` = look
   j's seeds the seeds phase did not run; a look no data need is skipped). The ladder also stops before the target phase until the derived seed
   counts ("Paired verdicts") are accepted. The reason line (and `gates.md`) gives per architecture r̂, Δ, σ̂_d, n and
   the T GPU-h at n (`sweep.target_runs`: 3n + 7 runs, at the Compute table's per-run estimate); after reviewing the
   budget ("Noise floor and power"), write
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

9. **Stage 3, MEDIUM** (only after every Stage 2 gate passes and the user approves; ≈ 10917 GPU-h, less the P and D
   it shares with the pilot; ≥ 14.2 days on 32 GPUs, the Llama target ≈ 8 h per run on 4 nodes). Gate 2.4 reads FLAG
   unless the Engine is non-inferior to the β control within Δ; after reviewing it, record the row you accepted (a re-collect that changes it voids that):

   ```bash
   grep '^| 2\.4 ' "$RELEASE_ROOT/collect/2/summary.md" > "$RELEASE_ROOT/ACCEPT_2.4"
   ```

   Rerun the preflight for MEDIUM's disk and tokens first:

   ```bash
   "${release_python[@]}" -m experiments.release.check_env --preflight release --variant medium
   ```

   ```bash
   bash experiments/release/slurm/stage3.sh    # prints the printf that approves Stage 2's current verdicts into GO_MEDIUM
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
--array=0-<elements - 1>%8 experiments/release/slurm/pack.sbatch TASKS [TASKS_PER_NODE [OFFSET]]`, one array per
`sweep.array_chunks` slice beyond 1001 elements (OFFSET its first element). The packer assigns one GPU per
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
  functions (`coord.row_law`, `low_side`, `fit_passes`, `slope_check`). Effect at the registered config (CPU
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
- 2026-11-06, before any stage ran (mix law; user decision: fit the mix of path terms for every tied row): nearly
  every reached row of both models is a tie (one small probe moves it), and DeepSeek's enc / dec stream changes sit on
  a gain-1 cycle; both sum paths, RMS² = Σᵢⱼ⟨Vᵢ,Vⱼ⟩·z^{i+j}, with a path Gram matrix the initialization does not
  determine (gpt-6-pro P18 Theorems 2, 3, 5, unverified), so the engine derives no weights. The gate fits RMS² as a
  series in u at the asymptote (z needs the claim's constant ratio, not derived; its degree 2L exceeds the widths) to
  the highest order the widths identify, at least the second; the registered widths become 128–2048 (third order,
  1 df). The remainder's bias on a has the paths' correlation's sign, not derived (also for unmixed rows' omitted
  cross terms: "toward failing" was wrong). Simulated (0.5% seed noise, 3 and 10 seeds): calibrated on ties to slope
  −0.13 and decaying cycles to −0.31, above the level beyond (equal tie, slope −0.23: 0.047 vs 0.025 at 10 seeds);
  second order alone was miscalibrated from slope −0.1. Arms and thresholds unchanged.
- 2026-11-06, before any stage ran (conformance; user decision: module conformance on the calibrated gate):
  `validate.gate` at allowance 0.4 replaces |error| ≤ 0.4 at 3 seeds; an underpowered check fails. One family: 0.05
  split between the models, then over a run's low-side fits and conformance checks together (each had 0.05). The
  conformance count comes from the pilot, power 0.95 per check against the gate's re-measured se (χ² law; the point
  rule left the binding check underpowered about half the time). Thresholds unchanged.
- 2026-11-06, before any stage ran (decay; user decision: the low side must be shown able to fire on a −0.3 slope): the
  seed count also gives every low-side lack-of-fit F power 0.95 against the row's pilot law times n^−0.3 (the t-test may
  fire too, so this bounds detection from below). Cause: a mixed row's slow decay is caught by the F alone (n^−0.3: 0.56
  at 3 seeds), and llama's real engine arm with lr ∝ width^−0.3 passed at 10 seeds. A law curve not positive, or a decay
  the law absorbs, supports no count. The 3-seed pilot plugs in its noise (10 df) and law, so a count's 90% range is
  about ×0.3–3.6 (tie) to ×0.27–8.7 (steep tie). Counts: the seed-count options below. A killed coord run resumes from
  its checkpoint (`<out>.partial.jsonl`), refused across code (the commit and a hash of the uncommitted edits) and where
  git cannot tell the code; its output is published atomically.
- 2026-11-06, before any stage ran (remainder; independent review): a mixed row's lack-of-fit F was calibrated at 3 and
  10 seeds, but its law's truncation remainder is a fixed misfit whose F noncentrality grows with the seeds, so at the
  derived counts (214–2652, level 1.2·10⁻⁴) it failed correct mixes (19× the level at 1912 seeds). Theory: the remainder
  of a path mix is not bounded by any measured quantity (paths can cancel), and a pilot-estimated bound would absorb a
  genuine decay, so the null rests on a stated family (`crossover.PATH_MIX`): nonnegative path correlations, and the
  dropped term at the base width at most what the unit-constant crossover reads (β ≤ the crossover ratio^{p·gap}; β ≤ 1,
  the series' radius, is contradicted by Llama's measured logit slopes). In that family the relative residual off the
  law is pointwise within b(u), the largest least-squares residual of a factor (1 + βu)^{sκ/p}, s ≤ 2·max(1, M), M the
  row's cycle mixers (`coord.mix_remainder`), so the F is tested against the noncentral F at λ₀ = n·|b|²/σ²
  (`coord.lack_of_fit_threshold`): calibrated at any seed count, at the gate's level, on every row of the family (tested
  exactly at the derived counts and levels). A row whose decay residual |e|² ≤ |b|² is unpowered against slow decay
  (seed-count options); a row with an unknown crossover or several gaps is undetermined.
- 2026-11-06, before any stage ran (seed-count options, superseded by 2026-11-07; Llama's choice pending the user, with #125's budget; the
  unpowered row decided by the lead): counts with the remainder null, derived by re-judging the CPU pilots with the
  shipped `coord.criteria` and `seeds.py` (Llama every arm; DeepSeek Engine and μP, its conformance checks taken as
  Llama's 204; a count's 90% plug-in range is about ×0.3–8.7; measurements = seeds × widths × 3 arms; CPU s per
  measurement on 4 cores, GPU not measured).
  - **Llama, pending the user's choice:** (a) 4096 as a sixth width, mixed order held at third (2 lack-of-fit df):
    **59** (measured pilot; projected 53; 1062 measurements at about 17 s); (a) + (b), 90% (50%) of the 0.05 to the
    low side: **37 (41)**; (a) + (c), seed-noise variance ×¼ (×½): **18 (32)**, (c) without a derived means of
    cutting the noise. Without (a) the count is 108 258 (binding: the μP logit change, |e|² 2.5·10⁻⁵ against its
    bound |b|² 2.3·10⁻⁵), 66 888 / 73 428 with (b), 28 377 / 55 004 with (c): not feasible. Conformance stays 15
    (18 / 16 under (b)).
  - **A row whose stated remainder bound hides the decay** (|e|² ≤ |b|²) cannot be shown free of a slow decay at any
    count: it keeps its slope check, its a > 0 t-test and its lack-of-fit F at the bound (which still fails a fast
    vanishing), but sets no decay power (`seeds.seed_count`: `decay_unpowered`, both numbers recorded and printed).
    No narrower family is stated to rescue it: it would not come from the derivation. At the registered config this
    is DeepSeek's dec.stream change, both arms (a 4-mixer cycle, crossover ratios up to 25): |e|² 1.7·10⁻⁴ (μP),
    2.9·10⁻⁴ (Engine) against |b|² 0.029 at 128–2048, and 1.6 / 2.2·10⁻³ against 0.13 projected with 4096.
  - **DeepSeek's counts** with that row unpowered: 15 555 at 128–2048; projected with (a) 318, (a) + (b) 228 (246),
    (a) + (c) 82 (161). DeepSeek is not release-ready in any case (module conformance, task 38).

  Arms, widths, levels and thresholds unchanged until chosen.
- 2026-11-06, before any stage ran (slope margin): gate 1a.1's slope check is the hand-set, uncalibrated allowance
  0.15 plus the slope's Student-t margin (`validate.Check.margin`, one-sided where a crossover bounds the row),
  replacing the bare ±0.15; a margin above 0.15 is underpowered and fails. The slope is the mean of per-seed slopes.
  The slope checks join the one family (0.05 split between the models, then over a run's slope checks, low-side fits
  and conformance checks together), and the power rule's count gives every slope margin power 0.95 of lying within
  0.15 at the pilot's spread (`seeds.margin_power`, the χ² law of the conformance count). Thresholds unchanged.
- 2026-11-06: the "write" role is read from the graph (output carried into the residual stream, `stream_contacts`),
  not from the sign of the lr's depth exponent. Under the unit gauge the depth factor sits in the multiplier, so the
  old rule labelled the residual writes "hidden"; they are now "write". The μP gauge's roles are unchanged.
- 2026-11-06, before any stage ran: the range rule (gates 2.3, 2.4, exploratory step 5) is replaced by the paired
  tests of "Paired verdicts" (seed counts accepted through `ACCEPT_SEEDS`), gate 2.1's range / slope thresholds by
  weighted TOST on the drift slope and a one-sided test of SP's falling. Reason (external review): an Engine worse by
  exactly 3 on every paired seed failed at 3 seeds, but two more seeds with the same differences widened the ranges and
  flipped it to "match". Same day: sequential κ_lcb from per-seed second differences (from seeds 2 and 3 alone Δ was
  undetermined in 33-86% of pilots), the drift fit weighted (an independent review found sizes up to 0.08 and a κ bound
  missing at up to 0.09), compared seeds 2..n + 1, one r (shift-free σ), unconditional level ≤ 0.10. Cost: up to 186
  extra P runs per architecture and the counts above, which the user decides on.
- 2026-11-07, before any stage ran (drift test; task 96): gate 2.1's residual-SE drift test (`verdicts.drift_fixed` /
  `drift_negative` on the seed-mean vertices, 2 df) is replaced by bounds on the drift of the spline argmins
  (`verdicts.optimum_drift`; method, proof, size and power in "Gate 2.1, size and power"). Reason: task 94 measured it
  passing 6.7–7.3 % at nominal 5 % on the toy's loss covariance (a seed moves every width's vertex together, which the
  residuals do not see). The Engine's and SP's compared seeds run seed 1's whole W grid (`budget_runs` W = 4·3·7 per
  arm and architecture already counts three seeds on seven lrs; μP's stay at best ± 1): 144 GPU-h per compared seed
  for Engine and SP at small (62 at best ± 1).
  - **Rejected** (rate of declaring fixed at a null edge from 2 to 256 compared seeds; toy / cubics; scratch drivers):
    per-seed tests of a grid-read optimum over-pass more as n grows, its shape bias not shrinking with seeds: the
    three-point vertex at seed 1's anchor 0.054 → 0.53 / 0.038 → 0.72; anchors from half the seeds 0.056 → 0.60 /
    0.040 → 1.00; best ± 2 with an exact cubic fit 0.046 → 0.41 on the toy; P28 eq. 66's derivative test at the grid
    centre 0.08 → 0.99 / 0.07 → 0.99. On the spline optima of the seed means, a delta-method t reached 0.067, and a
    score t (each seed's Newton step at the optima moved onto ±τ, locations and curvature from the seed means; this
    entry's second version, 0.041–0.056 on the toy) reads the slope where the seed means put it and can test the
    wrong well: on f(−x), 1 + x², f(x) with f(x) = 1 + x⁴/4 − 1.4x³/3 + 0.2x² on seven half-octave points over
    [−1.5, 1.5] (spline drift 0.946 against τ 0.125), loss noise sd 1e-6, it declared fixed in 400 / 400 draws at 2, 16
    and 256 seeds (independent review, 2026-11-08). The shipped bounds hold at any curve, so no shape family is needed.
  - **Wandering passes, on purpose.** τ's derivation takes the drift as a line; a lack-of-fit rejection test (per-seed
    Hotelling on the residual contrasts, n ≥ k − 1) would fail any immaterial wander with probability → 1 as n grows,
    the same n-dependence reversed, and an equivalence bound on the residuals needs a margin τ already spends. The
    loss a wander costs at the target is gate 2.3's measurement.
  - **Seed count.** A drift-0 engine passes at 0.00 / 0.00 / 0.03 / 0.81 / 1.00 at 2 / 3 / 4 / 8 / 16 compared
    seeds on the toy (the replaced score t: 0.25 / 0.81 / 0.96 at 2 / 3 / 4; "Gate 2.1, size and power"). The
    registered 2 are unchanged: at 2 compared seeds a drift-0 Engine passes 0.00 under every calibrated law, so as
    registered the release stops at 2.1; the compared-seed count (9–16 on the toy, 32–64 on the synthetic laws for 0.95)
    is the user's decision before any stage runs.
- 2026-11-07, before any stage ran (lack of fit; task 96, two reviews): gate 1a.1's lack-of-fit F (pure error pooled
  over widths as if independent; a mixed row's null the noncentral F at λ₀ = n·|b|²/σ², a plug-in) is replaced by a
  distance-to-null Hotelling test. Reason: task 94 measured the registered design (seed s at every width) correlating a
  row's widths strongly, so the F rejected ≈ 0 at nominal 0.05 on the law and fired at 0.002–0.39 on n^−0.3 at 32
  seeds (findings 2026-11-07). Test (`coord.low_side`, `tested_null`, `lack_of_fit`): per seed z = Qᵀ(y / m_p), m_p the
  pilot's per-width mean (disjoint seeds), Q the complement of the law's columns T / m_p. With m the true mean,
  m = Tc + ρ ⊙ m and E z = Qᵀ(ρ ⊙ m / m_p): 0 on an exact law whatever m_p (K = {0}); under `crossover.PATH_MIX`'s family
  |ρ_w| ≤ b_w, so E z ∈ K' = {Qᵀρ' : |ρ'_w| ≤ b_w (1 + e_w)} whenever m_w / m_p,w ≤ 1 + e_w, e_w the one-sided
  t_{n_p−1}(1 − γ/W) bound from the pilot (Bonferroni over W widths, probability ≥ 1 − γ, γ = α/2). Given the pilot, z
  is linear in the gate's seeds, so D² = min_{m∈K'} n(z̄ − m)ᵀS⁻¹(z̄ − m) ≤ n(z̄ − E z)ᵀS⁻¹(z̄ − E z) ~ T²(p, n − 1):
  tested at α/2 (α for K = {0}), the level is ≤ α at every covariance (Gaussian seeds the approximation). The first
  version normalised by the gate's own seed mean ȳ, whose variance S omits: a review's probe (a tie at K's extreme
  corner, RMS² noise 10⁻⁴·11ᵀ + 10⁻¹⁶·I, 100 seeds, 4000 draws) rejected 0.506 at α = 0.05 and 0.504 at 1.15·10⁻⁴;
  with m_p from 6 pilot seeds, 0.0018 and 0 (`test_coord_mixed_low_side_holds_its_level_normalised_by_a_disjoint_pilot`).
  The pilot's own fits (no prior pilot) use ȳ and report D² without a level. K stays the symmetric box: a signed box is
  invalid for rows reached by several claims (cross-claim products fall outside it by up to 6.3·10⁻⁴ on Llama's logit
  rows), and a union over one shared β gains nothing (the residual grows monotonically with β); PATH_MIX's Gram matrix
  being positive semidefinite would shrink K by 1 − 1/N, but N is stated only for single-claim rows. Calibrated on
  Llama's measured registered-design covariance (32 seeds, 128–2048, the four gated mixed rows, level 0.05, 4000
  draws, each draw's normaliser from its own 6-seed pilot, `coupled_widths --operating-point`): ≤ 0.007 on the law,
  0.001–0.013 at K's extreme corners (MC se ≤ 0.002), at 3, 100 and 1000 seeds. At the gate level 1.15·10⁻⁴ it fires
  on the law × n^−0.3 at 18 / 1476 / 97 / 129 seeds (μP stream, μP logits, Engine stream, Engine logits) and on
  × n^−0.15 at 14 / 164 / 76 / 60, the shipped rate within MC error of `seeds.decay_power`'s exact law; n^−0.5 is a
  law term of RMS² and only the t-test sees it. The power rule simulates this test (Bartlett draws, common random
  numbers across counts) at the gate's K' and α/2. A conformance check with standard error 0 (the out.weight gradient
  under `validate`'s linear loss is exactly constant across seeds) no longer refuses the count: `validate.gate` reads
  it as margin 0, power 1.
- 2026-11-07, before any stage ran (pilot seeds; task 96): the pilot runs p_max + 3 seeds, p_max = widths − 2 the most
  lack-of-fit df a gated law has (`coord.pilot_seeds`: 10⁶–10⁶ + 5 at 5 widths), so every row's Hotelling test has ≥ 3
  denominator df. Reason: at 3 seeds DeepSeek's unmixed μP keymask_1 / mix_5 rows (p = 3) are unidentifiable. The
  pilot starts at 10⁶ and coord.py refuses a count or `--seeds` reaching it, so the pilot and the gate's 1..n are
  disjoint by construction (101 onward overlapped once n ≥ 101).
- 2026-11-07, before any stage ran (count bound; task 96, two reviews): the power rule's count is an upper 95 %
  confidence bound on the count the true values need, the plug-in count reported beside it. Reason: the plug-in moves
  with the pilot's law estimate (Llama's binding μP logit row: 205 and 7922 from two 6-seed pilots, 773 at 32 seeds)
  and undercounts in about half of pilots. Method (`seeds.bounded`), each test at the least favourable end of its own
  region at γ = 0.05: the t-test at a's lower bound (t_m, γ/2) over its spread's upper bound (χ²_m, γ/2); the
  lack-of-fit test (the gate's: K widened by the pilot normaliser's bound, α/2) through the decayed row's G gaps to K
  (`seeds.gaps`: one per facet of the zonotope K, whitened by the pilot's Σ_z; the distance where K has no interior),
  each within ĝ ± t_m(1 − γ/(4G))·sd/√n (sd by the delta method over the law curve, whose relative error is the seed
  means' projected on the law's columns), so all of them hold with probability ≥ 1 − γ/2: every upper end ≤ 0 (K
  with an interior) puts the whole region in K and the decay test is unpowered; a lower end > 0 bounds the distance
  below by the largest, times √(χ²_{m−p+1}(γ/2)/m) for Σ_z (gᵀΣ_z⁻¹g / gᵀS_z⁻¹g ~ χ²_{m−p+1}/m at the fixed gap g);
  otherwise the region straddles K's boundary and there is no count. Slope and conformance spreads at their χ²_m upper
  bound (γ). n the seeds behind the law, m the df of Σ and the spreads. No Bonferroni across tests: the true count is
  the binding test's, so P(every test's true power ≥ 0.95 at the count) ≥ 0.95, to the approximations (Gaussian
  seeds, the delta method, Q at the pilot's curve, the power a function of d: exact at K = {0}); which rows are gated
  is read from the pilot. The first version skipped the decay bound wherever the pilot's decayed mean lay in K: a
  review's case (law 1 + 2/r, 2 % noise, K just inside the true decayed residual, no count within 2²⁴ seeds) gave a
  finite "bound" of 3–6 seeds in about half of 6-seed pilots; now in none of 100 (`test_a_pilot_classing_the_decay_
  inside_k_still_bounds_it`). A region reaching a ≤ 0 or straddling K names the pilot size at which its estimates
  would resolve it (Σ and the spreads at their own df where taken from another record). Coverage (`seed_options
  --coverage`, 400 pilots per size, 1000 draws per count): Llama's 32-seed registered record as the truth (Gaussian
  in log RMS jointly over rows and widths, its mean put on each row's law), the truth's count the shipped gate's
  (`seed_options.gate_rates`: `coord.low_side` and the gate's decision on draws from the truth, each gate normalised
  by its own pilot of that size, common random numbers across counts; every rate ≥ 0.95), level 1.15·10⁻⁴. Pilot
  seeds: truth count; bound finite / bound ≥ truth over all pilots / bound ÷ truth at 5 / 50 / 95 % / plug-in ≥
  truth: 6: 1553; 7 %; 1.000; 3.9, 29, 3100; 0.30 — 12: 1009; 24 %; 0.993; 2.0, 15, 940; 0.42 — 24: 946; 58 %;
  0.998; 2.1, 14, 700; 0.49 — 48: 885; 94 %; 1.000; 2.0, 8.1, 129; 0.47 (the truth's count falls with the pilot: its
  normaliser bound widens K less); the undetermined bounds name a logit change straddling K (Engine's at 6 seeds,
  μP's at 12–48). Not workable at the registered 6-seed pilot; the pilot size is the user's choice (seed-count
  options).
- 2026-11-07, before any stage ran (seed-count options; supersedes 2026-11-06's; the choice stays the user's): counts
  re-derived with the shipped `coord.criteria` and `seeds.py` after the pilot normaliser (lack of fit) and the count
  bound (`python -m experiments.release.seed_options`) from CPU pilots at `pilot_seeds` (seeds 10⁶ onward; DeepSeek
  Engine and μP, its conformance level taken from Llama's pilot); each the 95 % bound / the plug-in count, conformance
  in parentheses the same way; every search monotone, MC se 0.0034 at power 0.95. The gate's K is widened by the
  6-seed pilot's normaliser bound (Llama: e_w up to 0.085 on μP's logit change, 0.25 on Engine's stream), which brings
  μP's decayed logit mean to within 0.008 per seed of K: the plug-in counts grew ×4–60.
  - **Llama 128–2048 (6-seed pilot):** no bound: the μP logit change's decayed gap to K, 0.0083 per seed (sd 0.22),
    straddles 0 (a pilot of 4318 seeds would resolve it); plug-in **461028** (conformance 21 / 10); (b) 90 % / 50 % of
    the 0.05 to the low side: no bound (pilots of 311 / 408 seeds), plug-in 25293 / 35510 (25 / 13, 22 / 11); (c)
    noise ×¼ / ×½: no bound (65 / 265), plug-in 6540 / 27846 (11 / 7, 14 / 8). With Σ and spreads from the 32-seed
    registered record: no bound (17327), plug-in 854324; (b) 46928 / 65771; (c) 12080 / 51764.
  - **Llama with 4096 (a)** (6 widths, 7-seed pilot): **274** / 28 (21 / 10); (a) + (b) 206 / 21 (25 / 13) and
    221 / 23 (22 / 11); (a) + (c) 45 / 13 (11 / 7) and 100 / 18 (14 / 8). Binding at the bound: the Engine stream
    change.
  - **DeepSeek 128–2048:** no bound (μP head.weight, Engine keymask_1 (its region inside K and across it), mix_5 and
    head.weight changes: pilots of 314 / 200 / 2772 / 19 seeds would resolve them); plug-in 145626; (b) 32264 / 45694;
    (c) 5861 / 20643, still no bound (pilots of 115 / 396). Conformance as Llama's. Not release-ready (task 38).
  - **Plug-in instability.** Llama's plug-in moved from 205 (seeds 101–106) to 7922 (seeds 10⁶ onward) under the
    seed-mean normaliser, against 773 at 32 seeds; the bound replaces it (change log 2026-11-07, count bound). Arms,
    widths, levels and thresholds unchanged.
- 2026-11-08, before any stage ran (drift test review; task 96): an independent review found gate 2.1's implementation
  breaking its proved level. (a) `argmin_reach` rooted n·mean² − c²·variance per spline piece and lost narrow kept
  intervals to cancellation (the review's repro passed ≈ 240 / 500 at the null edge); it now isolates each kept set's
  end by certified subdivision ("Gate 2.1, size and power", computation). (b) A compared seed diverging inside seed 1's
  block cut the tested grid, letting the compared seeds choose it, outside the proof; it is now refused (the arm
  undetermined, FAIL, even while other runs are missing). The calibration is re-run (its table: sizes unchanged but the
  toy's 0.002 → 0.001; the diverge law is refused in 0.65–1.00 of draws and loses all power) and the 128 / 256-seed
  columns its text listed, never run, are dropped. A second review: unscaled deviations squared underflowed (losses
  ×1e-170 cut a kept point; ×1e170 overflowed), so each comparison is scaled by exact powers of two first. Thresholds,
  levels and seed counts unchanged.
- 2026-11-09, before any release stage ran (gate 2.1 seed count; user's decision): gate 2.1 registers 16 compared
  seeds (2..17, `sweep.PROTOCOL["w_compared_seeds"]`) for W's Engine and SP runs, on seed 1's whole finite grid
  (`sweep.finite_block`); μP's W seeds stay at best ± 1. Reason: power ≥ 0.95 on the toy's measured curves and
  covariance (drift-0 pass 1.00 at 16, "Gate 2.1, size and power"); the synthetic laws pass less at 16: cubic 0.14,
  quartic double well 0.39, grid edge 0.14. Cost: 14 × 144 / 288 / 576 GPU-h at small / medium / large (+2017 / 4034
  / 8067; totals with contingency as re-derived the same day, Compute table: 3977 / 10061 / 25253). The fail rule for a
  compared seed diverging inside seed 1's block stays, **interim**: a divergence-valid exact test is being derived
  (P38) and may replace it. The unused `budget_runs` is dropped; the Compute table states the W cost.
- 2026-11-09, before any release stage ran (user decision on gate 1a.1's seed-count options, change log 2026-11-07):
  Llama adds 4096 as a sixth width (option (a)); the registered widths are per model (`coord.WIDTHS`: Llama 128–4096,
  its path mixes read to fourth order; DeepSeek 128–2048). The slow-decay power requirement stays on every arm (no
  narrowing to Engine rows).
  - **Llama's count**, from the 7-seed CPU pilot at 128–4096 (`python -m experiments.release.seed_options
    llama4096.pilot.json --conformance-from llama.pilot.json` on this checkout, level 1.15·10⁻⁴): the 95 % bound
    **274** (MC band 266–281), plug-in **28**, binding the Engine stream change; conformance 21 / 10. The gate's
    count is still derived per run by the power rule from its GPU pilot; 274 is the figure the budget assumes. P37 (a
    tighter path-mix null set) and stating `crossover.PATH_MIX`'s path count N may lower it.
  - **DeepSeek** (6-seed pilot, re-judged on Engine and μP: SP's evaluation is now refused as unsettled,
    `solve.Unsettled`, so a DeepSeek coord run stops at its SP arm, open): no bound, the decayed gaps of μP
    head.weight and Engine keymask_1, mix_5 and head.weight straddle K (pilots of 312 / 201 / 2730 / 19 seeds would
    resolve them); plug-in 143 246. Read with those rows' decay unpowered instead of blocking (not registered), the
    bound would be 3734 (binding μP enc.stream).
  - Cost: Compute, gate 1a.1. Arms, levels and thresholds unchanged.
- 2026-11-09, before any release stage ran (user decision: Compute table from the code): the table is generated from
  `sweep.config_gpu_hours` and `sweep.planned_runs` (`python -m experiments.release.sweep --compute-table`; a test
  checks PROTOCOL's copy and the totals steps 8 and 9 quote). Reason: the hand table did not reproduce (W at small 296
  GPU-h before the compared seeds against the code's 566, T 7 / 6 h per run against 8.2 / 8.5; D omitted the 4×
  duration). Totals with contingency: small 3170 → 3977, medium 8640 → 10061, large 22200 → 25253 GPU-h. The assumed
  MFU now steps at d ≤ 1024 (the code gave the d768 parity run 40%). Grids, seeds, arms and gates unchanged.
- 2026-11-09, before any release stage ran (user decision: Slurm array size): every array holds at most MaxArraySize
  elements, Slurm's default 1001 assumed for JUPITER (`sweep.MAX_ARRAY_SIZE`), which the release preflight confirms
  from `scontrol show config`; longer lists are split by `sweep.array_chunks` (advance.sh, stage1a.sh, stage1b.sh,
  `p06_jupiter tasks`; run.sbatch / pack.sbatch take the slice's offset). Reason: W's seeds phase at small is 1840
  one-node runs. Runs, throttles and the 8-node cap unchanged.
- 2026-11-09, before any release stage ran (user decision, DeepSeek's pilot): DeepSeek gets no exemption from the decay
  power; its rows straddling K at the 6-seed pilot are resolved by a registered pilot size (`coord.PILOT_SIZES`,
  `coord.rows_pilot_seeds`, read by `seeds.py`): 2800 seeds for the slope and low-side rows at DeepSeek's registered
  widths, the largest `seeds.pilot_needed` over those rows (μP head.weight, Engine keymask_1, mix_5, head.weight: 312 /
  201 / 2730 / 19) rounded up to two significant figures. A row still straddling at 2800 leaves no count, named with
  the size that would resolve it, as before. Llama (no straddling row) keeps p_max + 3 = 7; module_conformance's pilot
  stays at p_max + 3 on both. dec.stream stays unpowered as recorded. Not a two-stage pilot (stage 2 sized by stage
  1's `pilot_needed`): taking stage 1's count where it resolves covers only with probability ≥ 1 − γ(1 + P(stage 1
  straddles)); the exact variants cost a model whose stage 1 resolves extra (a second pilot always, or stage 1 at γ/2).
  - Expected count, the CPU pilot's estimates at 2800 seeds (df 2799, `seed_options` registered split, conformance
    level from Llama's pilot, Engine and μP): bound **17419** (MC band 17021–17939), plug-in 9304, binding Engine
    mix_5 (at 2730 / 5600 / 11200: 17587 / 14134 / 12326; pilot + count at 2800 within 3 % of the least of
    these four). The region resolves at the named size because a mixed row's K narrows with the pilot's normaliser bound; an unmixed
    row's (K = {0}) gap lower end is ≈ 0 there and its count can pass `seeds.CAP`
    (`test_a_row_straddling_at_the_small_pilot_is_resolved_by_the_pilot_size_it_names`).
  - Cost by the FLOP model (0.13 GPU-h per 3734 seeds × 5 widths × 3 arms): the pilot, 42 000 measurements, ≈ 0.10
    GPU-h; the gate at 17419 ≈ 0.61 GPU-h; on CPU (2.2 / 3.7 / 7.5 / 16.6 / 49.6 s per measurement at 128–2048, 2
    threads) the pilot alone is ≈ 186 CPU-h: GPU only.
  - SP's rows are not in the estimate: a DeepSeek coord run stops at its SP arm (`solve.Unsettled` since master's
    task 86; task 102). If SP's rows straddle at a re-run 6-seed pilot with a larger `pilot_needed`, the size is
    re-derived by this rule. Arms, levels and thresholds unchanged.
- 2026-11-09, before any release stage ran (divergence-valid drift gate; task 104): gate 2.1's interim rule failing an
  arm when a compared seed diverged inside seed 1's block is replaced. A diverged loss is a missing value of its latent
  Gaussian loss; each width's reach is the tighter of #148's t reach (only where the width's losses are all finite) at
  α_t = 0.045 and a certified-sign reach (gpt-6-pro's P38, Lemma 4 and Theorem 3, applied to the same slope and gap
  tests) at α_s = 0.005, union bound over widths and the two: level ≤ 0.05 under any divergence mechanism ("Gate 2.1,
  size and power"; P38's claims checked by `python -m experiments.p38_checks`, its own Bonferroni contrast-box gate and
  joint sign-flip refinement measured there and not adopted: the box gate passes 0 of 500 drift-0 draws at 16 seeds on
  every synthetic law where the t reach passes 0.12–0.33 (500 draws), and the joint test's critical count at the true means equals
  Bonferroni's 15 of 16 in every draw). Cost: without divergence the t reach runs at 0.045, not 0.05 (16-seed pass
  0.14 / 0.39 / 0.14 → 0.12 / 0.36 / 0.12 on cubic / quartic / edge). The split maximises that power among the three
  measured; at 16 seeds it buys ≈ 0.001 of divergence power for ≈ 0.02 of no-divergence power (a width with one
  diverged compared seed keeps only a slope sign test needing 15 of 15), stated in the calibration: the change makes the
  gate valid under divergence, not powerful there. The 16 compared seeds, τ and the arms unchanged.
- 2026-11-09, before any release stage ran (exact gate null; task 104): gate 1a.1's mixed-row lack-of-fit test changes
  from the Hotelling distance to the pilot-widened image of a residual box (tested at α/2) to gpt-6-pro's P37 two-cone
  test against the exact null cone of `crossover.PATH_MIX`'s family (one amplitude coordinate kept, T± = n·min(d²(Z̄,
  K), d²(Z̄, −K)) against the p-dimensional Hotelling quantile, level α at any covariance; P37 Theorems 8, 9). The
  normaliser no longer enters the null (T± is the same at every normaliser), so no pilot widening; every lack-of-fit
  rejection, an exact law's included, is decided on a certified bound (interval polar certificate, exact rational
  statistics, mpmath F quantile). P37's claims checked by `python -m experiments.p37_checks` (none refuted; #148's
  widened box was valid, only loose). The power rule is re-derived for the test (`seeds.bounded`: gaps along
  functionals fixed by the pilot's seed means, hence χ²_m for a mix's). Counts from the same CPU pilots (7-seed Llama at
  128–4096, 6-seed DeepSeek on Engine and μP; #148's code reproduces its figures on them: 274 / 28 and 17422 at 2800):
  Llama's 95 % bound 274 → **260** (plug-in 28 → 24; binding Engine stream change); at a 14 / 28 / 56-seed pilot (the
  7-seed estimates at that df) 93 / 58 / 45 → 84 / 52 / 40, so the pilot size, not the null, now sets most of the
  bound: pilot + count 267 at 7 (#148: 281), 80 at 28. DeepSeek: plug-in 9304 → 4596 (at the 2800 df); the pilot sizes its rows
  need fall from 312 / 201 / 2732 / 19 to 24 / 1743 / 112 / 8 (μP head.weight; Engine keymask_1, mix_5, head.weight;
  keymask_1's decayed mean lies inside K, to be shown so), so `coord.PILOT_SIZES` is re-derived by its rule: 2800 →
  **1800**; the expected count 17419 → **8599** at 1800 (7495 at 2800; binding Engine mix_5): pilot + count 20 219 →
  10 399. Cost: Compute, gate 1a.1. Arms, levels, decay and thresholds unchanged.
- 2026-11-10, before any release stage ran (pilot size; task 104): each model's registered rows pilot
  (`coord.PILOT_SIZES`) is the size n minimising the expected total n + count(n), count(n) the power rule's 95 % bound
  with the CPU pilot's estimates read at n seeds (df n − 1; `seeds.pilot_size`: a 2^¼ grid from the smallest size at
  which no row straddles, then an integer search, the smallest size of the least total it evaluated; a registered
  heuristic, not a certified minimiser). It replaces the user's 7-seed
  Llama pilot and the "largest `pilot_needed`, rounded" DeepSeek rule: both cost more in total. Llama (CPU pilot at
  128–4096): 27 seeds, count 56 [55, 58], total 83 (7 seeds: 7 + 331 = 338; the total is 83 from 27 to 31). DeepSeek
  (Engine and μP; Llama's conformance level): 2373 seeds, count 7995 [7813, 8202], total 10 368 (figures superseded the
  same day by the exact count bound, below). A mix's decay power in the count is the
  directional noncentral-t lower bound on the shipped gate along the count's two recorded polar functionals, which the
  gate tries first (P37 Theorem 11 (32)): it rises with each functional's noncentrality, so the region's least
  favourable point is its lower gap ends with Σ at its χ²_m bound, a bound on the certified decision (an independent
  review: the radial shrink was not least favourable for a cone, and the Monte Carlo of the numerical distance
  over-stated a decision the certificate could not make); an external covariance keeps its df when a pilot is
  read at another size; the gate re-certifies the recorded functionals polar before using them (a stale count
  cannot raise the level); the two functionals' χ² events are Bonferroni'd. module_conformance keeps p_max + 3. The
  gate's own count is still derived from its GPU pilot. Cost: Compute, gate 1a.1.
  **Neither the level nor the count's coverage depends on how the pilot size is chosen.** The registered size is a
  function of the selector pilot (seeds 10⁶ onward, `coord.py --selector`); the count and a mix's recorded functionals
  are functions of the confidence pilot (seeds 2·10⁶ onward, `coord.py --pilot`); the gate runs seeds 1..n: three
  disjoint, iid seed ranges (a seed sets init and data, so disjoint seeds are independent draws; coord.py refuses
  overlapping ranges). Level: conditional on both pilots, each gate test has level ≤ its α for any fixed n ≥ its
  minimum and any fixed certified-polar functionals (a recorded functional only after the gate re-certifies it), so
  P(reject | pilots) ≤ α, and unconditionally too (a data-dependent n inflates a level only when it depends on the
  tested seeds themselves, as in optional stopping; one count is fixed before the gate runs). Coverage: conditional on
  the selector, the registered size is fixed and the confidence pilot is a fresh iid sample of that size, so the
  count's fixed-size confidence statement (`seeds.bounded`) holds as for any registered size.
- 2026-11-10, before any release stage ran (local estimand and joint drift test; task 104, the user's request to cut
  gate 2.1's cost): the estimand's interpolant is the local C⁰ piecewise cubic (piece j through grid points j−1..j+2),
  so a diverged loss enters only the tests whose support reads it, decided there by certified signs and elsewhere by
  the t on all n seeds; a joint one-sided t across widths on T(m) = Σ σa_k S′_k(m_k) bounds each side over the box of
  the per-width reaches. Levels: slope 0.006, gap 0.024, sign 0.005, joint 0.015 (union bound, level ≤ 0.05 under any
  divergence; "Gate 2.1, size and power"). 0.95 drift-0 power at: toy 11 (11), cubic 21 (39), edge 23 (34), mnar 31
  (123), diverge 58 (> 256), quartic 42 (28; the C⁰ interpolant reads a minimum near a knot less well), in brackets
  the first gate of 2026-11-09. Interpolation error under the toy's sub-grid shifts: 0.076 / 0.059 / 0.028 octave at
  widths 32 / 64 / 128 (not-a-knot 0.074 / 0.040 / 0.015). Not adopted: bounded completions (no protocol-certified
  bound on a diverged run's latent loss exists: P38 §3); a C¹ Hermite interpolant (not-a-knot's accuracy but its slopes
  read the top point from the middle piece: diverge 0.17 at 64). Open (P50): an interpolant
  with both, the best exact cut at a masked end, a test within 1 + o(1) of the delta-method oracle. The 16 compared
  seeds, τ and the arms unchanged.
- 2026-11-10, before any release stage ran (exact count bound; task 104, an independent review): the count's 95 %
  bound had no exact coverage (σ relative to the pilot's own mean, a delta-method gap interval, directions chosen from
  the data), and the CPU pilot that registered the sizes and the GPU pilot shared seeds. Now: the normaliser is the
  law's leading power r^{qe} (no pilot mean); a mix's candidate functionals are data-free (the polar cone's extreme
  rays in the fixed span of its coordinates, and the amplitude functional on −K); the bounds invert exact noncentral t
  (a's effect, each mix gap of x_s = (c⊙d)·y_s, Bonferroni over the five one-sided bounds) and noncentral F (an exact
  law's decayed noncentrality from the pilot's Hotelling T²) laws, joint over (1 + M + 1) regions; the powers are closed
  forms (no Monte Carlo). The alternative is the row's true mean × n^−0.3 (#148's "pilot law" where the row holds its
  law). Selector (`coord.py --selector`, seeds 10⁶ onward), confidence pilot (`--pilot`, 2·10⁶ onward) and gate (1..n)
  are disjoint. An exact law's certified rejection now encloses an exact annihilator (a rounded QR basis rejected a
  tiny-noise null); quantiles are certified (`experiments.quantiles`). The registered pilot is planned for a correct
  engine: the selector's law-curve estimates read at n, the smallest size from which the confidence pilot resolves
  every region with probability ≥ 0.95 under the plan (`seeds.resolution`, a union over the fits), then the least
  total (a planning rule; the gate's count, exact on its own pilot, is the guarantee). The joint γ covers the rows and
  module_conformance: (1 + M + 1) regions. Registered: Llama 46 seeds, planned count 66, total 112 (was 27 + 56 = 83
  under the approximate bound; #148 7 + 274); DeepSeek 55920 seeds, planned count 6758, total 62 678 (was 2373 + 7995
  = 10 368; #148 2800 + 17419), set by Engine keymask_1, whose decayed mean lies ≈ 0.02 per seed inside K under the
  law: resolving it (showing its decay test unpowered, the registered rule since 2026-11-09) with probability 0.95
  takes ≈ 54 000 seeds at the exact bound; the plan omits SP's rows (DeepSeek's SP arm stops at `solve.Unsettled`)
  and takes Llama's conformance test count for the level. Were the confidence pilot to reproduce the selector's own
  sample means, the gate's counts would be 29 (Llama) and 161 (DeepSeek). Cost: Compute, gate 1a.1.
  A mix is declared unpowered only when its decayed mean is confidently inside an inner wedge of K (two atoms'
  certified slopes; the shifted polar rays bound a slightly larger cone, whose strip outside K an independent review
  showed a large pilot would exempt), seven one-sided bounds per mix.
- 2026-11-11, before any release stage ran (user decision, decay power; task 125 will replace it): a row whose decay
  the count finds undetectable (`decay_unpowered`: its decayed mean confidently inside an inner wedge of K) is
  undetermined and fails the gate (`coord.undetectable`; collect fails a result listing any), replacing the count
  bound's exemption (2026-11-07, count bound: "keeps its tests but sets no decay power"). Reason: a row whose test
  cannot detect a vanishing update must not pass. Consequence: Llama's multi-reach rows, whose product families hold
  their decayed means, fail gate 1a.1 until task 125's direct decay test replaces this rule.
- 2026-11-11, before any release stage ran (lack-of-fit screen; an independent review of #170): the mixed test's float
  screen measured T± against the numerical inner cone, so a null row past it whose certificate ran out failed outside
  Theorem 9's event (the cycle's five paths: 3 of 100 at 0.05 on Llama's low edge). The screen now uses a certified
  outer wedge K⁺ ⊇ K (`coord.outer_section`: the numerical cross-section widened by `polar_support`'s certified excess
  per side, data-free, cached), whose T± is at most K's: any failure needs K's T± past the threshold, so the level is
  ≤ α at every count, rejections and exhaustion together, beside the skipped screen's probability (a Wishart
  eigenvalue-ratio bound, `_skipped_screen_bound`). Checked at the planned counts (Llama 66, DeepSeek 6758) on the
  tie, two-reach and cycle families' cone edges. A looser K⁺ (an undecided excess) only passes more rows; the count's
  power rests on the recorded functionals, tried before the screen.
- 2026-11-11, before any release stage ran (design, decay test and looks; task 125, owner decision of that day;
  written 2026-11-12 on the consolidated branch; it replaces the count of 2026-11-04 to 2026-11-10 and the decay-power
  rule above): at 8 × 128 uses per step the binding crossovers sat at widths ≈ 1600–3200, inside the measured
  window, so on one-reach rows the decayed family lay inside the null cone and no seed count could exclude it.
  - Design (`design.py`): Llama 1 × 64 positions, vocabulary 64; DeepSeek 1 × 32, vocabulary 64 (`design.search`:
    the largest powers of two with every reaching crossover below width 128). `design.certificate` certifies per
    low-side row, before any seed, that d⊙K meets K only at 0 in the coordinates the decay test reads; a failing
    design refuses every run; an arm whose evaluation is refused refuses every run but a diagnostic, which
    measures the other arms. The certificate is about power only: no level
    rests on it. The gate now tests n ≫ uses; the release regime, uses ≫ n, is not tested.
  - Decay test (`coord.decay_exclusion`): a row passes only if H_dec: E y ∈ d⊙K (its law times n^−0.3) is rejected
    by the certified lack-of-fit test on the shifted law, beside a > 0 and no lack-of-fit failure.
  - Levels (`claims.SPENT_LEVEL`): α_A = 0.025 over the tests whose rejection fails the engine (Bonferroni over a
    run's tests and both models), α_B = 0.025 for those whose rejection is needed to pass (each at the full share).
  - Looks: n_k = ⌈n₀·2^{k/2}⌉ up to a registered cap, look k at 2^−(k+1) of each share; `coord.py` has no option that
    sets a look, a count or a cap, publishes once and replays a decided look from its checkpoint. n₀ and the cap come
    from the selector pilot ("Selector pilot", the registered procedure) and are pending for both models
    (`coord.LOOKS_PENDING`: `--gate` refuses them). Gate 2.1 takes registered looks alike: 24 / 34 / 48 / 68 / 96
    compared seeds at 2^−(k+1) of each of its four shares ("Gate 2.1, size and power").
  - Deleted: the count, its confidence regions, the confidence pilot, the registered pilot sizes and
    `seed_options.py`. Kept: the selector pilot, for n₀ and the cap only.
  - Guarantee, against the registered one. Failing a correct engine by a rejection: ≤ α_A at any covariance
    (was ≤ 0.05 over all tests). Passing an engine with a ≤ 0, or whose RMS on a low-side row is its law times
    n^−0.3: ≤ α_B = 0.025, with no pilot, plan or power calculation in the bound (was a miss ≤ 0.05 conditional on the
    count's coverage, another 0.05, with rows the count found undetectable failed outright since the entry above).
    A row whose decay cannot be excluded still never passes: it fails as underpowered at the cap.
  - Decay bound (added 2026-11-12, before any seed; a break-it review of the above). H_dec is the n^−0.3 family in
    K's box alone, and rejecting it is no evidence against a wrong engine outside it: in float simulations of the
    shipped statistics (the tests' synthetic laws, not the certified code) a decay n^−δ with δ between ≈ 0.37 and the
    law's gap, or a law decayed by n^−0.3 with its constant outside the box, passed with probability near 1 (the
    lack-of-fit test saw a law almost inside K, the fitted a was positive, the exclusion rejected from the far
    side), and a row no crossover reaches was held by its two-sided band alone. Every row with a derived exponent
    now also needs its decay bound to reject ("Decay bound" above; `coord.decay_contrast`,
    `claims.DECAY_CONTRAST_NULL`): its null holds every law on the row's open side decayed by δ ≥ 0.3, whatever its
    constants, at level α_B over the looks. The planner sizes the looks on it too, and `design.certificate`
    certifies its power on K (`design._bounded`). The decay exclusion stays a pass-class test: for a lowering family
    it is now implied in coverage, and it may be dropped once the bound's power is measured. Not covered: a deviation
    of 0.3 on a row's closed side (a law past the derived end ratio there, decayed; growth on a row no crossover
    reaches): the band's margin admits up to 2 × SLOPE_TOLERANCE, so the fail-class slope check alone passes it, in
    simulations of the looks from the first powered one, with probability 0.009 / 0.034 / 0.084 / 0.20 / 0.27 at
    per-seed CV 2 / 5 / 10 / 20 / 30 % (0.34-0.71 at +0.25).
  - Closed-side decay bound (added 2026-11-13, before any seed): a mirrored contrast for that gap. Each row now carries
    a bound per side (`coord.SIDES`), the closed one with c = r^{q(e+0.3)} (mirrored for a raising row), its null the
    mirror conjunct of `claims.DECAY_CONTRAST_NULL`; a row passes only where both reject (intersection-union: no change
    to α_B). Superseded the same day (the review entry below): that c started from the derived end ratio. The planner
    sizes the looks on both, and `design._bounded` certifies both on K. In the shipped `coord.judge`, a lowered row
    measured 0.3 above its exponent (lognormal 30 % noise, 8 seeds, 4000 draws) held its powered slope check in 13.7 %
    of draws, all with the open bound rejecting; with the closed bound it passed in 0.53 %, within the first look's 1.25
    %.
  - Llama's design 1 × 64 was refused by the bound's certificate: on the delta `blocks.stream` row of both arms
    (mixed, five sign-coherence reaches at ratios 0.785 ×4 and 0.286, lead 0, q = 2, r = 32) the family's atom with
    every crossover at its bound has end ratio ≈ 0.085, below c = 32^−0.6 ≈ 0.125, so a correct engine at those
    crossover weights lies in H_slow. K is not narrowed: `crossover.PATH_MIX` bounds each β_k on its own, and no
    derivation bounds their sum. `design.proposal` now also halves the counts of a failing row's crossovers below the
    smallest width (verified by the next certificate); the search goes START → 1 × 64 → 1 × 32, which certifies
    every Llama row on both sides (2026-11-13). Registered: Llama 1 × 32 positions, vocabulary 64.
  - Closed-side constant (review, 2026-11-13, before any seed). On a lowered row K's end ratios lie in [ρ_K, r^{qe}], so
    c = r^{q(e+0.3)} put K's own laws, moved up by n^0.3, outside the closed null: a wrong engine at e + 0.3 near K's
    box corner rejected it while its slope (≈ e − 0.05) held the one-sided check. Now c = ρ_K r^{0.3q}
    (`coord.family_end_ratio`, its least where the open side's move lowers y, else its greatest:
    `coord.closed_starts_least`), the Lean mirror conjunct at ρ = ρ_K. In the shipped `coord.judge`, K's corner law
    moved up (RMS² = (1 + 16/r) r^0.6, lognormal 30 % noise, 8 seeds, 2000 draws): its powered slope check held with the
    open bound rejecting in 76 % of draws; it passed in 0.85 % (first look's level 1.25 %), against 73 % with the
    derived end ratio as ρ. Llama's 1 × 32 still certifies both sides (m κ = 1.96 on delta `blocks.stream`, 3.94 on
    `out.weight`); DeepSeek's was not re-checked (its certificate ran past 25 min).
  - Run on this branch: the Lean builds of `Proofs/GateLevel/Looks.lean` and `DecayBound.lean`. Not yet run: the
    selector pilots and the calibrations. Blocking before any gate seed: calibrate both decay bounds' levels at 1 × 32's
    measured per-seed distribution (few uses inflate the level under `assumptions.GAUSSIAN_GATE_SEEDS`).
- 2026-11-12, before any exploratory run (unit gauge dropped; d-init added; task 134): the unit-gauge runs were
  vacuous. Off the trace base `UnitInit` stores weight / α under a forward multiplier α with lr / α, ε α, wd α, so on
  this all-AdamW arm it trains the μP trajectory (Proposition 4; exact in real arithmetic, noise-level in bf16; pinned
  in fp64 by `tests/test_release_train.py::test_unit_gauge_trains_the_mup_trajectory`). Dropped from the procedure and
  code; H1 is untested (it needs unit-scaled ops). Added d-init, (d) with the engine's init κ, to test whether it
  predicts the conversion as well as the measured κ. Cost recomputed from run counts: the old 166 GPU-h was an
  undercount (arm (d): 30 runs × 1.22 = 37 GPU-h, not 25); about 123 now.
- 2026-11-12, before any release stage ran (FLOP model; task 131): `arms.flops_per_token` counted the untied head
  twice: `parameter_counts`' non-embedding count already holds `out.weight` / `head.weight`, and a further
  6·vocab·width added it again. Fixed at the cause (the model's matmuls once each; a toy model counted by hand checks
  it). Compute: totals with contingency small 5302 → 3754, medium 12712 → 9573, large 30554 → 24154 GPU-h; per run
  T 8.2 / 8.5 → 6.8 / 6.2 (small), P 0.78 / 1.22 → 0.52 / 0.75 GPU-h (Llama / DeepSeek); a W compared seed 144 / 288 /
  576 → 103 / 205 / 410. Gate 1a.1's estimates move by under 2%. Run node counts (`sweep._resources`) follow the
  same model. The exploratory arm (d-init included) 123 → 77 GPU-h.
- 2026-11-14, before any exploratory run (arm (d) and d-init κ; an independent review of #233; **confirmed by the
  owner 2026-11-14 (for now: arm (d) re-registers with frozen predictions once exact κ via the TP limit lands)**,
  arm (d) being registered): (1) arm (d)'s κ was the directional derivative ‖Δf‖ of the logits. The
  optimal-constant conversion needs b / a of the loss's quadratic model along the step (c* ∝ a / b; the note's §2),
  which ‖Δf‖ gives only at equal alignment with −∇_f L; κ is now b / a by central finite differences of the loss
  (exact, no Gauss-Newton), on the same halving protocol with an ε² Richardson step. (2) d-init read κ at init as the
  aligned first step, wrong by the same alignment factor; it now reads each match's ratio, which the engine gives only
  where structure certifies a Jacobian-only rescale (its rms closure omits use correlations, so equal alignment is
  never derived otherwise). U and the run condition follow: a match without a determined ratio is unconverted, and
  d-init runs only with at least one determined ratio, which Llama → DeepSeek does not have.
- 2026-11-15, before any release stage ran (lack-of-fit certificate, a ~13 s search per rejecting draw): a certificate's
  shift now comes from K⁺'s certified slopes (`coord.family_slopes`: c·f / f_W = a w₀ + w₁ g is affine in the slope g,
  so one data-free search serves every draw) instead of a per-draw `polar_support` search. Same level argument; a
  certificate missing its threshold is undetermined where the slope search it uses ran out.
- 2026-11-20, before any release stage ran: `DeepSeekV41`'s decoder (CSA2 ratio 1) gave its indexer's scores no
  causal mask, so its top-k over the global KV could select future positions, whose encoder state holds the next
  tokens. Fixed (masked at every ratio; `test_every_replica_is_causal`, `test_the_trained_executors_are_causal`).
  Every DeepSeek number registered above from CPU pilots (2026-11-04 to 11-10: seed counts, μP keymask_1 / mix_5
  t-values, pilot sizes, "binding Engine mix_5") was measured on the non-causal decoder, and the trace now holds one
  more keymask op in each decoder block, so the rows named by trace order after it are renamed: the DeepSeek planner
  and selector pilot must be re-run, and their rows re-read, before gate 1a.1. Llama is unaffected.
- 2026-11-24, before any release stage ran (transfer regret; an external review, accepted by the CTO): gate 2.1's
  Engine claim was the drift slope alone, which a monotone late drift passes while carrying the proxy's lr costs twice
  Δ (minima 0 / 0 / 0 / 0.375 octave at 256..2048, κ = 1: slope bounds [0.112, 0.113] inside τ = 0.125, regret 0.0625
  at 2048; `test_a_late_monotone_drift_passes_the_slope_but_fails_the_regret`). The Engine now passes on the held-out
  regret of the carried lr ("Gate 2.1, transfer regret"), the slopes reported only (CTO, after the round-2 and round-3 crossover
  referees: below the vocabulary's loaded token count no slope tests an exponent, and the shipped slope test passes a
  drift of 0.04 with probability 0.30 at r = 0.3), and the step test added ("Gate 2.1, step conformance"; executor
  pending; ≈ 5.6 GPU-h per variant plus start-up, outside the totals above). SP runs no later look (its lines read
  look 0), which the totals, counting W's first look only, never included. P's κ looks now precede W's later looks (the regret needs Δ). Gate 2.3 adds the retuned Engine at the
  target, in small and medium only (owner), each tuned comparator chosen only once its 5 seed-1 points are all in.
  Codex reviews of #445 (CTO): prerequisites and completeness are data, one gate table read by the launchers, sweep,
  train, analyze and the collector ("The gate table"); a rival that sometimes diverges is read on its finished seeds;
  claims narrowed to "Release claims"; then one pure verdict per gate rendered by every report, one `authorize`
  before any side effect (ACCEPT_SEEDS included), a carried divergence decisive before Δ, the regret conditioned on
  both runs finishing, and 2.5 read from the registered curves; gate 2.1 is one verdict needing both parts (MISSING, and no launch, while the step
  executor is pending); the regret's rival set, divergence claim (finite-loss regret plus a certified divergence-rate
  bound) and its calibration are stated in "Gate 2.1, transfer regret". Compute: T 174 / 2170 / 8568 → 265 / 3339 /
  8568 GPU-h, totals 3754 / 9573 / 24154 → 3858 / 10917 / 24154 (small / medium / large; the retuned Engine's seeds
  counted as if its best moved; where it stays at P's lr only its 5 seed-1 runs are new: +65 / +835 GPU-h before
  contingency); W unplanned at most 6.0 / 11.9 / 23.9 GPU-h per compared seed where c leaves a target block.
  Fourth Codex review (CTO, 2026-11-25): T's comparisons and XT's run move to confirmation seeds disjoint from P's
  (same counts, no extra cost), so n is a fixed design for them; the regret's exact level is stated conditional on
  Gaussian jointly finished differences, the truncation cases reported as sensitivity checks; evidence is selected by
  registered identity before grids or verdicts derive from it; `authorize` adds Stage 1b's calibration, the registered
  T / XT / X / parity runs, and runs before env.sh writes anything.
  Fifth review (CTO, 2026-11-25): readers chose evidence by loose matching (stage, arch, arm, label); every config now
  carries a recipe id and every reader and `authorize` take runs only by membership in the recipe sets the current
  evidence registers ("Recipe identity"); P's and W's later looks are one phase per look.
  Sixth review (CTO, 2026-11-25): an artifact's identity was its name or a loose key; runs are now content-addressed
  (data identity and topology included), readers take registered lr and seed points only, follow-ups wait for a complete
  seed-1 curve, diagnostics must be registered, and the calibration, verdicts and GO_MEDIUM carry their inputs' hash
  ("Content addressing", "Persisted prerequisites"). The trainer authorizes a config by its experiment's registry
  (`train.AUTHORIZE`: the release's gates, the demos' plan).
  Pre-train review (CTO, 2026-11-26): gate 2.5 and tuned SP's target fit read a curve's follow-ups at every look
  reached (`sweep.registered_points`: gate 2.1's later W looks, κ's P looks) and wait until each has an outcome; Stage
  1a's packed trainers name one rank per node, and a finished run prunes before the topology check. A registered point
  with two terminal runs is refused by gate 2.5 and the tuned-SP fit, and fails gate 2.1's walk at the look that reads
  it, so a reached look stays reached. Gate 2.5's FAIL stands whatever else is missing only when no run can change
  it ("Verdicts"); a seed average without an interior minimum waits, as later looks add seeds.
- 2026-12-05, before any probe ran (step-one probes; the owner's decision 2 and gate criterion): a planted-fault power
  test of the registered design (CPU, Llama engine arm, widths 128 to 4096, 7 selector seeds, each shipped coefficient
  of each group and of all groups moved n^±1/2) found every lr −1/2 fault uncovered: both change rows are one-sided
  (sign coherence lowers them), so a lower slope is open, never a failure; W_q / W_k reach no gated row. Gate 1a.1
  adds two probe designs (`coord.probes`), Llama only, each running the registered arm's model and coefficients (a
  probe whose trace derives other executed coefficients refuses, `coord.probe_rules_refusal`) for one step on its own
  batch, its rows read off its own trace and certified like the registered design's (`design.refusal`):
  - T1, 1 sequence × 1 position: the change rows of the stream and the logits. At one use per step the trace places no
    sign crossover (P_eff = 1), so the stream row is two-sided; the logits row keeps the head's vocabulary split
    (lowers). Premises stated on each row: norm floor, W_2 preactivation variance (P415 claim 4: within 0.1 of coherent
    from fan-in 8), scalar gains, untied weights (the last two checked on the built model, `coord.probe_refusal`).
  - T2, 1 sequence × 2 distinct ids (`coord.probe_tokens`): the attention scores at init and their change, for W_q /
    W_k. Premises: norm floor, scalar gains, untied weights, distinct ids.
  Probe rows join the look's tests (`n_row_tests`), so every row's level tightens. The thresholds, widths, looks and
  registered design are unchanged. The owner's criterion (a gate passes when no decided row disagrees and every
  coefficient's ±1/2 fault fails a decided row; undetermined rows neither pass nor fail) is adopted; `coord.decide`
  takes it with the saturation excuse (#584), and this entry changes no verdict rule.
- 2026-12-05, after the T1 / T2 power test and its diagnostic, before any run of these rows (owner's decisions): the
  probes' stream and logits rows decided only lr −1/2 of all groups and of the embedding. At Llama's registered depth 1
  the stream row is the embedding's output; the logits' change is the head's; the scores' change mixes W_q's, W_k's and
  the embedding's. Chosen after that diagnostic, each probe also gates the change of every parameter's own read
  (`coord.own_reads`: the output of the op reading it, followed through reshapes and parameter-free norms, so before any
  residual add): T2 the reads that reach the loss only through an attention score (q and k after the qk-norm; at one
  position a softmax passes them no gradient), T1 the rest. The stream, logits and scores rows stay.
  The power test reports a multiplier on a parameter whose own read the loss is invariant to rescaling
  (`onset.loss_scale_invariant`: W_q and W_k before the qk-norm, resting on the norm floor) as not exercised, the
  forward being invariant to it. Its not-exercised criterion (ε, weight decay), registered after seeing the power
  test's losses and applied to those same losses: a fault is not exercised iff at every registered width the upper
  95% bound of |the paired mean change of the final training loss| (fault against clean, same seed) is below 0.1 of
  the clean final loss's seed-to-seed spread; at or above it, a fault no decided row catches is uncovered. The
  coefficients left uncovered or not exercised are listed under "Not tested by Gate 1a.1".
