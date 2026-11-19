# Pre-registration: mHC depth and width transfer, engine vs published rules by analogy vs μP

Committed and pushed before any measurement run. Only the pilot and timing runs below ran earlier. Engine at this branch's
base (`97822b9`), unchanged.

## Model and training

`mhc_models.py`: width 64, n = 4 streams, byte vocab. Each block is two mHC sublayers: `research/attnres_depth`'s
QK-norm rotary attention, then its dense SwiGLU MLP. The mHC wiring is the repo's DeepSeek sublayer
(`experiments/models/deepseek.py` `Sublayer` / `HyperConnection` / `Collapse`):
- read A = σ(·) + 1e-6, write C = 2σ(·), mixing M = executed `torch_ops.sinkhorn` (20 iterations, ε 1e-6);
- each map is one projection `fn` of RMSNorm(vec X), times a gate α (init 0.01), plus a static bias (init 0);
- the embedding is copied into the 4 streams, and a σ-weighted mix collapses them before the final norm.

Training, as in `branch_depth_exponent` except the step count:
- data: byte-level CPython 3.13 stdlib, file-level train / val / test split;
- Adam (0.9, 0.99), base ε 1e-8, no weight decay;
- batch 32 × 64, **200 steps**, 5% warmup + cosine;
- val (256 windows) selects; test is reported alongside.

## What the engine derives (step 1)

trace (width 64 / 128, depth 1 / 2) → `derive_for(ADAM)` → `parameterize(MultiplierFree)`.
- **`unresolved == []`. Nothing is refused, and no group is unreached.**
- Rules are listed as init / lr / ε. Exponents in L are given for each arm, relative to the engine, as init / lr / ε.
  The analogy and μP arms copy the engine's width exponents.

| group | engine rule (init / lr / ε) | engine L-exp | analogy L-exp | μP L-exp |
|---|---|---|---|---|
| `embed.weight` | 1 / 1 / n^-1 | 0/0/0 | 0/0/0 | 0/0/0 |
| `hc.fn.weight` (mixing projection) | n^-1 / n^-1 / L^-2 n^-1 | 0/0/-2 | 0/0/-1 | 0/0/0 |
| `hc.alpha_pre` | 1 / 1 / L^-2 n^-3/2 | 0/0/-2 | 0/0/0 | 0/0/0 |
| `hc.base_pre` | 0 / 1 / L^-2 n^-1 | 0/0/-2 | 0/0/0 | 0/0/0 |
| `hc.alpha_post` | 1 / 1 / L^-1 n^-1 | 0/0/-1 | 0/0/0 | 0/0/0 |
| `hc.base_post` | 0 / 1 / L^-1 n^-1/2 | 0/0/-1 | 0/0/0 | 0/0/0 |
| `hc.alpha_res` | 1 / 1 / L^-1 n^-1 (**ε one-sided**) | 0/0/-1 | 0/0/0 | 0/0/0 |
| `hc.base_res` | 0 / 1 / L^-1 n^-1/2 (**ε one-sided**) | 0/0/-1 | 0/0/0 | 0/0/0 |
| `norm.weight` (sublayer) | 1 / 1 / L^-1 n^-1 | 0/0/-1 | 0/0/-1 | 0/0/0 |
| `wq wk wv w1 w3` | n^-1/2 / n^-1 / L^-1 n^-1 | 0/0/-1 | 0/0/-1 | 0/0/0 |
| **`wo w2` (branch outputs)** | **L^-1 n^-1/2 / L^-1 n^-1 / n^-1** | **-1/-1/0** | **-1/-1/0** | 0/0/0 |
| `collapse.fn` | n^-1 / n^-1 / L^-1 n^-1 | 0/0/-1 | 0/0/0 | 0/0/0 |
| `collapse.alpha`, `.base` | 1 (0) / 1 / L^-1 n^-3/2 (n^-1) | 0/0/-1 | 0/0/0 | 0/0/0 |
| `norm.weight` (final), `head` | 1 / 1 / n^-1; n^-1 / n^-1 / 1 | 0/0/0 | 0/0/0 | 0/0/0 |

**Bounds and stated assumptions that matter for mHC** (`Derivation.stated`):
- `one-sided gradient coefficients`: ε of alpha_res / base_res is an upper bound.
- `stream consensus` (p21 Thm 8, unverified): the mixing's parameters reach the loss only through the defects of
  M's sums.
- `uniform init mixing` (p21 Lemma 4): with zero biases M = s·J at init, so the streams reach consensus after one block.
- `mixing independent of the writes`: mixings are treated as fixed, and writes as orthogonal across blocks.
- `bounded sinkhorn logits`, `finite Sinkhorn mixing with eps` (Sinkhorn ε has scale L^-1), `Sinkhorn leakage over depth`.
- `positive sinkhorn epsilon transfer`: the Sinkhorn ε ∝ L^-1. The shipped op's ε stays 1e-6 in every arm. Over
  L·ε ≤ 3.2e-5 the leak is below any measurable effect.
- `depth coherence policy`, `grown-map near identity`.

The arms, from the table:
- **Engine vs analogy (arm b).** μP + CompleteP α = 1 by role (`docs/papers/completep.md` §4.1, rows [200], [210-213],
  [234], [237]). The mHC gates are handled as DeepSeek does (`docs/papers/mhc.md` §3 / §4.5: α init 0.01 at every
  size, one AdamW lr and ε): init and lr unchanged, ε at base. **The two arms have identical init and lr exponents for
  every group, along depth and along width.** They differ only in ε: `fn` (L^-2 vs L^-1), and the gates (L^-2 / L^-1
  vs L^0).
  - For `fn` the analogy needs μP's fan-based classification: fan_out is fixed (24), so it is an output-type matrix,
    init and lr n^-1, as the engine has it. Reading `fn` as CompleteP "hidden" instead (init n^-1/2) is the only
    width-side ambiguity. It is scaled by α = 0.01 and is not tested.
- **μP (arm c)** differs from the engine on the branch outputs: init and lr carry L^0 instead of L^-1. Every arm
  coincides at L = 4, and all three coincide along width at L = 4.

**Where the ε difference can act.** These gradients were measured at init, L = 4 and 32:

| groups | gradient RMS |
|---|---|
| alpha_res, base_res | 4e-23 to 2e-20 (round-off) |
| alpha_pre, base_pre | 3e-12 to 4e-11 |
| fn | ≈ 5e-7 |
| alpha_post, base_post | ≈ 1e-4 |

The zero-bias copies make the read scale-invariant through its RMSNorm and the mixing column-constant, so these
gradients vanish. With base ε 1e-8:
- res gates are ε-frozen in every arm;
- pre gates are ε-dominated (engine ε at L = 32: ≈ 1e-11, ≈ the gradient; analogy: 6e-10);
- fn and the post gates are not.

So the only place where (a) and (b) can differ is the pre gates' effective step at large L. We record ε / √v per
parameter class in every run.

## Arms and predictions

All arms use the engine's init, groups and coefficients at (width, L). Each rescales init, lr and ε per parameter by
(L/4)^(e_arm − e_engine) (`train.py`).

| prediction | (a) engine | (b) analogy | (c) μP |
|---|---|---|---|
| base-lr optimum drift, L 4 → 32 | **0** | **0** (≡ engine up to pre-gate ε) | **negative**, ≥ ½ octave (wo / w2 a factor L too large; prior: pre-norm μP drifted −0.75 / −0.80 octave at L = 8 / 16, `attnres_depth/REPORT.md`) |
| base-lr optimum drift, width 64 → 256 (L = 4, arms coincide) | 0 | 0 | 0 |
| branch-output factor exponent (wo / w2 init and lr) | **−1** | **−1** | 0 |
| gate factor exponent (block alpha_* / base_* lr) | **0** | **0** | 0 |

The engine-vs-analogy gap in lr octaves is predicted to be **zero at every depth and width ratio**. The ε gap is
(L ratio)^1 to ^2. It has no lr effect while ε is far from √v on both sides.

## Measurement

Seeds 10, 11, 12; control 20, 21, 22. Grids are on integer octaves. A diverged run scores ln 256. `scan.py`.

- **M1, base-lr scans.**
  - L = 4 (shared): log2 lr −8 … −4. The pilot optimum is 2^-6.
  - Engine and μP at L = 8, 16, 32, and analogy at L = 32: 3 points centred on the L = 4 seed-mean optimum rounded
    (lr\*₄).
  - Analogy runs at L = 32 only. That is where its ε differs most from the engine's, 8× to 64×. Its other depths
    are predicted identical to the engine's and are not run (budget).
- **M2, width.** L = 4, width 128 and 256, 3 points centred on lr\*₄ (engine; the arms coincide).
- **M3, branch factor.** wo / w2 init and lr × 2^k over the engine, at base lr 2^round(lr\*₄).
  - L = 4: k −2 … 2. L = 8, 16, 32: 3 points centred on the L = 4 seed-mean optimum rounded.
  - The k = 0 runs are M1's runs at that lr (same seeds).
- **M4, gate factor.** The block gates' (alpha_pre/post/res, base_pre/post/res) lr × 2^g.
  - L = 4: g −2 … 2. L = 32: 3 points centred on the L = 4 optimum rounded.
- **M5, control.** M3 with δ = −1 (declared −2, deliberately wrong), fresh seeds.
  - L = 4: k −2 … 2. L = 16: 3 points centred on its own L = 4 optimum rounded. If the engine is right, its optimum
    sits 2 octaves off.
- Every grid grows by 2 points past an edge holding the seed-mean minimum (|k| ≤ 6, log2 lr ∈ [−14, 0]).

## Fits and pass criteria (`analyze.py`)

- Optimum per (size, seed): the vertex of a quadratic over the argmin ± 2 grid points. It is clamped and flagged if not
  convex or outside the window.
- **Drift (M1, M2).** b is the OLS slope of the per-(size, seed) optima on log2(size / base). D = b × (number of
  doublings) is the drift over the full range (3 for depth, 2 for width), with SE(D).
- **Regret.** At the largest size, the seed-mean curve's quadratic evaluated at lr\*₄ minus its minimum.
- An arm **passes** when |D| ≤ ½ octave **and** regret ≤ 0.01 nats. It is **underpowered** when SE(D) > ½. Otherwise
  it **fails**.
- **Exponents (M3, M4, M5).** e = e_declared + b, with the SE as in `branch_depth_exponent`. A prediction **passes**
  when |e − e_pred| ≤ 2 SE and SE ≤ ¼. With SE > ¼ it is **underpowered**; otherwise it **fails**. M4 has 2 depths
  (6 points, 4 df).
- **The test can fail.**
  - μP (arm c) is predicted to fail M1.
  - M5 must (i) measure an exponent agreeing with M3's within 2 combined SE, and (ii) fail its declared −2. Otherwise
    no exponent verdict is drawn ("cannot detect a wrong exponent").
- **Not-flat check** at L = 4 for M1, M3, M4 and M5: the vertex is convex and in the window, and both points 2 grid
  steps from the argmin are higher by more than 2 SE (paired over seeds). A flat cell's verdict is reported as "flat"
  (M4: "undetermined").
- **Demo question.** For each pair of arms, take the measured optimum gap in octaves and extrapolate it by the fitted
  slope to the depth / width ratio where it reaches 1 octave.

## If an engine prediction fails: its assumptions, measured directly (step 4)

Probes run on the engine arm at the base lr, at 0 / 10 / 25 / 50 / 100% of training, as seed means per L (`train.py`).

| assumption | probe | holds if |
|---|---|---|
| `uniform init mixing`, `stream consensus` | stream disagreement RMS(X − mean over streams) / RMS(X); RMS(M − J/n), M's diagonal | disagreement ≤ 0.05 at the end and its log-log slope in L within ±0.1; RMS(M − J/n) ≤ 0.05 |
| `bounded sinkhorn logits`, `finite Sinkhorn mixing with eps`, Sinkhorn defect | min M entry (×n); row-sum (backward) and column-sum defects | n·min M ≥ ½; row defect ≤ 1e-4 and not growing with L (slope ≤ 0.1) |
| gate statistics (`one-sided gradient coefficients`, `mixing independent of the writes`) | α values, mean and spread over streams of A and C; ε / √v per class | reported; the res gates frozen (ε / √v ≫ 1) as the bound implies |
| `depth coherence policy` (HORTH and the coherent sum) | pairwise cosine of the sublayers' branch outputs (source correlation); \|Σ ΔF\| / Σ \|ΔF\| over sublayers | \|cos\| ≤ 0.1 at step 0; the sum ratio's log-log slope in L within ±0.1 at the end |

A departure is attributed to an assumption whose probe fails and whose depth trend has the departure's sign, as in
`branch_depth_exponent`. A falling optimum means the branch's effect grows faster than counted: writes more coherent,
or consensus failing.

## Pilot and timing (ran before this file; not part of the measurement)

- Engine, L = 4, width 64, seed 0, 200 steps, log2 lr −9 … −4. Val: 2.5933, 2.4925, 2.4193, **2.4077**, 2.4140,
  2.4804. The surface is curved: it rises +0.07 at −4 and +0.085 at −8. The grid centre is 2^-6.
- Timing (4 concurrent, 400 steps): L = 4 166 s, L = 32 1263 s, width 128 287 s, width 256 604 s. 400 steps would
  cost ≈ 2× the 16-CPU-hour budget, so **200 steps**.
- The init gradient probe (above) also ran before this file.

## Budget

≈ 50k CPU-s (≈ 14 CPU-hours) before growth. Order: stage A (L = 4 lr), stage B (every lr cell, and the L = 4 factor
scans), stage C (factor scans at other depths), longest jobs first. Anything not run is reported.
