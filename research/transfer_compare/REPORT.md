# Is direct lr transfer engine-specific? SP vs μP vs engine across width and architecture (2026-11-18)

Validation only: nothing here feeds engine code. Base: `cl-absolute-lr` (`research/absolute_lr/`). There, at fixed
width 64, a uniform lr transferred dense → hybrid about as well as the engine's rules did. This experiment asks
whether that still holds once width also changes.

## Answer

**No, direct transfer is not engine-specific. It is μP-specific, and the engine is one of the μP-type
parameterizations.** Once width changes, plain SP fails: its optimum moves about −1 octave per width doubling (as TP5
predicts for Adam with a uniform lr), and at 4× width it pays +0.027 to +0.030 nats. Standard μP (the release
protocol's definition) transfers as well as the engine. Its optimum stays within 0.4 octave of the proxy's, its
regret is ≤ 0.0025 nats with every interval covering 0, and it holds out to 8× width. On this model the engine
derives the same Adam width exponents as μP (hidden and output lr ∝ n⁻¹, hidden init ∝ n^-½, output init ∝ n⁻¹).
So identical transfer is what the theory predicts, and it is what we see. The engine's transfer is as good as μP's
but no better: drift −0.2 to −0.5 octave, regret +0.003 to +0.008 nats (small, but non-zero at 3 seeds). Changing
architecture alone at fixed width hurts no arm much: SP +0.009 / +0.013, μP ≤ 0.002, engine ≤ 0.006 nats.

## Setup

- **Models.** absolute_lr's `llama.py` skeleton: depth 4, head_dim 16, vocab 64, T = 32. Variants: dense
  (attention ×4), GDN ×3 + attention, KDA ×3 + attention. Widths 64, 128, 256 for all; 512 for dense and GDN
  (μP and engine only).
- **Data and training.** absolute_lr's online synthetic language with known p*. Adam (0.9, 0.99), B = 16,
  1000 steps, 50 warmup steps then constant lr, no weight decay. Metric: held-out excess CE (CE − H*) on 512 fixed
  sequences. Seeds 0–2 set the init and the data order; the arms share seeds, so differences are paired by data
  order.
- **Arms** (`arms.py`):
  - **SP**: PyTorch default init, one lr everywhere, ε 1e-8.
  - **μP**: the release protocol's definition (`experiments/release/PROTOCOL.md`, TP5 Table 3 in base-width form),
    with base width 64. The code calls `release.arms.ordinary_init_std` and `ordinary_lr_scale` directly:
    - every ≥2-D weight is drawn N(0, 0.02);
    - hidden weights get init variance ÷ ñ, output weights ÷ ñ²;
    - hidden and output lr are ÷ ñ;
    - width classes come from `_width_scaled_shapes`' shape-comparison rule, applied to this builder.

    The release's AdamW, cosine schedule and clipping are **not** used: every arm shares the optimizer settings
    above, so only the parameterization differs.
  - **Engine**: `tensor_engine` traces each variant at width (64, 128) (dense also at depth (1, 2)). It derives Adam
    rules in the μP gauge (`MultiplierFree`, weak-force training scale), then applies the engine's own `init_`,
    `apply_multipliers` and `param_groups` (lr and ε rules) at the target width. This is the full engine
    parameterization, unlike absolute_lr's H2, which applied the lr rules on PyTorch init. No unresolved derivation
    items.
- **Protocol** (`driver.py`):
  - Each arm is tuned once, on dense at width 64. Its transferred base lr is the grid point with the best seed
    mean: SP 2⁻⁹, μP 2⁻⁹·⁵, engine 2⁻⁸.
  - Every target gets its own sweep in each arm: a half-octave grid in log₂ base lr, 3 seeds, starting at the
    transferred lr ± 1 octave and extended until the best seed mean is interior.
  - **Optimum**: a parabola in log₂ lr through the best grid point and its neighbours; the 68% interval is a
    bootstrap over seeds.
  - **Shift**: transferred − target optimum (positive means the transferred lr is too high).
  - **Drift**: target optimum − proxy optimum. This is the rule's own error, without the half-octave rounding of
    the transferred lr.
  - **Regret**: per seed, L(transferred) − L(target's best grid point by seed mean); reported as mean ± SE and
    [min, max]. A regret of 0 means the transferred lr was the target's best grid point.

## Results (`logs/analysis.md`, `logs/summary.json`, raw runs `logs/runs.jsonl`)

### Proxy (dense, width 64)

| arm | transferred log₂ lr | proxy optimum [68% boot] | excess CE at it |
|---|---|---|---|
| SP | −9.0 | −8.87 [−9.01, −8.50] | 0.2656 ± 0.0049 |
| μP | −9.5 | −9.46 [−9.54, −9.32] | 0.2866 ± 0.0018 |
| engine | −8.0 | −8.20 [−8.31, −8.10] | 0.2588 ± 0.0046 |

### Shift, drift and regret (octaves; excess CE in nats, mean ± SE over 3 paired seeds)

| effect | target | SP shift / drift / regret | μP shift / drift / regret | engine shift / drift / regret |
|---|---|---|---|---|
| width | dense 128 | +0.94 / −1.08 / **+0.0139 ± 0.0030** | +0.36 / −0.40 / +0.0020 ± 0.0013 | +0.43 / −0.23 / +0.0030 ± 0.0013 |
| width | dense 256 | +1.98 / −2.11 / **+0.0304 ± 0.0024** | +0.34 / −0.39 / +0.0012 ± 0.0011 | +0.45 / −0.25 / +0.0031 ± 0.0012 |
| width | dense 512 | not run | +0.21 / −0.26 / 0 (on grid best) | +0.49 / −0.29 / +0.0041 ± 0.0007 |
| arch | GDN 64 | −0.88 / +0.75 / +0.0092 ± 0.0053 | +0.30 / −0.34 / +0.0023 ± 0.0047 | −0.39 / +0.59 / +0.0059 ± 0.0064 |
| arch | KDA 64 | −0.58 / +0.45 / +0.0133 ± 0.0034 | +0.02 / −0.07 / 0 | +0.25 / −0.05 / 0 |
| both | GDN 128 | +0.60 / −0.73 / +0.0044 ± 0.0007 | −0.32 / +0.27 / +0.0018 ± 0.0072 | +0.57 / −0.38 / +0.0044 ± 0.0019 |
| both | KDA 128 | +0.61 / −0.75 / +0.0044 ± 0.0001 | −0.34 / +0.30 / +0.0015 ± 0.0034 | +0.48 / −0.28 / +0.0042 ± 0.0022 |
| both | GDN 256 | +1.63 / −1.76 / **+0.0270 ± 0.0011** | −0.32 / +0.27 / +0.0012 ± 0.0017 | +0.55 / −0.35 / +0.0069 ± 0.0016 |
| both | KDA 256 | +1.69 / −1.83 / **+0.0286 ± 0.0027** | +0.32 / −0.37 / +0.0025 ± 0.0029 | +0.73 / −0.54 / +0.0051 ± 0.0025 |
| both | GDN 512 | not run | −0.16 / +0.11 / 0 | +0.70 / −0.50 / +0.0078 ± 0.0004 |

Per-seed [min, max] ranges, the 68% intervals on the optima and the regret against the best arm are in
`logs/analysis.md`. For calibration, one grid step costs about 0.004–0.01 nats near an optimum, and the seed SE of
a single grid point is about 0.002–0.005.

### The two effects, separated

- **Width only (dense → dense).**
  - SP's optimum falls 1.08 octaves at 2× and 2.11 at 4×, about −1 octave per doubling.
  - μP's and the engine's optima move once, between 64 and 128 (μP −0.40, engine −0.23), and then stay flat out to
    512 (μP −0.39, −0.26; engine −0.25, −0.29). That is a finite-width offset at the proxy, not a drift per doubling.
- **Architecture only (dense 64 → hybrid 64).**
  - Every arm transfers within about one grid step.
  - SP's hybrid optimum sits 0.45–0.75 octave above dense's, which matches absolute_lr's +0.4 to +0.5.
  - μP's sits within 0.35 octave.
  - The engine's is −0.05 (KDA) and +0.59 (GDN). The GDN optimum is poorly resolved: its 68% interval is
    [−8.44, −7.51] on a flat curve.
- **Both (dense 64 → hybrid 128–512).**
  - The two effects add for SP. Architecture raises its optimum by about 0.5 octave and width lowers it by about
    1 per doubling, so at 2× they partly cancel (regret +0.004), and at 4× SP pays +0.027 / +0.029.
  - μP: |drift| ≤ 0.37 and regret ≤ 0.0025 at every target, every interval covering 0.
  - Engine: drift −0.28 to −0.54 and regret +0.004 to +0.008, small but excluding 0 at 256 and 512.

### Absolute loss (which arm is best at a target)

Only the base lr is tuned, never the init constants. The absolute gaps between arms therefore mix init-constant
quality into the comparison; they are not transfer effects.
- On dense, the engine has the best tuned loss at every width.
- μP's constant 0.02 init costs it +0.021 to +0.028 nats on dense, even at its own tuned optimum.
- On the hybrids, μP is best up to width 256; at GDN 512 the engine is best.
- SP sits +0.007 (proxy) to +0.036 nats (transferred to KDA 256) behind the best arm.

## Why the engine and μP agree here

The engine's derived width rules for Adam (`logs/` tables in absolute_lr; same derivation here) match TP5 Table 3
exponent for exponent:
- hidden: init ∝ n^-½, lr ∝ n⁻¹;
- output: init ∝ n⁻¹, lr ∝ n⁻¹;
- embeddings and gains: lr width-independent.

What differs between them is not a width exponent:
- the engine scales ε ∝ n⁻¹ (immaterial at ε = 1e-8 here);
- the engine applies an L⁻¹ factor on dense's residual-output lr and init (depth is fixed, so it acts as a constant);
- the base init constants differ: the engine's come from theory, μP's are the 0.02 convention.

μP's per-layer classification is shape-based. On these hybrids it puts KDA's f_down (width → head_dim) in the
output class and the delta mixers' 3-D convs in the fixed class; the engine derives the same exponents from the
graph. The direct-transfer property therefore comes from the μP width exponents. Any parameterization with them
(hand-derived μP or the engine) has it; SP lacks it. The engine's advantage over hand-written μP is elsewhere
(depth, batch and duration, ε, other optimizers, architectures with no published table). This experiment does not
test those axes.

## P132 corrections (not run)

The referee of P132 (`cl-verify-p132`, `pro_answers/verify/p132.md`) finds no principled correction to add as an
arm:
- **The token-frequency exposure correction is refuted on its testbed.** At the measured α̂ = 0.32 it lowers the
  embedding lr, which is neutral or harmful. The opposite factor helps the hybrids and hurts dense, so it is not a
  data-only factor.
- **A post-transient (finite-step) κ removes κ's seed scatter but not the regret**: 0.03–0.08 nats gained on the
  hybrids, still behind one shared lr.

So no fourth arm was added.

## Caveats

- **Three seeds.** The SEs are from 3 paired seeds, and the parabola optima use only 3 points around the best.
  Regret against the target's best grid point carries a winner's-curse bias, which makes small regrets look slightly
  larger. The "0" entries mean the transferred lr *was* the best grid point.
- **The engine's systematic −0.25 to −0.5 octave drift is resolved but small.** It mostly happens between widths 64
  and 128 and does not grow after that. A proxy at width 128 would likely remove it. It is a finding to explain
  (finite-width offset at a 4-head, 1-kv-head proxy), not to tune away.
- **Grid rounding of the transferred lr is part of the shift.** Engine +0.2, SP −0.13, μP −0.04. The drift column
  removes it.
- **Not run:**
  - SP at width 512 (its optimum would need a grid around 2⁻¹² and is already clearly drifting);
  - KDA at width 512;
  - depth, batch and duration axes;
  - the release protocol's AdamW, cosine schedule and weight-decay settings.
- **Synthetic online data, one tiny model family, 1000 steps.**

## Cost

489 runs. 24.0 CPU-hours timed, plus 15 untimed early width-64 runs (about 0.1 h), on 4 cores over about 6.5 h
of wall time. That is above the 20 CPU-hour budget: the width-512 runs took about 1.5–2× their solo timing while 4
processes shared the memory bandwidth. Per run at 1 thread, solo: dense 21 / 45 / 132 / 407 s and GDN
47 / 92 / 182 / 561 s at widths 64 / 128 / 256 / 512.

## Files

- `arms.py`: the three parameterizations.
- `sweep.py`: one training run (absolute_lr's protocol) and a CLI.
- `driver.py`: adaptive, resumable sweeps on a process pool. Run as
  `python driver.py [--widths 64,128,256] [--archs ...] [--arms ...]`; the 512 tier used
  `--widths 512 --archs dense,gdn --arms mup,engine`.
- `analyze.py`: writes `logs/analysis.md` and `logs/summary.json`.
- `logs/runs.jsonl`: one line per run, with its excess-CE curve.
- `logs/driver.log`: the scheduler's log.
