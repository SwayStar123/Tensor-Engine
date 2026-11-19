# mHC depth and width transfer: engine vs published rules by analogy vs μP, pre-registered

Pre-registered in `PREREGISTRATION.md` (commit `93b92a9`, pushed before any measurement run; only the recorded pilot and
timing runs ran earlier). Engine at `97822b9`, unchanged. `analyze.py` gained one fix after the runs started (`4a27483`:
skip incomplete cells; no fit or criterion changed). CPU only: 243 measurement runs, **23.0 CPU-hours** (over the ≈16
budgeted: the grids grew, notably the control and the L = 32 branch / lr cells), plus ≈1 for pilot and timing. No run
diverged. Reproduce: `scan.py OUT`, then `analyze.py OUT --raw`.

## Short answer

- **mHC is not an engine-beats-analogy case.** Under Adam the engine's init and lr rules for this mHC stack are exactly
  μP + CompleteP α = 1 by role with DeepSeek's gate handling (wo / w2 L^-1, gates and Sinkhorn-mixed parameters L^0,
  width μP). The two differ only in Adam ε. Measured at L = 32: optimum 2^-5.61 vs 2^-5.58 (0.03 octave), the same loss
  at every lr to ≤ 0.04 nats, ≤ 0.002 at the optimum. The gap is predicted to stay 0 in lr octaves at every depth and
  width ratio, and the data agree.
- **The shared rule fails along depth.** The base-lr optimum rises 0.22 ± 0.04 octave per doubling of L under the engine
  (D = +0.67 ± 0.13 over L 4 → 32, 5 SE from the predicted 0; regret 0.040 nats). The analogy gives +0.62 ± 0.16. μP
  drifts the other way: −0.15 ± 0.05 per doubling (D = −0.45 ± 0.16; regret 0.028).
  - Linear interpolation between the two puts the drift-free branch-output exponent near L^-0.4.
  - The direct branch-factor scan gives −0.09 ± 0.21 (val) / −0.10 ± 0.17 (test). By the pre-registered rules it
    carries no verdict: the L = 4 branch surface is flat, and the control is underpowered (below).
  - Both readings say wo / w2 should shrink much slower than L^-1. This is the pre-norm finding of
    `branch_depth_exponent` (−0.66), stronger here.
- **Width transfers** (all arms coincide along width): D = +0.08 ± 0.28 over 64 → 256, regret 0.0006. **Pass.**
- **Assumptions (step 4).** At init, consensus and HORTH hold. In training:
  - The mixing leaves the uniform matrix: RMS(M − J/n) 0.29 at every L.
  - It sharpens: n·min M falls to 0.03–0.12, with a depth trend. **`bounded sinkhorn logits` fails.**
  - The Sinkhorn backward defect grows to 5e-3, 5000× its ε.
  - The blocks' changes sum less coherently with depth (slope −0.15 ± 0.04): the `depth coherence policy`'s coherent
    sum fails, with the departure's sign but about a fifth of its size.
  - mHC's learned write gate C shrinks with depth (−0.09 to −0.15 per doubling), partly absorbing the branch factor.

  No single stated assumption accounts for the size of the departure.
- No engine bug found: every arm ran the derivation's own coefficients, and the disagreement is with the predicted
  scaling.

## Step 1: what the engine derives

`unresolved == []`: nothing refused, nothing unreached. Full table: `PREREGISTRATION.md`. In brief:

- **Branch outputs** wo, w2: init L^-1 n^-1/2, lr L^-1 n^-1, ε n^-1.
- **Other matrices** wq, wk, wv, w1, w3: μP, ε L^-1.
- **Mixing projection** `hc.fn`: init n^-1, lr n^-1, ε L^-2 n^-1 (fan_out fixed, so output-type).
- **Gates** alpha_pre/post/res: init 1 (the module's 0.01 constant kept), lr 1, ε L^-2 (pre) or L^-1 (post / res).
- **Static biases** base_*: zero init, lr 1, ε L^-2 / L^-1.
- **Bounds.**
  - `one-sided gradient coefficients` covers ε of alpha_res and base_res only. Under Adam no lr is a bound: the
    Sinkhorn-mixed parameters' lr does not read the gradient's size.
  - Stated: `stream consensus` and `uniform init mixing` (p21, unverified), `mixing independent of the writes`,
    `bounded sinkhorn logits`, `finite Sinkhorn mixing with eps`, `positive sinkhorn epsilon transfer` (Sinkhorn ε ∝
    L^-1; the shipped ε 1e-6 is unchanged, L·ε ≤ 3e-5), `Sinkhorn leakage over depth`, `depth coherence policy`.

ε in practice (seed max of ε / RMS √v at the end of training, per class):
- **res gates.** The first sublayer's are ≈1e8 at every L. Its inputs are exact copies of the embedding, so its mixing
  and read gradients are round-off. They stay frozen in every arm. All other sublayers' res gates learn (ratio ≤ 1e-3).
- **pre gates.** The attention sublayers' are ε-dominated at L = 4 (ratio 4.7). The engine's L^-2 ε frees them at
  depth (0.12 at L = 32). The analogy's base ε keeps them ε-dominated (5–8 at L = 32). This is the only behavioural
  difference between arms (a) and (b), and it costs nothing measurable.

## Step 3: results

### Base-lr drift (val selects; test alongside)

| arm | sizes | slope / doubling | SE | D (total) | SE(D) | seed-mean optima (log2 lr) | regret at largest (nats) | verdict (pre-reg.) |
|---|---|---|---|---|---|---|---|---|
| (a) engine, depth | 4, 8, 16, 32 | +0.224 | 0.042 | **+0.67** | 0.13 | −6.28, −6.08, −5.80, −5.61 | 0.040 | **fail** |
| (b) analogy, depth | 4, 32 | +0.207 | 0.052 | **+0.62** | 0.16 | −6.28, −5.58 | 0.041 | **fail** |
| (c) μP, depth | 4, 8, 16, 32 | −0.152 | 0.054 | **−0.45** | 0.16 | −6.28, −6.56, −6.32, −6.96 | 0.028 | **fail** (regret; \|D\| ≤ ½) |
| all arms, width (L = 4) | 64, 128, 256 | +0.041 | 0.142 | +0.08 | 0.28 | −6.28, −6.11, −6.18 | 0.0006 | **pass** |

The test fit agrees: +0.65 ± 0.12, +0.61 ± 0.15, −0.47 ± 0.15, +0.08 ± 0.28. The L = 4 lr surface is not flat
(+0.13 ± 0.04 and +0.25 ± 0.08 two octaves either side).

Loss at the transferred lr, and the regret metric:
- **At the grid point 2^-6.** L = 32 val is 2.1885 for engine and analogy against 2.2537 for μP; each arm's best is
  2.1586 / 2.1571 / 2.1908.
- **The pre-registered regret.** It evaluates the quadratic at 2^-6.28 and ranks μP's transfer slightly better (0.028
  vs 0.040). Which arm transfers better depends on the interpolation. Neither meets 0.01.

### Factor exponents along depth (base lr 2^-6)

| factor | declared | measured exponent (val) | SE | measured (test) | engine = analogy | μP | per-depth k* (seed mean) | pre-registered status |
|---|---|---|---|---|---|---|---|---|
| branch wo / w2 (init and lr) | −1 | **−0.09** | 0.21 | −0.10 ± 0.17 | −1 | 0 | +0 shifted: −1.34, −0.95, +0.44, +1.03 at L = 4, 8, 16, 32 | fails −1 by 4 SE, **but the L = 4 surface is flat** |
| block gates (lr) | 0 | +0.19 | 0.27 | +0.30 ± 0.21 | 0 | 0 | −1.50 (L = 4), 0.00 clamped (L = 32) | underpowered; L = 4 flat → **undetermined** |
| control (branch, declared −2) | −2 | −0.31 | 0.48 | −0.28 ± 0.38 | −1 | 0 | −1.40 (L = 4), +3.25 (L = 16) | **underpowered** |

Control requirements:
- **(i) Agrees with M3.** It does: −0.31 against −0.09, a difference of 0.22 against a combined SE of 0.52.
- **(ii) Its declared −2 fails.** The measurement is 3.5 SE off −2, but the SE is 0.48 > ¼, so it reads
  "underpowered", not "fail".

By the letter of the pre-registration, **no exponent verdict is drawn**. The fit did move the control's optimum by
+4.65 octaves where the planted offset is 2 plus the arm's own drift. Its L = 16 surface is a broad plateau (+1 … +4
within 0.011 nats), and that plateau is the reason for the SE. The base-lr drift verdicts (M1) do not depend on the
control: μP was predicted to fail M1 and did.

Not-flat checks at L = 4:
- **lr:** not flat.
- **branch:** flat. The argmin is −2 with vertex −1.34; the +0 side rises only +0.024 ± 0.033.
- **gate:** flat.
- **control:** not flat.

### Seed-mean val curves

```
lr     engine  L=4   -8:2.4683 -7:2.3695 -6:2.3380 -5:2.3922 -4:2.5927
lr     engine  L=8   -7:2.3479 -6:2.2862 -5:2.3718
lr     engine  L=16  -7:2.3058 -6:2.1922 -5:2.2399
lr     engine  L=32  -7:2.3166 -6:2.1885 -5:2.1586 -4:2.3918 -3:2.7498
lr     analogy L=32  -7:2.3166 -6:2.1885 -5:2.1571 -4:2.3761 -3:2.7117
lr     mup     L=8   -9:2.5616 -8:2.4342 -7:2.3256 -6:2.3287 -5:2.4334
lr     mup     L=16  -7:2.2557 -6:2.2158 -5:2.3920
lr     mup     L=32  -9:2.4501 -8:2.3101 -7:2.1908 -6:2.2537 -5:2.4525
lr     width 128 (L=4)  -7:2.3496 -6:2.3064 -5:2.3729
lr     width 256 (L=4)  -7:2.2903 -6:2.2529 -5:2.3318
branch L=4   -4:2.4030 -3:2.3572 -2:2.3140 -1:2.3219 +0:2.3380 +1:2.3499 +2:2.3793
branch L=8   -2:2.2904 -1:2.2673 +0:2.2862
branch L=16  -2:2.2435 -1:2.2181 +0:2.1922 +1:2.2054 +2:2.2151
branch L=32  -2:2.2436 -1:2.2049 +0:2.1885 +1:2.1662 +2:2.1533 +3:2.2707 +4:2.3071
gate   L=4   -2:2.3311 -1:2.3284 +0:2.3380 +1:2.3463 +2:2.3786
gate   L=32  -3:2.2115 -2:2.2053 -1:2.1962 +0:2.1885
control L=4  -4:2.4060 -3:2.3651 -2:2.3319 -1:2.3549 +0:2.3533 +1:2.3511 +2:2.3497
control L=16 -2:2.3787 -1:2.3029 +0:2.2415 +1:2.1954 +2:2.1928 +3:2.1936 +4:2.1833 +5:2.2148 +6:2.3683
```

On the analogy rows: the analogy's L = 32 cell equals the engine's at 2^-7 and 2^-6 to the 4th decimal. ε acts only
where the pre gates' gradients sit near it.

## Step 4: the stated assumptions, measured

The probes are seed means on the engine arm at base lr. Two settings are shown:
- k = 0 (pre-registered);
- each L's near-optimal branch factor k\*(L) ≈ −1, −1, 0, +1.

End of training, unless marked init or 25%; L = 4 / 8 / 16 / 32.

| assumption | probe | measured (k = 0) | measured (k\*(L)) | holds? |
|---|---|---|---|---|
| `uniform init mixing`, `stream consensus` | stream disagreement (init / end) | ≤ 1e-4 / 0.078, 0.063, 0.028, 0.020 (slope −0.72 ± 0.12) | 0.072 → 0.020 (−0.63) | **holds at init**; end ≤ 0.05 only for L ≥ 16; falls with L (outside ±0.1) |
| same | RMS(M − J/n) | 0.001 (init) → 0.29, 0.28, 0.30, 0.30 (slope +0.01) | 0.28–0.31 | **fails** (≤ 0.05): the mixing learns away from uniform at every L, no depth trend |
| `bounded sinkhorn logits` | n·min M | 0.99 (init) → 0.12, 0.10, 0.06, 0.06 (slope −0.38 ± 0.09) | 0.12 → 0.03 (−0.61) | **fails** (≥ ½): sharpening, more so with depth |
| Sinkhorn defect (`finite Sinkhorn mixing with eps`) | backward (row-sum) defect | 1e-6 (init) → 4.9e-3, 5.1e-3, 4.7e-3, 5.6e-3 (slope +0.05 ± 0.05) | 3.5e-3 → 5.7e-3 | **fails** (≤ 1e-4), not growing with L at the end (at 25%: +0.30 ± 0.03) |
| gate statistics | \|α_res\|; write gate C mean; C spread | 0.25–0.27 (from 0.01), flat in L; C 0.94, 0.90, 0.81, 0.79 (−0.09 ± 0.01); spread −0.42 | C 1.00, 0.90, 0.81, 0.73 (−0.15) | reported: the learned write gate shrinks the branch more with depth |
| `depth coherence policy`, HORTH | branch outputs' pairwise cosine at init | ≤ 0.003 | | **holds** |
| `depth coherence policy`, coherent sum | \|Σ ΔF\| / Σ \|ΔF\| over sublayers | 0.55, 0.45, 0.44, 0.39 (−0.15 ± 0.04) | −0.13 ± 0.03 | **fails** (outside ±0.1) |
| source correlation through training | branch outputs' pairwise cosine | peaks 0.16, 0.22, 0.28, 0.23 (10–25%); end 0.03 → 0.11 (+0.67 ± 0.25) | end +0.97 ± 0.34 | reported (rises with L) |

Attribution, by the pre-registered rule: a failing probe whose depth trend has the departure's sign. The departure is
an optimum that rises with L: the deep model wants more branch than L^-1 gives.

- **Coherent sum.** The blocks' changes add less coherently with depth, at −0.15 per doubling (the pair cosine rises,
  but over 2L sublayers the sum ratio falls). That is the right sign: each block moves the output less than counted.
  The size is ≈0.15 of the branch scan's +0.9 and of the global lr's +0.22 → it accounts for part of the lr drift and
  little of the branch-factor departure. In `branch_depth_exponent` on pre-norm, the same failure matched the whole
  departure.
- **Sharpening mixing (`bounded sinkhorn logits`).** The logit range grows with depth (n·min M falls as L^-0.4 to
  L^-0.6). The engine states that a growing range makes its Sinkhorn rules under-estimates. Whether sharper mixing
  makes the branch's effect smaller (the departure's sign) is not derived. Stream disagreement falls with L at the same
  time, so the streams do not act as more separate residual paths at depth. **Untested as a cause.** This is the
  largest new depth trend.
- **Learned write gate.** C falls with L. Since C multiplies the branch, the effective exponent including the gate is
  ≈ the measured k exponent − 0.1 to 0.15. This is mHC-specific: alpha_post / base_post at lr L^0 re-learn part of the
  branch scale. That is the likely reason the L = 4 branch surface is flat, and it softens any branch-factor rule.
- **Consensus.** It holds at init. In training, the mixing is no longer near J/n. `mixing independent of the writes`
  (which takes mixings as fixed) fails as stated, with no depth trend in RMS(M − J/n), so it does not explain a depth
  departure by itself.

Two parts of the pre-registration's step-1 reading are corrected:
- "the res gates are ε-frozen in every arm" holds only for the first sublayer;
- "the mixing stays near uniform" is false in training.

## The demo question

| pair | measured optimum gap at L = 32 (8× depth) | slope of the gap / doubling | ratio where the gap reaches 1 octave |
|---|---|---|---|
| engine vs analogy (depth) | 0.03 octave | ≈ 0 (identical lr / init rules; ε only) | **never** in lr: the rules coincide. In ε, 1 octave already at 2× depth (L^-1 groups), with no measurable lr or loss effect |
| engine vs analogy (width) | 0 (rules identical) | 0 | never |
| engine vs μP (depth) | 1.35 octaves | 0.38 ± 0.07 | ≈ 2^(1/0.38) ≈ 6× depth (L ≈ 25 from 4) |

The engine vs μP gap is real, but both are wrong, in opposite directions. The engine's error is the larger in drift
(+0.67 vs −0.45 octave).

**Verdict (pre-registered):**
- engine fails the depth test (drift and regret);
- analogy fails identically;
- μP fails (regret);
- width passes for all;
- no exponent verdict (control underpowered; L = 4 branch surface flat).

**mHC under Adam is not a demonstrable engine-beats-analogy case.** The engine and the analogy agree by derivation,
and the shared rule overshoots: the depth exponent should be ≈ −0.4, not −1. A case that could separate them would
need a regime where ε binds, or an optimizer whose lr reads the gradient scale (SGD: the Sinkhorn-mixed lrs become the
engine's stated bounds).

## Caveats

- One width (64) for depth, 200 steps (not 400), base lr tuned at L = 4 with k = 0. The k–lr surface is not scanned
  jointly. The analogy arm ran at L = 32 only.
- The k scans are flat at L = 4 and broad at depth (learned write gates absorb the branch scale). Exponent SEs are
  0.2–0.5.
- The regret metric's ranking of engine vs μP depends on interpolating to 2^-6.28. At the grid point 2^-6 the engine
  is 0.065 nats better than μP at L = 32.
- Static biases zero-init as in the repo's DeepSeek model, so the mixing starts at J/n, not identity. DeepSeek's mHC
  gives no bias init (`docs/papers/mhc.md` §3). An identity-like init could change both the consensus reading and the
  exponents.
- The study was not independently reviewed before push.

## Raw lines (`analyze.py OUT --raw`, every run)

```
analogy w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.3334 test=2.2577 train50=2.2647 668.2s complete
analogy w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.3180 test=2.2524 train50=2.2886 646.8s complete
analogy w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.2985 test=2.2248 train50=2.2578 643.0s complete
analogy w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.1621 test=2.0940 train50=2.1021 647.5s complete
analogy w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.2151 test=2.1481 train50=2.1781 660.3s complete
analogy w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.1883 test=2.1188 train50=2.1548 642.3s complete
analogy w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.1104 test=2.0465 train50=2.0558 656.3s complete
analogy w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.1923 test=2.1231 train50=2.1528 667.6s complete
analogy w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.1685 test=2.1054 train50=2.1381 652.6s complete
analogy w=64 L=32 lr=2^-4 b=+0(+0) g=+0 seed=10 val=2.1914 test=2.1389 train50=2.1548 667.5s complete
analogy w=64 L=32 lr=2^-4 b=+0(+0) g=+0 seed=11 val=2.5007 test=2.4115 train50=2.4671 698.1s complete
analogy w=64 L=32 lr=2^-4 b=+0(+0) g=+0 seed=12 val=2.4363 test=2.3490 train50=2.3963 684.5s complete
analogy w=64 L=32 lr=2^-3 b=+0(+0) g=+0 seed=10 val=2.7391 test=2.6410 train50=2.6677 968.2s complete
analogy w=64 L=32 lr=2^-3 b=+0(+0) g=+0 seed=11 val=2.7179 test=2.6341 train50=2.6907 877.3s complete
analogy w=64 L=32 lr=2^-3 b=+0(+0) g=+0 seed=12 val=2.6781 test=2.5820 train50=2.6273 756.1s complete
engine w=64 L=4 lr=2^-6 b=-4(-1) g=+0 seed=20 val=2.3999 test=2.3150 train50=2.3355 82.0s complete
engine w=64 L=4 lr=2^-6 b=-4(-1) g=+0 seed=21 val=2.4202 test=2.3546 train50=2.3936 83.0s complete
engine w=64 L=4 lr=2^-6 b=-4(-1) g=+0 seed=22 val=2.3979 test=2.3394 train50=2.3736 82.2s complete
engine w=64 L=4 lr=2^-6 b=-3(-1) g=+0 seed=20 val=2.3582 test=2.2771 train50=2.2969 82.5s complete
engine w=64 L=4 lr=2^-6 b=-3(-1) g=+0 seed=21 val=2.3702 test=2.3058 train50=2.3462 84.2s complete
engine w=64 L=4 lr=2^-6 b=-3(-1) g=+0 seed=22 val=2.3668 test=2.3111 train50=2.3408 81.8s complete
engine w=64 L=4 lr=2^-6 b=-2(-1) g=+0 seed=20 val=2.3343 test=2.2491 train50=2.2741 82.4s complete
engine w=64 L=4 lr=2^-6 b=-2(-1) g=+0 seed=21 val=2.3306 test=2.2746 train50=2.3129 83.1s complete
engine w=64 L=4 lr=2^-6 b=-2(-1) g=+0 seed=22 val=2.3308 test=2.2709 train50=2.3003 81.1s complete
engine w=64 L=4 lr=2^-6 b=-1(-1) g=+0 seed=20 val=2.3382 test=2.2458 train50=2.2759 82.8s complete
engine w=64 L=4 lr=2^-6 b=-1(-1) g=+0 seed=21 val=2.3809 test=2.3220 train50=2.3627 83.5s complete
engine w=64 L=4 lr=2^-6 b=-1(-1) g=+0 seed=22 val=2.3457 test=2.2746 train50=2.3034 80.8s complete
engine w=64 L=4 lr=2^-6 b=+0(-1) g=+0 seed=20 val=2.3389 test=2.2506 train50=2.2774 81.5s complete
engine w=64 L=4 lr=2^-6 b=+0(-1) g=+0 seed=21 val=2.3523 test=2.2922 train50=2.3345 82.9s complete
engine w=64 L=4 lr=2^-6 b=+0(-1) g=+0 seed=22 val=2.3687 test=2.2978 train50=2.3302 80.9s complete
engine w=64 L=4 lr=2^-6 b=+1(-1) g=+0 seed=20 val=2.2938 test=2.2236 train50=2.2441 81.0s complete
engine w=64 L=4 lr=2^-6 b=+1(-1) g=+0 seed=21 val=2.3633 test=2.2995 train50=2.3452 82.5s complete
engine w=64 L=4 lr=2^-6 b=+1(-1) g=+0 seed=22 val=2.3962 test=2.3180 train50=2.3553 81.6s complete
engine w=64 L=4 lr=2^-6 b=+2(-1) g=+0 seed=20 val=2.3231 test=2.2498 train50=2.2670 84.1s complete
engine w=64 L=4 lr=2^-6 b=+2(-1) g=+0 seed=21 val=2.3482 test=2.2888 train50=2.3349 82.9s complete
engine w=64 L=4 lr=2^-6 b=+2(-1) g=+0 seed=22 val=2.3779 test=2.3066 train50=2.3423 83.7s complete
engine w=64 L=4 lr=2^-8 b=+0(+0) g=+0 seed=10 val=2.4593 test=2.3817 train50=2.3958 81.8s complete
engine w=64 L=4 lr=2^-8 b=+0(+0) g=+0 seed=11 val=2.4797 test=2.4058 train50=2.4440 81.4s complete
engine w=64 L=4 lr=2^-8 b=+0(+0) g=+0 seed=12 val=2.4659 test=2.3854 train50=2.4227 83.2s complete
engine w=64 L=4 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.3205 test=2.2513 train50=2.2594 84.4s complete
engine w=64 L=4 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.3888 test=2.3241 train50=2.3533 82.7s complete
engine w=64 L=4 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.3993 test=2.3168 train50=2.3522 84.8s complete
engine w=64 L=4 lr=2^-6 b=-4(+0) g=+0 seed=10 val=2.4043 test=2.3283 train50=2.3370 81.0s complete
engine w=64 L=4 lr=2^-6 b=-4(+0) g=+0 seed=11 val=2.3723 test=2.3053 train50=2.3376 82.5s complete
engine w=64 L=4 lr=2^-6 b=-4(+0) g=+0 seed=12 val=2.4325 test=2.3561 train50=2.3817 83.2s complete
engine w=64 L=4 lr=2^-6 b=-3(+0) g=+0 seed=10 val=2.3466 test=2.2794 train50=2.2813 85.0s complete
engine w=64 L=4 lr=2^-6 b=-3(+0) g=+0 seed=11 val=2.3327 test=2.2676 train50=2.2979 82.4s complete
engine w=64 L=4 lr=2^-6 b=-3(+0) g=+0 seed=12 val=2.3921 test=2.3146 train50=2.3459 83.1s complete
engine w=64 L=4 lr=2^-6 b=-2(+0) g=+0 seed=10 val=2.2986 test=2.2399 train50=2.2409 81.0s complete
engine w=64 L=4 lr=2^-6 b=-2(+0) g=+0 seed=11 val=2.3149 test=2.2494 train50=2.2809 82.1s complete
engine w=64 L=4 lr=2^-6 b=-2(+0) g=+0 seed=12 val=2.3285 test=2.2555 train50=2.2892 80.8s complete
engine w=64 L=4 lr=2^-6 b=-1(+0) g=+0 seed=10 val=2.2678 test=2.2021 train50=2.2109 81.6s complete
engine w=64 L=4 lr=2^-6 b=-1(+0) g=+0 seed=11 val=2.3521 test=2.2793 train50=2.3127 80.0s complete
engine w=64 L=4 lr=2^-6 b=-1(+0) g=+0 seed=12 val=2.3459 test=2.2800 train50=2.3112 82.2s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=-2 seed=10 val=2.2755 test=2.1996 train50=2.2124 83.2s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=-2 seed=11 val=2.3861 test=2.3082 train50=2.3470 81.7s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=-2 seed=12 val=2.3318 test=2.2659 train50=2.3027 80.9s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=-1 seed=10 val=2.2648 test=2.1928 train50=2.2057 81.6s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=-1 seed=11 val=2.3682 test=2.2914 train50=2.3323 81.8s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=-1 seed=12 val=2.3522 test=2.2744 train50=2.3119 80.9s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.2591 test=2.1890 train50=2.2034 81.9s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.3851 test=2.2926 train50=2.3333 83.4s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.3699 test=2.2929 train50=2.3291 81.2s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+1 seed=10 val=2.2891 test=2.2162 train50=2.2297 81.1s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+1 seed=11 val=2.3713 test=2.2849 train50=2.3213 81.8s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+1 seed=12 val=2.3785 test=2.2987 train50=2.3376 83.4s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+2 seed=10 val=2.3141 test=2.2379 train50=2.2537 80.6s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+2 seed=11 val=2.3904 test=2.3054 train50=2.3390 81.3s complete
engine w=64 L=4 lr=2^-6 b=+0(+0) g=+2 seed=12 val=2.4313 test=2.3577 train50=2.3922 82.3s complete
engine w=64 L=4 lr=2^-6 b=+1(+0) g=+0 seed=10 val=2.3550 test=2.2758 train50=2.2880 81.8s complete
engine w=64 L=4 lr=2^-6 b=+1(+0) g=+0 seed=11 val=2.3448 test=2.2659 train50=2.3025 81.2s complete
engine w=64 L=4 lr=2^-6 b=+1(+0) g=+0 seed=12 val=2.3498 test=2.2875 train50=2.3228 80.5s complete
engine w=64 L=4 lr=2^-6 b=+2(+0) g=+0 seed=10 val=2.4383 test=2.3625 train50=2.3690 81.7s complete
engine w=64 L=4 lr=2^-6 b=+2(+0) g=+0 seed=11 val=2.3463 test=2.2757 train50=2.3112 84.0s complete
engine w=64 L=4 lr=2^-6 b=+2(+0) g=+0 seed=12 val=2.3532 test=2.2735 train50=2.3118 82.2s complete
engine w=64 L=4 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.3696 test=2.2849 train50=2.2980 81.2s complete
engine w=64 L=4 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.4209 test=2.3464 train50=2.3838 81.8s complete
engine w=64 L=4 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.3861 test=2.2987 train50=2.3366 83.6s complete
engine w=64 L=4 lr=2^-4 b=+0(+0) g=+0 seed=10 val=2.6573 test=2.5728 train50=2.5871 85.0s complete
engine w=64 L=4 lr=2^-4 b=+0(+0) g=+0 seed=11 val=2.6304 test=2.5456 train50=2.5962 87.8s complete
engine w=64 L=4 lr=2^-4 b=+0(+0) g=+0 seed=12 val=2.4904 test=2.4038 train50=2.4348 84.9s complete
engine w=64 L=8 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.3151 test=2.2449 train50=2.2559 159.4s complete
engine w=64 L=8 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.3521 test=2.2855 train50=2.3192 156.8s complete
engine w=64 L=8 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.3764 test=2.2987 train50=2.3334 159.6s complete
engine w=64 L=8 lr=2^-6 b=-2(+0) g=+0 seed=10 val=2.2911 test=2.2256 train50=2.2302 168.3s complete
engine w=64 L=8 lr=2^-6 b=-2(+0) g=+0 seed=11 val=2.2724 test=2.2175 train50=2.2430 170.4s complete
engine w=64 L=8 lr=2^-6 b=-2(+0) g=+0 seed=12 val=2.3078 test=2.2325 train50=2.2704 170.3s complete
engine w=64 L=8 lr=2^-6 b=-1(+0) g=+0 seed=10 val=2.2738 test=2.1990 train50=2.2083 168.7s complete
engine w=64 L=8 lr=2^-6 b=-1(+0) g=+0 seed=11 val=2.2762 test=2.2180 train50=2.2477 168.7s complete
engine w=64 L=8 lr=2^-6 b=-1(+0) g=+0 seed=12 val=2.2518 test=2.1912 train50=2.2277 171.0s complete
engine w=64 L=8 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.2214 test=2.1658 train50=2.1751 162.8s complete
engine w=64 L=8 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.3114 test=2.2343 train50=2.2717 159.4s complete
engine w=64 L=8 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.3257 test=2.2505 train50=2.2900 159.0s complete
engine w=64 L=8 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.3308 test=2.2483 train50=2.2612 157.5s complete
engine w=64 L=8 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.3539 test=2.2752 train50=2.3137 159.6s complete
engine w=64 L=8 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.4306 test=2.3532 train50=2.3911 161.8s complete
engine w=64 L=16 lr=2^-6 b=-2(-1) g=+0 seed=20 val=2.3851 test=2.3029 train50=2.3249 346.0s complete
engine w=64 L=16 lr=2^-6 b=-2(-1) g=+0 seed=21 val=2.3891 test=2.3222 train50=2.3616 328.2s complete
engine w=64 L=16 lr=2^-6 b=-2(-1) g=+0 seed=22 val=2.3621 test=2.2949 train50=2.3285 348.8s complete
engine w=64 L=16 lr=2^-6 b=-1(-1) g=+0 seed=20 val=2.3161 test=2.2344 train50=2.2554 337.0s complete
engine w=64 L=16 lr=2^-6 b=-1(-1) g=+0 seed=21 val=2.3080 test=2.2477 train50=2.2860 335.7s complete
engine w=64 L=16 lr=2^-6 b=-1(-1) g=+0 seed=22 val=2.2847 test=2.2200 train50=2.2535 335.2s complete
engine w=64 L=16 lr=2^-6 b=+0(-1) g=+0 seed=20 val=2.2586 test=2.1795 train50=2.1995 331.3s complete
engine w=64 L=16 lr=2^-6 b=+0(-1) g=+0 seed=21 val=2.2455 test=2.1884 train50=2.2272 330.0s complete
engine w=64 L=16 lr=2^-6 b=+0(-1) g=+0 seed=22 val=2.2202 test=2.1595 train50=2.1942 331.5s complete
engine w=64 L=16 lr=2^-6 b=+1(-1) g=+0 seed=20 val=2.2049 test=2.1302 train50=2.1542 334.0s complete
engine w=64 L=16 lr=2^-6 b=+1(-1) g=+0 seed=21 val=2.1912 test=2.1411 train50=2.1790 329.5s complete
engine w=64 L=16 lr=2^-6 b=+1(-1) g=+0 seed=22 val=2.1901 test=2.1311 train50=2.1680 333.4s complete
engine w=64 L=16 lr=2^-6 b=+2(-1) g=+0 seed=20 val=2.1905 test=2.1045 train50=2.1376 330.2s complete
engine w=64 L=16 lr=2^-6 b=+2(-1) g=+0 seed=21 val=2.1926 test=2.1318 train50=2.1745 331.4s complete
engine w=64 L=16 lr=2^-6 b=+2(-1) g=+0 seed=22 val=2.1955 test=2.1314 train50=2.1673 332.6s complete
engine w=64 L=16 lr=2^-6 b=+3(-1) g=+0 seed=20 val=2.2186 test=2.1559 train50=2.1809 344.7s complete
engine w=64 L=16 lr=2^-6 b=+3(-1) g=+0 seed=21 val=2.1783 test=2.1232 train50=2.1665 336.1s complete
engine w=64 L=16 lr=2^-6 b=+3(-1) g=+0 seed=22 val=2.1838 test=2.1189 train50=2.1623 346.7s complete
engine w=64 L=16 lr=2^-6 b=+4(-1) g=+0 seed=20 val=2.2137 test=2.1408 train50=2.1693 348.7s complete
engine w=64 L=16 lr=2^-6 b=+4(-1) g=+0 seed=21 val=2.1471 test=2.0976 train50=2.1368 340.8s complete
engine w=64 L=16 lr=2^-6 b=+4(-1) g=+0 seed=22 val=2.1892 test=2.1251 train50=2.1677 331.5s complete
engine w=64 L=16 lr=2^-6 b=+5(-1) g=+0 seed=20 val=2.2048 test=2.1302 train50=2.1569 374.6s complete
engine w=64 L=16 lr=2^-6 b=+5(-1) g=+0 seed=21 val=2.1993 test=2.1488 train50=2.1901 379.7s complete
engine w=64 L=16 lr=2^-6 b=+5(-1) g=+0 seed=22 val=2.2403 test=2.1778 train50=2.2218 357.5s complete
engine w=64 L=16 lr=2^-6 b=+6(-1) g=+0 seed=20 val=2.4049 test=2.3227 train50=2.3527 361.5s complete
engine w=64 L=16 lr=2^-6 b=+6(-1) g=+0 seed=21 val=2.2747 test=2.2167 train50=2.2628 360.9s complete
engine w=64 L=16 lr=2^-6 b=+6(-1) g=+0 seed=22 val=2.4253 test=2.3410 train50=2.3791 362.4s complete
engine w=64 L=16 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.3044 test=2.2275 train50=2.2409 370.2s complete
engine w=64 L=16 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.3107 test=2.2446 train50=2.2779 323.2s complete
engine w=64 L=16 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.3024 test=2.2295 train50=2.2664 325.4s complete
engine w=64 L=16 lr=2^-6 b=-2(+0) g=+0 seed=10 val=2.2551 test=2.1816 train50=2.1884 330.7s complete
engine w=64 L=16 lr=2^-6 b=-2(+0) g=+0 seed=11 val=2.2542 test=2.1963 train50=2.2217 329.5s complete
engine w=64 L=16 lr=2^-6 b=-2(+0) g=+0 seed=12 val=2.2211 test=2.1632 train50=2.1944 337.4s complete
engine w=64 L=16 lr=2^-6 b=-1(+0) g=+0 seed=10 val=2.2205 test=2.1463 train50=2.1546 347.1s complete
engine w=64 L=16 lr=2^-6 b=-1(+0) g=+0 seed=11 val=2.2168 test=2.1553 train50=2.1863 346.2s complete
engine w=64 L=16 lr=2^-6 b=-1(+0) g=+0 seed=12 val=2.2169 test=2.1601 train50=2.1873 337.8s complete
engine w=64 L=16 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.2111 test=2.1479 train50=2.1557 330.6s complete
engine w=64 L=16 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.1646 test=2.0967 train50=2.1305 323.7s complete
engine w=64 L=16 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.2008 test=2.1346 train50=2.1684 322.8s complete
engine w=64 L=16 lr=2^-6 b=+1(+0) g=+0 seed=10 val=2.2136 test=2.1515 train50=2.1630 339.1s complete
engine w=64 L=16 lr=2^-6 b=+1(+0) g=+0 seed=11 val=2.1500 test=2.0821 train50=2.1168 342.8s complete
engine w=64 L=16 lr=2^-6 b=+1(+0) g=+0 seed=12 val=2.2527 test=2.1804 train50=2.2185 333.5s complete
engine w=64 L=16 lr=2^-6 b=+2(+0) g=+0 seed=10 val=2.2348 test=2.1619 train50=2.1704 340.3s complete
engine w=64 L=16 lr=2^-6 b=+2(+0) g=+0 seed=11 val=2.1831 test=2.1215 train50=2.1575 338.0s complete
engine w=64 L=16 lr=2^-6 b=+2(+0) g=+0 seed=12 val=2.2274 test=2.1568 train50=2.1859 333.8s complete
engine w=64 L=16 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.2220 test=2.1528 train50=2.1619 339.6s complete
engine w=64 L=16 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.1843 test=2.1324 train50=2.1671 329.0s complete
engine w=64 L=16 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.3135 test=2.2268 train50=2.2688 328.3s complete
engine w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.3334 test=2.2576 train50=2.2646 668.1s complete
engine w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.3179 test=2.2522 train50=2.2884 662.7s complete
engine w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.2985 test=2.2248 train50=2.2578 656.4s complete
engine w=64 L=32 lr=2^-6 b=-2(+0) g=+0 seed=10 val=2.2602 test=2.1894 train50=2.1962 669.8s complete
engine w=64 L=32 lr=2^-6 b=-2(+0) g=+0 seed=11 val=2.2442 test=2.1800 train50=2.2101 671.3s complete
engine w=64 L=32 lr=2^-6 b=-2(+0) g=+0 seed=12 val=2.2266 test=2.1672 train50=2.1970 676.7s complete
engine w=64 L=32 lr=2^-6 b=-1(+0) g=+0 seed=10 val=2.2059 test=2.1361 train50=2.1448 674.4s complete
engine w=64 L=32 lr=2^-6 b=-1(+0) g=+0 seed=11 val=2.2094 test=2.1518 train50=2.1782 673.3s complete
engine w=64 L=32 lr=2^-6 b=-1(+0) g=+0 seed=12 val=2.1995 test=2.1356 train50=2.1695 651.2s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-3 seed=10 val=2.1796 test=2.1139 train50=2.1229 663.8s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-3 seed=11 val=2.2455 test=2.1843 train50=2.2169 653.6s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-3 seed=12 val=2.2094 test=2.1435 train50=2.1812 677.4s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-2 seed=10 val=2.1740 test=2.1050 train50=2.1151 662.0s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-2 seed=11 val=2.2345 test=2.1705 train50=2.2008 651.8s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-2 seed=12 val=2.2073 test=2.1378 train50=2.1761 678.0s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-1 seed=10 val=2.1696 test=2.0975 train50=2.1089 646.8s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-1 seed=11 val=2.2270 test=2.1649 train50=2.1928 671.7s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=-1 seed=12 val=2.1920 test=2.1298 train50=2.1648 659.8s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.1623 test=2.0941 train50=2.1023 669.5s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.2151 test=2.1484 train50=2.1782 660.7s complete
engine w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.1880 test=2.1184 train50=2.1545 661.7s complete
engine w=64 L=32 lr=2^-6 b=+1(+0) g=+0 seed=10 val=2.1532 test=2.0903 train50=2.1010 657.8s complete
engine w=64 L=32 lr=2^-6 b=+1(+0) g=+0 seed=11 val=2.1814 test=2.1149 train50=2.1430 671.5s complete
engine w=64 L=32 lr=2^-6 b=+1(+0) g=+0 seed=12 val=2.1641 test=2.1005 train50=2.1401 654.3s complete
engine w=64 L=32 lr=2^-6 b=+2(+0) g=+0 seed=10 val=2.1945 test=2.1269 train50=2.1377 674.4s complete
engine w=64 L=32 lr=2^-6 b=+2(+0) g=+0 seed=11 val=2.1408 test=2.0766 train50=2.1059 656.5s complete
engine w=64 L=32 lr=2^-6 b=+2(+0) g=+0 seed=12 val=2.1246 test=2.0649 train50=2.1019 656.9s complete
engine w=64 L=32 lr=2^-6 b=+3(+0) g=+0 seed=10 val=2.4282 test=2.3424 train50=2.3552 697.0s complete
engine w=64 L=32 lr=2^-6 b=+3(+0) g=+0 seed=11 val=2.2160 test=2.1335 train50=2.1689 674.2s complete
engine w=64 L=32 lr=2^-6 b=+3(+0) g=+0 seed=12 val=2.1678 test=2.0937 train50=2.1288 673.6s complete
engine w=64 L=32 lr=2^-6 b=+4(+0) g=+0 seed=10 val=2.4311 test=2.3460 train50=2.3642 674.3s complete
engine w=64 L=32 lr=2^-6 b=+4(+0) g=+0 seed=11 val=2.2800 test=2.2077 train50=2.2462 699.4s complete
engine w=64 L=32 lr=2^-6 b=+4(+0) g=+0 seed=12 val=2.2102 test=2.1383 train50=2.1758 675.2s complete
engine w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.1099 test=2.0471 train50=2.0555 646.8s complete
engine w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.1912 test=2.1204 train50=2.1501 664.5s complete
engine w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.1746 test=2.1104 train50=2.1408 654.5s complete
engine w=64 L=32 lr=2^-4 b=+0(+0) g=+0 seed=10 val=2.2734 test=2.2069 train50=2.2184 677.6s complete
engine w=64 L=32 lr=2^-4 b=+0(+0) g=+0 seed=11 val=2.4927 test=2.4056 train50=2.4520 683.0s complete
engine w=64 L=32 lr=2^-4 b=+0(+0) g=+0 seed=12 val=2.4092 test=2.3228 train50=2.3638 679.9s complete
engine w=64 L=32 lr=2^-3 b=+0(+0) g=+0 seed=10 val=2.6473 test=2.5578 train50=2.5840 958.6s complete
engine w=64 L=32 lr=2^-3 b=+0(+0) g=+0 seed=11 val=2.9897 test=2.9158 train50=2.9783 867.9s complete
engine w=64 L=32 lr=2^-3 b=+0(+0) g=+0 seed=12 val=2.6125 test=2.5176 train50=2.5656 832.0s complete
engine w=128 L=4 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.3581 test=2.2866 train50=2.2907 148.2s complete
engine w=128 L=4 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.3374 test=2.2745 train50=2.3070 152.6s complete
engine w=128 L=4 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.3534 test=2.2862 train50=2.3189 150.0s complete
engine w=128 L=4 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.2706 test=2.1979 train50=2.2047 187.7s complete
engine w=128 L=4 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.2827 test=2.2115 train50=2.2429 149.3s complete
engine w=128 L=4 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.3658 test=2.2922 train50=2.3219 152.2s complete
engine w=128 L=4 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.4281 test=2.3526 train50=2.3615 149.7s complete
engine w=128 L=4 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.3129 test=2.2504 train50=2.2855 151.0s complete
engine w=128 L=4 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.3776 test=2.3015 train50=2.3326 182.0s complete
engine w=256 L=4 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.2600 test=2.2003 train50=2.2092 323.1s complete
engine w=256 L=4 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.3134 test=2.2512 train50=2.2815 317.5s complete
engine w=256 L=4 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.2976 test=2.2280 train50=2.2603 315.6s complete
engine w=256 L=4 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.2120 test=2.1389 train50=2.1489 321.9s complete
engine w=256 L=4 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.2910 test=2.2256 train50=2.2556 316.4s complete
engine w=256 L=4 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.2555 test=2.1854 train50=2.2167 313.4s complete
engine w=256 L=4 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.2565 test=2.1932 train50=2.2085 322.3s complete
engine w=256 L=4 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.3918 test=2.3244 train50=2.3599 324.2s complete
engine w=256 L=4 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.3471 test=2.2635 train50=2.2957 319.6s complete
mup w=64 L=8 lr=2^-9 b=+0(+0) g=+0 seed=10 val=2.5628 test=2.4831 train50=2.4957 159.1s complete
mup w=64 L=8 lr=2^-9 b=+0(+0) g=+0 seed=11 val=2.5451 test=2.4687 train50=2.5126 162.1s complete
mup w=64 L=8 lr=2^-9 b=+0(+0) g=+0 seed=12 val=2.5770 test=2.4892 train50=2.5227 160.6s complete
mup w=64 L=8 lr=2^-8 b=+0(+0) g=+0 seed=10 val=2.4260 test=2.3452 train50=2.3602 158.4s complete
mup w=64 L=8 lr=2^-8 b=+0(+0) g=+0 seed=11 val=2.4312 test=2.3602 train50=2.4020 161.7s complete
mup w=64 L=8 lr=2^-8 b=+0(+0) g=+0 seed=12 val=2.4454 test=2.3642 train50=2.3980 160.3s complete
mup w=64 L=8 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.3138 test=2.2381 train50=2.2489 160.0s complete
mup w=64 L=8 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.3156 test=2.2487 train50=2.2854 157.4s complete
mup w=64 L=8 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.3474 test=2.2731 train50=2.3087 158.8s complete
mup w=64 L=8 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.3013 test=2.2324 train50=2.2436 164.7s complete
mup w=64 L=8 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.3029 test=2.2183 train50=2.2557 158.7s complete
mup w=64 L=8 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.3820 test=2.2970 train50=2.3352 158.6s complete
mup w=64 L=8 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.3643 test=2.2810 train50=2.2956 159.5s complete
mup w=64 L=8 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.4376 test=2.3582 train50=2.3996 158.6s complete
mup w=64 L=8 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.4982 test=2.4086 train50=2.4479 160.2s complete
mup w=64 L=16 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.2498 test=2.1776 train50=2.1935 325.0s complete
mup w=64 L=16 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.2168 test=2.1463 train50=2.1800 360.1s complete
mup w=64 L=16 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.3005 test=2.2212 train50=2.2574 324.6s complete
mup w=64 L=16 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.2319 test=2.1597 train50=2.1677 329.0s complete
mup w=64 L=16 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.1881 test=2.1237 train50=2.1604 324.3s complete
mup w=64 L=16 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.2275 test=2.1568 train50=2.1858 336.4s complete
mup w=64 L=16 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.4013 test=2.3207 train50=2.3373 329.5s complete
mup w=64 L=16 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.3178 test=2.2405 train50=2.2791 325.3s complete
mup w=64 L=16 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.4568 test=2.3680 train50=2.4113 330.9s complete
mup w=64 L=32 lr=2^-9 b=+0(+0) g=+0 seed=10 val=2.4717 test=2.3961 train50=2.4070 649.7s complete
mup w=64 L=32 lr=2^-9 b=+0(+0) g=+0 seed=11 val=2.4515 test=2.3799 train50=2.4209 644.9s complete
mup w=64 L=32 lr=2^-9 b=+0(+0) g=+0 seed=12 val=2.4271 test=2.3613 train50=2.3919 659.2s complete
mup w=64 L=32 lr=2^-8 b=+0(+0) g=+0 seed=10 val=2.3213 test=2.2477 train50=2.2571 651.2s complete
mup w=64 L=32 lr=2^-8 b=+0(+0) g=+0 seed=11 val=2.3141 test=2.2460 train50=2.2827 656.6s complete
mup w=64 L=32 lr=2^-8 b=+0(+0) g=+0 seed=12 val=2.2949 test=2.2248 train50=2.2582 637.4s complete
mup w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=10 val=2.1932 test=2.1269 train50=2.1379 658.4s complete
mup w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=11 val=2.1749 test=2.1149 train50=2.1469 657.4s complete
mup w=64 L=32 lr=2^-7 b=+0(+0) g=+0 seed=12 val=2.2043 test=2.1286 train50=2.1701 668.2s complete
mup w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=10 val=2.4155 test=2.3330 train50=2.3475 656.2s complete
mup w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=11 val=2.1700 test=2.1009 train50=2.1343 666.8s complete
mup w=64 L=32 lr=2^-6 b=+0(+0) g=+0 seed=12 val=2.1755 test=2.1033 train50=2.1373 663.0s complete
mup w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=10 val=2.4061 test=2.3254 train50=2.3400 647.0s complete
mup w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=11 val=2.4413 test=2.3463 train50=2.4009 668.6s complete
mup w=64 L=32 lr=2^-5 b=+0(+0) g=+0 seed=12 val=2.5101 test=2.4146 train50=2.4552 645.2s complete
```
