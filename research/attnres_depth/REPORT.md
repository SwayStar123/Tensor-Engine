# Block AttnRes depth transfer: engine (no depth factor) vs CompleteP α = 1 by analogy

Pre-registered in `PREREGISTRATION.md` (commit `b22f35e`, before any sweep run). Engine at the base of this branch
(`cl-engine-vs-mup-diff`), unchanged. CPU only: 237 runs, 10.1 CPU-hours of training, plus ≈0.3 for the pilot and the ε
check. Reproduce: `sweep.py OUT`, `branch_scan.py OUT` (post-hoc), `analyze.py OUT`, `eps_check.py`.

## Short answer

- **Pre-registered verdict: inconclusive (both pass).** On the Block AttnRes model the optimum base lr transfers from L = 4
  to 8 and 16 under **both** the engine's rule (drift +0.25, +0.21 octaves) and CompleteP α = 1 applied by analogy (+0.18,
  +0.09). The test can fail: on the pre-norm control, plain μP clearly misses (−0.75 ± 0.08, −0.80 ± 0.10), and engine =
  CompleteP passes (−0.30, −0.01).
- At every lr, CompleteP's AttnRes loss is worse: best val 2.034 vs 1.954 at L = 8 and 1.950 vs 1.846 at L = 16. This
  is not an optimum drift: the ×¼ on wo / w2 barely moves the global optimum. Part of the deficit is a base-constant
  artefact. At L = 4 the engine's own branch-output constant already sits ≥1 octave below a flat optimum, and CompleteP
  pushes it 2 octaves further down.
- **Post-hoc** (not pre-registered), a direct scan of the wo / w2 init and lr factor 2^k over the engine shows:
  - **AttnRes:** the optimal factor falls with depth. It is flat for k ≥ +1 at L = 4 and +0.33 ± 0.13 at L = 16.
    That is a drop of at least ≈0.7 octaves over 2 octaves of depth. It does not support the engine's
    "no depth factor" as exact. The size of the drop cannot be resolved between the engine's 0 and CompleteP's −1,
    because the L = 4 plateau leaves the L = 4 optimum undetermined.
  - **Pre-norm:** the same scan says the engine's (= CompleteP's) L^-1 overshoots. The data prefer +0.56 ± 0.20 over
    it, i.e. ≈L^-0.44, even though the global lr transferred.
- **Not a demonstrable engine-vs-CompleteP difference at this size.** The pre-registered transfer test cannot separate
  them. The loss gap depends on an untuned base constant. The group-level scan does not favour the engine's exponent.
- No engine bug found.

## Setup (as pre-registered)

`models.py`: width 64, head dim 16, byte vocab. **attnres** = Kimi K3's Block AttnRes wiring (`experiments/models/kimi.py`:
zero-init pseudo-queries per sublayer and a final `q_out`, the shipped `depth_stack` / `depth_read` / `depth_push`), one
layer per block. The layer is QK-norm rotary attention plus a dense SwiGLU MLP; Kimi's KDA / MLA / LatentMoE were too
slow on CPU (0.5 s/step at L = 4). **prenorm** = the same layers on a plain pre-norm stream. Data: byte-level CPython
standard library (`python_source`, file-level train / val / test). Adam (0.9, 0.99), ε 1e-8, no decay, batch 32 × 64,
400 steps, 5% warmup + cosine. Val selects; test is shown alongside.

Every arm is the engine's trace → `derive_for(ADAM)` (`unresolved == []`) → `parameterize(MultiplierFree)` →
`init_` / `param_groups`. Each arm then rescales per parameter by (L/4)^(e_arm − e_engine), so all arms coincide at L = 4.
Depth exponents (init / lr / ε):

| group | engine attnres | engine prenorm | CompleteP α=1 (`completep.md` §4.1, folded) | μP |
|---|---|---|---|---|
| wo, w2 | 0 / 0 / −1 | −1 / −1 / 0 | −1 / −1 / 0 | 0 |
| other in-block (wq wk wv w1 w3, norms, pseudo-queries) | 0 / 0 / −1 | 0 / 0 / −1 | 0 / 0 / −1 | 0 |
| embedding ε | −1 | 0 | 0 | 0 |
| head, final norm, `q_out` | 0 | 0 | 0 | 0 |

- **prenorm:** engine ≡ CompleteP on every exponent (one run set).
- **attnres:** engine ≡ μP on init and lr; they differ in ε only. ε is inert: at L = 16, ε / RMS √v ≤ 8.6e-6 over all
  179 groups (`eps_check.py attnres engine 16 -8`). So the attnres μP arm is the engine arm; its own L = 16 cell was
  dropped for budget (deviation from the pre-registration; `sweep.py` says so).

## Pre-registered result: optimum drift and regret (val; seed-mean, quadratic vertex over ±1 octave, SE from per-seed fits)

| model | arm | L | optimum log2 lr | drift (oct) | SE | regret (nats) | prediction | verdict |
|---|---|---|---|---|---|---|---|---|
| prenorm | all (shared) | 4 | −5.57 | | | | | |
| prenorm | engine = CompleteP | 8 | −5.87 | −0.30 | 0.12 | 0.0040 | 0 | pass (within 2 SE of ½) |
| prenorm | engine = CompleteP | 16 | −5.58 | −0.01 | 0.15 | 0.0000 | 0 | pass |
| prenorm | μP | 8 | −6.32 | −0.75 | 0.08 | 0.0305 | down, [−1, 0) | **miss** (as predicted) |
| prenorm | μP | 16 | −6.37 | −0.80 | 0.10 | 0.0323 | down, < −½ | **miss** (as predicted) |
| attnres | all (shared) | 4 | −7.85 | | | | | |
| attnres | engine (= μP) | 8 | −7.61 | +0.25 | 0.07 | 0.0037 | 0 | pass |
| attnres | engine (= μP) | 16 | −7.64 | +0.21 | 0.09 | 0.0040 | 0 | pass |
| attnres | CompleteP | 8 | −7.68 | +0.18 | 0.25 | 0.0021 | up, (0, +1] | pass (within 2 SE of ½) |
| attnres | CompleteP | 16 | −7.76 | +0.09 | 0.08 | 0.0008 | up, > +½ | **pass: prediction missed** |

The test set gives the same optima (±0.05) with larger prenorm SEs (`analyze.py`'s test table, below). No run diverged.

- **Power:** prenorm μP clearly misses at L = 16, so the pre-registered power condition holds. A ×4 on the
  branch outputs is resolvable along the global lr on a residual stream.
- **Verdict rule:** engine supported only if attnres-CompleteP misses upward. It did not, so the outcome is
  **inconclusive (both pass)**. The pre-registration's gloss "the loss is flat to the ×4" does not hold, though: the loss
  moves, only the optimum does not.

Best seed-mean val loss per arm (from the raw curves):

| L | prenorm engine | prenorm μP | attnres engine | attnres CompleteP |
|---|---|---|---|---|
| 4 | 2.029 | 2.029 | 2.069 | 2.069 |
| 8 | 1.925 | 1.919 | 1.954 | 2.034 |
| 16 | 1.868 | 1.860 | 1.846 | 1.950 |

Two observations: μP's drift on prenorm costs 0.03 nats when its lr is transferred, but at its own optimum μP is as good
as CompleteP. On AttnRes, CompleteP loses ~0.1 nats at its own optimum, and the global lr cannot buy it back.

## Post-hoc: the branch-output factor itself (not pre-registered; `branch_scan.py`)

The global-lr test is weak for a rule that differs on one group. So at each model's L = 4 grid optimum lr (attnres
2^-8, prenorm 2^-5.5) I scanned the wo / w2 init and lr factor 2^k over the engine arm at L = 4 and 16, three seeds.
Each grid started at 5 points and was extended past an edge minimum, the sweep's rule. The engine predicts k* fixed in
depth on both models. CompleteP by analogy predicts k* falling by 2 on attnres (k = −2 is CompleteP's wo / w2 at L = 16).

| model | L | k* | SE | shift | implied depth exponent vs engine | seed-mean val per k |
|---|---|---|---|---|---|---|
| prenorm | 4 | −1.51 | 0.36 | | | −3:2.0310 −2:1.9887 −1:1.9981 0:2.0291 +1:2.0203 +2:2.0795 |
| prenorm | 16 | −0.39 | 0.15 | +1.12 ± 0.40 | +0.56 ± 0.20 | −3:1.9240 −2:1.8742 −1:1.8501 0:1.8683 +1:1.8668 +2:1.8916 +3:1.9822 |
| attnres | 4 | ≥ +1 (flat; fit concave, edge +3) | | | | −2:2.2191 −1:2.1437 0:2.0691 +1:2.0349 +2:2.0349 +3:2.0304 |
| attnres | 16 | +0.33 | 0.13 | ≤ −0.7 | ≤ −0.33 (point fit −1.34 ± 0.27 is edge-driven) | −3:2.0391 −2:1.9497 −1:1.8897 0:1.8541 +1:1.8701 +2:1.9039 |

- **attnres:** at L = 16 the optimum is sharp and the engine's own constant (k = 0) is within 0.004 nats of it. At L = 4
  every k ≥ +1 is equally good within seed noise (per-seed spread ~0.03). So the preferred branch factor falls from ≥ +1
  to +0.33: a depth exponent at or below about −⅓, not 0. Whether it is nearer −½ or −1 is not resolved. The L = 4 surface
  is flat, and that flatness is also why the global-lr test could not separate the arms. Regret at L = 16 of a constant
  tuned at L = 4 depends on where on the plateau it was tuned:
  - from k = +1: engine (k = +1) 1.870, CompleteP (k = −1) 1.890;
  - from k = +2: engine 1.904, CompleteP (k = 0) 1.854.
  Neither rule wins.
- **prenorm:** the residual stream prefers a shallower branch exponent than CompleteP's α = 1, about −0.44 ± 0.20. This
  is consistent with the known finite-depth preference between α = ½ and 1. It also shows that a passed global-lr
  transfer does not certify one group's exponent.

## Why the engine gives Block AttnRes no depth factor, and what the data say

The engine's derivation (`depth_read`, `depth_stack`, `depth_push` docstrings):
1. At a zero pseudo-query, each read is the uniform mean of its n ≈ L + 1 sources (`DEPTHMIX_UNIFORM_WEIGHTS`).
2. A branch update moves its block's sum, one stack entry, by Θ(1).
3. A later read weights that change by 1/n, and over the L blocks the changes add coherently (`depth_push`'s depth
   coherence): Θ(1) in total.
4. Backward, each entry gets 1/n of a read's gradient from each of ~L later reads: Θ(1).

So the 1/n of the uniform read plays the role of the L^-1 that a residual stream (weight-1 sum) needs. The derivation rests
on the stated `uncorrelated depth sources`, `query update as a readout` (the queries' updates act on unit keys as a
readout's), `depth coherence policy`, `nondegenerate reads` and `norm eps dominance`.

What the measurement says:
- **Global-lr transfer (pre-registered):** consistent with the engine. The engine arm transfers within ¼ octave at
  ×4 depth, and its loss at L = 16 is the best of all arms.
- **Branch factor (post-hoc):** does not support "exactly 0". The preferred factor falls with depth (exponent ≤ −⅓).
  Candidate reasons, untested:
  - the trained pseudo-queries leave the uniform-weight regime (the weights concentrate, so a block's change is read
    with weight > 1/n);
  - the coherent-sum premise over blocks is too weak at L ≤ 16.
  - Note also that block 0's `q_mixer` reads a one-source stack: its gradient is identically zero, and the engine
    still assigns it a rule (harmless).
- **Overall:** this does not show CompleteP right. Its −1 is not favoured, and it loses 0.1 nats at the engine's base
  constants.

## For the release demo

Not demonstrable at this size. The pre-registered lr-transfer test passes both arms. The 0.1-nat loss gap at matched
global lr depends on an untuned branch constant at the base depth. The group-level scan puts the data's exponent
between the engine's and CompleteP's, not on the engine's. A demo would need (a) the branch constant tuned at the base
depth, and (b) larger depth or longer training, so the L = 4 plateau sharpens and the exponent is resolved to better than
½. A findings entry ("AttnRes branch-output optimum falls with depth, exponent ≤ −⅓, n = 3, post-hoc") is suggested;
this branch does not edit `docs/`.

## Caveats

- One width (64), 400 steps (≈0.8M bytes): short training; base constants are untuned per group by design.
- The model replaces KDA / MLA / LatentMoE by attention + dense MLP and uses one layer per block (Kimi: 4; the reduced
  replica: 2). The engine's depth exponents are the same for this model as for `KimiK3` (`engine_vs_mup_diff`, §4).
- The branch scan is post-hoc, at one global lr per model; its L = 4 attnres optimum is unresolved.
- The in-run `max_eps_over_rms_sqrt_v` field is dominated by block 0's zero-gradient query; use `eps_check.py`.

## Raw: `analyze.py` output

```
### val

| model | arm | L | optimum log2 lr | drift (oct) | SE | seed-mean drift | regret (nats) | verdict | fit | grid | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prenorm | all (shared) | 4 | -5.57 | 0 | | | 0 | |  | -8.5..-4.5 | 0 |
| prenorm | engine | 8 | -5.87 | -0.30 | 0.12 | -0.34 | 0.0040 | pass (within 2 SE of 1/2) |  | -6.5..-4.5 | 0 |
| prenorm | engine | 16 | -5.58 | -0.01 | 0.15 | -0.04 | 0.0000 | pass |  | -6.5..-4.5 | 0 |
| prenorm | mup | 8 | -6.32 | -0.75 | 0.08 | -0.79 | 0.0305 | miss |  | -7.5..-4.5 | 0 |
| prenorm | mup | 16 | -6.37 | -0.80 | 0.10 | -0.87 | 0.0323 | miss |  | -7.5..-4.5 | 0 |
| attnres | all (shared) | 4 | -7.85 | 0 | | | 0 | |  | -8.5..-6.5 | 0 |
| attnres | completep | 8 | -7.68 | +0.18 | 0.25 | +0.36 | 0.0021 | pass (within 2 SE of 1/2) |  | -9.0..-7.0 | 0 |
| attnres | completep | 16 | -7.76 | +0.09 | 0.08 | +0.10 | 0.0008 | pass |  | -9.0..-7.0 | 0 |
| attnres | engine | 8 | -7.61 | +0.25 | 0.07 | +0.24 | 0.0037 | pass |  | -9.0..-7.0 | 0 |
| attnres | engine | 16 | -7.64 | +0.21 | 0.09 | +0.21 | 0.0040 | pass |  | -9.0..-7.0 | 0 |

### test

| model | arm | L | optimum log2 lr | drift (oct) | SE | seed-mean drift | regret (nats) | verdict | fit | grid | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prenorm | all (shared) | 4 | -5.54 | 0 | | | 0 | |  | -8.5..-4.5 | 0 |
| prenorm | engine | 8 | -5.88 | -0.34 | 0.33 | -0.79 | 0.0046 | pass (within 2 SE of 1/2) |  | -6.5..-4.5 | 0 |
| prenorm | engine | 16 | -5.61 | -0.07 | 0.34 | -0.47 | 0.0002 | pass (within 2 SE of 1/2) |  | -6.5..-4.5 | 0 |
| prenorm | mup | 8 | -6.30 | -0.76 | 0.31 | -1.19 | 0.0301 | miss (within 2 SE of 1/2) |  | -7.5..-4.5 | 0 |
| prenorm | mup | 16 | -6.37 | -0.83 | 0.31 | -1.25 | 0.0358 | miss (within 2 SE of 1/2) |  | -7.5..-4.5 | 0 |
| attnres | all (shared) | 4 | -7.87 | 0 | | | 0 | |  | -8.5..-6.5 | 0 |
| attnres | completep | 8 | -7.71 | +0.16 | 0.10 | +0.16 | 0.0017 | pass |  | -9.0..-7.0 | 0 |
| attnres | completep | 16 | -7.77 | +0.10 | 0.07 | +0.09 | 0.0008 | pass |  | -9.0..-7.0 | 0 |
| attnres | engine | 8 | -7.63 | +0.24 | 0.06 | +0.23 | 0.0036 | pass |  | -9.0..-7.0 | 0 |
| attnres | engine | 16 | -7.69 | +0.18 | 0.07 | +0.18 | 0.0030 | pass |  | -9.0..-7.0 | 0 |

### branch-output scan (post-hoc; k = log2 factor on wo, w2 init and lr over the engine; seed-mean val)

| model | L | k* | SE | shift from L0 | implied depth exponent | val at k = 0 | val at k* | val per k |
|---|---|---|---|---|---|---|---|---|
| prenorm | 4 | -1.51 | 0.36 |  |  | 2.0291 | 1.9888 | -3:2.0310 -2:1.9887 -1:1.9981 +0:2.0291 +1:2.0203 +2:2.0795 |
| prenorm | 16 | -0.39 | 0.15 | +1.12 ± 0.40 | +0.56 ± 0.20 | 1.8683 | 1.8532 | -3:1.9240 -2:1.8742 -1:1.8501 +0:1.8683 +1:1.8668 +2:1.8916 +3:1.9822 |
| attnres | 4 | +3.00 concave | 0.53 |  |  | 2.0691 | 2.0304 | -2:2.2191 -1:2.1437 +0:2.0691 +1:2.0349 +2:2.0349 +3:2.0304 |
| attnres | 16 | +0.33 | 0.13 | -2.67 ± 0.55 | -1.34 ± 0.27 | 1.8541 | 1.8575 | -3:2.0391 -2:1.9497 -1:1.8897 +0:1.8541 +1:1.8701 +2:1.9039 |

### raw (seed-mean val / test per grid point)

attnres completep L=8: -9.0:2.1462/2.0941  -8.5:2.0743/2.0235  -8.0:2.0336/1.9807  -7.5:2.0342/1.9882  -7.0:2.0585/2.0132
attnres completep L=16: -9.0:2.0872/2.0359  -8.5:2.0035/1.9556  -8.0:1.9499/1.9010  -7.5:1.9612/1.9152  -7.0:2.0010/1.9552
attnres engine L=4: -8.5:2.1069/2.0557  -8.0:2.0691/2.0219  -7.5:2.0922/2.0437  -7.0:2.1229/2.0738  -6.5:2.1728/2.1226
attnres engine L=8: -9.0:2.0682/2.0211  -8.5:1.9925/1.9436  -8.0:1.9539/1.9044  -7.5:1.9544/1.9100  -7.0:1.9667/1.9209
attnres engine L=16: -9.0:1.9916/1.9383  -8.5:1.9112/1.8583  -8.0:1.8541/1.8057  -7.5:1.8460/1.8023  -7.0:1.8814/1.8407
prenorm engine L=4: -8.5:2.2833/2.2262  -8.0:2.1958/2.1438  -7.5:2.1250/2.0768  -7.0:2.0733/2.0268  -6.5:2.0445/1.9989  -6.0:2.0329/1.9854  -5.5:2.0291/1.9842  -5.0:2.0349/1.9888  -4.5:2.0499/2.0008
prenorm engine L=8: -6.5:1.9543/1.9071  -6.0:1.9249/1.8777  -5.5:1.9480/1.9053  -5.0:1.9647/1.9157  -4.5:1.9993/1.9513
prenorm engine L=16: -6.5:1.8980/1.8540  -6.0:1.8807/1.8393  -5.5:1.8683/1.8244  -5.0:1.8778/1.8385  -4.5:1.9146/1.8751
prenorm mup L=8: -7.5:2.0088/1.9602  -7.0:1.9603/1.9130  -6.5:1.9193/1.8780  -6.0:1.9524/1.9003  -5.5:1.9627/1.9157  -5.0:1.9946/1.9453  -4.5:2.0030/1.9556
prenorm mup L=16: -7.5:1.9238/1.8779  -7.0:1.8688/1.8274  -6.5:1.8603/1.8119  -6.0:1.8653/1.8188  -5.5:1.8925/1.8487  -5.0:1.9861/1.9454  -4.5:2.0136/1.9660
```

<details><summary>Every run (model arm L lr k seed val test train-last-50 secs)</summary>

```
attnres completep L=8 lr=2^-9.0 k=+0 seed=0 val=2.1696 test=2.1160 train50=2.1397 153.5s
attnres completep L=8 lr=2^-9.0 k=+0 seed=1 val=2.1282 test=2.0758 train50=2.0938 152.8s
attnres completep L=8 lr=2^-9.0 k=+0 seed=2 val=2.1410 test=2.0905 train50=2.0874 150.6s
attnres completep L=8 lr=2^-8.5 k=+0 seed=0 val=2.0928 test=2.0448 train50=2.0649 148.1s
attnres completep L=8 lr=2^-8.5 k=+0 seed=1 val=2.0536 test=2.0034 train50=2.0157 153.5s
attnres completep L=8 lr=2^-8.5 k=+0 seed=2 val=2.0765 test=2.0223 train50=2.0218 156.7s
attnres completep L=8 lr=2^-8.0 k=+0 seed=0 val=2.0461 test=2.0060 train50=2.0214 151.7s
attnres completep L=8 lr=2^-8.0 k=+0 seed=1 val=2.0155 test=1.9588 train50=1.9729 154.2s
attnres completep L=8 lr=2^-8.0 k=+0 seed=2 val=2.0392 test=1.9772 train50=1.9729 152.0s
attnres completep L=8 lr=2^-7.5 k=+0 seed=0 val=2.0574 test=2.0137 train50=2.0289 153.7s
attnres completep L=8 lr=2^-7.5 k=+0 seed=1 val=2.0093 test=1.9704 train50=1.9723 150.3s
attnres completep L=8 lr=2^-7.5 k=+0 seed=2 val=2.0359 test=1.9804 train50=1.9766 151.6s
attnres completep L=8 lr=2^-7.0 k=+0 seed=0 val=2.0713 test=2.0334 train50=2.0492 152.3s
attnres completep L=8 lr=2^-7.0 k=+0 seed=1 val=2.0699 test=2.0204 train50=2.0307 152.7s
attnres completep L=8 lr=2^-7.0 k=+0 seed=2 val=2.0344 test=1.9857 train50=1.9806 154.0s
attnres completep L=16 lr=2^-9.0 k=+0 seed=0 val=2.0615 test=2.0125 train50=2.0309 420.5s
attnres completep L=16 lr=2^-9.0 k=+0 seed=1 val=2.1112 test=2.0562 train50=2.0673 418.9s
attnres completep L=16 lr=2^-9.0 k=+0 seed=2 val=2.0890 test=2.0389 train50=2.0395 421.4s
attnres completep L=16 lr=2^-8.5 k=+0 seed=0 val=1.9934 test=1.9454 train50=1.9599 417.0s
attnres completep L=16 lr=2^-8.5 k=+0 seed=1 val=2.0201 test=1.9715 train50=1.9789 412.8s
attnres completep L=16 lr=2^-8.5 k=+0 seed=2 val=1.9971 test=1.9498 train50=1.9459 406.2s
attnres completep L=16 lr=2^-8.0 k=+0 seed=0 val=1.9370 test=1.8943 train50=1.9069 403.7s
attnres completep L=16 lr=2^-8.0 k=+0 seed=1 val=1.9608 test=1.9097 train50=1.9180 406.3s
attnres completep L=16 lr=2^-8.0 k=+0 seed=2 val=1.9519 test=1.8991 train50=1.8935 414.7s
attnres completep L=16 lr=2^-7.5 k=+0 seed=0 val=1.9502 test=1.9043 train50=1.9230 408.6s
attnres completep L=16 lr=2^-7.5 k=+0 seed=1 val=1.9783 test=1.9349 train50=1.9408 409.7s
attnres completep L=16 lr=2^-7.5 k=+0 seed=2 val=1.9552 test=1.9065 train50=1.8963 402.9s
attnres completep L=16 lr=2^-7.0 k=+0 seed=0 val=1.9864 test=1.9411 train50=1.9588 409.0s
attnres completep L=16 lr=2^-7.0 k=+0 seed=1 val=2.0375 test=1.9889 train50=1.9987 408.1s
attnres completep L=16 lr=2^-7.0 k=+0 seed=2 val=1.9791 test=1.9355 train50=1.9240 401.1s
attnres engine L=4 lr=2^-8.0 k=-2 seed=0 val=2.2259 test=2.1770 train50=2.1940 56.6s
attnres engine L=4 lr=2^-8.0 k=-2 seed=1 val=2.1866 test=2.1380 train50=2.1508 57.3s
attnres engine L=4 lr=2^-8.0 k=-2 seed=2 val=2.2447 test=2.1811 train50=2.1829 56.4s
attnres engine L=4 lr=2^-8.0 k=-1 seed=0 val=2.1377 test=2.0986 train50=2.1086 57.1s
attnres engine L=4 lr=2^-8.0 k=-1 seed=1 val=2.1047 test=2.0532 train50=2.0630 57.8s
attnres engine L=4 lr=2^-8.0 k=-1 seed=2 val=2.1886 test=2.1311 train50=2.1307 57.9s
attnres engine L=4 lr=2^-8.5 k=+0 seed=0 val=2.1321 test=2.0841 train50=2.0995 63.2s
attnres engine L=4 lr=2^-8.5 k=+0 seed=1 val=2.0621 test=2.0131 train50=2.0247 63.0s
attnres engine L=4 lr=2^-8.5 k=+0 seed=2 val=2.1266 test=2.0697 train50=2.0702 63.6s
attnres engine L=4 lr=2^-8.0 k=+0 seed=0 val=2.0973 test=2.0493 train50=2.0632 61.3s
attnres engine L=4 lr=2^-8.0 k=+0 seed=1 val=2.0256 test=1.9762 train50=1.9865 61.9s
attnres engine L=4 lr=2^-8.0 k=+0 seed=2 val=2.0844 test=2.0402 train50=2.0316 64.4s
attnres engine L=4 lr=2^-7.5 k=+0 seed=0 val=2.1041 test=2.0660 train50=2.0804 63.3s
attnres engine L=4 lr=2^-7.5 k=+0 seed=1 val=2.0645 test=2.0132 train50=2.0229 63.5s
attnres engine L=4 lr=2^-7.5 k=+0 seed=2 val=2.1080 test=2.0518 train50=2.0480 60.5s
attnres engine L=4 lr=2^-7.0 k=+0 seed=0 val=2.1272 test=2.0820 train50=2.0976 60.6s
attnres engine L=4 lr=2^-7.0 k=+0 seed=1 val=2.0984 test=2.0514 train50=2.0648 64.7s
attnres engine L=4 lr=2^-7.0 k=+0 seed=2 val=2.1430 test=2.0881 train50=2.0855 61.6s
attnres engine L=4 lr=2^-6.5 k=+0 seed=0 val=2.1584 test=2.1208 train50=2.1349 59.7s
attnres engine L=4 lr=2^-6.5 k=+0 seed=1 val=2.1437 test=2.0953 train50=2.1004 60.4s
attnres engine L=4 lr=2^-6.5 k=+0 seed=2 val=2.2161 test=2.1518 train50=2.1542 61.5s
attnres engine L=4 lr=2^-8.0 k=+1 seed=0 val=2.0403 test=1.9891 train50=2.0074 58.2s
attnres engine L=4 lr=2^-8.0 k=+1 seed=1 val=2.0182 test=1.9725 train50=1.9838 59.1s
attnres engine L=4 lr=2^-8.0 k=+1 seed=2 val=2.0461 test=1.9910 train50=1.9866 57.9s
attnres engine L=4 lr=2^-8.0 k=+2 seed=0 val=2.0510 test=2.0065 train50=2.0297 57.1s
attnres engine L=4 lr=2^-8.0 k=+2 seed=1 val=1.9964 test=1.9481 train50=1.9626 58.7s
attnres engine L=4 lr=2^-8.0 k=+2 seed=2 val=2.0574 test=1.9981 train50=1.9935 58.2s
attnres engine L=4 lr=2^-8.0 k=+3 seed=0 val=2.0081 test=1.9613 train50=1.9842 57.1s
attnres engine L=4 lr=2^-8.0 k=+3 seed=1 val=2.0403 test=1.9912 train50=2.0023 59.5s
attnres engine L=4 lr=2^-8.0 k=+3 seed=2 val=2.0428 test=1.9884 train50=1.9874 59.9s
attnres engine L=8 lr=2^-9.0 k=+0 seed=0 val=2.0828 test=2.0373 train50=2.0558 152.5s
attnres engine L=8 lr=2^-9.0 k=+0 seed=1 val=2.0538 test=2.0053 train50=2.0194 154.6s
attnres engine L=8 lr=2^-9.0 k=+0 seed=2 val=2.0680 test=2.0209 train50=2.0163 152.4s
attnres engine L=8 lr=2^-8.5 k=+0 seed=0 val=2.0053 test=1.9622 train50=1.9758 149.8s
attnres engine L=8 lr=2^-8.5 k=+0 seed=1 val=1.9669 test=1.9171 train50=1.9340 157.3s
attnres engine L=8 lr=2^-8.5 k=+0 seed=2 val=2.0052 test=1.9517 train50=1.9462 154.6s
attnres engine L=8 lr=2^-8.0 k=+0 seed=0 val=1.9800 test=1.9358 train50=1.9506 160.0s
attnres engine L=8 lr=2^-8.0 k=+0 seed=1 val=1.9314 test=1.8778 train50=1.8941 156.8s
attnres engine L=8 lr=2^-8.0 k=+0 seed=2 val=1.9504 test=1.8997 train50=1.8957 159.7s
attnres engine L=8 lr=2^-7.5 k=+0 seed=0 val=1.9890 test=1.9401 train50=1.9586 164.5s
attnres engine L=8 lr=2^-7.5 k=+0 seed=1 val=1.9191 test=1.8735 train50=1.8862 165.4s
attnres engine L=8 lr=2^-7.5 k=+0 seed=2 val=1.9552 test=1.9163 train50=1.9030 165.4s
attnres engine L=8 lr=2^-7.0 k=+0 seed=0 val=1.9911 test=1.9414 train50=1.9612 151.4s
attnres engine L=8 lr=2^-7.0 k=+0 seed=1 val=1.9409 test=1.9001 train50=1.9018 154.4s
attnres engine L=8 lr=2^-7.0 k=+0 seed=2 val=1.9680 test=1.9213 train50=1.9201 151.7s
attnres engine L=16 lr=2^-8.0 k=-3 seed=0 val=1.9970 test=1.9588 train50=1.9727 391.1s
attnres engine L=16 lr=2^-8.0 k=-3 seed=1 val=2.0802 test=2.0369 train50=2.0455 391.4s
attnres engine L=16 lr=2^-8.0 k=-3 seed=2 val=2.0402 test=1.9938 train50=1.9878 391.3s
attnres engine L=16 lr=2^-8.0 k=-2 seed=0 val=1.9368 test=1.8941 train50=1.9067 387.9s
attnres engine L=16 lr=2^-8.0 k=-2 seed=1 val=1.9607 test=1.9097 train50=1.9180 388.5s
attnres engine L=16 lr=2^-8.0 k=-2 seed=2 val=1.9516 test=1.8986 train50=1.8931 382.6s
attnres engine L=16 lr=2^-8.0 k=-1 seed=0 val=1.8935 test=1.8470 train50=1.8600 387.0s
attnres engine L=16 lr=2^-8.0 k=-1 seed=1 val=1.8735 test=1.8289 train50=1.8349 388.2s
attnres engine L=16 lr=2^-8.0 k=-1 seed=2 val=1.9021 test=1.8540 train50=1.8459 389.0s
attnres engine L=16 lr=2^-9.0 k=+0 seed=0 val=1.9818 test=1.9352 train50=1.9519 414.6s
attnres engine L=16 lr=2^-9.0 k=+0 seed=1 val=2.0041 test=1.9405 train50=1.9566 410.6s
attnres engine L=16 lr=2^-9.0 k=+0 seed=2 val=1.9890 test=1.9392 train50=1.9355 415.7s
attnres engine L=16 lr=2^-8.5 k=+0 seed=0 val=1.9050 test=1.8570 train50=1.8705 408.3s
attnres engine L=16 lr=2^-8.5 k=+0 seed=1 val=1.9163 test=1.8603 train50=1.8683 395.8s
attnres engine L=16 lr=2^-8.5 k=+0 seed=2 val=1.9123 test=1.8576 train50=1.8540 394.7s
attnres engine L=16 lr=2^-8.0 k=+0 seed=0 val=1.8601 test=1.8106 train50=1.8230 394.4s
attnres engine L=16 lr=2^-8.0 k=+0 seed=1 val=1.8435 test=1.7924 train50=1.7970 391.6s
attnres engine L=16 lr=2^-8.0 k=+0 seed=2 val=1.8587 test=1.8139 train50=1.8035 394.2s
attnres engine L=16 lr=2^-7.5 k=+0 seed=0 val=1.8397 test=1.7991 train50=1.8076 390.0s
attnres engine L=16 lr=2^-7.5 k=+0 seed=1 val=1.8296 test=1.7892 train50=1.7921 390.5s
attnres engine L=16 lr=2^-7.5 k=+0 seed=2 val=1.8687 test=1.8186 train50=1.8086 392.6s
attnres engine L=16 lr=2^-7.0 k=+0 seed=0 val=1.9108 test=1.8647 train50=1.8768 396.3s
attnres engine L=16 lr=2^-7.0 k=+0 seed=1 val=1.8529 test=1.8210 train50=1.8247 394.0s
attnres engine L=16 lr=2^-7.0 k=+0 seed=2 val=1.8806 test=1.8365 train50=1.8238 391.8s
attnres engine L=16 lr=2^-8.0 k=+1 seed=0 val=1.8765 test=1.8370 train50=1.8467 385.0s
attnres engine L=16 lr=2^-8.0 k=+1 seed=1 val=1.8664 test=1.8136 train50=1.8244 385.7s
attnres engine L=16 lr=2^-8.0 k=+1 seed=2 val=1.8673 test=1.8121 train50=1.8080 387.5s
attnres engine L=16 lr=2^-8.0 k=+2 seed=0 val=1.8815 test=1.8374 train50=1.8449 462.7s
attnres engine L=16 lr=2^-8.0 k=+2 seed=1 val=1.9270 test=1.8734 train50=1.8826 471.2s
attnres engine L=16 lr=2^-8.0 k=+2 seed=2 val=1.9032 test=1.8393 train50=1.8397 468.3s
prenorm engine L=4 lr=2^-5.5 k=-3 seed=0 val=2.0205 test=1.9790 train50=1.9914 35.8s
prenorm engine L=4 lr=2^-5.5 k=-3 seed=1 val=2.0281 test=1.9820 train50=1.9966 37.5s
prenorm engine L=4 lr=2^-5.5 k=-3 seed=2 val=2.0444 test=1.9953 train50=1.9897 35.3s
prenorm engine L=4 lr=2^-5.5 k=-2 seed=0 val=1.9723 test=1.9344 train50=1.9484 33.3s
prenorm engine L=4 lr=2^-5.5 k=-2 seed=1 val=1.9838 test=1.9422 train50=1.9485 34.9s
prenorm engine L=4 lr=2^-5.5 k=-2 seed=2 val=2.0100 test=1.9632 train50=1.9594 33.8s
prenorm engine L=4 lr=2^-5.5 k=-1 seed=0 val=1.9558 test=1.9207 train50=1.9321 33.7s
prenorm engine L=4 lr=2^-5.5 k=-1 seed=1 val=2.0020 test=1.9648 train50=1.9737 33.8s
prenorm engine L=4 lr=2^-5.5 k=-1 seed=2 val=2.0364 test=1.9747 train50=1.9722 35.0s
prenorm engine L=4 lr=2^-8.5 k=+0 seed=0 val=2.2699 test=2.2257 train50=2.2470 35.7s
prenorm engine L=4 lr=2^-8.5 k=+0 seed=1 val=2.2746 test=2.2198 train50=2.2415 36.4s
prenorm engine L=4 lr=2^-8.5 k=+0 seed=2 val=2.3052 test=2.2330 train50=2.2385 36.1s
prenorm engine L=4 lr=2^-8.0 k=+0 seed=0 val=2.1791 test=2.1412 train50=2.1597 34.9s
prenorm engine L=4 lr=2^-8.0 k=+0 seed=1 val=2.1816 test=2.1325 train50=2.1520 35.5s
prenorm engine L=4 lr=2^-8.0 k=+0 seed=2 val=2.2266 test=2.1575 train50=2.1594 36.5s
prenorm engine L=4 lr=2^-7.5 k=+0 seed=0 val=2.1103 test=2.0700 train50=2.0859 37.1s
prenorm engine L=4 lr=2^-7.5 k=+0 seed=1 val=2.1144 test=2.0663 train50=2.0832 37.1s
prenorm engine L=4 lr=2^-7.5 k=+0 seed=2 val=2.1505 test=2.0942 train50=2.0914 37.2s
prenorm engine L=4 lr=2^-7.0 k=+0 seed=0 val=2.0475 test=2.0126 train50=2.0254 36.1s
prenorm engine L=4 lr=2^-7.0 k=+0 seed=1 val=2.0574 test=2.0050 train50=2.0240 35.9s
prenorm engine L=4 lr=2^-7.0 k=+0 seed=2 val=2.1151 test=2.0629 train50=2.0589 37.7s
prenorm engine L=4 lr=2^-6.5 k=+0 seed=0 val=2.0140 test=1.9808 train50=1.9894 36.5s
prenorm engine L=4 lr=2^-6.5 k=+0 seed=1 val=2.0466 test=1.9992 train50=2.0112 35.8s
prenorm engine L=4 lr=2^-6.5 k=+0 seed=2 val=2.0727 test=2.0167 train50=2.0107 37.3s
prenorm engine L=4 lr=2^-6.0 k=+0 seed=0 val=1.9947 test=1.9534 train50=1.9696 38.2s
prenorm engine L=4 lr=2^-6.0 k=+0 seed=1 val=2.0402 test=1.9948 train50=2.0115 37.4s
prenorm engine L=4 lr=2^-6.0 k=+0 seed=2 val=2.0636 test=2.0079 train50=2.0100 35.4s
prenorm engine L=4 lr=2^-5.5 k=+0 seed=0 val=1.9859 test=1.9518 train50=1.9644 38.0s
prenorm engine L=4 lr=2^-5.5 k=+0 seed=1 val=2.0312 test=1.9894 train50=1.9973 35.6s
prenorm engine L=4 lr=2^-5.5 k=+0 seed=2 val=2.0701 test=2.0115 train50=2.0130 36.2s
prenorm engine L=4 lr=2^-5.0 k=+0 seed=0 val=2.0170 test=1.9764 train50=1.9935 36.0s
prenorm engine L=4 lr=2^-5.0 k=+0 seed=1 val=2.0239 test=1.9746 train50=1.9862 37.7s
prenorm engine L=4 lr=2^-5.0 k=+0 seed=2 val=2.0638 test=2.0156 train50=2.0169 36.7s
prenorm engine L=4 lr=2^-4.5 k=+0 seed=0 val=2.0122 test=1.9644 train50=1.9839 36.5s
prenorm engine L=4 lr=2^-4.5 k=+0 seed=1 val=2.0682 test=2.0313 train50=2.0432 35.4s
prenorm engine L=4 lr=2^-4.5 k=+0 seed=2 val=2.0692 test=2.0066 train50=2.0149 34.8s
prenorm engine L=4 lr=2^-5.5 k=+1 seed=0 val=1.9784 test=1.9448 train50=1.9587 33.9s
prenorm engine L=4 lr=2^-5.5 k=+1 seed=1 val=2.0311 test=1.9988 train50=2.0039 35.6s
prenorm engine L=4 lr=2^-5.5 k=+1 seed=2 val=2.0514 test=1.9978 train50=1.9953 33.3s
prenorm engine L=4 lr=2^-5.5 k=+2 seed=0 val=2.0774 test=2.0450 train50=2.0522 33.0s
prenorm engine L=4 lr=2^-5.5 k=+2 seed=1 val=2.0576 test=2.0070 train50=2.0160 34.0s
prenorm engine L=4 lr=2^-5.5 k=+2 seed=2 val=2.1037 test=2.0538 train50=2.0511 33.0s
prenorm engine L=8 lr=2^-6.5 k=+0 seed=0 val=1.9408 test=1.8895 train50=1.9059 69.4s
prenorm engine L=8 lr=2^-6.5 k=+0 seed=1 val=1.9540 test=1.9081 train50=1.9199 71.0s
prenorm engine L=8 lr=2^-6.5 k=+0 seed=2 val=1.9682 test=1.9236 train50=1.9136 70.4s
prenorm engine L=8 lr=2^-6.0 k=+0 seed=0 val=1.9186 test=1.8694 train50=1.8817 70.4s
prenorm engine L=8 lr=2^-6.0 k=+0 seed=1 val=1.9272 test=1.8797 train50=1.8911 70.5s
prenorm engine L=8 lr=2^-6.0 k=+0 seed=2 val=1.9288 test=1.8839 train50=1.8779 70.1s
prenorm engine L=8 lr=2^-5.5 k=+0 seed=0 val=1.9334 test=1.8976 train50=1.9042 72.3s
prenorm engine L=8 lr=2^-5.5 k=+0 seed=1 val=1.9658 test=1.9179 train50=1.9265 66.8s
prenorm engine L=8 lr=2^-5.5 k=+0 seed=2 val=1.9448 test=1.9005 train50=1.8993 70.0s
prenorm engine L=8 lr=2^-5.0 k=+0 seed=0 val=1.9488 test=1.9003 train50=1.9190 69.0s
prenorm engine L=8 lr=2^-5.0 k=+0 seed=1 val=1.9922 test=1.9389 train50=1.9503 69.6s
prenorm engine L=8 lr=2^-5.0 k=+0 seed=2 val=1.9531 test=1.9079 train50=1.9043 69.9s
prenorm engine L=8 lr=2^-4.5 k=+0 seed=0 val=1.9942 test=1.9434 train50=1.9622 67.1s
prenorm engine L=8 lr=2^-4.5 k=+0 seed=1 val=1.9983 test=1.9601 train50=1.9739 67.9s
prenorm engine L=8 lr=2^-4.5 k=+0 seed=2 val=2.0054 test=1.9505 train50=1.9535 68.2s
prenorm engine L=16 lr=2^-5.5 k=-3 seed=0 val=1.9193 test=1.8847 train50=1.8918 179.5s
prenorm engine L=16 lr=2^-5.5 k=-3 seed=1 val=1.9341 test=1.8849 train50=1.8906 182.8s
prenorm engine L=16 lr=2^-5.5 k=-3 seed=2 val=1.9185 test=1.8676 train50=1.8603 134.8s
prenorm engine L=16 lr=2^-5.5 k=-2 seed=0 val=1.8674 test=1.8333 train50=1.8368 137.6s
prenorm engine L=16 lr=2^-5.5 k=-2 seed=1 val=1.8847 test=1.8381 train50=1.8430 135.0s
prenorm engine L=16 lr=2^-5.5 k=-2 seed=2 val=1.8706 test=1.8243 train50=1.8161 135.7s
prenorm engine L=16 lr=2^-5.5 k=-1 seed=0 val=1.8383 test=1.8077 train50=1.8106 131.7s
prenorm engine L=16 lr=2^-5.5 k=-1 seed=1 val=1.8679 test=1.8220 train50=1.8272 131.2s
prenorm engine L=16 lr=2^-5.5 k=-1 seed=2 val=1.8441 test=1.7930 train50=1.7869 132.1s
prenorm engine L=16 lr=2^-6.5 k=+0 seed=0 val=1.9194 test=1.8767 train50=1.8898 142.0s
prenorm engine L=16 lr=2^-6.5 k=+0 seed=1 val=1.9007 test=1.8569 train50=1.8624 143.2s
prenorm engine L=16 lr=2^-6.5 k=+0 seed=2 val=1.8738 test=1.8285 train50=1.8210 142.2s
prenorm engine L=16 lr=2^-6.0 k=+0 seed=0 val=1.8899 test=1.8519 train50=1.8625 142.8s
prenorm engine L=16 lr=2^-6.0 k=+0 seed=1 val=1.9032 test=1.8598 train50=1.8608 140.8s
prenorm engine L=16 lr=2^-6.0 k=+0 seed=2 val=1.8490 test=1.8060 train50=1.7942 139.1s
prenorm engine L=16 lr=2^-5.5 k=+0 seed=0 val=1.8659 test=1.8254 train50=1.8324 140.3s
prenorm engine L=16 lr=2^-5.5 k=+0 seed=1 val=1.8949 test=1.8550 train50=1.8598 140.4s
prenorm engine L=16 lr=2^-5.5 k=+0 seed=2 val=1.8441 test=1.7927 train50=1.7926 146.1s
prenorm engine L=16 lr=2^-5.0 k=+0 seed=0 val=1.8763 test=1.8351 train50=1.8424 145.4s
prenorm engine L=16 lr=2^-5.0 k=+0 seed=1 val=1.8969 test=1.8576 train50=1.8664 145.2s
prenorm engine L=16 lr=2^-5.0 k=+0 seed=2 val=1.8602 test=1.8227 train50=1.8166 147.7s
prenorm engine L=16 lr=2^-4.5 k=+0 seed=0 val=1.9004 test=1.8650 train50=1.8798 142.6s
prenorm engine L=16 lr=2^-4.5 k=+0 seed=1 val=1.9758 test=1.9405 train50=1.9516 144.0s
prenorm engine L=16 lr=2^-4.5 k=+0 seed=2 val=1.8676 test=1.8199 train50=1.8106 143.1s
prenorm engine L=16 lr=2^-5.5 k=+1 seed=0 val=1.8747 test=1.8349 train50=1.8448 130.9s
prenorm engine L=16 lr=2^-5.5 k=+1 seed=1 val=1.8768 test=1.8292 train50=1.8357 131.5s
prenorm engine L=16 lr=2^-5.5 k=+1 seed=2 val=1.8488 test=1.8064 train50=1.7975 131.6s
prenorm engine L=16 lr=2^-5.5 k=+2 seed=0 val=1.8926 test=1.8522 train50=1.8619 131.9s
prenorm engine L=16 lr=2^-5.5 k=+2 seed=1 val=1.9043 test=1.8636 train50=1.8635 131.1s
prenorm engine L=16 lr=2^-5.5 k=+2 seed=2 val=1.8779 test=1.8267 train50=1.8238 134.2s
prenorm engine L=16 lr=2^-5.5 k=+3 seed=0 val=1.9740 test=1.9323 train50=1.9501 133.0s
prenorm engine L=16 lr=2^-5.5 k=+3 seed=1 val=1.9191 test=1.8676 train50=1.8757 134.3s
prenorm engine L=16 lr=2^-5.5 k=+3 seed=2 val=2.0535 test=1.9963 train50=1.9947 130.3s
prenorm mup L=8 lr=2^-7.5 k=+0 seed=0 val=1.9960 test=1.9526 train50=1.9716 76.8s
prenorm mup L=8 lr=2^-7.5 k=+0 seed=1 val=2.0137 test=1.9664 train50=1.9764 74.1s
prenorm mup L=8 lr=2^-7.5 k=+0 seed=2 val=2.0167 test=1.9617 train50=1.9580 76.9s
prenorm mup L=8 lr=2^-7.0 k=+0 seed=0 val=1.9509 test=1.9090 train50=1.9226 74.1s
prenorm mup L=8 lr=2^-7.0 k=+0 seed=1 val=1.9545 test=1.9040 train50=1.9172 71.6s
prenorm mup L=8 lr=2^-7.0 k=+0 seed=2 val=1.9755 test=1.9260 train50=1.9193 71.4s
prenorm mup L=8 lr=2^-6.5 k=+0 seed=0 val=1.9100 test=1.8733 train50=1.8821 70.2s
prenorm mup L=8 lr=2^-6.5 k=+0 seed=1 val=1.9286 test=1.8853 train50=1.8969 72.6s
prenorm mup L=8 lr=2^-6.5 k=+0 seed=2 val=1.9191 test=1.8755 train50=1.8687 74.7s
prenorm mup L=8 lr=2^-6.0 k=+0 seed=0 val=1.9321 test=1.8854 train50=1.8924 72.5s
prenorm mup L=8 lr=2^-6.0 k=+0 seed=1 val=1.9717 test=1.9144 train50=1.9261 75.7s
prenorm mup L=8 lr=2^-6.0 k=+0 seed=2 val=1.9535 test=1.9010 train50=1.8950 77.5s
prenorm mup L=8 lr=2^-5.5 k=+0 seed=0 val=1.9403 test=1.9038 train50=1.9167 78.1s
prenorm mup L=8 lr=2^-5.5 k=+0 seed=1 val=1.9608 test=1.9130 train50=1.9282 76.0s
prenorm mup L=8 lr=2^-5.5 k=+0 seed=2 val=1.9871 test=1.9303 train50=1.9286 76.7s
prenorm mup L=8 lr=2^-5.0 k=+0 seed=0 val=1.9521 test=1.9104 train50=1.9272 76.0s
prenorm mup L=8 lr=2^-5.0 k=+0 seed=1 val=1.9860 test=1.9380 train50=1.9494 75.5s
prenorm mup L=8 lr=2^-5.0 k=+0 seed=2 val=2.0456 test=1.9876 train50=1.9852 76.9s
prenorm mup L=8 lr=2^-4.5 k=+0 seed=0 val=1.9767 test=1.9385 train50=1.9539 74.0s
prenorm mup L=8 lr=2^-4.5 k=+0 seed=1 val=2.0172 test=1.9676 train50=1.9795 73.8s
prenorm mup L=8 lr=2^-4.5 k=+0 seed=2 val=2.0150 test=1.9607 train50=1.9600 74.6s
prenorm mup L=16 lr=2^-7.5 k=+0 seed=0 val=1.9245 test=1.8786 train50=1.8891 147.0s
prenorm mup L=16 lr=2^-7.5 k=+0 seed=1 val=1.9211 test=1.8768 train50=1.8848 150.1s
prenorm mup L=16 lr=2^-7.5 k=+0 seed=2 val=1.9259 test=1.8785 train50=1.8688 152.2s
prenorm mup L=16 lr=2^-7.0 k=+0 seed=0 val=1.8809 test=1.8418 train50=1.8506 148.9s
prenorm mup L=16 lr=2^-7.0 k=+0 seed=1 val=1.8633 test=1.8238 train50=1.8251 144.2s
prenorm mup L=16 lr=2^-7.0 k=+0 seed=2 val=1.8623 test=1.8165 train50=1.8096 143.6s
prenorm mup L=16 lr=2^-6.5 k=+0 seed=0 val=1.8693 test=1.8272 train50=1.8361 140.9s
prenorm mup L=16 lr=2^-6.5 k=+0 seed=1 val=1.8684 test=1.8195 train50=1.8292 141.4s
prenorm mup L=16 lr=2^-6.5 k=+0 seed=2 val=1.8434 test=1.7890 train50=1.7834 141.7s
prenorm mup L=16 lr=2^-6.0 k=+0 seed=0 val=1.8536 test=1.8165 train50=1.8267 140.8s
prenorm mup L=16 lr=2^-6.0 k=+0 seed=1 val=1.8743 test=1.8278 train50=1.8315 139.1s
prenorm mup L=16 lr=2^-6.0 k=+0 seed=2 val=1.8679 test=1.8122 train50=1.8061 139.2s
prenorm mup L=16 lr=2^-5.5 k=+0 seed=0 val=1.8968 test=1.8553 train50=1.8641 139.7s
prenorm mup L=16 lr=2^-5.5 k=+0 seed=1 val=1.9031 test=1.8635 train50=1.8630 139.9s
prenorm mup L=16 lr=2^-5.5 k=+0 seed=2 val=1.8775 test=1.8273 train50=1.8243 143.2s
prenorm mup L=16 lr=2^-5.0 k=+0 seed=0 val=1.9540 test=1.9204 train50=1.9389 142.6s
prenorm mup L=16 lr=2^-5.0 k=+0 seed=1 val=2.0408 test=1.9969 train50=2.0017 143.7s
prenorm mup L=16 lr=2^-5.0 k=+0 seed=2 val=1.9636 test=1.9189 train50=1.9090 142.8s
prenorm mup L=16 lr=2^-4.5 k=+0 seed=0 val=2.0119 test=1.9736 train50=1.9926 147.2s
prenorm mup L=16 lr=2^-4.5 k=+0 seed=1 val=1.9725 test=1.9260 train50=1.9386 144.6s
prenorm mup L=16 lr=2^-4.5 k=+0 seed=2 val=2.0564 test=1.9984 train50=2.0029 147.5s
```
</details>
