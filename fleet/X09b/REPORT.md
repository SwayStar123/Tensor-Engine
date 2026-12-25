F200-X09b | DONE | the untied readout's V^1/2 init is right for changes built by shared matrices under an unstated premise (each sign-like update direction sums cotangents of Theta(V) distinct (input, target) pairs) and wrong for the embedding rows, whose target-logit step grows as V^1/2

Master bbf02df, verified core built (GMP 6.3.0). `PREREG.md` was committed and pushed (0ac4ca9) before any training
run. 3 seeds everywhere. No engine, test or doc edits; nothing landed.

## Task 1: untied readout init along vocab (`lm.py`, `readout.py`, `analyze.py`, `out/readout_tables.txt`)

Setup is the shipped path per fixed V (trace along width, `init_`, `param_groups`, `EngineOptimizer`). `init_` refuses
the joint table's `min(V^1/2 n^-1, n^-1/2)` at fixed width (`OpenBranchConstants`), so the V^1/2 factor on `lm.weight`
is applied by hand (engine arm) or not (blind arm); the two arms coincide at V = 16.

Statistic T: the init readout on the feature change at the target, W0 (h_k - h_0), per step. Slopes at n = 512:

| | engine init | blind init |
|---|---|---|
| bigram, V sweep at B*T = 1024: total (k = 1, 4, 16) | +0.10, +0.06, +0.03 | -0.40, -0.44, -0.49 |
| ... `hidden` channel (k = 1) | +0.03 | -0.47 |
| ... `emb` channel (k = 1) | **+0.49** | -0.01 |
| bigram, B*T sweep (V = 16; V = 64 over B*T >= V): total | -0.04; -0.05 | same |
| random labels, V sweep: total / hidden / emb | +0.56 / +0.49 / +0.99 | +0.06 / -0.01 / +0.49 |
| random labels, B*T sweep at V = 16 (to B*T = 64 V^2): total | -0.56, no floor | -0.56 |

Width slopes of T are -0.02..+0.05 in both arms. Seed sd is <= 8% of the mean except random labels at B*T >= 4096.

Scoreboard against `PREREG.md`:
- **E** (engine, no premise): holds for the hidden channel and, at these sizes, the bigram total; fails for the
  embedding channel (+0.49) and for random labels (+0.56 in V, -0.56 in B*T).
- **B** (blind): holds for the embedding channel only; its init is not maximal for the hidden channel (-0.47).
- **R1** (direction = batch): fails on random labels (predicts flat for B*T >= V). **R2** (direction = token): right
  for the embedding channel, fails for the bigram total (+1/2 predicted) and predicts a floor at B*T = V^2 that is
  not there.
- **C** (cell law, T = c n sigma g_target / ||g||_F with g stacked over the directions one sign-like step normalises
  together): T / (sigma x predictor) is constant within 1.09 (bigram) and 1.14 (random) for `emb` and within 1.10 and
  1.48 for `hidden`, over 17 cells x 2 inits spanning 100x in T. It fails for `out` (final norm, 2-3% of T: ratio
  varies 20x): that predictor is wrong.

**Verdict (the preregistered rule's per-channel case).** With N = ||g||_F^2 / g_target^2, the maximal readout init is
N^1/2 / n. The engine's V^1/2 / n is
- **right under a premise `Derivation.stated` does not name** for feature changes built by parameters shared across
  inputs (fc1, fc2): *each update direction that a sign-like step normalises as one sums, per step, the cotangents of
  Theta(V) distinct (input, target) pairs of comparable weight* (N ~ V). Deterministic targets with uniform ids and
  B*T >= V give N = distinct tokens in the batch = V. The stated RMS sentence ("cross-entropy over a scaled class dim is
  RMS classes^-1/2") is the N = V case read at the target; `declared P_eff` and `uniform id growth` do not imply it.
  It fails at B*T < V (measured at V = 64: the hidden channel's T at B*T = 16 is 2.1x its B*T >= 1024 level) and under label noise (N = B*T).
- **wrong for per-row parameters (the embedding)**: a row's step sees only its own token's targets, so N = 1 on
  learnable data at any batch size, and the target-logit step grows as V^1/2 (+0.49; blind -0.01). On the engine's own
  crossover V = n that is n^1/2 per step. The V-stable choices are the blind init (n^-1, V^0), which leaves the shared
  matrices' read shrinking as V^-1/2, or the engine init with the embedding's lr carrying V^-1/2.

The total hides this at small sizes only through base constants: the hidden channel's is ~10x the embedding's.
Exploratory (`readout_wide.py`, not preregistered: n = 2048, B*T = 4096, V to 1024): the embedding's share of T rises
8% -> 15% -> 26% -> 40%, the total's last-interval slope is +0.19 (engine) and -0.31 (blind).

S3 (stability): uninformative. The max stable lr multiplier sits at the grid's top (32-64x) in all 18 cells for both
inits; final loss at 1x is ~0 for both. No instability was produced at these sizes.

Not explained: the RMS over the vocabulary under the engine init still falls (-0.20 on bigram; X09 saw -0.26..-0.40).

## Task 2: Mamba groups under MUON (`mamba_groups.py`, `out/mamba_groups.txt`)

`A_log` (n x 4) is run **elementwise (Adam)**: `transform Elementwise, direction adam`, lr n^0, eps n^-1; neither one
n x 4 Muon matrix nor per row. V23a's -0.50 came from its hand "muon0" mode (Newton-Schulz on the n x 4 matrix), an
update the engine does not run: not an engine loss. Also: `conv1d.weight` runs **Orthogonal per channel**
(`member_shape (n, 1)`), whereas V23a's "adam0" mode ran Adam on it, so that row of V23a did not test the engine's update.

Setup refuses this target, as V23a found ("the builds trace differently at mamba_conv1d"). Cause: the probes hold the
depthwise conv as a module call and the target's fold as a function call, for `nn.Conv1d` and `F.conv1d` alike. The
groups were read with `Traced.check_forward` bypassed. Candidate frontend bug; repro is the script.

## Task 3a: A_log / dt_proj.bias under the engine's eps (`mamba_eps.py`, `out/mamba_eps_table.txt`)

Engine init, groups and `EngineOptimizer` (forward check bypassed), widths 64-512. Their init gradients fall as
n^-1.9 (A_log 9e-9 -> 2e-10), through the fixed 1e-8. Slopes of RMS change, A_log / dt_proj.bias:

| eps | MUON step 1 | step 10 | step 50 | ADAM step 10 | step 50 |
|---|---|---|---|---|---|
| fixed 1e-8 (V23a) | -1.25 / -0.93 | -0.85 / -0.54 | -0.20 / -0.07 | -0.12 / +0.03 | -0.15 / +0.00 |
| engine law (n^-1) | -0.48 / -0.34 | -0.29 / -0.19 | -0.04 / -0.02 | -0.01 / +0.05 | -0.06 / +0.01 |
| base 1e-30 | 0.00 / 0.00 | -0.05 / -0.08 | -0.01 / -0.01 | 0.00 / +0.06 | -0.02 / +0.02 |

V23a's slopes are **eps damping, not a saddle** (the eps-free control is flat; "saddle" is refuted). The preregistered
"eps" bound (+-0.10 under the engine law) holds at 50 steps and under ADAM at 10, and fails under MUON at 10 steps
(-0.29 / -0.19). Candidate finding: the engine sizes these tensors' eps at n^-1 while their onset gradient falls as
~n^-2 (it passes through x_B and x_C, both init n^-1), so the onset stays damped longer at larger width.

## Task 3b: ConvNeXt SGD pwconv1 own update (`convnext_sgd.py`, `v23/coord_check.py`, `out/convnext_sgd*_table.txt`)

| setup | block0 / block1 pwconv1 slope, 5 steps | 50 steps |
|---|---|---|
| shipped (`init_`, `EngineOptimizer`), lr 0.5 | +0.05 / -0.01 (seeds -0.13..+0.47) | +0.05 / 0.00 |
| shipped, lr 0.1 | -0.02 / -0.02 | -0.01 / +0.06 |
| V23b's script, lr 0.5, widths to 512 | -0.26 / -0.45 | -0.25 / -0.42 (seeds -0.70..+0.20) |
| V23b's script, lr 0.1 | -0.38 / -0.32 | -0.39 / -0.34 (seeds within 0.13) |
| shipped + zero biases + V23b's head constant, lr 0.1 | -0.34 / -0.28 | -0.39 / -0.29 |
| same on one image (post hoc) | -0.16 / -0.21 | -0.06 / -0.13 (seeds -0.21..+0.18) |

**Not transient** in V23b's protocol: the slope is the same at 50 steps. But it is not the engine's rule either:
through the shipped setup it is 0 at every step count. The difference is V23b's zero-initialised biases (the shipped
`init_` keeps the traced builds' bias init). Post hoc explanation, one check only: with zero biases the tokens' inputs
are nearly orthogonal, so the own update's cross-sample part ~(samples x n)^1/2 exceeds its own part ~n while samples
(1024, 256) > n, a finite-width crossover; one image instead of 16 moves the slope towards 0 as that predicts, with
seed spread 0.2. lr 0.5 is at the edge of stability (loss 3.4 at step 10), hence the wide seed spread there.

## Deviations and limits

- Task 1's V factor is hand-applied (the shipped setup refuses it); cells with V >= n were run but are in no fit.
- `readout_wide.py`, the ConvNeXt variants and the one-image check were added after the preregistered runs were read.
- Tasks 2 and 3a bypass `check_forward`; their groups are what the engine would hand out, not a setup it accepted.
- The embedding verdict is measured on a per-position model whose contexts are tokens; a model with attention was not run.
