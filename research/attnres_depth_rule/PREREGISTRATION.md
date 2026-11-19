# Pre-registration: the derived AttnRes branch-output depth rule, executed

Committed and pushed before any run of this study. It re-runs `research/branch_depth_exponent` (protocol, scripts,
models, data, optimizer, fit and pass criterion unchanged) with the engine's new depth-stack rule.

## The rule under test

At a zero pseudo-query a depth read is exactly the sum of its sources over n (claims.depthmix_uniform_weights): the
stack's state, start + Σ entries, is a residual stream with factor 1, and every read is that stream over n. The engine
now reads the stack so (`depth_stack`, `depth_push`: a residual's forward depth bound, coherent change sum and
grown-response check; `depth_read`: the state over n). Block AttnRes with one layer per block is then the pre-norm
network up to the reads' 1/n, which the RMSNorms after every read remove (up to their eps). The old rule compared the
stack's change, counted in mixture units (1/n per entry), with the entries' scale: the start (embedding) faded as
1/L in training, which nothing in the derivation checked.

Coefficients dumped from the derivation at this commit (`research/attnres_depth/run.engine`, ADAM; n width, L depth):

| parameter | attnres init / lr / eps | prenorm init / lr / eps |
|---|---|---|
| embed | 1 / 1 / n^-1 | 1 / 1 / n^-1 |
| wo, w2 | L^-1 n^-1/2 / L^-1 n^-1 / n^-1 | L^-1 n^-1/2 / L^-1 n^-1 / n^-1 |
| wq, wk, wv, w1, w3 | n^-1/2 / n^-1 / L^-1 n^-1 | same |
| head | n^-1 / n^-1 / 1 | same |
| q_mixer, q_mlp / q_out | 0 / n^-1 / L^-1/2 n^-1/2 ; 0 / n^-1 / L^1/2 n^-1/2 | (none) |

The reads now scale as L^-1 at a fixed embedding; the engine states each reading norm's eps crossover along depth
(`norm eps dominance`, at a depth far past 32 for eps = 1.19e-7) instead of reporting the read as degenerate.

## Setup (changes from `research/branch_depth_exponent/PREREGISTRATION.md` only)

- Fresh seeds: engine arms 30, 31, 32; prenorm control (δ = −1, declared −2) 40, 41, 42.
- attnres L = 4 grid centred at k = +4: the new rule multiplies wo / w2 init and lr by 2^-2 at L = 4 (base depth 1),
  so the old L = 4 optimum (+1.90) sits at +3.90. prenorm centres unchanged (−1). Growth bound |k| ≤ 9.
- `train.py` records the engine's branch-output exponent from the derivation in every row; `analyze.py` compares
  against it (no hand-written exponent).
- Run: `scan.py OUT attnres_depth_rule`, then `analyze.py OUT --raw`.

## Predictions

**Primary (the engine; pass criterion unchanged: |e − e_pred| ≤ 2 SE and SE ≤ ¼):** attnres e = −1; prenorm e = −1;
control declared −2 must fail, and its measured e must agree with the prenorm engine arm's within 2 combined SE (else
"the measurement cannot detect a wrong exponent", no verdict).

**Disclosed expectation.** The earlier AttnRes scan moved the same parameters (wo / w2 init and lr together, all else
fixed) on the same models; only some Adam eps change, at a base of 1e-8. So the earlier −0.74 ± 0.06 is expected to
recur, and the primary attnres prediction to fail by about 4 SE, as CompleteP's −1 did. The engine's −1 is α = 1: the
blocks' changes summed coherently, an upper bound that keeps the stream stable whatever their coherence.

**Secondary (the theory, val, engine arms):**
- S1. attnres and prenorm share one exponent: |e_attnres − e_prenorm| ≤ 2 combined SE.
- S2. each lies in the α family: −1 − 2 SE ≤ e ≤ −½ + 2 SE.
- S3. each is the family member its blocks' change coherence selects: e = −(1 + s), s the log2-log2 OLS slope in L
  of the end-of-run write sum ratio |Σ_b Δw_b| / Σ_b |Δw_b| (seed means, at each L's seed-mean optimum rounded),
  within 2 combined SE (s: 1 for coherent changes is slope 0; independent ones slope −½).

`analyze.py` prints S1–S3 (`family`).

## Budget

≈ 11 CPU-hours on 4 single-threaded workers: attnres ≈ 1600 s per (k, seed) over the four depths, prenorm ≈ 410 s,
two prenorm arms, plus growth. Anything not run is reported.
