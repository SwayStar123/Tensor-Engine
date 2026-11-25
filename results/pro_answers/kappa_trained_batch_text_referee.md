# Referee verdict: real-text kappa (dense arm (d) proxy, w256 L4, K 50304)

Labels: P = proved / exact executed check; N = numerical (stated noise); H = heuristic or unverified.
Scripts and logs are next to this file. The author's results were made at commit 7229d4cda. Their `gram.py` and
`run_batch.py` are being edited live in the worktree, so the rerun used the committed copies in `src/`.

| claim | verdict |
|---|---|
| 1 batches | SURVIVES |
| 2 estimator, model error | NARROWED |
| 3 numbers and se | SURVIVES (block se NARROWED) |
| 4 mechanism | SURVIVES |
| 5 plain vs stratified | SURVIVES as "consistent with noise" (about 2 sigma; not shown) |
| headline: real text differs from i.i.d. by 1.6-2.8x | not an artefact (N, one batch for the decomposition) |

## Checks
- (P) Claim 1. I rebuilt all 20 batches' windows from their seeds (`check_batches.py`).
  - Inputs are w[:-1] and targets w[1:]. The held targets are the actual next tokens.
  - The stored n_in and n_bg match exactly on every batch.
  - The stream has 41,408,972 tokens and its bincount equals `counts.npy`.
  - Window overlap is negligible: 1 held window out of 5120 overlaps a step window (2e-4 of held tokens, 7e-4 of a_out).
- (P) Rerun of seed 300 with the committed code (`gram_dump.py`): bit-identical to the stored npz (max diff 0).
- (N) My own functionals from that Gram (`own_functionals.py`).
  - out.weight closed form, re-derived with all K classes summed explicitly: a_out and b_out agree to 1e-15 (per-token
    corr 1.0).
  - norm.weight by direct Monte Carlo over the width-coordinate law (eigen-root of Kt_SS plus held regression, no Stein):
    a_norm is 0.99x the stored value and b_coh is 0.996x (per-token corr 0.9994).
  - That gap fits Monte Carlo noise: the author's own two halves differ by 1.2% (a_half_diff), and 4000 samples are
    used on both sides.
  - b_perp = (K-1)/K * v*n * (E psi^2 + lambda^2) * Kt_aa is exact. It equals the stated (K-1)/(2K) * v*n * radial,
    because radial = 2 E(psi+lambda)^2 Kt_aa.
- (P) Claim 2, the weights (`weights.py`).
  - A Monte Carlo of the author's stated model (1500 batches) reproduces the finite enumeration in every cell
    (|z| <= 1.9).
  - My own 3000 real batches, built with run_batch's exact torch construction and fresh seeds, agree with the author's
    2000-batch empirical weights. One cell is at z = -3.0 out of 27.
  - The stratum variable is a function of (step batch, held position) only. The weights are the right token-level
    marginal.
  - The empty-stratum collapse moves 7.4e-6 of the weight. Dropping and renormalising instead changes kappa by less
    than 1e-3.
- (N) Claim 2, size of the model error. It is larger than stated.
  - On the n_bg marginal, model minus real is up to 1.5e-3 (author's empirical: 1.2e-3). The stated bound is <= 1e-3.
  - On the 2-D cells actually used, two cells are off by 5.9e-3 and 5.3e-3 (bg0/in0 and bg0/in1). The burstiness of n_in
    affects more than one stratum.
  - Effect on kappa with my real weights: pooled kappa_out goes 3.337 -> 3.352 (+0.45%) and kappa_norm 3.628 -> 3.647
    (+0.52%). The claim was <= 0.3%. Both shifts are under 1 se (0.8% and 1.0%).
  - The real (empirical) weights should be the primary ones: they need no model.
- (N) Claim 3.
  - My implementation reproduces every number and se: kappa_out and kappa_norm per block and pooled, and the i.i.d. arm
    (`iid_arm.py`, my own exact n_in weights equal the author's): kappa_out 5.257 ± 0.022, kappa_norm 10.161 ± 0.094.
  - Note: `runs/aggregate_h256.log` is stale. It shows 9.47, computed before the b_perp fix. 10.16 is right for the fixed
    npz.
  - Text / i.i.d. ratios: a_out x1.612, a_norm x2.801, b_out x1.023, b_norm x1.0001.
  - The delete-one-batch jackknife is the right se for a ratio of pooled post-stratified means, since batches are i.i.d.
    units. A per-batch kappa mean gives the same se.
  - Block independence: distinct seeds, the window RNG and the Gram RNG both come from the seed, and overlap is
    negligible. The se is conditional on the fixed 41M-token corpus sample.
- (N) Narrowing for claim 3. The 5-batch block se are unreliable (df 4).
  - Block A's kappa_out ±0.016 implies a per-batch sd of 0.034, but B and C (and the pooled set) show about 0.11. Block
    A's real se is about 0.05.
  - With the stated se the blocks look inconsistent (chi2 about 13 on 2 df). With the pooled per-batch sd they are
    consistent.
  - kappa_norm for block C (±0.046) is understated in the same way; a 5-batch se of about 0.076 is realistic.
  - Quote the pooled values only, or block se computed from the pooled per-batch sd.
- (N) Claim 4.
  - 17.47% of held positions (model weight; 17.37% empirical) have n_bg >= 1, and they carry 78.1% of a_out and 94.2% of
    a_norm. My own weights give 78.0% and 94.2%.
- (N) Claim 5.
  - Jackknife of the plain-minus-stratified kappa_norm difference: model weights +0.095 ± 0.037 (2.5 sigma); real
    weights +0.076 ± 0.037 (2.0 sigma).
  - An independent prediction of the held-frequency noise (`noise.py`, the per-batch cell covariance from 3000 real
    batches times the stratum means) puts the observed a_norm term at z = -1.64, mostly from the bg>=16 / in>=129 cell.
  - So it is consistent with held-frequency noise at about 2 sigma, but not demonstrated.
  - Post-stratification barely cuts the se (0.038 vs 0.037), so it buys little here.
- (N, one batch) Point (e), like-for-like. Both arms use the same Gram code, the same fixed b_perp, 256+256 rows and the
  same functionals. The strata differ (12 n_in bins vs 6x6 bigram cells), but both are consistent estimators, and the
  plain means give the same ratios (a_out 30.6 vs 19.2).
- (N, one batch) Point (f), the artefact test. On seed 300's text Gram, integrating the held target over the unigram law
  (the engine's convention) gives a_out 16.3 and a_norm 0.0191. That is at or below the i.i.d. arm (19.0 and 0.033).
  The actual next token gives 30.3 (x1.86) and 0.0868 (x4.5).
  - So the excess comes from the dependence between input and target, i.e. predictable bigram structure, and not from
    the Gram, the windows, overlap or the estimator.
  - The i.i.d. DataLaw (independent targets) misses this by construction.
  - (H) Only one batch was decomposed. Three seeds are needed before the x0.86 / x0.58 "Gram plus step-target" part is
    quoted.

## Must-fix
1. Restate claim 2's bound: model error up to 6e-3 on two 2-D cells, up to 1.5e-3 on n_bg, and 0.5% on kappa. Use the
   empirical weights as the primary ones.
2. Replace the 5-batch block jackknife se with se from the pooled per-batch sd, or quote pooled values only.
3. Label claim 5's explanation as "consistent with noise, about 2 sigma", not as established.
4. Regenerate the stale `aggregate_h256.log` so it shows 10.16.
