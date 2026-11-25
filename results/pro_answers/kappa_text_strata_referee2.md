# Referee 2: real-text κ post-stratification (dense, 21 batches)

Independent re-derivation from the stored npz files and the stream. Scripts and logs: `kappa_text_strata_referee2.d/`
(`model_mc*`, `estimator`, `influence`, `refine`, `engine_weights`). Labels: P = exact identity or executed exact
check, N = numerical with the noise stated, H = heuristic.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Model weights = binomial cells over 5,859,456 bigrams | SURVIVES (P formula, N numbers) | The formula is the 3-category multinomial ((x,y) / (x,≠y) / rest) factored, so it is exact under the model. A 6000-batch Monte Carlo of the model (`model_mc2.log`) gives full-covariance χ² 32.0 on 26 dof against `w2`, max\|diff\| 1.7e-4. Distinct bigram count reproduced. `text_strata.py` uses the linear bigram law, not the circular one. The circular law adds one pair that is already present, so the difference is ≤ 1/41M. |
| 2 | Real windows differ by up to ~6e-3 on two cells; κ moves ~0.5% | NARROWED (N) | Cells: (0,0) +5.56e-3 (36σ) and (0,1) −5.23e-3 (41σ); total variation 6.9e-3. But model weights move κ_out by −0.26% (3.3440 → 3.3355) and κ_norm by −0.19% (3.6300 → 3.6231), not ~0.5%. Both are ≈0.3σ at 21 batches. |
| 3 | Post-stratified ratio estimator; collapse moves ~1.5e-5; consistent; jackknife se valid | SURVIVES with a gap (N) | Collapse moves 1.54e-5, onto the (n_bg 8–15, n_in 9–32) cell. Batch influences are not heavy-tailed (kurtosis 2.8 / 2.7). A delta-method se on proper influence rows equals the jackknife (0.0245 / 0.0363). Gap: the se leaves out the noise of the 2000-batch empirical weights. A second, independent 1500-batch weight set moves κ by +0.005 / +0.011 (predicted sd of that noise 0.002 / 0.0045, i.e. ~0.1σ). Small, but it is not in the quoted ±. |
| 4 | κ_out 3.344±0.025, κ_norm 3.630±0.036; model weights 3.336/3.623; blocks χ² 2.3, 1.6 | SURVIVES (P reproduction, N se) | Reproduced exactly: 3.3440±0.0245, 3.6300±0.0364; 3.3355 / 3.6231; χ² 2.31 / 1.63 on 2 dof. Using the pooled-spread se for the blocks is correct: E χ² = Σ(1−f_b) = 2. |
| 5 | The 17.5% with n_bg ≥ 1 carry 78% of a_out and 94% of a_norm | SURVIVES (N) | 0.780 and 0.942. Their weight is 0.1737 empirical (17.5% is the model weight). They carry 38% of b_out and 17% of b_norm. |
| 6 | Plain vs stratified ~2σ, consistent with held-frequency noise | SURVIVES, for κ_norm only (N) | κ_norm: plain − stratified = +0.080 ± 0.036 (paired jackknife, 2.2σ). Fixing the cell means, the 21 batches' cell frequencies alone give +0.068 of the +0.069 (independent weights). Held-frequency noise predicted from 1500 sampler batches (no run data) is 0.0435, so the difference is 1.6–1.8σ. The run batches' cell frequencies against the window law: full-covariance χ² 32.5 on 26 dof. κ_out: +0.009 ± 0.018 (0.5σ). |
| 7 | Engine `strata.weights` = claim 1; `cells` assigns cells; `pseudo` replica mean = estimate | SURVIVES (P), with must-fix items | `weights` matches `text_strata.model` (circularised) to 2e-19 on stream prefixes (20k tokens, N=64; 200k tokens, N=256). `cells` on the re-drawn windows (seeds → torch randint): 0 mismatches over 21×8192 positions, and the npz n_bg / count are reproduced exactly. `pseudo` replica mean = stratified estimate to 6e-15, with the same collapsed weight. |

**(a) Strata.** (n_bg, n_in) is not homogeneous. Within cells, the held target's count among step targets (n_tgt)
explains 78% of the variance of a_out and 26% of a_norm; position explains <2%. In n_bg = 0 cells, mean a_out is −1.7
when n_tgt = 0 and 14.3 when n_tgt ≥ 1. This costs variance, not bias: with the window law's weights, post-stratified
pooled cell means are consistent for any strata, and leftover heterogeneity only leaves held-frequency noise.
Post-stratifying on (n_bg, n_in, n_tgt), with sampler weights over 216 cells:
- κ_out: 3.358±0.023, +0.009±0.011 against 2-D.
- κ_norm: 3.672±0.032, +0.031±0.021 against 2-D.
- se: −5% (out) and −13% (norm). No significant shift. (N)

The engine's model weights are what carry a bias: their own 0.2–0.3% (claim 2). More replicas do not reduce it.

**(b) Ratio bias at 21 batches.** Negligible (N):
- Jackknife bias estimate: −0.0001 for both roles.
- Means over random 5-, 7- and 10-batch subsets: within ±0.006 of the full estimate, with no 1/m trend.
- So |bias| at 21 batches is ≲ 0.002 (≤ 0.06σ).

## Must-fix
1. `tp/strata._weights` loops over all `positions + 1` values of k, each over every distinct bigram. On this stream at
   N = 8192 that is ~8.8 s per k, ~20 h per call. Truncate at the binomial tail and keep only live pairs, as
   `text_strata.model` does (it matches to 2e-19).
2. `strata.pseudo` docstring: "a row's deviation is its linearised influence (counts fixed)" is false. The rows keep
   each replica's cell-count fluctuation. The proper influence row is Σ_s w_s R/n_s (T_rs − n_rs m_s) + estimate. The
   delta-method se on `pseudo` rows is inflated: 0.0267 against 0.0245 for κ_out (+9%), 0.0366 against 0.0363 for
   κ_norm. That is conservative but not the stratified se. Fix the rows or the docstring.
3. `STREAM_STRATA` (engine, model weights): state that the estimand is shifted by the model-vs-window weight difference
   (measured here: −0.26% κ_out, −0.19% κ_norm). Do not imply it is only a frequency mismatch.
4. Writeup: claim 2's "~0.5%" should be 0.2–0.3%. Claim 6 applies to κ_norm only. Either add the empirical weights'
   sampling noise (~0.1σ) to the ± or say it is excluded. Optional, worth doing: add n_tgt as a stratum to the exact
   model, a 4-category multinomial with a closed form; here it cuts the κ_norm se by 13%.

Minor, no change needed here: `pseudo` breaks collapse ties to the lower n_in and may cross rows, while
`aggregate_text.post` breaks ties to the higher n_in within the row. Identical on this data (1.54e-5 to the same cell).
